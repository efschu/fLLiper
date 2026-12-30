# SPDX-License-Identifier: Apache-2.0
"""(370) kv-vmm-extentindex-1129: the arena's extent lists are an index -- a span op bisects to its span instead of sorting the whole list.

THE METAL (boot ..._d3749187ed_1129_173220.D.log, image Z1E15, chain g25zr38k, v100a's way home behind three PF2b episodes):
"YIELD HOME: 2673 resident(s) of 38 layer(s) back in their slots in 4630.4 ms [records read 33 | rows written
4499 (backing the slots 4173 + issuing the copies 112 + publishing 137; 3644 granule(s) newly backed: create 1755 | unsink 478 | map 14 |
access 206 | zero fill 47 ms)". The four driver calls and the zero fill name 2500 of the 4173 ms; 1673 ms (1.67-1.79 s over the three lines)
had no name. Every granule is one ``commit_span`` (layers/moe/formhp_arena_vmm ``_claim_u``); every ``commit_span`` sorted the buffer's whole
extent list three times (``_gaps_in``, ``extents.sort()``, ``_refresh_watermark``) and walked the watermark from zero; ``_unsink`` walked the
set of every replacement mapping. Counted off the card for the 13-bit weights alone (1150 extents standing, 2150 coming home): 1.12 s.

THE RULE. A list is ascending by start and stays so; a span op bisects to its span; the watermark is continued from where it stood.

Pinned here:
  * EQUALITY: random sequences of the four ops (span / range, commit / decommit; granule-sized and multi-granule handles; with and without the
    replacement page) against an independent granule model -- after every op the live list (ascending), the watermark by the rule of the op
    that wrote it, the backed bytes, the replacement mappings, the return value and the driver calls in their order;
  * THE METAL'S FORM: 2000 granules backed one by one sort the list once and walk it once (the old code: 2000 sorts, 4000 walks);
  * the watermark continued over holes, both directions; a value or a list this class did not leave behind is walked / ordered again;
  * failures in the middle of a span leave a true state;
  * ``_unsink`` asks for the span's granules and equals the walk; an unaligned replacement mapping switches the walk back on;
  * the clocks: the free-memory read in front of every create has its own number.
"""
from __future__ import annotations

import random
import types
from unittest import mock

import pytest

from flliper.srt.mem_cache import kv_vmm_backing as B
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

G = 1 << 20
BASE = 0x100000000
#: what this file must leave behind as it found it (the ``drv`` fixture patches the module; a second patch of the same name must nest inside it)
_REAL = {"preempt": B._corridor_preempt, "driver": B._driver, "torch": B.torch, "time": B._time}


class _R:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return self.name


OK, OOM, BAD = _R("CUDA_SUCCESS"), _R("CUDA_ERROR_OUT_OF_MEMORY"), _R("CUDA_ERROR_INVALID_VALUE")


class _CU:
    CUDA_SUCCESS = OK
    CUDA_ERROR_OUT_OF_MEMORY = OOM


class _Drv:
    """Every driver call in its order: ("create", size, handle) / ("map", addr, size, handle) / ("access", addr, size) / ("unmap", addr, size) /
    ("release", handle). ``fail`` = (kind, nth): the nth call of that kind answers an error."""

    CUresult = _CU

    def __init__(self):
        self.calls, self.h, self.fail, self.seen = [], 5000, None, {}

    def _bad(self, kind):
        self.seen[kind] = self.seen.get(kind, 0) + 1
        return self.fail is not None and self.fail == (kind, self.seen[kind])

    def cuMemCreate(self, step, prop, flags):  # noqa: N802
        self.h += 1
        self.calls.append(("create", step, self.h))
        return (OK, self.h)

    def cuMemMap(self, addr, size, offset, handle, flags):  # noqa: N802
        if self._bad("map"):
            return BAD
        self.calls.append(("map", addr, size, handle))
        return OK

    def cuMemSetAccess(self, addr, size, desc, count):  # noqa: N802
        self.calls.append(("access", addr, size))
        return OK

    def cuMemUnmap(self, addr, size):  # noqa: N802
        if self._bad("unmap"):
            return BAD
        self.calls.append(("unmap", addr, size))
        return OK

    def cuMemRelease(self, handle):  # noqa: N802
        self.calls.append(("release", handle))
        return OK


class _Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


SINK = "the-replacement-page"


def _arena(chunk=G, sink=False):
    a = object.__new__(B.KvVmmArena)
    a.device_id, a.granularity, a.base, a.reserved = 0, G, BASE, 1 << 40
    a._prop, a._access = object(), object()
    a._extents_by_offset, a._committed_by_offset = {}, {}
    a._range_backed, a._closed, a._chunk = 0, False, chunk
    a._retain_handles, a._retained, a._retained_bytes = False, {}, 0
    a._coalesce_resume = False
    a._sink_by_offset = {}
    if sink:
        a._sink_handle = SINK
    return a


@pytest.fixture
def drv():
    d = _Drv()
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(device=lambda *a, **k: _Ctx(), synchronize=lambda *a, **k: None,
                                                             empty_cache=lambda *a, **k: None, memory_reserved=lambda *a: 0,
                                                             memory_allocated=lambda *a: 0))
    # the corridor probe in front of a create lists every card through NVML where a driver is reachable (0.1 s a call in this container):
    # it is not under test here, except for its clock
    with mock.patch.multiple(B, _driver=lambda: d, torch=torch, _corridor_preempt=lambda *a, **k: None):
        yield d


# ------------------------------------------------------------------------------------------------------------- the independent model
class Model:
    """Granule arithmetic only: which granule is covered by which extent. Knows nothing of lists, sorting or bisection."""

    def __init__(self, off, chunk, sink):
        self.off, self.chunk, self.sink_on = off, chunk, sink
        self.ext = {}            # start -> (size, handle)
        self.wm = 0              # the stored watermark, by the rule of the op that wrote it last
        self.sink = set()
        self.backed = 0

    def _cover(self):
        c = set()
        for s, (z, _h) in self.ext.items():
            c.update(range(s, s + z, G))
        return c

    def prefix(self):
        end = 0
        for s in sorted(self.ext):
            if s > end:
                break
            end = max(end, s + self.ext[s][0])
        return end

    def _fill(self, lo, hi, d):
        """Back the uncovered granules of [lo, hi): maximal runs, cut into handles of at most one chunk. -> (bytes, calls)."""
        cov, calls, done = self._cover(), [], 0
        p = lo
        while p < hi:
            if p in cov:
                p += G
                continue
            q = p
            while q < hi and q not in cov:
                q += G
            pos = p
            while pos < q:
                step = min(self.chunk, q - pos) if self.chunk else q - pos
                d.h_model += 1
                addr = BASE + self.off + pos
                calls.append(("create", step, d.h_model))
                for g in range(pos, pos + step, G):
                    if g in self.sink:
                        calls.append(("unmap", BASE + self.off + g, G))
                        self.sink.discard(g)
                calls += [("map", addr, step, d.h_model), ("access", addr, step)]
                self.ext[pos] = (step, d.h_model)
                self.backed += step
                done += step
                pos += step
            p = q
        return done, calls

    def _drop(self, starts, together=False):
        """``together``: extents that touch each other go in one step (FLLIPER_FORMHP_VMM_BACK_RUNS; only with a replacement page)."""
        calls, freed, runs = [], 0, []
        for s in starts:
            if together and self.sink_on and runs and runs[-1][-1] + self.ext[runs[-1][-1]][0] == s:
                runs[-1].append(s)
            else:
                runs.append([s])
        for run in runs:
            ext = [self.ext.pop(s) for s in run]
            z, at = sum(z for z, _h in ext), BASE + self.off + run[0]
            calls.append(("unmap", at, z))
            if self.sink_on:
                pages = range(run[0], run[0] + z, G)
                for g in pages:
                    calls.append(("map", BASE + self.off + g, G, SINK))
                    if len(run) == 1:
                        calls.append(("access", BASE + self.off + g, G))
                if len(run) > 1:
                    calls.append(("access", at, z))
                self.sink.update(pages)
            calls += [("release", h) for _z, h in ext]
            self.backed -= z
            freed += z
        return freed, calls

    def commit_span(self, lo_b, hi_b, d):
        lo, hi = lo_b // G * G, -(-hi_b // G) * G
        if hi <= lo:
            return 0, []
        out = self._fill(lo, hi, d)
        self.wm = self.prefix()
        return out

    def decommit_span(self, lo_b, hi_b, together=False):
        lo, hi = -(-lo_b // G) * G, hi_b // G * G
        if not self.ext or hi <= lo:
            return 0, []
        out = self._drop([s for s in sorted(self.ext) if s >= lo and s + self.ext[s][0] <= hi], together)
        self.wm = self.prefix()
        return out

    def commit_range(self, want_b, d):
        want = -(-want_b // G) * G
        if want <= self.wm:
            return None, []
        _n, calls = self._fill(self.wm, want, d)
        self.wm = self.prefix()
        return None, calls

    def decommit_range(self, keep_b):
        keep = -(-max(keep_b, 0) // G) * G
        if not self.ext or self.wm <= keep:
            return 0, []
        out = self._drop([s for s in sorted(self.ext) if s >= keep])
        self.wm = max((s + z for s, (z, _h) in self.ext.items()), default=0)     # the legacy rule: the highest kept byte
        return out


def _same(a, m, off):
    live = a._extents_by_offset.get(off, [])
    assert list(live) == [(s, m.ext[s][0], m.ext[s][1]) for s in sorted(m.ext)], "the live list is not the model's extents in ascending order"
    assert a._committed_by_offset.get(off, 0) == m.wm
    assert set(a._sink_by_offset.get(off, ())) == m.sink


@pytest.mark.parametrize("chunk,sink", [(G, False), (G, True), (4 * G, False), (4 * G, True)], ids=["granule", "granule+page", "4granules", "4granules+page"])
@pytest.mark.parametrize("together", [True, False], ids=["runs", "one_by_one"])
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_random_op_sequences_equal_the_granule_model(drv, chunk, sink, seed, together, monkeypatch):
    """Two buffers side by side (their lists and watermarks must not leak into each other), 500 ops each run."""
    monkeypatch.setenv(B.BACK_RUNS_ENV, str(int(together)))
    rng = random.Random(seed * 1000 + chunk // G + int(sink))
    a = _arena(chunk=chunk, sink=sink)
    offs = (0, 256 * G)
    ms = {o: Model(o, chunk, sink) for o in offs}
    drv.h_model = drv.h
    N = 48
    for step in range(500):
        off = rng.choice(offs)
        m = ms[off]
        op = rng.choices(("cs1", "cs", "ds1", "ds", "cr", "dr"), weights=(34, 12, 22, 12, 4, 4))[0]
        lo = rng.randrange(N) * G
        ln = (rng.randrange(1, 9)) * G
        jl, jh = (rng.randrange(G) if rng.random() < 0.3 else 0), (rng.randrange(G) if rng.random() < 0.3 else 0)
        drv.calls.clear()
        if op == "cs1":
            got, (want, calls) = a.commit_span(off, lo, lo + G), m.commit_span(lo, lo + G, drv)
        elif op == "cs":
            got, (want, calls) = a.commit_span(off, lo + jl, lo + ln - jh), m.commit_span(lo + jl, lo + ln - jh, drv)
        elif op == "ds1":
            got, (want, calls) = a.decommit_span(off, lo, lo + G), m.decommit_span(lo, lo + G, together)
        elif op == "ds":
            got, (want, calls) = a.decommit_span(off, lo + jl, lo + ln - jh), m.decommit_span(lo + jl, lo + ln - jh, together)
        elif op == "cr":
            got, (want, calls) = a.commit_range(off, lo + ln - jh), m.commit_range(lo + ln - jh, drv)
        else:
            got, (want, calls) = a.decommit_range(off, lo + jl), m.decommit_range(lo + jl)
        where = f"seed={seed} step={step} op={op} off={off} lo={lo // G} ln={ln // G} jl={jl} jh={jh}"
        assert got == want, where
        assert drv.calls == calls, where
        for o in offs:
            _same(a, ms[o], o)
        assert a._range_backed == sum(x.backed for x in ms.values()), where


# ------------------------------------------------------------------------------------------------------------- the metal's form
class _Counted(list):
    """A list that counts how often it is sorted and how often it is walked from its beginning."""

    sorts = 0
    walks = 0

    def sort(self, *a, **k):
        type(self).sorts += 1
        return super().sort(*a, **k)

    def __iter__(self):
        type(self).walks += 1
        return super().__iter__()


def test_metal_2000_granules_backed_one_by_one_sort_once_and_walk_once(drv):
    """v100a's way home: one ``commit_span`` per 2-MiB granule on a buffer of thousands of extents. The old code sorted the list in every
    call (``extents.sort()``) and walked it twice more (``_extent_intervals`` under ``_gaps_in`` and ``_refresh_watermark``)."""
    _Counted.sorts = _Counted.walks = 0
    a = _arena(sink=True)
    lst = a._extents_by_offset[0] = _Counted()
    order = list(range(2000))
    random.Random(7).shuffle(order)          # the residents do not come home in address order
    for c in order:
        assert a.commit_span(0, c * G, (c + 1) * G) == G
    assert a._extents_by_offset[0] is lst and len(lst) == 2000 and [e[0] for e in list.__iter__(lst)] == [c * G for c in range(2000)]
    assert a._committed_by_offset[0] == 2000 * G
    assert _Counted.sorts <= 1, f"{_Counted.sorts} sorts of the whole list for 2000 granules: the list is not kept in order"
    assert _Counted.walks <= 2, f"{_Counted.walks} walks of the whole list for 2000 granules: gaps / watermark are not asked by bisection"
    # and their way out, granule by granule: no sort, no walk either
    _Counted.sorts = _Counted.walks = 0
    for c in order[:500]:
        assert a.decommit_span(0, c * G, (c + 1) * G) == G
    assert len(lst) == 1500 and a._extents_by_offset[0] is lst, "the release replaced the list: every caller's reference is stale"
    assert _Counted.sorts == 0 and _Counted.walks == 0, (_Counted.sorts, _Counted.walks)
    gone = set(order[:500])
    assert a._committed_by_offset[0] == min(gone) * G


def test_the_watermark_is_continued_over_holes_in_both_directions(drv):
    a = _arena()
    wm = lambda: a._committed_by_offset.get(0, 0) // G  # noqa: E731
    c = lambda i: a.commit_span(0, i * G, (i + 1) * G)  # noqa: E731
    d = lambda i: a.decommit_span(0, i * G, (i + 1) * G)  # noqa: E731
    for i in range(10):
        c(i)
        assert wm() == i + 1
    c(12)
    assert wm() == 10, "an extent behind a hole counted"
    c(10)
    assert wm() == 11
    c(11)
    assert wm() == 13, "the watermark did not continue over the extent that stood behind the filled hole"
    d(5)
    assert wm() == 5
    d(2)
    assert wm() == 2
    d(7)
    assert wm() == 2, "a release above the watermark moved it"
    assert d(7) == 0 and wm() == 2
    c(2)
    assert wm() == 5
    c(5)
    assert wm() == 7
    c(7)
    assert wm() == 13
    assert a.committed_bytes(0) == 13 * G


def test_a_watermark_written_by_someone_else_is_walked_again(drv):
    """The old span ops healed any value (they walked from zero every time): a value this class did not write is not continued."""
    a = _arena()
    for i in range(6):
        a.commit_span(0, i * G, (i + 1) * G)
    a._committed_by_offset[0] = 3 * G                       # a raw write (a test, a rule of its own)
    a.commit_span(0, 20 * G, 21 * G)
    assert a._committed_by_offset[0] == 6 * G
    a._committed_by_offset[0] = 40 * G
    assert a.decommit_span(0, 20 * G, 21 * G) == G
    assert a._committed_by_offset[0] == 6 * G
    a._committed_by_offset[0] = 40 * G
    assert a.decommit_span(0, 30 * G, 31 * G) == 0          # nothing lies there: the old code walked all the same
    assert a._committed_by_offset[0] == 6 * G


def test_decommit_range_keeps_its_own_rule_and_the_next_span_op_walks(drv):
    """``decommit_range`` writes the highest kept byte (legacy); with a hole below the keep point that is not the contiguous prefix, and the
    span op behind it must not continue from it."""
    a = _arena()
    for i in (0, 1, 2, 4, 5, 6, 7):                         # a hole at 3
        a.commit_span(0, i * G, (i + 1) * G)
    assert a._committed_by_offset[0] == 3 * G
    a.commit_range(0, 8 * G)                                # the prefix path fills [3, 8): only the hole
    assert a._committed_by_offset[0] == 8 * G and len(a._extents_by_offset[0]) == 8
    a.decommit_span(0, 3 * G, 4 * G)
    assert a._committed_by_offset[0] == 3 * G
    a._committed_by_offset[0] = 8 * G                       # the state a raw rule leaves: "highest byte" over a hole
    assert a.decommit_range(0, 6 * G) == 2 * G
    assert a._committed_by_offset[0] == 6 * G, "the legacy rule changed: the highest kept byte"
    a.commit_span(0, 10 * G, 11 * G)
    assert a._committed_by_offset[0] == 3 * G, "a span op continued the raw value over the hole at 3"


def test_a_list_this_class_did_not_leave_behind_is_ordered_once_and_its_watermark_not_trusted(drv):
    a = _arena()
    a._extents_by_offset[0] = [(3 * G, G, "h3"), (0, G, "h0"), (1 * G, G, "h1")]     # hand-built, unordered, no watermark
    assert a.commit_span(0, 2 * G, 3 * G) == G
    assert [e[0] // G for e in a._extents_by_offset[0]] == [0, 1, 2, 3] and a._committed_by_offset[0] == 4 * G
    # replaced behind the class's back (another object), the stale watermark still standing
    a._extents_by_offset[0] = [(9 * G, G, "h9"), (8 * G, G, "h8")]
    assert a.commit_span(0, 10 * G, 11 * G) == G
    assert [e[0] // G for e in a._extents_by_offset[0]] == [8, 9, 10]
    assert a._committed_by_offset[0] == 0, "a watermark from before the replaced list was continued"
    # gone altogether
    del a._extents_by_offset[0]
    assert a.commit_span(0, 1 * G, 2 * G) == G and a._committed_by_offset[0] == 0
    assert a.commit_span(0, 0, G) == G and a._committed_by_offset[0] == 2 * G
    # grown behind the class's back (same object, another length)
    a._extents_by_offset[0].append((2 * G, G, "x2"))
    a._extents_by_offset[0].insert(0, (5 * G, G, "x5"))
    assert a.decommit_span(0, 5 * G, 6 * G) == G
    assert [e[0] // G for e in a._extents_by_offset[0]] == [0, 1, 2] and a._committed_by_offset[0] == 3 * G


def test_a_failed_map_in_the_middle_of_a_span_leaves_a_true_state(drv):
    """Two gaps, the second one's map fails: the first gap's extents stand (in order), the failed granule carries the replacement page
    again, its handle went back, the watermark is the walk."""
    a = _arena(sink=True)
    for i in (0, 2, 5):
        a.commit_span(0, i * G, (i + 1) * G)
    a.decommit_span(0, 5 * G, 6 * G)                         # granule 5 carries the replacement page
    assert a._sink_by_offset[0] == {5 * G}
    drv.calls.clear()
    drv.seen.clear()
    drv.fail = ("map", 3)                                    # gaps of [1, 6): 1 | 3, 4, 5 -> the maps of 1, 3 pass, the map of 4 fails
    with pytest.raises(RuntimeError, match="cuMemMap failed"):
        a.commit_span(0, 1 * G, 6 * G)
    drv.fail = None
    assert [e[0] // G for e in a._extents_by_offset[0]] == [0, 1, 2, 3]
    assert a._committed_by_offset[0] == 4 * G and a._range_backed == 4 * G
    assert a._sink_by_offset[0] == {5 * G}
    assert drv.calls[-1][0] == "release", "the failed granule's handle was not given back"
    # the state is usable: the same span again
    assert a.commit_span(0, 1 * G, 6 * G) == 2 * G
    assert [e[0] // G for e in a._extents_by_offset[0]] == [0, 1, 2, 3, 4, 5] and a._committed_by_offset[0] == 6 * G
    assert not a._sink_by_offset[0]


def test_a_failed_unmap_in_the_middle_of_a_release_leaves_a_true_state(drv):
    a = _arena()
    for i in range(8):
        a.commit_span(0, i * G, (i + 1) * G)
    drv.seen.clear()
    drv.fail = ("unmap", 3)                                  # the release of [2, 7): 2, 3 go, 4 fails
    with pytest.raises(RuntimeError, match="cuMemUnmap failed"):
        a.decommit_span(0, 2 * G, 7 * G)
    drv.fail = None
    assert [e[0] // G for e in a._extents_by_offset[0]] == [0, 1, 4, 5, 6, 7]
    assert a._committed_by_offset[0] == 2 * G and a._range_backed == 6 * G
    assert a.decommit_span(0, 2 * G, 7 * G) == 3 * G
    assert [e[0] // G for e in a._extents_by_offset[0]] == [0, 1, 7]


def test_an_extent_that_reaches_out_of_the_span_stays(drv):
    """Only extents lying WHOLLY inside go (cuMemUnmap takes whole mappings): a 4-granule handle cut by either end of the span stays."""
    a = _arena(chunk=4 * G)
    a.commit_span(0, 0, 12 * G)                              # three handles: [0,4) [4,8) [8,12)
    assert [(s // G, z // G) for s, z, _h in a._extents_by_offset[0]] == [(0, 4), (4, 4), (8, 4)]
    assert a.decommit_span(0, 2 * G, 10 * G) == 4 * G
    assert [(s // G, z // G) for s, z, _h in a._extents_by_offset[0]] == [(0, 4), (8, 4)] and a._committed_by_offset[0] == 4 * G
    assert a.decommit_span(0, 1 * G, 11 * G) == 0
    assert a.commit_span(0, 5 * G, 6 * G) == G               # the gap is filled granule-wise around what stands
    assert a.commit_span(0, 3 * G, 9 * G) == 3 * G
    assert [(s // G, z // G) for s, z, _h in a._extents_by_offset[0]] == [(0, 4), (4, 1), (5, 1), (6, 2), (8, 4)]
    assert a._committed_by_offset[0] == 12 * G


# ------------------------------------------------------------------------------------------------------------- the replacement page
def test_unsink_asks_for_the_spans_granules_and_equals_the_walk(drv):
    rng = random.Random(11)
    for _ in range(200):
        have = {rng.randrange(64) * G for _ in range(rng.randrange(0, 40))}
        lo = rng.randrange(64) * G
        hi = lo + rng.randrange(1, 6) * G
        want = sorted(p for p in have if lo <= p < hi)
        for unaligned in (False, True):
            a = _arena(sink=True)
            a._sink_by_offset[0] = set(have)
            if unaligned:
                a._sink_unaligned = True
            drv.calls.clear()
            assert a._unsink(0, lo, hi) == want
            assert drv.calls == [("unmap", BASE + p, G) for p in want]
            assert a._sink_by_offset[0] == have - set(want)


def test_an_unaligned_replacement_mapping_switches_the_walk_back_on(drv):
    """Never seen (every extent starts on a granule) -- if one ever does not, the granule-wise question would miss it."""
    a = _arena(sink=True)
    a._sink_map(0, 4 * G, 2 * G)
    assert "_sink_unaligned" not in a.__dict__
    a._sink_map(0, 8 * G + G // 2, G)
    assert a.__dict__.get("_sink_unaligned") is True
    assert a._unsink(0, 8 * G, 9 * G) == [8 * G + G // 2], "the unaligned mapping was missed"
    assert a._unsink(0, 4 * G, 5 * G) == [4 * G]


def test_a_buffer_without_extents_gets_no_entry_from_a_question(drv):
    a = _arena()
    assert a._gaps_in(0, 0, 4 * G) == [(0, 4 * G)] and a._extent_intervals(0) == []
    assert a.decommit_span(0, 0, 4 * G) == 0 and a.decommit_range(0, 0) == 0
    assert 0 not in a._extents_by_offset and 0 not in a._committed_by_offset


# ------------------------------------------------------------------------------------------------------------- the clocks
def test_the_free_memory_read_in_front_of_every_create_has_its_own_clock(drv, monkeypatch):
    """'create' of the way-home line holds ``_corridor_preempt`` (one ``mem_get_info`` per granule): its share is named."""
    slept = []

    def preempt(step, label, reclaim):
        slept.append(step)
        B._time.sleep(0.002)

    n0, ms0 = B.CREATE_PROBE["n"], B.CREATE_PROBE["ms"]
    a = _arena()
    with mock.patch.object(B, "_corridor_preempt", preempt):     # nested INSIDE the fixture's patch of the same name
        for i in range(5):
            a.commit_span(0, i * G, (i + 1) * G)
    assert slept == [G] * 5 and B.CREATE_PROBE["n"] - n0 == 5
    sm = a.span_ms
    assert sm["n"] == 5 and sm["probe"] >= 5 * 1.5 and sm["probe"] <= sm["create"] + 1e-6, sm
    assert abs((B.CREATE_PROBE["ms"] - ms0) - sm["probe"]) < 1e-6


def test_the_probes_line_comes_at_most_once_a_minute_and_counts_what_it_did_not_say(drv, monkeypatch, caplog):
    import logging

    now = [1000.0]
    monkeypatch.setattr(B, "_time", types.SimpleNamespace(perf_counter=lambda: now[0], sleep=lambda s: None))
    monkeypatch.setattr(B, "CREATE_PROBE", {"ms": 0.0, "n": 0, "said_t": 0.0, "said_n": 0, "said_ms": 0.0})
    with caplog.at_level(logging.INFO, logger=B.logger.name):
        B._create_probe_note(11.0)                      # the process's first create: a line
        for _ in range(99):
            now[0] += 0.1
            B._create_probe_note(11.0)                  # ten seconds of creates: silence
        now[0] += B.CREATE_PROBE_SAY_S
        B._create_probe_note(11.0)
    said = [r.getMessage() for r in caplog.records if "CREATE-PROBE" in r.getMessage()]
    assert len(said) == 2, said
    assert ": 1 cuMemCreate(s) since the last line, 11.0 ms" in said[0]
    assert ": 100 cuMemCreate(s) since the last line, 1100.0 ms in the corridor probe in front of them (11.00 ms each; totals n=101 ms=1111; " in said[1]
    assert "(371) readings taken " in said[1] and f"{B.CORRIDOR_PROBE_ENV}=50 ms)" in said[1]


# ------------------------------------------------------------------------------------------------------------- (371) the probe stands
MIB = 1 << 20


class _Card:
    """A card whose free memory is scripted and whose readings are counted."""

    def __init__(self, free_mib, device=0, reserved_mib=0, allocated_mib=0):
        self.free, self.device, self.reads, self.emptied = free_mib * MIB, device, 0, 0
        self.reserved, self.allocated = reserved_mib * MIB, allocated_mib * MIB
        c = self

        class cuda:  # noqa: N801
            @staticmethod
            def mem_get_info():
                c.reads += 1
                return (c.free, 16384 * MIB)

            @staticmethod
            def current_device():
                return c.device

            @staticmethod
            def memory_reserved():
                return c.reserved

            @staticmethod
            def memory_allocated():
                return c.allocated

            @staticmethod
            def empty_cache():
                c.emptied += 1

        self.torch = types.SimpleNamespace(cuda=cuda)


@pytest.fixture
def probe(monkeypatch):
    now = [5000.0]
    floors = []
    monkeypatch.setattr(B, "_time", types.SimpleNamespace(perf_counter=lambda: now[0], sleep=lambda s: None))
    monkeypatch.setattr(B, "_corridor_law_floor_bytes", lambda: (floors.append(1), 1024 * MIB)[1])
    monkeypatch.delenv(B.CORRIDOR_PROBE_ENV, raising=False)
    B._CORRIDOR_SEEN.clear()
    yield now, floors
    B._CORRIDOR_SEEN.clear()


def test_371_metal_3600_creates_of_one_way_home_read_the_card_a_handful_of_times(probe, monkeypatch):
    """v100a's way home: 3600 creates of 2 MiB in ~2 s on a card with 9 GiB free. Before: 3600 readings of the floor and of the free memory."""
    now, floors = probe
    card = _Card(9000)
    monkeypatch.setattr(B, "torch", card.torch)
    for _ in range(3600):
        B._corridor_preempt(2 * MIB, "cuMemCreate", None)
        card.free -= 2 * MIB
        now[0] += 0.0005                                  # half a millisecond a granule
    assert card.reads == len(floors) and card.reads <= 40, f"{card.reads} readings for 3600 creates"
    assert card.reads >= 30, "a reading older than 50 ms stood on"   # 1.8 s of creates: one reading per 50 ms


def test_371_inside_the_margin_above_the_floor_every_create_reads(probe, monkeypatch):
    """The estimate takes this walk's own bytes off: 256 MiB above the floor the creates read one by one again, and the one that would
    cross spends the cache as before."""
    now, floors = probe
    card = _Card(1024 + 256 + 40, reserved_mib=4000, allocated_mib=2900)     # slack 1100 MiB
    monkeypatch.setattr(B, "torch", card.torch)
    for i in range(10):                                   # 20 MiB: stands on the first reading
        B._corridor_preempt(2 * MIB, "cuMemCreate", None)
        card.free -= 2 * MIB
    assert card.reads == 1
    for i in range(10):                                   # 1318 MiB noted behind the first create: 19 more stand on it (down to 1280)
        B._corridor_preempt(2 * MIB, "cuMemCreate", None)
        card.free -= 2 * MIB
    assert card.reads == 1
    for i in range(5):                                    # the next ones would leave less than floor + margin by the estimate: each reads
        B._corridor_preempt(2 * MIB, "cuMemCreate", None)
        card.free -= 2 * MIB
    assert card.reads == 6 and card.emptied == 0
    r0 = card.reads
    card.free = 1024 * MIB + MIB                          # a foreign allocation took the rest: the next create would cross
    now[0] += 0.051
    B._corridor_preempt(2 * MIB, "cuMemCreate", None)
    assert card.reads == r0 + 1 and card.emptied == 1, "the crossing create did not spend the cache"
    B._corridor_preempt(2 * MIB, "cuMemCreate", None)
    assert card.reads == r0 + 2, "a create stood on a reading that had to act"


def test_371_a_reading_stands_for_its_own_device_and_its_own_50_ms_only(probe, monkeypatch):
    now, floors = probe
    a, b = _Card(9000, device=0), _Card(9000, device=1)
    monkeypatch.setattr(B, "torch", a.torch)
    B._corridor_preempt(2 * MIB, "cuMemCreate", None)
    B._corridor_preempt(2 * MIB, "cuMemCreate", None)
    assert a.reads == 1
    monkeypatch.setattr(B, "torch", b.torch)              # the other card of this process: its own reading
    B._corridor_preempt(2 * MIB, "cuMemCreate", None)
    assert b.reads == 1
    monkeypatch.setattr(B, "torch", a.torch)
    now[0] += 0.049
    B._corridor_preempt(2 * MIB, "cuMemCreate", None)
    assert a.reads == 1
    now[0] += 0.002
    B._corridor_preempt(2 * MIB, "cuMemCreate", None)
    assert a.reads == 2


def test_371_the_switch_restores_a_reading_per_create_and_an_off_floor_is_not_asked_again(probe, monkeypatch):
    now, floors = probe
    card = _Card(9000)
    monkeypatch.setattr(B, "torch", card.torch)
    monkeypatch.setenv(B.CORRIDOR_PROBE_ENV, "0")
    for _ in range(5):
        B._corridor_preempt(2 * MIB, "cuMemCreate", None)
    assert card.reads == 5 and len(floors) == 5
    # a process without a floor (the preemption is off there): the floor is asked once per 50 ms, the card never
    monkeypatch.delenv(B.CORRIDOR_PROBE_ENV)
    B._CORRIDOR_SEEN.clear()
    asked = []
    monkeypatch.setattr(B, "_corridor_law_floor_bytes", lambda: (asked.append(1), 0)[1])
    for _ in range(100):
        B._corridor_preempt(2 * MIB, "cuMemCreate", None)
        now[0] += 0.0005
    assert len(asked) == 1 and card.reads == 5


def test_371_a_failed_reading_never_stands(probe, monkeypatch):
    now, floors = probe
    card = _Card(9000)

    def boom():
        card.reads += 1
        raise RuntimeError("driver went away")

    card.torch.cuda.mem_get_info = staticmethod(boom)
    monkeypatch.setattr(B, "torch", card.torch)
    B._corridor_preempt(2 * MIB, "cuMemCreate", None)
    B._corridor_preempt(2 * MIB, "cuMemCreate", None)
    assert card.reads == 2


def test_zz_this_file_leaves_the_module_as_it_found_it():
    """A patch of ``_corridor_preempt`` that outlived its test would switch the corridor probe off for every test file behind this one."""
    assert B._corridor_preempt is _REAL["preempt"] and B._driver is _REAL["driver"] and B.torch is _REAL["torch"] and B._time is _REAL["time"]
