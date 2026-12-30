# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100): the allocator's block list is walked again only when a block moved.

Finding (boot_nemochonk_formb5_v100_29e490000e_pdv100cand_1222_081535, 22.12.): a short agent turn spends 12-14 ms (up to 36) in the width decision, thread CPU
time; the decision itself is 1.7 ms of Python. The stream census walks every block of the 5090's allocator -- 404 times in that boot, 5.6 ms each on the mean -- and
its period (5 s) makes it due at nearly every turn that follows a pause, before the first token; it then woke the side thread to walk the same blocks once more
in the middle of the pass. The kept pass pool was listed five times a decision.

Pinned, on an allocator stand-in with torch's own counters (blocks, splits, streams, private and small pools, pending frees, segments made / grown / released):
  * the stamp is equal exactly while the list is the same list but for the small pool's blocks; every census handed out as current is the one a fresh walk gives;
  * the walk happens when the server goes idle, once a busy stretch, and the next pass finds it current -- with a list of that moment, not the one the pass
    before it had read (c11, 22.12.: 112 idle walks, 0 found current), and whatever a request's arrival allocates in the small pool;
  * decide() gives the same width, the same booking and the same room with the stamp as with a walk at every decision, over random histories;
  * mutants: a stamp blind to pending frees, to segments, to the stream or to the kept pools; a list kept without looking."""
from __future__ import annotations

import importlib
import os
import random
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_k4_overbook_1102 as K  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_pool_census as pc  # noqa: E402
from flliper.srt import formhp_side_mem as sm  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.srt.planner import graph_pool_ledger as gpl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

for _m in ("flliper.srt.layers.moe.formhp_cold_stream", "flliper.srt.layers.moe.formhp_swap_cascade", "flliper.srt.formhp_kv_elastic", "flliper.srt.formhp_kvstream",
           "flliper.srt.formhp_plan", "flliper.srt.formhp_vram_haus"):
    importlib.import_module(_m)          # what decide() imports on the way -- before the tests claim a card is there

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MIB = 1 << 20
OWN, LANE = 0x57630840, 0x57550C60
KEPT = (0, 77)


class Allocator:
    """The caching allocator as far as the readers here see it: segments per (pool, stream), blocks split and merged, frees that wait for a stream, counters."""

    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.segs = []
        self.n = {k: {q: {"allocated": 0, "freed": 0} for q in ("small_pool", "large_pool")}
                  for k in ("allocation", "active", "segment", "reserved_bytes", "allocated_bytes")}
        self.walks = 0

    def _count(self, way, small, **what):
        for k, v in what.items():
            self.n[k]["small_pool" if small else "large_pool"][way] += v

    def malloc(self, size, stream=OWN, pool=(0, 0)):
        small = size <= MIB                                                        # torch's kSmallSize: its own segments of 2 MiB
        for s in self.segs:
            if s["stream"] != stream or s["pool"] != pool or s["small"] != small:
                continue
            for i, b in enumerate(s["blocks"]):
                if b["state"] == "inactive" and b["size"] >= size:
                    if b["size"] > size:
                        s["blocks"].insert(i + 1, {"state": "inactive", "size": b["size"] - size})
                    b.update(state="active_allocated", size=size)
                    self._count("allocated", small, allocation=1, active=1, allocated_bytes=size)
                    return b
        total = 2 * MIB if small else max(size, 20 * MIB)
        s = {"stream": stream, "pool": pool, "small": small, "blocks": [{"state": "inactive", "size": total}]}
        self.segs.append(s)
        self._count("allocated", small, segment=1, reserved_bytes=total)
        return self.malloc(size, stream, pool)

    def _of(self, b):
        return next(s for s in self.segs if any(x is b for x in s["blocks"]))

    def free(self, b, pending=False):
        b["state"] = "active_pending_free"
        self._count("freed", self._of(b)["small"], allocation=1, allocated_bytes=b["size"])
        if not pending:
            self.settle(b)

    def settle(self, b):
        s, out = self._of(b), []
        b["state"] = "inactive"
        self._count("freed", s["small"], active=1)
        for x in s["blocks"]:
            if out and out[-1]["state"] == x["state"] == "inactive":
                out[-1]["size"] += x["size"]
            else:
                out.append(x)
        s["blocks"] = out

    def empty_cache(self):
        for s in [s for s in self.segs if all(b["state"] == "inactive" for b in s["blocks"])]:
            self.segs = [x for x in self.segs if x is not s]
            self._count("freed", s["small"], segment=1, reserved_bytes=sum(b["size"] for b in s["blocks"]))

    def list(self, pool=None):
        self.walks += 1
        out = []
        for s in self.segs:
            if pool is not None and s["pool"] != pool:
                continue
            bl = [dict(b) for b in s["blocks"]]
            out.append({"device": 0, "stream": s["stream"], "segment_pool_id": s["pool"], "total_size": sum(b["size"] for b in bl), "segment_type": "small" if s["small"] else "large", "address": 0,
                        "active_size": sum(b["size"] for b in bl if b["state"] != "inactive"),
                        "allocated_size": sum(b["size"] for b in bl if b["state"] == "active_allocated"), "blocks": bl})
        return out

    def stats(self, _dev=0):
        out = {}
        for k, v in self.n.items():
            pools = dict(v, all={w: v["small_pool"][w] + v["large_pool"][w] for w in ("allocated", "freed")})
            out[k] = {q: {**c, "current": c["allocated"] - c["freed"]} for q, c in pools.items()}
        return out

    def step(self, live, pend):
        """One random event of a pass, a decode round or a trim."""
        r = self.rng.random()
        if r < 0.45 or not live:
            live.append(self.malloc(self.rng.choice((2, 3, 7, 12, 40)) * MIB, self.rng.choice((OWN, OWN, LANE)), self.rng.choice(((0, 0), (0, 0), KEPT, (0, 5)))))
        elif r < 0.8:
            b = live.pop(self.rng.randrange(len(live)))
            p = self.rng.random() < 0.3
            self.free(b, pending=p)
            pend += [b] if p else []
        elif r < 0.9 and pend:
            self.settle(pend.pop())
        else:
            self.empty_cache()


class Pool:
    def __init__(self, al, pool=KEPT):
        self.al, self.id = al, pool

    def snapshot(self, include_traces=True):
        return self.al.list(self.id)


@pytest.fixture
def al(monkeypatch, tmp_path):
    a = Allocator()
    cur = lambda k: a.stats()[k]["all"]["current"]  # noqa: E731
    for k, v in dict(mem_get_info=lambda *_: (3600 * MIB - cur("reserved_bytes"), 32607 * MIB), memory_reserved=lambda *_: 20000 * MIB + cur("reserved_bytes"),
                     memory_allocated=lambda *_: 20000 * MIB + cur("allocated_bytes"), max_memory_allocated=lambda *_: 0, max_memory_reserved=lambda *_: 0,
                     reset_peak_memory_stats=lambda *_: None, memory_stats=lambda *_: {}, empty_cache=a.empty_cache, is_available=lambda: True,
                     memory_snapshot=lambda *_, **k: a.list(), current_device=lambda: 0, current_stream=lambda *_: types.SimpleNamespace(cuda_stream=OWN),
                     is_current_stream_capturing=lambda: False).items():
        monkeypatch.setattr(torch.cuda, k, v)
    monkeypatch.setattr(torch._C, "_cuda_memoryStats", a.stats, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_FILE", str(tmp_path / "ledger.json"))
    monkeypatch.setattr(pp, "kept_pool_ids", lambda: [KEPT])
    monkeypatch.setattr(vl, "_CARD", dict(vl._CARD, ledger=None))
    monkeypatch.setattr(gpl, "_LAST_PRIVATE_FREE", dict(bytes=0, excluded=0))
    monkeypatch.setattr(sm, "SNAP_MAX_AGE_S", -1.0)      # no list is young: what comes back is the list of this moment (the young ones have their own test)
    sm._reset_for_tests()
    sm.LAST.direct = None
    cf.STREAMS.update(t=-1e18, n=0, us_sum=0.0, last=None, prev={}, same=0, idle_due=False, idle_n=0, idle_key=None)
    pp._SNAP_MEMO.clear()
    yield a
    pp._SNAP_MEMO.clear()
    cf.STREAMS.update(t=-1e18, n=0, us_sum=0.0, last=None, prev={}, same=0, idle_due=False, idle_n=0, idle_key=None)
    sm._reset_for_tests()


FIELDS = ("own_stream", "own_whole", "own_split", "other_whole", "other_split", "other_streams", "top", "reserved", "whole_by", "private_free", "graph_free")


def fresh(a, own=OWN, kept=(KEPT,)):
    return {k: v for k, v in cf.stream_census(a.list(), 0, own, kept).items() if k in FIELDS}


def history(a, seed=1, steps=600):
    """Random events; after some of them the readers ask. Every census that comes back is what a walk gives at that moment."""
    a.rng, live, pend, asked, now = random.Random(seed), [], [], 0, 1000.0
    for _ in range(steps):
        for _ in range(a.rng.choice((0, 0, 1, 2))):
            a.step(live, pend)
        now += 10.0
        c = cf.streams_sample(torch, 0, 0, now=now, log=False)
        assert c is not None
        want = fresh(a)
        assert {k: c[k] for k in FIELDS} == want
        segs, how = sm.segments(torch)
        assert segs == a.list(), how
        asked += 1
    return asked


def test_every_census_handed_out_is_the_one_a_walk_gives(al):
    asked = history(al)
    assert cf.STREAMS["same"] > asked // 4                                     # and many of them needed none
    assert cf.STREAMS["n"] + cf.STREAMS["same"] == asked


def _blind(*drop):
    real = sm.alloc_stamp

    def stamp(t=None):
        s = real(t)
        return tuple(v for i, v in enumerate(s) if sm.STAMP_OF[i // 3][0] not in drop)
    return stamp


@pytest.mark.parametrize("drop", [("active",), ("segment", "reserved_bytes"), ("allocation", "active", "allocated_bytes")])
def test_mutant_a_stamp_blind_to_some_events_is_caught(al, monkeypatch, drop):
    monkeypatch.setattr(sm, "alloc_stamp", _blind(*drop))
    with pytest.raises(AssertionError):
        for seed in range(1, 6):
            history(al, seed)


def test_the_stream_and_the_kept_pools_are_part_of_what_a_census_is(al, monkeypatch):
    al.malloc(3 * MIB), al.malloc(3 * MIB, LANE), al.free(al.malloc(3 * MIB, pool=KEPT)), al.free(al.malloc(3 * MIB, pool=(0, 5)))
    a = cf.streams_sample(torch, 0, 0, now=10.0, log=False)
    assert cf.streams_sample(torch, 0, 0, now=20.0, log=False) is a and cf.STREAMS["same"] == 1
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: types.SimpleNamespace(cuda_stream=LANE))
    b = cf.streams_sample(torch, 0, 0, now=30.0, log=False)
    assert b is not a and {k: b[k] for k in FIELDS} == fresh(al, LANE)
    monkeypatch.setattr(pp, "kept_pool_ids", lambda: [])
    c = cf.streams_sample(torch, 0, 0, now=40.0, log=False)
    assert c is not b and c["graph_free"] == fresh(al, LANE, ())["graph_free"] != b["graph_free"]


def test_without_the_counters_or_switched_off_every_question_walks(al, monkeypatch):
    al.malloc(3 * MIB)
    for how in ("switch", "torch"):
        with monkeypatch.context() as m:
            if how == "switch":
                m.setenv("FLLIPER_FORMHP_ALLOC_STAMP", "0")
            else:
                m.setattr(torch._C, "_cuda_memoryStats", lambda *_: {})
            assert sm.alloc_stamp() is None
            n = al.walks
            for i in range(3):
                assert cf.streams_sample(torch, 0, 0, now=100.0 * (i + 1 + 10 * (how == "torch")), log=False) is not None
            assert al.walks == n + 3


def test_the_walk_is_made_while_nothing_runs_and_once(al, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("time.monotonic", lambda: clock[0])
    live = [al.malloc(3 * MIB) for _ in range(5)]
    cf.streams_sample(torch, 0, 0, log=False)
    assert cf.streams_idle() is False                                          # no decision since: nothing is due
    cf.STREAMS["idle_due"] = True                                              # decide() ran, its pass moved blocks
    al.free(live.pop())
    n = al.walks
    assert cf.streams_idle() is True and al.walks == n + 1
    for _ in range(5):
        assert cf.streams_idle() is False and al.walks == n + 1                # the idle loop comes round again and again
    clock[0] += 3600.0                                                         # an hour later the next turn comes: the census is current
    c = cf.streams_sample(torch, 0, 0, log=False)
    assert al.walks == n + 1 and {k: c[k] for k in FIELDS} == fresh(al) and c["t"] == c["t_snap"] == clock[0]
    al.malloc(2 * MIB)
    clock[0] += 10.0
    n = al.walks
    cf.streams_sample(torch, 0, 0, log=False)
    assert al.walks == n + 1                                                   # one block moved: a new walk


def test_a_server_with_pauses_as_it_runs(al, monkeypatch, caplog):
    """The scheduler's order of events with the real age of a young list (5 s): a pass reads the list itself, its blocks move, the server goes idle within the
    second, a request comes after a pause and allocates a few KiB before the width is decided. c11 walked at every pass: the idle census was handed the
    pass's own list, which is no census of that moment."""
    caplog.set_level("INFO")
    clock = [100.0]
    monkeypatch.setattr("time.monotonic", lambda: clock[0])
    monkeypatch.setattr(sm, "SNAP_MAX_AGE_S", 5.0)
    monkeypatch.setattr(pc, "sample", lambda *a, **k: None)
    al.malloc(3 * MIB), al.free(al.malloc(40 * MIB)), al.free(al.malloc(30 * MIB, pool=KEPT))
    pool = Pool(al)
    monkeypatch.setitem(pp._KEPT, "pass", pool)
    at_pass = []
    for i in range(6):
        al.free(al.malloc(4096))                                               # the request's arrival
        n = al.walks
        c = cf.streams_sample(torch, 0, 0)
        assert pp._pool_snapshot(pool) == al.list(KEPT)                        # one walk of the stand-in is this comparison's own
        at_pass.append(al.walks - n - 1)
        assert {k: c[k] for k in FIELDS if k not in ("private_free",)} == {k: v for k, v in fresh(al).items() if k != "private_free"}
        cf.STREAMS["idle_due"] = True                                          # what decide() leaves
        b, k = al.malloc((3 + i) * MIB), al.malloc((5 + i) * MIB, pool=KEPT)   # the pass, in the general and in the pass pool
        clock[0] += 0.3
        al.free(b), al.free(k)
        assert cf.streams_idle() is True
        clock[0] += 12.0                                                       # nobody asks
    assert at_pass == [2, 0, 0, 0, 0, 0] and cf.STREAMS["same"] == 5
    al.malloc(3 * MIB)                                                         # something large moved in the pause: a walk, and the line says what
    clock[0] += 12.0
    n = al.walks
    cf.streams_sample(torch, 0, 0)
    assert al.walks == n + 1
    line = [r.getMessage() for r in caplog.records if "CHUNK-FIT STREAMS" in r.getMessage()][-1]
    assert "still current 5x (moved since the idle one: allocation/large_pool +1 -0" in line, line


def test_small_blocks_leave_the_list_as_it_is_but_for_their_own_segments(al):
    al.malloc(3 * MIB), al.free(al.malloc(9 * MIB, LANE))
    keep = [al.malloc(256 * 1024) for _ in range(3)]
    a = cf.streams_sample(torch, 0, 0, now=10.0, log=False)
    al.free(keep.pop()), al.malloc(64 * 1024)
    b = cf.streams_sample(torch, 0, 0, now=20.0, log=False)
    assert b is a
    small = sum(x["size"] for s in al.segs if s["small"] for x in s["blocks"])
    want = fresh(al)
    assert small == 2 * MIB and all(abs(b[k] - want[k]) <= small for k in ("own_split", "own_whole", "other_whole", "other_split"))
    for _ in range(8):
        al.malloc(256 * 1024)                                                  # a second segment of the small pool: the reserved bytes moved
    assert cf.streams_sample(torch, 0, 0, now=30.0, log=False) is not a


def test_the_direct_read_serves_the_next_readers_and_wakes_no_second_walk(al, monkeypatch):
    kicks = []
    monkeypatch.setattr(sm, "SNAP_MAX_AGE_S", 5.0)
    monkeypatch.setattr(sm, "_kick", lambda job, src, after_s=None: kicks.append((job, src)))
    al.malloc(3 * MIB)
    segs, how = sm.segments(torch)
    assert how == "fast" and not sm.LAST.want_snap and not kicks
    assert sm.segments(torch) == (segs, "same")
    al.malloc(3 * MIB)
    assert sm.segments(torch)[1] == "kept"                                     # moved, but as young as a side list may be: the old rule
    assert sm.segments(torch, max_age_s=-1.0)[1] == "fast"
    al.malloc(3 * MIB)
    sm.invalidate("map")
    assert sm.segments(torch)[1] == "fast"                                     # a mapping changed: no young list
    assert cf.resident_cache_free_bytes(min_block=1, device=0, stream=OWN) == 11 * MIB   # 20 MiB made, 9 in use


def test_the_kept_pool_is_listed_once_a_decision(al):
    pool = Pool(al)
    al.free(al.malloc(30 * MIB, pool=KEPT))
    n = al.walks
    a = pp._pool_snapshot(pool)
    assert all(pp._pool_snapshot(pool) is a for _ in range(4)) and al.walks == n + 1
    al.malloc(2 * MIB)
    assert pp._pool_snapshot(pool) == al.list(KEPT) and al.walks == n + 3
    other = Pool(al)                                                           # a new pool under an old id is not the old pool
    m = al.walks
    pp._pool_snapshot(other)
    assert al.walks == m + 1


def run(al, monkeypatch, seed, on):
    """A server's life: decisions, the passes and rounds between them, idle times. -> what every decision said and booked."""
    monkeypatch.setenv("FLLIPER_FORMHP_ALLOC_STAMP", "1" if on else "0")
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_STREAMS_PERIOD_S", "0.0000001")   # a census due at every decision, on both sides
    monkeypatch.setattr(pp, "on", lambda: True)                                # the pass pool runs in the server (the unit conftest has no card)
    for k in list(pp.STATS):
        pp.STATS[k] = 0 if not isinstance(pp.STATS[k], float) else 0.0
    monkeypatch.setattr(pp, "min_rows", lambda: 1)
    monkeypatch.setattr(pp, "planned_form", lambda rows: (1, int(rows)))
    monkeypatch.setattr(cf.PW, "open_watch", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(pc, "sample", lambda *a, **k: None)
    pool = Pool(al)
    pp._KEPT.clear()
    pp._KEPT["pass"] = pool
    pp._LEND["rows_max"] = 8192
    pp._RATIO[:], pp._OUTSIDE[:], pp._WIDEN_RET[:] = [0.2798], [336 * MIB], [1.0]
    pp._FRESH_ROWS[:], pp._FRESH[:] = [4096, 8192], [(4096, 196117, 1300.0), (8192, 154944, 2683.0)]
    pp._CREDIT_CACHE.update(key=None, free=0, whole=0)
    pp.STATS["passes"] = 40
    cf._CEIL_FREE_HIST.clear()
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=K._booking(reserve=0), key="k", boot="b", mem=K.FakeMem(total_mib=32111))
    led.book("plan entries", 26000, "load")                                    # room in the book: the allocator's own figures decide
    vl._CARD["ledger"] = led
    holds = []
    real = vl.hold
    monkeypatch.setattr(vl, "hold", lambda name, mib, **k: (holds.append((name, round(float(mib), 3))), real(name, mib, **k))[1])
    f = cf.ChunkFit(8192, 1)
    f.sample = (8192, 2194 * MIB)
    rng, live, pend, out = random.Random(seed), [], [], []
    al.rng = random.Random(seed + 1)
    for i in range(60):
        rem = rng.choice((1, 25, 129, 835, 4000, 20000, 60000))
        w = f.decide(i + 1, first_rem=rem, more_waiting=rng.random() < 0.2, first_prefix=rng.choice((0, 149056)))
        out.append((w, f._avail, tuple(holds)))
        holds.clear()
        for _ in range(rng.choice((0, 0, 3, 40))):
            al.step(live, pend)
        if rng.random() < 0.5:
            cf.streams_idle()
    return out


@pytest.mark.parametrize("seed", range(6))
def test_width_room_and_booking_are_those_of_a_walk_at_every_decision(al, monkeypatch, seed):
    with monkeypatch.context() as m:
        a = run(al, m, seed, True)
        same, walks_on = int(cf.STREAMS["same"]), al.walks
    al.__init__()
    cf.STREAMS.update(t=-1e18, n=0, us_sum=0.0, last=None, prev={}, same=0, idle_due=False, idle_n=0, idle_key=None)
    sm.LAST.direct = None
    with monkeypatch.context() as m:
        b = run(al, m, seed, False)
    assert a == b
    assert len({x[0] for x in a}) > 2 and any(h for _, _, h in a)              # the decisions differ from one another, and they book
    assert len({x[1] for x in a}) > 20                                         # and the room is the allocator's, not the ledger's ceiling
    assert same > 0 and walks_on < al.walks


def test_mutant_a_list_kept_without_looking_changes_a_decision(al, monkeypatch):
    monkeypatch.setattr(sm, "alloc_stamp", lambda t=None: (1,))
    bad = 0
    for seed in range(6):
        al.__init__()
        sm.LAST.direct = None
        pp._SNAP_MEMO.clear()
        cf.STREAMS.update(t=-1e18, last=None, same=0)
        with monkeypatch.context() as m:
            a = run(al, m, seed, True)
        al.__init__()
        cf.STREAMS.update(t=-1e18, last=None, same=0)
        with monkeypatch.context() as m:
            m.setattr(sm, "alloc_stamp", lambda t=None: None)
            b = run(al, m, seed, False)
        bad += a != b
    assert bad


def test_a_pass_at_the_cap_asks_no_dropped_pool(al, monkeypatch):
    f = cf.ChunkFit(8192, 1)
    asked = []
    monkeypatch.setattr(pp, "drop_credit_bytes", lambda: asked.append(1) or 0)
    want = []
    monkeypatch.setattr(pp, "request_drop", want.append)
    assert f._drop_option(8192, 5000 * MIB, 0, None, 129) == (8192, 0, "") and not asked
    assert f._drop_option(8191, 5000 * MIB, 0, None, 129) == (8191, 0, "") and asked
    assert want == [False, False]                                              # a request of an earlier decision is withdrawn either way


def test_the_idle_hook_is_in_the_schedulers_idle_path():
    import inspect

    from flliper.srt.managers.scheduler import Scheduler

    src = inspect.getsource(Scheduler.on_idle)
    assert "_cf_idle.streams_idle()" in src
    assert src.index("if not self.is_fully_idle():") < src.index("_cf_idle.streams_idle()")
