"""formhp-pf2b-vorrat-1123 (56) -- plan step 4 (first part): the 5090's stream reads the expert records with a reader of its own, out of the page cache.

Z1B80: 87 % of the stream = fetching the records on the host side ("pre=104565 get=156002" of "ms=300669"); the NVMe is saturated at 3.3-3.4 GB/s
(formhp_formstore), the page cache gives 14-17 GiB/s (measured on the host 23.11.). Nothing is pinned or booked for it (the RAM condition).

(1) get_many reads the right record bytes into staging slots; a bad / unknown key is None; the views stay valid until released;
(2) a staging slot is used again only after the copies out of it completed (the caller's event is waited for) -- never while held;
(3) a warmed layer is read through the buffered descriptor, every other one O_DIRECT;
(4) warm: the layers in their order as far as MemAvailable less the margin holds, a layer is warm when its region was read whole; the switch off = none;
(5) for_store: one reader per form file and process; the switch off = the shared ring.
"""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_pf2b_formdirect as FD  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

L, E, STRIDE, REC, OFF = 4, 6, 4096, 3000, 8192


def _byte(l, e):
    return (l * 16 + e + 1) & 0xFF


@pytest.fixture()
def form(tmp_path, monkeypatch):
    monkeypatch.delenv(FD.ENV, raising=False)
    monkeypatch.delenv(FD.ENV_WARM, raising=False)
    monkeypatch.setenv(FD.ENV_AHEAD, "1")            # (64): read-ahead is OFF by default (no gain in three device runs); these tests cover its switch-on form
    FD.reset_for_tests()
    p = tmp_path / "form.bin"
    with open(p, "wb") as f:
        f.write(b"\0" * OFF)
        for l in range(L):
            for e in range(E):
                f.write(bytes([_byte(l, e)]) * STRIDE)
    yield str(p)
    FD.reset_for_tests()


class Spy:
    """The reads by descriptor: which descriptor served which offset."""

    def __init__(self):
        self.reads = []

    def __call__(self, fd, bufs, off):
        self.reads.append((fd, off, sum(len(b) for b in bufs)))
        return os.preadv(fd, bufs, off)


def _direct(path, slots=4, spy=None, direct_fd=True):
    def opener(p, flags):
        if flags & getattr(os, "O_DIRECT", 0):
            if not direct_fd:
                raise OSError("no O_DIRECT here")
            return os.open(p, os.O_RDONLY)          # the test file system need not support O_DIRECT: a second plain descriptor stands for it
        return os.open(p, flags)

    return FD.FormDirect(path, OFF, STRIDE, REC, L, E, bad=[(1, 2)], slots=slots, readers=2, open_fn=opener, pread_fn=spy or os.preadv)


class Ev:
    def __init__(self):
        self.waited = 0

    def synchronize(self):
        self.waited += 1


def test_1_the_records_come_out_of_the_file_into_staging_slots(form):
    d = _direct(form)
    recs = d.get_many([(0, 0), (3, 5), (1, 2), (9, 0)])
    assert recs[2] is None and recs[3] is None                      # a bad record, an unknown layer
    assert tuple(recs[0].shape) == (REC,) and recs[0].dtype == torch.uint8
    assert bool((recs[0] == _byte(0, 0)).all()) and bool((recs[1] == _byte(3, 5)).all())
    assert d.stats["records"] == 2 and d.stats["bad"] == 2 and len(d.held) == 2
    d.release_now(0, 0)
    d.release_now(3, 5)
    assert not d.held and len(d.free) == 4
    assert d.has(0, 0) and not d.has(1, 2) and not d.has(4, 0) and not d.has(0, 6)


def test_2_a_slot_is_used_again_only_after_its_copies_completed(form):
    d = _direct(form, slots=4)
    ev1, ev2 = Ev(), Ev()
    a = d.get_many([(0, 0), (0, 1)])
    for e in (0, 1):
        d.release_after(0, e, ev1)                                  # one wave's copies: ONE event frees both slots
    b = d.get_many([(0, 2), (0, 3)])
    for e in (2, 3):
        d.release_after(0, e, ev2)
    assert ev1.waited == 0 and len(d.pending) == 2 and not d.free
    assert bool((a[0] == _byte(0, 0)).all()) and bool((b[1] == _byte(0, 3)).all())       # wave 1 still valid: nothing reused yet
    c = d.get_many([(0, 4)])                                       # no free slot: the OLDEST copies are waited for, their two slots come back
    assert ev1.waited == 1 and ev2.waited == 0 and d.stats["slot_waits"] == 1
    assert bool((c[0] == _byte(0, 4)).all()) and len(d.free) == 1
    d2 = _direct(form, slots=2)
    d2.get_many([(0, 0), (0, 1)])
    with pytest.raises(FD.FormDirectError, match="did not release"):
        d2.get_many([(0, 2)])                                      # held and never released: named, not overwritten


def test_3_a_warmed_layer_reads_through_the_page_cache_the_others_o_direct(form):
    spy = Spy()
    d = _direct(form, spy=spy)
    d.cached_layers = frozenset({1})
    d.get_many([(1, 0), (2, 0)])
    by_fd = {fd: off for fd, off, _n in spy.reads}
    assert by_fd[d.fd_buf] == OFF + (1 * E + 0) * STRIDE and by_fd[d.fd_dir] == OFF + (2 * E + 0) * STRIDE
    assert d.stats["cached"] == 1 and d.stats["direct"] == 1
    spy2 = Spy()
    d3 = _direct(form, spy=spy2, direct_fd=False)                   # a file system without O_DIRECT: every layer buffered
    assert d3.fd_dir is None
    d3.get_many([(2, 0)])
    assert spy2.reads[0][0] == d3.fd_buf


def test_4_warm_takes_the_layers_in_order_as_far_as_the_budget_holds(form, monkeypatch):
    spy = Spy()
    d = _direct(form, spy=spy)
    lb = d.layer_bytes()
    assert lb == E * STRIDE
    assert d.warm_plan([2, 0, 1, 3], avail=3 * lb + 100, margin=lb) == ([2, 0], 2 * lb, 3 * lb + 100)     # two layers fit above the margin, in the given order
    assert d.warm_plan([0], avail=None) != ([0], lb, 0)             # MemAvailable is read (this machine's figure)
    assert d.warm([2, 0, 1, 3], avail=3 * lb + 100, margin=lb, wait=True) == 2
    assert d.cached_layers == frozenset({2, 0}) and d.warm_stats["layers"] == 2 and d.warm_stats["bytes"] == 2 * lb
    got = sorted((off, n) for fd, off, n in spy.reads if fd == d.fd_buf)
    for l in (0, 2):                                                # each warmed layer's region was read WHOLE through the buffered descriptor
        a, b = OFF + l * lb, OFF + (l + 1) * lb
        cover = sum(n for off, n in got if a <= off < b)
        assert cover == lb
    assert d.warm([1], avail=0, margin=0, wait=True) == 0 and d.cached_layers == frozenset()   # no budget: nothing warm, every layer O_DIRECT again
    monkeypatch.setenv(FD.ENV_WARM, "0")
    assert d.warm([0, 1], avail=100 * lb, margin=0, wait=True) == 0 and d.cached_layers == frozenset()


def test_5_one_reader_per_form_file_and_the_switch(form, monkeypatch):
    store = types.SimpleNamespace(path=form, data_off=OFF, stride=STRIDE, rec_bytes=REC, L=L, E=E, bad=frozenset())
    d = FD.for_store(store)
    assert d is not None and FD.for_store(store) is d
    assert bool((d.get_many([(2, 3)])[0] == _byte(2, 3)).all())
    d.begin_episode()
    assert d.stats["records"] == 0
    assert "records=0" in d.line() and "warm_layers=0" in d.line()
    assert FD.for_store(types.SimpleNamespace(path="")) is None
    monkeypatch.setenv(FD.ENV, "0")
    assert FD.for_store(store) is None
    assert FD.mem_available_bytes("/nonexistent") is None and (FD.mem_available_bytes() or 0) > 0


def test_6_a_layer_read_ahead_is_taken_over_by_get_many(form):
    """(59) Z1B86: 30.4 of 54.3 s were the stream's reads, issued between the tier calls -- the card computed nothing meanwhile. ``read_ahead`` starts the next
    layer's reads while the current one computes; ``get_many`` takes the slots over and reads only what was not read ahead."""
    spy = Spy()
    d = _direct(form, slots=8, spy=spy)
    assert d.read_ahead([(1, 0), (1, 1), (1, 3), (1, 2), (7, 0)]) == 3          # the bad (1, 2) and the unknown layer are skipped
    assert sorted(d.ahead) == [(1, 0), (1, 1), (1, 3)] and len(d.free) == 5
    assert d.read_ahead([(1, 0), (1, 1)]) == 0                                 # asked again (every block of the layer asks): nothing twice
    recs = d.get_many([(1, 0), (1, 3), (1, 4)])
    assert all(bool((r == _byte(1, e)).all()) for r, e in zip(recs, (0, 3, 4)))
    assert d.stats["ahead"] == 3 and d.stats["ahead_hits"] == 2 and sorted(d.ahead) == [(1, 1)]
    offs = [off for _fd, off, _n in spy.reads]
    assert len(offs) == len(set(offs)) and sum(n for _fd, _off, n in spy.reads) == 4 * STRIDE   # every record was read ONCE: 3 ahead ((1, 0)-(1, 1) as one run) + (1, 4)
    for e in (0, 3, 4):
        d.release_now(1, e)
    # the next layer's read-ahead gives up what was read ahead and never asked for ((1, 1): it became resident / was not routed)
    assert d.read_ahead([(2, 0)]) == 1 and sorted(d.ahead) == [(2, 0)] and d.stats["ahead_dropped"] == 1
    assert len(d.free) == 7
    d.begin_episode()
    assert not d.ahead and len(d.free) == 8                                    # an episode starts with every slot free


def test_7_read_ahead_never_waits_and_gives_way_to_a_record_that_is_asked(form):
    d = _direct(form, slots=2)
    assert d.read_ahead([(0, 0), (0, 1), (0, 3)]) == 2                          # two slots: the third is left to get_many, nobody waits
    ev = Ev()

    class Done(Ev):
        def query(self):
            return True

    class Busy(Ev):
        def query(self):
            return False

    recs = d.get_many([(0, 0), (0, 1)])
    assert bool((recs[1] == _byte(0, 1)).all())
    d.release_after(0, 0, Busy())
    d.release_after(0, 1, Done())
    assert d.read_ahead([(3, 0), (3, 1)]) == 0                                 # the oldest copies have not completed: no slot is taken by force
    assert ev.waited == 0
    d.pending.pop(0)
    d.free.append(0)
    assert d.read_ahead([(3, 0), (3, 1)]) == 2                                 # the completed copies' slot + the freed one
    got = d.get_many([(2, 5)])                                                 # every slot holds a record read ahead: they give way to the one that is asked
    assert bool((got[0] == _byte(2, 5)).all()) and d.stats["ahead_dropped"] == 2


def test_8_consecutive_experts_of_a_layer_are_one_read(form):
    """(60) Z1B88: "page_cache=47290 (121.8 GiB, reader_ms=150654 = 0.8 GiB/s per reader)" -- one read call per record, 465 a layer, each followed by the wait
    for the interpreter lock the computing thread holds. A run of consecutive experts lies stride by stride in the file: ONE vectored read into their slots."""
    spy = Spy()
    d = _direct(form, slots=8, spy=spy)
    recs = d.get_many([(0, 3), (0, 0), (0, 1), (0, 4), (2, 5)])                 # 0-1 and 3-4 are runs, (2, 5) alone
    assert all(bool((r == _byte(l, e)).all()) for r, (l, e) in zip(recs, [(0, 3), (0, 0), (0, 1), (0, 4), (2, 5)]))
    got = sorted((off, n) for _fd, off, n in spy.reads)
    assert got == [(OFF + 0 * STRIDE, 2 * STRIDE), (OFF + 3 * STRIDE, 2 * STRIDE), (OFF + (2 * E + 5) * STRIDE, STRIDE)]     # three reads for five records
    assert d.stats["records"] == 5 and d.stats["reads"] == 3 and "records=5 in 3 reads" in d.line()
    runs = d._runs([((0, e), e) for e in range(6)] + [((1, 0), 6)])
    assert [len(r) for r in runs] == [6, 1]                                    # a run never crosses a layer
    import flliper.srt.formhp_pf2b_formdirect as M

    old = M.RUN_MAX
    try:
        M.RUN_MAX = 4
        assert [len(r) for r in d._runs([((0, e), e) for e in range(6)])] == [4, 2]   # ... and holds at most RUN_MAX records
    finally:
        M.RUN_MAX = old
    for l, e in [(0, 3), (0, 0), (0, 1), (0, 4), (2, 5)]:
        d.release_now(l, e)
    # read ahead in runs as well; a bad record inside a run splits it ((1, 2) is bad)
    spy.reads.clear()
    assert d.read_ahead([(1, 0), (1, 1), (1, 2), (1, 3)]) == 3
    recs = d.get_many([(1, 0), (1, 1), (1, 3)])
    assert all(bool((r == _byte(1, e)).all()) for r, e in zip(recs, (0, 1, 3)))
    assert sorted(n for _fd, _off, n in spy.reads) == [STRIDE, 2 * STRIDE]


def test_9_the_readers_leave_the_scheduler_core(form, monkeypatch):
    """(63) Z1B87-Z1B89: 8 readers ~7 GiB/s in all, 0.8-1.0 per reader -- "FORMHP-BG-PIN thread=scheduler-main tid=1080 pinned cpus=[15, 31]": the pools'
    workers are started by the scheduler thread and inherited its one core. Every reader's first act is the server's own background pin (no nice step)."""
    from flliper.srt import formhp_bg_pin as BP

    pinned = []
    monkeypatch.setattr(BP, "pin_background_thread", lambda name, nice=None: pinned.append((name.rsplit("_", 1)[0], nice)) or "FORMHP-BG-PIN thread=x cpus=[17]")
    d = _direct(form, slots=8)
    d.get_many([(0, 0), (2, 1)])
    assert pinned and all(n == ("pf2b-formdirect", 0) for n in pinned)          # the reading pool's workers, nice 0
    d.warm([0], avail=10 * d.layer_bytes(), margin=0, wait=True)
    assert ("pf2b-formdirect-warm", 0) in pinned                               # the warming pool's workers as well
    monkeypatch.setattr(BP, "pin_background_thread", lambda name, nice=None: (_ for _ in ()).throw(OSError("no")))
    d2 = _direct(form, slots=8)
    assert bool((d2.get_many([(3, 3)])[0] == _byte(3, 3)).all())                # a pin that fails never fails a read


def test_10_read_ahead_is_off_by_default(form, monkeypatch):
    """(64) three device runs with read-ahead (Z1B88 / Z1B89 / Z1B91): the stream's read wait per block 0.94-1.10 s against 0.98 s without (Z1B87); the readers
    are at the machine's copy rate (8.7-9.0 GiB/s into a large buffer, host and container). Default: nothing is read ahead, the staging block is two waves."""
    monkeypatch.delenv(FD.ENV_AHEAD)
    assert not FD.read_ahead_on()
    d = FD.FormDirect(form, OFF, STRIDE, REC, L, E, readers=2)
    assert d.n_slots == 128
    assert d.read_ahead([(0, 0), (0, 1)]) == 0 and not d.ahead and d.stats["ahead"] == 0
    assert bool((d.get_many([(0, 1)])[0] == _byte(0, 1)).all())
    monkeypatch.setenv(FD.ENV_AHEAD, "1")
    assert FD.FormDirect(form, OFF, STRIDE, REC, L, E, readers=2).n_slots == 640
