# SPDX-License-Identifier: Apache-2.0
"""formhp-p0-1107 (Plan 5K P0 (1)): DENSECLOCK and the GRAPHCLOCK marks are read from %globaltimer STAMPS inside the C++ RUN.

230v5l: in the RUN the event nodes of the verify graph are re-recorded by every one of 64+ back-to-back replays, a sample read later is always stale
(``FORMHP-DENSECLOCK samples=0 stale=8``, GRAPHCLOCK ``marks=0/8``). Now a mark is a one-thread stamp kernel node writing its %globaltimer ns into a table
slot; the table rides the RUN ring (D2H behind the replay, stream-ordered, a round stamp per slot) and the consumer reads the segments from the COPIED
stamps. CPU only: the stamp kernel is replaced by a fake clock writing the same table, the ring by the test's ``_land``."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_denseclock as dc
from flliper.srt import formhp_graphclock as gc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

GDN = {"hc_attn": 10, "block": 40, "hc_mlp": 12, "route": 6, "shared": 9, "prep": 5, "moe": 30, "hc_comb": 3}
ATTN = {"hc_attn": 10, "block": 60, "hc_mlp": 12, "route": 6, "shared": 9, "prep": 5, "moe": 30, "hc_comb": 3}
KINDS = ["gdn", "gdn", "gdn", "attn", "gdn", "gdn", "gdn", "attn"]


class Dev:
    """A fake card: a %globaltimer clock in ns and the stamp tables the stamp kernels write."""

    def __init__(self):
        self.ns = 1_000_000_000

    def tick(self, us):
        self.ns += int(us * 1000)


@pytest.fixture
def dev():
    yield Dev()
    dc._ARMED = None


def _dense(dev):
    d = dc.DenseClock(cuda=False, stamp_fn=lambda slot: None)
    d._stamp_fn = lambda slot: d.table.__setitem__(slot, dev.ns)   # the stamp kernel: %globaltimer -> table[slot]
    d.host = torch.zeros_like(d.table)                             # the host mirror (the RUN ring slot / the replay's post-copy lands here)
    return d


def _capture(d, dev, kinds=KINDS):
    d.arm()
    for i, kind in enumerate(kinds):
        sp = GDN if kind == "gdn" else ATTN
        dc.dense_mark("in", i, kind)
        for seg in dc.SEGMENTS:
            dev.tick(sp[seg])
            dc.dense_mark(seg)
        dev.tick(1000)
    d.disarm()


def test_a_stamp_sample_prices_the_segments_like_the_event_sample_did(dev):
    d = _dense(dev)
    _capture(d, dev)
    d.host.copy_(d.table)                                          # the copy behind the replay
    assert d.read_sample(True) is True
    assert d.flush().count("src=stamp") == 1
    d2 = _dense(dev)
    _capture(d2, dev)
    d2.host.copy_(d2.table)
    d2.read_sample(True)
    line = d2.flush()
    assert "gdn_block_us=40.0/40.0" in line and "attn_block_us=60.0/60.0" in line and "gdn_moe_us=30.0/30.0" in line
    assert "gdn_dense_us=" in line and "stale=0" in line and "samples=1" in line


def test_a_later_replay_does_not_make_a_stamp_sample_stale(dev):
    """The event sample was stale as soon as another replay launched (``valid`` False); the stamps are copies of their own replay."""
    d = _dense(dev)
    _capture(d, dev)
    d.host.copy_(d.table)
    assert d.read_sample(False) is True                            # 'a later replay was launched' -- irrelevant for a copy
    assert "stale=0" in d.flush()


def test_an_unwritten_stamp_is_invalid_not_priced(dev):
    d = _dense(dev)
    _capture(d, dev)
    d.host.copy_(d.table)
    d.host[5] = 0
    assert d.read_sample(True) is False
    assert "invalid=1" in d.flush()


def test_a_backwards_chain_is_invalid(dev):
    d = _dense(dev)
    _capture(d, dev)
    d.host.copy_(d.table)
    d.host[7] = d.host[3]
    assert d.read_sample(True) is False


def test_the_chain_longer_than_the_table_is_counted_and_named(dev):
    d = _dense(dev)
    d.mode, d.explicit = "all", ()
    _capture(d, dev, kinds=["gdn"] * 30)                           # 30 layers x 9 marks > 255 slots
    assert d.stamp_overflow > 0
    d.host.copy_(d.table)
    assert d.read_sample(True) is True
    assert f"stamp_overflow={d.stamp_overflow}" in d.flush()


def test_the_card_less_stand_in_times_the_chain_with_perf_counter(monkeypatch):
    t = [100.0]
    monkeypatch.setattr(dc.time, "perf_counter", lambda: t[0])
    d = dc.DenseClock(cuda=False)
    assert d.stamp is False and d.table is None
    d.arm()
    dc.dense_mark("in", 2, "gdn")
    t[0] += 1e-5
    dc.dense_mark("hc_attn")
    d.disarm()
    assert d.read_sample(False) is False                           # a later replay re-recorded the events: stale, as before
    assert d.read_sample(True) is True
    line = d.flush()
    assert "stale=1" in line and "src=event" in line and "samples=1" in line


# ---- GRAPHCLOCK marks from stamps -----------------------------------------------------------------------------------------------------
def test_mark_segments_from_stamps():
    t = [0] * gc.STAMP_SLOTS
    base = 5_000_000_000
    for i, n in enumerate(("start", "l0", "lend", "end")):
        t[gc.STAMP_MARK_SLOT[n]] = base + i * 1_000_000
    m = gc.stamp_marks_segments(t)
    assert m == {"head": 1.0, "moe_ev": 1.0, "tail": 1.0}          # launch / post: ABSENT in a RUN, not zero
    for i, n in enumerate(("t_loop", "t_mix", "t_lmhead")):
        t[gc.STAMP_MARK_SLOT[n]] = base + 2_000_000 + (i + 1) * 200_000
    m = gc.stamp_marks_segments(t)
    assert set(gc.TAIL_TERMS) <= set(m) and abs(sum(m[k] for k in gc.TAIL_TERMS) - m["tail"]) < 1e-9
    t[gc.STAMP_MARK_SLOT["l0"]] = 0
    assert gc.stamp_marks_segments(t) is None
    t[gc.STAMP_MARK_SLOT["l0"]] = base - 1
    t[gc.STAMP_MARK_SLOT["start"]] = base
    assert gc.stamp_marks_segments(t) is None


def _run_clock(dev, every=2, per_line=2, layers=3):
    import test_formhp_graphclock_1026 as base

    lines, dlines = [], []
    clk = gc.FormhpGraphClock(layers, "cpu", every=every, per_line=per_line, rank=0, emit=lines.append)
    clk.dense = _dense(dev)
    clk.dense.emit = dlines.append
    n = clk.RUN_RING
    clk.mark_trace = torch.zeros(gc.STAMP_SLOTS, dtype=torch.int64)
    clk._h_m = torch.zeros(gc.STAMP_SLOTS, dtype=torch.int64)
    clk._run_ring = {"x": torch.zeros((n,) + tuple(clk.xchg_trace.shape), dtype=torch.int64),
                     "d": torch.zeros((n,) + tuple(clk.door_trace.shape), dtype=torch.int64), "h": None,
                     "m": torch.zeros((n,) + tuple(clk.mark_trace.shape), dtype=torch.int64),
                     "t": torch.zeros((n,) + tuple(clk.dense.table.shape), dtype=torch.int64),
                     "st": torch.full((n,), -1, dtype=torch.int64)}
    return clk, lines, dlines, base


def _land(clk, er, X, D):
    s = er % clk.RUN_RING
    clk._run_ring["x"][s].copy_(X)
    clk._run_ring["d"][s].copy_(D)
    clk._run_ring["m"][s].copy_(clk.mark_trace)
    clk._run_ring["t"][s].copy_(clk.dense.table)
    clk._run_ring["st"][s] = er


def _capture_all(clk, dev):
    """The verify capture: GRAPHCLOCK marks + the dense marks, each writing its stamp."""
    base_ns = dev.ns
    clk.dense.arm()
    for name in ("start", "l0", "lend", "end"):
        clk.mark_trace[gc.STAMP_MARK_SLOT[name]] = dev.ns
        dev.tick(300)
    for name in ("t_loop", "t_mix", "t_lmhead"):
        clk.mark_trace[gc.STAMP_MARK_SLOT[name]] = base_ns + 900_000 + 50_000 * len(name)
    clk.mark_trace[gc.STAMP_MARK_SLOT["end"]] = dev.ns + 5_000_000
    for i, kind in enumerate(KINDS):
        sp = GDN if kind == "gdn" else ATTN
        dc.dense_mark("in", i, kind)
        for seg in dc.SEGMENTS:
            dev.tick(sp[seg])
            dc.dense_mark(seg)
    clk.dense.disarm()


def test_the_run_reads_dense_and_marks_from_the_ring_slot(dev):
    clk, lines, dlines, base = _run_clock(dev)
    _capture_all(clk, dev)
    X, D = base._table(3)
    for er in range(100, 104):                                     # protocol rounds 40..43 -> samples at 40 and 42
        _land(clk, er, X, D)
        clk.run_sample(er, round_no=er - 60)
    assert len(lines) == 1 and len(dlines) >= 1, (lines, dlines)
    kv = gc.parse_clock_line(lines[0])
    assert kv["marks"] == "2/2", lines[0]                           # before: marks=0/8
    assert kv["launch_ms"] == "-" and kv["post_ms"] == "-" and kv["head_ms"] != "-" and kv["tail_ms"] != "-"
    dline = [x for x in dlines if x.startswith("FORMHP-DENSECLOCK ")][0]
    assert "samples=2" in dline and "stale=0" in dline and "src=stamp" in dline and "gdn_block_us=40.0/40.0" in dline   # before: samples=0 stale=8


def test_mutant_the_dense_line_is_missing_in_the_run(dev):
    """The acceptance mutant: with the dense stamps not read in a RUN (the old behaviour) the test must go red."""
    clk, lines, dlines, base = _run_clock(dev)
    _capture_all(clk, dev)
    clk.dense.read_sample = lambda valid: False                    # the mutant: the reader does not take the ring slot
    X, D = base._table(3)
    for er in range(100, 104):
        _land(clk, er, X, D)
        clk.run_sample(er, round_no=er - 60)
    dline = [x for x in dlines if x.startswith("FORMHP-DENSECLOCK ")]
    with pytest.raises(AssertionError):
        assert dline and "samples=2" in dline[0]


def test_a_torn_slot_is_refused_for_the_stamps_too(dev):
    clk, lines, dlines, base = _run_clock(dev, per_line=1)
    _capture_all(clk, dev)
    X, D = base._table(3)
    _land(clk, 100, X, D)
    clk._run_ring["st"][100 % clk.RUN_RING] = 84
    clk.run_sample(100, round_no=40)
    assert clk.dense.stamp_reads == 0 and gc.parse_clock_line(lines[0])["run_torn"] == "1"


def test_engine_ops_carry_the_stamp_tables(dev):
    from flliper.srt.speculative import formhp_round_loop as rl

    clk, _l, _d, _b = _run_clock(dev)
    clk.cuda = True
    ops, keep = clk.run_engine_ops()
    names = [o.name for o in ops]
    assert names == ["gclk.run.x", "gclk.run.d", "gclk.run.m", "gclk.run.t", "gclk.run.stamp"]
    m, t = ops[2], ops[3]
    assert m.n == gc.STAMP_SLOTS * 8 and t.n == dc.STAMP_SLOTS * 8 and t.kind == rl.OP_D2H and t.flags & rl.F_RING_A
    assert t.b == clk.dense.table.data_ptr() and t.a == clk._run_ring["t"].data_ptr()


def test_the_python_replay_copies_the_stamps_behind_its_replay():
    import inspect

    src = inspect.getsource(gc.FormhpGraphClock.after_replay)
    assert "self._copy_stamps(non_blocking=True)" in src and src.index("_copy_stamps") < src.index("done.record()")


def test_there_is_no_switch_and_no_event_path_on_a_card():
    """Stamps replace the event nodes completely (formhp-p0-1107, review 07.11.): no FLLIPER_FORMHP_CLOCK_STAMP, no stamp_from_env, no CUDA-event branch in DenseClock;
    without a card (the unit tests' stand-in) the chain is timed with perf_counter."""
    import inspect

    from flliper.srt.environ import envs

    assert not hasattr(dc, "stamp_from_env") and not hasattr(envs, "FLLIPER_FORMHP_CLOCK_STAMP")
    src = inspect.getsource(dc.DenseClock)
    assert "torch.cuda.Event" not in src and "elapsed_time" not in src and "CLOCK_STAMP" not in inspect.getsource(gc)
    assert dc.DenseClock(cuda=False).stamp is False
