# SPDX-License-Identifier: Apache-2.0
"""formhp-runstall-1108: the in-RUN idle classifier and the FORMHP-RUNSTALL instrument.

230v7t: FORMHP-HOSTIDLE rest_ms was 0 in EVERY line and DECODEOWN bp_ms_per_min p50 26309 -- the recorded body segments carry trace tag =
their segment number (formhp_round_record._end_seg), so seg1 / seg2 overwrote the back-pressure / lag spins' stamps and every lag wait read
as back-pressure. The RUN program now clears the reserved tags on body ops, the op ahead of the bp spin carries TAG_PRE (bp = t_bp - t_pre),
a card-side idle (the lag spin waited) is ``cardside``, and each in-RUN idle above the threshold is one rate-capped FORMHP-RUNSTALL line.
HostSim (CPU): the real C++ engine on a simulated in-order stream."""

from __future__ import annotations

import logging
import sys
import time
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402

ROWS, BLOCK = 2, 8
LOGGER = "flliper.srt.speculative.formhp_round_run"


@pytest.fixture(scope="module")
def L():
    return rl.lib()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    for k in ("FLLIPER_FORMHP_CXXRUN_CARDSTAMP", "FLLIPER_FORMHP_RUNSTALL", "FLLIPER_FORMHP_RUNSTALL_MS", "FLLIPER_FORMHP_RUNSTALL_PER_MIN"):
        monkeypatch.delenv(k, raising=False)
    rr._STAMPS.clear()
    rr._LAST_END["ns"] = None
    rr.RUNSTALL.clear()
    rr.RUNSTALL.update(rr._runstall_cfg())
    rr._SAID.clear()
    yield
    rr._STAMPS.clear()
    rr.RUNSTALL.clear()
    rr.RUNSTALL.update(rr._runstall_cfg())


def _tr(pre_ms, bp_ms, lag_ms, spin_ms, wall_ms=None, host_ms=0.3):
    """A trace stand-in: tag_ns are op END times from the round begin (ns)."""
    tags = [0] * rl.MAX_TAGS
    tags[rr.TAG_PRE], tags[rr.TAG_BP], tags[rr.TAG_LAG] = int(pre_ms * 1e6), int(bp_ms * 1e6), int(lag_ms * 1e6)
    w = wall_ms if wall_ms is not None else lag_ms + 0.5
    return types.SimpleNamespace(tag_ns=tags, spin_ns=int(spin_ms * 1e6), wall_ns=int(w * 1e6), host_ns=int(host_ms * 1e6), round=0, t_begin_ns=0)


# -- the classifier on traces ------------------------------------------------------------------------------------------------------------
def test_spin_split_and_classes():
    # lag spin waited 20 ms, the bp spin returned at once: the card published late -> cardside (old classifier on clean tags: rest)
    t = _tr(1.0, 1.0001, 21.0, 20.0001)
    bp, lag, after = rr.spin_split(t)
    assert bp == pytest.approx(0.0001, abs=1e-6) and lag == pytest.approx(19.9999, abs=1e-3) and after == pytest.approx(0.0, abs=1e-3)
    assert rr.classify_idle(t) == "cardside"
    # the bp spin itself waited 100 ms, the lag spin not (the publish came during the bp wait) -> bp
    t = _tr(1.0, 101.0, 101.0005, 100.0005)
    assert rr.spin_split(t)[0] == pytest.approx(100.0, abs=1e-3) and rr.classify_idle(t) == "bp"
    # both waited: the bp wait ended before the card was free -> cardside, not bp
    assert rr.classify_idle(_tr(1.0, 31.0, 51.0, 50.0)) == "cardside"
    # a spin behind the lag spin (body / gate) -> bodyspin
    t = _tr(1.0, 1.0001, 1.0002, 5.0)
    assert rr.spin_split(t)[2] == pytest.approx(4.9998, abs=1e-3) and rr.classify_idle(t) == "bodyspin"
    # nothing waited: the host issued late -> rest
    assert rr.classify_idle(_tr(1.0, 1.0001, 1.0002, 0.0002)) == "rest"
    # qwen-1224, start 16f: 644 ms at the back-pressure spin, then 4 us on the way through the lag spin -- the host did not keep up, the card waited for nothing of its own
    assert rr.classify_idle(_tr(1.0, 645.43, 645.434, 644.434)) == "bp"
    assert rr.classify_idle(_tr(1.0, 1.0005, 1.0045, 0.0045)) == "cardside"                # (without such a nap 4 us are a wait, as before)


def test_legacy_trace_without_pre_keeps_the_old_formula():
    t = types.SimpleNamespace(tag_ns=[0, 1_000_000, 4_000_000] + [0] * 13, spin_ns=5_000_000)
    assert rr.bp_wait_ms(t) == pytest.approx(2.0)          # spin 5 ms - lag spin (4 - 1) ms, as test_formhp_cxxrun_s45 pins it


def test_the_collision_mutant_reads_a_lag_wait_as_bp():
    """The 230v7t signature: a body segment tagged 1 / 2 ends after the lag spin -> t_lag - t_bp = two graph launches. The new program never
    lets that happen (stripped tags); a trace that had it would read as the old bp -- documented here as the defect's shape."""
    tags = [0] * rl.MAX_TAGS
    tags[rr.TAG_BP], tags[rr.TAG_LAG] = 21_300_000, 21_310_000        # seg1 / seg2 launch ends, 10 us apart
    t = types.SimpleNamespace(tag_ns=tags, spin_ns=20_000_000)
    assert rr.bp_wait_ms(t) > 19.0                                    # the whole lag wait as "back-pressure"


# -- the program: tags --------------------------------------------------------------------------------------------------------------------
class _Card:
    """A sim card: a COMMIT stand-in whose apply op (behind the gate, ahead of the begin stamp -- where production queues the map snapshot
    H2D + the GL-1 stream waits) stalls the stream on chosen rounds = card-side idle; then a body of two recorded 'segments' carrying
    tags 1 and 2 (as formhp_round_record does), then the ring copies + seq word."""

    def __init__(self, L, gpu_s, stall_at=(), stall_s=0.0):
        from flliper.srt.speculative import formhp_cxx_tail as ct

        self.ring = ct.ResultRing(block=BLOCK, ring=8, backend="mmap")
        self.drv = rl.HostSimDriver()
        self.eng = rl.Engine(self.drv, ring=8, L=L, spin_timeout_ns=int(10e9))
        self.out = torch.zeros(ROWS * BLOCK, dtype=torch.int64)
        self.commit = torch.ones(ROWS, dtype=torch.int32)
        self.bonus = torch.zeros(ROWS, dtype=torch.int32)
        self.nsl = torch.zeros(ROWS, dtype=torch.int64)
        self.k = 0
        self.stall_at, self.stall_s = set(stall_at), stall_s

        def _pre():
            self.k += 1
            if self.k in self.stall_at:
                time.sleep(self.stall_s)

        stall = rl.Op(rl.OP_GRAPH, a=self.drv.register(_pre), name="sim.commit_apply")
        self.cm = types.SimpleNamespace(host_op=lambda: rl.Op(rl.OP_NOP, name="sim.commit"), apply_op=lambda: stall, events=lambda: [],
                                        pending=lambda: False, _keep={("ret", 3): 1}, keep_peak=1)
        seg1 = self.drv.register(lambda: time.sleep(gpu_s))
        seg2 = self.drv.register(lambda: None)
        self.body = ([rl.Op(rl.OP_GRAPH, a=seg1, name="rec.seg1", tag=1), rl.Op(rl.OP_GRAPH, a=seg2, name="rec.seg2", tag=2)]
                     + self.ring.ops(self.out, self.commit, self.bonus, self.nsl, ROWS))

    def close(self):
        self.eng.close()
        self.ring.close()


def test_install_clears_reserved_tags_and_tags_the_op_ahead_of_bp(L):
    c = _Card(L, 0.0)
    try:
        drv = rr.RunDriver(c.eng, c.ring, rows=ROWS, block=BLOCK, on_round=lambda o: None, L=L, lag=2)
        p = drv.install(0, c.body, pre=[rl.Op(rl.OP_NOP, name="pre.tagged", tag=2)])
        names = [op.name for op in p.ops]
        i_bp = names.index("run.backpressure")
        assert p.ops[i_bp].tag == rr.TAG_BP and p.ops[i_bp + 1].tag == rr.TAG_LAG
        assert p.ops[i_bp - 1].name == rr.PAUSE_OP and p.ops[i_bp - 1].tag == rr.TAG_PRE   # no commit: the pause is the op ahead
        own = {i_bp - 1, i_bp, i_bp + 1}
        assert all(op.tag not in rr.RESERVED_TAGS for i, op in enumerate(p.ops) if i not in own)
        assert drv.tags_stripped == 3                                       # pre (2) + seg1 (1) + seg2 (2)
        assert [op.tag for op in c.body[:2]] == [1, 2]                      # the recording's own ops are untouched (copies)
    finally:
        c.close()


def _run(L, monkeypatch, caplog, gpu_s, host_s, stall_at=(), stall_s=0.0, rounds=28):
    got = []
    real = rr.HOSTIDLE.exact
    monkeypatch.setattr(rr.HOSTIDLE, "exact", lambda bs, card, idle, kind: (got.append((card, idle, kind)), real(bs, card, idle, kind)))
    c = _Card(L, gpu_s, stall_at, stall_s)
    caplog.set_level(logging.INFO, logger=LOGGER)
    try:
        drv = rr.RunDriver(c.eng, c.ring, rows=ROWS, block=BLOCK, on_round=lambda o: time.sleep(host_s), L=L, lag=2)
        assert drv.stamps is not None
        drv.commit = c.cm
        p = drv.install(0, c.body)
        i_bp = [op.name for op in p.ops].index("run.backpressure")
        assert p.ops[i_bp - 1].name == "sim.commit" and p.ops[i_bp - 1].tag == rr.TAG_PRE     # with a commit, its host op is the op ahead of bp
        assert drv.start(0, 10, grant=rounds)
        drv.finish()
    finally:
        c.close()
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-RUNSTALL rank=")]
    return got, lines


def test_card_side_stall_is_cardside_not_bp_and_gets_one_line(L, monkeypatch, caplog):
    got, lines = _run(L, monkeypatch, caplog, gpu_s=0.006, host_s=0.0, stall_at=(9, 17), stall_s=0.09)
    big = [(i, k) for _c, i, k in got if i is not None and i > 50.0]
    assert len(big) == 2, got
    assert all(k == "cardside" for _i, k in big), big                 # the old classifier said "bp" here (the tags of seg1 / seg2)
    assert sum(1 for _c, i, k in got if i is not None and k == "bp") == 0
    assert len(lines) == 2
    ln = lines[0]
    for key in ("kind=cardside", " bs=2 ", "spin_ms=", "bp_ms=", "lag_ms=", "after_lag_ms=", "host_ms=", "commit_open=", "inflight=",
                "consume_gap_ms=", "swap=", "runstalls=1", "commit_open=ret:1,lend:0,peak:1"):
        assert key in ln, (key, ln)
    assert any(r.getMessage().startswith("FORMHP-RUNSTALL ON") for r in caplog.records)


def test_true_back_pressure_stays_bp(L, monkeypatch, caplog):
    got, _lines = _run(L, monkeypatch, caplog, gpu_s=0.004, host_s=0.014)
    idles = [(i, k) for _c, i, k in got if i is not None]
    tail = idles[len(idles) // 2:]                                     # after the ring filled
    assert sorted(i for i, _k in tail)[len(tail) // 2] > 5.0
    assert sum(1 for _i, k in tail if k == "bp") >= len(tail) // 2


def test_switch_off_writes_no_line_but_keeps_the_classes(L, monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_RUNSTALL", "0")
    rr.RUNSTALL.clear()
    rr.RUNSTALL.update(rr._runstall_cfg())
    got, lines = _run(L, monkeypatch, caplog, gpu_s=0.006, host_s=0.0, stall_at=(9,), stall_s=0.09)
    assert lines == []
    assert [k for _c, i, k in got if i is not None and i > 50.0] == ["cardside"]
    assert any(r.getMessage().startswith("FORMHP-RUNSTALL OFF") for r in caplog.records)


# -- the rate cap, the side context, the HOSTIDLE line -------------------------------------------------------------------------------------
class _Eng:
    def next_round(self):
        return 107


def _bare_driver():
    d = rr.RunDriver.__new__(rr.RunDriver)
    d.rank, d.rows, d.running, d.engine = 0, 3, (0, 90), _Eng()
    d.consumed = types.SimpleNamespace(value=101)
    d.ring = types.SimpleNamespace(ring=64)
    d.commit = types.SimpleNamespace(_keep={("ret", 4): 1, ("ret", 5): 1, ("lend", 9): 1}, keep_peak=7)
    return d


def test_rate_cap_counts_the_rest_and_writes_a_summary(monkeypatch, caplog):
    monkeypatch.setitem(rr.RUNSTALL, "per_min", 3)
    clock = [1000.0]
    monkeypatch.setattr(rr.time, "monotonic", lambda: clock[0])
    caplog.set_level(logging.INFO, logger=LOGGER)
    d = _bare_driver()
    t = _tr(1.0, 1.0001, 141.0, 140.0, wall_ms=141.6)
    for _ in range(10):
        d._runstall(100, t, 130.0, 20.0, "cardside", 0.0)
    msgs = [r.getMessage() for r in caplog.records]
    assert sum(m.startswith("FORMHP-RUNSTALL rank=") for m in msgs) == 3
    assert rr.RUNSTALL["dropped"] == 7 and rr.RUNSTALL["n"] == 10
    clock[0] += 61.0
    d._runstall(120, t, 130.0, 20.0, "cardside", 0.0)
    msgs = [r.getMessage() for r in caplog.records]
    summ = [m for m in msgs if m.startswith("FORMHP-RUNSTALL SUMMARY")]
    assert len(summ) == 1 and "dropped=7" in summ[0] and "stalls=10" in summ[0]
    ln = [m for m in msgs if m.startswith("FORMHP-RUNSTALL rank=")][0]
    assert "commit_open=ret:2,lend:1,peak:7" in ln and "inflight=6" in ln and "run_round=10" in ln and "post_lag_ms=0.60" in ln
    assert "runstall_by=cardside:" in rr.runstall_str()


def test_side_context_reads_consumer_gap_and_swap_job(monkeypatch):
    sc = types.ModuleType("flliper.srt.layers.moe.formhp_swap_cascade")
    sc._INSTALLED = types.SimpleNamespace(state="staging_up", job=types.SimpleNamespace(room="back"), _in_commit=False)
    monkeypatch.setitem(sys.modules, "flliper.srt.layers.moe.formhp_swap_cascade", sc)
    do = types.ModuleType("flliper.srt.speculative.formhp_decodeown")
    do.RUN_LIVE = {"st": types.SimpleNamespace(_t_last_consume=time.perf_counter() - 0.25)}
    monkeypatch.setitem(sys.modules, "flliper.srt.speculative.formhp_decodeown", do)
    s = rr._runstall_side()
    assert "swap=staging_up/back" in s
    gap = float(s.split("consume_gap_ms=")[1].split()[0])
    assert 240.0 <= gap <= 2000.0


def test_hostidle_line_appends_new_fields_and_idle_holds_them():
    h = rr.HostIdle()
    ln = None
    kinds = ["cardside", "bodyspin", "rest", "bp"]
    for i in range(rr.HostIdle.EVERY):
        h.exact(4, 30.0, 1.0, kinds[i % 4])
        ln = h.round(4, 31.0, None, 0.0, 0.0)
    assert ln is not None
    for key in ("bp_ms=0.25", "pause_ms=0.00", "rest_ms=0.25", "rungap_ms=0.00", "cardside_ms=0.25", "bodyspin_ms=0.25", "idle_ms=1.00", "runstalls="):
        assert key in ln, (key, ln)
