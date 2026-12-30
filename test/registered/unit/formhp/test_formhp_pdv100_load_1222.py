"""When the two V100 stages compute (formhp_pdv100_load): both at once, the default; stage 2 softly and at half load while stage 1 computes (mode soft);
or never beside it (mode alone).

Both V100s fell off the bus in the first 0.4 s both computed at once with pieces of 29 434 rows (188 overlaps with 8 192 rows had gone well).

Pinned: the mark (a gone process computes nothing), the modes (file over environment over the default), the pauses on a card with a clock of its own (share, ramp, no
idle time alone, a short way from alone to throttled), the REAL two stages on the mailbox (never both in mode alone, both in mode free, every package right in
every mode, a failed pass does not stop stage 1), the planner's price of each mode, stage 2's warm-up after stage 1's. Mutants beside them."""

from __future__ import annotations

import os
import sys
import threading
import time

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_pdv100_proc_1221 as PT  # noqa: E402

from flliper.srt import formhp_pdv100_adopt as AD  # noqa: E402
from flliper.srt import formhp_pdv100_handoff as HO  # noqa: E402
from flliper.srt import formhp_pdv100_load as LO  # noqa: E402
from flliper.srt import formhp_pdv100_plan as P  # noqa: E402
from flliper.srt import formhp_pdv100_proc as PR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

ckpt = PT.ckpt
GONE = 2**22 + 7                                               # beyond pid_max: no such process


class Clock:
    def __init__(self):
        self.t = 100.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += max(float(s), 1e-6)


class Card:
    """A card with a queue: a piece of n rows takes n * us; time passes only where somebody sleeps."""

    def __init__(self, clock, us=3.7):
        self.c, self.us, self.end, self.log = clock, us, 0.0, []

    def queue(self, rows):
        a = max(self.c.t, self.end)
        self.end = a + rows * self.us * 1e-6
        self.log.append((a, self.end, rows))

    def busy(self, a, b):
        return sum(max(0.0, min(y, b) - max(x, a)) for x, y, _n in self.log)


def _rig(tmp_path, clock):
    path = str(tmp_path / "load.mark")
    s1, s2 = (LO.LoadMark(path, r, now=clock.now, sleep=clock.sleep) for r in ("s1", "s2"))
    card = Card(clock)
    return s1, s2, card, LO.Pacer(s2, lambda: card.end, lambda end: clock.t >= end)


def _run(card, pace, rows, full, at=None):
    """``rows`` of work in pieces, as block_forward does it; ``at`` = {rows done: call}."""
    a = 0
    while a < rows:
        for k in [k for k in (at or {}) if a >= k]:
            at.pop(k)()
        n = min(rows - a, pace.rows(full))
        assert 1 <= n <= full
        card.queue(n)
        pace.after()
        a += n


# -- the mark and the modes -----------------------------------------------------------------------------------------------------------------------
def test_the_mark_and_a_process_that_is_gone(tmp_path):
    c = Clock()
    s1, s2, _card, _p = _rig(tmp_path, c)
    assert not s2.peer_computes() and not s1.peer_computes()
    s1.compute(True)
    assert s2.peer_computes() and not s1.peer_computes()
    LO._REC.pack_into(s1.m, 0, GONE, 1, 0, 0)                   # stage 1's process died in the middle of a pass
    c.t += 5
    assert not s2.peer_computes()
    s1.compute(False)
    s1.compute(True)
    c.t += 5
    assert s2.peer_computes()
    s1.close()
    assert not s2.peer_computes()


def test_both_at_once_is_the_default_and_whatever_is_not_understood(tmp_path):
    r = str(tmp_path)
    assert LO.mode_of(r, {}) == "free" and LO.mode_of(r, {LO.ENV: "nonsense"}) == "free"
    assert LO.mode_of(r, {LO.ENV: "soft"}) == "soft" and LO.mode_of(r, {LO.ENV: " Alone "}) == "alone"
    (tmp_path / "load.mode").write_text(" Alone\n")
    assert LO.mode_of(r, {LO.ENV: "soft"}) == "alone"
    (tmp_path / "load.mode").write_text("sfot")
    assert LO.mode_of(r, {LO.ENV: "alone"}) == "free"
    (tmp_path / "load.mode").write_text("")
    assert LO.mode_of(r, {LO.ENV: "soft"}) == "soft"


# -- the price ------------------------------------------------------------------------------------------------------------------------------------
def test_the_price_of_each_mode():
    a, b = [5129.0, 5330.0, 5537.0], [1163.0, 1266.0, 1350.0]                       # 59k on c11, 22.12.
    free = LO.pipeline_ms(a, b)
    assert free == a[0] + a[1] + a[2] + b[2]
    assert LO.pipeline_ms(a, b, "soft") == free                                     # stage 2's half speed hides behind stage 1
    assert LO.pipeline_ms(a, b, "alone") == pytest.approx(free + b[0] + b[1])       # +2.4 s
    assert LO.pipeline_ms([3000.0] * 3, [2000.0] * 3, "soft") == 3000 + 2 * 4000 + 2000   # a stage 2 with much to do is the slower one then
    for m in LO.MODES:
        assert LO.pipeline_ms([7.0], [2.0], m) == 9.0


def test_the_planner_asks_for_the_mode_and_prices_it(tmp_path, monkeypatch):
    seen = []

    class Fake:
        PlanError = P.PlanError

        @staticmethod
        def job_chunk(n, prefix, boot, blocks, cards, geo, rm, mode="free", parts=None):
            seen.append(mode)
            return n, 1, 1.0
    cp = object.__new__(PR.ChunkPlanner)
    cp.P, cp.boots, cp.blocks, cp.cards, cp.geo, cp.rows_at = Fake, {20: None}, (), {}, None, lambda k, ctx: 4096
    cp.plan(1000)
    cp.load_mode = lambda: "alone"
    cp.plan(1000)
    monkeypatch.delenv(LO.ENV, raising=False)
    cp.load_mode = lambda: LO.mode_of(str(tmp_path))                                # as boot() sets it
    cp.plan(1000)
    assert seen == ["free", "alone", "free"]


def test_the_attention_is_priced_once():
    """pd85: the rates' block times hold the index and the attention of their own rows; planned 23.7 s, the two stages took 19.9 (22.12.)."""
    rates = {"static_gib": 5.0, "h2d_gbs": 13.4, "kv_gather_gbs": 12.0,
             "by_T": {str(T): {"peak_gib": 5.0 + T / 16384, "block_ms": {"3": 0.0100 * T, "4": 0.0080 * T}} for T in (4096, 16384, 32768)}}
    c = P.card_from_rates("v100a", rates, {3: "attn+moe", 4: "gdp+moe"}, 9000.0, 4366.0, {131072: 9.3, 1048576: 74.9}, 2.49)
    geo = P.Geometry(stream_bytes=18432, embed_bytes=6144, kv_bytes=544, index_bytes=132, topk=2048)
    blocks = [P.Block(0, "attn+moe", 1)]
    at = lambda d, n=16384: P.stage_cost(c, blocks, [0], [], n, d, True, geo)                     # noqa: E731
    base = at(0)
    assert base.parts["blocks_ms"] == pytest.approx(163.84, rel=1e-3)
    assert base.parts["attn_ms"] == pytest.approx(0.98 * 16.384, rel=1e-3), "at depth 0 only the host copy comes on top"
    deep = at(100_000).parts["attn_ms"] - base.parts["attn_ms"]
    assert deep == pytest.approx(9.3 * 100_000 / 131072 * 16.384, rel=2e-3)                        # the keys before the chunk
    old = P.dataclasses.replace(c, attn_in_blocks=False)
    assert P.stage_cost(old, blocks, [0], [], 16384, 0, True, geo).parts["attn_ms"] > 10 * base.parts["attn_ms"]   # the state before


def test_stage_1_learns_from_its_own_part_of_the_plan(tmp_path):
    """The job of 22.12.: planned 18.6 s, stage 1's part 15.9 of them; stage 1 took 16.9, the packages were there after 19.8."""
    pt = {}
    rates = {"static_gib": 5.0, "h2d_gbs": 13.4, "kv_gather_gbs": 12.0,
             "by_T": {str(T): {"peak_gib": 5.0 + T / 65536, "block_ms": {"0": 0.0050 * T, "1": 0.0080 * T}} for T in (4096, 16384, 32768)}}
    kinds = {0: "gdp+dense", 1: "gdp+moe"}
    cards = {c: P.card_from_rates(c, rates, kinds, 9000.0, 0.0, {131072: 9.3, 1048576: 74.9}, 2.49) for c in ("s1", "s2")}
    blocks = [P.Block(0, "gdp+dense", 1), P.Block(1, "gdp+moe", 1)]
    geo = P.Geometry(stream_bytes=18432, embed_bytes=6144, kv_bytes=544, index_bytes=132, topk=2048)
    boot = P.BootPlan(("s1", "s2"), {"s1": (0,), "s2": (1,)}, (), 0, "", split=1)
    for mode in LO.MODES:
        rows, n, sec = P.job_chunk(8192, 0, boot, blocks, cards, geo, 8192, mode=mode, parts=pt)
        before = (n - 1) * rows
        tail = P.stage_cost(cards["s2"], blocks, [1], [], 8192 - before, before, False, geo).ms / 1000.0       # stage 2's last pass
        assert pt["s1_s"] == pytest.approx(sec - tail) and 0 < pt["s1_s"] < sec
    said = []
    pr = PR.Proc(str(tmp_path / "g"), "s1", type("S", (), {"routed_rows": 2048, "kernels": None})(), None, 8, log=said.append)
    pr.chunk_for = type("C", (), {"plan": staticmethod(lambda u, p=0: (35, u, 1, 18.6))})()
    pr._plan_s["r"] = 15.9
    pr.note_job_time("r", 58870, 16.9)
    assert pr._corr["full"] == pytest.approx(16.9 / 15.9, abs=1e-3)
    assert 18.6 * pr._corr["full"] == pytest.approx(19.8, abs=0.05)                              # what the switch is told: the packages' time


# -- the pauses -----------------------------------------------------------------------------------------------------------------------------------
def test_alone_stage_2_runs_as_before(tmp_path):
    c = Clock()
    _s1, s2, card, pace = _rig(tmp_path, c)
    s2.compute(True)
    pace.begin("soft")
    _run(card, pace, 19624 * 8, 8192)
    assert {n for _a, _b, n in card.log[:-1]} == {8192} and pace.rest_ms == 0
    gaps = [b[0] - a[1] for a, b in zip(card.log, card.log[1:])]
    assert max(gaps) < 1e-9, "the card always had its next piece"
    assert len(pace.queue) <= LO.BACKLOG


def test_beside_stage_1_it_starts_softly_and_keeps_to_its_share(tmp_path):
    c = Clock()
    s1, s2, card, pace = _rig(tmp_path, c)
    s1.compute(True)
    s2.compute(True)
    t0 = c.t
    pace.begin("soft")
    _run(card, pace, 19624 * 16, 8192)
    assert s2.throttled == 1
    n = [x[2] for x in card.log]
    assert n[0] == 1024 and n[1] < 4096, n[:6]                                      # an eighth of a piece first
    ramp = [x[2] for x in card.log if x[0] < t0 + LO.RAMP_S]
    assert ramp == sorted(ramp), ramp                                               # growing
    assert card.busy(t0, t0 + LO.RAMP_S) < 0.45 * LO.RAMP_S
    tail = (t0 + LO.RAMP_S, card.log[-1][1])
    assert 0.40 < card.busy(*tail) / (tail[1] - tail[0]) <= 0.55                     # half the time after the ramp
    assert max(b[1] - b[0] for b in card.log) <= 8192 * card.us * 1e-6 + 1e-9        # never two pieces in one go
    assert all(y[0] - x[1] > 0.0 for x, y in zip(card.log, card.log[1:]))            # a rest after every piece


def test_mutant_without_the_rest_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(LO.Pacer, "after", lambda self: None)
    with pytest.raises(AssertionError):
        test_beside_stage_1_it_starts_softly_and_keeps_to_its_share(tmp_path)


def test_a_stage_1_that_starts_waits_until_stage_2_is_throttled(tmp_path):
    """A new job's first pass behind an old job's last chunk: stage 2 is at full speed; it sees the announcement at its next piece."""
    c = Clock()
    s1, s2, card, pace = _rig(tmp_path, c)
    s2.compute(True)
    pace.begin("soft")
    seen = {}

    def start():
        s1.compute(True)                                        # the first line of announce(); the wait below is what it then does
        seen["at"] = c.t
    _run(card, pace, 8192 * 12, 8192, at={8192 * 6: start})
    first = next(x for x in card.log if x[0] >= seen["at"] and x[2] < 8192)
    assert first[2] == 1024 and first[0] - seen["at"] <= (LO.BACKLOG + 1) * 8192 * card.us * 1e-6 + 0.002, "two or three pieces later"
    assert s2.throttled == 1
    w = s1.announce("soft", 0, pytest.fail)
    assert w == 0.0 and s1.computing == 1                       # throttled already: no wait
    s2.throttle(False)
    said = []
    w = s1.announce("soft", 0, said.append)                     # nobody answers: bounded and named
    assert w == pytest.approx(1000 * LO.ANNOUNCE_S, rel=0.05) and "full speed" in said[0]


def test_stage_1_through_ends_the_rest(tmp_path):
    c = Clock()
    s1, s2, card, pace = _rig(tmp_path, c)
    s1.compute(True)
    s2.compute(True)
    pace.begin("soft")
    _run(card, pace, 8192 * 20, 8192, at={8192 * 10: lambda: s1.compute(False)})
    assert s2.throttled == 0
    k = next(i for i, x in enumerate(card.log) if sum(y[2] for y in card.log[:i]) >= 8192 * 10)
    after = card.log[k + 2:]
    assert max(b[0] - a[1] for a, b in zip(after, after[1:])) < 1e-9 and {x[2] for x in after[:-1]} == {8192}


def test_a_routed_only_pass_is_never_cut(tmp_path):
    """Its routing is taken ahead for the whole chunk; a shorter piece would meet the wrong rows."""
    c = Clock()
    s1, s2, card, pace = _rig(tmp_path, c)
    s1.compute(True)
    pace.begin("soft")
    pace.whole = True
    assert pace.rows(3000) == 3000
    pace.begin("soft")
    assert pace.whole is False and pace.rows(4096) == 512


def test_the_other_modes_do_not_pace(tmp_path):
    c = Clock()
    s1, s2, card, pace = _rig(tmp_path, c)
    s1.compute(True)
    for m in ("free", "alone"):
        pace.begin(m)
        assert pace.rows(8192) == 8192
        pace.after()
        assert not pace.queue and pace.rest_ms == 0 and s2.throttled == 0


# -- never both ---------------------------------------------------------------------------------------------------------------------------------
def test_alone_waits_for_every_chunk_it_gave_away(tmp_path):
    c = Clock()
    s1, s2, _card, _p = _rig(tmp_path, c)
    s2.compute(True)
    s2.done(3)
    said = []
    steps = {"n": 0}

    def sleep(x):
        steps["n"] += 1
        c.t += x
        if steps["n"] == 50:
            s2.compute(False)                                   # chunk 3 computed ...
            s2.done(4)
    s1.sleep = sleep
    w = s1.announce("alone", 4, said.append)
    assert steps["n"] == 50 and w > 0 and s1.computing == 1 and not said
    s2.done(4)
    s1.compute(False)
    with pytest.raises(LO.LoadTimeout, match="not through with pass 4"):     # chunk 4 never comes back: bounded, and NEVER beside it
        s1.announce("alone", 5, said.append)
    assert s1.computing == 0
    LO._REC.pack_into(s1.m, 64, GONE, 1, 0, 4)                  # stage 2 is gone: nothing to wait for
    c.t += 5
    assert s1.announce("alone", 6, pytest.fail) < 10


def _serve(ckpt, tmp_path, monkeypatch, mode, jobs, slow=0.03, pieces=None, fail=False, timeout=120):
    """The two real stages over ``jobs`` {rid: tokens}; every pass takes at least ``slow`` seconds. -> (root, sd layers, the passes' times, the log)."""
    monkeypatch.setenv(LO.ENV, mode)
    root, p1, p2, l1, l2, said, sd_all = PT._pass_procs(ckpt, tmp_path, lambda n: 8, 8)
    times = {"s1": [], "s2": []}
    for p in (p1, p2):
        real, role = p.stage.run_chunks, p.role

        def run(items, ids=None, real=real, role=role):
            t0 = time.monotonic()
            time.sleep(slow)
            if fail and role == "s2" and not times["s2"]:
                times[role].append((t0, time.monotonic()))
                raise RuntimeError("made")
            out = real(items, ids=ids)
            times[role].append((t0, time.monotonic()))
            return out
        p.stage.run_chunks = run
    if pieces:
        monkeypatch.setattr(LO, "ROW_STEP", 1)
        p2.stage.kernels.mix_rows = p2.stage.kernels.ffn_rows = pieces
        p2.stage.kernels.pace = LO.Pacer(p2.load, lambda: None, lambda _e: True)
    for i, (rid, toks) in enumerate(jobs.items()):
        PT._post(root, rid, toks, torch.arange(100 * i, 100 * i + len(toks), dtype=torch.int64), 3)
    stop = threading.Event()
    th = [threading.Thread(target=p.serve, args=(stop,)) for p in (p1, p2)]
    for t in th:
        t.start()
    end = time.time() + timeout

    def ready(r):
        return all(os.path.exists(AD.package_path(root, r, s)) for s in AD.STAGES) or any(os.path.exists(AD.failure_path(root, r, s)) for s in AD.STAGES)
    while time.time() < end and not all(ready(r) for r in jobs):
        time.sleep(0.02)
    stop.set()
    for t in th:
        t.join(30)
    l1.close()
    l2.close()
    return root, sd_all, times, said


def _overlap(times):
    return sum(max(0.0, min(b1, b2) - max(a1, a2)) for a1, b1 in times["s1"] for a2, b2 in times["s2"])


def _jobs(ckpt, *n):
    g = torch.Generator().manual_seed(91)
    return {f"j{i}": torch.randint(0, ckpt[2].vocab_size, (x,), generator=g).tolist() for i, x in enumerate(n)}


def test_mode_alone_never_both_and_every_package_right(ckpt, tmp_path, monkeypatch):
    jobs = _jobs(ckpt, 41, 25)
    root, sd_all, times, said = _serve(ckpt, tmp_path, monkeypatch, "alone", jobs)
    assert len(times["s1"]) >= 5 and _overlap(times) == 0.0, times
    for rid, toks in jobs.items():
        PT._check_pkg(root, rid, toks, ckpt, sd_all)
    assert any("mode alone" in x and "waited" in x for x in said if "s1 pass" in x), [x for x in said if "s1 pass" in x][:3]


def test_the_job_by_job_loop_is_no_way_around_it(ckpt, tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_PDV100_PASSES", "0")
    _root, _sd, times, said = _serve(ckpt, tmp_path, monkeypatch, "alone", _jobs(ckpt, 25))
    assert _overlap(times) == 0.0 and len(times["s1"]) >= 3
    assert any("PASSES=0 is not taken" in x for x in said)


def test_mode_free_runs_both_at_once(ckpt, tmp_path, monkeypatch):
    """The teeth of the test above: the same jobs overlap without the switch."""
    jobs = _jobs(ckpt, 41, 25)
    _root, _sd, times, _said = _serve(ckpt, tmp_path, monkeypatch, "free", jobs)
    assert _overlap(times) > 0.03


def test_mutant_stage_1_that_does_not_wait_is_caught(ckpt, tmp_path, monkeypatch):
    monkeypatch.setattr(LO.LoadMark, "announce", lambda self, mode, sent, log, stop=None: self.compute(True) or 0.0)
    with pytest.raises(AssertionError):
        test_mode_alone_never_both_and_every_package_right(ckpt, tmp_path, monkeypatch)


def test_mode_alone_goes_on_after_a_failed_pass_of_stage_2(ckpt, tmp_path, monkeypatch):
    """Stage 2 counts a failed pass as finished too -- else stage 1 stands ALONE_S before every pass after it."""
    jobs = _jobs(ckpt, 9, 17)
    t0 = time.monotonic()
    root, sd_all, times, said = _serve(ckpt, tmp_path, monkeypatch, "alone", jobs, fail=True)
    assert time.monotonic() - t0 < 60 and _overlap(times) == 0.0
    good = [r for r in jobs if all(os.path.exists(AD.package_path(root, r, s)) for s in AD.STAGES)]
    bad = [r for r in jobs if r not in good]
    assert not [x for x in said if "is not through" in x], said
    assert bad and (good or len(times["s1"]) >= 1)


def test_a_stage_2_that_hangs_fails_the_job_and_the_group_holds_itself(ckpt, tmp_path, monkeypatch):
    """No way to both at once: stage 1 does not start "beside it after a while"; rank 0 gets its job back and sends no other."""
    monkeypatch.setattr(LO, "ALONE_S", 0.6)
    real = LO.LoadMark.done
    monkeypatch.setattr(LO.LoadMark, "done", lambda self, slots: None)            # stage 2 never says it is through
    root, _sd, times, said = _serve(ckpt, tmp_path, monkeypatch, "alone", _jobs(ckpt, 41), timeout=40)
    assert _overlap(times) == 0.0 and len(times["s1"]) == 1, times
    assert os.path.exists(AD.failure_path(root, "j0", "s1")) and os.path.exists(AD.hold_path(root))
    assert any("HOLDS itself" in x for x in said), said[-4:]
    monkeypatch.setattr(LO.LoadMark, "done", real)


def test_soft_the_packages_are_right_with_cut_pieces(ckpt, tmp_path, monkeypatch):
    """Stage 2 beside a computing stage 1 cuts its pieces: the rows, the GDP states and the index keys stay the same numbers (tolerance contract)."""
    jobs = _jobs(ckpt, 41)
    root, sd_all, times, said = _serve(ckpt, tmp_path, monkeypatch, "soft", jobs, pieces=4, slow=0.05)
    rested = [x for x in said if "s2 pass" in x and "rested" in x and "mode soft" in x]
    assert rested, [x for x in said if "s2 pass" in x][:3]
    views = {}
    for s in AD.STAGES:
        _b, hdr, v = HO.open_package(AD.package_path(root, "j0", s))
        views.update(v)
    ref_rows, jr = PT._ref_by_bounds(ckpt, jobs["j0"], hdr["bounds"], sd_all)
    n_kv = hdr["bounds"][-1]
    for b, st in jr.gdp.items():
        d = (views[f"gdp.{b}.S"].float() - st.S.float()).norm() / st.S.float().norm().clamp_min(1e-9)
        assert float(d) < 5e-3, (b, float(d))
    for L in sd_all:
        assert (views[f"index.{L}"][:n_kv] != ref_rows.ik[L][:n_kv]).float().mean() < 0.05, L


def test_stage_2_warms_up_after_stage_1_unless_both_may_compute(tmp_path, monkeypatch):
    for mode in ("soft", "alone"):
        monkeypatch.setenv(LO.ENV, mode)
        with pytest.raises(LO.LoadTimeout, match="not alive"):
            PR._warm_after_s1(str(tmp_path), pytest.fail, limit_s=0.05, step_s=0.01)
    monkeypatch.delenv(LO.ENV)
    assert PR._warm_after_s1(str(tmp_path), pytest.fail, limit_s=0.05, step_s=0.01) == 0.0
    monkeypatch.setenv(LO.ENV, "alone")
    (tmp_path / "alive.s1").write_text("{}")
    assert PR._warm_after_s1(str(tmp_path), pytest.fail, limit_s=5.0) < 0.5
