# SPDX-License-Identifier: Apache-2.0
"""formhp-bs1-1027: FORMHP-POSTWAIT -- a COMMIT part's CPU-row bytes copied beside the decode round's pre-replay stretch. CPU only.

formb94 (5e3fb5873, bs1): the swap cascade's tick (FORMHP-DSTEP ``v_tick``) read 2.6-3.3 ms median per round inside the card's idle
pre-replay stretch; per ~1.5-s job ~45 COMMIT parts, ``commit_cpu_rows`` 47-72 ms of CPU-row memcpy on the scheduler thread. The fix:

* ``formhp_prewait.run_post`` -- a hook list the round runs right AFTER its length wait (round N's graph is done);
* ``HostSwapStore.write`` = ``write_cpu_bytes`` (two host ``copy_``) + ``write_cpu_finish`` (scales, register, zero-copy owner);
* ``CascadeSwapDriver.postwait`` copies the next part's CPU-row bytes on a helper thread; the tick joins, finishes the rows,
  lands and flips exactly as before; a copied part always flips at the next boundary;
* the production CPU world (real Marlin arenas, real ggml CPU tier, peers in threads) keeps every round's output equal to
  the dense reference and the three maps equal while parts go out through the post-wait.
"""

from __future__ import annotations

import os
os.environ.setdefault("FLLIPER_FORMHP_CENTRAL_PLACE", "0")   # formhp-central-1118: these pin the OLD planners (the bisect path)

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import dataclasses
import logging
import pathlib
import re
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flliper.srt import formhp_prewait as pw
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean_prewait():
    pw.reset_for_tests()
    yield
    pw.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------
# the hook list and the round's call sites
# ---------------------------------------------------------------------------------------------------------------------
def test_run_post_runs_hooks_once_and_drops_a_failing_one(caplog):
    calls = []

    def good():
        calls.append("g")

    def bad():
        raise RuntimeError("boom")

    assert pw.install_post(good) and pw.install_post(bad) and pw.install_post(good)
    assert pw.hooks_post() == (good, bad)
    with caplog.at_level(logging.WARNING):
        pw.run_post()
        pw.run_post()
    assert calls == ["g", "g"] and pw.hooks_post() == (good,)
    assert pw.stats()["post_errors"] == 1 and pw.stats()["post_runs"] == 2
    assert "FORMHP-POSTWAIT hook" in caplog.text
    assert pw.hooks() == ()  # the pre-wait list is separate


def test_run_post_switch_off_installs_nothing(monkeypatch):
    monkeypatch.setenv(pw.ENV_POST, "0")
    assert not pw.install_post(lambda: None) and pw.hooks_post() == ()
    pw.run_post()  # nothing installed: a no-op
    assert pw.stats()["post_runs"] == 0


def test_round_runs_the_post_hooks_right_after_each_marked_length_wait():
    src = pathlib.Path(__file__).resolve().parents[4] / "python/flliper/srt/speculative/dflash_worker_v2.py"
    text = src.read_text()
    waits = [m.end() for m in re.finditer(r'_dstep\.mark\("d_wait"\)', text)]
    assert len(waits) == 3  # the two draft-prep waits + the early-draft round's wait
    for e in waits:
        nxt = text[e:e + 200].lstrip()
        assert nxt.startswith("_prewait.run_post()"), text[e:e + 200]
    assert len(re.findall(r"_prewait\.run_post\(\)", text)) == 3


# ---------------------------------------------------------------------------------------------------------------------
# HostSwapStore: write = bytes + finish
# ---------------------------------------------------------------------------------------------------------------------
def _row(seed, n=64):
    g = torch.Generator().manual_seed(seed)
    return SimpleNamespace(gu=torch.randint(0, 255, (n,), dtype=torch.uint8, generator=g),
                           down=torch.randint(0, 255, (n // 2,), dtype=torch.uint8, generator=g),
                           sg=float(seed), su=float(seed) + 0.5, sd=float(seed) + 0.25)


def _store(reg):
    cpu = {0: [_row(1), _row(2)]}
    st = sc.HostSwapStore(SimpleNamespace(blocks={}), cpu, door_register=lambda l, r, e: reg.append((l, r, e.sg)),
                          mover=SimpleNamespace(device=None))
    return st, cpu


def test_store_write_equals_bytes_then_finish():
    reg_a, reg_b = [], []
    a, ca = _store(reg_a)
    b, cb = _store(reg_b)
    new = _row(9)
    a.write(TIER_CPU, 0, 1, new)
    b.write_cpu_bytes(0, 1, new)
    # the byte half: bytes in, nothing else (scales, registration untouched)
    assert torch.equal(cb[0][1].gu, new.gu) and torch.equal(cb[0][1].down, new.down)
    assert cb[0][1].sg == 2.0 and reg_b == [] and not getattr(cb[0][1], "_filled", False)
    b.write_cpu_finish(0, 1, new)
    for x, y in ((ca[0][1], cb[0][1]), (ca[0][0], cb[0][0])):
        assert torch.equal(x.gu, y.gu) and torch.equal(x.down, y.down)
        assert (x.sg, x.su, x.sd) == (y.sg, y.su, y.sd)
        assert getattr(x, "_filled", False) == getattr(y, "_filled", False)
    assert reg_a == reg_b == [(0, 1, 9.0)]


# ---------------------------------------------------------------------------------------------------------------------
# the driver: when the post-wait copies, and that a copied part always flips
# ---------------------------------------------------------------------------------------------------------------------
class _Ev:
    def __init__(self, done=True):
        self.done = done

    def query(self):
        return self.done

    def synchronize(self):
        pass


def _move(layer, expert, src_t, src_a, dst_t, dst_a):
    return (layer, expert, src_t, src_a, dst_t, dst_a)


def _bare(n_parts=3):
    """A COMMITTING driver whose job has ``n_parts`` units, each one CPU-row write (peer1 -> CPU) + one peer1 slot."""
    reg = []
    store, cpu = _store(reg)
    cpu[0] = [_row(10 + i) for i in range(n_parts)]
    d = object.__new__(sc.CascadeSwapDriver)
    d.settings = sc.CascadeSettings(commit_budget_ms=1.0, seed_land_gbps=1e-6)  # one unit per part
    d.state = d.COMMITTING
    d.disabled = None
    d.hold = None
    d._idle = False
    d._cancel = False
    d._flush = False
    d.host = SimpleNamespace(next_layer=0, replay_done_event=_Ev(True))
    d.control = SimpleNamespace(acked=lambda: True)
    d.mailbox = SimpleNamespace(codec=SimpleNamespace(nbytes=1 << 20))
    d.seat_of_tier = {TIER_PEER1: 0, TIER_PEER2: 1}
    d.store = store
    d.skips = {"mid_round": 0, "publish_busy": 0, "bg_busy": 0}
    d._land_rate = 0.0
    d._part_fixed_s = 0.0
    d._thread = None
    d._commit_pending = []
    d.executor = SimpleNamespace()
    parts, staged = [], []
    for i in range(n_parts):
        mv = [_move(0, 100 + i, TIER_PEER1, i, TIER_CPU, i), _move(0, 200 + i, TIER_CPU, i, TIER_PEER1, i)]
        parts.append(([i], mv))
        staged.append((TIER_CPU, 0, i, _row(50 + i)))
    d.job = SimpleNamespace(id=7, commit_parts=parts, commit_pos=0, staged=staged, steps={},
                            step=lambda name, nb, s: d.job.steps.setdefault(name, [0, 0, 0.0, "t"]))
    return d, cpu, reg


def test_select_part_takes_one_unit_per_part_and_honours_min_pos():
    d, _cpu, _reg = _bare(3)
    take, mv, pos = d._select_part(d.job, everything=False)
    assert take == [0] and pos == 1 and len(mv) == 2
    take, mv, pos = d._select_part(d.job, everything=False, min_pos=2)
    assert take == [0, 1] and pos == 2  # reaches the copied units even when the lanes say stop
    take, mv, pos = d._select_part(d.job, everything=True)
    assert take == [0, 1, 2] and pos == 3


@pytest.mark.parametrize("why", ["pending", "disabled", "state", "no_part", "one_part", "cancel", "mid_round", "not_acked",
                                 "no_replay", "graph_running", "store", "no_cpu_rows"])
def test_postwait_copies_nothing_when_the_tick_would_not_commit_a_part_now(why):
    d, cpu, _reg = _bare(2)
    before = cpu[0][0].gu.clone()
    if why == "pending":
        d._prerow = ("x",)
    elif why == "disabled":
        d.disabled = "x"
    elif why == "state":
        d.state = d.STAGING_UP
    elif why == "no_part":
        d.job.commit_pos = 2
    elif why == "one_part":
        d._flush = True
    elif why == "cancel":
        d._cancel = True
    elif why == "mid_round":
        d.host.next_layer = 5
    elif why == "not_acked":
        d.control = SimpleNamespace(acked=lambda: False)
    elif why == "no_replay":
        d.host.replay_done_event = None
    elif why == "graph_running":
        d.host.replay_done_event = _Ev(False)
    elif why == "store":
        d.store = SimpleNamespace(cpu=cpu)
    elif why == "no_cpu_rows":
        d.job.staged = []
    assert not d.postwait()
    assert torch.equal(cpu[0][0].gu, before)
    if why != "pending":
        assert getattr(d, "_prerow", None) is None
    key = "one_part" if why == "cancel" else why
    assert d.prerow_stats["skips"].get(key) == 1


def test_postwait_copies_the_next_parts_rows_and_the_join_hands_them_to_the_flip():
    d, cpu, reg = _bare(3)
    d.job.commit_pos = 1
    new = d.job.staged[1][3]
    assert d.postwait()
    job, pos0, pos_end, keys, fut = d._prerow
    assert job is d.job and (pos0, pos_end) == (1, 2) and keys == frozenset({(0, 1)})
    fut.result()
    # bytes landed in row 1 only; the rest of the row (scales, registration) waits for the tick
    assert torch.equal(cpu[0][1].gu, new.gu) and torch.equal(cpu[0][1].down, new.down)
    assert cpu[0][1].sg != new.sg and reg == []
    assert not torch.equal(cpu[0][0].gu, d.job.staged[0][3].gu) and not torch.equal(cpu[0][2].gu, d.job.staged[2][3].gu)
    assert not d.postwait() and d.prerow_stats["skips"]["pending"] == 1  # one copy at a time
    got = d._prerow_take(d.job)
    assert got == (2, frozenset({(0, 1)})) and d._prerow is None
    assert d.prerow_stats["parts"] == 1 and d.prerow_stats["rows"] == 1
    assert d.job.steps["commit_cpu_prerow"][3] == sc.PREROW_THREAD
    assert "prerow=1/1" in d.prerow_str()
    d.close()


def test_a_copied_part_that_no_longer_matches_the_tick_is_an_error_by_name():
    d, _cpu, _reg = _bare(3)
    assert d.postwait()
    d.job.commit_pos = 1  # something else moved the job (never happens: only _commit_part moves it)
    with pytest.raises(sc.FormhpControlError, match="FORMHP-POSTWAIT"):
        d._prerow_take(d.job)
    d.close()


def test_advance_runs_a_copied_part_first_even_with_a_cancel_or_hold_pending():
    d, _cpu, _reg = _bare(2)
    assert d.postwait()
    d._cancel = True
    d.hold = "kv grow"
    ran = []
    d._commit_fence = lambda: None
    d._commit_part = lambda: ran.append("part")
    d.yield_to_kv = lambda: ran.append("yield")
    d._advance()
    assert ran == ["part"]
    d._prerow[-1].result()
    d._prerow = None
    d.close()


def test_close_and_disable_drop_a_copy_by_name(caplog):
    from flliper.srt.layers.moe import formhp_control as _ctl

    d, _cpu, _reg = _bare(2)
    assert d.postwait()
    with caplog.at_level(logging.WARNING):
        # formhp-flipguard-1103b (delta review LOW): the post-wait wrote CPU rows the old map still routes -- a disable now is a torn
        # COMMIT: the copy is dropped by name AND the process stops (FormhpCommitTorn); a plain close below stays quiet
        with pytest.raises(_ctl.FormhpCommitTorn):
            d._disable(RuntimeError("x"))
    assert d._prerow is None and d.prerow_stats["dropped"] == 1 and "dropped on disabled" in caplog.text
    d.close()


# ---------------------------------------------------------------------------------------------------------------------
# the production CPU world: exact outputs while parts go out through the post-wait
# ---------------------------------------------------------------------------------------------------------------------
k = pytest.importorskip("flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2")
pytest_avx2 = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c for the CPU tier engine")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from flliper.srt import formhp_construct as fc
    from test_formhp_construct_nvfp4_wp11b import SyntheticNvfp4Source, make_boot

    tmp = tmp_path_factory.mktemp("postwait")
    boot = make_boot(tmp)
    src = SyntheticNvfp4Source()
    gpu = {t: fc.MarlinArenas(fc.build_marlin_arenas(src, boot.tables, t)) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2)}
    cpu = fc.build_cpu_arenas(src, boot.tables)
    return boot, src, gpu, cpu


@pytest_avx2
def test_production_world_commits_parts_through_the_postwait_with_exact_outputs(built, tmp_path, monkeypatch):
    import test_formhp_swap_cascade_1026 as base

    # the CPU world ticks eagerly while the post-wait assumes the coming tick is the verify replay (true in production):
    # one part per boundary here; the record cadence has its own tests below
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_COMMIT_EVERY", "1")
    # formhp-postwaitdet-1028: no repair window -- drift_check is throttled by WALL time (4 checks a second), so whether it
    # ran (and opened the window) depended on how fast this machine ticked; a repair job commits in ONE part, the driver is
    # then never COMMITTING at a post-wait (prerow skips {'state': 7}, urgent_jobs 4, drift 1: red about 1 run in 4, alone
    # as in the file). This test is about the post-wait parts of paced jobs.
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DRIFT", "0")

    boot, src, _gpu, _cpu = built
    # one unit per COMMIT part (a 1-ms budget at a tiny seed rate, amortise off): many parts, each a post-wait candidate
    world, engine, col, _g, cpu_priv = base._world(built, tmp_path, background=False, commit_budget_ms=1.0,
                                                   seed_land_gbps=1e-6, commit_fixed_amortise=False, idle_push=False)
    world.start_peers()
    parts = world.host
    drv = parts.driver
    assert pw.install_post(drv.postwait)
    host = world.host.runtime
    assert drv.host is host
    tm0 = boot.tier_map()
    hot = {l: base._hot_ids(tm0, l) for l in range(base.L)}
    flips_seen = 0
    for _ in range(60):
        host.replay_done_event = _Ev(True)  # stands for "the last window was a complete verify replay"
        before = (drv.state, getattr(drv.job, "commit_pos", None))
        pw.run_post()  # the round's length wait returned
        pr = getattr(drv, "_prerow", None)
        if pr is not None:
            pr[-1].result()
            # copied, not flipped: the host map still names the old placement for those rows
            assert drv.state == drv.COMMITTING and before[1] == pr[1]
        base._run(world, src, col, 1, hot)  # the round: its layer-0 tick joins + flips, every output checked
        if pr is not None:
            assert drv._prerow is None
            assert drv.job is not pr[0] or drv.job.commit_pos >= pr[2]  # the copied units went out at that boundary
            flips_seen += 1
        if drv.jobs_done >= 3 and drv.state == drv.IDLE:
            break
    host.replay_done_event = None
    base._run(world, src, col, 2, hot)
    assert drv.disabled is None, drv.disabled
    assert drv.urgent_jobs == 0, drv.urgent_jobs  # paced jobs only: a repair job would commit in one part (no post-wait)
    assert drv.jobs_done >= 2 and flips_seen >= 2, (drv.jobs_done, flips_seen, dict(drv.prerow_stats.get("skips", {})))
    st = drv.prerow_stats
    assert st["parts"] == flips_seen and st["rows"] >= st["parts"] and st["dropped"] == 0
    m = world.tier_maps
    for r in ("peer1", "peer2"):
        assert torch.equal(m["host"].tier_of, m[r].tier_of) and torch.equal(m["host"].slot_of, m[r].slot_of)
        assert torch.equal(m["host"].cpu_row, m[r].cpu_row)
    for t in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU):
        assert int((m["host"].tier_of == t).sum()) == int((tm0.tier_of == t).sum())
    world.close()
    drv.close()
    assert not world.errors, world.errors
    engine.close()


# ---------------------------------------------------------------------------------------------------------------------
# Posten 3: apply_cells without the five synchronous pageable H2D on the host's replay-path commit
# ---------------------------------------------------------------------------------------------------------------------
def _map():
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    L_, E_ = 3, 8
    tier = torch.full((L_, E_), TIER_HOST, dtype=torch.uint8)
    tier[:, 6:] = TIER_CPU
    slot = torch.arange(E_, dtype=torch.int16).repeat(L_, 1)
    row = torch.full((L_, E_), -1, dtype=torch.int32)
    row[:, 6] = 0
    row[:, 7] = 1
    slot[:, 6:] = -1
    return ExpertTierMap(tier, slot, row, device="cpu")


def test_apply_cells_fused_edit_equals_the_classic_edit():
    from flliper.srt.layers.moe import formhp_control as ctl

    cells = np.array([(1, 2, TIER_CPU, -1, 0), (1, 6, TIER_HOST, 2, -1), (2, 7, TIER_HOST, 5, -1), (2, 5, TIER_CPU, -1, 1)],
                     np.int32)
    a, b = _map(), _map()
    ctl.apply_cells(a, cells)
    ctl.apply_cells(b, cells, non_blocking=True)
    for x, y in ((a.tier_of, b.tier_of), (a.slot_of, b.slot_of), (a.cpu_row, b.cpu_row)):
        assert x.dtype == y.dtype and torch.equal(x, y)
    assert np.array_equal(a.host_cpu_rows(), b.host_cpu_rows())
    for x, y in zip(a.host_tables(), b.host_tables()):
        assert torch.equal(x, y)
    assert int(b.tier_of[1, 2]) == TIER_CPU and int(b.cpu_row[1, 2]) == 0 and int(b.slot_of[2, 7]) == 5
    with pytest.raises(ctl.FormhpControlError):
        ctl.apply_cells(b, np.array([(3, 0, TIER_HOST, 0, -1)], np.int32), non_blocking=True)


def test_cascade_uses_the_nonblocking_edit_only_on_the_replay_path(monkeypatch):
    src = pathlib.Path(sc.__file__).read_text()
    assert "apply_cells(self.live_map, cells, non_blocking=bool(cuda_map and self._events_ok() and _apply_nb_on()))" in src
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_APPLY_NONBLOCKING", "0")
    assert not sc._apply_nb_on()
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_APPLY_NONBLOCKING")
    assert sc._apply_nb_on()
    # the peers' and the lockstep publisher's edits stay synchronous (default)
    import inspect

    from flliper.srt.layers.moe import formhp_control as ctl

    assert inspect.signature(ctl.apply_cells).parameters["non_blocking"].default is False


# ---------------------------------------------------------------------------------------------------------------------
# Posten 2: FORMHP-COMMIT-CADENCE -- records spaced on the captured decode path so the 3080s keep pre-arming
# ---------------------------------------------------------------------------------------------------------------------
def _cad(n_parts=30, ticks=100, last=None):
    d, cpu, reg = _bare(n_parts)
    d.ticks = ticks
    d._last_record_tick = last
    d._replay_tick = True
    return d


def test_commit_due_only_spaces_records_on_replay_ticks(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_COMMIT_EVERY", raising=False)
    every = sc._commit_every()
    assert every == sc.COMMIT_EVERY_DEFAULT == 12
    d = _cad(last=100)
    assert not d._commit_due()  # the record went out at this very boundary
    d.ticks = 100 + every - 1
    assert not d._commit_due()
    d.ticks = 100 + every
    assert d._commit_due()
    d.ticks = 101
    d._replay_tick = False
    assert d._commit_due()  # eager / idle boundaries: as before
    d._replay_tick = True
    for attr, val in (("_flush", True), ("_cancel", True), ("hold", "kv"), ("_idle", True)):
        old = getattr(d, attr)
        setattr(d, attr, val)
        assert d._commit_due(), attr  # one-part commits go at once
        setattr(d, attr, old)
    d.job.urgent = True  # a repair job (formhp-swapfast2): one part, at once
    assert d._commit_due()
    d.job.urgent = False
    assert _cad(last=None)._commit_due()  # no record yet
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_COMMIT_EVERY", "1")
    assert _cad(last=100)._commit_due()


def test_a_due_part_carries_the_rounds_since_the_last_record():
    d = _cad(last=95)  # 5 boundaries since the last record
    assert d._part_rounds() == 5
    take, _mv, pos = d._select_part(d.job, everything=False, rounds=d._part_rounds())
    assert take == [0, 1, 2, 3, 4] and pos == 5
    assert _cad(last=50)._part_rounds() == sc._commit_every()  # capped at the cadence
    d._replay_tick = False
    assert d._part_rounds() == 1


def test_advance_holds_a_part_until_the_cadence_and_then_sends_k_units():
    d = _cad(last=100)
    sent = []
    d._commit_fence = lambda: None
    d._commit_part = lambda: sent.append(d.ticks)
    d._advance()
    assert sent == [] and d.skips["commit_cadence"] == 1
    d.ticks = 112
    d._advance()
    assert sent == [112]


def test_postwait_copies_only_for_a_due_tick_and_the_whole_k_unit_part():
    d = _cad(last=100)
    d.ticks = 105  # the coming tick (106) is not due
    assert not d.postwait() and d.prerow_stats["skips"]["cadence"] == 1
    d.ticks = 111  # the coming tick 112 is due and carries 12 units
    assert d.postwait()
    _job, pos0, pos_end, keys, fut = d._prerow
    fut.result()
    assert (pos0, pos_end) == (0, 12) and len(keys) == 12
    d.close()


def _stmts_after(src: str, anchor: str, n: int) -> list:
    """The ``n`` code statements (comment-only lines and trailing comments dropped) after the line that holds ``anchor`` (an anchor
    ending in a newline: after the wrapped call's continuation line)."""
    i = src.index(anchor) + len(anchor)
    out = []
    for ln in src[i:].splitlines()[1:]:
        code = ln.split("#", 1)[0].strip()
        if code:
            out.append(code)
        if len(out) >= n:
            break
    return out


def test_records_note_their_tick_on_prepare_and_commit():
    """Pinned by statement, not by character distance (R4 v3 db429f780 put ``job.fg_sent = True`` + a comment between the flip's
    COMMIT send and its record note; formhp-flipguard-1103c put ``self._commit_dirty = False`` + a comment before the parted one)."""
    src = pathlib.Path(sc.__file__).read_text()
    code = [ln for ln in (x.split("#", 1)[0].strip() for x in src.splitlines()) if ln]
    # PREPARE: right behind the send; the flip's COMMIT (paused, and at a round head: formhp-nohalt-1120): the peers hold the edit (fg_sent, no restore from here), then the
    # record is noted; the parted COMMIT: the dirty mark clears with the record out, then the record is noted
    assert sorted(code[i - 1] for i, ln in enumerate(code) if ln == "self._note_record()") == sorted([
        "self.control.send(cells, tier_map_digest(self.live_map), kind=KIND_PREPARE, job=job.id)", "self._undone_run = 0", "CascadeSwapDriver._note_vacated(self, job)", "self._commit_dirty = False"])


@pytest.mark.parametrize("every,min_armed", [(1, 0.0), (12, 7 / 12), (16, 12 / 16)])
def test_cadence_keeps_the_real_peer_prearm_on(every, min_armed):
    """The real peer EWMA (formhp_peer_graph.note_ctrl / arm_worthwhile, CTRL_ALPHA 0.125, ctrl_max 0.10): records every
    ``every`` rounds leave the peer armed in at least ``min_armed`` of the rounds (formb94: a record every ~1.3 rounds ->
    ctrl_rate 0.99, prearmed 55 of 384)."""
    from flliper.srt import formhp_peer_graph as pg

    g = object.__new__(pg.FormhpPeerGraphRuntime)
    g.ctrl_rate, g.ctrl_max, g._ptr_checks = 0.0, 0.10, 0
    armed = 0
    rounds = 12 * 16 * 4
    for r in range(rounds):
        pending = (r % every) == 0
        if g.arm_worthwhile() and not pending:
            armed += 1
        g.note_ctrl(pending)
    assert armed / rounds >= min_armed - 1e-9, (every, armed / rounds)
    if every == 1:
        assert armed == 0
