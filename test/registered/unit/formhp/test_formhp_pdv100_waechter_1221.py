"""pd-v100: the V100 group's supervisor on the host (formhp_pdv100_waechter) with real child processes. Pinned: rank 0's
kill request for a stage's exact pid ends that stage (SIGTERM; a stage ignoring it: SIGKILL) and the other one, proves each death (reaped,
/proc gone), writes the death certificates, restarts the group with new pids; a stage dying by itself the same; a request naming a live
process that is not its child is NOT acted on (never a foreign pid); too many restarts -> the group stays down. With rank 0: a held job's
rows stay while the stages live (alarm + kill requests past HELD_MAX_S), go only after the supervisor's certificates. CPU only."""

from __future__ import annotations

import json
import os
import sys
import time
from types import SimpleNamespace

import pytest

from flliper.srt import formhp_pdv100_adopt as AD
from flliper.srt import formhp_pdv100_waechter as WA
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

STAGE = r'''
import json, os, signal, sys, time
root, role, mode = sys.argv[1], sys.argv[2], sys.argv[3]
if mode == "stubborn":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
t0 = time.time()
while True:
    with open(os.path.join(root, "alive." + role + ".tmp"), "w") as f:
        json.dump({"role": role, "pid": os.getpid()}, f)
    os.replace(os.path.join(root, "alive." + role + ".tmp"), os.path.join(root, "alive." + role))
    if mode == "die" and time.time() - t0 > 0.6:
        sys.exit(3)
    time.sleep(0.05)
'''


def _spec(tmp_path, modes):
    root = str(tmp_path / "grp")
    os.makedirs(root, exist_ok=True)
    script = str(tmp_path / "stage.py")
    with open(script, "w") as f:
        f.write(STAGE)
    stages = {r: {"argv": [sys.executable, script, root, r, modes[r]], "env": dict(os.environ), "log": str(tmp_path / f"{r}.log")}
              for r in ("s1", "s2")}
    return root, stages


def _alive_pid(root, r, deadline=10.0):
    t0 = time.time()
    while time.time() - t0 < deadline:
        try:
            with open(os.path.join(root, f"alive.{r}")) as f:
                return int(json.load(f)["pid"])
        except (OSError, ValueError, KeyError):
            time.sleep(0.05)
    raise AssertionError(f"no heartbeat of {r}")


def _ask_kill(root, r, pid, rid="x"):
    with open(AD.kill_path(root, r), "w") as f:
        json.dump({"stage": r, "pid": pid, "rid": rid, "why": "test"}, f)


def test_a_kill_request_ends_the_group_proves_it_and_restarts(tmp_path):
    root, stages = _spec(tmp_path, {"s1": "stubborn", "s2": "ok"})
    said = []
    w = WA.Waechter(root, stages, log=said.append, term_wait_s=0.5)
    w.start_all()
    try:
        p1, p2 = int(w.child["s1"].pid), int(w.child["s2"].pid)
        assert _alive_pid(root, "s1") == p1
        _ask_kill(root, "s1", p1)
        out = w.round()
        assert "restarted" in out
        for r, pid, how in (("s1", p1, "kill"), ("s2", p2, "term")):
            assert not os.path.exists(f"/proc/{pid}")
            with open(AD.stage_dead_path(root, r, pid)) as f:
                c = json.load(f)
            assert c["pid"] == pid and c["how"] == how
        assert int(w.child["s1"].pid) not in (p1, p2) and int(w.child["s2"].pid) not in (p1, p2)
        assert not os.path.exists(AD.kill_path(root, "s1"))
    finally:
        w.stop()


def test_a_stage_dying_by_itself_restarts_the_group(tmp_path):
    root, stages = _spec(tmp_path, {"s1": "ok", "s2": "die"})
    w = WA.Waechter(root, stages, log=lambda s: None, term_wait_s=0.5)
    w.start_all()
    try:
        p2 = int(w.child["s2"].pid)
        t0 = time.time()
        out = []
        while time.time() - t0 < 10 and "restarted" not in out:
            out = w.round()
            time.sleep(0.1)
        assert "restarted" in out and os.path.exists(AD.stage_dead_path(root, "s2", p2))
    finally:
        w.stop()


def test_a_foreign_live_pid_is_never_ended(tmp_path):
    root, stages = _spec(tmp_path, {"s1": "ok", "s2": "ok"})
    said = []
    w = WA.Waechter(root, stages, log=said.append, term_wait_s=0.5)
    w.start_all()
    try:
        _ask_kill(root, "s1", os.getpid())                      # this test process: alive, not the supervisor's child
        out = w.round()
        assert "restarted" not in out and os.path.exists(AD.kill_path(root, "s1"))
        assert not os.path.exists(AD.stage_dead_path(root, "s1", os.getpid()))
        assert any("NOT ended" in x for x in said)
    finally:
        os.unlink(AD.kill_path(root, "s1"))
        w.stop()


def test_too_many_restarts_leave_the_group_down(tmp_path):
    root, stages = _spec(tmp_path, {"s1": "ok", "s2": "die"})
    w = WA.Waechter(root, stages, log=lambda s: None, term_wait_s=0.5, restarts_max=1)
    w.start_all()
    try:
        t0 = time.time()
        while time.time() - t0 < 20 and not w.down:
            w.round()
            time.sleep(0.1)
        assert w.down and not w.child
    finally:
        w.stop()


def test_rank0_frees_a_held_jobs_rows_only_after_the_certificates(tmp_path, monkeypatch):
    """The whole chain: a job given back while both stages live; its rows held; past HELD_MAX_S the alarm and the kill requests (the exact
    pids); the supervisor ends the group and certifies; only then rank 0 frees the rows -- and the restarted group is fresh again."""
    root, stages = _spec(tmp_path, {"s1": "stubborn", "s2": "ok"})
    monkeypatch.setenv(AD.ENV, root)
    monkeypatch.setattr(AD, "_HELD", {})
    monkeypatch.setattr(AD, "_ALARMED", {})
    w = WA.Waechter(root, stages, log=lambda s: None, term_wait_s=0.5)
    w.start_all()
    try:
        pids = {r: _alive_pid(root, r) for r in ("s1", "s2")}
        freed = []
        sched = SimpleNamespace(token_to_kv_pool_allocator=SimpleNamespace(free=lambda rows: freed.append(list(rows))))
        AD._HELD["hk"] = ([7, 8, 9], time.time() - AD.HELD_MAX_S - 5, dict(pids))
        AD._release_held(sched, force=True)
        assert not freed and "hk" in AD._ALARMED
        for r in ("s1", "s2"):
            with open(AD.kill_path(root, r)) as f:
                assert json.load(f)["pid"] == pids[r]
        AD._release_held(sched, force=True)
        assert not freed, "freed while the stages live"
        assert "restarted" in w.round()
        AD._release_held(sched, force=True)
        assert freed == [[7, 8, 9]] and "hk" not in AD._HELD and not AD._ALARMED
        new = {r: int(w.child[r].pid) for r in ("s1", "s2")}
        assert not set(new.values()) & set(pids.values())
        t0 = time.time()
        while time.time() - t0 < 10 and {r: _alive_pid(root, r) for r in ("s1", "s2")} != new:
            time.sleep(0.05)
        assert {r: _alive_pid(root, r) for r in ("s1", "s2")} == new           # the restarted group beats again
    finally:
        w.stop()


def _ref_package_check(ckpt_t, toks, root, rid):
    import torch

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_formhp_pdv100_worker_1221 as WT

    from flliper.srt import formhp_pdv100_block as B
    from flliper.srt import formhp_pdv100_handoff as HO
    from flliper.srt import formhp_pdv100_proc as PR
    from flliper.srt import formhp_pdv100_worker as W
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN
    from flliper.srt.models import mistral_large_5 as M

    params, w, cfg = ckpt_t
    ids_all = WT._model(ckpt_t).block_ids
    mr, sr = WT._stage_of(ckpt_t, ids_all, [])
    sd_all = [b for b in ids_all if mr.blocks[str(b)].spec.mixer != M.MIXER_GDP]
    n_kv = len(toks) - 1
    ref_rows = B.RowsPool(n_kv + 2, sd_all, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"))
    jr = W.new_job(sr, 1, PR.chunk_bounds(n_kv, 8), ref_rows)
    emb = mr.embed(torch.tensor(toks[:n_kv]))
    W.run_stage(sr, jr, lambda i: emb[jr.bounds[i]:jr.bounds[i + 1]], lambda i, out, last: None)
    views = {}
    for s in AD.STAGES:
        _blk, hdr, v = HO.open_package(AD.package_path(root, rid, s))
        views.update(v)
        assert hdr["n_kv"] == n_kv
    for L in sd_all:
        assert torch.equal(views[f"index.{L}"], ref_rows.ik[L][:n_kv]), f"index {L}"
    for b, st in jr.gdp.items():
        assert torch.equal(views[f"gdp.{b}.S"], st.S), f"GDP {b}"


def _hanging_stage_case(tmp_path, monkeypatch):
    import torch

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pdv100_cpu_stage_1221 as CS

    root = str(tmp_path / "grp")
    os.makedirs(os.path.join(root, "jobs"), exist_ok=True)
    hang = str(tmp_path / "hang")
    open(hang, "w").close()
    link = os.path.join(root, "link.blk")                    # in the mailbox, as the real boot (the supervisor clears it at a restart)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdv100_cpu_stage_1221.py")
    env = dict(os.environ)
    stages = {r: {"argv": [sys.executable, script, root, r, link, hang], "env": env, "log": str(tmp_path / f"{r}.log")} for r in ("s1", "s2")}
    monkeypatch.setenv(AD.ENV, root)
    monkeypatch.setattr(AD, "_HELD", {})
    monkeypatch.setattr(AD, "_ALARMED", {})
    w = WA.Waechter(root, stages, log=lambda s: None, term_wait_s=2.0)
    w.start_all()
    try:
        pids = {r: _alive_pid(root, r, deadline=120) for r in ("s1", "s2")}
        g = torch.Generator().manual_seed(51)
        cfg = CS.ckpt()[2]
        bad = torch.randint(0, cfg.vocab_size, (33,), generator=g).tolist()
        AD.post_job(root, "bad", bad, torch.arange(33, dtype=torch.int64), "kv-list", 5)
        t0 = time.time()
        while time.time() - t0 < 120 and not os.path.exists(AD.progress_path(root, "bad", "s1")):
            time.sleep(0.1)
        time.sleep(1.0)                                          # stage 1 now hangs in chunk 1; stage 2 waits on the link
        freed = []
        sched = SimpleNamespace(token_to_kv_pool_allocator=SimpleNamespace(free=lambda rows: freed.append(list(rows))))
        AD._HELD["bad"] = (list(range(33)), time.time() - AD.HELD_MAX_S - 5, dict(pids))   # rank 0 gave "bad" back long ago
        AD._release_held(sched, force=True)
        assert not freed, "the rows went while both stages live"
        assert all(os.path.exists(AD.kill_path(root, r)) for r in ("s1", "s2"))
        os.unlink(hang)                                          # the restarted stage 1 does not hang
        assert "restarted" in w.round()
        assert all(not os.path.exists(f"/proc/{p}") for p in pids.values())
        with open(AD.failure_path(root, "bad", "s1")) as fh:         # rank 0 is told: the dead generation's job failed
            assert "restarted" in fh.read()
        AD._release_held(sched, force=True)
        assert freed == [list(range(33))] and not AD._ALARMED
        ok = torch.randint(0, cfg.vocab_size, (21,), generator=g).tolist()
        AD.post_job(root, "ok", ok, torch.arange(100, 121, dtype=torch.int64), "kv-list", 5)
        t0 = time.time()
        while time.time() - t0 < 180 and not all(os.path.exists(AD.package_path(root, "ok", s)) for s in AD.STAGES):
            w.round()
            time.sleep(0.2)
        assert all(os.path.exists(AD.package_path(root, "ok", s)) for s in AD.STAGES), "no new job after the restart"
        _ref_package_check(CS.ckpt(), ok, root, "ok")
    finally:
        w.stop()


def test_a_hanging_stage_is_ended_its_rows_freed_and_the_next_job_is_bit_for_bit(tmp_path, monkeypatch):
    """Real stage processes (the small
    model on the CPU) under the supervisor; stage 1 hangs in a job's second chunk (its heartbeat goes on, stage 2 waits on the link); rank 0
    holds the given-back job's rows, past HELD_MAX_S it alarms and asks for both pids; the supervisor ends both (stage 1 by SIGKILL after
    SIGTERM), proves it, certifies, restarts; only then the rows go; the next job through the restarted group is the one-stage program bit
    for bit."""
    _hanging_stage_case(tmp_path, monkeypatch)


def test_mutant_freeing_while_the_hanging_stage_lives_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(AD, "stage_dead_path", lambda root, stage, pid: os.path.join(root, f"alive.{stage}"))
    with pytest.raises(AssertionError):
        _hanging_stage_case(tmp_path, monkeypatch)
