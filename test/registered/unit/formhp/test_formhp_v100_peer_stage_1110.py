# SPDX-License-Identifier: Apache-2.0
"""einecode-s5a-1110 step 5: the V100 PEER's side of the stage channel after the V100 seat's own stage module.py is gone (CPU, no CUDA).

Ported from the deleted test_formhp_pf2b_v100stage_1109 (peer-level cases only; the doubled frame's cases are the shared stage service's, covered by
test_formhp_pf2b_stagesvc_1109 / _end2_1109 / _end2_v3_1109 / _epreg_1109): the quiet window of the round edge, the KIND_STAGE dispatch before the commit
branch and the stage ack without a bell, a LEND with and without a service, the stage's start arguments, the g2l sync on the round stream.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import inspect
import os
import pathlib
import queue
import sys
import threading
import time
import types

import pytest
import torch

from flliper.srt import formhp_pf2b_order as OR
from flliper.srt.layers.moe import formhp_v100_peer as vp

MOE = pathlib.Path(vp.__file__).parent


def test_peer_quiet_window_is_granted_at_the_round_edge_and_releases_the_armed_wait():
    peer = types.SimpleNamespace(_quiet_q=queue.SimpleQueue(), _idle_lk=threading.Lock(), _idle_ctx=(5, 40), rank=3,
                                 words_np=[0, 0], K=types.SimpleNamespace(soft_reason=1, soft_ctrl=2))
    peer._release_idle_for_quiet = lambda: vp.V100Peer._release_idle_for_quiet(peer)
    held = []

    def stage():
        with vp._QuietWindow(peer, "ARM build"):
            held.append(time.perf_counter())
    th = threading.Thread(target=stage)
    th.start()
    t0 = time.time()
    while peer._quiet_q.empty() and time.time() - t0 < 5:
        time.sleep(0.001)
    vp.V100Peer._quiet_boundary(peer)                                      # the round edge: grant + hold until the stage left
    th.join(5)
    assert held and peer._quiet_q.empty()
    assert peer.words_np[0] == (1 << 56) | (2 << 48) | 40                 # the armed idle wait had been released softly
    # the serve loop's edge, as STRUCTURE (not text -- the call carries an argument since I3B5: ``self._apply_control(round_no)``): in some statement list of the peer module a
    # ``self._apply_control(...)`` statement is IMMEDIATELY followed by the ``self._quiet_boundary()`` statement (control first, then the quiet window is granted).
    import ast

    def _is_call(stmt, name):
        return (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Attribute)
                and stmt.value.func.attr == name and isinstance(stmt.value.func.value, ast.Name) and stmt.value.func.value.id == "self")

    tree = ast.parse((MOE / "formhp_v100_peer.py").read_text())
    pairs = [(body[i], body[i + 1]) for node in ast.walk(tree) for field in ("body", "orelse", "finalbody")
             for body in [getattr(node, field, None)] if isinstance(body, list) for i in range(len(body) - 1)]
    assert any(_is_call(x, "_apply_control") and _is_call(y, "_quiet_boundary") for x, y in pairs)


def test_peer_dispatches_kind_stage_before_the_commit_branch_and_settles_without_bell():
    assert vp.KIND_STAGE == OR.KIND_STAGE == 4
    src = (MOE / "formhp_v100_peer.py").read_text()
    i_stage, i_commit = src.index("if kind == KIND_STAGE:"), src.index("if kind != KIND_COMMIT:")
    assert i_stage < src.index("self._release_orphans(int(job)") < i_commit
    acks = []
    stub = types.SimpleNamespace(stage_svc=None, n_applied=0, _inflight=None,
                                 _ack=lambda seq, fp, what, **kw: acks.append((what, kw.get("nack"), kw.get("prepare"))))
    vp.V100Peer._apply_stage(stub, 5, b"x" * 8, None, OR.job_word(OR.OP_ARM, 1))
    vp.V100Peer._apply_stage(stub, 6, b"x" * 8, None, OR.job_word(OR.OP_GO, 1))
    assert "REFUSED" in acks[0][0] and acks[0][1] is not None and acks[1][1] is None
    seen = []
    # a service stands: the record goes through the SHARED path (formhp_pf2b_stagesvc.peer_apply); a deferred answer is in flight BEFORE the service sees it
    sb = OR.StageBuild()
    stub.stage_svc = object()
    stub._ss = types.SimpleNamespace(peer_apply=lambda cells, job: seen.append(stub._inflight) or sb)
    stub._stage_done = lambda h, t: None
    assert vp.V100Peer._apply_stage(stub, 7, b"y" * 8, None, OR.job_word(OR.OP_ARM, 2)) == 1
    assert seen[0] is not None and seen[0][0] == 7
    assert stub._inflight[2].kind == "STAGE" and stub.n_applied == 1
    sb.finish()
    stub2 = types.SimpleNamespace(stage_svc=object(), n_applied=0, _inflight=None, _stage_done=lambda h, t: None,
                                  _ss=types.SimpleNamespace(peer_apply=lambda cells, job: None),
                                  _ack=lambda seq, fp, what, **kw: acks.append((what, kw.get("nack"), kw.get("prepare"))))
    vp.V100Peer._apply_stage(stub2, 8, b"z" * 8, None, OR.job_word(OR.OP_GO, 2))
    assert stub2._inflight is None and stub2.n_applied == 0                 # a record acked at once leaves no in-flight entry
    h = vp._SwapJob("STAGE", 9, [])
    h.ms = 12.5
    st3 = types.SimpleNamespace(_settle_lk=threading.Lock(), stats={"swap": {}}, _landed_by={}, tier=3,
                                _ack=lambda seq, fp, what, **kw: acks.append((what, kw.get("nack"), kw.get("prepare"))))
    assert vp.V100Peer._settle(st3, 9, b"w" * 8, h) is True
    assert acks[-1][2] is False and st3.stats["stage"]["acks"] == 1 and st3.stats["stage"]["ms"] == 12.5     # no ack bell, own counter
    assert 'self.reply["pf2b_stage"] = 1' in src and "quiet=self.request_quiet" in src


def test_peer_acks_a_lend_with_and_without_a_service_unchanged():
    acks = []
    stub = types.SimpleNamespace(stage_svc=None, n_applied=0, _inflight=None, _stage_done=lambda h, t: None,
                                 _ack=lambda seq, fp, what, **kw: acks.append((what, kw.get("nack"))))
    job = OR.job_word(OR.OP_LEND, 3)
    vp.V100Peer._apply_stage(stub, 1, b"x" * 8, None, job)
    stub.stage_svc = object()
    stub._ss = types.SimpleNamespace(peer_apply=lambda cells, j: None)
    vp.V100Peer._apply_stage(stub, 2, b"x" * 8, None, job)
    assert all(nk is None and "REFUSED" not in w for w, nk in acks) and len(acks) == 2, acks


def test_peer_hands_the_shared_service_its_quiet_windows_and_geometry():
    """The service starts through install_seat with the peer's own quiet-window factory and the handshake geometry (no stage_mib / capture_guard word:
    the Hauptverteiler books the stage per episode, the peer publishes nothing of its own)."""
    src = (MOE / "formhp_v100_peer.py").read_text()
    assert "SS.install_seat(rank=self.rank, host_rank=int(self.g.host_rank), device=self.dev, geometry=dataclasses.asdict(self.g)" in src
    assert "quiet=self.request_quiet" in src and "load_stage_lib" not in src
    assert not (MOE / ("formhp_v100_" + "stage.py")).exists()   # the doubled frame is gone for good


def test_peer_init_g2l_runs_on_the_round_stream():
    src = (MOE / "formhp_v100_peer.py").read_text()
    i = src.index("self._sync_g2l(range(self.g.layers_per_round))")
    assert "with torch.cuda.stream(self.stream):" in src[i - 200: i]


def test_the_serve_loop_reads_the_stage_service_with_getattr():
    """b56183e8d4 read ``self.stage_svc`` bare in the round loop: a peer object without the attribute (the scripted-device tests, a start that failed before _start_stage)
    raised AttributeError in the decode loop. The stage seam must never be able to break the decode."""
    import inspect

    src = inspect.getsource(vp.V100Peer._serve_loop)
    assert 'getattr(self, "stage_svc", None)' in src and "= self.stage_svc" not in src


def test_the_round_loop_starts_the_seat_pass_beside_itself_and_serves_every_round(monkeypatch):
    """B1: a queued GO must neither stall nor skip a round of the seat: the loop starts the pass on its own thread and goes on (the old form ran the pass inline and ``continue``d)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_formhp_v100eager_1109 as EG

    p = EG._peer(monkeypatch, [None, None, None, None])
    started = []
    p.stage_svc = types.SimpleNamespace(go=[object()], built=object(), rt="rt")
    p._ss = types.SimpleNamespace(detached_round_async=lambda rt: started.append(rt))
    EG.P.V100Peer._serve_loop(p)           # the eager test's own module instance of the peer (its _peer() patches that one)
    assert set(started) == {"rt"} and len(started) >= 4             # asked at every round start, the last one the round that ends the script (the service itself runs one pass at a time)
    assert p.stats["graph_rounds"] + p.stats["eager_rounds"] == 4, p.stats    # and all four rounds were served


def test_the_stage_block_of_the_round_loop_neither_runs_the_pass_inline_nor_skips_the_round():
    src = inspect.getsource(vp.V100Peer._serve_loop)
    i = src.index("detached_round_async")
    assert "detached_round(" not in src and "run_pass" not in src
    j = src.index("# arm words", i)
    assert "continue" not in src[i:j], "the stage block must fall through to the round"


def test_the_round_loop_writes_the_round_time_line_split_by_the_seat_pass(monkeypatch):
    """FORMHP-V100-ROUND: rounds are tagged 'pass=on' while the seat pass runs; the line is written at the pass END (the edge on -> off), one line per state."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_formhp_v100eager_1109 as EG

    p = EG._peer(monkeypatch, [None, None, None, None, None])
    lines = []
    monkeypatch.setattr(EG.P, "log", lines.append)
    p._round_split, p._split_prev_on = EG.P.load_roundclock_lib().PassSplit(), False
    flags = iter([False, True, True, False, False, False])
    p.stage_svc = types.SimpleNamespace(go=[], built=None, rt="rt", episode=9, seat_pass_running=lambda: next(flags))
    p._ss = types.SimpleNamespace(detached_round_async=lambda rt: None)
    EG.P.V100Peer._serve_loop(p)
    got = [l for l in lines if l.startswith("FORMHP-V100-ROUND")]
    on = [l for l in got if " pass=on " in l]
    off = [l for l in got if " pass=off " in l]
    assert len(on) == 1 and "rank=3 episode=9 pass=on n=2 " in on[0], got
    assert len(off) == 1 and " pass=off n=2 " in off[0], got       # round 1 and round 4 (the round that saw the pass end)
