"""formhp-pf2b-runner-1108 REAL_RUNNER, review H2: the framed round of every PF2b link is bound to the EPISODE --
``formhp_pf2b_frame.frame_round(episode, seq) = (episode << 32) | (seq + 1)`` on hand / kv / state / aux (formhp_pf2b_link) and the MoE
request / partial slots (formhp_pf2b_sender), on 5090, 3080 and V100.

* the DEFECT (red before the fix): with ``round = seq + 1`` a tile the previous episode left in a slot verifies as the new episode's tile of
  the same seq (counters restart at 0 every episode; Fix A assumes unordered arrival, so the new arrive word can land before the new tiles);
* the fix: the previous episode's tile is rejected, re-read, and fails NAMED at the deadline instead of landing stale rows;
* every link and MoE constructor takes the episode (sources pinned: no ``seq + 1`` / ``c + 1`` round left).
"""

from __future__ import annotations

import os

import pytest
import torch

from flliper.srt import formhp_devorder as DO
from flliper.srt import formhp_pf2b_frame as F
from flliper.srt import formhp_pf2b_link as LK
from flliper.srt import formhp_pf2b_program as P
from flliper.srt.layers.moe import formhp_pfcpp as _pf
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SRT = os.path.dirname(F.__file__)
needs_cpu_ops = pytest.mark.skipif(not _pf.se5_available("cpu"), reason="S-E5 stream ops (CPU build) not available")


def _payload(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (n,), dtype=torch.uint8, generator=g)


def test_frame_round_value():
    assert F.frame_round(0, 0) == 1 and F.frame_round(1, 0) == (1 << 32) | 1 and F.frame_round(7, 41) == (7 << 32) | 42
    assert F.frame_round((1 << 30) + 3, 0) == F.frame_round(3, 0)        # the episode as the control record carries it (& 0x3fffffff)
    assert F.frame_round(2, 0) != F.frame_round(1, 0)


def test_previous_episode_tile_verified_with_seq_round_and_is_rejected_with_the_episode_round():
    n, slt = 1500, F.salt(1, 2)
    stale = F.frame(_payload(n, 1), 0 + 1, slt)                          # episode 1, seq 0, the OLD round (seq + 1)
    # the defect: episode 2's seq 0 expects round 1 too -> every stale tile verifies, stale bytes would land silently
    assert not F.verify(stale, n, 0 + 1, slt).any()
    # the fix: episode-bound rounds -> every tile of the previous episode is rejected
    stale2 = F.frame(_payload(n, 1), F.frame_round(1, 0), slt)
    assert F.verify(stale2, n, F.frame_round(2, 0), slt).all()
    assert not F.verify(F.frame(_payload(n, 2), F.frame_round(2, 0), slt), n, F.frame_round(2, 0), slt).any()


@needs_cpu_ops
def test_link_previous_episode_slot_fails_named_not_stale_rows():
    L = P.HandoffLayout(width=8, depth=2, hc_row_bytes=16, framed=True)
    inbox = torch.zeros(L.required_bytes, dtype=torch.uint8)
    credit = torch.zeros(L.flag_bytes, dtype=torch.uint8)
    slt = F.salt(1, 4)
    hc_old = torch.arange(64, dtype=torch.bfloat16).reshape(8, 8)
    arg = P.ArgBlock(seq=0, pass_no=0, row0=0, rows=8, layer0=4, layer1=8, segs=(P.ReqSeg(0, 0, 8, 0, 0),)).pack()
    LK.FlagHandoffSender(L, inbox, credit, timeout_s=2.0, frame_salt=slt, episode=1).put(0, arg, hc_old)
    # episode 2 starts: the flag words are zeroed, the new arrive word lands BEFORE the new tiles (unordered arrival) -> the slot still
    # holds episode 1's framed seq 0
    credit.zero_()
    inbox[L.arrive_flag(0): L.arrive_flag(0) + 4] = torch.tensor([1], dtype=torch.int32).view(torch.uint8)
    out = torch.zeros(8, 8, dtype=torch.bfloat16)
    # the defect, pinned: a receiver whose round equals the previous episode's (the old seq + 1 form) lands the stale rows silently
    LK.FlagHandoffReceiver(L, inbox, credit, DO.DevOrderChain(timeout_s=2.0), frame_salt=slt, episode=1,
                           frame_deadline_s=0.05).take(0, 8, out)
    assert torch.equal(out, hc_old)
    credit.zero_()
    out.zero_()
    rs = F.FrameStats("ep2")
    rx = LK.FlagHandoffReceiver(L, inbox, credit, DO.DevOrderChain(timeout_s=2.0), frame_salt=slt, frame_stats=rs, episode=2,
                                frame_deadline_s=0.05)
    with pytest.raises(RuntimeError, match="still wrong after the re-reads"):
        rx.take(0, 8, out)
    assert rs.c["final_bad"] >= 1 and not out.any()


def test_sources_carry_the_episode_round_everywhere():
    link = open(os.path.join(SRT, "formhp_pf2b_link.py")).read()
    snd = open(os.path.join(SRT, "formhp_pf2b_sender.py")).read()
    # four since (300) (formhp-pf2b-v100relay-1128): a sender whose frame goes through the edge's block in pinned host memory frames it with the same round
    assert "int(seq) + 1" not in link and link.count("_fr.frame_round(self.episode, seq)") == 4
    assert "round_=c + 1" not in snd and snd.count("round_=_round(self.episode, c)") == 2 and snd.count("round_=_round(episode, c)") == 2
    ex = open(os.path.join(SRT, "formhp_pf2b_exec.py")).read()
    sv = open(os.path.join(SRT, "formhp_pf2b_stagesvc.py")).read()
    assert ex.count('episode=int(getattr(self.order, "episode", 0))') == 2 and 'episode=int(getattr(run.order, "episode", 0))' in ex
    assert sv.count('episode=int(getattr(self.order, "episode", 0))') == 2 and sv.count('episode=int(getattr(order, "episode", 0))') >= 2
    import ast

    tree = ast.parse(open(os.path.join(SRT, "formhp_pf2b_boot.py")).read())
    zo = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "zero_own"]
    assert len(zo) == 1
    calls = [c for c in ast.walk(zo[0]) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)]
    assert not [c for c in calls if c.func.attr == "synchronize" and ast.unparse(c.func.value) == "torch.cuda"]   # H1: never device-wide
    assert any(c.func.attr == "synchronize" and ast.unparse(c.func.value) == "s" for c in calls)                  # only the side stream


def test_stage_threads_run_on_their_own_stream_h1():
    """review H1: the 3080 stage threads never compute on the device's default stream (the peer's round stream with its
    flag waits) -- both thread bodies enter the service's own stage stream; on the CPU the context is a no-op."""
    import types as _t

    from flliper.srt import formhp_pf2b_stagesvc as SV

    sv = open(os.path.join(SRT, "formhp_pf2b_stagesvc.py")).read()
    import re as _re

    # both thread bodies enter the stage stream with the sender's scope (the pass thread carries more contexts on the same line since the pass pool)
    assert len(_re.findall(r"with [^\n]*sctx\(\)[^\n]*SD\.stage_sender_scope\(b\.sender\):", sv)) == 2 and "sctx = self._stage_stream_ctx()" in sv
    fake = _t.SimpleNamespace(rt=_t.SimpleNamespace(device=torch.device("cpu")))
    ctx = SV.WorkerStageService._stage_stream_ctx(fake)
    with ctx():
        pass
