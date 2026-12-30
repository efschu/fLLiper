# SPDX-License-Identifier: Apache-2.0
"""7xc: the merge of desk/formhp-v100pfpass-1109 into the v100eager line, pinned by the V100 seat's three review rules (source-level, CPU only):

  (1) ``_serve_loop``: ``_serve_prefill_window`` runs BEFORE the eager-cause counters (else every graph window counts as eager_soft);
  (2) ``validate_handshake`` bounds the decode buckets by ``MAX_DECODE_BUCKET``, never the literal 64;
  (3) the decode graphs and the prefill pieces share ONE graph pool, the household books it ONCE: the reply's ``graph_mib`` = decode buckets + the pieces' pool,
      ``plan_mib`` has the plan's ESTIMATE of that pool taken out; ``vram_plan`` books the static prefill buffers and the ONE DecodeWork singly.
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import pathlib
import re

MOE = pathlib.Path(__file__).resolve().parents[4] / "python" / "flliper" / "srt" / "layers" / "moe"
PEER = (MOE / "formhp_v100_peer.py").read_text()
EXP = (MOE / "formhp_v100_experts.py").read_text()


def test_the_prefill_window_is_served_before_the_eager_cause_counters():
    i_pf = PEER.index("if self._serve_prefill_window(round_no, hdr_rows, chunk, n_chunks):")
    i_cnt = PEER.index('stt["eager_rows_gt_buckets"] += 1')
    i_eager = PEER.index("self._eager_round(round_no)", i_pf)
    assert i_pf < i_cnt < i_eager


def test_validate_handshake_takes_the_decode_bucket_cap_from_the_constant():
    body = PEER[PEER.index("def validate_handshake"):PEER.index('ex = _need(hs, "experts", dict, "")')]
    assert "MAX_DECODE_BUCKET" in body and not re.search(r"\br > 64\b|, 64\)", body)


def test_one_graph_pool_is_booked_once():
    i = PEER.index('self.reply.update(state="serving"')
    j = PEER.index('"lane_mib"', i)
    blk = PEER[i:j]
    assert "self.pfg.pool_mib" in blk and "graph_bytes" in blk, "graph_mib must carry the decode buckets AND the prefill pieces' pool"
    # formhp-v100vramconst2-1110: the plan's whole graph term (decode + prefill pool), the resident sum and the post-init seed are taken out of plan_mib (no second booking)
    assert 'self.lib.plan.get("outside", 0)' in blk, "the plan's estimate of the pools is taken out of plan_mib (no second booking)"
    assert "PF_GRAPH_POOL_EST_BYTES" not in blk


def test_vram_plan_books_the_static_prefill_buffers_and_one_decode_work_once():
    from flliper.srt.layers.moe import formhp_v100_experts as X

    asg = {0: list(range(8))}
    base = X.vram_plan(asg, prefill_graph=False, decode_ladder=[1, 2, 4, 8, 16, 32, 64])
    withg = X.vram_plan(asg, prefill_graph=True, decode_ladder=[1, 2, 4, 8, 16, 32, 64])
    g = X.prefill_graph_plan(2048, layers=len(asg))          # formhp-v100vramconst2-1110: the pool estimate is its own plan item (layers x ladder x per piece)
    assert withg["prefill"] - base["prefill"] == g["static"]
    assert withg["graph_prefill"] - base["graph_prefill"] == g["pool_est"]
    assert withg["decode"] == base["decode"] == X.decode_work_bytes(64)        # ONE instance of the largest rung, not a sum per rung
    assert (withg["total"] - base["total"]) == g["static"] + g["pool_est"]
