"""formhp-draft-window-width-1130 (407): the draft's window rebuild is as wide as the WINDOW, not as the request that recorded the round.

Boot Z1E37 30.11.: after a 126k prefill had grown the workspace (every recorded round program stale), the key "one request,
sampling" was recorded again at a 301-token request -- "RECORD-READS ... gather(int32[1, 385]...)" instead of ``[1, 2049]``. The rebuild's
width is a host number and was baked in: from then on every single sampling request refreshed columns [0, 384) of its 2048-token draft
window and kept stale slots in the other 1664. Accept length 1.00-1.25 for hundreds of rounds;
batch-of-two and greedy rounds, recorded at full width, were not touched.

``window_rebuild_width`` gives the window under the lengths-as-data plan; the rebuild itself is masked by the device lengths, so the wider
block is the same result for a short row."""
from __future__ import annotations

import ast
import os
import sys

import pytest
import torch

from flliper.srt.speculative import dflash_solo_pool as SP
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

W = 2048


class _Mapper:
    """Target slot -> draft slot as a fixed function (the real mapper's table is not the subject); the eager (non-lean) rebuild."""

    _lean = False

    @staticmethod
    def translate_read_rows(target_slots, mask):
        return torch.where(mask, target_slots + 100000, torch.zeros_like(target_slots))


def _pools(n_req=4, width=W + 64, ctx=8192):
    target = torch.arange(n_req * ctx, dtype=torch.int64).view(n_req, ctx)
    draft = torch.full((n_req, width), -7, dtype=torch.int64)                 # -7 = "what the row held before" (stale)
    return target, draft


def _rebuild(draft, target, row, start, length, max_len):
    SP.rebuild_window_rows_sync_free(mapper=_Mapper(), target_req_to_token=target, draft_req_to_token=draft,
                                     req_pool_indices=torch.tensor([row]), start=torch.tensor([start]), lengths=torch.tensor([length]),
                                     max_len=max_len)


def test_407_the_width_is_the_window_under_lengths_as_data():
    assert SP.window_rebuild_width(384, W, True) == W, "a 301-token request no longer bakes 384 into the round's recording"
    assert SP.window_rebuild_width(W, W, True) == W and SP.window_rebuild_width(0, W, True) == W
    assert SP.window_rebuild_width(384, W, False) == 384 and SP.window_rebuild_width(W, W, False) == W, "without the plan: the host bound of before"
    assert SP.window_rebuild_width(384, 0, True) == 384 and SP.window_rebuild_width(-5, 0, False) == 0
    assert SP.window_rebuild_width(W + 16, W, True) == W + 16, "never narrower than the bound"
    assert SP.window_rebuild_width(384, W + 64, True) == W + 64, "a paged draft backend: the compact length reaches window + page - 1"


def test_407_a_short_row_is_the_same_at_the_bound_and_at_the_window():
    target, a = _pools()
    _t, b = _pools()
    _rebuild(a, target, row=1, start=0, length=301, max_len=384)
    _rebuild(b, target, row=1, start=0, length=301, max_len=SP.window_rebuild_width(384, W, True))
    assert torch.equal(a, b), "masked by the device length: the wider block writes the same columns"
    assert torch.equal(a[1, :301], target[1, :301] + 100000) and bool((a[1, 301:] == -7).all()) and bool((a[[0, 2, 3]] == -7).all())


def test_407_the_defect_a_narrow_recording_leaves_a_long_row_stale_the_window_width_does_not():
    """The recorded program replays with ITS width for every later request of the key."""
    target, narrow = _pools()
    _t, wide = _pools()
    start, length = 5000, W                                           # a long request: its window is the last 2048 tokens
    _rebuild(narrow, target, row=2, start=start, length=length, max_len=384)                  # the width baked at the 301-token request
    assert torch.equal(narrow[2, :384], target[2, start:start + 384] + 100000)
    assert bool((narrow[2, 384:W] == -7).all()), "columns 384..2047 keep what they held: the draft attends to stale slots"
    _rebuild(wide, target, row=2, start=start, length=length, max_len=SP.window_rebuild_width(384, W, True))
    assert torch.equal(wide[2, :W], target[2, start:start + W] + 100000) and bool((wide[2, W:] == -7).all())


def test_407_the_decode_round_uses_one_width_for_clear_rebuild_and_tail_gather():
    path = os.path.join(os.path.dirname(SP.__file__), "dflash_worker_v2.py")
    src = open(path, encoding="utf-8").read()
    i = src.index("window_rebuild_width(")
    block = src[i - 1500: i + 4500]
    assert "bool(self._draft_len_data())" in block and "_compact_bound_cap(self)" in block
    cap = src[src.index("def _compact_bound_cap("): src.index("def draft_compact_unaligned_ok(")]
    assert "int(worker.draft_window_size) + (page if page > 1 else 0)" in cap, "the cap is the envelope's own bound"
    env = src[src.index("def _compute_compact_draft_seq_lens_host("):][:1400]
    assert "bound = _compact_bound_cap(self)" in env, "one definition for the envelope and the rebuild width"
    assert block.count("max_len=_wb") == 1 and block.count("                            _wb,\n") == 2, "clear, rebuild and tail gather take the same width"
    assert "int(seq_lens_cpu.max()) if bs > 0 else 0" not in block, "no call of the block still takes the request's own bound"
    ast.parse(src)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
