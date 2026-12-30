# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224: a rest that takes SEVERAL wide rounds, in FP32 -- where BF16's rounding hides nothing -- against the model's own sequence form, row by row: does a value move at a round's border, or behind it?

(On the device rounds and pass lay 0.07 to 0.9 apart, more with every row, rounds of 4 and of 32 alike; a fault both share would look the same.) The small real Mistral of
test_mistral_large_5_1219 over the server's pools, whole and streamed K/V; every round is committed as the reading commits it."""
from __future__ import annotations

import contextlib
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "models")]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_wide_round_case_1223 as C  # noqa: E402
import test_mistral_large_5_1219 as ML  # noqa: E402
from flliper.srt.speculative import formhp_short_read as SR  # noqa: E402
from flliper.srt.speculative import formhp_wide_round as WR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from flliper.test.triton_interpret import interpreted_kernels  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")
AT, WIDE = 12, 16


@pytest.fixture(params=[False, True], ids=["whole pool", "streamed"])
def rig(request):
    B = ML.TestMistralLarge5RuntimePoolsStreamed if request.param else ML.TestMistralLarge5RuntimePools
    B.setUpClass()
    t = B("test_verify_passes_with_partial_acceptance")
    t.setUp()
    runner = types.SimpleNamespace(req_to_token_pool=B.r2t, token_to_kv_pool=B.pool, attn_backend=B.backend, model=B.m32, mambaish_config=object(), device=torch.device("cpu"))
    yield t, WR.Wide(C.graphs(runner, B.W), WIDE), B.W
    t.tearDown()
    B.tearDownClass()


def _numbers(pool, cells):
    """The K/V of these cells (a streamed pool hands out their bytes) and the keys the sparse attention chooses them by."""
    return [(x.contiguous().view(torch.float32) if x.dtype == torch.uint8 else x).clone() for x in SR._leaves(pool.get_cpu_copy(cells))] + [b[cells].clone() for b in pool.index_k_buffer_pool]


def _read(t, wide, W, n, spoil=lambda tokens, d: tokens):
    """The rest of request 1 -- ``n`` rows behind row AT -- in rounds of ``W``. -> its hidden rows"""
    rows, d = [], 0
    while d < n:
        v = min(W, n - d)
        tokens = t.seqs[1].clone()
        tokens[AT + n:] = tokens[AT + n - 1]                                     # behind the prompt's end its last token again
        t.tokens = {1: spoil(tokens, d)}
        with interpreted_kernels(), (wide.around(1, AT + d, v, AT + n, ()) if W == WIDE else contextlib.nullcontext()):
            h = t._pass("TARGET_VERIFY", [1], [AT + d], [W], spec_w=W)
            if W == WIDE and wide.places is not None:
                wide.places.check([v - 1])                                       # (the reading says which states it takes: formhp_short_read._commit)
            with C.on_a_card():
                t.backend.update_mamba_state_after_mtp_verify(last_correct_step_indices=torch.tensor([v - 1]), mamba_track_indices=None, mamba_steps_to_track=None, model=t.m32)
        rows += [h[k].clone() for k in range(v)]
        d += v
    return rows


def _compare(rig, n, own=False, spoil=lambda tokens, d: tokens):
    """-> (every row's distance from the sequence form, the largest of the K/V, keys and state from the pass over the same cells, the next token's row)"""
    t, wide, W = rig
    t.tokens = t.seqs
    t._pass("EXTEND", [1, 2], [0, 0], [AT, AT])
    table = t.r2t.req_to_token.clone()
    off = [ML.rel(h, t.ref[1][AT + k]) for k, h in enumerate(_read(t, wide, W if own else WIDE, n, spoil))]
    t.r2t.req_to_token.copy_(table)                                              # (a pass of this rig hands out cells for every row it computes)
    t.tokens, cells = t.seqs, table[1, :AT + n].long()
    left = lambda: _numbers(t.pool, cells) + [t.r2t.mamba_pool.mamba_cache.temporal[:, 4].clone()]  # noqa: E731
    mine = left()
    h = t._pass("DECODE", [1, 2], [AT + n, AT], [1, 1])
    after = max(ML.rel(h[0], t.ref[1][AT + n]), ML.rel(h[1], t.ref[2][AT]))      # the next round, beside a session that waited
    t.r2t.req_to_token.copy_(table)
    t._pass("EXTEND", [1], [0], [AT + n])                                        # the whole prompt in one pass, into the same cells and the same slot
    return off, max(ML.rel(x, y) for x, y in zip(mine, left())), after


@pytest.mark.parametrize("n", [16, 20, 32, 45])
def test_no_row_moves_at_a_border(rig, n):
    off, left, after = _compare(rig, n)
    assert max(off) < 1e-5 and left < 1e-5 and after < 1e-5, (off, left, after)


def test_the_rounds_of_the_drafts_width_too(rig):
    off, left, after = _compare(rig, 20, own=True)
    assert max(off) < 1e-5 and left < 1e-5 and after < 1e-5, (off, left, after)


def test_a_wrong_round_is_seen_from_its_border_on(rig):
    """One token of the second round is another one: the rows in front of it stand, those behind it do not."""
    def spoil(tokens, d):
        if d == WIDE:
            tokens[AT + WIDE + 1] = (int(tokens[AT + WIDE + 1]) + 1) % 7
        return tokens

    off, left, after = _compare(rig, 32, spoil=spoil)
    assert max(off[:WIDE + 1]) < 1e-5 and min(off[WIDE + 1:]) > 1e-3 and left > 1e-3 and after > 1e-3, (off, left, after)
