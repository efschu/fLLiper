# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5's own blocks on the pool of FORMHP-ONE-PIECE: prompts, checks of drafted tokens, their commits, a state that is kept and taken up again leave the same numbers, bit for bit, as on the pool that has the layers first.

The model is the real one in BF16 (GDP mixers, sparse attention, the hybrid backend) without experts; its passes are the runtime's. CPU only. What no request has is garbage before and after: nobody reads or writes it."""
from __future__ import annotations

import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "models")]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
import pytest  # noqa: E402
import torch  # noqa: E402

import test_ml5_whole_round_1224 as W  # noqa: E402
from flliper.srt import formhp_one_piece as O  # noqa: E402
from flliper.srt import formhp_statecache as S  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")
CTX, PAGE = 64, 4096


def in_one_piece(kept):
    """``born_pool`` on the CPU: whole pages, every byte of them garbage."""
    def born(size, rows, params, steps, device, **kw):
        slot, row = O.entries_of(params, int(steps or 0), PAGE)
        raw, raw_r = (torch.full((n * e.bytes,), 0x7F, dtype=torch.uint8) for n, e in ((size + 1, slot), (rows + 1, row)))
        kept.append(types.SimpleNamespace(slot=slot, row=row, raw=raw, raw_r=raw_r))
        conv = [slot.view(raw, size + 1, k) for k in slot.parts if k != "ssm"]
        return types.SimpleNamespace(temporal=slot.view(raw, size + 1, "ssm"), conv=conv, row_ssm=row.view(raw_r, rows + 1, "ssm"), row_conv=[row.view(raw_r, rows + 1, k) for k in row.parts if k != "ssm"], lists=None)
    return born


def run(monkeypatch, kept=None):
    monkeypatch.setattr(S, "born_pool", in_one_piece(kept) if kept is not None else lambda *a, **k: None)
    e = W.build(CTX, pattern="M-*-M-M-")
    pool, g = e.r2t.mamba_pool, torch.Generator().manual_seed(3)
    t, c = pool.mamba_cache.temporal, pool.mamba_cache.conv[0]
    assert t[0].is_contiguous() == (kept is None)
    for r in (1, 2):
        e.r2t.req_index_to_mamba_index_mapping[r] = r + 3
        e.r2t.req_to_token[r] = 140 * r + 7 + torch.arange(CTX, dtype=e.r2t.req_to_token.dtype)
    pool.clear_slots(torch.tensor([4, 5, 7]))
    tokens = {r: torch.randint(0, 97, (CTX,), generator=g) for r in (1, 2)}
    out, pos = [], {1: 9, 2: 13}

    def a_round(accept):
        out.append(W.a_pass(e, "TARGET_VERIFY", [1, 2], [pos[1], pos[2]], [4, 4], torch.cat([tokens[r][pos[r]: pos[r] + 4] for r in (1, 2)]), w=4))
        W.commit(e, [1, 2], [accept[r] - 1 for r in (1, 2)])
        for r in (1, 2):
            pos[r] += accept[r]

    out.append(W.a_pass(e, "EXTEND", [1, 2], [0, 0], [9, 13], torch.cat([tokens[1][:9], tokens[2][:13]])))
    a_round({1: 1, 2: 4}), a_round({1: 3, 2: 2})
    pool.copy_from(torch.tensor([4]), torch.tensor([7]))                         # (kept)
    at = pos[1]
    a_round({1: 4, 2: 1})
    e.r2t.req_index_to_mamba_index_mapping[1] = 7                                # (and taken up again)
    pos[1] = at
    out.append(W.a_pass(e, "EXTEND", [1], [at], [11], tokens[1][at: at + 11]))
    pos[1] += 11
    a_round({1: 2, 2: 3})
    pool.copy_from_inplace([7], [3])
    pool.clear_slots(torch.tensor([5]))
    assert not t[:, 5].any() and not c[:, 5].any() and torch.equal(t[:, 3], t[:, 7]) and t[:, 7].isfinite().all() and t[:, 7].any()
    return e, out, {k: (t[:, k].clone(), c[:, k].clone()) for k in (3, 4, 5, 7)}


def test_the_model_computes_the_same_on_both_pools(monkeypatch):
    _e, out, states = run(monkeypatch)
    kept = []
    e, out1, states1 = run(monkeypatch, kept)
    assert len(out) == len(out1) == 6 and all(torch.equal(a, b) for a, b in zip(out, out1))
    assert all(torch.equal(a, b) for k in states for a, b in zip(states[k], states1[k]))
    k = kept[0]
    for sid in range(e.r2t.mamba_pool.size + 1):
        entry = k.raw[sid * k.slot.bytes: (sid + 1) * k.slot.bytes]
        assert (entry[k.slot.used:] == 0x7F).all() and (sid in states or (entry == 0x7F).all()), sid
    assert (k.raw_r[2 * k.row.bytes:] == 0x7F).all(), "a round of two works in the first two rows"


def test_mutant_two_slots_too_near(monkeypatch):
    """A slot that begins where the one before is not yet over is noticed."""
    real = O.Entry.view

    def view(self, raw, n, name):
        t = real(self, raw, n, name)
        return t if name != "ssm" or n < 10 else t.as_strided(t.shape, (t.stride(0), t[0, 0].numel(), *t.stride()[2:]), 0)       # (as if a slot were one layer's state alone)

    _e, out, states = run(monkeypatch)
    monkeypatch.setattr(O.Entry, "view", view)
    try:
        _e, out1, states1 = run(monkeypatch, [])
    except (AssertionError, ValueError, RuntimeError):
        return
    assert not (all(torch.equal(a, b) for a, b in zip(out, out1)) and all(torch.equal(a, b) for k in states for a, b in zip(states[k], states1[k])))
