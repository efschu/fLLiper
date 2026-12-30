# SPDX-License-Identifier: Apache-2.0
"""The wide round of Mistral Large 5 works in ONE row of the check and writes the states somebody asks for, instead of one a token in the rows of eight requests.

Measured against the round as it was (every state of all steps in dense rows, :func:`as_before`): the same numbers bit for bit -- the hidden rows, the state and the conv window behind the last row, those that are kept on the way -- for
every length and every place of a kept state. On the pool of FORMHP-ONE-PIECE, whose other rows have no pages: not a byte of them is touched. What was not asked for cannot be taken: an error, never the state of a round before.

The model is the real one in BF16 without experts, CPU only; the kernels themselves are measured in Triton's interpreter."""
from __future__ import annotations

import dataclasses
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "models")]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_wide_round_case_1223 as C  # noqa: E402
import test_ml5_model_on_one_piece_1228 as P  # noqa: E402
import test_ml5_whole_round_1224 as W  # noqa: E402
from flliper.srt import formhp_statecache as S  # noqa: E402
from flliper.srt.speculative import formhp_wide_round as WR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=300, suite="stage-a-test-cpu")
ROWS, AT, CTX, REQ, SLOT = 32, 21, 64, 1, 4


def as_before(pool, w):
    """The records as the round read them until now: all requests' rows of the check as one row, a state and a window a step (they have to lie one behind the other)."""
    c, new = pool.mamba_cache, {}
    new["intermediate_ssm"] = WR.whole_rows(c.intermediate_ssm, 1, w)
    p, (_dim, win) = pool._intermediate_conv_window_phys[0], pool.cache_params.shape.conv[0]
    q = WR.one_row(p, 1, 3, w + int(win) - 1)
    new["intermediate_conv_window"] = [q.as_strided((q.shape[0], q.shape[1], w, q.shape[2], int(win)), (q.stride(0), 0, 1, q.stride(2), 1), q.storage_offset())]
    return {"mamba_cache": dataclasses.replace(c, **new), "_intermediate_conv_window_phys": [q]}


class World:
    def __init__(self, monkeypatch, one_piece):
        self.kept = []
        monkeypatch.setattr(S, "born_pool", P.in_one_piece(self.kept) if one_piece else lambda *a, **k: None)
        self.e = e = W.build(CTX, pattern="M-*-M-", seats=8)
        self.pool = e.r2t.mamba_pool
        e.r2t.req_index_to_mamba_index_mapping[REQ] = SLOT
        e.r2t.req_to_token[REQ] = 200 + torch.arange(CTX, dtype=e.r2t.req_to_token.dtype)
        self.table = e.r2t.req_to_token.clone()
        self.pool.clear_slots(torch.tensor([SLOT]))
        self.ids = torch.randint(0, 97, (CTX,), generator=torch.Generator().manual_seed(3))
        W.a_pass(e, "EXTEND", [REQ], [0], [AT], self.ids[:AT])
        self.wide = WR.Wide(C.graphs(e.runner, 4), ROWS)

    def round(self, n, keep=()):
        """``n`` rows of the prompt and nobody's behind them. -> their hidden rows"""
        ids = self.ids[AT: AT + ROWS].clone()
        ids[n:] = ids[n - 1]
        self.e.r2t.req_to_token.copy_(self.table)
        with self.wide.around(REQ, AT, n, AT + n, (), keep):
            return W.a_pass(self.e, "TARGET_VERIFY", [REQ], [AT], [ROWS], ids, w=ROWS)[:n].clone()

    def records(self):
        put = {name: value for _obj, name, value in self.wide.put}
        return put["mamba_cache"].intermediate_ssm, put["mamba_cache"].intermediate_conv_window[0]


def test_every_length_and_every_kept_state_bit_for_bit(monkeypatch):
    """MUTANTS (the places of the two states changed; a window one row off): the first case with two states is red."""
    old, new = World(monkeypatch, False), World(monkeypatch, True)
    monkeypatch.setattr(WR, "wide_states", as_before)
    old.wide = WR.Wide(C.graphs(old.e.runner, 4), ROWS)
    assert old.wide.places is None and new.wide.places is not None
    ssm0, win0 = old.records()
    ssm1, win1 = new.records()
    assert ssm0.shape[2] >= ROWS and ssm1.shape[1:3] == (1, WR.STATES) and win1.shape[1:3] == (1, WR.STATES)
    raw = new.kept[0].raw.clone()
    cases = 0
    for n in range(1, ROWS + 1):
        h0 = old.round(n)
        for o in range(1, n + 1):                                                # (o = n: what is kept is the state behind the last row)
            new.kept[0].raw_r[: new.kept[0].row.bytes] = 0x7F                    # (whatever a round before left there)
            h1 = new.round(n, [o - 1])
            at = new.wide.places.table
            assert torch.equal(h0, h1), (n, o)
            assert new.wide.places.asked == tuple(sorted({o - 1, n - 1})) and int((at >= 0).sum()) == len(new.wide.places.asked)
            for step in (n - 1, o - 1):
                assert torch.equal(ssm1[:, 0, int(at[step])], ssm0[:, 0, step]) and torch.equal(win1[:, 0, int(at[step])], win0[:, 0, step]), (n, o, step)
            cases += 1
    k = new.kept[0]
    assert cases == ROWS * (ROWS + 1) // 2 and torch.equal(k.raw, raw), "a round changes nobody's state before its commit"
    assert (k.raw_r[k.row.bytes:] == 0x7F).all(), "the other rows of the check, which have no pages with one request"


@pytest.mark.parametrize("n, keep", [(1, 1), (7, 3), (32, 31), (20, 20)])
def test_the_commit_takes_the_state_behind_exactly_its_row(monkeypatch, n, keep):
    from flliper.test.triton_interpret import interpreted_kernels

    old, new = World(monkeypatch, False), World(monkeypatch, True)
    monkeypatch.setattr(WR, "wide_states", as_before)
    old.wide = WR.Wide(C.graphs(old.e.runner, 4), ROWS)
    got = []
    for w in (old, new):
        ids = w.ids[AT: AT + ROWS]
        with interpreted_kernels(), w.wide.around(REQ, AT, n, AT + n, (), [keep - 1]):
            W.a_pass(w.e, "TARGET_VERIFY", [REQ], [AT], [ROWS], ids, w=ROWS)
            if w.wide.places is not None:
                w.wide.places.check([n - 1, keep - 1])
            with C.on_a_card():
                w.e.runner.attn_backend.update_mamba_state_after_mtp_verify(last_correct_step_indices=torch.tensor([n - 1]), mamba_track_indices=torch.tensor([7]), mamba_steps_to_track=torch.tensor([keep - 1]), model=w.e.m)
        c = w.pool.mamba_cache
        got.append([t[:, s].clone() for t in (c.temporal, c.conv[0]) for s in (SLOT, 7)])
    assert all(torch.equal(a, b) for a, b in zip(*got)) and torch.equal(got[1][0], got[1][1]) == (n == keep)


def test_nobody_takes_a_state_that_was_not_written(monkeypatch):
    w = World(monkeypatch, True)
    p = w.wide.places
    w.round(10, [3])
    assert p.of is not None and p.asked == (3, 9)
    with pytest.raises(RuntimeError, match="has not said which"):
        p.of(torch.tensor([9]))
    with pytest.raises(RuntimeError, match=r"behind the steps \[5\]"):
        p.check([9, 5])
    p.check([9, -1])
    assert p.of(torch.tensor([9, -1, 3])).tolist() == [1, -1, 0]
    w.round(10)
    with pytest.raises(RuntimeError, match="has not said which"):
        p.of(torch.tensor([9]))                                                  # (said for the round before)
    with pytest.raises(ValueError, match="it can keep 2"):
        w.round(10, [3, 4])
    assert "verify_places" not in w.pool.__dict__, "a round of the drafter's writes a state a token, as ever"


def test_the_old_way_is_no_way_on_this_pool(monkeypatch):
    """Rows with others' places between them are not one row: refused, and the start says so as an error (never a wide round less without a word)."""
    w = World(monkeypatch, True)
    with pytest.raises(ValueError, match="not dense"):
        as_before(w.pool, ROWS)


CODE = r"""
import torch
from flliper.kernels.ops.mamba import gdp_step as gs
H, K, V, R = 2, 32, 16, 2
n = 0
for w in (1, 2, 5, 8):
    kw, (ssm_shape, conv_shape) = gs.delta_tiles_case("cpu", H, K, V, R, width=w, dtype=torch.float32)
    kw["conv_buf"], kw["slots"] = kw["conv_buf"].transpose(1, 2).contiguous(), kw["slots"][:1].to(torch.int64)
    lin = kw["lin"][:w]
    kw = {k: v for k, v in kw.items() if k != "lin"}
    rows = torch.zeros(1, dtype=torch.int64)
    ref = torch.zeros(ssm_shape), torch.zeros(conv_shape)
    y0 = gs.gdp_step(lin, **kw, conv_cm=True, inter=(*ref, rows))
    for conv in ("tok", "seq"):
        for a in range(w):
            for b in range(w):
                places = torch.full((w,), -1, dtype=torch.int32)
                places[a], places[b] = 0, 1
                got = torch.full((1, 2, H, V, K), 7.0), torch.full((1, conv_shape[1], 6), 7.0)
                y1 = gs.gdp_step(lin, **kw, conv_cm=True, conv=conv, inter=(*got, rows), places=places)
                assert torch.equal(y0, y1), (w, conv, a, b, "output")
                for s, p in ([(b, 1)] if a == b else [(a, 0), (b, 1)]):
                    assert torch.equal(got[0][0, p], ref[0][0, s]) and torch.equal(got[1][0, :, 3 * p: 3 * p + 3], ref[1][0, :, s: s + 3]), (w, conv, a, b, s)
                if a == b:
                    assert (got[0][0, 0] == 7).all() and (got[1][0, :, :3] == 7).all(), "nobody asked for it"
                n += 1
print("PLACES OK", n)
"""


def test_the_kernels_write_what_is_asked_for_and_where():
    """All pairs of steps, both forms of the convolution. MUTANT (the window's columns by the token): red."""
    pytest.importorskip("triton")
    r = subprocess.run([sys.executable, "-c", CODE], env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, timeout=1500)
    assert "PLACES OK 188" in r.stdout, (r.stdout + r.stderr)[-3000:]
