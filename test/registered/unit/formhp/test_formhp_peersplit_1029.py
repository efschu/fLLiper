# SPDX-License-Identifier: Apache-2.0
"""formhp-peerchain-1029 (P2.6 step 1): FORMHP-PEERGRAPH per-kernel split of the 3080 peer's compute (formhp_peersplit.py). CPU only.

Pinned:
  * the arithmetic: classify = CLS - COPY_END, where = WHERE - CLS, align .. epilog between the MOE-LEAN stage stamps, tail = STORE_ENTER -
    EPI; the old chain (no inner stamps) = one 'chain' term; a torn / out-of-order / partial stamped layer is skipped and counted, never
    priced; split_stamp_us = (median stamped compute - median plain compute) / stamps per layer;
  * the round program stamps CLS / WHERE and the five MOE-LEAN stages only in the stamped layers, in order, inside the expert call, and its
    puts are bit-identical with and without the split (torch.equal); no split on the clock / an inactive split = no stamp at all;
  * the PEERGRAPH line carries the split_* fields with a split, none without (the default line is unchanged);
  * MOE-LEAN calls the hook after align, GEMM1, silu + zero, GEMM2, epilog, in that order (AST of lean_marlin_moe), and ``stamp_scope``
    restores the previous hook;
  * the switch: FLLIPER_FORMHP_PEERSPLIT_CLOCK=0 / STRIDE=0 -> no split; default stride 12 -> layers 6, 18, 30, 42 of 48.
"""

from __future__ import annotations

import ast
import inspect
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_peer_graph as pg
from flliper.srt import formhp_peersplit as ps
from flliper.srt.layers.moe import formhp_moe_lean as lean
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _peer_row(t0, copy_end, store_enter):
    row = [0] * pg.TRACE_STRIDE
    row[pg.T_WAIT_ENTER] = t0
    row[pg.T_WAIT_OK] = t0 + 1_000
    row[pg.T_COPY_END] = copy_end
    row[pg.T_STORE_ENTER] = store_enter
    row[pg.T_REQ_STORED] = store_enter + 5_000
    return row


def _tables(layers, stamped, *, lean_stages=True, plain_compute=60_000, extra=0):
    """Peer trace + split table: every layer copy_end at t+2 us; stamped layers: classify 9 us, where 4, align 7, gemm1 14, act 6, gemm2
    13, epilog 5, tail 3 (+ ``extra`` per stamp node in each term); plain layers: compute ``plain_compute``."""
    P, S = [], [[0] * ps.SLOTS for _ in range(layers)]
    t = 1_000_000
    for l in range(layers):
        ce = t + 2_000
        if l in stamped:
            parts = [9_000, 4_000] + ([7_000, 14_000, 6_000, 13_000, 5_000] if lean_stages else [45_000])
            parts = [p + extra for p in parts]
            stamps, c = [], ce
            for p in parts:
                c += p
                stamps.append(c)
            S[l][ps.CLS], S[l][ps.WHERE] = stamps[0], stamps[1]
            if lean_stages:
                for slot, v in zip((ps.ALIGN, ps.GEMM1, ps.ACT, ps.GEMM2, ps.EPI), stamps[2:]):
                    S[l][slot] = v
            se = c + 3_000
        else:
            se = ce + plain_compute
        P.append(_peer_row(t, ce, se))
        t = se + 100_000
    return P, S


def _split(P, S, layers, stamped):
    return ps.peersplit_from_trace(P, S, layers, sorted(stamped), t_copy_end=pg.T_COPY_END, t_store_enter=pg.T_STORE_ENTER)


def test_lean_split_terms_and_tail():
    stamped = {1, 3}
    P, S = _tables(5, stamped)
    r = _split(P, S, 5, stamped)
    assert r["chain_form"] == "lean" and r["lean"] == 2 and r["old"] == 0 and r["torn"] == 0
    assert r["classify"] == [9.0, 9.0] and r["where"] == [4.0, 4.0] and r["align"] == [7.0, 7.0] and r["gemm1"] == [14.0, 14.0]
    assert r["act"] == [6.0, 6.0] and r["gemm2"] == [13.0, 13.0] and r["epilog"] == [5.0, 5.0] and r["tail"] == [3.0, 3.0]
    assert r["chain"] == [48.0, 48.0]  # align .. tail
    assert r["compute_stamped"] == [61.0, 61.0] and r["compute_plain"] == [60.0, 60.0, 60.0]


def test_old_chain_is_one_term():
    stamped = {0, 2}
    P, S = _tables(4, stamped, lean_stages=False)
    r = _split(P, S, 4, stamped)
    assert r["chain_form"] == "old" and r["old"] == 2 and r["lean"] == 0
    assert r["chain"] == [48.0, 48.0] and r["align"] == [] and r["tail"] == []


def test_torn_partial_and_out_of_order_layers_are_skipped_never_priced():
    stamped = {0, 1, 2, 3}
    P, S = _tables(4, stamped)
    S[0][ps.CLS] = 0                         # missing classify stamp
    S[1][ps.GEMM2] = 0                       # partial inner chain
    S[2][ps.ACT] = S[2][ps.GEMM1] - 1        # out of order
    r = _split(P, S, 4, stamped)
    assert r["torn"] == 3 and r["lean"] == 1 and len(r["gemm1"]) == 1
    S[3][ps.CLS] = 0
    assert _split(P, S, 4, stamped) is None  # no stamped layer survives


def test_split_fields_and_stamp_price():
    stamped = {1, 3}
    P, S = _tables(6, stamped, plain_compute=50_000, extra=1_000)  # +1 us in each of the 7 stamped terms (one stamp node each)
    r = _split(P, S, 6, stamped)
    sp = ps.PeerSplit(6, "cpu", stride=2)
    f = dict(kv.split("=", 1) for kv in ps.split_fields([r, None], sp).split())
    assert f["split_chain"] == "lean" and f["split_samples"] == "1/2" and f["split_layers"] == "3/6"
    assert f["split_gemm1_us"] == "15.0/15.0" and f["split_tail_us"] == "3.0/3.0"
    # stamped compute 61 + 7 = 68 us against 50 plain -> 18 / 7 stamps
    assert f["split_stamp_us"] == f"{18.0 / 7:.1f}"
    assert set(f) >= {f"split_{k}_us" for k in ps.TERMS}


# -- the round program ---------------------------------------------------------------------------------------------------------------
class _Experts:
    """A deterministic tier function that walks the MOE-LEAN stage names through the installed hook (as lean_marlin_moe does)."""

    def __init__(self):
        self.seen = []

    def call_bf16_masked(self, layer, h, slots, w):
        st = lean._STAMP
        x = h.float()
        for name in ("align", "gemm1", "act", "gemm2", "epilog"):
            if st is not None:
                st(name)
                self.seen.append((layer, name))
            x = torch.tanh(x * 1.1 + float(layer))
        return (x * (w.sum(dim=1, keepdim=True) + (slots >= 0).float().sum(dim=1, keepdim=True))).to(torch.bfloat16).contiguous()


class _Kernels:
    def __init__(self, gr):
        self.gr, self.puts = gr, []

    def wait(self, layer, h, ids, w):
        g = torch.Generator().manual_seed(100 + layer)
        h.copy_(torch.randn(h.shape, generator=g).to(h.dtype))
        ids.copy_(torch.randint(-1, 8, ids.shape, generator=g, dtype=torch.int32))
        w.copy_(torch.rand(w.shape, generator=g))

    def put(self, layer, part):
        self.puts.append((layer, part.clone()))


def _gr(layers, split):
    rows, H, K = 3, 16, 4
    gr = types.SimpleNamespace(layers=layers, hidden=H, zc=None, src_bf16=True, arm_in_body=False, prearm_capable=False,
                               h_buf=torch.zeros(rows, H, dtype=torch.bfloat16), ids_buf=torch.zeros(rows, K, dtype=torch.int32),
                               w_buf=torch.zeros(rows, K, dtype=torch.float32),
                               clock=types.SimpleNamespace(split=split) if split is not None else None)
    gr.peer = types.SimpleNamespace(my_tier=1, experts=_Experts())
    gr.kernels = _Kernels(gr)
    gr.reset_stats = lambda: None
    gr.snapshot = lambda: None
    gr.classify = lambda layer, ids: torch.where(ids >= 2, ids - 2, torch.full_like(ids, -1))
    return gr, rows


def test_program_stamps_only_stamped_layers_in_order_and_is_bit_identical():
    L = 6
    gr0, rows = _gr(L, None)
    pg.PeerRoundProgram(gr0, rows).run()
    sp = ps.PeerSplit(L, "cpu", stride=2)  # layers 1, 3, 5
    gr1, _ = _gr(L, sp)
    pg.PeerRoundProgram(gr1, rows).run()
    assert [l for l, _ in gr0.kernels.puts] == list(range(L)) == [l for l, _ in gr1.kernels.puts]
    for (_, a), (_, b) in zip(gr0.kernels.puts, gr1.kernels.puts):
        assert torch.equal(a, b)
    assert gr0.peer.experts.seen == []
    assert sorted({l for l, _ in gr1.peer.experts.seen}) == [1, 3, 5]
    T = sp.trace.tolist()
    for l in range(L):
        row = T[l][: ps.SEQ]
        if l in sp.layer_set:
            assert all(v > 0 for v in row) and row == sorted(row), (l, row)  # CLS < WHERE < ALIGN < .. < EPI
        else:
            assert all(v == 0 for v in row), (l, row)
    assert sp.stamps_launched == 3 * 7


def test_inactive_split_stamps_nothing():
    sp = ps.PeerSplit(4, "cpu", stride=1)
    sp.active = lambda: False
    gr, rows = _gr(4, sp)
    pg.PeerRoundProgram(gr, rows).run()
    assert sp.stamps_launched == 0 and int(sp.trace.abs().sum()) == 0 and gr.peer.experts.seen == []


# -- the clock line ------------------------------------------------------------------------------------------------------------------
def _clock_round(clk, P, S):
    clk.before(0)
    clk.trace.copy_(torch.tensor(P, dtype=torch.int64))
    if clk.split is not None:
        clk.split.trace.copy_(torch.tensor(S, dtype=torch.int64))
    return clk.after(rows=8, wall_s=0.015, arm_s=0.0, replays=1, eager_rounds=0)


def test_peergraph_line_carries_split_fields_only_with_a_split():
    L = 6
    sp = ps.PeerSplit(L, "cpu", stride=2)
    P, S = _tables(L, set(sp.layer_set))
    lines = []
    clk = pg.PeerGraphClock(L, "cpu", rank=1, seat=0, every=1, per_line=1, emit=lines.append, split=sp)
    clk._period = None
    _clock_round(clk, P, S)
    f = dict(kv.split("=", 1) for kv in lines[-1].split()[1:])
    assert f["split_chain"] == "lean" and f["split_gemm2_us"] == "13.0/13.0" and f["compute_layer_us"]
    plain = pg.PeerGraphClock(L, "cpu", rank=1, seat=0, every=1, per_line=1, emit=lines.append)
    plain._period = None
    _clock_round(plain, P, S)
    assert "split_" not in lines[-1]


# -- MOE-LEAN hook + switch ----------------------------------------------------------------------------------------------------------
def test_lean_calls_the_hook_after_each_stage_in_order():
    src = inspect.getsource(lean.lean_marlin_moe)
    fn = ast.parse(src.lstrip()).body[0]
    order = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "st" and node.args:
            order.append((node.lineno, node.args[0].value))
    assert [n for _, n in sorted(order)] == ["align", "gemm1", "act", "gemm2", "epilog"]
    lines = src.splitlines()
    pos = {n: l for l, n in order}
    first = lambda pat: next(i + 1 for i, s in enumerate(lines) if pat in s)  # noqa: E731
    assert first("moe_align_block_size(") < pos["align"]  # formhp-detalign-1031: the deterministic drop-in < first("moe_wna16_marlin_gemm(") < pos["gemm1"] < first("silu_and_mul(")
    assert first("intermediate_cache3.zero_()") < pos["act"] < pos["gemm2"] < first("launch_epilog(") < pos["epilog"]


def test_stamp_scope_restores_the_previous_hook():
    a, b = (lambda n: None), (lambda n: None)
    assert lean._STAMP is None
    with lean.stamp_scope(a):
        assert lean._STAMP is a
        with lean.stamp_scope(b):
            assert lean._STAMP is b
        assert lean._STAMP is a
    assert lean._STAMP is None


def test_switch_and_default_stride(monkeypatch):
    from flliper.srt.environ import envs

    assert bool(envs.FLLIPER_FORMHP_PEERSPLIT_CLOCK.get()) is True and int(envs.FLLIPER_FORMHP_PEERSPLIT_STRIDE.get()) == 12
    sp = ps.peersplit_from_env(48, "cpu")
    assert sorted(sp.layer_set) == [6, 18, 30, 42]
    monkeypatch.setenv("FLLIPER_FORMHP_PEERSPLIT_CLOCK", "0")
    assert ps.peersplit_from_env(48, "cpu") is None
    monkeypatch.setenv("FLLIPER_FORMHP_PEERSPLIT_CLOCK", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_PEERSPLIT_STRIDE", "0")
    assert ps.peersplit_from_env(48, "cpu") is None
    monkeypatch.delenv("FLLIPER_FORMHP_PEERSPLIT_STRIDE")
    clk = pg.peergraph_clock_from_env(48, "cpu", rank=1, seat=0)
    assert clk is not None and clk.split is not None and len(clk.split.layer_set) == 4
