# SPDX-License-Identifier: Apache-2.0
"""formhp-gdnconvfold-1101 (FORMHP-GDN-CONV-FOLD): the GDN target-verify's causal conv as the ReplaySSM verify kernel's prologue.

Today (after formhp-gdnfuse-1101) the core of a GDN layer's verify is two graph nodes: ``causal_conv1d_update`` (reads the pool's conv window,
writes the conv output [T, dim] and the intermediate windows) and the ReplaySSM verify kernel, which reads that output as q / k / v. The conv
is channel-wise (a 4-tap window per channel), so a verify program can compute the taps of exactly the channels it loads: q / k of its k head
(``i_h * K .. +K``, ``H*K + i_h*K .. +K``) and the value channels of its V tile (``2*H*K + i_hv*V + o_v``). The kernel then reads the PRE-conv
packed rows and the pool window directly, and writes the intermediate windows for its own channels (q / k by the one program per k head that
already writes the k cache, v by the program that owns the tile) -- one node less per GDN layer, the conv output [T, dim] never leaves the chip.

The arithmetic, op for op (``gdn_replayssm_spec_decode._fold_conv_tile``): the conv kernel's per-element sequence -- fp32 accumulator from the bias,
the KW taps in order ``acc += x_tap * w_j`` (the product in the activation dtype, as the kernel's), SiLU ``acc / (1 + exp(-acc))`` in fp32, the
store's cast to the activation dtype, the verify kernel's load back to fp32 -- is evaluated per element with the same inputs (the window's
registers col0 .. col{KW-2} are the pool values for tokens before the window, the packed x rows otherwise). Padding rows / masked channels
read what the old loads' masks read (0). The check is not argued but run: the first eager call per geometry compares, on synthetic windows of
1 / 8 / 48 rows with the live geometry, dtypes and the layer's conv weights, the old pair (conv kernel with ``write_state=False`` then the
verify kernel on the conv output) with the folded kernel -- ``o``, every cache the verify writes (d, k, g, raw v / k) and the intermediate
windows within the tolerance of ``formhp_tolerance`` (the summation order is free; the raw-k residual by the precise-k contract), the pool untouched (an integrity
check), one padded request included; a deviation beyond it keeps the pair for the rest of the boot. In a capture
without a verdict the pair runs. Switch ``FLLIPER_FORMHP_GDN_CONV_FOLD`` (default on; 0 = conv node + verify node as before).

Out of scope (the pair keeps running): tree drafts, a request in the flush state (the verify launch of this line never meets one -- the fold
runs every commit), widths other than 3 / 4, mixed dtypes of x / pool / weight / bias / windows, a non-SiLU activation, CPU outside the interpreter.

Fremdprojekte: Basalt ``mid_chain`` fuses dense_tc_pair + dec_gdn_rec + dense_tc into one persistent CUDA kernel of its own engine (not liftable);
FLA / sglang ``fused_sigmoid_gating_delta_rule_update`` takes post-conv q / k / v; vLLM ``fused_recurrent_gated_delta_rule_packed_decode`` fuses
a non-speculative decode; FlashInfer's GDN verify has its own state layout. The conv-in-prologue form is this kernel's.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Tuple

import torch

from flliper.srt.layers.formhp_tolerance import tol_pair

logger = logging.getLogger(__name__)

#: (requests, tokens per request) of the boot self-test: 1 / 8 / 48 rows
SELFTEST_SHAPES = ((1, 1), (1, 8), (6, 8))


class FoldState:
    """Self-test verdict per geometry key (absent = not run) and the reason."""

    ok: Dict[tuple, bool] = {}
    why: Dict[tuple, str] = {}


def on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_GDN_CONV_FOLD.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return True


def _interpreting() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0") == "1"


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def rawk_diagnosis(k_got, rk_got, k_ref, rk_ref) -> str:
    """formhp-gdnfolddiag-1101: WHICH arithmetic differs when only the raw-k residual does (every boot since the fold: "rows=1: the raw k
    cache differs", o / d / k / g / raw v bit-equal). k_precise = bf16 k + residual per (slot, head, position) row over K. A ratio
    k_precise(fold) / k_precise(ref) CONSTANT along a row = the per-row L2-norm factor k_rnorm differs (the tl.sum reduction order of a
    computed vs a loaded tile); a ratio varying per element = the conv value itself differs. One line, read by the next boot."""
    try:
        pg = k_got.float() + rk_got.float()
        pr = k_ref.float() + rk_ref.float()
        diff = (rk_got.float() != rk_ref.float())
        rows = diff.reshape(-1, diff.shape[-1]).any(-1)
        n_rows = int(rows.sum())
        if n_rows == 0:
            return "[diag: no differing row]"
        g2, r2 = pg.reshape(-1, pg.shape[-1])[rows], pr.reshape(-1, pr.shape[-1])[rows]
        ok = r2.abs() > 1e-20
        ratio = torch.where(ok, g2 / torch.where(ok, r2, torch.ones_like(r2)), torch.ones_like(r2))
        lo = torch.where(ok, ratio, torch.full_like(ratio, float("inf"))).min(-1).values
        hi = torch.where(ok, ratio, torch.full_like(ratio, float("-inf"))).max(-1).values
        spread = (hi - lo).abs()
        const = int((spread <= 4e-7).sum())   # ~3 fp32 ulp of a ratio near 1: one shared scalar per row
        dev_r = float((torch.where(ok, ratio, torch.ones_like(ratio)) - 1.0).abs().max())
        return (f"[diag: {int(diff.sum())} residual elements in {n_rows} rows differ, max |d residual| "
                f"{float((rk_got.float() - rk_ref.float()).abs().max()):.3e}; ratio fold/ref constant along the row in {const} of {n_rows} "
                f"rows (max |ratio - 1| {dev_r:.2e}) -> {'the per-row L2 norm (reduction order)' if const == n_rows else 'the conv value per element'}]")
    except Exception as exc:  # noqa: BLE001 -- a diagnosis never fails the self-test line
        return f"[diag failed: {type(exc).__name__}: {exc}]"


#: formhp-p2b-1107: the raw-k residual cache's contract. k_precise = bf16 k + bf16 residual is a ~16-bit-mantissa value (the residual itself is
#: stored in bf16: its own quantisation is 2^-16 of |k|). The fold's L2-norm reduction may sum in another ORDER than the reference's (the 1101
#: boots: "rows=1: the raw k cache differs", o / d / k / g / raw v bit-equal): k_rnorm one fp32 ulp off flips an occasional residual rounding by one
#: residual ulp. Reduction order is free (Plan 5K P2b: "Rechenreihenfolge frei"); a deviation of the PRECISE k beyond 2 residual quanta is not.
RAWK_REL = 2.0 ** -15


def rawk_within_contract(k_got, rk_got, k_ref, rk_ref, rel: Optional[float] = None) -> Tuple[bool, float]:
    """(ok, worst deviation relative to the row's largest |k_precise|): the precise k (bf16 k + residual, fp32) of the fold against the reference's,
    element by element, within ``rel`` of the largest magnitude of its row (K) -- not of the single element, whose own value may sit near 0. ``k``
    itself is compared by the tolerance by the caller."""
    rel = RAWK_REL if rel is None else float(rel)
    pg = k_got.float() + rk_got.float()
    pr = k_ref.float() + rk_ref.float()
    if not torch.equal(torch.isfinite(pg), torch.isfinite(pr)):   # a NaN / Inf only one side has: outside any contract
        return False, float("inf")
    fin = torch.isfinite(pr)      # synthetic data may overflow in BOTH paths: the finite part is compared
    pg, pr = torch.where(fin, pg, torch.zeros_like(pg)), torch.where(fin, pr, torch.zeros_like(pr))
    scale = pr.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
    worst = float(((pg - pr).abs() / scale).max()) if pg.numel() else 0.0
    return worst <= rel, worst


FE_NAME = "gdn-conv-fold"


def _fe_folded() -> None:
    """formhp-p2b-1107 (§3b): FEATURE-EFFECT ``gdn-conv-fold`` -- one count per GDN layer whose verify takes the folded kernel (a plan hit happens while the
    verify graph is captured: ``folded_layers`` per capture = the causal-conv graph nodes the round no longer runs; target 36 = every GDN layer). The us per round
    is read in the first boot from FORMHP-DENSECLOCK-FINE gdn_block.core (the conv node was part of it) against the previous form. Never raises."""
    try:
        from flliper.srt import feature_effect as fe

        fe.register(FE_NAME, "folded_layers", 36.0, None, cost="none in the round (one graph node less per GDN layer)", lower_is_better=False,
                    physics_src="plan_5k_alle_bs_1107_P2b(conv in den ReplaySSM-Kern)")
        fe.count(FE_NAME, "folded_layers", 1.0)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


#: formhp-p2b-1107: the self-test judges every NUMERIC output by the one tolerance contract (formhp_tolerance).


def within_tol(got: torch.Tensor, ref: torch.Tensor) -> Tuple[bool, float]:
    """(ok, worst relative deviation) under the one contract of ``formhp_tolerance`` (``max|got - ref| <= TOL_REL[dtype] * max|ref|``, non-finite values on the
    same elements); a shape mismatch fails."""
    ok, _why, rel = tol_pair(ref, got)
    return ok, rel


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1).contiguous().view(torch.uint8)


def _geometry_key(layer, layer_cache, x: torch.Tensor, kw: int) -> tuple:
    rv = getattr(layer_cache, "replayssm_rawv", None)
    return (int(layer.num_k_heads), int(layer.head_k_dim), int(layer.num_v_heads), int(layer.head_v_dim), int(x.shape[1]), int(kw),
            str(x.dtype), str(layer_cache.temporal.dtype), str(layer_cache.replayssm_d.dtype), rv is not None, str(x.device))


def plan(layer, mixed_qkv: torch.Tensor, conv_states: torch.Tensor, intermediate_conv_window: torch.Tensor,
         intermediate_state_indices: torch.Tensor, layer_cache, batch_size: int, draft_token_num: int,
         max_spec_len: Optional[int] = None) -> Optional[dict]:
    """The folded conv's arguments for this verify (``gdn_replayssm_spec_decode(conv=...)``), or None where the pair must run (the caller then
    runs ``_target_verify_conv`` as before). Runs the self-test once per geometry on an eager call."""
    if not on():
        return None
    try:
        import triton  # noqa: F401
    except ImportError:  # pragma: no cover
        return None
    x = mixed_qkv
    if not (x.is_cuda or _interpreting()) or x.dim() != 2 or x.stride(1) != 1:
        return None
    w = layer.conv_weights
    bias = layer.bias
    act = layer.activation
    if act not in (True, "silu", "swish"):
        return None
    if w.dim() != 2 or int(w.shape[1]) not in (3, 4) or int(w.shape[0]) != int(x.shape[1]):
        return None
    kw = int(w.shape[1])
    if int(conv_states.shape[1]) != int(x.shape[1]) or int(conv_states.shape[2]) != kw - 1 or conv_states.dim() != 3:
        return None
    if intermediate_conv_window is None or intermediate_conv_window.dim() != 4 or tuple(intermediate_conv_window.shape[2:]) != (int(x.shape[1]), kw - 1):
        return None
    if int(intermediate_conv_window.shape[1]) < int(draft_token_num) or int(x.shape[0]) != int(batch_size) * int(draft_token_num):
        return None
    dts = {x.dtype, conv_states.dtype, w.dtype, intermediate_conv_window.dtype}
    if bias is not None:
        dts.add(bias.dtype)
    if len(dts) != 1:
        return None
    if int(x.shape[1]) != 2 * int(layer.num_k_heads) * int(layer.head_k_dim) + int(layer.num_v_heads) * int(layer.head_v_dim):
        return None
    key = _geometry_key(layer, layer_cache, x, kw)
    ok = FoldState.ok.get(key)
    if ok is False:
        return None
    if ok is None:
        if _capturing():
            return None
        try:
            ok, why = selftest(layer, layer_cache, x, kw, int(max_spec_len if max_spec_len is not None else draft_token_num))
        except Exception as exc:  # noqa: BLE001 -- an optimisation: any failure keeps the pair
            ok, why = False, f"{type(exc).__name__}: {str(exc)[:300]}"
        FoldState.ok[key], FoldState.why[key] = bool(ok), why
        (logger.info if ok else logger.error)("FORMHP-GDN-CONV-FOLD self-test %s (H=%d K=%d HV=%d V=%d width=%d: %s)",
                                              "PASSED" if ok else "FAILED -> conv node + verify node", int(layer.num_k_heads),
                                              int(layer.head_k_dim), int(layer.num_v_heads), int(layer.head_v_dim), kw, why)
        if not ok:
            return None
    _fe_folded()
    return dict(x=x, pool=conv_states, weight=w, bias=bias, rows=intermediate_state_indices[:batch_size], inter=intermediate_conv_window,
                silu=True)


def selftest(layer, layer_cache, x_like: torch.Tensor, kw: int, max_spec_len: int, shapes=SELFTEST_SHAPES,
             seed: int = 20261101) -> Tuple[bool, str]:
    """Synthetic verify windows with the live geometry, dtypes and the layer's conv weights: the old pair (conv kernel ``write_state=False`` on
    the pool, then the verify kernel on the conv output) vs the folded kernel -- ``o``, every cache the verify writes and the intermediate
    windows within the tolerance, the pool untouched."""
    from flliper.srt.layers.attention.fla.gdn_replayssm_spec_decode import gdn_replayssm_spec_decode
    from flliper.srt.layers.attention.mamba.causal_conv1d_triton import causal_conv1d_update

    dev = x_like.device
    dt = x_like.dtype
    H, K = int(layer.num_k_heads), int(layer.head_k_dim)
    HV, V = int(layer.num_v_heads), int(layer.head_v_dim)
    dim = int(x_like.shape[1])
    d_like, kc_like = layer_cache.replayssm_d, layer_cache.replayssm_k
    rv_like, rk_like = getattr(layer_cache, "replayssm_rawv", None), getattr(layer_cache, "replayssm_rawk", None)
    L = int(d_like.shape[-2])
    gen = torch.Generator(device=dev).manual_seed(seed)

    def rnd(shape, dtype, scale=1.0):
        return (torch.randn(shape, generator=gen, device=dev, dtype=torch.float32) * scale).to(dtype)

    tried = 0
    rawk_worst, worst_all = 0.0, 0.0
    for B, S in shapes:
        S = min(S, max(1, int(max_spec_len)))
        T = B * S
        x_big = rnd((T, dim + 64), dt)
        x = x_big[:, :dim]  # the in_proj split's row stride, unit column stride
        nslot = B + 1
        pool = rnd((nslot, dim, kw - 1), dt)
        A_log = rnd((HV,), torch.float32, 0.1)
        dt_bias = rnd((HV,), torch.float32, 0.1)
        ab = rnd((T, 2 * HV + 3), dt)
        a, b = ab[:, :HV], ab[:, HV:2 * HV]
        ckpt = rnd((nslot, HV, V, K), layer_cache.temporal.dtype, 0.2)
        d0 = rnd((nslot, HV, L, V), d_like.dtype, 0.2)
        k0 = rnd((nslot, H, L, K), kc_like.dtype, 0.2)
        g0 = -torch.rand((nslot, HV, L), generator=gen, device=dev) * 0.5
        rv0 = None if rv_like is None else rnd((nslot, HV, L, V), rv_like.dtype, 0.01)
        rk0 = None if rk_like is None else rnd((nslot, H, L, K), rk_like.dtype, 0.01)
        hist = max(0, L - S)
        wp = torch.randint(0, hist + 1, (nslot,), generator=gen, device=dev, dtype=torch.int32)
        cb = torch.randint(0, L, (nslot,), generator=gen, device=dev, dtype=torch.int32)
        fl = torch.zeros(nslot, dtype=torch.int8, device=dev)
        qsl = torch.arange(0, T + 1, S, dtype=torch.int32, device=dev)
        slots = list(range(1, B + 1))
        if B > 1:
            slots[-1] = -1  # one padded request: no conv, no windows, zero rows
        slot_t = torch.tensor(slots, dtype=torch.int32, device=dev)
        rows_t = torch.arange(B, dtype=torch.int32, device=dev)

        def caches():
            return (d0.clone(), k0.clone(), g0.clone(), None if rv0 is None else rv0.clone(), None if rk0 is None else rk0.clone())

        def launch(q, k, v, out, c, conv):
            gdn_replayssm_spec_decode(
                q=q, k=k, v=v, a=a, b=b, A_log=A_log, dt_bias=dt_bias, checkpoint_state=ckpt, d_cache=c[0], k_cache=c[1], g_cache=c[2],
                rawv_cache=c[3], rawk_cache=c[4], beta_cache=None, out=out, query_start_loc=qsl, ssm_state_indices=slot_t,
                replay_indices=rows_t, write_pos=wp, cache_base=cb, is_flush=fl, max_cache_len=L, max_spec_len=S,
                scale=K ** -0.5, use_qk_l2norm_in_kernel=True, null_block_id=-1, launch_mode="verify", conv=conv,
            )

        # the old pair: conv kernel (reads the pool, writes the conv output and the windows), then the verify kernel on its output
        pool_ref = pool.clone()
        inter_ref = torch.full((max(B, 2), S, dim, kw - 1), 5, dtype=dt, device=dev)
        conv_out = x.new_empty((B, S, dim)).transpose(1, 2)
        causal_conv1d_update(x.view(B, S, dim).transpose(1, 2), pool_ref, layer.conv_weights, layer.bias, "silu", out=conv_out,
                             conv_state_indices=slot_t, intermediate_conv_window=inter_ref, intermediate_state_indices=rows_t,
                             write_state=False)
        post = conv_out.transpose(1, 2).reshape(T, dim)
        qr, kr, vr = (post[:, :H * K].reshape(T, H, K), post[:, H * K:2 * H * K].reshape(T, H, K), post[:, 2 * H * K:].reshape(T, HV, V))
        c_ref = caches()
        o_ref = torch.empty((T, HV, V), dtype=dt, device=dev)
        launch(qr, kr, vr, o_ref, c_ref, None)

        # the folded kernel: pre-conv views, the pool read in place
        pool_got = pool.clone()
        inter_got = torch.full((max(B, 2), S, dim, kw - 1), 5, dtype=dt, device=dev)
        qp, kp, vp = (x[:, :H * K].view(T, H, K), x[:, H * K:2 * H * K].view(T, H, K), x[:, 2 * H * K:].view(T, HV, V))
        c_got = caches()
        o_got = torch.empty((T, HV, V), dtype=dt, device=dev)
        launch(qp, kp, vp, o_got, c_got, dict(x=x, pool=pool_got, weight=layer.conv_weights, bias=layer.bias, rows=rows_t, inter=inter_got,
                                              silu=True))

        tag = f"rows={T}"
        ok_o, rel_o = within_tol(o_got, o_ref)
        if not ok_o:
            bad = int((o_got.float() != o_ref.float()).sum())
            return False, f"{tag}: {bad} of {o_ref.numel()} verify outputs differ beyond the tolerance (worst {rel_o:.2e} of the max)"
        worst_all = max(worst_all, rel_o)
        for name, g_, r_ in zip(("d", "k", "g", "raw v", "raw k"), c_got, c_ref):
            if g_ is None:
                continue
            if name == "raw k":   # the precise k (bf16 k + residual) within its contract, not the residual's own bits
                ok_rk, worst = rawk_within_contract(c_got[1], c_got[4], c_ref[1], c_ref[4])
                rawk_worst = max(rawk_worst, worst)
                if not ok_rk:
                    why = f"{tag}: the {name} cache differs beyond the contract (worst {worst:.2e} of the row max, allowed {RAWK_REL:.2e})"
                    return False, why + " " + rawk_diagnosis(c_got[1], c_got[4], c_ref[1], c_ref[4])
                continue
            ok_c, rel_c = within_tol(g_, r_)
            worst_all = max(worst_all, rel_c)
            if not ok_c:
                return False, f"{tag}: the {name} cache differs beyond the tolerance (worst {rel_c:.2e} of the max)"
        ok_w, rel_w = within_tol(inter_got, inter_ref)
        if not ok_w:
            return False, f"{tag}: the intermediate conv windows differ beyond the tolerance (worst {rel_w:.2e})"
        if not torch.equal(_bits(pool_got), _bits(pool)):   # an integrity check, not a numerical one: the fold only READS the pool
            return False, f"{tag}: the pool changed"
        worst_all = max(worst_all, rel_w)
        tried += 1
    rows = ','.join(str(b * min(s, max(1, int(max_spec_len)))) for b, s in shapes)
    return True, (f"{tried} windows within the tolerance (rows {rows}): o / d / k / g / raw v / intermediate windows worst {worst_all:.2e} of the max, the precise k "
                  f"(bf16 k + raw-k residual) worst {rawk_worst:.2e} of its row max <= {RAWK_REL:.2e}, the pool untouched; the summation order is free "
                  "(formhp-p2b-1107)")
