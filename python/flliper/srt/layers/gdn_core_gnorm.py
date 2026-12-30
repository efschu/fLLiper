"""formhp-gdnfuse-1029 (FORMHP-GDN-CORE-GNORM): the GDN block's gated RMSNorm as the epilogue of the ReplaySSM verify kernel -- one graph
node less per GDN layer, bit-identical to the kernel followed by ``layernorm_gated._layer_norm_fwd_1pass_kernel``.

Measured on formb178d (FORMHP-DENSECLOCK-FINE, per GDN layer x 36, median): bs6 gnorm 4.1 us, split 4.7 us next to in_proj 34.8 / core 32.1 /
out_proj 11.3 (block 87 against a byte floor of ~43 us); ~3.7 us is the fixed cost of a small graph node. The split goes with
``FLLIPER_FORMHP_GDN_SPLIT_VIEWS`` (strided views, qwen3_5.py); the gnorm goes here.

Why here and not in out_proj: at 17..64 rows the out_proj lane is the tuned W8A8 GEMM (cutlass / torch / triton backend behind the sgl-kernel
per-token quantiser), whose activation quantiser is a CUDA kernel with no CPU reference -- folding the norm into it cannot be proven
bit-identical off the card; the W8A16 GEMV form is FORMHP-GDN-OUT (calibrated, slower than the W8A8 pair at 48 rows: formb170 +2.7 ms with
GDN-IN). Why not inside a core program: the verify kernel tiles V by 64 (BV), a head row is 128 -- so the LAST of a head's V-tile programs
(arrival counter, the split-K pattern of formhp_fp8_gemv / GDN-OUT) normalises the head's rows after both tiles are stored.

Bit-identity: the epilogue reads ``o`` back as stored (bf16) and runs the 1-pass kernel's ops in its order; the row sum is the 1-pass
kernel's tree on the card (``gdn_out_fused._row_ssq_1pass``: in-lane fma chain over 8 columns, 16-lane butterfly 8/4/2/1) -- valid where the
1-pass kernel tiles 2 or 4 rows per program (``calc_rows_per_block``: T x HV >= 2 x SMs + 1 rows; a one-row tile lays a row over 32 lanes,
another tree) -> declined below that. Boot self-test (first eager call per geometry, never inside a capture): synthetic verify windows of
1 / 8 / 48 rows (one padded request), fused vs the kernel + the module's own norm, ``o`` and ``y`` bitwise; any difference keeps the pair
for the rest of the boot. Switch ``FLLIPER_FORMHP_GDN_CORE_GNORM`` (default on).
"""

from __future__ import annotations

from flliper.srt.layers.formhp_tolerance import tol_pair  # formhp-p2b-1107: the one tolerance contract (no bit-identity criterion)

import logging
import os
from typing import Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

#: requests per verify the arrival counters cover (Form B: 6 seats)
COUNTER_MAX_REQUESTS = 64
#: (requests, tokens per request) of the boot self-test: 1 / 8 / 48 rows
SELFTEST_SHAPES = ((1, 1), (1, 8), (6, 8))


class GnormRequest:
    """The model's offer to the attention backend: ``norm(core, z)`` may run inside the core kernel. ``done`` / ``y`` are set when it did
    (``y`` [T, HV, V], the normed rows); otherwise the model runs ``norm`` itself."""

    __slots__ = ("z", "norm", "done", "y")

    def __init__(self, z: torch.Tensor, norm) -> None:
        self.z = z
        self.norm = norm
        self.done = False
        self.y: Optional[torch.Tensor] = None


class CoreGnormState:
    """Self-test verdict per geometry key (absent = not run) and the reason."""

    ok: Dict[tuple, bool] = {}
    why: Dict[tuple, str] = {}


def core_gnorm_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_GDN_CORE_GNORM.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return True


def _interpreting() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0") == "1"


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def norm_why(norm) -> str:
    """'' when ``norm`` is the 1-pass gated RMSNorm the epilogue reproduces, else the first reason it is not."""
    from flliper.srt.layers.attention.fla import layernorm_gated as lg

    if not isinstance(norm, lg.RMSNorm):
        return f"norm is {type(norm).__name__}, not layernorm_gated.RMSNorm"
    if lg._use_cpu or lg._is_npu:
        return "norm runs the CPU / NPU kernel"
    if getattr(norm, "bias", None) is not None:
        return "norm has a bias"
    if not getattr(norm, "norm_before_gate", False):
        return "gate before norm"
    act = getattr(norm, "activation", "swish")
    if act not in ("swish", "silu", "sigmoid"):
        return f"activation {act!r}"
    w = norm.weight
    if w.dim() != 1 or not w.is_contiguous():
        return "weight layout"
    if getattr(norm, "group_size", None) not in (None, int(w.shape[0])):
        return f"group size {norm.group_size}"
    return ""


def rows_per_block(rows: int, device) -> int:
    """ROWS_PER_BLOCK the 1-pass kernel picks for ``rows`` rows (its tree is the epilogue's for 2 and 4)."""
    from flliper.srt.layers.attention.fla.layernorm_gated import calc_rows_per_block

    try:
        return int(calc_rows_per_block(int(rows), device))
    except Exception:  # noqa: BLE001 -- no device properties: the one-row tile (decline)
        return 1


def gate_3d(z: torch.Tensor, T: int, HV: int, V: int) -> Optional[torch.Tensor]:
    """``z`` as the [T, HV, V] view the epilogue indexes (row stride free, head stride V, unit column stride), or None."""
    if z.dim() == 2:
        if z.shape == (T * HV, V) and z.is_contiguous():
            z = z.view(T, HV, V)
        elif z.shape == (T, HV * V) and z.stride(1) == 1:
            z = z.unflatten(1, (HV, V))
        else:
            return None
    if z.dim() != 3 or tuple(z.shape) != (T, HV, V) or z.stride(2) != 1 or z.stride(1) != V:
        return None
    return z


def _counters(owner, layer_id: int, hv: int, device, *, allocate: bool) -> Optional[torch.Tensor]:
    """The layer's arrival counters on ``owner`` (the attention backend: one runner's layers never overlap, two runners never share),
    zero at allocation and after every launch. Allocated on an eager call only: a capture bakes the pointer."""
    store = owner.__dict__.setdefault("_gdn_core_gnorm_cnt", {})
    key = (int(layer_id), str(device), int(hv))
    got = store.get(key)
    if got is None and allocate:
        got = store[key] = torch.zeros(COUNTER_MAX_REQUESTS * int(hv), dtype=torch.int32, device=device)
    return got


def _geometry_key(norm, out, q, layer_cache) -> tuple:
    T, HV, V = out.shape
    rv = getattr(layer_cache, "replayssm_rawv", None)
    return (int(HV), int(V), int(q.shape[1]), int(q.shape[2]), str(out.dtype), str(q.dtype), str(layer_cache.temporal.dtype),
            str(layer_cache.replayssm_d.dtype), rv is not None, getattr(norm, "activation", "swish"), float(norm.eps), str(out.device))


def prepare(req: Optional[GnormRequest], owner, layer_id: int, out: torch.Tensor, *, q, k, layer_cache, batch: int,
            max_spec_len: int, verify_kwargs: dict) -> Optional[dict]:
    """The epilogue's arguments for this verify launch (``gdn_replayssm_spec_decode(gnorm=...)``), or None where it would not be the pair's
    bits or cannot run here (the caller then leaves ``req.done`` False and the model runs its norm). ``verify_kwargs``: the backend's
    tile / precision keywords, so the self-test launches the variant production launches."""
    if req is None or not core_gnorm_on():
        return None
    try:
        import triton  # noqa: F401
    except ImportError:  # pragma: no cover
        return None
    if not (out.is_cuda or _interpreting()):
        return None
    norm = req.norm
    if norm_why(norm):
        return None
    if out.dim() != 3:
        return None
    T, HV, V = (int(s) for s in out.shape)
    gpu_tree = not _interpreting()
    if int(norm.weight.shape[0]) != V or (gpu_tree and V != 128):
        return None  # the card's tree is the 1-pass kernel's at one 128-column head
    if not out.is_contiguous() or batch > COUNTER_MAX_REQUESTS or T == 0:
        return None
    z = gate_3d(req.z, T, HV, V)
    if z is None:
        return None
    if rows_per_block(T * HV, out.device) < 2:
        return None
    capturing = _capturing()
    key = _geometry_key(norm, out, q, layer_cache)
    ok = CoreGnormState.ok.get(key)
    if ok is False:
        return None
    if ok is None:
        if capturing:
            return None
        try:
            ok, why = selftest(norm, out, q, k, layer_cache, max_spec_len, verify_kwargs)
        except Exception as exc:  # noqa: BLE001 -- an optimisation: any failure keeps the pair
            ok, why = False, f"{type(exc).__name__}: {exc}"
        CoreGnormState.ok[key], CoreGnormState.why[key] = bool(ok), why
        (logger.info if ok else logger.error)("FORMHP-GDN-CORE-GNORM self-test %s (HV=%d V=%d: %s)",
                                              "PASSED" if ok else "FAILED -> core + gnorm", HV, V, why)
        if not ok:
            return None
    cnt = _counters(owner, layer_id, HV, out.device, allocate=not capturing)
    if cnt is None:
        return None
    return dict(z=z, weight=norm.weight, y=torch.empty_like(out), cnt=cnt, eps=float(norm.eps),
                swish=getattr(norm, "activation", "swish") != "sigmoid", gpu_tree=gpu_tree)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def selftest(norm, out_like, q_like, k_like, layer_cache, max_spec_len: int, verify_kwargs: dict, shapes=SELFTEST_SHAPES,
             seed: int = 20261029) -> Tuple[bool, str]:
    """Synthetic verify windows with the live geometry and dtypes: the verify kernel + ``norm`` (the production pair) vs the kernel with
    the epilogue, ``o`` and ``y`` bitwise. A window whose 1-pass tile is one row is skipped (the epilogue declines there)."""
    from flliper.srt.layers.attention.fla.gdn_replayssm_spec_decode import gdn_replayssm_spec_decode

    dev = out_like.device
    _, HV, V = out_like.shape
    H, K = int(q_like.shape[1]), int(q_like.shape[2])
    d_like, kc_like = layer_cache.replayssm_d, layer_cache.replayssm_k
    rv_like, rk_like = getattr(layer_cache, "replayssm_rawv", None), getattr(layer_cache, "replayssm_rawk", None)
    L = int(d_like.shape[-2])
    gen = torch.Generator(device=dev).manual_seed(seed)

    def rnd(shape, dtype, scale=1.0):
        return (torch.randn(shape, generator=gen, device=dev, dtype=torch.float32) * scale).to(dtype)

    gpu_tree = not _interpreting()
    tried = 0
    for B, S in shapes:
        S = min(S, max(1, int(max_spec_len)))
        T = B * S
        if rows_per_block(T * HV, dev) < 2:
            continue
        q = rnd((T, H, K), q_like.dtype)
        k = rnd((T, H, K), k_like.dtype)
        v = rnd((T, HV, V), q_like.dtype, 0.5)
        ab = rnd((T, 2 * HV + 3), q_like.dtype)
        a, b = ab[:, :HV], ab[:, HV:2 * HV]
        zbig = rnd((T, HV * V + 64), out_like.dtype, 1.3)
        z = zbig[:, :HV * V].view(T, HV, V)  # strided, as the split views hand it
        A_log = rnd((HV,), torch.float32, 0.1)
        dt_bias = rnd((HV,), torch.float32, 0.1)
        nslot, nrow = B + 1, B + 1
        ckpt = rnd((nslot, HV, V, K), layer_cache.temporal.dtype, 0.2)
        d_c = rnd((nrow, HV, L, V), d_like.dtype, 0.2)
        k_c = rnd((nrow, H, L, K), kc_like.dtype, 0.2)
        g_c = -torch.rand((nrow, HV, L), generator=gen, device=dev) * 0.5
        rv = None if rv_like is None else rnd((nrow, HV, L, V), rv_like.dtype, 0.01)
        rk = None if rk_like is None else rnd((nrow, H, L, K), rk_like.dtype, 0.01)
        hist = max(0, L - S)
        wp = torch.randint(0, hist + 1, (nrow,), generator=gen, device=dev, dtype=torch.int32)
        cb = torch.randint(0, L, (nrow,), generator=gen, device=dev, dtype=torch.int32)
        fl = torch.zeros(nrow, dtype=torch.int8, device=dev)
        qsl = torch.arange(0, T + 1, S, dtype=torch.int32, device=dev)
        slots = list(range(1, B + 1))
        if B > 1:
            slots[-1] = -1  # one padded request: its zero rows are normalised too
        slot_t = torch.tensor(slots, dtype=torch.int32, device=dev)
        rows_t = torch.arange(B, dtype=torch.int32, device=dev)
        cnt = torch.zeros(B * HV, dtype=torch.int32, device=dev)

        def launch(out, gn):
            gdn_replayssm_spec_decode(
                q=q, k=k, v=v, a=a, b=b, A_log=A_log, dt_bias=dt_bias, checkpoint_state=ckpt, d_cache=d_c, k_cache=k_c, g_cache=g_c,
                rawv_cache=rv, rawk_cache=rk, beta_cache=None, out=out, query_start_loc=qsl, ssm_state_indices=slot_t,
                replay_indices=rows_t, write_pos=wp, cache_base=cb, is_flush=fl, max_cache_len=L, max_spec_len=S,
                scale=K ** -0.5, use_qk_l2norm_in_kernel=True, null_block_id=-1, launch_mode="verify", gnorm=gn, **verify_kwargs,
            )

        for _ in range(2):
            o_ref = torch.empty((T, HV, V), dtype=out_like.dtype, device=dev)
            launch(o_ref, None)
            y_ref = norm(o_ref.view(T * HV, V), z).view(T, HV, V)
            o_got = torch.empty_like(o_ref)
            y_got = torch.empty_like(o_ref)
            launch(o_got, dict(z=z, weight=norm.weight, y=y_got, cnt=cnt, eps=float(norm.eps),
                               swish=getattr(norm, "activation", "swish") != "sigmoid", gpu_tree=gpu_tree))
            ok_o, why_o, _r = tol_pair(o_ref, o_got)
            if not ok_o:
                return False, f"rows={T}: the core output differs with the epilogue ({why_o})"
            ok_y, why_y, _r = tol_pair(y_ref, y_got)
            if not ok_y:
                bad = int((y_got.float() != y_ref.float()).sum())
                return False, f"rows={T}: {bad} of {y_ref.numel()} normed outputs differ from the 1-pass norm ({why_y})"
            if int(cnt.abs().sum()) != 0:
                return False, f"rows={T}: arrival counters not reset"
            tried += 1
    if tried == 0:
        return False, "no self-test window has a multi-row 1-pass tile"
    return True, f"{tried} launches within the tolerance (rows {','.join(str(b * s) for b, s in shapes)})"
