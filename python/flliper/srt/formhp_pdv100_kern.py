# SPDX-License-Identifier: Apache-2.0
"""formhp_pdv100_kern -- pd-v100 (21.12.2026): the V100 (sm_70) kernels of the prefill group over ctypes (layers/moe/formhp_csrc/
formhp_pdv100_sm70.cu, built once per source hash by the V100 build helper ``formhp_v100_launch._build_so``: nvcc sm_70, the V100 build cache
``FLLIPER_V100_CACHE``; ``FLLIPER_PDV100_SO`` names a prebuilt library) and their torch references (every device; the CPU tests' side and the
kernels' check).

  gdp_scan       the GDP rule over a chunk (port of Basalt v0.10.0 scan_rows, MIT): fp32, the state [H, V, K] updated in place
  mxfp4_unpack   the checkpoint's MXFP4 (two e2m1 codes a byte, low nibble first, an e8m0 scale per 32) -> fp16, code x 2^(e - 127)
  gather_rows    rows of a UVA source (the ONE pinned host copy of the K / V rows, variant S) -> a device buffer
  index_scores   the DSA indexer's scores of a query slice over the request's keys: cuBLAS fp16 (q x keys, keys dequantised from the fp8 rows
                 WITH their power-of-two scale: values in fp16's range) + the epilogue kernel (relu, the per-token head weights, the causal mask)
  sparse_attn    the sparse MQA attention over picked int8 K / V rows: WMMA fp16 / fp32, online softmax (one block a query row)
  topk_rows      a row's k best causal keys by Basalt's 32-bit radix select (11 + 11 + 10 bit passes, MIT; the tree's
                 jit_kernel/csrc/elementwise/sdsa_topk.cuh, line experten task d): its DEVICE part is taken from that file at build time
                 (no copy of it here), the picks in ascending position order, a tie at the k-th key to the lower position, -1 behind short rows

Pointers are device pointers of CONTIGUOUS tensors; the stream is torch's current stream of the tensor's device.
"""
from __future__ import annotations

import ctypes as C
import os
from typing import Callable, Optional

import torch

MARK = "PDV100-KERN"
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "layers", "moe", "formhp_csrc", "formhp_pdv100_sm70.cu")
ENV_SO = "FLLIPER_PDV100_SO"
ABI = 1
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


class KernUnavailable(RuntimeError):
    """The library cannot be built / loaded here (named); the torch references stay."""


_LIB: Optional[C.CDLL] = None

#: the tree's Basalt top-k (MIT): the device part between these markers is taken at build time
TOPK_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "jit_kernel", "csrc", "elementwise", "sdsa_topk.cuh")
TOPK_BEGIN = "namespace sglang {"
TOPK_END = "struct SdsaTopKKernel"
TOPK_WRAPPER = r"""
// pd-v100: the rows kernel of the tree's Basalt top-k (device part above, taken from jit_kernel/csrc/elementwise/sdsa_topk.cuh), C ABI,
// no page table (the picks are positions), one block a row (a prefill slice has rows enough for the card)
extern "C" int pdv100_topk_rows(const float* scores, long long ld, long long width, const int* pos, int k, int* out, int rows, void* stream) {
    if (rows < 0 || k <= 0 || width < 0 || ld < width || !scores || !pos || !out) return -1;
    if (rows == 0) return 0;
    if (width <= 8192)
        sglang::sdsa_topk_detail::rows_kernel<true><<<rows, sglang::sdsa_topk_detail::kTopThreads, 0, (cudaStream_t) stream>>>(
            scores, ld, width, pos, nullptr, k, out);
    else
        sglang::sdsa_topk_detail::rows_kernel<false><<<rows, sglang::sdsa_topk_detail::kTopThreads, 0, (cudaStream_t) stream>>>(
            scores, ld, width, pos, nullptr, k, out);
    return (int) cudaGetLastError();
}
"""


def topk_device_part(path: str = TOPK_CUH) -> str:
    """The device part of the tree's Basalt top-k (its namespace up to the host wrapper struct), closed; a missing marker is named."""
    with open(path) as f:
        src = f.read()
    a, b = src.find(TOPK_BEGIN), src.find(TOPK_END)
    if a < 0 or b < 0 or b <= a:
        raise KernUnavailable(f"{path}: the markers {TOPK_BEGIN!r} / {TOPK_END!r} of the top-k's device part are gone")
    return "#include <cstdint>\n#include <cstddef>\n" + src[a:b] + "\n}  // namespace sglang\n"


def compose_source() -> str:
    """formhp_pdv100_sm70.cu + the Basalt top-k's device part + its C ABI wrapper, written once per content into the V100 build cache (the
    build hashes the composed text)."""
    from flliper.srt.layers.moe import formhp_v100_launch as VL
    import hashlib

    with open(SRC) as f:
        own = f.read()
    text = own + "\n// ---- composed: the tree's Basalt top-k (device part) ----\n" + topk_device_part() + TOPK_WRAPPER
    h = hashlib.sha256(text.encode()).hexdigest()[:16]
    path = os.path.join(VL._cache_dir(), f"formhp_pdv100_sm70_composed_{h}.cu")
    if not os.path.exists(path):
        tmp = path + f".tmp{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    return path


def lib(log: Optional[Callable[[str], None]] = None) -> C.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    from flliper.srt.layers.moe import formhp_v100_launch as VL

    try:
        so = VL._build_so(compose_source(), (), "libformhp_pdv100_sm70", ENV_SO, "the pd-v100 kernels", log)
    except VL.LaunchUnavailable as exc:
        raise KernUnavailable(str(exc)) from exc
    L = C.CDLL(so)
    vp, ci, ll = C.c_void_p, C.c_int, C.c_longlong
    L.pdv100_abi.restype = ci
    if L.pdv100_abi() != ABI:
        raise KernUnavailable(f"{so}: ABI {L.pdv100_abi()} != {ABI}")
    L.pdv100_gdp_scan.restype = ci
    L.pdv100_gdp_scan.argtypes = [vp] * 7 + [ci] * 3 + [vp]
    L.pdv100_mxfp4_unpack.restype = ci
    L.pdv100_mxfp4_unpack.argtypes = [vp, vp, vp, ll, ci, vp]
    L.pdv100_gather_rows.restype = ci
    L.pdv100_gather_rows.argtypes = [vp, vp, vp, ci, ci, vp]
    L.pdv100_index_epilogue.restype = ci
    L.pdv100_index_epilogue.argtypes = [vp, vp, vp, vp, vp, ci, ci, ll, vp]
    L.pdv100_sparse_attn.restype = ci
    L.pdv100_sparse_attn.argtypes = [vp, vp, vp, ll, vp, ci, ci, C.c_float, vp, vp]
    L.pdv100_topk_rows.restype = ci
    L.pdv100_topk_rows.argtypes = [vp, ll, ll, vp, ci, vp, ci, vp]
    kd, vd, w = C.c_int(), C.c_int(), C.c_int()
    L.pdv100_gdp_scan_geometry(C.byref(kd), C.byref(vd), C.byref(w))
    L.geometry = (kd.value, vd.value, w.value)
    _LIB = L
    return L


def _stream(t: torch.Tensor) -> C.c_void_p:
    return C.c_void_p(torch.cuda.current_stream(t.device).cuda_stream)


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{MARK}: {what} rc={rc}")


# ------------------------------------------------------------------------------------------------------------------------------------------
# GDP scan
# ------------------------------------------------------------------------------------------------------------------------------------------
def gdp_scan(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, decay: torch.Tensor, beta: torch.Tensor, state: torch.Tensor,
             out: torch.Tensor) -> None:
    """q [T, H, K], k [T, H, R, K] (l2-normalised), v [T, H, R, V], decay [T, H] = exp(g), beta [T, H, R], state [H, V, K] (in / out),
    out [T, H, V]: float32 contiguous on one CUDA device."""
    L = lib()
    for t in (q, k, v, decay, beta, state, out):
        if not (t.is_cuda and t.dtype == torch.float32 and t.is_contiguous()):
            raise ValueError(f"{MARK}: gdp_scan wants float32 contiguous CUDA tensors")
    if (int(q.shape[-1]), int(v.shape[-1])) != L.geometry[:2]:
        raise ValueError(f"{MARK}: the scan is built for K {L.geometry[0]} / V {L.geometry[1]}, got {int(q.shape[-1])} / {int(v.shape[-1])}")
    _check(L.pdv100_gdp_scan(q.data_ptr(), k.data_ptr(), v.data_ptr(), decay.data_ptr(), beta.data_ptr(), state.data_ptr(), out.data_ptr(),
                             int(q.shape[0]), int(q.shape[1]), int(k.shape[2]), _stream(q)), "gdp_scan")


def gdp_scan_ref(q, k, v, decay, beta, state) -> torch.Tensor:
    """The rule in torch (float32, token by token): -> o [T, H, V]; ``state`` updated in place."""
    t_n, h_n, r_n, kd = k.shape
    s = state.float()
    qs = q.float() * kd ** -0.5
    out = torch.empty(t_n, h_n, v.shape[-1], dtype=torch.float32, device=q.device)
    for t in range(t_n):
        s = s * decay[t].float()[:, None, None]
        for j in range(r_n):
            kj = k[t, :, j].float()
            u = (v[t, :, j].float() - torch.einsum("hvk,hk->hv", s, kj)) * beta[t, :, j].float()[:, None]
            s = s + u[:, :, None] * kj[:, None, :]
        out[t] = torch.einsum("hvk,hk->hv", s, qs[t])
    state.copy_(s)
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------
# MXFP4 -> fp16
# ------------------------------------------------------------------------------------------------------------------------------------------
def mxfp4_unpack_ref(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[..., N, K/2] u8 + [..., N, K/32] e8m0 -> fp16 [..., N, K]: code x 2^(e - 127) in fp32, rounded once (low nibble first)."""
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=packed.device)
    pk = packed.to(torch.int64)
    vals = torch.stack((lut[pk & 0xF], lut[pk >> 4]), dim=-1).flatten(-2)
    sc = torch.exp2(scale.to(torch.float32) - 127.0)
    return (vals.unflatten(-1, (scale.shape[-1], 32)) * sc.unsqueeze(-1)).flatten(-2).to(torch.float16)


def mxfp4_unpack(packed: torch.Tensor, scale: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The kernel on a CUDA tensor, the reference elsewhere. ``packed`` / ``scale`` contiguous with the same leading dims."""
    k = int(packed.shape[-1]) * 2
    if out is None:
        out = torch.empty(*packed.shape[:-1], k, dtype=torch.float16, device=packed.device)
    if not packed.is_cuda:
        out.copy_(mxfp4_unpack_ref(packed, scale))
        return out
    if not (packed.is_contiguous() and scale.is_contiguous() and out.is_contiguous()):
        raise ValueError(f"{MARK}: mxfp4_unpack wants contiguous tensors")
    rows = packed.numel() // (k // 2)
    _check(lib().pdv100_mxfp4_unpack(packed.data_ptr(), scale.data_ptr(), out.data_ptr(), rows, k, _stream(packed)), "mxfp4_unpack")
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------
# variant S: rows of the host copy
# ------------------------------------------------------------------------------------------------------------------------------------------
def gather_rows(src_dev_ptr: int, rows: torch.Tensor, dst: torch.Tensor, row_bytes: int) -> None:
    """``rows`` int64 [n] (CUDA) of the UVA source at ``src_dev_ptr`` (row_bytes each, a multiple of 16) -> ``dst`` uint8 [n, row_bytes]."""
    n = int(rows.numel())
    _check(lib().pdv100_gather_rows(C.c_void_p(int(src_dev_ptr)), rows.data_ptr(), dst.data_ptr(), n, int(row_bytes), _stream(dst)),
           "gather_rows")



# ------------------------------------------------------------------------------------------------------------------------------------------
# the DSA indexer
# ------------------------------------------------------------------------------------------------------------------------------------------
def index_keys_fp16(index_rows: torch.Tensor, dim: int) -> torch.Tensor:
    """fp8 index rows [N, dim + 4] (e4m3 codes + fp32 power-of-two scale) -> fp16 keys [N, dim] = code x scale (exact in fp16 for the keys'
    range: a layer-normed key times its power of two). The rule of mem_cache.sparse_mqa_kv_pool.dequant_index_rows, written here because
    that module's imports are not the V100 env's (a test pins the two)."""
    d = int(dim)
    r = index_rows.reshape(-1, d + 4)
    codes = r[:, :d].contiguous().view(torch.float8_e4m3fn).float()
    sc = r[:, d:].contiguous().view(torch.float32).reshape(-1, 1)
    return (codes * sc).to(torch.float16)


def index_epilogue_ref(qk: torch.Tensor, w: torch.Tensor, kscale: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """qk [Tq * H, L] (the GEMM's fp16 output), w [Tq, H], kscale [L], pos [Tq] -> fp32 [Tq, L]: kscale * sum_h w relu(qk), -inf behind pos."""
    tq, h = int(w.shape[0]), int(w.shape[1])
    L = int(qk.shape[1])
    sc = torch.einsum("thn,th->tn", torch.relu(qk.float().view(tq, h, L)), w.float()) * kscale.float()[None, :]
    cols = torch.arange(L, device=qk.device)[None, :]
    return sc.masked_fill(cols > pos.to(torch.int64)[:, None], float("-inf"))


def index_scores(iq: torch.Tensor, keys16: torch.Tensor, w: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """iq [Tq, H, D] fp16, keys16 [L, D] fp16 (index_keys_fp16), w [Tq, H] (the head weights), pos [Tq] -> fp32 scores [Tq, L]."""
    tq, h, d = (int(x) for x in iq.shape)
    L = int(keys16.shape[0])
    qk = torch.mm(iq.reshape(tq * h, d).to(torch.float16), keys16.t())                    # cuBLAS fp16, fp32 accumulation
    ones = torch.ones(L, dtype=torch.float32, device=iq.device)
    if not iq.is_cuda:
        return index_epilogue_ref(qk, w, ones, pos)
    out = torch.empty(tq, L, dtype=torch.float32, device=iq.device)
    wf = w.float().contiguous()
    p32 = pos.to(torch.int32).contiguous()
    _check(lib().pdv100_index_epilogue(qk.data_ptr(), wf.data_ptr(), ones.data_ptr(), p32.data_ptr(), out.data_ptr(), tq, h, L, _stream(iq)),
           "index_epilogue")
    return out


def index_picks(scores: torch.Tensor, pos: torch.Tensor, topk: int, radix: bool = True) -> torch.Tensor:
    """The top-k positions of each row's causal keys (int32 [Tq, k], -1 where a row has fewer than k causal keys) -- the SET the model's pool
    path takes (``_mqa_pool_attend``'s torch form: topk, then the picks behind the row's position dead). On the card Basalt's radix select
    (:func:`topk_rows`, ascending positions); off it (or ``radix`` False) torch.topk."""
    k = min(int(topk), int(scores.shape[1]))
    if scores.is_cuda and radix:
        return topk_rows(scores, pos, k)
    idx = scores.topk(k, dim=-1).indices
    dead = idx > pos.to(torch.int64)[:, None]
    return torch.where(dead, torch.full_like(idx, -1), idx).to(torch.int32)


def topk_rows(scores: torch.Tensor, pos: torch.Tensor, k: int) -> torch.Tensor:
    """Basalt's radix select a row: scores fp32 [R, L] (contiguous rows), pos int32 [R] (causal length pos + 1) -> int32 [R, k]."""
    sc = scores.float().contiguous()
    p32 = pos.to(torch.int32).contiguous()
    r, L = (int(x) for x in sc.shape)
    out = torch.empty(r, int(k), dtype=torch.int32, device=sc.device)
    _check(lib().pdv100_topk_rows(sc.data_ptr(), L, L, p32.data_ptr(), int(k), out.data_ptr(), r, _stream(sc)), "topk_rows")
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------
# the sparse attention
# ------------------------------------------------------------------------------------------------------------------------------------------
def sparse_attn(q: torch.Tensor, kbuf: torch.Tensor, vbuf: torch.Tensor, picks: torch.Tensor, scale: float, kv8=None) -> torch.Tensor:
    """q [T, 16, 256] fp16, kbuf / vbuf [rows, 1, row_bytes] packed int8 rows, picks [T, k] int32 rows (-1 = not attended) -> [T, 16, 256].
    The WMMA kernel on a CUDA tensor; elsewhere the model's own reader (``_rows_attend``, torch form) -- one arithmetic, two forms."""
    if not q.is_cuda:
        from flliper.srt.models import mistral_large_5 as M

        class _H:                                   # _rows_attend scales by hd^-1/2: the scale handed in, whatever it is
            hd = 1.0 / float(scale) ** 2

        return M._rows_attend(_H(), q, kbuf, vbuf, picks.to(torch.int32), "torch", int(picks.shape[1]), kv8).to(q.dtype)
    t_n, h_n, d = (int(x) for x in q.shape)
    k = int(picks.shape[1])
    pad = (-k) % 32
    pk = picks.to(torch.int32)
    if pad:
        pk = torch.cat((pk, torch.full((t_n, pad), -1, dtype=torch.int32, device=q.device)), 1)
    pk = pk.contiguous()
    rb = int(kbuf.shape[-1])
    out = torch.empty(t_n, h_n, d, dtype=torch.float16, device=q.device)
    qq = q.to(torch.float16).contiguous()
    _check(lib().pdv100_sparse_attn(qq.data_ptr(), kbuf.data_ptr(), vbuf.data_ptr(), rb, pk.data_ptr(), t_n, int(pk.shape[1]), float(scale),
                                    out.data_ptr(), _stream(q)), "sparse_attn")
    return out
