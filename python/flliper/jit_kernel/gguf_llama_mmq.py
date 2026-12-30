"""formhp-ggufpf-1031: JIT glue of llama.cpp's MoE MMQ (ggml-cuda mmq.cuh, int8 tensor-core MMA, up to 128 columns per expert tile)
for the Form B GGUF tier call at prefill sizes.

Why (logs): the GGUF tier call computed its mul_mat_id with the PR #36122 / vLLM ``moe_q`` kernels (iq_moe_q JIT, sgl-kernel
moe_q8_0 ...): dp4a, 4 assignments x 32 rows per CTA, the weight tile decoded again for every 4 tokens. formb225 GGUF
(``boot_weg2_dkrnfggufbbar1sw310311322_a1152642b4_1031_132322.D.log``) FORMHP-PREFILLCLOCK rank=0 round=1 tokens=3008
host_tier_ms=1021.6 -- NVFP4 (``..._dkrnfnvfp4..._1031_142155``) rounds of 10752 rows host_tier_ms 114-162: ~27x per row on the
same 5090; the 3080 peers resident_ms 1512 for 3008 rows. llama.cpp mainline runs the same mul_mat_id through ``mmq.cuh``
(PR #13199 and successors): DeepSeek2-16B Q4_0 pp2048 RTX 4090 1208 -> 3874 t/s at ubatch 128 over the old per-row kernels.

Sources: ``csrc/gguf_llama_mmq/ggml`` -- ggml-org/llama.cpp 0ec4027a2a0183de87c007069adddc06e665f7de (2026-10-30), MIT,
byte-identical (sha256 pinned by test_formhp_ggufpf_llama_mmq_1031.py); the launcher / shim ``csrc/gguf_llama_mmq/gguf_llama_mmq.cuh``
is new (the MUL_MAT_ID branch of ggml_cuda_mul_mat_q on raw pointers, one torch workspace, dead lanes skipped).

Lifecycle (as gguf_iq_mmq): ``prepare`` builds at weight-load time (``gguf_arena.prepare_types``), never in a forward; ``ready``
is a dictionary lookup. The kernels' numbers are llama.cpp's own (q8_1 activations, int32 block dot products, fp32 scale and sum)
-- the same arithmetic as the dp4a kernels, a different fp32 summation order. Whether the module computes what the old kernels
compute on THIS card is not assumed: the first eager call per (card, type) runs the old kernel beside it on the real data and
compares the live lanes (``verify``); a mismatch switches the module off for that card and type (named line, the old kernel's
result serves). Before the verdict and in a capture the old kernels serve.

Switch: ``FLLIPER_FORMHP_GGUF_LLAMA_MMQ`` (default on; 0 = the old kernels at every size).

formhp-ggufpeer-1031: the same module carries the DECODE-size kernel of llama.cpp's mul_mat_id, the live-lane MMVQ (``live`` / ``gemv``,
see the section at the end of this file and the .cuh), switch ``FLLIPER_FORMHP_GGUF_LIVE_MMVQ`` (default on; 0 = the old kernels).
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Tuple

import torch

from flliper.jit_kernel import gguf_iq_mmq_policy as policy
from flliper.jit_kernel.utils import KERNEL_PATH, get_jit_cuda_arch, load_jit

logger = logging.getLogger(__name__)

ENV = "FLLIPER_FORMHP_GGUF_LLAMA_MMQ"
MARK = "FORMHP-GGUF-LLAMA-MMQ"

#: ggml type -> (values per block, bytes per block): the types the vendored mmq.cuh computes (ggml_cuda_should_use_mmq) that a
#: GGUF expert can carry. MXFP4 / NVFP4 / Q1_0 / Q2_0 are left out (no GGUF expert type of this engine).
TYPES: Dict[int, Tuple[int, int]] = {
    2: (32, 18),  # Q4_0
    3: (32, 20),  # Q4_1
    6: (32, 22),  # Q5_0
    7: (32, 24),  # Q5_1
    8: (32, 34),  # Q8_0
    10: (256, 84),  # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),  # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136),  # IQ4_XS
}

#: Prefill sizes only: decode (and every captured window) keeps the kernels it has. 128 = the IQ MoE-MMQ entry size of the old
#: policy (gguf_iq_mmq_policy.IQ_MOE_MMQ_MIN_TOKENS), so the switch never moves a call between the decode and the prefill families.
MIN_TOKENS = 128
#: mm_ids_helper keeps one int32 per token in shared memory (<= sharedMemPerBlockOptin, 99 KiB on sm_86 and sm_120): 24 576 tokens
#: leave room; a larger call keeps the old kernel (the tier calls run per sub-chunk of at most DEFAULT_PREFILL_SUB_CHUNK_ROWS).
MAX_TOKENS = 24576
#: formhp-review5-1031: mmq.cuh's K step (MMQ_ITER_K, mmq.cuh:10; every config's K_vram of the types above is MMQ_ITER_K): a tile loads
#: ITER_K / qk blocks per row per step UNCONDITIONALLY (mul_mat_q_process_tile, mmq.cuh:954; load_tiles_q8_0 reads all 8 blocks of the
#: step), so a row of K % 256 != 0 values reads up to 255 values past its end. llama.cpp makes that safe with MATRIX_ROW_PADDING
#: (common.cuh:189, "last row of quant. matrices is a multiple of this to avoid out-of-bounds memory accesses": the CUDA buffer pads
#: the tensor's tail and zeroes it). A Form B slot stack has no such tail: the last slot's last row reads past the tensor (an
#: out-of-bounds read; on an exactly-sized VMM / BAR1 range a fault), and a strided stack (the zero-copy assist's mapped host rows)
#: reads every slot's neighbouring bytes -- an inf / NaN fp16 scale there times the zero q8_1 padding is NaN in that output row.
#: K = I = 640 (the NF down projection, Q8_0 / IQ4_NL: 20 blocks, steps of 8) is such a row.
#: formhp-ggufpad-1031: such a K takes the module when the slot stack carries a ZEROED guard behind every slot of at least
#: ``overread_bytes(type, K)`` (``shape_ok(..., tail_bytes=)``; gguf_arena.slot_guard_bytes reads it off the tensor's storage). Why that is
#: enough (kernel code, not assumed): the window of row i is blocks [kb0, kb0 + ITER_K / qk) of ``x + kbx0 + i*stride_row_x``
#: (ggml_cuda_mmq_x_row, mmq.cuh:455; mul_mat_q_process_tile :954) -- the blocks past the row's own nb = K / qk are the FIRST blocks of row
#: i + 1 of the SAME slot (a routed slot is a loaded expert: finite scales) and, for the slot's last row, the guard. Every such block is
#: multiplied by the activation's padding, which quantize_mmq_q8_1 writes as q = 0 with d = 0 / sum = 0 (quantize.cu:491 ``i0 < ne00 ?
#: x : 0``, d = 1 / (127 / 0) = 0); the q8_0 MMA dot is ``sum += C * dA * dB`` (mmq-vec-dot.cuh:196) with C = 0, dB = 0 -- an exact
#: +-0 for every FINITE dA, NaN for an inf / NaN dA (0xFF bytes: fp16 0xFFFF). The _1 / K families add dmA.y * dsB.y with the same zero
#: sum. So the result equals a K-masked product iff the overread bytes hold finite scales: a zero guard does, a neighbour slot of
#: another layer / unmapped page / mapped host row does not. MATRIX_ROW_PADDING (common.cuh:189: 512 values, the CUDA buffer's tensor
#: tail) is upstream's form of the same rule; per SLOT is what a Form B stack needs (strided host rows, elastic VMM ends).
MMQ_ITER_K = 256
#: The stream-k fixup of one call, bounded: nsm x J x I x 4 B (J, I <= 128) -- 5090 170 SMs = 11.1 MB, 3080 68 SMs = 4.5 MB. The
#: planner books it as a fixed term of a pass while the module serves (gguf.prefill_tier_transient_bytes).
FIXUP_BOUND_BYTES = 192 * 128 * 128 * 4

#: formhp-review5-1031: the real-data check compares at most this many tokens (a strided subset with the first and the last token) --
#: the old kernel runs on that subset only, so the check's transient is VERIFY_TOKENS x K rows of the call's width (2560 x 2560 fp32
#: = 26 MB at H 2560, k 10) whatever the call's size, instead of the old kernel's whole output plus ~8 copies of it (2 GB at 2048
#: tokens, unbooked). >= MIN_TOKENS, so the old kernel picks the same (prefill) family it serves this size with.
VERIFY_TOKENS = 256
#: formhp-review5-1031: rel_fro bound of the check. The module and the old kernels quantise the activations to the same q8_1 integers
#: (32 values per scale) except Q2_K (llama.cpp's D2S6 layout: one scale per 64 values) and differ otherwise only in the fp32
#: summation order (~1e-6): 2e-3 keeps a margin of ~1000x there; Q2_K's coarser activation scale gives ~1e-3, so it keeps 1e-2.
VERIFY_REL = 2e-3
#: IQ1_S: this module takes the sum of the activations' codes where the old kernels take that of the values (code_sums_kernel in the .cuh): one product is 0.7 % apart, this one the nearer to the exact result
#: (gguf_routed.check_prompt compares the whole call with that)
VERIFY_REL_BY_TYPE: Dict[int, float] = {10: 1e-2, 19: 2e-2}
#: the check's forms: gate/up quantise their token's row ("token"), the down projection its lane's row ("lane")
FORMS = ("token", "lane")

_READY = "ready"
#: (arch, type) -> "ready" | named refusal / build failure
_STATE: Dict[Tuple[str, int], str] = {}
_MODULES: Dict[Tuple[str, int], object] = {}
#: (device index, type) -> "ok" | the reason the real-data check failed (no entry = not verified yet)
_VERDICT: Dict[Tuple[int, int], str] = {}
_SAID: Dict[Tuple[int, int], bool] = {}
#: formhp-review5-1031: (device index, type) -> the forms whose check PASSED on that card (a type serves a form unchecked never)
_FORMS: Dict[Tuple[int, int], set] = {}


def env_on() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


def _vendored_includes():
    root = KERNEL_PATH / "csrc" / "gguf_llama_mmq" / "ggml"
    return [str(root / "include"), str(root / "src"), str(root / "src" / "ggml-cuda")]


def refusal(type_id: int, arch_major: Optional[int] = None, for_mv: bool = False) -> Optional[str]:
    """Named reason the module of ``type_id`` must not be built / used here (None = it may)."""
    if not (mv_env_on() if for_mv else env_on()):
        return f"{MV_MARK}-OFF: {MV_ENV}=0" if for_mv else f"{MARK}-OFF: {ENV}=0"
    if int(type_id) not in TYPES:
        return f"{MARK}-TYPE: ggml type {type_id} has no llama.cpp MMQ kernel in this module"
    if arch_major is None:
        arch_major = get_jit_cuda_arch().major
    if int(arch_major) < 7 or (int(arch_major) == 7 and get_jit_cuda_arch().minor < 5):
        return f"{MARK}-ARCH: sm_{arch_major}x has no int8 tensor-core MMA (llama.cpp would pick dp4a / cuBLAS)"
    # the IQ1_S / IQ2_S / IQ3_S byte-mask miscompile of nvcc 13.2.0 / 13.2.1 on sm_12x (llama.cpp #28581) hits mmq.cuh too
    from flliper.jit_kernel.gguf_iq_mmq import nvcc_version

    why = policy.blackwell_refusal(int(type_id), int(arch_major), nvcc_version(), policy.fix_verified())
    return None if why is None else f"{MV_MARK if for_mv else MARK}-{why}"


_VENDOR_DIGEST: list = []


def _vendored_digest() -> str:
    """formhp-review5-1031: sha256 (16 hex) over the vendored tree. load_jit's source hash follows only the quoted includes it can
    resolve next to the shim (the vendored headers come in through -I and are not hashed), so a re-vendored tree would reuse a stale
    cached .so; this digest goes into the build flags (= the build hash)."""
    if not _VENDOR_DIGEST:
        import hashlib

        root = KERNEL_PATH / "csrc" / "gguf_llama_mmq" / "ggml"
        h = hashlib.sha256()
        for f in sorted(p for p in root.rglob("*") if p.is_file()):
            h.update(str(f.relative_to(root)).encode())
            h.update(b"\0")
            h.update(f.read_bytes())
        _VENDOR_DIGEST.append(h.hexdigest()[:16])
    return _VENDOR_DIGEST[0]


def _module(type_id: int):
    arch = get_jit_cuda_arch().target_name
    key = (arch, int(type_id))
    mod = _MODULES.get(key)
    if mod is None:
        mod = load_jit(
            "gguf_llama_mmq",
            f"t{int(type_id)}",
            cuda_files=["gguf_llama_mmq/gguf_llama_mmq.cuh"],
            cuda_wrappers=[
                ("route", "gguf_llama_mmq::route"),
                ("gemm", "gguf_llama_mmq::gemm"),
                ("ws_bytes", "gguf_llama_mmq::ws_bytes"),
                ("route_entries", "gguf_llama_mmq::route_entries"),
                ("live", "gguf_llama_mmq::live"),
                ("gemv", "gguf_llama_mmq::gemv"),
                ("live_len", "gguf_llama_mmq::live_len"),
                ("mv_ws_bytes", "gguf_llama_mmq::mv_ws_bytes"),
            ],
            extra_cuda_cflags=[f"-DFLLIPER_LLAMA_MMQ_TYPE={int(type_id)}", f"-DFLLIPER_LLAMA_MMQ_VENDOR=0x{_vendored_digest()}ull"],
            extra_include_paths=_vendored_includes(),
        )
        _MODULES[key] = mod
    return mod


def prepare(type_id: int) -> bool:
    """Build (or refuse) the module of ``type_id`` for the current device. Load time only."""
    type_id = int(type_id)
    if type_id not in TYPES:
        return False
    key = (get_jit_cuda_arch().target_name, type_id)
    st = _STATE.get(key)
    if st is not None:
        return st == _READY
    why = refusal(type_id)
    if why is not None:
        _STATE[key] = why
        logger.warning("%s -- ggml type %d keeps the old MoE kernels on this rank", why, type_id)
        return False
    try:
        _module(type_id)
    except Exception as exc:  # noqa: BLE001 -- a failed build degrades to the old kernels, loudly
        _STATE[key] = f"{MARK}-BUILD-FAILED: {type(exc).__name__}: {str(exc)[:400]}"
        logger.warning("%s -- ggml type %d keeps the old MoE kernels on this rank", _STATE[key], type_id)
        return False
    _STATE[key] = _READY
    logger.info("%s ready: ggml type %d on %s (llama.cpp 0ec4027a2a mmq.cuh; first eager prefill call verifies it against the old "
                "kernel on this card)", MARK, type_id, key[0])
    return True


def ready(type_id: int) -> bool:
    """Per-call check (a dictionary lookup, never a build): built for the current arch and not failed on the current card."""
    if not _STATE or not env_on():
        return False
    if _STATE.get((get_jit_cuda_arch().target_name, int(type_id))) != _READY:
        return False
    v = _VERDICT.get((_dev(), int(type_id)))
    return v is None or v == "ok"


def serving() -> bool:
    """Some type's module may serve on this process's card (built, not failed) -- the planner's fixed-term switch."""
    if not _STATE or not env_on():
        return False
    try:
        arch = get_jit_cuda_arch().target_name
    except Exception:  # noqa: BLE001
        return False
    d = _dev()
    return any(st == _READY and a == arch and _VERDICT.get((d, t)) in (None, "ok") for (a, t), st in _STATE.items())


def verdict(type_id: int) -> Optional[str]:
    return _VERDICT.get((_dev(), int(type_id)))


def _dev() -> int:
    try:
        return int(torch.cuda.current_device()) if torch.cuda.is_available() else -1
    except Exception:  # noqa: BLE001
        return -1


def overread_bytes(type_id: int, cols: int) -> int:
    """formhp-ggufpad-1031: bytes the MMQ tile reads past the end of a row of ``cols`` values of ``type_id`` (0 = none): the last K step
    loads ITER_K / qk blocks from block ``floor(nb / bpi) * bpi`` on (``mul_mat_q_process_tile``), i.e. up to ``ceil(nb / bpi) * bpi``
    blocks per row -- ``(roundup(K, MMQ_ITER_K) - K) / qk`` blocks of ``bb`` bytes beyond the row. -1 for a type / K this module has
    no geometry for."""
    qk, bb = TYPES.get(int(type_id), (0, 0))
    if qk == 0 or int(cols) <= 0 or int(cols) % qk:
        return -1
    k = int(cols)
    return (-(-k // MMQ_ITER_K) * MMQ_ITER_K - k) // qk * bb


def shape_ok(type_id: int, tokens: int, cols: int, expert_stride_bytes: int, tail_bytes: int = 0) -> bool:
    """The call is one this module takes: a prefill size, no read past a row's end into anything but zeros (K a whole number of MMQ K
    steps, formhp-review5-1031 -- or, formhp-ggufpad-1031, a zeroed guard of ``tail_bytes`` >= :func:`overread_bytes` behind every slot),
    the expert stride a whole number of blocks."""
    qk, bb = TYPES.get(int(type_id), (0, 0))
    if qk == 0:
        return False
    t = int(tokens)
    if not (MIN_TOKENS <= t <= MAX_TOKENS and int(cols) % qk == 0 and int(expert_stride_bytes) % bb == 0):
        return False
    need = overread_bytes(int(type_id), int(cols))
    return need == 0 or (need > 0 and int(tail_bytes) >= need)


def route(ids: torch.Tensor, num_slots: int, type_id: int) -> torch.Tensor:
    """``ids`` int32 [T, K] (dead lanes < 0) -> the routing buffer both GEMMs of the tier call read (int32, on the ids' card)."""
    mod = _module(int(type_id))
    ids = ids.to(torch.int32).contiguous()
    T, K = int(ids.shape[0]), int(ids.shape[1])
    r = torch.empty((int(mod.route_entries(T, K, int(num_slots))),), dtype=torch.int32, device=ids.device)
    mod.route(ids, r, int(num_slots))
    return r


def gemm(x: torch.Tensor, w: torch.Tensor, rt: torch.Tensor, type_id: int, tokens: int, top_k: int, lane_rows: bool) -> torch.Tensor:
    """One mul_mat_id: ``y [T*K, rows]`` fp32 (dead lanes' rows unwritten) of ``x`` fp32 ([T, cols] gate/up | [T*K, cols] down) and the
    expert rows ``w`` uint8 [E, rows, row_bytes] (any expert stride that is a whole number of blocks)."""
    mod = _module(int(type_id))
    x = x.float().contiguous()
    T, K, rows = int(tokens), int(top_k), int(w.shape[1])
    y = torch.empty((T * K, rows), dtype=torch.float32, device=x.device)
    ws = torch.empty((int(mod.ws_bytes(int(x.shape[1]), rows, T, K)),), dtype=torch.uint8, device=x.device)
    mod.gemm(x, w, rt, y, ws, T, K, 1 if lane_rows else 0)
    return y


def needs_check(type_id: int, form: str = "token") -> bool:
    """formhp-review5-1031: the call of ``form`` ("token" = gate/up, "lane" = down) has not been compared on this card yet (and the
    module has not failed here). Once per (card, type, form)."""
    key = (_dev(), int(type_id))
    v = _VERDICT.get(key)
    if v is not None and v != "ok":
        return False
    return str(form) not in _FORMS.get(key, ())


def verify_tokens(tokens: int, device=None) -> Optional[torch.Tensor]:
    """formhp-review5-1031: the token rows the real-data check compares -- None = all (``tokens`` <= VERIFY_TOKENS), else
    VERIFY_TOKENS strided indices (int64, on ``device``) with the first and the last token (the tail tile and the helper's last
    entries included)."""
    T = int(tokens)
    if T <= VERIFY_TOKENS:
        return None
    idx = torch.div(torch.arange(VERIFY_TOKENS, dtype=torch.int64) * (T - 1), VERIFY_TOKENS - 1, rounding_mode="floor")
    return idx.to(device) if device is not None else idx


def fail(type_id: int, why: str) -> None:
    """formhp-review5-1031: the module refused / raised on this card for ``type_id`` -> off for the process here, named once."""
    key = (_dev(), int(type_id))
    if _VERDICT.get(key) not in (None, "ok"):
        return
    _VERDICT[key] = why
    logger.error("%s FAILED (cuda:%d, ggml type %d): %s -> the old MoE kernel serves this type on this card for the process", MARK,
                 key[0], key[1], why)


def compare(type_id: int, got: torch.Tensor, ref: torch.Tensor, live: Optional[torch.Tensor], form: str = "token") -> Tuple[str, str]:
    """``got`` against ``ref`` on the live lanes' rows: ("ok" | "bad" | "nodata", why). Both are q8_1 x ggml-block int32 dot products with
    fp32 scales; only the fp32 summation order (and the stream-k split) differ, so a correct kernel stays within a few 1e-3 of the row
    scale; an indexing / layout defect is O(1). "nodata" = nothing live / an all-zero reference: no verdict. Eager only (host read)."""
    rel_max = float(VERIFY_REL_BY_TYPE.get(int(type_id), VERIFY_REL))
    try:
        a, b = got, ref
        if live is not None:
            m = live.reshape(-1)
            a, b = a[m], b[m]
        if b.numel() == 0:
            return "nodata", "nothing live to compare"
        fin_b = torch.isfinite(b)
        if not bool(torch.equal(torch.isfinite(a), fin_b)):
            return "bad", "finite pattern differs (NaN / inf where the old kernel has none, or the reverse)"
        a, b = a[fin_b].double(), b[fin_b].double()
        scale = float(b.abs().max()) if b.numel() else 0.0
        if scale == 0.0:
            # formhp-review5-1031: an all-zero reference (a dry / zero activation call) proves nothing -- no verdict yet
            return "nodata", "all-zero reference"
        err = float((a - b).abs().max())
        rel = float((a - b).norm() / b.norm().clamp_min(1e-30))
        ok = err <= 2e-2 * scale + 1e-6 and rel <= rel_max
        why = (f"{form}: max |d| {err:.3e} vs row scale {scale:.3e}, rel_fro {rel:.3e} (<= {rel_max:.0e}) on "
               f"{int(b.numel())} values")
        return ("ok" if ok else "bad"), why
    except Exception as exc:  # noqa: BLE001 -- a check that cannot run must not let the module serve
        return "bad", f"{form}: check raised {type(exc).__name__}: {exc}"


def verify(type_id: int, got: torch.Tensor, ref: torch.Tensor, live: Optional[torch.Tensor], form: str = "token") -> bool:
    """The first eager call's real-data check on this card (:func:`compare`): keeps the verdict per (card, type); a failure switches
    the module off there. Eager only (host read)."""
    key = (_dev(), int(type_id))
    state, why = compare(type_id, got, ref, live, form)
    if state == "nodata":
        return True  # no verdict yet
    ok = state == "ok"
    if ok:
        _FORMS.setdefault(key, set()).add(str(form))
        if _VERDICT.get(key) is None:
            _VERDICT[key] = "ok"
    else:
        _VERDICT[key] = why
    (logger.info if ok else logger.error)("%s verify %s (cuda:%d, ggml type %d): %s%s", MARK, "PASSED" if ok else "FAILED", key[0], key[1],
                                          why, "" if ok else " -> the old MoE kernel serves this type on this card for the process")
    return ok


def note_first_use(type_id: int) -> None:
    key = (_dev(), int(type_id))
    if not _SAID.get(key):
        _SAID[key] = True
        logger.info("%s first prefill call: ggml type %d on cuda:%d takes llama.cpp's MoE MMQ (old kernel beside it once for the "
                    "check)", MARK, key[1], key[0])


def state() -> dict:
    return {"build": dict(_STATE), "verdict": dict(_VERDICT), "forms": {k: sorted(v) for k, v in _FORMS.items()}}


def reset_state() -> None:
    _MV_STATE.clear()
    _MV.clear()
    _STATE.clear()
    _MODULES.clear()
    _VERDICT.clear()
    _SAID.clear()
    _FORMS.clear()


# ---------------------------------------------------------------------------------------------------------------------
# formhp-ggufpeer-1031: the live-lane MMVQ (decode / verify-window sizes)
# ---------------------------------------------------------------------------------------------------------------------
# Why (formb228, ``boot_weg2_dkrnfggufbbar1sw311010009_9639e7855d_1101_001026.D.log``, GGUF bs1 35.5 ms/round vs NVFP4 20.0): the tier call
# of a verify window owns ~1/3 of its T x K lanes (a handful of experts, one token each). Its host-tier time is 151 us fixed + 7.2 us per
# expert per layer (TIER-COST) against ~1.3 us of weight bytes per expert at the 5090's bandwidth: the dp4a IQ-MMQ kernel spends one
# 32-row CTA per expert x row block and ~13 launches per tier call. llama.cpp's own answer for this shape is mmvq.cu
# (mul_mat_vec_q_moe): one warp per output row and lane, the q8_1 x ggml-block dot products of vecdotq.cuh, fp32 warp reduction -- plus
# here a live-lane list so dead lanes cost nothing. Switch: ``FLLIPER_FORMHP_GGUF_LIVE_MMVQ`` (default on, 0 = the old kernels).
MV_ENV = "FLLIPER_FORMHP_GGUF_LIVE_MMVQ"
MV_MARK = "FORMHP-GGUF-LIVE-MMVQ"
#: the lane compaction is one block of 1024 threads
MV_MAX_LANES = 1024
#: lanes processed side by side (grid.y); each CTA walks the live list with this stride
MV_GRID_Y = 16
#: load-time self-test sizes (tokens of a tier call at K = 10: bs1 verify window ~8, bs6 ~48) and the speed gate: the kernel serves a size
#: only if its measured time is at most MV_GATE_RATIO of the old kernel's (cold weights, same routing) at that size and every smaller one
MV_TS = (8, 48)
MV_GATE_RATIO = 0.95
#: byte offsets of the fp16 scale fields inside one ggml block (the self-test writes finite random scales there; every other byte is random)
SCALE_FIX: Dict[int, Tuple[int, ...]] = {
    2: (0,), 3: (0, 2), 6: (0,), 7: (0, 2), 8: (0,), 10: (80, 82), 11: (108,), 12: (0, 2), 13: (0, 2), 14: (208,),
    16: (0,), 17: (0,), 18: (0,), 19: (0,), 20: (0,), 21: (0,), 22: (0,), 23: (0,),
}
_MV_STATE: Dict[Tuple[str, int], str] = {}
#: (device, type, form) -> {"verdict": "ok" | reason, "tmax": largest passing self-test size, "us": {T: (old_us, new_us)}}
_MV: Dict[Tuple[int, int, str], dict] = {}


def mv_env_on() -> bool:
    return str(os.environ.get(MV_ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


def mv_prepare(type_id: int) -> bool:
    """Build (or refuse) the module of ``type_id`` for the live-lane MMVQ on the current device. Load time only."""
    type_id = int(type_id)
    if type_id not in TYPES or type_id not in SCALE_FIX:
        return False
    key = (get_jit_cuda_arch().target_name, type_id)
    st = _MV_STATE.get(key)
    if st is not None:
        return st == _READY
    why = refusal(type_id, for_mv=True)
    if why is not None:
        _MV_STATE[key] = why
        logger.warning("%s -- ggml type %d keeps the old MoE kernels at decode sizes on this rank", why, type_id)
        return False
    try:
        _module(type_id)
    except Exception as exc:  # noqa: BLE001 -- a failed build degrades to the old kernels, loudly
        _MV_STATE[key] = f"{MV_MARK}-BUILD-FAILED: {type(exc).__name__}: {str(exc)[:400]}"
        logger.warning("%s -- ggml type %d keeps the old MoE kernels at decode sizes on this rank", _MV_STATE[key], type_id)
        return False
    _MV_STATE[key] = _READY
    return True


def mv_shape_ok(type_id: int, cols: int, expert_stride_bytes: int) -> bool:
    qk, bb = TYPES.get(int(type_id), (0, 0))
    return qk > 0 and int(cols) > 0 and int(cols) % qk == 0 and int(expert_stride_bytes) % bb == 0


def mv_kind(type_id: int, form: str, tokens: int, top_k: int) -> Optional[str]:
    """Which decode-size kernel serves ``form`` ("token" gate/up | "lane" down) of ggml ``type_id`` at ``tokens`` x ``top_k`` on this card
    ("mmvq" the live-lane MMVQ | "mmq" llama.cpp's MoE MMQ at tile width 8), or None (the old kernel). The load-time race's winner of the
    smallest self-test size that covers ``tokens`` -- built, value-equal, faster than the old kernel (gate MV_GATE_RATIO)."""
    if not _MV or not mv_env_on() or int(tokens) * int(top_k) > MV_MAX_LANES:
        return None
    rec = _MV.get((_dev(), int(type_id), str(form)))
    if rec is None or rec.get("verdict") != "ok" or int(tokens) > int(rec.get("tmax", 0)):
        return None
    win = rec.get("win") or {}
    for size in sorted(win):
        if int(tokens) <= int(size):
            return win[size]
    return None


def mv_ok(type_id: int, form: str, tokens: int, top_k: int) -> bool:
    """A decode-size kernel serves this call (:func:`mv_kind` is not None)."""
    return mv_kind(type_id, form, tokens, top_k) is not None


def mv_serving() -> bool:
    d = _dev()
    return bool(_MV) and mv_env_on() and any(k[0] == d and v.get("verdict") == "ok" for k, v in _MV.items())


def mv_record(type_id: int, form: str, rec: dict) -> None:
    _MV[(_dev(), int(type_id), str(form))] = rec


def mv_record_of(type_id: int, form: str) -> Optional[dict]:
    return _MV.get((_dev(), int(type_id), str(form)))


def mv_fail(type_id: int, form: str, why: str) -> None:
    """A call raised: the module's decode kernel is off for this card / type / form for the process, named."""
    rec = _MV.get((_dev(), int(type_id), str(form)))
    if rec is not None and rec.get("verdict") != "ok":
        return
    _MV[(_dev(), int(type_id), str(form))] = {"verdict": why, "tmax": 0, "us": rec.get("us", {}) if rec else {}}
    logger.error("%s FAILED (cuda:%d, ggml type %d, %s): %s -> the old MoE kernel serves this on this card for the process", MV_MARK,
                 _dev(), int(type_id), form, why)


def live_lanes(ids: torch.Tensor, num_slots: int, type_id: int) -> torch.Tensor:
    """``ids`` int32 [T, K] (dead lanes < 0) -> int32 [1 + T*K]: [n_live | live lane indices ascending] (one launch)."""
    mod = _module(int(type_id))
    ids = ids.to(torch.int32).contiguous()
    lanes = torch.empty((int(mod.live_len(int(ids.shape[0]), int(ids.shape[1]))),), dtype=torch.int32, device=ids.device)
    mod.live(ids, lanes, int(num_slots))
    return lanes


def gemv(x: torch.Tensor, w: torch.Tensor, ids: torch.Tensor, lanes: torch.Tensor, type_id: int, lane_rows: bool) -> torch.Tensor:
    """One mul_mat_id by the live-lane MMVQ: ``y [T*K, rows]`` fp32 (dead lanes' rows unwritten) of ``x`` fp32 ([T, cols] gate/up |
    [T*K, cols] down), the expert rows ``w`` uint8 [E, rows, row_bytes] and the lane list of :func:`live_lanes`."""
    mod = _module(int(type_id))
    x = x.float().contiguous()
    ids = ids.to(torch.int32).contiguous()
    T, K, rows = int(ids.shape[0]), int(ids.shape[1]), int(w.shape[1])
    y = torch.empty((T * K, rows), dtype=torch.float32, device=x.device)
    ws = torch.empty((int(mod.mv_ws_bytes(int(x.shape[1]), T, K, 1 if lane_rows else 0)),), dtype=torch.uint8, device=x.device)
    mod.gemv(x, w, ids, lanes, y, ws, 1 if lane_rows else 0, min(T * K, MV_GRID_Y))
    return y


def synth_weights(type_id: int, n_experts: int, rows: int, cols: int, device, seed: int = 1234) -> torch.Tensor:
    """Random ggml blocks of ``type_id`` (uint8 [E, rows, row_bytes]) whose fp16 scale fields are finite (the self-test data)."""
    qk, bb = TYPES[int(type_id)]
    nb = int(cols) // qk
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed) + int(type_id))
    w = torch.randint(0, 256, (int(n_experts), int(rows), nb, bb), dtype=torch.uint8, generator=g)
    sc = (torch.randn((int(n_experts), int(rows), nb), generator=g) * 0.02).to(torch.float16).view(torch.uint8).view(int(n_experts), int(rows), nb, 2)
    for off in SCALE_FIX[int(type_id)]:
        w[..., off:off + 2] = sc
    return w.reshape(int(n_experts), int(rows), nb * bb).to(device)


def mv_state() -> dict:
    return {"build": dict(_MV_STATE), "verdict": {k: dict(v) for k, v in _MV.items()}}
