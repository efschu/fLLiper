# SPDX-License-Identifier: Apache-2.0
"""formhp_v100_tm_grouped -- ONE start per TurboMind stage over all local experts of a layer (nemochonk-1220, line v100).

Finding (device 20.12.2026, boot ``boot_nemochonk_formb5_v100_f4e84652cd_v100_test_1220_082307``, Mistral's experts on two V100 members):
"FORMHP-CARDLOAD card=peer3 ... compute_ms=12.01 ... compute_layer_us=429.1 ... rows=4" (peer4 449.5) against Qwen's V100 on 18.12.
"compute_layer_us=28.7 ... rows=8" with ~80 experts per layer; the host "spin_peer_ms=13.53" waited for them, decode 69 instead of ~120 Tok/s.
Cause: 1Cat's host wrapper ``nvfp4_moe_dense_stage_sm70_out`` (1Cat csrc/sm70_turbomind/ops/awq_sm70_gemm.cu:10813) takes its grouped
one-start path only for the validated Qwen shapes (:10870-10878) or for the compact shape (:10860: rows == groups <= 80, one row per group);
every other (k, n) runs the loop :10889-10894 -- ONE TurboMind start per local expert, i.e. 60 per stage, 120 per layer and 3 360 per decode
round of Mistral's 28 MoE layers on a V100 holding 60 experts per layer.

Way (the vendor's own function, no new kernel): the loop calls ``nvfp4_moe_gemm_sm70_out_impl`` (:10563, EXPORTED by the 1Cat ``_C`` library,
``nm -D``: ``T _Z28nvfp4_moe_gemm_sm70_out_implN2at6TensorES0_S0_S0_S0_llllS0_blS0_b``) with ONE group per call; the validated prefill shapes call
it once with all groups (:10884). This module calls it once with all ``c`` groups for ANY shape. TurboMind's grouped scheduler (lmdeploy
kernels/gemm/scheduler_sm70.cuh ``find_group``) gives each group its tiles from the offsets; a group without rows is a tile of M = 0 that returns
before any load (kernels/gemm/gemm_universal.h:114 "empty tile"). Only the wrapper's shape gate is bypassed: the load-time check
(``V100ExpertsTm._grouped_selfcheck``: three experts, an EMPTY group, a non-identity group -> slot map, rows outside every group untouched, against
the fp32 product of the same values) decides; a missing function, a failed build or a failed check falls back BY NAME to the loop (the old path).

The binding: a tiny torch C++ extension (``load_inline``, one .cpp, no CUDA code) holds a function pointer; the pointer is read with ``dlsym`` from
the 1Cat ``_C`` library THIS process already loaded (``/proc/self/maps``; ``RTLD_NOLOAD`` -- never a second copy: a second ``TORCH_LIBRARY(_C)``
aborts the process, formhp_v100_extload). Capturable like the loop: the same function, the current stream, the same workspace.

Not chosen, with reason:
  * 1Cat's compact path (:10860): one row per group and rows == groups -- every routed lane is a group that reads its expert's weights (the lanes
    of other cards included: no empty group), at most 80 rows per call;
  * ``V100Experts``' qpn / grouped decode (formhp_v100_grouped.cu): NVFP4 raw e4m3 scales, SwiGLU, Qwen's hidden 2560 / quarter-inter 160
    hard-wired (:16-17) -- Mistral's one matrix + clamped ReLU^2 at H 768 / I 4096 with MXFP4 scales does not fit;
  * a kernel of our own (Triton / CUDA): the vendor's grouped GEMM already does it; nothing to write.

Fremdprojekte: 1Cat-vLLM (Apache-2.0) and lmdeploy TurboMind (Apache-2.0): the kernel and its host function, called as built; nothing copied.
stdlib + torch; imported lazily by formhp_v100_experts_tm.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import time
from typing import Callable, Optional, Sequence

import torch

MARK = "FORMHP-V100-TMGROUPED"
#: ``FLLIPER_V100_TM_GROUPED=0`` = the 1Cat loop (one start per expert): bisect only, the grouped call is the default
ENV = "FLLIPER_V100_TM_GROUPED"
#: the exported host function of the 1Cat _C library (Itanium mangling of
#: ``nvfp4_moe_gemm_sm70_out_impl(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, long, long, long, long, at::Tensor, bool, long, at::Tensor, bool)``)
IMPL_SYMBOL = "_Z28nvfp4_moe_gemm_sm70_out_implN2at6TensorES0_S0_S0_S0_llllS0_blS0_b"
LIB_BASENAME = "_C.abi3.so"

SRC = r"""
#include <torch/extension.h>
#include <cstdint>

namespace {
// 1Cat csrc/sm70_turbomind/ops/awq_sm70_gemm.cu:10563 -- out, sorted_input, expert_offsets, strided_ptrs_w, strided_ptrs_s, num_experts, k, n,
// group_size, b_group_indices, compact_grouped_rows, logical_total_tokens, a_indices, gated_silu
using ImplFn = void (*)(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t, int64_t, int64_t, at::Tensor, bool, int64_t,
                        at::Tensor, bool);
ImplFn g_impl = nullptr;
}  // namespace

int64_t bind_impl(int64_t addr) {
  g_impl = reinterpret_cast<ImplFn>(static_cast<uintptr_t>(addr));
  return g_impl != nullptr ? 1 : 0;
}

// ONE call over all c groups: group g = rows [offs[g], offs[g+1]) of x times the weights of slot ids[g] (pw / ps: the strided pointer rows)
void grouped_stage(torch::Tensor out, torch::Tensor x, torch::Tensor offs, torch::Tensor ids, torch::Tensor pw, torch::Tensor ps, int64_t c,
                   int64_t k, int64_t n, int64_t group) {
  TORCH_CHECK(g_impl != nullptr, "formhp_v100_tm_grouped: the 1Cat function is not bound");
  g_impl(out, x, offs, pw, ps, c, k, n, group, ids, false, -1, at::Tensor(), false);
}
"""


class GroupedUnavailable(RuntimeError):
    """The grouped call cannot be set up here (no 1Cat _C in the process, the symbol missing, the build failed): the caller keeps the loop, by name."""


def enabled(env: Optional[dict] = None) -> bool:
    e = os.environ if env is None else env
    return str(e.get(ENV, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


def loaded_onecat_lib(maps_text: Optional[str] = None) -> Optional[str]:
    """The path of the 1Cat ``_C`` library this process has loaded (``.../vllm/_C.abi3.so`` in ``/proc/self/maps``), None if none. Which copy it is
    (the clone venv's own or ``DEFAULT_SO_DIR``) does not matter: the one that registered ``torch.ops._C`` is the one whose function is called."""
    if maps_text is None:
        try:
            with open("/proc/self/maps", "r") as f:
                maps_text = f.read()
        except OSError:
            return None
    paths = set()
    for line in maps_text.splitlines():
        parts = line.split(None, 5)
        if len(parts) == 6 and parts[5].strip().endswith("/" + LIB_BASENAME):
            paths.add(parts[5].strip())
    if not paths:
        return None
    vllm = sorted(p for p in paths if os.path.basename(os.path.dirname(p)) == "vllm")
    return (vllm or sorted(paths))[0]


def impl_address(path: str, symbol: str = IMPL_SYMBOL) -> int:
    """``dlsym`` of the host function in the ALREADY LOADED library (``RTLD_NOLOAD``: never a second copy)."""
    try:
        lib = ctypes.CDLL(path, mode=os.RTLD_NOLOAD | os.RTLD_NOW)
    except OSError as exc:
        raise GroupedUnavailable(f"{path} is not loaded in this process ({exc})") from exc
    try:
        fn = getattr(lib, symbol)
    except AttributeError as exc:
        raise GroupedUnavailable(f"{path} does not export {symbol} (another 1Cat build: the loop stays)") from exc
    addr = ctypes.cast(fn, ctypes.c_void_p).value
    if not addr:
        raise GroupedUnavailable(f"{symbol} resolves to NULL in {path}")
    return int(addr)


def _build_dir(name: str) -> Optional[str]:
    """The V100 build cache (``FLLIPER_V100_CACHE``, the launch libraries' cache) -- a directory per source hash, so a boot after the first loads it."""
    try:
        from flliper.srt.layers.moe.formhp_v100_launch import _cache_dir

        d = os.path.join(_cache_dir(), "torch_ext", name)
    except Exception:  # noqa: BLE001 -- a lean hull: torch's own extension directory
        return None
    os.makedirs(d, exist_ok=True)
    return d


def build_module(log: Optional[Callable[[str], None]] = None):
    """The extension (``load_inline``, cached by the source hash). A failure is :class:`GroupedUnavailable` with the compiler's first line."""
    from torch.utils.cpp_extension import load_inline

    name = "formhp_v100_tmgrouped_" + hashlib.sha256(SRC.encode()).hexdigest()[:12]
    t0 = time.time()
    try:
        try:
            from flliper.srt.utils.jit_cold_build import cold_build_window
        except Exception:  # noqa: BLE001 -- no window helper in a lean hull: build without it
            cold_build_window = None
        kw = dict(name=name, cpp_sources=[SRC], functions=["bind_impl", "grouped_stage"], extra_cflags=["-O2"], verbose=False)
        bd = _build_dir(name)
        if bd:
            kw["build_directory"] = bd
        if cold_build_window is not None:
            with cold_build_window(f"V100 TurboMind grouped-stage shim {name}"):
                mod = load_inline(**kw)
        else:
            mod = load_inline(**kw)
    except Exception as exc:  # noqa: BLE001
        first = str(exc).strip().splitlines()[0][:200] if str(exc).strip() else type(exc).__name__
        raise GroupedUnavailable(f"build of {name} failed: {type(exc).__name__}: {first}") from exc
    if log:
        log(f"[v100x] {MARK} shim {name} ready in {time.time() - t0:.1f} s")
    return mod


class GroupedStage:
    """``stage(kind, out, x, offs, dense_ids, pw, ps, c, k, n, group)`` -- the signature of ``TmOps.stage`` -- as ONE call over all ``c`` groups."""

    name = "1cat-turbomind-grouped"

    def __init__(self, mod, lib_path: str):
        self._mod = mod
        self.lib_path = lib_path

    def stage(self, kind: str, out, x, offs, dense_ids, pw, ps, c: int, k: int, n: int, group: int) -> None:
        if kind == "fp8":
            raise GroupedUnavailable("the grouped call is the NVFP4 stage's (fp8 keeps 1Cat's own op)")
        self._mod.grouped_stage(out, x, offs, dense_ids, pw, ps, int(c), int(k), int(n), 16)


def open_grouped(log: Optional[Callable[[str], None]] = None, maps_text: Optional[str] = None) -> GroupedStage:
    """Find the loaded 1Cat ``_C``, read the function, build and bind the shim. Any failure: :class:`GroupedUnavailable` (the caller logs the FALLBACK)."""
    path = loaded_onecat_lib(maps_text)
    if not path:
        raise GroupedUnavailable(f"no 1Cat {LIB_BASENAME} is loaded in this process")
    addr = impl_address(path)
    mod = build_module(log)
    if int(mod.bind_impl(int(addr))) != 1:
        raise GroupedUnavailable("bind_impl refused the address")
    return GroupedStage(mod, path)


def offsets_with_empty(rows: Sequence[int]) -> torch.Tensor:
    """int32 offsets [0, r0, r0 + r1, ...] of the given per-group row counts (a 0 is an EMPTY group)."""
    o = [0]
    for r in rows:
        o.append(o[-1] + int(r))
    return torch.tensor(o, dtype=torch.int32)
