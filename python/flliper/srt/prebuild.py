# SPDX-License-Identifier: Apache-2.0
"""Compile the server's own libraries ahead of the first start. No card is needed.

    python -m flliper.srt.prebuild                                   for the processor and the RTX cards
    /opt/flliper/v100/bin/python -m flliper.srt.prebuild --v100      for the V100 cards, in their environment (CUDA 12.8)

A start compiles by itself what is not there, once for every state of the sources: the names of the files carry a hash of them. It is better done before. The plan of a start is made while the
libraries would still be compiling, and it counts on a V100's fast kernels only if they lie there finished (``formhp_v100_launch.ready``). The image is built with this.

Not here is what depends on the model and the card: the kernels of FlashInfer, ``jit_kernel`` and Triton are compiled where they are first used. :data:`NOT_HERE` names everything else that is left out, and why."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from typing import Any, Callable, Dict, List, Tuple

MOE, BARLINK = "flliper.srt.layers.moe.", "flliper.srt.distributed.device_communicators."
CUDA_12 = "/usr/local/cuda-12.8"

#: (module, function, arguments). A function builds one library and returns its path, or loads the extension it has built and returns that
RTX: Tuple[Tuple[str, str, Dict[str, Any]], ...] = (
    (MOE + "formhp_graph_ops", "build_graph_library", {}),
    (MOE + "formhp_pfcpp", "build_library", {"kind": "cuda"}),
    (MOE + "formhp_pfcpp", "build_library", {"kind": "cpu"}),
    (MOE + "formhp_pfcpp", "build_library", {"kind": "collect_cuda"}),
    (MOE + "formhp_pfcpp", "build_library", {"kind": "send_cuda"}),
    (MOE + "formhp_swap_engine", "build_library", {"kind": "cuda"}),
    (MOE + "formhp_csrc.formhp_round_tail", "build_library", {"kind": "cuda"}),
    (MOE + "formhp_zc", "build_library", {}),
    ("flliper.srt.formhp_kvstream", "build_library", {}),
    ("flliper.srt.models.deepseek_v41_prompt_attn", "build_library", {"kind": "cuda"}),
    ("flliper.srt.models.deepseek_v41_index_fp4", "build_library", {}),
    ("flliper.srt.models.deepseek_v41_engram_rows", "build_library", {}),
    (MOE + "formhp_promo", "_native_lib", {"wait": True}),
    (MOE + "formhp_door_runtime", "build_poller_library", {}),
    ("flliper.srt.formhp_peer_graph", "build_peer_loop_library", {}),
    ("flliper.srt.speculative.formhp_round_loop", "build_library", {}),
    ("flliper.srt.speculative.formhp_text_repeat", "_lib", {}),
    (MOE + "formhp_window_launch", "build_library", {}),
    (MOE + "formhp_plan_cpp", "build_library", {}),
    ("flliper.srt.formhp_bg_cpp", "build_library", {}),
    (MOE + "formhp_cpu_nvfp4_avx2", "build_library", {}),
    ("flliper.srt.expfmt.kernel_impl.grouped_cpu", "build_library", {}),
    ("flliper.srt.expfmt.kernel_impl.exl3_cpu", "build_library", {}),
    ("flliper.srt.expfmt.kernel_impl.gguf_routed", "build", {"kind": "cuda"}),
    ("flliper.srt.expfmt.kernel_impl.gguf_tiles", "build", {"kind": "cuda"}),
    ("flliper.srt.expfmt.kernel_impl.gguf_wide", "build", {"kind": "cuda"}),
    ("flliper.srt.expfmt.kernel_impl.exl3_cpu", "build_x3_library", {}),
    ("flliper.srt.expfmt.kernel_impl.gguf_cpu", "build_library", {}),
    ("flliper.srt.models.deepseek_v41_small", "build_library", {}),
    ("flliper.srt.models.deepseek_v41_exl3_rows", "build_library", {}),
    ("flliper.srt.models.deepseek_v41_markov", "build_library", {}),
    ("flliper.srt.models.qwen4_exp_ple_prefetch", "native_reader_lib", {}),
    ("flliper.srt.mem_cache.cpp_utils.native_hash", "_load_via_torch", {}),
    (BARLINK + "barlink_host", "_load_ext", {"cpu_group": None}),
    (BARLINK + "barlink_device", "_load_ext", {"cpu_group": None}),
    (BARLINK + "barlink_bar1_ext", "load_collective_ext", {"cpu_group": None}),
    (BARLINK + "barlink_bar1_pipe_ext", "load_pipe_ext", {"cpu_group": None}),
)
V100: Tuple[Tuple[str, str, Dict[str, Any]], ...] = (
    (MOE + "formhp_graph_ops", "build_graph_library", {"profile": "sm70"}),
    (MOE + "formhp_pfcpp", "build_library", {"kind": "cuda", "profile": "sm70"}),
    (MOE + "formhp_swap_engine", "build_library", {"kind": "cuda", "profile": "sm70"}),
    (MOE + "formhp_v100_launch", "build", {}),
    (MOE + "formhp_v100_launch", "build_grouped", {}),
    (MOE + "formhp_v100_launch", "build_one", {}),
    (MOE + "formhp_v100_exl3", "build", {}),
    ("flliper.srt.expfmt.kernel_impl.exl3_sm70", "build", {}),
    ("flliper.srt.expfmt.kernel_impl.gguf_routed", "build", {"kind": "sm70"}),
    ("flliper.srt.expfmt.kernel_impl.gguf_fused_sm70", "build", {}),
    ("flliper.srt.models.deepseek_v41_prompt_attn", "build_sm70", {}),
    (MOE + "formhp_v100_tm_grouped", "build_module", {}),
    (BARLINK + "barlink_host", "_load_ext", {"cpu_group": None}),
)

_CSRC, _EXPERTS = "srt/layers/moe/formhp_csrc/", "srt/expfmt/csrc/"
#: what can be compiled in this tree and is in neither list: source files, makefiles, and calls of torch's extension builder as "file:function" (patterns below ``flliper/``) -> why. A test holds the three together
NOT_HERE: Dict[str, str] = {
    "jit_kernel/*": "compiled for the model and the card at hand, where a kernel is first used",
    _CSRC + "*_sim.cpp": "a library's kernels on the processor, for the tests",
    _CSRC + "formhp_door_gpu_selftest.cu": "a program of its own, run by hand",
    _CSRC + "formhp_exprec_kernels.cu": "experts with activations of fewer than 16 bits: only a measurement switches them on",
    _CSRC + "formhp_pffp4_kernels.cu": "the same on the FP4 tensor cores",
    _CSRC + "formhp_pdv100_sm70.cu": "processes of their own that read prompts on V100 cards: no start script starts them",
    _EXPERTS + "formhp_exl3_cpu_fast.cpp": "no start builds it: it takes minutes and fits one version of torch (python -m flliper.srt.expfmt.kernel_impl.exl3_cpu build-fast)",
    _EXPERTS + "third_party/exllamav3/*": "part of the one above",
    "srt/mem_cache/storage/file/*.c": "the store of conversations on the disk: gcc takes less than a second for each and leaves them in the temporary folder",
    "srt/mem_cache/storage/hf3fs/*": "3FS as the store of conversations: needs its client library",
    "srt/mem_cache/cpp_radix_tree/*": "FLLIPER_EXPERIMENTAL_CPP_RADIX_TREE: off unless asked for",
    "srt/mem_cache/kv_vmm_backing.py:_build_stub": "a few lines under a new name for every piece of memory, compiled when it is made",
    "srt/pdflip/union_arena_vmm.py:_make_tensor": "the same for the memory two phases share",
    "srt/pdflip/tms_csrc/*": "the hook of torch_memory_saver: scripts/pdflip/tms/build_tms_preload.sh builds it",
    "srt/distributed/device_communicators/pynccl_allocator.py:get_nccl_mem_pool": "--enable-symm-mem: off unless asked for, and for compute capability 9.0 and up",
    "srt/distributed/device_communicators/barlink_bar1_ext.py:load_dmabuf_ext": "needs the headers of NVIDIA's kernel modules, and is asked for only where the driver does not hand out card memory by itself",
}


def _call(module: str, function: str, args: Dict[str, Any], archs: List[str]) -> str:
    if module.startswith(BARLINK):             # in a server the ranks agree on the cards an extension is built for; here there is one process and no card
        importlib.import_module(BARLINK + "barlink_device")._resolve_build_arches = lambda cpu_group: {"cuda": list(archs)}
    if "profile" in args:
        args = {**args, "profile": importlib.import_module("flliper.srt.formhp_card_profile").by_name(args["profile"])}
    built = getattr(importlib.import_module(module), function)(**args)
    if built is None:
        raise RuntimeError("nothing was built, the line above says why")
    return str(getattr(built, "__file__", None) or getattr(built, "_name", None) or built)


def run(jobs, archs: List[str], say: Callable[[str], None] = lambda s: print(s, flush=True)) -> int:
    """All of them, one after the other (most keep their files in the same few folders, behind one lock each). -> how many failed"""
    failed = 0
    for module, function, args in jobs:
        t0, name = time.time(), f"{module.removeprefix('flliper.srt.')}.{function}" + (f" {args}" if args else "")
        try:
            built = _call(module, function, args, archs)
            say(f"{time.time() - t0:6.1f} s  {built}")
        except Exception as exc:  # noqa: BLE001 -- every failure is named, the others are built all the same
            failed += 1
            say(f"FAILED    {name}: {type(exc).__name__}: {str(exc)[-1500:]}")
    say(f"{len(jobs) - failed} of {len(jobs)} built")
    return failed


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m flliper.srt.prebuild", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v100", action="store_true", help="the libraries of the V100 cards; run it with the interpreter of their environment")
    ap.add_argument("--archs", default="8.6,12.0", help="the RTX cards the extensions are for: 8.6 is the 30 series, 8.9 the 40 series, 12.0 the 50 series (default: %(default)s)")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")          # ninja lies beside the interpreter
    if a.v100:                                                                                              # what a V100's rank gets as well (foreign_rank.member_env_pairs)
        os.environ.update(CUDA_HOME=CUDA_12, TORCH_CUDA_ARCH_LIST="7.0")
    return 1 if run(V100 if a.v100 else RTX, ["7.0"] if a.v100 else a.archs.split(",")) else 0


if __name__ == "__main__":
    sys.exit(main())
