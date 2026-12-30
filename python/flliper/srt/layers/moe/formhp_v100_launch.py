# SPDX-License-Identifier: Apache-2.0
"""formhp_v100_launch -- FEWER KERNEL STARTS per layer in the V100 expert pass (formhp-v100-launches-1107).

Finding (another seat's measurement): the V100 round time hangs on the FIXED number of kernel starts in the captured CUDA graph (~7.4 us each
on the V100), not on rows or hits. NVFP4 fast form, ``V100Experts.decode_into`` per layer: 1 pack + 2 per chunk of 8 virtual tokens (1Cat raw
W13+SwiGLU, raw W2+reduce) + 1 reduce = 2 + 2 * ceil(4 * T / 8) starts: T=8 -> 10 starts (~75 us), T=48 -> 50 starts (~366 us). The pack
kernel already puts the occupied groups in front; at bs6 on a V100 ~20-30 of 192 groups are occupied, the rest runs empty and costs only starts.

Way chosen (evidence in ``formhp_csrc/formhp_v100_moe_launch.cu`` header and the report): ONE start per stage over ALL groups. 1Cat-vLLM's two raw
ops refuse M outside {4, 8, 16} (W13) / 1..16 (W2) in their host wrappers only; the kernels are per-route / per-group independent. The tiny
shared library built from this file's .cu launches 1Cat's own kernel bodies (copied, Apache-2.0) with a grid-stride loop over the groups the pack
kernel occupied (read on the device from gmeta): per layer pack + W13 + W2 + reduce = 4 starts at EVERY bucket (T=48: 50 -> 4).

Not chosen, with reason: (2) CUDA conditional graph nodes (cudaGraphConditionalHandle, CUDA >= 12.3, needs a graph built by the driver API, not by
torch.cuda.graph capture, and a handle written by a device kernel per chunk: more starts than it saves for 3 occupied chunks).

Measured on a V100 (07.11. 14:52, tools/v100/v100_formats_gpu_test.py --stages launches), us per layer of the expert pass: all(g=32) T=1 36.9, T=6 125.5,
T=48 865.6 (groups in flight 192 brings nothing); chunk16 T=6 152.6, T=48 1009; the old chunk-8 loop T=6 135.2, T=48 999.6. Checked against an
independent fp32 reference from the checkpoint bits (v100_chunk8_check.py on branch desk/formhp-v100-chunk8-check-1107, 15:35): all modes rel 6.3-7.0e-4, eager == graph. So there is exactly ONE mode
and ONE fallback, no switches (no switches for dead paths):
  * ``all`` -- one start per stage over all groups, groups in flight = GROUPS_IN_FLIGHT (32, a constant), every bucket including T <= 2;
  * ``chunk16`` -- 1Cat's own ops in chunks of 16 virtual tokens (W13 then runs split-K 1): the AUTOMATIC, NAMED fallback when the library is missing,
    the build exceeds BUILD_TIMEOUT_S or the load-time check against the fp32 reference fails (formhp_v100_experts.V100Experts._setup_launch).

Split-K note: per route the arithmetic is 1Cat's M=8 instance (split-K 4). chunk16 runs split-K 1 (and an M=4/8 remainder split-K 5/4): other fp32 summation
orders over the same K, equal only within tolerance (every check compares by tolerance against fp32, never variant against variant).

GROUPED decode (formhp-v100grouped-1110, K1): ``mode all`` above still streams the whole expert for EVERY lookup (measured 1.34 ms + 3.45 us per V100 lookup, ~800 GB/s
per lookup = the HBM floor of one read per lookup). From ``GROUPED_MIN_T`` rows on, ``V100Experts.decode_into`` takes the grouped library
(``formhp_csrc/formhp_v100_grouped.cu``, :class:`GroupedLib`): a plan on expert level packs the lookups of one expert into packs of 8 (one mma m8n8k4 with 8 real A rows),
the weights are read once per pack, W2 sums the four quarters over K = 640 in one register, the reduce runs in a fixed order: still 4 starts per layer, capturable. It is a
SECOND library with its own build, so that a build / load / check failure falls back by name (``FORMHP-V100-GROUPED FALLBACK lookup: <why>``) to the ``all`` path above for every T.

ctypes + stdlib + torch; imported by formhp_v100_experts.py (the normal import, one module object).
Fremdprojekte: 1Cat-vLLM (Apache-2.0) kernel bodies (also nvfp4_grouped_decode_sm70.cu for the grouped one), dnv2003/v100-skinny (MIT) layout; nothing else adopted.
"""
from __future__ import annotations

import ctypes as C
import fcntl
import hashlib
import time
import os
import shutil
import subprocess
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple

MARK = "FORMHP-V100-LAUNCHES"
ENV_SO = "FLLIPER_V100_LAUNCH_SO"  # a prebuilt library instead of the nvcc build (deployment path, not a mode switch)
MODES = ("all", "chunk16")
#: groups (virtual tokens of ten routes) in flight per start; the loop covers any number of occupied groups, this only sets the parallel width.
#: 32 measured best (07.11.: 192 groups in flight brings nothing); a constant since that measurement.
GROUPS_IN_FLIGHT = 32
#: the per-layer expert-pass target (us) this work aims at (task: ~60-75 us instead of ~366 at T=48)
TARGET_US = "60-75"
#: measured per start on the V100 (another seat), the unit of the estimate printed beside the real numbers
US_PER_START = 7.4
#: MEASURED us per layer of the expert pass on a V100 (07.11., --stages launches), per bucket: the reference printed in the ON / FE lines
MEASURED_US = {"all": {1: 36.9, 6: 125.5, 48: 865.6}, "chunk16": {6: 152.6, 48: 1009.0}}
MEASURED_SRC = "V100 07.11. v100_formats_gpu_test --stages launches"
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "formhp_csrc", "formhp_v100_moe_launch.cu")
NVCC_DEFAULT = "/usr/local/cuda-12.8/bin/nvcc"
#: build time limit (s): the lock wait AND the nvcc run; past it = LaunchUnavailable (a named fallback to the chunk loop), never a peer stuck in a build
BUILD_TIMEOUT_S = 240
NVCC_FLAGS = ("-std=c++17", "-O2", "-gencode", "arch=compute_70,code=sm_70", "-Wno-deprecated-gpu-targets", "-Xptxas", "-Werror", "-Werror",
              "all-warnings", "-shared", "-Xcompiler", "-fPIC")


#: formhp-v100grouped-1110 (K1b): the grouped library. ONE source for the constants (the tests and the peer's lines read these).
GROUPED_MARK = "FORMHP-V100-GROUPED"
ENV_GROUPED_SO = "FLLIPER_V100_GROUPED_SO"  # a prebuilt grouped library instead of the nvcc build (deployment path, not a mode switch)
#: env switch for the grouped threshold (GSW-1110, A/B boot): unset / empty = the default 32 (grouped ON as today); an integer >= 1 = that threshold; any value above the top decode rung switches the grouped path off
#: (the top rung is 64 for 8 seats; 257 is always above it) -- ``formhp_v100_experts._setup_grouped`` names it in its OFF line. Invalid values raise.
ENV_GROUPED_MIN_T = "FLLIPER_V100_GROUPED_MIN_T"
GROUPED_MIN_T_DEFAULT = 32


def grouped_min_t(env: Optional[Mapping[str, str]] = None) -> int:
    """The rows (T) from which the decode pass takes the grouped kernels; below it the lookup kernels (``all``) are cheaper (measured seed: 32; the V100
    ``scaling`` stage of tools/v100/v100_formats_gpu_test.py decides the real value). ONE place: the env ``FLLIPER_V100_GROUPED_MIN_T`` overrides the default
    for an A/B boot -- unset or empty (spaces only count as empty) -> the default; whole number >= 1 -> that threshold; any value above the top decode rung switches the grouped path off
    (the top rung is 64 for 8 seats; 257 is always above it); anything else raises a ValueError naming env, value and the allowed form -- the boot NEVER silently falls back to the default on a miswritten value.
    Must be <= formhp_v100_experts.DECODE_WORK_MAX_TOKENS for the grouped pass to stay reachable."""
    src = os.environ if env is None else env
    raw = str(src.get(ENV_GROUPED_MIN_T, "") or "").strip()
    if not raw:
        return GROUPED_MIN_T_DEFAULT
    try:
        n = int(raw)
    except ValueError as exc:
        raise ValueError(f"{ENV_GROUPED_MIN_T}={raw!r}: not a whole number; expected an integer >= 1 (the grouped decode threshold T; default {GROUPED_MIN_T_DEFAULT}; "
                         f"any value above the top decode rung switches the grouped path off -- the top rung is 64 for 8 seats; 257 is always above it)") from exc
    if n < 1:
        raise ValueError(f"{ENV_GROUPED_MIN_T}={raw!r}: below 1; expected an integer >= 1 (the grouped decode threshold T; default {GROUPED_MIN_T_DEFAULT}; "
                         f"any value above the top decode rung switches the grouped path off -- the top rung is 64 for 8 seats; 257 is always above it)")
    return n


#: the threshold + its source, read ONCE at import; every reader (LM.GROUPED_MIN_T in experts, grouped_on_line) reads this pair -- one place, no recomputed value
GROUPED_MIN_T = grouped_min_t()
GROUPED_MIN_T_SRC = "env" if str(os.environ.get(ENV_GROUPED_MIN_T, "") or "").strip() else "default"
#: packs in flight (grid.y of W13; W2 runs a quarter of it, 4 warps per block): a parallel width only, the grid-stride loop covers any number of packs
PACKS_IN_FLIGHT = 64
#: kernel starts per layer of the grouped pass: plan (+ bf16 -> fp16), W13 + SwiGLU, W2 (four quarters), reduce
GROUPED_STARTS = 4
#: lookups the plan handles (formhp_v100_grouped_kernels.cuh kMaxLookups) = DECODE_WORK_MAX_TOKENS (256) x top-10
GROUPED_MAX_LOOKUPS = 2560
GROUPED_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "formhp_csrc", "formhp_v100_grouped.cu")
GROUPED_DEPS = (os.path.join(os.path.dirname(os.path.abspath(__file__)), "formhp_csrc", "formhp_v100_grouped_kernels.cuh"),)


#: qwen-v100-1223 (FORMHP-V100-ONE, formhp_csrc/formhp_v100_one_kernels.cuh): the whole pass of a decode window in ONE start instead of four -- plan, W13 + SwiGLU, W2 and the sum over a row's experts in 80
#: blocks that stay on the card and wait for each other once. At 8 rows the four starts are 27.6 of the pass's 54 us (start 11, 23.12.).
ONE_MARK = "FORMHP-V100-ONE"
#: 1 (default) = every rung up to ONE_MAX_T takes it where the start's race shows it the faster; 0 = the four starts everywhere; "all" = at every such rung, whatever the race says. Read when the card is set up
ENV_ONE = "FLLIPER_FORMHP_V100_ONE"
ENV_ONE_SO = "FLLIPER_V100_ONE_SO"  # a prebuilt library instead of the nvcc build (deployment path, not a mode switch)
ONE_MAX_T = 64
#: its blocks wait for each other: the card must hold them all at once, one a multiprocessor (a V100 has 80)
ONE_BLOCKS = 80
#: the rungs the start times; a rung between two of them goes with the next larger one
ONE_RACE_T = (4, 8, 16, 24, 32, 48, 64)
ONE_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "formhp_csrc", "formhp_v100_one.cu")
ONE_DEPS = tuple(os.path.join(os.path.dirname(ONE_SRC), n) for n in ("formhp_v100_one_kernels.cuh", "formhp_v100_grouped_kernels.cuh"))


def one_mode(env: Optional[Mapping[str, str]] = None) -> str:
    v = str((os.environ if env is None else env).get(ENV_ONE, "") or "1").strip().lower()
    return "0" if v in ("0", "off", "false", "no") else ("all" if v == "all" else "1")


class LaunchUnavailable(RuntimeError):
    pass


def starts_per_layer(mode: str, G: int) -> int:
    """Kernel starts of ONE layer's expert pass (decode_into): pack + stages + reduce, for a bucket of G = 4 * T virtual tokens."""
    if mode == "all":
        return 4  # pack + W13 + W2 + reduce
    return 2 + 2 * len(chunks_for(G, 16))


def chunk8_starts(G: int) -> int:
    """The loop this replaced (the integration line's, 1Cat chunks of 8): 2 + 2 * ceil(G / 8) -- only the 'was' column of the ON line."""
    return 2 + 2 * len(chunks_for(G, 8))


def measured_us(mode: str, rows: int) -> Optional[float]:
    return MEASURED_US.get(mode, {}).get(int(rows))


def chunks_for(G: int, size: int) -> list:
    """(first virtual token, count) per 1Cat call. 1Cat's W13 accepts exactly 4 / 8 / 16 per call: groups of ``size``, the remainder (a multiple
    of 4: G = 4 * T) in 8s then a 4."""
    out, p0 = [], 0
    while p0 < G:
        rest = G - p0
        p = size if rest >= size else (8 if rest >= 8 else 4)
        out.append((p0, p))
        p0 += p
    return out


def _cache_dir() -> str:
    d = os.environ.get("FLLIPER_V100_CACHE", os.path.expanduser("~/.cache/flliper_v100"))
    os.makedirs(d, exist_ok=True)
    return d


def build(log: Optional[Callable[[str], None]] = None) -> str:
    """Path of ``libformhp_v100_moe_launch_sm70_<hash>.so`` (nvcc once per source hash; concurrent builders serialise on a file lock).
    ``FLLIPER_V100_LAUNCH_SO`` names a prebuilt library instead. A missing nvcc / failed build is :class:`LaunchUnavailable`."""
    return _build_so(SRC, (), "libformhp_v100_moe_launch_sm70", ENV_SO, "the one-start-per-stage kernels", log)


def build_grouped(log: Optional[Callable[[str], None]] = None) -> str:
    """formhp-v100grouped-1110 (K1b): path of ``libformhp_v100_grouped_sm70_<hash>.so`` -- the same nvcc command and cache as :func:`build`, its own library (the hash covers
    the .cu AND the kernel header). ``FLLIPER_V100_GROUPED_SO`` names a prebuilt one. A missing nvcc / failed build is :class:`LaunchUnavailable`."""
    return _build_so(GROUPED_SRC, GROUPED_DEPS, "libformhp_v100_grouped_sm70", ENV_GROUPED_SO, "the grouped decode kernels", log)


def build_one(log: Optional[Callable[[str], None]] = None) -> str:
    """qwen-v100-1223: path of ``libformhp_v100_one_sm70_<hash>.so`` -- the same nvcc command and cache as :func:`build`. ``FLLIPER_V100_ONE_SO`` names a prebuilt one."""
    return _build_so(ONE_SRC, ONE_DEPS, "libformhp_v100_one_sm70", ENV_ONE_SO, "the one-start expert pass", log)


def ready() -> Tuple[bool, str]:
    """qwen-v100-1223: does the one-start library lie there finished -- (True, its path) or (False, why not)? Builds nothing. This is what the boot plan may count on: it is solved before a card
    opens the library, and one that still has to be built can miss its time limit (then a layer has up to 34 starts instead of 4, see formhp_plan.v100_rank_graph_mib_per_rung)."""
    try:
        nvcc, so = _so_of(SRC, (), "libformhp_v100_moe_launch_sm70", ENV_SO)
    except LaunchUnavailable as exc:
        return False, str(exc)
    return (True, so) if nvcc is None or os.path.exists(so) else (False, f"{os.path.basename(so)} is not built yet")


def _so_of(src_path: str, deps: Sequence[str], stem: str, env_so: str) -> Tuple[Optional[str], str]:
    """(nvcc, the library's path): nvcc None = a prebuilt library named by ``env_so``."""
    pre = os.environ.get(env_so)
    if pre:
        if not os.path.exists(pre):
            raise LaunchUnavailable(f"{env_so}={pre}: no such file")
        return None, pre
    nvcc = os.environ.get("FLLIPER_V100_NVCC", NVCC_DEFAULT)
    if not os.path.exists(nvcc):
        nvcc = shutil.which("nvcc") or ""
    if not nvcc:
        raise LaunchUnavailable("nvcc not found (FLLIPER_V100_NVCC / " + NVCC_DEFAULT + ")")
    with open(src_path, "rb") as f:
        src = f.read()
    for dep in deps:   # a header the .cu includes is part of the source hash
        with open(dep, "rb") as f:
            src += b"\0" + f.read()
    h = hashlib.sha256(nvcc.encode() + b"|".join(a.encode() for a in NVCC_FLAGS) + src).hexdigest()[:16]
    return nvcc, os.path.join(_cache_dir(), f"{stem}_{h}.so")


def _build_so(src_path: str, deps: Sequence[str], stem: str, env_so: str, what: str, log: Optional[Callable[[str], None]]) -> str:
    nvcc, so = _so_of(src_path, deps, stem, env_so)
    if nvcc is None:
        return so
    deadline = time.monotonic() + BUILD_TIMEOUT_S
    with open(os.path.join(_cache_dir(), "build.lock"), "w") as lk:
        while True:  # a lock held by a stuck builder must not hold this peer: poll with a deadline
            try:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise LaunchUnavailable(f"build lock {lk.name} still held after {BUILD_TIMEOUT_S}s")
                time.sleep(0.5)
        if not os.path.exists(so):
            tmp = so + f".tmp{os.getpid()}"
            cmd = [nvcc, *NVCC_FLAGS, src_path, "-o", tmp]
            if log:
                log(f"{MARK} building {what} for sm_70: {' '.join(cmd)}")
            try:
                r = subprocess.run(["nice", "-n", "19"] + cmd, capture_output=True, text=True, timeout=max(1.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired as exc:
                raise LaunchUnavailable(f"nvcc did not finish within {BUILD_TIMEOUT_S}s") from exc
            if r.returncode:
                raise LaunchUnavailable(f"nvcc failed ({r.returncode}): {r.stderr[-1500:]}")
            os.replace(tmp, so)
    return so


class LaunchLib:
    """The two one-start-per-stage entry points. All pointers are device pointers of CONTIGUOUS tensors the caller shaped (the same views the
    1Cat ops take); the stream is torch's current stream (so graph capture records the start on the capture stream)."""

    def __init__(self, so: str):
        self.so = so
        lib = C.CDLL(so)
        vp, ci = C.c_void_p, C.c_int
        lib.formhp_v100_launch_abi.restype = ci
        if lib.formhp_v100_launch_abi() != 1:
            raise LaunchUnavailable(f"{so}: launch ABI {lib.formhp_v100_launch_abi()} != 1")
        lib.formhp_v100_w13_all.restype = ci
        lib.formhp_v100_w13_all.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, vp]
        lib.formhp_v100_w2_all.restype = ci
        lib.formhp_v100_w2_all.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, vp]
        self.lib = lib

    @staticmethod
    def _stream(dev=None) -> int:
        import torch

        return int(torch.cuda.current_stream(dev).cuda_stream)

    def w13(self, x, w13, c13, g13, ids, inter, gmeta_last: int, interleaved: bool, grid_groups: int, groups_total: int) -> None:
        r = self.lib.formhp_v100_w13_all(x.data_ptr(), w13.data_ptr(), c13.data_ptr(), g13.data_ptr(), ids.data_ptr(), inter.data_ptr(),
                                         int(gmeta_last), 1 if interleaved else 0, int(grid_groups), int(groups_total), self._stream(x.device))
        if r:
            raise LaunchUnavailable(f"formhp_v100_w13_all: CUDA error {r}")

    def w2(self, inter, w2, c2, g2, ids, wv, vout, gmeta_last: int, grid_groups: int, groups_total: int) -> None:
        r = self.lib.formhp_v100_w2_all(inter.data_ptr(), w2.data_ptr(), c2.data_ptr(), g2.data_ptr(), ids.data_ptr(), wv.data_ptr(),
                                        vout.data_ptr(), int(gmeta_last), int(grid_groups), int(groups_total), self._stream(inter.device))
        if r:
            raise LaunchUnavailable(f"formhp_v100_w2_all: CUDA error {r}")


def open_lib(log: Optional[Callable[[str], None]] = None) -> LaunchLib:
    return LaunchLib(build(log))


class GroupedLib:
    """formhp-v100grouped-1110 (K1b): the four entry points of ``formhp_v100_grouped.cu`` (ABI 1). Device pointers of CONTIGUOUS tensors; torch's current stream (a captured
    start lands on the capture stream); no sync, no allocation. ``stats`` of :meth:`plan` is the device address of an int64 [3] counter (packs, valid lookups, calls) or 0."""

    def __init__(self, so: str):
        self.so = so
        lib = C.CDLL(so)
        vp, ci = C.c_void_p, C.c_int
        lib.formhp_v100_grouped_abi.restype = ci
        if lib.formhp_v100_grouped_abi() != 1:
            raise LaunchUnavailable(f"{so}: grouped ABI {lib.formhp_v100_grouped_abi()} != 1")
        lib.formhp_v100_grouped_plan.restype = ci
        lib.formhp_v100_grouped_plan.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, vp]
        lib.formhp_v100_grouped_w13.restype = ci
        lib.formhp_v100_grouped_w13.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, vp]
        lib.formhp_v100_grouped_w2.restype = ci
        lib.formhp_v100_grouped_w2.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, vp]
        lib.formhp_v100_grouped_reduce.restype = ci
        lib.formhp_v100_grouped_reduce.argtypes = [vp, vp, vp, vp, ci, vp]
        self.lib = lib

    @staticmethod
    def _stream(dev=None) -> int:
        import torch

        return int(torch.cuda.current_stream(dev).cuda_stream)

    def _chk(self, what: str, r: int) -> None:
        if r:
            raise LaunchUnavailable(f"formhp_v100_grouped_{what}: CUDA error {r}")

    def plan(self, ids, g2l_row, h, x16, rows, experts, sizes, total, lk_valid, stats: int, tokens: int) -> None:
        self._chk("plan", self.lib.formhp_v100_grouped_plan(
            ids.data_ptr(), g2l_row.data_ptr(), h.data_ptr(), x16.data_ptr(), rows.data_ptr(), experts.data_ptr(), sizes.data_ptr(), total.data_ptr(),
            lk_valid.data_ptr(), int(stats) or None, int(tokens), self._stream(ids.device)))

    def w13(self, x16, w13, c13, g13, rows, experts, sizes, total, inter, interleaved: bool, packs_in_flight: int, tokens: int) -> None:
        self._chk("w13", self.lib.formhp_v100_grouped_w13(
            x16.data_ptr(), w13.data_ptr(), c13.data_ptr(), g13.data_ptr(), rows.data_ptr(), experts.data_ptr(), sizes.data_ptr(), total.data_ptr(),
            inter.data_ptr(), 1 if interleaved else 0, int(packs_in_flight), int(tokens), self._stream(x16.device)))

    def w2(self, inter, w2, c2, g2, rows, experts, sizes, total, routed, packs_in_flight: int, tokens: int) -> None:
        self._chk("w2", self.lib.formhp_v100_grouped_w2(
            inter.data_ptr(), w2.data_ptr(), c2.data_ptr(), g2.data_ptr(), rows.data_ptr(), experts.data_ptr(), sizes.data_ptr(), total.data_ptr(),
            routed.data_ptr(), int(packs_in_flight), int(tokens), self._stream(inter.device)))

    def reduce(self, routed, topk_w, lk_valid, out, tokens: int) -> None:
        self._chk("reduce", self.lib.formhp_v100_grouped_reduce(
            routed.data_ptr(), topk_w.data_ptr(), lk_valid.data_ptr(), out.data_ptr(), int(tokens), self._stream(routed.device)))


def open_grouped_lib(log: Optional[Callable[[str], None]] = None) -> GroupedLib:
    return GroupedLib(build_grouped(log))


class OneLib:
    """qwen-v100-1223: the entry point of ``formhp_v100_one.cu`` (ABI 1). Device pointers of CONTIGUOUS tensors; torch's current stream (a captured start lands on the capture stream); no sync, no
    allocation. One start of it at a time on a card: its blocks wait for each other."""

    def __init__(self, so: str):
        self.so = so
        lib = C.CDLL(so)
        vp, ci = C.c_void_p, C.c_int
        lib.formhp_v100_one_abi.restype = lib.formhp_v100_one_blocks.restype = ci
        if lib.formhp_v100_one_abi() != 1 or lib.formhp_v100_one_blocks() != ONE_BLOCKS:
            raise LaunchUnavailable(f"{so}: one-start ABI {lib.formhp_v100_one_abi()} != 1 or {lib.formhp_v100_one_blocks()} blocks != {ONE_BLOCKS}")
        lib.formhp_v100_one.restype = ci
        lib.formhp_v100_one.argtypes = [vp] * 13 + [ci, ci, vp]
        self.lib = lib

    def run(self, ids, topk_w, g2l_row, h, v: Mapping[str, object], inter, words, out, interleaved: bool, tokens: int) -> None:
        r = self.lib.formhp_v100_one(ids.data_ptr(), topk_w.data_ptr(), g2l_row.data_ptr(), h.data_ptr(), v["w13"].data_ptr(), v["c13"].data_ptr(), v["g13"].data_ptr(), v["w2"].data_ptr(),
                                     v["c2"].data_ptr(), v["g2"].data_ptr(), inter.data_ptr(), words.data_ptr(), out.data_ptr(), 1 if interleaved else 0, int(tokens), LaunchLib._stream(ids.device))
        if r:
            raise LaunchUnavailable(f"formhp_v100_one: CUDA error {r}")


def open_one_lib(log: Optional[Callable[[str], None]] = None) -> OneLib:
    return OneLib(build_one(log))


def grouped_on_line(so: str = "-", note: str = "", buckets: Sequence[int] = ()) -> str:
    """K1b: ``FORMHP-V100-GROUPED ON min_t=<T> packs_in_flight=<n> lib=<file> starts_per_layer=4 (...) min_t_src=<env|default>`` -- the one line a boot shows when the grouped
    path is armed. ``buckets`` = the captured row counts: the ones >= min_t take the grouped pass. ``min_t_src`` names where the threshold came from: the env
    ``FLLIPER_V100_GROUPED_MIN_T`` (env) or the shipped default (default) -- the A/B boot reads its own threshold back off this line."""
    on = [int(t) for t in buckets if int(t) >= GROUPED_MIN_T]
    return (f"{GROUPED_MARK} ON min_t={GROUPED_MIN_T} packs_in_flight={PACKS_IN_FLIGHT} lib={os.path.basename(so)} starts_per_layer={GROUPED_STARTS} "
            f"rows_on_grouped={','.join(str(t) for t in on) or '-'} (rows below min_t keep the lookup kernels; plan on expert level for <= {GROUPED_MAX_LOOKUPS} lookups, "
            f"packs of <= 8 rows, W2 sums the four quarters over K=640 in one register; fallback: the lookup path 'all' for every T, named{(' -- ' + note) if note else ''}) "
            f"min_t_src={GROUPED_MIN_T_SRC}")


def grouped_fallback_line(why: str) -> str:
    return f"{GROUPED_MARK} FALLBACK lookup: {why}"


def on_line(mode: str, buckets: Sequence[int], so: str = "-", note: str = "") -> str:
    """ON line + the starts table per bucket (rows -> starts per layer now / was in the chunk-8 loop) + the MEASURED us per layer."""
    tab = " ".join(f"rows{T}={starts_per_layer(mode, 4 * T)}(was {chunk8_starts(4 * T)})" for T in buckets)
    ref = ", ".join(f"{m}: " + " ".join(f"T={t} {v:g}" for t, v in d.items()) for m, d in MEASURED_US.items())
    return (f"{MARK} ON mode={mode} groups_in_flight={GROUPS_IN_FLIGHT} lib={os.path.basename(so)} starts_per_layer(expert pass: pack+stages+reduce): {tab}; "
            f"measured us per layer ({MEASURED_SRC}): {ref}; fallback chunk16 when the library is missing / the build exceeds {BUILD_TIMEOUT_S}s / the "
            f"check against fp32 fails{(' -- ' + note) if note else ''}")
