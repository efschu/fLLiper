# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ROUND-RNG (formhp-cxxloop-1029, U4b): the random numbers of a Form B sampling decode round from ONE device-side source
whose state is a counter WORD in device memory -- so a Python round, a graph replayed by torch and a graph launched by the C++
round engine (formhp_cxx_tail, a raw cudaGraphExec_t launch without torch's replay_prologue) all advance it the same way.

Why. A sampling round draws uniforms at three places: the DFlash2 selector's path sample (inside the draft graph:
``_SelectorDraftSampler.__call__``, and its eager twin ``_propose_selector_block``), the selector accept
(``dspark_accept._accept_sampling_core``: bs x gamma + bs) and the plain chain accept
(``dflash_utils.compute_dflash_sampling_correct_drafts_and_bonus``: the same two blocks). With ``torch.rand`` those are philox
draws whose offset lives in torch's HOST generator: a captured graph advances it only in ``CUDAGraph.replay()``
(replay_prologue fills the graph's offset tensor and bumps the generator). The C++ engine launches the recorded graphs
directly -- every engine round would draw THE SAME numbers (wrong distribution), which is why the engine refused every
sampling round (formb192: by=sampling:622 of 1024, 61 % of the real rounds; the Latte and every real client sample).

How. ``fill(out)``: one Triton program reads the counter c, writes ``out[i] = philox_uniform(seed, c * STRIDE + i)`` and stores
c + 1 -- no host value, nothing baked into a capture; the same kernel inside a capture is a node that reads and bumps the word
at replay time. Every call site that drew ``torch.rand`` draws ``fill`` instead (one launch per site; the plan's "one call per
round for all three" is not possible here: the selector draw is inside the draft graph of round N+1, the accept draws in round
N's accept -- per-site launches on ONE counter give the same property). The C++ engine's self-test saves the word before the
Python run and puts it back before the engine run (formhp_cxx_tail._host_state), so both runs draw identical numbers and the
compare stays byte-exact.

Distribution. Uniform on [0, 1) as torch.rand (float32; Triton >= 3.x splits the int64 offset into lo/hi words: philox 4x32-10 +
uint_to_uniform_float, 31-bit resolution instead of torch's 24 bits; an older Triton runs the 4x64 philox on the whole offset,
equally uniform -- the self-test line names which one runs, with the seed and the Triton version); a different STREAM than torch's generator with the same statistics -- the sampling verify's
exactness argument only needs independent U(0,1) draws. Seed: torch.initial_seed() at construction (the server seeds torch
with --random-seed at boot). Greedy rounds draw nothing: greedy stays bit-identical.

Boot self-test (eager, at construction, never inside a capture): counter advances by one per fill; equal counter -> equal
bits; different counters -> different bits; all values in [0, 1); mean / variance / a KS bound over 2^18 draws; on CUDA a
captured fill replayed three times advances the word three times and draws exactly what three eager fills from the same word
draw. Logged once: ``FORMHP-ROUND-RNG self-test PASSED|FAILED``; FAILED = torch.rand everywhere (the old path) and the C++
engine keeps refusing sampling rounds.

Switch: ``FLLIPER_FORMHP_ROUND_RNG`` (default ON under FLLIPER_FORMHP, rule 14.10.; 0 = torch.rand at every site, byte for
byte the old path). Outside Form B the module is never active.

Fremdprojekte: Triton's philox (``triton.language.random``, MIT) as the generator; PyTorch's graph-safe philox design (BSD,
CUDAGeneratorImpl.h "CUDA Graph-safe RNG states": seed + offset read from device memory at replay) as the model -- here the
offset word is advanced by the kernel itself instead of by the host replay prologue; Basalt (MIT) samples on the host side of its
loop, nothing to take for a device word. No code copied.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from typing import Dict, Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # noqa: BLE001 -- a bare CPU build without triton: the module is never active
    triton = None
    tl = None

logger = logging.getLogger(__name__)

TAG = "FORMHP-ROUND-RNG"
ENV = "FLLIPER_FORMHP_ROUND_RNG"
#: offsets per fill (one counter step): any fill of up to STRIDE values draws from its own disjoint philox range
STRIDE = 1 << 20
BLOCK = 1024

_lock = threading.Lock()
_by_dev: Dict[Tuple[str, int], Optional["RoundRng"]] = {}


def switch_on() -> bool:
    if os.environ.get(ENV, "1").strip().lower() in ("0", "false", "off", "no", ""):
        return False
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP.get())
    except Exception:  # noqa: BLE001
        return os.environ.get("FLLIPER_FORMHP", "0").strip().lower() in ("1", "true", "on", "yes")


if triton is not None:

    @triton.jit
    def _round_rng_kernel(counter_ptr, out_ptr, n, seed, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
        c = tl.load(counter_ptr)
        base = c * STRIDE
        for start in range(0, n, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            r = tl.rand(seed, base + offs)
            tl.store(out_ptr + offs, r, mask=offs < n)
        # Q1 S2: every warp has read the counter before any thread stores c + 1 (the load sits in every thread, the store in
        # one; without a barrier warp 0 may formally store before warp 3 loaded -> part of the fill from range c + 1)
        tl.debug_barrier()
        tl.store(counter_ptr, c + 1)

else:  # pragma: no cover
    _round_rng_kernel = None


class RoundRng:
    """One per device. ``counter``: int64[1] device word; ``seed``: host int (constant for the process)."""

    def __init__(self, device: torch.device, seed: Optional[int] = None):
        self.device = torch.device(device)
        self.seed = int(torch.initial_seed() if seed is None else seed) & 0x7FFFFFFFFFFFFFFF
        self.counter = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.fills = 0  # host count of eager fills (diagnostic only; captured fills are counted by the word itself)

    def fill(self, out: torch.Tensor) -> torch.Tensor:
        """``out`` (float32, contiguous, any shape, <= STRIDE elements) <- U[0, 1); one counter step. Graph-safe."""
        if out.dtype != torch.float32 or not out.is_contiguous():
            raise ValueError(f"{TAG}: fill wants a contiguous float32 tensor, got {out.dtype} contiguous={out.is_contiguous()}")
        n = int(out.numel())
        if n > STRIDE:
            raise ValueError(f"{TAG}: {n} values > STRIDE {STRIDE}")
        if out.device != self.counter.device:
            raise ValueError(f"{TAG}: out on {out.device}, counter on {self.counter.device}")
        _round_rng_kernel[(1,)](self.counter, out, n, self.seed, STRIDE=STRIDE, BLOCK=BLOCK, num_warps=4)
        self.fills += 1
        return out

    def rand(self, *shape: int) -> torch.Tensor:
        """``torch.rand(shape)`` from this source (a fresh tensor; inside a capture it comes from the capture pool)."""
        out = torch.empty(tuple(int(s) for s in shape), dtype=torch.float32, device=self.device)
        return self.fill(out)

    # -- the C++ engine's self-test bracket ------------------------------------------------------------------------------------
    def save(self) -> torch.Tensor:
        return self.counter.clone()

    def restore(self, saved: torch.Tensor) -> None:
        self.counter.copy_(saved)


def _philox_variant() -> str:
    """Q1 S7: which philox the installed Triton runs for an int64 offset -- '4x32 lo/hi' (randint4x splits the offset, triton 3.x)
    or '4x64' (older builds: the 64-bit philox on the whole offset). Both are uniform; the docstring's 31-bit figure is 4x32."""
    try:
        import inspect

        from triton.language import random as _tr

        src = inspect.getsource(_tr.randint4x)
        return "4x32 lo/hi" if "offset_hi" in src else "4x64"
    except Exception:  # noqa: BLE001
        return "?"


def _ks_bound(x: torch.Tensor) -> float:
    """Kolmogorov-Smirnov statistic of ``x`` against U(0,1)."""
    v, _ = torch.sort(x.double().reshape(-1).cpu())
    n = v.numel()
    i = torch.arange(1, n + 1, dtype=torch.float64)
    return float(torch.maximum(i / n - v, v - (i - 1) / n).max())


STAT_DRAWS = 3  # a sound source misses all three about once in 10^9 starts


def _statistics(x: torch.Tensor) -> Tuple[bool, str]:
    """5 sigma on the mean (sd 0.2887 / sqrt n), the variance within 2 %, KS below the 0.1 % critical value (1.95 / sqrt n)."""
    n = x.numel()
    mean, var, ks = float(x.double().mean()), float(x.double().var()), _ks_bound(x)
    off = abs(mean - 0.5) > 5 * 0.2887 / math.sqrt(n) or abs(var - 1.0 / 12.0) > 0.02 / 12.0 or ks > 1.95 / math.sqrt(n)
    return not off, f"mean {mean:.5f} var {var * 12:.5f}/12 ks {ks:.5f} over {n}"


def selftest(rng: RoundRng) -> Tuple[bool, str]:
    """The boot self-test (eager). Restores the counter it found."""
    c0 = rng.save()
    try:
        a = rng.rand(1000)
        b = rng.rand(1000)
        if int(rng.counter.item()) != int(c0.item()) + 2:
            return False, f"counter {int(rng.counter.item())} after two fills from {int(c0.item())}"
        if torch.equal(a, b):
            return False, "two fills drew the same numbers"
        rng.restore(c0)
        a2 = rng.rand(1000)
        if not torch.equal(a.view(torch.int32), a2.view(torch.int32)):
            return False, "the same counter drew different numbers"
        # The statistics are drawn anew when they miss: the seed differs from start to start, and the KS bound below is the 0.1 % critical
        # value -- one sound source in a thousand misses it by chance (seen once: ks 0.00392 against 0.00381, and the strict warm-up ended
        # the server over it). Each draw is another counter word, so the draws share no number; a source that is off misses all of them.
        missed = []
        for _ in range(STAT_DRAWS):
            big = rng.rand(1 << 18)
            lo, hi = float(big.min()), float(big.max())
            if lo < 0.0 or hi >= 1.0:
                return False, f"values outside [0, 1): min {lo} max {hi}"
            ok, said = _statistics(big)
            if ok:
                break
            missed.append(said)
        else:
            return False, f"statistics off in {STAT_DRAWS} of {STAT_DRAWS} draws: " + "; ".join(missed)
        why = said + (f" (draw {len(missed) + 1}; missed by chance before: {'; '.join(missed)})" if missed else "")
        if rng.device.type == "cuda":
            rng.restore(c0)
            want = torch.stack([rng.rand(77) for _ in range(3)])
            rng.restore(c0)
            out = torch.empty(77, dtype=torch.float32, device=rng.device)
            side = torch.cuda.Stream(device=rng.device)
            side.wait_stream(torch.cuda.current_stream(rng.device))
            g = torch.cuda.CUDAGraph()
            with torch.cuda.stream(side):
                g.capture_begin(capture_error_mode="thread_local")
                try:
                    rng.fill(out)
                finally:
                    g.capture_end()
            torch.cuda.current_stream(rng.device).wait_stream(side)
            if int(rng.counter.item()) != int(c0.item()):
                return False, "the capture itself moved the counter"
            got = []
            for _ in range(3):
                g.replay()
                got.append(out.clone())
            got_t = torch.stack(got)
            if int(rng.counter.item()) != int(c0.item()) + 3:
                return False, f"three replays moved the counter by {int(rng.counter.item()) - int(c0.item())}"
            if not torch.equal(want.view(torch.int32), got_t.view(torch.int32)):
                return False, "graph replays drew other numbers than eager fills from the same word"
            del g
            why += "; graph replay x3 == eager x3, word +3"
        return True, why
    finally:
        rng.restore(c0)


def for_device(device) -> Optional[RoundRng]:
    """The device's source (made + self-tested at the first eager call), or None: switch off, not Form B, no triton, a failed
    self-test, or the first call came inside a capture (the self-test cannot run there -- that call site keeps torch.rand until
    an eager call decides)."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    key = (dev.type, int(dev.index or 0))
    if key in _by_dev:
        return _by_dev[key]
    if triton is None or not switch_on():
        _by_dev[key] = None
        return None
    if dev.type == "cuda":
        try:
            if torch.cuda.is_current_stream_capturing():
                return None  # undecided: no self-test inside a capture
        except Exception:  # noqa: BLE001
            pass
    with _lock:
        if key in _by_dev:
            return _by_dev[key]
        try:
            rng = RoundRng(dev)
            ok, why = selftest(rng)
        except Exception as exc:  # noqa: BLE001
            rng, ok, why = None, False, f"raised {type(exc).__name__}: {exc}"
        _by_dev[key] = rng if ok else None
        (logger.info if ok else logger.error)(
            "%s self-test %s on %s: %s; seed=%s triton=%s philox=%s (the sampling round's uniforms from one device counter word: "
            "Python, torch replay and the C++ engine advance it alike; a later reseed of torch does not move it; %s=0 / FAILED = "
            "torch.rand)", TAG, "PASSED" if ok else "FAILED", dev, why, getattr(rng, "seed", "?"),
            getattr(triton, "__version__", "?"), _philox_variant(), ENV)
        return _by_dev[key]


def active(device) -> Optional[RoundRng]:
    """The source when it is DECIDED and on, else None -- never builds or tests (for the C++ engine's eligibility gate)."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return _by_dev.get((dev.type, int(dev.index or 0)))


def split_accept_final(rng: "RoundRng", bs: int, gamma: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """ONE fill for the chain accept: ``(uniform_samples [bs, gamma], uniform_final [bs])`` from DISJOINT ranges of it, the final
    block starting on a 16-byte boundary (Q1 S3: at gamma 7 the offset bs * 7 floats is unaligned for bs not in {4, 8} -- a new
    pointer specialization of the Triton chain kernel, compiled at first use)."""
    n_acc = int(bs) * int(gamma)
    off = (n_acc + 3) // 4 * 4
    u = rng.rand(off + int(bs))
    return u[:n_acc].view(int(bs), int(gamma)), u[off:off + int(bs)]


def rand(shape: Tuple[int, ...], device) -> torch.Tensor:
    """``torch.rand(shape, float32, device)`` -- from the round source when it is on, else torch's generator (the old path)."""
    rng = for_device(device)
    if rng is None:
        return torch.rand(shape, dtype=torch.float32, device=device)
    return rng.rand(*shape)


def reset_for_tests() -> None:
    _by_dev.clear()
