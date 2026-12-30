# SPDX-License-Identifier: Apache-2.0
"""formhp-pdldense-1029 (FORMHP-PDL-DENSE): programmatic dependent launch for the Form B host's dense chain on the 5090.

Order (dense 6.7 ms a round is latency bound, roofline ~2.1 ms; Basalt chains its
dense kernels with PDL, verify.cpp:2904-2937). The dense chain is ~25 small graph nodes per layer; the kernel docs of this tree price a
small graph node at ~3.7 us (gdn_core_gnorm.py) -- most of it launch latency and CTA setup that a programmatic dependent launch overlaps with
the tail of the predecessor: the dependent's grid launches while the predecessor drains, executes ``griddepcontrol.wait`` as its FIRST
instruction (no read and no write of any buffer before it) and then runs exactly the plain launch's code.

WHAT IS ARMED. The Triton kernels this tree owns on the dense path, each with the wait first and the launch_dependents hint after its main
loop (before the epilogue stores):

    formhp_fp8_gemv._formhp_fp8_gemv_sk / _formhp_fp8_gemv (single-store variant)   the W8A16 GEMV (hc mix K1, shared / dense GEMVs)
    gdn_in_fused._gdn_in_kernel                                                    the GDN in_proj (qkvz GEMV + split)
    gdn_out_fused._gdn_out_kernel                                                  the GDN gated norm + out_proj
    hc_mix_fp8_fused._hc_up_mix_kernel                                             the hyper-connection mix's K2

The kernel text compiles ``USE_PDL`` only on capability >= 9 and never under the interpreter (the sm_86 3080s keep the exact old kernels);
the LAUNCH attribute (``launch_pdl=True``) is what ``active()`` switches -- ``griddepcontrol.wait`` without the attribute is a no-op, so the
same compiled body serves with and without PDL and the self-test below compares exactly the two launch modes.

NOT ARMED (named, by design). The Triton fused-gate router (jit_kernel/moe_fused_gate.py, folded into hc_read_fused on Form B) and every
other site behind ``jit_kernel.utils.is_arch_support_pdl()`` stay off on capability 12.x ([nan-49], opt-in FLLIPER_PDL_ON_SM12=1): the
2026-09-20 root is a hypothesis, not a proof -- see "[nan-49]" below. cuBLAS / cutlass / FlashInfer / xqa nodes have no PDL here; a kernel
launched WITHOUT the attribute is a full barrier on its predecessor (the rules below make a mixed chain safe).

THE RULES THAT MAKE A MIXED CHAIN SAFE (CUDA programming guide, programmatic dependent launch; PTX griddepcontrol):
  * every kernel launched with the attribute calls ``griddepcontrol.wait`` before its first global read or write: the wait returns when the
    prerequisite grid has COMPLETED and its memory is visible, so a write-after-read on a reused buffer (the split-K workspaces and arrival
    counters are shared per shape) is ordered as well;
  * a kernel that waits is, for its successors, a complete stand-in for its predecessors (completion of K implies completion of its waited
    predecessor) -- a PDL kernel that skipped the wait would break the chain for the kernel after it, which is the failure class of
    upstream #39126 ("PDL router fix" removed the wait and kept the launch);
  * launch_dependents is a launch HINT only (it never relaxes the wait): it sits after the main loop so the dependent's CTAs do not take SM
    resources from this kernel's own waves.

[nan-49] (jit_kernel/utils.py:895-935; moe_fused_gate.py:134-149). What the tree evidences: (1) b113aea441 (upstream #39126) dropped the
router's ``gdc_wait`` and kept ``launch_pdl`` -> a read of unwritten gate logits (ORIGIN ENTERS-AT-ROUTER-W, fn8c8b / fn8c9b); (2) with the wait
restored (fn8c12) the same router still produced whole-token NaN weights on the 5090 only (bad_logit_rows=0, bad_weight_tokens=48,
pairs_per_bad_token=10), clean when isolated from any predecessor, clean with the Triton router off (fn8c10b). That the barrier "does not order
the read on sm_120" was inferred, not shown. Facts that bear on it: Triton 3.6's ``tl.extra.cuda.gdc_wait`` is
``inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [])`` -- no operand, no memory clobber -- and CUTLASS compiles its GDC calls
out for a plain ``compute_120`` build (grid_dependency_control.h: only ``__CUDA_ARCH_FEAT_SM120_ALL`` / family builds) while the host still
sets the attribute; the router's predecessor chain on that boot also contained kernels launched with the attribute that carry no wait (the
transitivity rule above). None of it is provable without the card: the boot self-test below carries a POISON leg (every intermediate buffer of the
chain is overwritten with NaN before each replay) that makes an early read visible deterministically instead of "now and then", and the router
is opted in only by FLLIPER_PDL_ON_SM12=1 until a boot shows that leg clean with the router in the chain (the A/B is spelled out in the report).

SELF-TEST (``ensure_selftest``, first eager call of a dense kernel, before any capture; FORMHP-PDL-SELFTEST). A synthetic chain of the REAL
kernels with data dependencies through every hop (hc mix K1 + K2 -> GDN in_proj -> gated norm + out_proj -> W8A16 GEMV -> next input), the
card's geometry (hidden 2560, hc 4, lowrank 320, qkvz 12288 wide, out_proj K 4096), rows 1 / 8 / 48. Reference = the chain eager with the plain
launch; candidate = the chain CAPTURED as a CUDA graph with the PDL attribute, replayed ``REPLAYS`` times on fresh inputs, the intermediate
buffers poisoned with NaN before each replay; pass = every output byte equal to the reference, no NaN / Inf. Any difference or error ->
"FORMHP-PDL-SELFTEST FAILED ... -> OFF" for the process (the plain launches stay, as before). Not validated yet (first call) = plain launches.

TILE GRADING (Q1 condition, formhp-pdldense-1029 follow-up). The FORMHP-MIDCHAIN boot tune (formhp_fp8_smalltune.py) adopts other BLOCK / warps / stages
tiles during the eager warm-up, AFTER the chain test above ran, and the bit-equality it proves is between plain launches. Every dense launch therefore passes
its tile (kernel kind, (BLOCK_N, BLOCK_K, SPLIT_K, warps, stages), (rows, N, K)) to ``launch_kwargs``: the first EAGER launch of a tile (per kernel, config,
N, K, BLOCK_M class) is graded by ``run_tile_selftest`` -- a producer GEMV writes the activation, the tile under test reads it, captured with the attribute,
poisoned, bitwise against the plain launch (the lm_head's weight is cut to 96 MiB: the hazard is the tile's, not the grid's width). A tile first met inside a
capture launches plain (``FORMHP-PDL-SELFTEST TILE ... first met inside a capture``); a failed tile switches PDL off for the process
(``FORMHP-PDL-SELFTEST TILE FAILED ... -> OFF``). Because a captured graph only contains tiles that already ran eagerly in the warm-up, every PDL launch in
the verify graph belongs to a graded tile. Boot gate (not code): three greedy requests bit-identical (cohgate.sh) with PDL on.

Switches: ``FLLIPER_FORMHP_PDL_DENSE`` (default 1; 0 = no attribute anywhere, no self-test). Instrument: FORMHP-DENSECLOCK(-FINE) gets
``pdl=on|off|selftest|unvalidated`` on its line; the A/B is the same boot image with the switch 0.

Fremdprojekte: Basalt verify.cpp:2904-2937 / native_moe.cu:162-163 (MIT, Basalt: PDL combine dependent) -- the idea;
CUDA programming guide "Programmatic Dependent Launch and Synchronization" -- the rules; Triton ``tl.extra.cuda.gdc_*`` (MIT) -- used as
shipped (sglang's ``is_arch_support_pdl`` pattern, here with a per-chain verdict instead of an arch switch).
"""

from __future__ import annotations

from flliper.srt.layers.formhp_tolerance import tol_pair  # formhp-p2b-1107: the one tolerance contract (no bit-identity criterion)

import contextlib
import logging
import os
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from flliper.srt.formhp_capture_gate import CAPTURE_GATE, GateBusy, gate_on  # formhp-bf16pdl-1104 review SOLL: the self-test captures as a gate writer

logger = logging.getLogger(__name__)

try:  # the device helpers below are Triton functions: only where Triton imports (the CPU unit tests of a bare checkout without it skip them)
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # noqa: BLE001
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def pdl_wait():
        """``griddepcontrol.wait`` WITH a memory clobber (formhp-pdldense-1029 U1; Basalt pdl.hpp:63-65 ``asm volatile("griddepcontrol.wait;" ::: "memory")``).
        Triton's own ``tl.extra.cuda.gdc_wait`` is ``inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [])``: no clobber, so the
        compiler may move a load of a predecessor's output above the wait (the 2026-09-20 [nan-49] class: whole-token NaN router weights on sm_120).
        ``~{memory}`` makes every global access ordered against the wait at the LLVM level; the PTX order is pinned by a unit test."""
        tl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r,~{memory}", [], dtype=tl.int32, is_pure=False, pack=1)

    @triton.jit
    def pdl_prefetch_rows(W, offs_n, n_max, stride_wn, k_lo, k_max, BLOCK_K: tl.constexpr, ELEM: tl.constexpr = 1):
        """L2 prefetch of the first four k-tiles of a CTA's weight rows BEFORE the wait (Basalt pdl.hpp:4-7 / 21-23: constants (weights) may be read before
        ``pdl_wait``; "each stage's weight reads begin during the previous stage's tail"). Weights only -- never an activation, a workspace or a counter.
        A prefetch changes no value and faults on nothing: rows are clamped into the matrix (``n_max`` rows) and columns into the row
        (``min(cols, k_max - 1)``, Q1 condition: a prefetch address never leaves the matrix, the last row's tile included)."""
        LINES: tl.constexpr = (4 * BLOCK_K * ELEM + 127) // 128
        rows = tl.minimum(offs_n, n_max - 1)
        cols = tl.minimum(k_lo + tl.arange(0, LINES) * (128 // ELEM), k_max - 1)   # ELEM = bytes per element of W's pointer type
        ptrs = W + rows[:, None] * stride_wn + cols[None, :]
        tl.inline_asm_elementwise("prefetch.global.L2 [$1]; // dummy $0", "=r,l", [ptrs], dtype=tl.int32, is_pure=False, pack=1)

TAG = "FORMHP-PDL-SELFTEST"
ENV = "FLLIPER_FORMHP_PDL_DENSE"
REPLAYS = 96
ROWS = (1, 8, 48)

_lock = threading.Lock()
_verdict: Optional[bool] = None  # None = not graded, True / False = verdict
_why = ""
_forced: Optional[bool] = None  # the self-test's A/B override of the launch attribute (None = the verdict decides)
_bf16_verdict: Optional[bool] = None  # formhp-bf16pdl-1104: the BF16 family's chain verdict (None = not graded)
_bf16_why = ""
_bf16_effect: Dict[str, float] = {}  # the chain's captured replay us, plain vs PDL (FEATURE-EFFECT bf16-pdl)
_in_selftest = False
_warned = {"capture": False, "capture_bf16": False}


def switch_on() -> bool:
    """``FLLIPER_FORMHP_PDL_DENSE``: DEFAULT ON since formhp-d1overlap-1031 (31.10.);
    0 = Notaus (no attribute anywhere, no self-test, USE_PDL off: the pre-1029 kernels byte for byte).

    History: it was OFF from formb191 (29.10.): with the stage on, the greedy outputs of a prompt differed between runs (coherence gate
    yellow), with only this switch at 0 the gate was green twice, and GRAPHCLOCK dense_ms was not lower (bs1 6.8 against 6.6 ms, bs6 11.4 against
    11.0). The boot self-tests (288 chain replays + the tile gradings) all PASSED, so they do not cover the real graph's neighbourhood. The root of
    the difference was very probably NOT the dense kernels but the atomics-aligned ``moe_align_block_size`` of the Marlin MoE chains (its block order
    followed atomic arrival order) -- harmless noise, determinism of the inference is not a goal. What stays the metal's to show: the
    whole-round COHERENCE check of ``devtools/pdl_ab_check.py`` clean over N greedy runs (no garbage, no wrong facts) AND a lower dense_ms --
    FLLIPER_FORMHP_PDL_DENSE=0 is the A/B arm and the Notaus if either fails."""
    return str(os.environ.get(ENV, "1") or "1").strip().lower() in ("1", "true", "yes", "on")


ENV_TRIGGER = "FLLIPER_FORMHP_PDL_TRIGGER"
ENV_KINDS = "FLLIPER_FORMHP_PDL_KINDS"
ALL_KINDS = ("gemv", "gdn_in", "gdn_out", "hc_up", "bf16_gemv")
#: formhp-bf16pdl-1104 (D3-2a): the BF16 family -- graded by its own chain (``run_selftest_bf16``) and its own verdict, so a BF16 model (whose dense kernels
#: are the BF16 GEMV, never the W8A16 ones) arms PDL without the fp8 chain, and an fp8 model's verdict never depends on the BF16 kernel
BF16_KINDS = ("bf16_gemv",)
ENV_BF16 = "FLLIPER_FORMHP_PDL_BF16"


def trigger_code() -> int:
    """``FLLIPER_FORMHP_PDL_TRIGGER``: where a dense kernel hints its dependents (``griddepcontrol.launch_dependents``): ``early`` (1, after the main loop,
    before the epilogue's stores -- Basalt's early hint), ``end`` (2, after the last store), ``off`` (0, never: the implicit trigger at CTA exit). A/B
    bisect knob: a dependent that starts before a primary's stores and does not wait (a neighbour whose griddepcontrol.wait is compiled out) reads
    stale data only with ``early``."""
    v = str(os.environ.get(ENV_TRIGGER, "early") or "early").strip().lower()
    return {"early": 1, "end": 2, "off": 0, "never": 0, "0": 0, "1": 1, "2": 2}.get(v, 1)


def kinds_allowed() -> frozenset:
    """``FLLIPER_FORMHP_PDL_KINDS`` (comma list of gemv, gdn_in, gdn_out, hc_up; default all): only these kernels carry the programmatic attribute, the others
    launch plain (their wait is a no-op then). A/B bisect knob over the kernel neighbourhoods."""
    raw = str(os.environ.get(ENV_KINDS, "") or "").strip().lower()
    if not raw:
        return frozenset(ALL_KINDS)
    return frozenset(k.strip() for k in raw.split(",") if k.strip())


def _interpreting() -> bool:
    return str(os.environ.get("TRITON_INTERPRET", "")).strip().lower() in ("1", "true")


def device_has_pdl(device: Any = None) -> bool:
    """Compute capability >= 9.0 (the 5090 yes, the sm_86 3080s no). No CUDA = no."""
    try:
        if not torch.cuda.is_available():
            return False
        major, _minor = torch.cuda.get_device_capability(device)
        return int(major) >= 9
    except Exception:  # noqa: BLE001
        return False


ENV_PRELOAD = "FLLIPER_FORMHP_PDL_PRELOAD"


def preload_on() -> bool:
    """``FLLIPER_FORMHP_PDL_PRELOAD`` (default 1; 0 = the dense kernels wait without the weight prefetch ahead of it -- the pre-U1 PDL form, A/B)."""
    return str(os.environ.get(ENV_PRELOAD, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def compiled_in() -> bool:
    """The ``USE_PDL`` constexpr of the dense kernels: the wait / hint are in the kernel text on capability >= 9 only, never under the
    interpreter, and only with the switch on (off = the exact pre-1029 kernels)."""
    return bool(switch_on() and not _interpreting() and device_has_pdl())


def bf16_switch_on() -> bool:
    """``FLLIPER_FORMHP_PDL_BF16`` (formhp-bf16pdl-1104, default 1) under ``FLLIPER_FORMHP_PDL_DENSE``: the BF16 GEMV carries the wait / hint and the
    attribute after its own chain verdict. 0 = the BF16 GEMV of before byte for byte (USE_PDL off, no attribute, no BF16 self-test)."""
    return bool(switch_on() and str(os.environ.get(ENV_BF16, "1") or "1").strip().lower() in ("1", "true", "yes", "on"))


def active_bf16() -> bool:
    """The BF16 family's ``active``: the self-test's override, else both switches + a PASSED BF16 chain verdict."""
    if _forced is not None:
        return bool(_forced) and compiled_in()
    return bool(bf16_switch_on() and _bf16_verdict is True and compiled_in())


def active() -> bool:
    """Does a launch NOW carry the programmatic attribute: the self-test's override, else switch on + a PASSED verdict."""
    if _forced is not None:
        return bool(_forced) and compiled_in()
    return bool(switch_on() and _verdict is True and compiled_in())


def launch_kwargs(kind: Optional[str] = None, cfg: Optional[Any] = None, shape: Optional[Any] = None) -> Dict[str, Any]:
    """Extra Triton launch kwargs for a dense kernel: ``{"launch_pdl": True}`` when the attribute is armed, else nothing. Also the hook
    that grades the chain once (first eager launch; a capture cannot run it and stays plain until the verdict is in).

    ``kind`` / ``cfg`` / ``shape`` (formhp-pdldense-1029, Q1 condition): the launch's TILE -- ('gemv' | 'gdn_in' | 'gdn_out', (BLOCK_N, BLOCK_K,
    SPLIT_K, warps, stages), (rows, N, K)). The FORMHP-MIDCHAIN boot tune adopts tiles AFTER the chain self-test ran, so every tile (per kernel,
    config, N, K and BLOCK_M class) is graded under PDL at its first EAGER launch -- before any capture can bake it in -- by a two-kernel chain
    (a producer writes the activation, the tile under test reads it) captured with the attribute against the plain launch, poisoned. A tile first
    met inside a capture, or one that failed, launches plain; a failure also switches PDL off for the process."""
    if kind in BF16_KINDS:
        return _launch_kwargs_bf16(kind, cfg, shape)
    if _verdict is None and _forced is None and not _in_selftest:
        if _capturing():
            if not _warned["capture"] and switch_on() and compiled_in():
                _warned["capture"] = True
                logger.warning("FORMHP-PDL-DENSE not armed in this capture: the self-test has not run (no eager dense launch before the "
                               "capture) -- the graph keeps the plain launches")
        else:
            ensure_selftest()
    if _tuning_depth[0] > 0:
        return {}  # a tuner's candidate: plain, ungraded (see ``tuning``)
    if _forced is None and not _in_selftest and (kind or "hc_up") not in kinds_allowed():
        return {}  # FLLIPER_FORMHP_PDL_KINDS: this kernel family launches plain
    if kind is not None and _forced is None and not _in_selftest and active():
        ok = _tile_ok(kind, cfg, shape)
        if not ok:
            return {}
    return {"launch_pdl": True} if active() else {}


def _launch_kwargs_bf16(kind: str, cfg: Optional[Any], shape: Optional[Any]) -> Dict[str, Any]:
    """formhp-bf16pdl-1104: ``launch_kwargs`` of the BF16 family -- the same gates as the fp8 family (first eager launch grades the BF16 chain once, a
    capture before the verdict stays plain, tuner candidates plain, FLLIPER_FORMHP_PDL_KINDS, every tile graded at its first eager launch), on the BF16
    family's own verdict (``_bf16_verdict``)."""
    if not bf16_switch_on():
        return {}
    if _bf16_verdict is None and _forced is None and not _in_selftest:
        if _capturing():
            if not _warned["capture_bf16"] and compiled_in():
                _warned["capture_bf16"] = True
                logger.warning("FORMHP-PDL-DENSE (BF16) not armed in this capture: the BF16 self-test has not run (no eager BF16 GEMV launch before the "
                               "capture) -- the graph keeps the plain launches")
        else:
            ensure_selftest_bf16()
    if _tuning_depth[0] > 0:
        return {}
    if _forced is None and not _in_selftest and kind not in kinds_allowed():
        return {}
    if _forced is None and not _in_selftest and active_bf16():
        if not _tile_ok(kind, cfg, shape, family="bf16"):
            return {}
    return {"launch_pdl": True} if active_bf16() else {}


_tuning_depth = [0]


@contextlib.contextmanager
def tuning():
    """Around a boot tuner's candidate launches (formhp_fp8_autotune ``pick``; the FORMHP-MIDCHAIN small tune on the lines that carry it): every
    launch inside is PLAIN and grades nothing. A candidate tile is a trial, many do not fit the card (shared memory) or lose the timing; only the
    tile the tuner ADOPTS is graded, at its first eager launch after the tune, by ``_tile_ok``."""
    _tuning_depth[0] += 1
    try:
        yield
    finally:
        _tuning_depth[0] -= 1


class TileIneligible(Exception):
    """This tile cannot be graded or cannot run under PDL (shared memory over the card's limit, the kernel declines, the graded launch raised):
    it launches PLAIN, PDL stays on for every other tile. NOT a bit / NaN failure -- only those switch the stage off."""


#: shared memory a Triton GEMV-family tile needs, as the sm_120 compile reports it (``triton_compile_check``; the unit test pins the estimate against
#: the compiler over the candidate grid: it must never accept a tile the compiler sizes above the limit)
def smem_estimate(kind: str, cfg: Any, rows: int) -> int:
    if kind in BF16_KINDS:  # formhp-bf16pdl-1104: (BM, BN, BK, SPLIT, warps, stages), bf16 activation and weight tiles
        bm_, bn_, bk_, _sp, _wa, st_ = (int(v) for v in cfg)
        return max(1, st_ - 1) * (bm_ * bk_ + bk_ * bn_) * 2
    bn, bk, _split, _warps, stages = (int(v) for v in cfg)
    bm = 16 if rows <= 16 else 32 if rows <= 32 else 64
    per_stage = bn * bk + bm * bk * 2           # the e4m3 weight tile (1 B) + the bf16 activation tile
    return max(1, int(stages) - 1) * per_stage  # Triton pipelines stages - 1 loads in flight


def smem_limit(device: Any = None) -> int:
    """Opt-in shared memory per block of the device (101376 B on the 5090), 0 = unknown (no static check)."""
    try:
        return int(torch.cuda.get_device_properties(device or torch.cuda.current_device()).shared_memory_per_block_optin)
    except Exception:  # noqa: BLE001
        return 0


_tile: Dict[tuple, Optional[bool]] = {}
_tile_stats = {"passed": 0, "failed": 0, "late": 0, "lines": 0, "skipped": 0, "ineligible": 0}
TILE_LINES_MAX = 8
TILE_WEIGHT_BYTES_MAX = 96 << 20


def _tile_key(kind: str, cfg: Any, shape: Any) -> tuple:
    rows, n, k = (int(v) for v in shape)
    bm = 16 if rows <= 16 else 32 if rows <= 32 else 64
    return (str(kind), tuple(int(v) for v in cfg), int(n), int(k), bm)


def _tile_ok(kind: str, cfg: Any, shape: Any, family: str = "fp8") -> bool:
    """Graded verdict of this tile (see ``launch_kwargs``). Eager: grade now. Capture / unknown tile: plain, counted. ``family`` = whose verdict a
    failed tile switches off ("fp8": the W8A16 chain's, "bf16": the BF16 GEMV's, formhp-bf16pdl-1104)."""
    try:
        key = _tile_key(kind, cfg, shape)
    except Exception:  # noqa: BLE001 -- a caller without a usable tile: plain
        return False
    got = _tile.get(key)
    if got is not None:
        return bool(got)
    if _capturing() or key in _tile:
        if key not in _tile:
            _tile[key] = None
            _tile_stats["late"] += 1
            if _tile_stats["late"] <= TILE_LINES_MAX:
                logger.info("FORMHP-PDL-SELFTEST TILE %s cfg=%s N=%d K=%d bm=%d first met inside a capture (not graded): plain launch", key[0], key[1], key[2], key[3], key[4])
        return False
    global _verdict, _why, _in_selftest, _bf16_verdict, _bf16_why
    with _lock:
        got = _tile.get(key)
        if got is not None:
            return bool(got)
        lim = smem_limit()
        est = smem_estimate(key[0], key[1], 8 if key[4] == 16 else (24 if key[4] == 32 else 48))
        if lim and est > lim:
            # a resource rejection is a property of THIS tile, never a verdict on PDL: plain for this tile, every other tile keeps its attribute
            _tile[key] = False
            _tile_stats["skipped"] += 1
            if _tile_stats["skipped"] <= TILE_LINES_MAX:
                logger.info("%s TILE SKIPPED: %s cfg=%s N=%d K=%d bm=%d needs ~%d B shared memory, the card allows %d: plain launch for this tile, "
                            "PDL stays on for the others", TAG, key[0], key[1], key[2], key[3], key[4], est, lim)
            return False
        _in_selftest = True
        try:
            ok, why = run_tile_selftest(torch.device("cuda"), key)
        except TileIneligible as e:
            _tile[key] = False
            _tile_stats["ineligible"] += 1
            if _tile_stats["ineligible"] <= TILE_LINES_MAX:
                logger.info("%s TILE SKIPPED: %s cfg=%s N=%d K=%d bm=%d cannot be graded (%s): plain launch for this tile, PDL stays on for the "
                            "others", TAG, key[0], key[1], key[2], key[3], key[4], e)
            return False
        finally:
            _in_selftest = False
        _tile[key] = bool(ok)
        _tile_stats["passed" if ok else "failed"] += 1
        if not ok and family == "bf16":
            # formhp-bf16pdl-1104: a BF16 tile's bit / NaN difference switches the BF16 family off (the fp8 family's verdict is its own chain's)
            _bf16_verdict, _bf16_why = False, f"tile {key[0]} cfg={key[1]} N={key[2]} K={key[3]} bm={key[4]}: {why}"
            logger.error("%s TILE FAILED: %s -> OFF for the BF16 GEMV (it launches plain from now on; %s=0 skips the test)", TAG, _bf16_why, ENV_BF16)
        elif not ok:
            # only a BIT or NaN difference gets here (a raise is TileIneligible): the stage is off for the process
            _verdict, _why = False, f"tile {key[0]} cfg={key[1]} N={key[2]} K={key[3]} bm={key[4]}: {why}"
            logger.error("%s TILE FAILED: %s -> OFF (every dense kernel launches plain from now on; %s=0 skips the test)", TAG, _why, ENV)
        elif _tile_stats["lines"] < TILE_LINES_MAX:
            _tile_stats["lines"] += 1
            logger.info("%s TILE PASSED: %s cfg=%s N=%d K=%d bm=%d (%s); %d tiles graded", TAG, key[0], key[1], key[2], key[3], key[4], why, len(_tile))
    return bool(ok)


def tile_stats() -> Dict[str, int]:
    return dict(_tile_stats, graded=sum(1 for v in _tile.values() if v is not None))


def state() -> str:
    """For the DENSECLOCK line: on / off / unvalidated / selftest."""
    if not switch_on():
        return "off"
    if _in_selftest:
        return "selftest"
    if _verdict is None:
        if _bf16_verdict is not None:  # formhp-bf16pdl-1104: a BF16 model grades only the BF16 family -- the line names it
            return "on-bf16" if (_bf16_verdict and bf16_switch_on() and compiled_in()) else "off-bf16"
        return "unvalidated"
    return "on" if (_verdict and compiled_in()) else "off"


@contextlib.contextmanager
def forced(value: bool):
    """The self-test's A/B: launches inside carry the attribute (True) or not (False) whatever the verdict is."""
    global _forced
    prev = _forced
    _forced = bool(value)
    try:
        yield
    finally:
        _forced = prev


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def reset_for_tests() -> None:
    global _verdict, _why, _forced, _in_selftest, _bf16_verdict, _bf16_why
    _verdict, _why, _forced, _in_selftest = None, "", None, False
    _bf16_verdict, _bf16_why = None, ""
    _bf16_effect.clear()
    _warned["capture_bf16"] = False
    _tile.clear()
    _tile_stats.update(passed=0, failed=0, late=0, lines=0, skipped=0, ineligible=0)
    _tuning_depth[0] = 0
    _warned["capture"] = False


def verdict() -> Tuple[Optional[bool], str]:
    return _verdict, _why


def verdict_bf16() -> Tuple[Optional[bool], str]:
    return _bf16_verdict, _bf16_why


def ensure_selftest(device: Any = None) -> Optional[bool]:
    """Grade the chain once per process (eager only). Returns the verdict (None = not graded: capturing, no card, no PDL, switch off)."""
    global _verdict, _why, _in_selftest
    if _verdict is not None:
        return _verdict
    if not switch_on() or not compiled_in() or _capturing():
        return _verdict
    with _lock:
        if _verdict is not None:
            return _verdict
        _in_selftest = True
        try:
            dev = torch.device("cuda") if device is None else torch.device(device)
            ok, why = run_selftest(dev)
        except Exception as e:  # noqa: BLE001 -- the plain launch is always correct
            ok, why = False, f"self-test raised {type(e).__name__}: {e}"
        finally:
            _in_selftest = False
        _verdict, _why = bool(ok), why
    (logger.info if ok else logger.error)(
        "%s %s: %s%s", TAG, "PASSED" if ok else "FAILED", why,
        "" if ok else f" -> OFF (the dense kernels launch plain, as before; {ENV}=0 skips the test)",
    )
    if ok:
        logger.info("FORMHP-PDL-DENSE ARMED: the dense Triton kernels (W8A16 GEMV, GDN in_proj, GDN gnorm+out_proj, hc mix K2) launch with "
                    "the programmatic attribute and wait first; the Triton router stays off on sm_12x ([nan-49])")
    return _verdict


# ----------------------------------------------------------------------------------------------------------------------
# self-test


class _Chain:
    """One synthetic dense chain at ``rows`` rows: hc mix (K1 + K2) -> GDN in_proj -> gated norm + out_proj -> W8A16 GEMV -> next input.
    ``run(x)`` returns every intermediate (the poison list) and the final output."""

    HS, HC, LOWRANK, N1, N2, HV, D, HEADS = 2560, 4, 320, 8192, 4096, 32, 128, 32

    def __init__(self, dev, rows: int, seed: int):
        from flliper.srt.layers.quantization import formhp_fp8_gemv as g

        self.g = g
        self.rows = rows
        gen = torch.Generator(device="cpu").manual_seed(seed)

        def q(n: int, k: int, scale: float):
            w = torch.randn(n, k, generator=gen) * scale
            s = (w.abs().amax(1) / 448.0).clamp_min(1e-8)
            return (w / s[:, None]).to(torch.float8_e4m3fn).to(dev), s.float().to(dev)

        hs, hc, lr = self.HS, self.HC, self.LOWRANK
        self.wd, self.sd = q(lr, hc * hs, 0.02)
        self.wu, self.su = q(hc * hs, lr, 0.3)
        self.win, self.sin = q(self.N1 + self.N2, hs, 0.02)
        self.wout, self.sout = q(hs, self.N2, 0.02)  # K = HEADS * D = 4096
        self.wg, self.sg = q(hc * hs, hs, 0.02)
        self.nw = (torch.randn(self.D, generator=gen) * 0.1 + 1.0).to(torch.bfloat16).to(dev)
        self.ba = (torch.randn(rows, 2 * self.HV, generator=gen)).to(torch.bfloat16).to(dev)
        self.cfg_in = tuple(int(v) for v in g.gemv_config(rows, self.N1 + self.N2, hs))
        c = tuple(int(v) for v in g.gemv_config(rows, hs, self.N2))
        self.cfg_out = (c[0], self.D, c[2], c[3], c[4])  # BLOCK_K == the head dim
        self.cfg_g = tuple(int(v) for v in g.gemv_config(rows, hc * hs, hs))

    def input(self, gen) -> torch.Tensor:
        return (torch.randn(self.rows, self.HC * self.HS, generator=gen) * 0.5).to(torch.bfloat16)

    def run(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        from flliper.srt.layers import gdn_in_fused as gi
        from flliper.srt.layers import gdn_out_fused as go
        from flliper.srt.layers import hc_mix_fp8_fused as hm

        g = self.g
        mixed = hm.fused_hc_mix_fp8(x, self.wd, self.sd, self.wu, self.su, self.HC, self.HS)
        if mixed is None:
            raise RuntimeError("hc mix kernels decline")
        r = gi.gdn_in(mixed, self.win, self.sin, self.N1, self.ba, self.cfg_in)
        if r is None:
            raise RuntimeError("gdn_in declines")
        y1, y2, bo, ao = r
        core = y1[:, : self.N2].contiguous()
        o = go.gdn_out(core, y2, self.nw, 1e-6, True, self.wout, self.sout, self.cfg_out)
        if o is None:
            raise RuntimeError("gdn_out declines")
        nxt = g.formhp_fp8_gemv(o, self.wg, self.sg, torch.bfloat16, cfg=self.cfg_g, max_rows=g.GEMV_WIDE_MAX_ROWS)
        if nxt is None:
            raise RuntimeError("gemv declines")
        return [mixed, y1, y2, bo, ao, core, o, nxt], nxt


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16) if t.element_size() == 2 else t.contiguous().view(torch.uint8)


def run_selftest(dev: torch.device, *, replays: int = REPLAYS, rows_set=ROWS, seed: int = 20261029) -> Tuple[bool, str]:
    """(ok, why). Reference = plain eager launches; candidate = the same chain CAPTURED with the attribute, replayed on fresh inputs with the
    intermediates poisoned. Every output byte must match, no NaN / Inf anywhere."""
    from flliper.srt.layers.quantization import formhp_fp8_gemv as g

    if not g._sk_ready(dev):  # the one-launch split-K validates first (first eager call); without it the chain's kernels decline
        return False, "the one-launch split-K GEMV is not validated (the chain's kernels decline), PDL stays plain"
    total = 0
    per_rows = []
    for rows in rows_set:
        chain = _Chain(dev, rows, seed + rows)
        gen = torch.Generator(device="cpu").manual_seed(seed * 7 + rows)
        xs = [chain.input(gen).to(dev) for _ in range(min(replays, 24))]
        with forced(False):
            refs = []
            for x in xs:  # eager, plain: the reference bytes (also warms the kernels and allocates the split-K workspaces)
                _inter, out = chain.run(x)
                refs.append(out.clone())
            torch.cuda.synchronize()
        # eager with the attribute first (a failure here is not a capture problem)
        with forced(True):
            for x, ref in zip(xs[:4], refs[:4]):
                _inter, out = chain.run(x)
                torch.cuda.synchronize()
                if not tol_pair(ref, out)[0]:
                    return False, f"rows={rows}: the EAGER PDL launch differs from the plain one ({int((_bits(out) != _bits(ref)).sum())} of {ref.numel()} words)"
        static_x = xs[0].clone()
        stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        with forced(True):
            with torch.cuda.stream(stream):
                chain.run(static_x)  # warm on the side stream
            torch.cuda.synchronize()
            with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                inter, out_static = chain.run(static_x)
        n = 0
        for i in range(replays):
            k = i % len(xs)
            static_x.copy_(xs[k])
            for t in inter:  # POISON: an early read of a predecessor's output reads NaN here, deterministically
                if t.dtype.is_floating_point:
                    t.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            got = out_static
            if not bool(torch.isfinite(got.float()).all()):
                return False, f"rows={rows} replay {i}: non-finite output under PDL (poisoned intermediates)"
            if not tol_pair(refs[k], got)[0]:
                return False, (f"rows={rows} replay {i}: output differs from the plain launch "
                               f"({int((_bits(got) != _bits(refs[k])).sum())} of {refs[k].numel()} words)")
            n += 1
        total += n
        per_rows.append(rows)
        del graph
    return True, f"{total} captured replays within the tolerance of the plain launch (rows {','.join(str(r) for r in per_rows)}, poisoned intermediates, no NaN/Inf)"


def run_tile_selftest(dev: torch.device, key: tuple, *, replays: int = 48, seed: int = 20261030) -> Tuple[bool, str]:
    """(ok, why): False only for a NaN / bit difference. Anything that stops the test from running this tile (OutOfResources, a declining kernel,
    an error in the launch or the capture) raises ``TileIneligible`` -- the tile goes plain, the stage stays on."""
    try:
        return _run_tile_selftest(dev, key, replays=replays, seed=seed)
    except TileIneligible:
        raise
    except Exception as e:  # noqa: BLE001
        raise TileIneligible(f"{type(e).__name__}: {str(e)[:200]}") from e


def _run_tile_selftest(dev: torch.device, key: tuple, *, replays: int = 48, seed: int = 20261030) -> Tuple[bool, str]:
    """One tile under PDL: producer GEMV (writes the activation) -> the tile under test, as a captured graph with the attribute, replayed on fresh
    inputs with every intermediate poisoned, against the same chain eager and plain. Bitwise, no NaN/Inf. (ok, why)."""
    from flliper.srt.layers import gdn_in_fused as gi
    from flliper.srt.layers import gdn_out_fused as go
    from flliper.srt.layers.quantization import formhp_fp8_gemv as g

    kind, cfg, n, k, bm = key
    if kind in BF16_KINDS:
        return _run_tile_selftest_bf16(dev, key, replays=replays, seed=seed)
    rows = bm if bm <= 16 else (17 if bm == 32 else 33)  # a row count of the BLOCK_M class
    rows = min(rows, g.GEMV_WIDE_MAX_ROWS)
    if n * k > TILE_WEIGHT_BYTES_MAX:  # the lm_head: the hazard is the tile's, not the grid's width
        n = max(int(cfg[0]) * 8, TILE_WEIGHT_BYTES_MAX // k)
    gen = torch.Generator(device="cpu").manual_seed(seed + n + k)

    def q(nn: int, kk: int, scale: float):
        w = torch.randn(nn, kk, generator=gen) * scale
        sc = (w.abs().amax(1) / 448.0).clamp_min(1e-8)
        return (w / sc[:, None]).to(torch.float8_e4m3fn).to(dev), sc.float().to(dev)

    k0 = 256
    w1, s1 = q(k, k0, 0.05)
    wt, st = q(n, k, 0.02)
    nw = (torch.randn(128, generator=gen) * 0.1 + 1.0).to(torch.bfloat16).to(dev)
    ba = torch.randn(rows, 64, generator=gen).to(torch.bfloat16).to(dev)
    prod_cfg = (64, 128, 1, 4, 3)

    def chain(x0):
        x = g.formhp_fp8_gemv(x0, w1, s1, torch.bfloat16, cfg=prod_cfg, max_rows=g.GEMV_WIDE_MAX_ROWS)
        if x is None:
            raise RuntimeError("the producer GEMV declines")
        if kind == "gemv":
            y = g.formhp_fp8_gemv(x, wt, st, torch.bfloat16, cfg=cfg, max_rows=g.GEMV_WIDE_MAX_ROWS)
            outs = [y]
        elif kind == "gdn_in":
            r = gi.gdn_in(x, wt, st, max(1, n // 2), ba, cfg)
            outs = list(r) if r is not None else [None]
            y = outs[0]
        elif kind == "gdn_out":
            y = go.gdn_out(x, x, nw, 1e-6, True, wt, st, cfg)
            outs = [y]
        else:
            raise RuntimeError(f"unknown tile kind {kind}")
        if y is None or any(o is None for o in outs):
            raise RuntimeError(f"the {kind} kernel declines this tile")
        return [x] + outs, outs[-1]

    xs = [(torch.randn(rows, k0, generator=gen) * 0.5).to(torch.bfloat16).to(dev) for _ in range(6)]
    with forced(False):
        refs = []
        for x0 in xs:
            _i, out = chain(x0)
            refs.append(out.clone())
        torch.cuda.synchronize()
    static_x = xs[0].clone()
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with forced(True):
        with torch.cuda.stream(stream):
            chain(static_x)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            inter, out_static = chain(static_x)
    for i in range(replays):
        j = i % len(xs)
        static_x.copy_(xs[j])
        for t in inter:
            if t.dtype.is_floating_point:
                t.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        if not bool(torch.isfinite(out_static.float()).all()):
            return False, f"replay {i}: non-finite output under PDL (poisoned intermediates)"
        if not tol_pair(refs[j], out_static)[0]:
            return False, f"replay {i}: output differs from the plain launch ({int((_bits(out_static) != _bits(refs[j])).sum())} of {refs[j].numel()} words)"
    del graph
    return True, f"{replays} captured replays within the tolerance, poisoned"


# ----------------------------------------------------------------------------------------------------------------------
# formhp-bf16pdl-1104 (D3-2a, Paketplan v8 §4 D3): the BF16 family
#
# Why: on the BF16-dense NF host (since 30.10.) none of the four W8A16 kernels above runs -- the dense GEMVs are the BF16 GEMV of
# quantization/formhp_bf16_gemv.py and cuBLAS -- so ``launch_kwargs`` is never called, the chain self-test never runs, and every DENSECLOCK line of 230br
# (04.11.) says ``pdl=unvalidated``: no dense node of the verify graph carried the attribute. The BF16 GEMV now waits first (clobbering wait, weight
# prefetch ahead of it) and hints its dependents; this family grades it with its own chain and its own verdict.


def ensure_selftest_bf16(device: Any = None) -> Optional[bool]:
    """Grade the BF16 chain once per process (eager only). Returns the BF16 verdict (None = not graded: capturing, no card, no PDL, switch off)."""
    global _bf16_verdict, _bf16_why, _in_selftest
    if _bf16_verdict is not None:
        return _bf16_verdict
    if not bf16_switch_on() or not compiled_in() or _capturing():
        return _bf16_verdict
    with _lock:
        if _bf16_verdict is not None:
            return _bf16_verdict
        _in_selftest = True
        booked = 0.0
        try:
            dev = torch.device("cuda") if device is None else torch.device(device)
            # review SOLL: the self-test is not pinned to a pre-READY boot phase -- it runs at the FIRST eager
            # BF16 GEMV launch, which can fall into the serving phase with the planner live. Its card bytes (the chain's three bf16 weights
            # ~52.4 MiB, its inputs, split-K workspaces and the two graph pools) are therefore booked in the VRAM ledger for the duration of
            # the test and dropped again when it ends (corridor rule: every peak a booking).
            booked = _selftest_reserve_mib()
            _ledger_book("pdl bf16 selftest", booked)
            ok, why = run_selftest_bf16(dev)
        except GateBusy as e:
            # review SOLL: a busy capture gate is NOT a failed grade -- the foreign activity says nothing about
            # PDL correctness; the verdict stays ungraded and the next eager BF16 GEMV retries.
            logger.info("%s BF16 self-test NOT GRADED: the capture gate did not drain (%s) -- the next eager BF16 GEMV retries, "
                        "the graph keeps plain launches until then", TAG, str(e)[:160])
            return None
        except Exception as e:  # noqa: BLE001 -- the plain launch is always correct
            ok, why = False, f"self-test raised {type(e).__name__}: {e}"
        finally:
            _in_selftest = False
            if booked:
                _ledger_book("pdl bf16 selftest", 0.0)
        _bf16_verdict, _bf16_why = bool(ok), why
    (logger.info if ok else logger.error)(
        "%s BF16 %s: %s%s", TAG, "PASSED" if ok else "FAILED", why,
        "" if ok else f" -> OFF for the BF16 GEMV (it launches plain, as before; {ENV_BF16}=0 skips the test)",
    )
    if ok:
        logger.info("FORMHP-PDL-DENSE ARMED (BF16): the BF16 GEMV launches with the programmatic attribute, waits first and prefetches its first "
                    "weight tiles ahead of the wait; cuBLAS / hc read / GDN core nodes stay plain (full barriers)")
    try:
        from flliper.srt import feature_effect_lines as fel

        fel.bf16_pdl(bool(ok), _bf16_effect.get("plain_us"), _bf16_effect.get("pdl_us"), int(_bf16_effect.get("launches", 0)), why)
    except Exception:  # noqa: BLE001 -- an instrument never breaks the self-test
        pass
    return _bf16_verdict


class _ChainBf16:
    """A synthetic BF16 dense chain at ``rows`` rows, each hop the BF16 GEMV of the real kernel with a data dependency on the previous hop:
    x [rows, 2560] -> in_proj-like [rows, 4096] (split-K 2) -> out_proj-like [rows, 2560] (K 4096, single store) -> mixer-like [rows, 2560] (split-K 4).
    Rows <= 16 run the narrow tiles (BLOCK_M 16, formhp-bf16narrow-1104), wider rows the unified BLOCK_M 64 -- the two tile families the host serves."""

    HS, N1 = 2560, 4096

    def __init__(self, dev, rows: int, seed: int):
        from flliper.srt.layers.quantization import formhp_bf16_gemv as bg

        self.bg = bg
        self.rows = rows
        self.dev = dev
        gen = torch.Generator(device="cpu").manual_seed(seed)
        bm = 16 if rows <= 16 else 64
        self.w1 = (torch.randn(self.N1, self.HS, generator=gen) * 0.02).to(torch.bfloat16).to(dev)
        self.w2 = (torch.randn(self.HS, self.N1, generator=gen) * 0.02).to(torch.bfloat16).to(dev)
        self.w3 = (torch.randn(self.HS, self.HS, generator=gen) * 0.02).to(torch.bfloat16).to(dev)
        self.c1 = (bm, 32, 128, 2, 4, 4)
        self.c2 = (bm, 16, 128, 1, 4, 4)
        self.c3 = (bm, 64, 128, 4, 8 if bm == 64 else 4, 4)

    def input(self, gen) -> torch.Tensor:
        return (torch.randn(self.rows, self.HS, generator=gen) * 0.5).to(torch.bfloat16)

    def _hop(self, x: torch.Tensor, w: torch.Tensor, cfg) -> torch.Tensor:
        bg = self.bg
        out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device=x.device)
        bg.launch(x, w, out, cfg, bg._buffers(x.device, int(w.shape[0]), cfg, allocate=True))
        return out

    def run(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        y1 = self._hop(x, self.w1, self.c1)
        y2 = self._hop(y1, self.w2, self.c2)
        y3 = self._hop(y2, self.w3, self.c3)
        return [y1, y2, y3], y3


def _replay_us(graph, n: int) -> float:
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    graph.replay()
    torch.cuda.synchronize()
    s.record()
    for _ in range(n):
        graph.replay()
    e.record()
    torch.cuda.synchronize()
    return float(s.elapsed_time(e)) * 1000.0 / max(1, n)


@contextlib.contextmanager
def _gated_capture(what: str):
    """formhp-bf16pdl-1104 review SOLL: a self-test capture takes the CAPTURE_GATE as WRITER, as the CXXLOOP
    recorder does (formhp_round_record). Capgate finding 03.11.: a ``torch.cuda.synchronize`` / ``cudaHostRegister`` of a FOREIGN thread
    invalidates every capture in flight -- unguarded, the BF16 self-test failed by someone else's sync and switched BF16 PDL off for the
    process, quietly and unfalsifiably. A :class:`GateBusy` (the readers in flight did not drain) propagates: the caller leaves the verdict
    ungraded, the next eager BF16 GEMV retries."""
    if not gate_on():
        yield
        return
    try:
        from flliper.srt.formhp_capture_gate import install_foreign_guard

        install_foreign_guard()
    except Exception:  # noqa: BLE001 -- the guard wraps CUDA entry points; without a card there is nothing to wrap
        pass
    CAPTURE_GATE.acquire_writer()
    try:
        yield
    finally:
        CAPTURE_GATE.release_writer()


def _selftest_reserve_mib() -> float:
    """Card bytes the BF16 self-test takes: one chain's three bf16 weights (``_ChainBf16``: 2560x4096 + 4096x2560 + 2560x2560 = 52.4 MiB),
    the replay inputs and one set of intermediates at the widest row count, x1.5 for the two graph pools, the split-K workspaces and the
    allocator's rounding. The review measured the weights at ~52.4 MiB; the booking covers the whole test, not one phase."""
    hs, n1 = _ChainBf16.HS, _ChainBf16.N1
    weights = 2.0 * (n1 * hs + hs * n1 + hs * hs)
    rows_max = max(ROWS)
    io = 24 * rows_max * hs * 2.0 + 3 * rows_max * max(hs, n1) * 2.0
    return round((weights + io) / (1 << 20) * 1.5)


def _ledger_book(name: str, mib: float) -> None:
    """Book/drop the self-test's scope in the VRAM ledger (no-op without an armed ledger; never breaks the self-test)."""
    try:
        from flliper.srt import formhp_vram_ledger as _vl

        _vl.hold(name, mib)
    except Exception:  # noqa: BLE001 -- an instrument of the plan
        pass


def run_selftest_bf16(dev: torch.device, *, replays: int = REPLAYS, rows_set=ROWS, seed: int = 20261104, time_replays: int = 50) -> Tuple[bool, str]:
    """(ok, why) of the BF16 chain -- the W8A16 chain's protocol: reference = plain eager launches; candidate = the chain CAPTURED with the attribute,
    replayed on fresh inputs with the intermediates poisoned (NaN). Every output byte equal, no NaN / Inf. Afterwards (verdict unaffected) the chain at
    8 rows is captured plain and with the attribute and both graphs are timed: the FEATURE-EFFECT ``bf16-pdl`` numbers."""
    total = 0
    per_rows = []
    _bf16_effect.clear()
    for rows in rows_set:
        chain = _ChainBf16(dev, rows, seed + rows)
        gen = torch.Generator(device="cpu").manual_seed(seed * 7 + rows)
        xs = [chain.input(gen).to(dev) for _ in range(min(replays, 24))]
        with forced(False):
            refs = []
            for x in xs:
                _inter, out = chain.run(x)
                refs.append(out.clone())
            torch.cuda.synchronize()
        with forced(True):
            for x, ref in zip(xs[:4], refs[:4]):
                _inter, out = chain.run(x)
                torch.cuda.synchronize()
                if not tol_pair(ref, out)[0]:
                    return False, f"rows={rows}: the EAGER PDL launch differs from the plain one ({int((_bits(out) != _bits(ref)).sum())} of {ref.numel()} words)"
        static_x = xs[0].clone()
        stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        with forced(True):
            with torch.cuda.stream(stream):
                chain.run(static_x)  # warm on the side stream (its split-K workspaces are keyed by stream)
            torch.cuda.synchronize()
            with _gated_capture("bf16 chain"), torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                inter, out_static = chain.run(static_x)
        n = 0
        for i in range(replays):
            k = i % len(xs)
            static_x.copy_(xs[k])
            for t in inter:
                t.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            if not bool(torch.isfinite(out_static.float()).all()):
                return False, f"rows={rows} replay {i}: non-finite output under PDL (poisoned intermediates)"
            if not tol_pair(refs[k], out_static)[0]:
                return False, (f"rows={rows} replay {i}: output differs from the plain launch "
                               f"({int((_bits(out_static) != _bits(refs[k])).sum())} of {refs[k].numel()} words)")
            n += 1
        total += n
        per_rows.append(rows)
        if rows == 8 and time_replays > 0:
            try:
                gp = torch.cuda.CUDAGraph()
                with forced(False):
                    with _gated_capture("bf16 timing"), torch.cuda.graph(gp, stream=stream, capture_error_mode="thread_local"):
                        chain.run(static_x)
                _bf16_effect.update(plain_us=_replay_us(gp, time_replays), pdl_us=_replay_us(graph, time_replays), launches=3.0)
                del gp
            except Exception as e:  # noqa: BLE001 -- the timing is an instrument, never the verdict
                from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

                note_poison("formhp_pdl BF16 timing", e)
                logger.info("%s BF16 chain timing skipped (%s: %s)", TAG, type(e).__name__, str(e)[:120])
        del graph
    eff = (f"; chain at 8 rows {_bf16_effect['pdl_us']:.1f} us with the attribute vs {_bf16_effect['plain_us']:.1f} us plain (3 GEMVs)"
           if "pdl_us" in _bf16_effect else "")
    return True, (f"{total} captured replays within the tolerance of the plain launch (rows {','.join(str(r) for r in per_rows)}, poisoned intermediates, "
                  f"no NaN/Inf){eff}")


def _run_tile_selftest_bf16(dev: torch.device, key: tuple, *, replays: int = 48, seed: int = 20261104) -> Tuple[bool, str]:
    """One BF16 GEMV tile under PDL: a producer BF16 GEMV writes the activation, the tile under test reads it; captured with the attribute, poisoned,
    bitwise against the same pair eager and plain. (ok, why); anything that stops the run raises (-> ``TileIneligible`` in the caller)."""
    from flliper.srt.layers.quantization import formhp_bf16_gemv as bg

    kind, cfg, n, k, bm_class = key
    cfg = tuple(int(v) for v in cfg)
    rows = min(int(cfg[0]), {16: 8, 32: 24, 64: 48}.get(int(bm_class), 8))
    if n * k * 2 > TILE_WEIGHT_BYTES_MAX:  # the hazard is the tile's, not the grid's width
        n = max(int(cfg[1]) * 8, TILE_WEIGHT_BYTES_MAX // (2 * k))
    gen = torch.Generator(device="cpu").manual_seed(seed + n + k)
    k0 = 256
    w1 = (torch.randn(k, k0, generator=gen) * 0.05).to(torch.bfloat16).to(dev)
    wt = (torch.randn(n, k, generator=gen) * 0.02).to(torch.bfloat16).to(dev)
    prod_cfg = (int(cfg[0]), 32, 128, 1, 4, 4)

    def hop(x, w, c):
        out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device=x.device)
        bg.launch(x, w, out, c, bg._buffers(x.device, int(w.shape[0]), c, allocate=True))
        return out

    def chain(x0):
        x = hop(x0, w1, prod_cfg)
        y = hop(x, wt, cfg)
        return [x, y], y

    xs = [(torch.randn(rows, k0, generator=gen) * 0.5).to(torch.bfloat16).to(dev) for _ in range(6)]
    with forced(False):
        refs = []
        for x0 in xs:
            _i, out = chain(x0)
            refs.append(out.clone())
        torch.cuda.synchronize()
    static_x = xs[0].clone()
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with forced(True):
        with torch.cuda.stream(stream):
            chain(static_x)
        torch.cuda.synchronize()
        with _gated_capture("bf16 tile"), torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            inter, out_static = chain(static_x)
    for i in range(replays):
        j = i % len(xs)
        static_x.copy_(xs[j])
        for t in inter:
            t.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        if not bool(torch.isfinite(out_static.float()).all()):
            return False, f"replay {i}: non-finite output under PDL (poisoned intermediates)"
        if not tol_pair(refs[j], out_static)[0]:
            return False, f"replay {i}: output differs from the plain launch ({int((_bits(out_static) != _bits(refs[j])).sum())} of {refs[j].numel()} words)"
    del graph
    return True, f"{replays} captured replays within the tolerance, poisoned"
