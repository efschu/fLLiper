# SPDX-License-Identifier: Apache-2.0
"""Form B expert precision per card and phase (formhp-exprec-1029).

The decision 29.10.
Clarification 29.10.: the zero-copy share a card computes from the host arena (ZC) follows the SAME switch as that card's
experts; the CPU stage itself stays W4A16 and is not part of this switch.
DEFAULTS, the decision 29.10. (supersedes the defaults): decode W4A16 on the 5090 AND the 3080; prefill 5090 W4A4,
3080 W4A16 until the bench shows a gain for W4A8; ZC follows card and phase. Every variant stays switchable; decode W4A4/W4A8 are
benched only as a control (are they unexpectedly much faster).
DEFAULTS, the rule 29./30.10. (supersedes the prefill default; branch
desk/formhp-prefill-w4a16-1030): precision as in the original checkpoint -- the routed experts compute W4A16 in decode AND prefill on
every card, every path (resident arena, cold ring, ZC). W4A4 / W4A8 are only MEASURED (bench), never the serving default; a
deviation downwards only with the decision. Before this branch the 5090 prefill default w4a4 still put the PFFP4 cold
ring (formhp_pffp4, FP4 tensor cores, NVFP4 activations) in force in serving (formb208: ``FORMHP-PFFP4 ... path=fused``).
FLLIPER_FORMHP_EXP_PREFILL_5090=w4a4 is now the explicit measurement switch of that cold ring.

THE SWITCHES (environ.py; values w4a4 | w4a8 | w4a16, read once per call decision, the same in every process):

    FLLIPER_FORMHP_EXP_DECODE_5090   default w4a16     FLLIPER_FORMHP_EXP_PREFILL_5090   default w4a16 (w4a4 = measurement only)
    FLLIPER_FORMHP_EXP_DECODE_3080   default w4a16     FLLIPER_FORMHP_EXP_PREFILL_3080   default w4a16
    FLLIPER_FORMHP_EXPREC            default 1 -- Notaus: 0 = every card w4a16 on Marlin, ZC on the CPU tier's arithmetic, PFFP4
                                     off (the line before this branch)
    FLLIPER_FORMHP_EXP_W4A16_KERNEL  marlin (default) | exprec -- the kernel of w4a16: Marlin, or this module's chain with bf16
                                     activations (same arithmetic class; the bench separates the chain/launch effect from int8)
    FLLIPER_FORMHP_EXPREC_PF_FP4     default 0 (formhp-pffp4decode-1030; was 1) -- 5090 prefill w4a4 of the RESIDENT experts on the
                                     FP4 tensor cores (PFFP4 engine over a per-wave ggml scratch converted from the Marlin arena);
                                     0 = the int8 chain (same quantiser, the int8 tensor cores; measured faster at every size)
    FLLIPER_FORMHP_EXP_PREFILL_5090_ARENA  w4a16 (default since formhp-prec12-1030)
                                     | follow (= EXP_PREFILL_5090) | w4a4 |
                                     w4a8 (old int8 chain) | w4a4_cutlass | w4a8_marlin (measurement kernels, formhp_exp_measure) --
                                     the 5090's Marlin-arena calls in prefill only; the PFFP4 cold ring keeps EXP_PREFILL_5090
    FLLIPER_FORMHP_EXP_PREFILL_3080_ARENA  "" = follow EXP_PREFILL_3080 (default w4a16) | the same values; w4a4_cutlass refused
    FLLIPER_FORMHP_EXPREC_PF_WAVE    default 32 -- experts per ggml scratch wave of that path (32 x 2.64 MiB, booked)
    FLLIPER_FORMHP_EXPREC_ON_FAIL    abort (default) | w4a16 -- a failed boot self-test stops the boot by name, or (w4a16) runs that
                                     card + phase on Marlin, named by an ERROR line; never a silent bit switch. Where there is
                                     nothing to judge (no library here, none for this card, weights it is not made for) the card +
                                     phase runs Marlin under either value, and one line says why (selftest=NOT APPLICABLE)

WHICH CARD: the compute capability of the tensor's device (12.x = RTX 5090, 8.6 = RTX 3080), never the NVML index. WHICH PHASE:
the phase the model forward published (formhp_phase, host), a scope set by the caller (peer windows, peer graph capture), else the
row count (more than DECODE_MAX_ROWS rows = prefill).

WHAT RUNS (per tier call of one layer, the contract of ``formhp_marlin_grouped.marlin_masked_moe``; every path that computes
experts on a card goes through it: host tier in the verify graph, peer graph, eager peer windows, host and peer prefill, the
cold-stream apply on both card types):

    | card | phase   | w4a16                   | w4a8                              | w4a4                                    |
    | 5090 | decode  | Marlin (vorhanden)      | exprec int8-TC, Q8 per 32 (neu)   | exprec int8-TC, NVFP4 act (neu)         |
    | 5090 | prefill | Marlin (vorhanden)      | exprec int8-TC (neu)              | resident: PFFP4 FP4-TC over ggml scratch |
    |      |         |                         |                                   | (uebernommen); cold ring: PFFP4 (vorh.) |
    | 3080 | decode  | Marlin (vorhanden)      | exprec int8-TC (neu)              | exprec int8-TC (neu)                    |
    | 3080 | prefill | Marlin (vorhanden)      | exprec int8-TC (neu)              | exprec int8-TC (neu)                    |
    | ZC   | decode  | zc a16 (cpuw4a16)       | zc Q8_0 (vorhanden)               | zc a16 over NVFP4-rounded act (neu)     |

The exprec chain (formhp_csrc/formhp_exprec_kernels.cu, arithmetic formhp_exprec_math.cuh) reads the Marlin arena in place --
nothing is converted, copied or re-laid out, swaps and placement are untouched. It runs in the captured verify / peer graphs
(static grids, no host sync). A host build (formhp_exprec_sim.cpp) is the CPU reference, lane for lane.

Fremdprojekte (Pflicht-Tabelle, Kurzform; the report has the full one): Basalt (jesdga95/basalt, MIT) -- vec_dot_nvfp4_q8_1 /
get_int_from_table_16 arithmetic of w4a8, quantize_kernel of w4a4, moe_fp4.cu via PFFP4 for the 5090 prefill; Marlin layout facts
(IST-DASLab / vLLM, Apache-2.0) via nvfp4_marlin_inplace; flashinfer cutlass_fused_moe (WP16) examined, not used here (static per-layer
activation scale, a different w4a4 than PFFP4's) -- since formhp-prec12-1030 it is the w4a4_cutlass MEASUREMENT kernel of the arena
switch (formhp_exp_measure), next to the vendored vLLM Marlin W4A8 (H88-A/B, w4a8_marlin); the pdflip nvfp4_w4a8_sm86 kernel examined
and NOT used.
"""

from __future__ import annotations

import contextlib
import contextvars
import ctypes
import dataclasses
import fcntl
import hashlib
import logging
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import sys

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-EXPREC"
W4A4, W4A8, W4A16 = "w4a4", "w4a8", "w4a16"
ARITHS = (W4A4, W4A8, W4A16)
MODE = {W4A4: 0, W4A8: 1, W4A16: 2}
CARD_5090, CARD_3080 = "5090", "3080"
CARDS = (CARD_5090, CARD_3080)
DECODE, PREFILL = "decode", "prefill"
PHASES = (DECODE, PREFILL)

ENV = {
    (CARD_5090, DECODE): "FLLIPER_FORMHP_EXP_DECODE_5090",
    (CARD_3080, DECODE): "FLLIPER_FORMHP_EXP_DECODE_3080",
    (CARD_5090, PREFILL): "FLLIPER_FORMHP_EXP_PREFILL_5090",
    (CARD_3080, PREFILL): "FLLIPER_FORMHP_EXP_PREFILL_3080",
}
DEFAULTS = {
    (CARD_5090, DECODE): W4A16,
    (CARD_3080, DECODE): W4A16,
    # desk/formhp-prefill-w4a16-1030 (experts W4A16 in decode AND prefill; W4A4 / W4A8 only measured): was
    # W4A4, which kept the PFFP4 cold ring (NVFP4 activations) in force in serving although the arena default is W4A16
    (CARD_5090, PREFILL): W4A16,
    (CARD_3080, PREFILL): W4A16,
}
MASTER_ENV = "FLLIPER_FORMHP_EXPREC"
W16_KERNEL_ENV = "FLLIPER_FORMHP_EXP_W4A16_KERNEL"
PF_FP4_ENV = "FLLIPER_FORMHP_EXPREC_PF_FP4"
ARENA_5090_PREFILL_ENV = "FLLIPER_FORMHP_EXP_PREFILL_5090_ARENA"
ARENA_3080_PREFILL_ENV = "FLLIPER_FORMHP_EXP_PREFILL_3080_ARENA"
#: formhp-prec12-1030: the arena switch per card and what an unset / empty value means (5090: Marlin W4A16;
#: 3080: follow its FLLIPER_FORMHP_EXP_PREFILL_3080, default w4a16 -- so no card runs W4A4 / W4A8 resident without a switch)
ARENA_ENV = {CARD_5090: ARENA_5090_PREFILL_ENV, CARD_3080: ARENA_3080_PREFILL_ENV}
ARENA_DEFAULT = {CARD_5090: "w4a16", CARD_3080: "follow"}
#: kernels of the measurement switch (formhp_exp_measure): self-test bound against Marlin W4A16 (w4a4: the activation rounding, as
#: MARLIN_REL_RMS_MAX[w4a4]; w4a8_marlin: int8 activations PLUS the NVFP4 -> int4-g32 weight requantisation)
MEASURE_KERNELS = ("cutlass", "marlin_w4a8")
MEASURE_REL_RMS_MAX = {"cutlass": 0.35, "marlin_w4a8": 0.35}
PF_WAVE_ENV = "FLLIPER_FORMHP_EXPREC_PF_WAVE"
ON_FAIL_ENV = "FLLIPER_FORMHP_EXPREC_ON_FAIL"
#: the row rule when nobody published the phase: a decode / verify window has at most 6 seqs x 8 draft rows
DECODE_MAX_ROWS = 64
#: experts of one ggml scratch wave of the 5090 resident prefill (PFFP4 path), default
DEFAULT_PF_WAVE = 32
#: below this many rows a 5090 prefill call takes the int8 chain (same w4a4 rounding) instead of converting the whole tier for PFFP4
PF_FP4_MIN_ROWS = 512
#: bytes of one expert-layer in the ggml layout: gate/up 1280 x 40 x 36 + down 2560 x 10 x 36 (+ the 16-byte tail row)
GGML_EXPERT_BYTES = 1280 * 40 * 36 + 2560 * 10 * 36
#: the decode windows the graphs capture (bs6 x 8 draft rows)
GRAPH_MAX_ROWS = 48
#: self-test bounds. Against the float64 reference on the SAME rounded activations: fp32 / bf16 rounding plus rare requantisation
#: flips of h (CPU geometry check: 1.6e-3). Against Marlin W4A16: the activation rounding itself (PFFP4's measured W4A4 vs W4A16
#: window rel_rms 0.075-0.16, its bound 0.3); w4a8 (Q8 per 32) about a tenth of that; the bf16 chain only the h-rounding order.
REF_REL_RMS_MAX = 1e-2
MARLIN_REL_RMS_MAX = {W4A4: 0.35, W4A8: 0.08, W4A16: 0.02}
SIM_BIT_EQUAL_MIN = 0.999
SIM_A16_REL_RMS_MAX = 2e-3

_HERE = os.path.dirname(os.path.abspath(__file__))
CSRC_DIR = os.path.join(_HERE, "formhp_csrc")
SOURCES = tuple(os.path.join(CSRC_DIR, n) for n in ("formhp_exprec_kernels.cu", "formhp_exprec_math.cuh", "formhp_exprec_args.h",
                                                     "Makefile"))
SIM_SOURCES = tuple(os.path.join(CSRC_DIR, n) for n in ("formhp_exprec_sim.cpp", "formhp_exprec_math.cuh", "formhp_exprec_args.h",
                                                         "Makefile"))
EMAX = 2048
ABI_VERSION = 1

RUN_ERRORS = {-1: "geometry / mode / stage", -2: "nt not 1/2/4", -3: "E outside 1..2048", -4: "workspace too small",
              -5: "null pointer", -6: "grid bound (tiles > 65535)"}


class ExprecUnavailable(RuntimeError):
    """The chain cannot run here (no nvcc / make, a card it was not built for, ABI drift, a refused call): named."""


class ExprecNoLibrary(ExprecUnavailable):
    """The chain's library is not there: nothing on this machine builds it (``broken`` False), or it does not build or is another version than this module (``broken`` True)."""

    def __init__(self, why: str, broken: bool = False):
        super().__init__(why)
        self.broken = broken


class ExprecSelftestFailed(RuntimeError):
    """A card's boot self-test failed and FLLIPER_FORMHP_EXPREC_ON_FAIL=abort (the default): the boot stops by name."""


# =====================================================================================================================
# switches
# =====================================================================================================================
def _env_get(name: str, default: Any) -> Any:
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- no registry entry (unit context): the raw environment
        v = os.environ.get(name)
        if v is None:
            return default
        if isinstance(default, bool):
            return v.strip().lower() not in ("0", "false", "no", "off", "")
        if isinstance(default, int):
            return int(v)
        return v


def parse_arith(value: Any, name: str) -> str:
    v = str(value or "").strip().lower().replace("-", "").replace("_", "")
    if v in ARITHS:
        return v
    raise ValueError(f"{name}={value!r}: expert precision must be one of {', '.join(ARITHS)}")


def master_on() -> bool:
    return bool(_env_get(MASTER_ENV, True))


def configured(card: str, phase: str) -> str:
    """The arithmetic the switches give ``card`` in ``phase`` (Notaus off -> w4a16)."""
    if (card, phase) not in ENV:
        raise ValueError(f"unknown card/phase {card!r}/{phase!r}")
    if not master_on():
        return W4A16
    name = ENV[(card, phase)]
    raw = _env_get(name, "")
    return parse_arith(raw, name) if str(raw or "").strip() else DEFAULTS[(card, phase)]


def w16_kernel() -> str:
    v = str(_env_get(W16_KERNEL_ENV, "") or "marlin").strip().lower()
    if v not in ("marlin", "exprec"):
        raise ValueError(f"{W16_KERNEL_ENV}={v!r}: marlin or exprec")
    return v


def on_fail_policy() -> str:
    v = str(_env_get(ON_FAIL_ENV, "") or "abort").strip().lower()
    if v not in ("abort", "w4a16"):
        raise ValueError(f"{ON_FAIL_ENV}={v!r}: abort or w4a16")
    return v


def pf_fp4_on() -> bool:
    """formhp-pffp4decode-1030: default OFF -- PFFP4 over the resident arena is slower than the int8 chain at every prefill size
    (bench 29.10. 8192 rows 9486 vs 6945 us; formb202pd host_tier 556 ms / 16k chunk); the cold ring keeps PFFP4."""
    return bool(_env_get(PF_FP4_ENV, False))


def arena_raw(card: str) -> str:
    """formhp-prec12-1030: the arena switch's value for ``card`` with the card default for unset / empty."""
    raw = str(_env_get(ARENA_ENV[card], "") or "").strip()
    return raw if raw else ARENA_DEFAULT[card]


def arena_prefill(card: str) -> Optional[Tuple[str, Optional[str]]]:
    """formhp-prec12-1030: (arith, kernel) of ``card``'s Marlin-arena calls in prefill, or None = follow
    FLLIPER_FORMHP_EXP_PREFILL_<card> (kernel None = Marlin / the w4a16 kernel switch, "exprec" = the int8 chain, "cutlass" /
    "marlin_w4a8" = the measurement kernels). Notaus off -> None (configured() then gives w4a16). Unknown value = ValueError."""
    if not master_on():
        return None
    from flliper.srt.layers.moe import formhp_exp_measure as _m

    return _m.parse_arena(arena_raw(card), card, ARENA_ENV[card])


def effective_prefill(card: str) -> Tuple[str, Optional[str]]:
    """(arith, kernel) the arena calls of ``card`` in prefill get: the arena switch, else the card's prefill switch."""
    ar = arena_prefill(card)
    if ar is not None:
        return ar
    arith = configured(card, PREFILL)
    return arith, (None if arith == W4A16 else "exprec")


def arena_prefill_5090() -> str:
    """Label of the 5090 arena switch for the boot line ('' with the Notaus off)."""
    return arena_raw(CARD_5090).lower() if master_on() else ""


def pf_wave() -> int:
    return max(1, int(_env_get(PF_WAVE_ENV, DEFAULT_PF_WAVE) or DEFAULT_PF_WAVE))


def card_of_capability(cap: Tuple[int, int]) -> Optional[str]:
    if int(cap[0]) == 12:
        return CARD_5090
    if (int(cap[0]), int(cap[1])) == (8, 6):
        return CARD_3080
    return None


def card_of(device: Any) -> Optional[str]:
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return card_of_capability(torch.cuda.get_device_capability(idx))


def summary_line() -> str:
    """The resolved switches, for the boot log."""
    parts = [f"{c}.{p}={configured(c, p)}" for c in CARDS for p in PHASES]
    return (f"{MARK} switches master={'on' if master_on() else 'OFF'} " + " ".join(parts) +
            f" w4a16_kernel={w16_kernel()} pf_fp4={'on' if pf_fp4_on() else 'off'} pf_wave={pf_wave()} on_fail={on_fail_policy()}"
            f" 5090.prefill.arena={arena_prefill_5090() or 'off'} 3080.prefill.arena={arena_raw(CARD_3080).lower() if master_on() else 'off'}"
            f" 5090.prefill.cold_ring={cold_ring_configured()}")


def cold_ring_configured() -> str:
    """desk/formhp-prefill-w4a16-1030: what the switches give the 5090's cold ring (``pf_fp4`` above is the RESIDENT-arena PFFP4
    switch FLLIPER_FORMHP_EXPREC_PF_FP4, not this one): ``w4a4/pffp4`` under FLLIPER_FORMHP_EXP_PREFILL_5090=w4a4 with
    FLLIPER_FORMHP_PFFP4 on (subject to its boot self-test), else ``<arena arith>/convert`` (the converted waves take the arena's
    tier call). What really runs is the FORMHP-PRECISION line's ``cold_ring``."""
    if configured(CARD_5090, PREFILL) == W4A4 and bool(_env_get("FLLIPER_FORMHP_PFFP4", True)):
        return "w4a4/pffp4"
    return f"{effective_prefill(CARD_5090)[0]}/convert"


# =====================================================================================================================
# phase
# =====================================================================================================================
_scope: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("formhp_exprec_phase", default=None)
_forced: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("formhp_exprec_forced", default=None)


@contextlib.contextmanager
def phase_scope(phase: Optional[str]):
    """The caller states the phase of the tier calls below (peer windows, peer graph capture). None = no statement."""
    if phase is not None and phase not in PHASES:
        raise ValueError(f"phase {phase!r}")
    tok = _scope.set(phase)
    try:
        yield
    finally:
        _scope.reset(tok)


@contextlib.contextmanager
def force(arith: Optional[str]):
    """References and A/B comparisons: the tier calls below run ``arith`` regardless of the switches (w4a16 = Marlin)."""
    if arith is not None and arith not in ARITHS:
        raise ValueError(f"arith {arith!r}")
    tok = _forced.set(arith)
    try:
        yield
    finally:
        _forced.reset(tok)


def set_window_phase(prefill: bool) -> None:
    """A peer serve thread states the phase of the window it is about to compute (no reset: the next window sets it again)."""
    _scope.set(PREFILL if prefill else DECODE)


def published_phase() -> Optional[str]:
    try:
        from flliper.srt.layers.moe import formhp_phase as _ph

        return _ph._phase.get()
    except Exception:  # noqa: BLE001
        return None


def phase_for(rows: int) -> str:
    p = _scope.get()
    if p is not None:
        return p
    p = published_phase()
    if p is not None:
        return p
    return PREFILL if int(rows) > DECODE_MAX_ROWS else DECODE


# =====================================================================================================================
# decision
# =====================================================================================================================
@dataclasses.dataclass(frozen=True)
class Decision:
    card: str
    phase: str
    arith: str
    kernel: str   # "exprec" | "pffp4"


_FAILED: Dict[Tuple[int, str], str] = {}
_FAILED_SAID: set = set()
#: formhp-int8g32-1030: what ``attach_card`` put in force per device index -> {phase: (arith, kernel)} (after the self-tests;
#: a FAILED phase under ON_FAIL=w4a16 reads w4a16/marlin). Read by the FORMHP-PRECISION line (formhp_precision).
_IN_FORCE: Dict[int, Dict[str, Tuple[str, str]]] = {}


def in_force(device: Any = None) -> Optional[Dict[str, Tuple[str, str]]]:
    """{phase: (arith, kernel)} ``attach_card`` resolved for ``device`` (current device when None); None = not attached."""
    try:
        idx = _dev_index(torch.device(device)) if device is not None else torch.cuda.current_device()
    except Exception:  # noqa: BLE001 -- no CUDA: nothing attached
        return None
    got = _IN_FORCE.get(int(idx))
    return dict(got) if got is not None else None
_LOCK = threading.Lock()


def _dev_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def decide(hidden_states: torch.Tensor) -> Optional[Decision]:
    """None = Marlin W4A16 (the unchanged call). Pure apart from reading the switches and the card."""
    dev = hidden_states.device
    if dev.type != "cuda":
        return None
    from flliper.srt import formhp_expert_format as _ef

    if not _ef.current().exprec_chains:
        return None  # formhp-expfmt-1030: the chains decode E2M1 codes; another expert format runs its Marlin W4A16
    forced = _forced.get()
    card = card_of(dev)
    phase = phase_for(int(hidden_states.shape[0]))
    if forced is not None:
        arith = forced
        if arith == W4A16:
            return None
    else:
        if card is None:
            return None
        arith = configured(card, phase)
        akern: Optional[str] = None
        if phase == PREFILL:
            # formhp-pffp4decode-1030 / formhp-prec12-1030: the arena calls have their own switch per card (default 5090 w4a16)
            ar = arena_prefill(card)
            if ar is not None:
                arith, akern = ar
        if arith == W4A16 and w16_kernel() == "marlin":
            return None
        why = _FAILED.get((_dev_index(dev), phase))
        if why is not None:
            key = (_dev_index(dev), phase)
            if key not in _FAILED_SAID:   # once per card + phase (the boot line carries the failure; the graphs bake the choice)
                _FAILED_SAID.add(key)
                logger.error("%s card=%s phase=%s wants %s but its boot self-test FAILED (%s) -> Marlin w4a16 for every call "
                             "of this card + phase (FLLIPER_FORMHP_EXPREC_ON_FAIL=w4a16)", MARK, card, phase, arith, why)
            return None
        if akern in MEASURE_KERNELS:
            if _capturing():   # the wave plan needs the call's expert set on the host: a captured call stays Marlin, named once
                _say_once((dev, "measure-capture"), "%s card=%s phase=%s arena kernel %s is not graph-capturable -> Marlin w4a16 "
                          "for captured calls (formhp-prec12-1030)", MARK, card, phase, akern)
                return None
            return Decision(card, phase, arith, akern)
    if card is None:
        card = "?"
    kernel = "exprec"
    if (card == CARD_5090 and phase == PREFILL and arith == W4A4 and pf_fp4_on() and forced is None
            and int(hidden_states.shape[0]) >= PF_FP4_MIN_ROWS and not _capturing() and _pffp4_engine(dev) is not None):
        kernel = "pffp4"
    return Decision(card, phase, arith, kernel)


# =====================================================================================================================
# the library
# =====================================================================================================================
class ExprecArgs(ctypes.Structure):
    """Mirror of ``struct FormhpExprecArgs`` (formhp_exprec_args.h; checked through formhp_exprec_abi)."""

    _fields_ = [
        ("x", ctypes.c_void_p), ("slots", ctypes.c_void_p), ("w", ctypes.c_void_p),
        ("w13", ctypes.c_void_p), ("s13", ctypes.c_void_p), ("gs13", ctypes.c_void_p),
        ("w2", ctypes.c_void_p), ("s2", ctypes.c_void_p), ("gs2", ctypes.c_void_p),
        ("add", ctypes.c_void_p), ("out", ctypes.c_void_p), ("ws", ctypes.c_void_p),
        ("ws_bytes", ctypes.c_int64), ("ld_x", ctypes.c_int64), ("ld_add", ctypes.c_int64), ("ld_out", ctypes.c_int64),
        ("T", ctypes.c_int32), ("k", ctypes.c_int32), ("E", ctypes.c_int32), ("H", ctypes.c_int32), ("I", ctypes.c_int32),
        ("mode", ctypes.c_int32), ("nt", ctypes.c_int32), ("x_f32", ctypes.c_int32), ("add_f32", ctypes.c_int32),
        ("out_f32", ctypes.c_int32), ("out_scale", ctypes.c_float), ("stage", ctypes.c_int32),
    ]


def _cache_dir() -> str:
    d = os.environ.get("FLLIPER_FORMHP_EXPREC_LIB_DIR") or os.path.join(tempfile.gettempdir(), "flliper_formhp_exprec_lib")
    os.makedirs(d, exist_ok=True)
    return d


def _tag(paths: Sequence[str]) -> str:
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def _make(target_var: str, out_name: str, sources: Sequence[str], need_nvcc: bool, force: bool = False) -> str:
    out_dir = _cache_dir()
    so = os.path.join(out_dir, f"{out_name}_{_tag(sources)}.so")
    if os.path.exists(so) and not force:
        return so
    with open(os.path.join(out_dir, ".build.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if os.path.exists(so) and not force:
            return so
        if shutil.which("make") is None:
            raise ExprecNoLibrary(f"make not found ({out_name} is built at first use)")
        cmd = ["make", "-C", CSRC_DIR]
        if need_nvcc:
            nvcc = os.environ.get("NVCC") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc")
                                              else shutil.which("nvcc"))
            if nvcc is None:
                raise ExprecNoLibrary(f"nvcc not found ({out_name} is built at first use)")
            cmd.append(f"NVCC={nvcc}")
        tmp = f"{so}.{os.getpid()}.tmp"
        cmd += [f"{target_var}={tmp}", tmp]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise ExprecNoLibrary(f"build failed ({' '.join(cmd)}): {(r.stdout + r.stderr)[-1500:]}", broken=True)
        os.replace(tmp, so)
    return so


def build_library(force: bool = False) -> str:
    """``libformhp_exprec.so`` (nvcc sm_86 + sm_120, -Werror) through the Makefile, once per source hash, on a file lock."""
    return _make("EXPREC_SO", "libformhp_exprec", SOURCES, True, force)


def build_sim(force: bool = False) -> str:
    return _make("EXPREC_SIM_SO", "libformhp_exprec_sim", SIM_SOURCES, False, force)


_LIB: Optional[ctypes.CDLL] = None
_SIM: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()


def lib() -> ctypes.CDLL:
    global _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        L = ctypes.CDLL(build_library())
        u64, i64, ci, vp = ctypes.c_uint64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p
        L.formhp_exprec_abi.argtypes = [ctypes.POINTER(u64), ci]
        L.formhp_exprec_abi.restype = ci
        buf = (u64 * 8)()
        L.formhp_exprec_abi(buf, 8)
        want = (ctypes.sizeof(ExprecArgs), ExprecArgs.ws.offset, ExprecArgs.T.offset, ExprecArgs.mode.offset,
                ExprecArgs.stage.offset, EMAX, 4, ABI_VERSION)
        if tuple(buf) != want:
            raise ExprecNoLibrary(f"ABI drift: library {tuple(buf)} python {want}", broken=True)
        L.formhp_exprec_device_supported.argtypes = [ci]
        L.formhp_exprec_device_supported.restype = ci
        L.formhp_exprec_ws_bytes.argtypes = [i64, ci, ci, ci, ci, ci, ci]
        L.formhp_exprec_ws_bytes.restype = ctypes.c_size_t
        L.formhp_exprec_run.argtypes = [ctypes.POINTER(ExprecArgs), vp]
        L.formhp_exprec_run.restype = ci
        _LIB = L
        return L


def sim_lib() -> ctypes.CDLL:
    global _SIM
    with _LIB_LOCK:
        if _SIM is not None:
            return _SIM
        S = ctypes.CDLL(build_sim())
        vp, ci, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
        S.formhp_exprec_sim_run.argtypes = [ctypes.POINTER(ExprecArgs)]
        S.formhp_exprec_sim_run.restype = ci
        S.formhp_exprec_sim_quant_row.argtypes = [ci, vp, ci, vp, vp, vp]
        S.formhp_exprec_sim_quant_row.restype = None
        S.formhp_exprec_sim_word_to_s8.argtypes = [ctypes.c_uint32, vp, vp]
        S.formhp_exprec_sim_word_to_s8.restype = None
        S.formhp_exprec_sim_marlin_scale.argtypes = [ctypes.c_uint8]
        S.formhp_exprec_sim_marlin_scale.restype = ctypes.c_float
        S.formhp_exprec_sim_scale_byte.argtypes = [ci, ci]
        S.formhp_exprec_sim_scale_byte.restype = ci
        S.formhp_exprec_sim_vreal.argtypes = [ci]
        S.formhp_exprec_sim_vreal.restype = ci
        S.formhp_exprec_sim_e4m3.argtypes = [ctypes.c_float]
        S.formhp_exprec_sim_e4m3.restype = ctypes.c_float
        S.formhp_exprec_sim_e2m1x2.argtypes = [ctypes.c_float]
        S.formhp_exprec_sim_e2m1x2.restype = ci
        S.formhp_exprec_sim_dequant_value.argtypes = [ci, ci, ctypes.c_float, ctypes.c_float]
        S.formhp_exprec_sim_dequant_value.restype = ctypes.c_float
        S.formhp_exprec_sim_ws_bytes.argtypes = [i64, ci, ci, ci, ci, ci, ci]
        S.formhp_exprec_sim_ws_bytes.restype = ctypes.c_size_t
        _SIM = S
        return S


# =====================================================================================================================
# workspace (mirror of xp_offsets: the ledger posts are computed without loading a library)
# =====================================================================================================================
def _al(v: int) -> int:
    return (int(v) + 255) & ~255


def tiles_ub(R: int, E: int, nt: int) -> int:
    bm = 8 * int(nt)
    return (int(R) + bm - 1) // bm + min(int(R), int(E))


def ws_bytes(T: int, k: int, E: int, H: int, I: int, nt: int, mode: int) -> int:
    R = int(T) * int(k)
    ub = tiles_ub(R, E, nt)
    qb = 2 if int(mode) == 2 else 1
    hy = max(R * I * 4, R * H * 2)
    sz = [T * H * qb, T * (H // 16) * 4, T * 4, hy, R * I * qb, R * (I // 16) * 4, R * 4, (E + 1) * 4, R * 4, ub * 4, ub * 4,
          ub * 4, 16]
    return sum(_al(max(1, int(s))) for s in sz)


def nt_for(T: int) -> int:
    """Token tiles per GEMM block: 8 rows (the bs1 verify window), 16 (decode up to bs6 / 64 rows), 32 (prefill)."""
    if T <= 8:
        return 1
    if T <= DECODE_MAX_ROWS:
        return 2
    return 4


def _workspace(nbytes: int, device: torch.device) -> torch.Tensor:
    """The chain's workspace: inside a booked peer prefill window the held scratch (formhp-peeroom-1029: never allocated at the
    spike; the int8 modes need at most what the Marlin caches it was booked for take), else the caching allocator (a graph
    capture's private pool)."""
    try:
        from flliper.srt.layers.moe import formhp_peer_scratch as _pscr

        sc = _pscr.current()
        if sc is not None:
            need = (int(nbytes) + 1) // 2                    # bf16 elements of the held buffer
            n13 = min(need, int(sc.cap13))
            got = _pscr.take_caches(n13, need - n13, torch.bfloat16, device)
            if got is not None:
                c13, c2 = got
                # cache2 starts right behind cache13's capacity in the ONE held buffer: the two views are one contiguous region
                if need == n13 or c2.data_ptr() == c13.data_ptr() + 2 * n13:
                    return torch.as_strided(c13, (need,), (1,)).view(torch.uint8)[: int(nbytes)]
    except Exception:  # noqa: BLE001 -- no scratch module / no window: allocate
        pass
    return torch.empty((max(1, int(nbytes)),), dtype=torch.uint8, device=device)


# =====================================================================================================================
# the chain
# =====================================================================================================================
def _ptr(t: Optional[torch.Tensor]) -> Optional[int]:
    return None if t is None else int(t.data_ptr())


def _check_block(block: Any, device: torch.device) -> Tuple[int, int, int]:
    E = int(block.num_experts)
    H, I = int(block.hidden), int(block.inter)
    for name in ("w13", "s13", "w2", "s2", "gs13", "gs2"):
        t = getattr(block, name)
        if not t.is_contiguous():
            raise ExprecUnavailable(f"arena field {name} is not contiguous")
        if t.device != device:
            raise ExprecUnavailable(f"arena field {name} on {t.device}, input on {device}")
    if block.gs13.dtype != torch.bfloat16 or block.gs2.dtype != torch.bfloat16:
        raise ExprecUnavailable("Marlin global scales are not bf16")
    if E <= 0 or E > EMAX:
        raise ExprecUnavailable(f"arena of {E} slots (1..{EMAX})")
    if H % 64 or I % 64:
        raise ExprecUnavailable(f"hidden {H} / inter {I} not multiples of 64")
    return E, H, I


def _args(h: torch.Tensor, slots: torch.Tensor, w: torch.Tensor, block: Any, out: torch.Tensor, ws: torch.Tensor, mode: int,
          nt: int, add: Optional[torch.Tensor], out_scale: float, stage: int) -> ExprecArgs:
    T, k = int(slots.shape[0]), int(slots.shape[1])
    E, H, I = int(block.num_experts), int(block.hidden), int(block.inter)
    return ExprecArgs(
        _ptr(h), _ptr(slots), _ptr(w), _ptr(block.w13), _ptr(block.s13), _ptr(block.gs13), _ptr(block.w2), _ptr(block.s2),
        _ptr(block.gs2), _ptr(add), _ptr(out), _ptr(ws), int(ws.numel()), int(h.stride(0)),
        int(add.stride(0)) if add is not None else 0, int(out.stride(0)), T, k, E, H, I, int(mode), int(nt),
        int(h.dtype == torch.float32), int(add is not None and add.dtype == torch.float32), int(out.dtype == torch.float32),
        float(out_scale), int(stage))


def run_chain(h: torch.Tensor, block: Any, slots: torch.Tensor, weights: torch.Tensor, arith: str, *, out_fp32: bool = False,
              add: Any = None, routed_scaling_factor: Optional[float] = None, nt: Optional[int] = None,
              keep_ws: Optional[List[torch.Tensor]] = None, library: Optional[ctypes.CDLL] = None) -> torch.Tensor:
    """One tier call through the chain on the card: ``sum over live lanes of w x down(silu(gate(x)) x up(x))`` with the activations
    rounded per ``arith`` -> [T, H] fp32 (``out_fp32``) or ``h.dtype``. ``add``: a tensor or a thunk (evaluated after the expert
    GEMMs, before the combine) added in fp32. Lanes outside [0, E) contribute exactly 0."""
    dev = h.device
    L = library if library is not None else lib()
    E, H, I = _check_block(block, dev)
    if h.dim() != 2 or int(h.shape[1]) != H or h.dtype not in (torch.bfloat16, torch.float32):
        raise ExprecUnavailable(f"input {tuple(h.shape)}/{h.dtype} is not [T, {H}] bf16/fp32")
    if h.stride(1) != 1:
        h = h.contiguous()
    slots = slots.to(torch.int32).contiguous()
    weights = weights.to(torch.float32).contiguous()
    T, k = int(slots.shape[0]), int(slots.shape[1])
    if int(h.shape[0]) != T or tuple(weights.shape) != (T, k):
        raise ExprecUnavailable(f"rows: x {int(h.shape[0])}, slots {tuple(slots.shape)}, weights {tuple(weights.shape)}")
    mode = MODE[arith]
    nt = nt_for(T) if nt is None else int(nt)
    out = torch.empty((T, H), dtype=torch.float32 if out_fp32 else h.dtype, device=dev)
    ws = _workspace(ws_bytes(T, k, E, H, I, nt, mode), dev)
    if keep_ws is not None:
        keep_ws.append(ws)
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    st = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    thunk = callable(add)
    add_t = None if (add is None or thunk) else add
    with torch.cuda.device(dev):
        a = _args(h, slots, weights, block, out, ws, mode, nt, add_t, scale, 1 if thunk else 0)
        err = int(L.formhp_exprec_run(ctypes.byref(a), st))
        if err != 0:
            raise ExprecUnavailable(f"run refused: {RUN_ERRORS.get(err, f'cudaError {err}')}")
        if thunk:
            add_t = add()
            if add_t is not None:
                add_t = add_t if add_t.stride(-1) == 1 else add_t.contiguous()
            a = _args(h, slots, weights, block, out, ws, mode, nt, add_t, scale, 2)
            err = int(L.formhp_exprec_run(ctypes.byref(a), st))
            if err != 0:
                raise ExprecUnavailable(f"combine refused: {RUN_ERRORS.get(err, f'cudaError {err}')}")
    return out


# =====================================================================================================================
# 5090 prefill w4a4 of the resident experts: PFFP4 (Basalt moe_fp4 port) over a ggml scratch of the wave's experts
# =====================================================================================================================
_PFFP4: Dict[int, Any] = {}


def _pffp4_engine(device: torch.device) -> Optional[Any]:
    idx = _dev_index(device)
    if idx in _PFFP4:
        return _PFFP4[idx]
    eng = None
    try:
        from flliper.srt.layers.moe.formhp_pffp4 import Pffp4Engine

        eng = Pffp4Engine(torch.device("cuda", idx))
    except Exception as exc:  # noqa: BLE001 -- named: the int8 chain computes the same quantiser
        logger.warning("%s 5090 prefill w4a4: PFFP4 engine unavailable (%s: %s) -> the int8-TC chain (same activation rounding)",
                       MARK, type(exc).__name__, str(exc)[:200])
    _PFFP4[idx] = eng
    return eng


def ggml_gate_up_scratch(block: Any, ids: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Marlin experts ``ids`` -> (gu uint8 [n, 2I, H/64, 36] rows [gate; up], down uint8 [n, H, I/64, 36], tails fp32 [n, 4])
    in ONE pass per tensor (nvfp4_expert_layout_kernels: exact, the w13 halves NOT exchanged -- both sides are [gate, up])."""
    from flliper.srt.layers.quantization import nvfp4_expert_layout_kernels as K
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as L

    dev = block.w13.device
    if isinstance(ids, range) and ids.step == 1:   # built on the device: no host-to-device copy (a copy would sync the stream)
        ids_t = torch.arange(ids.start, ids.stop, dtype=torch.int32, device=dev)
    elif isinstance(ids, torch.Tensor):
        ids_t = ids.to(device=dev, dtype=torch.int32)
    else:
        ids_t = torch.as_tensor(list(ids), dtype=torch.int32, device=dev)
    h, i = int(block.hidden), int(block.inter)
    gu, _ = K._convert_matrix(block.w13, block.s13, L.MARLIN, L.GGML, 2 * i, h, ids_t, False, None)
    dn, _ = K._convert_matrix(block.w2, block.s2, L.MARLIN, L.GGML, h, i, ids_t, False, None)
    g13 = L.global_scale_marlin_to_f32(block.gs13).index_select(0, ids_t.long())
    g2 = L.global_scale_marlin_to_f32(block.gs2).index_select(0, ids_t.long())
    tails = torch.stack([g13, g13, g2, torch.zeros_like(g2)], dim=1).contiguous()
    return gu, dn, tails


#: formhp-pffp4first-1030: id(ArenaRows) -> (the ArenaRows, {w13 data_ptr: layer ordinal} of the layers with an elastic field)
_ARENA_LAYER_OF: Dict[int, Tuple[Any, Dict[int, int]]] = {}


def _arena_layer_map(arena: Any) -> Dict[int, int]:
    hit = _ARENA_LAYER_OF.get(id(arena))
    if hit is not None and hit[0] is arena:
        return hit[1]
    tensors = list(getattr(arena, "tensors", ()) or ())
    elastic = {int(t.layer) for t in tensors if getattr(t, "elastic", False)}
    m = {int(t.ptr): int(t.layer) for t in tensors if getattr(t, "name", None) == "w13" and int(t.layer) in elastic}
    _ARENA_LAYER_OF.clear()  # one host arena per process: keep only the current one (the reference pins its id)
    _ARENA_LAYER_OF[id(arena)] = (arena, m)
    return m


def mapped_slots(block: Any) -> int:
    """formhp-pffp4first-1030: how many leading slots of ``block`` are MEMORY right now.

    KV-elastic (formhp_kv_elastic.HostKvElastic) grows the KV pool by demoting the host tier's tail experts and UNMAPPING the arena
    rows behind ``ArenaRows.rows_of(layer, rows_on)`` (``set_rows`` -> tms_set_spans); the tensors keep their boot shape, so
    ``block.num_experts`` still counts the unmapped rows. A kernel that reads every slot must stop at this bound -- a read past it is
    an MMU fault (formb197 / formb199b: ``_convert_weight_kernel`` LDG.E.U8 "Device Unknown Exception" on the
    first PFFP4 prefill, right after ``FORMHP-KVELASTIC grow ... arena_mib=-1272 / -3716``). The swap cascade has the same bound
    (``slot_bound``, formhp_construct). Blocks that are not an elastic host-arena layer (a peer arena, a ``select`` copy, no executor
    installed, KV-elastic off) are whole: ``num_experts`` -- less the places that were BORN without memory (formhp_va_head: the 5090's
    arena has 130 of them behind the plan's slots from its creation on, long before the executor is installed. qwen-uebertrag-1223, run 10,
    23.12.: a self-test at construction asked here, got every place, and torch's gather read the scales of one: Xid 13)."""
    E = int(block.num_experts)
    w13 = getattr(block, "w13", None)
    try:
        # formhp-surplus-1109 (review R2c): a layer whose fields stay WHOLE (not elastic) still has the VA-headroom tail UNMAPPED from its creation on -- a read past the slots is a fault
        from flliper.srt import formhp_va_head as _fva

        whole = max(0, E - int(_fva.tail_rows_at(int(w13.data_ptr())))) if w13 is not None else E
    except Exception:  # noqa: BLE001
        whole = E
    try:
        from flliper.srt import formhp_kv_elastic as _fke

        ex = _fke.installed()
    except Exception:  # noqa: BLE001 -- no executor module = nothing unmapped since
        return whole
    arena = getattr(ex, "arena", None) if ex is not None else None
    if arena is None:
        # nemochonk-1221 (k48): no K/V ladder (the Mistral form) -- the lend rows' arena (formhp_lend_rows: way A's ArenaRows or way B's VMM arena) bounds a host block at its mapped
        # rows; a block outside it stands with the rows that had memory at its creation (``whole``)
        lr = sys.modules.get("flliper.srt.formhp_lend_rows")
        lend = lr.installed() if lr is not None else None
        arena = getattr(lend, "arena", None) if lend is not None else None
    if arena is None or w13 is None or not getattr(w13, "is_cuda", False):
        return whole
    layer = _arena_layer_map(arena).get(int(w13.data_ptr()))
    if layer is None:
        return whole
    return max(0, min(E, int(arena.rows_of(layer, int(arena.rows_on)))))


def pffp4_resident(h: torch.Tensor, block: Any, slots: torch.Tensor, weights: torch.Tensor, *,
                   wave: Optional[int] = None) -> Optional[torch.Tensor]:
    """fp32 [T, H] of this tier's lookups on the FP4 tensor cores, or None (no engine). No host synchronisation: the arena's slots
    are converted wave by wave in slot order (a 2048-row prefill sub-chunk hits nearly every slot of the host tier anyway) and the
    lookups are remapped to wave-local ids on the device; a slot no lookup hits costs only its conversion.

    formhp-pffp4first-1030: only the MAPPED slots (:func:`mapped_slots`) are converted -- KV-elastic unmaps the arena tail when it
    lends the chunk room, and converting those rows faulted rank 0 on the first PFFP4 call. No expert lives behind the bound (its
    holder was demoted before the unmap), so a lane pointing there contributes 0 like any lane outside [0, E)."""
    dev = h.device
    eng = _pffp4_engine(dev)
    if eng is None:
        return None
    E = mapped_slots(block)
    if E < int(block.num_experts):
        _say_once((dev, "pffp4-mapped"), "%s PFFP4 resident prefill converts %d of %d arena slots: KV-elastic unmapped the tail "
                  "(formhp-pffp4first-1030; first bounded call on %s, line once per process)", MARK, E, int(block.num_experts), dev)
    T = int(slots.shape[0])
    s32 = slots.to(torch.int32)
    live = (s32 >= 0) & (s32 < E)
    out = torch.zeros((T, int(block.hidden)), dtype=torch.float32, device=dev)
    W = pf_wave() if wave is None else max(1, int(wave))
    w32 = torch.where(live, weights.to(torch.float32), torch.zeros_like(weights, dtype=torch.float32)).contiguous()
    minus1 = torch.full_like(s32, -1)
    eng.begin(h)
    try:
        for s0 in range(0, E, W):
            n = min(W, E - s0)
            gu, dn, tails = ggml_gate_up_scratch(block, range(s0, s0 + n))
            local = torch.where(live & (s32 >= s0) & (s32 < s0 + n), s32 - s0, minus1).contiguous()
            eng.wave(out, local, w32, eng.ptrs_of(gu, n), eng.ptrs_of(dn, n), tails, n)
            del gu, dn
    finally:
        eng.end()
    return out


# =====================================================================================================================
# the call marlin_masked_moe makes
# =====================================================================================================================
_SAID: set = set()


def _say_once(key: Any, msg: str, *args) -> None:
    if key in _SAID:
        return
    _SAID.add(key)
    logger.info(msg, *args)


def _finish(part: torch.Tensor, hidden_states: torch.Tensor, *, out_fp32: bool, add: Any, routed_scaling_factor: Optional[float],
            inplace: bool) -> torch.Tensor:
    """fp32 [T, H] of a kernel that does not combine itself -> the marlin_masked_moe contract (scale, add, dtype, inplace)."""
    if routed_scaling_factor is not None and float(routed_scaling_factor) != 1.0:
        part = part * float(routed_scaling_factor)
    if add is not None:
        a = add() if callable(add) else add
        if a is not None:
            part = part + a.to(torch.float32)
    out = part if out_fp32 else part.to(hidden_states.dtype)
    if inplace:
        hidden_states.copy_(out)
        return hidden_states
    return out


def masked_moe(hidden_states: torch.Tensor, arena: Any, ids_local: torch.Tensor, topk_weights: torch.Tensor, decision: Decision, *,
               out_fp32: bool = False, add: Any = None, routed_scaling_factor: Optional[float] = None,
               inplace: bool = False) -> torch.Tensor:
    """``marlin_masked_moe``'s contract under ``decision`` (lanes with id -1 contribute exactly 0, [T, H] in the input dtype unless
    ``out_fp32``; ``add`` a tensor or a thunk)."""
    _say_once((hidden_states.device, decision), "%s card=%s phase=%s arith=%s kernel=%s (first call on %s, T=%d)", MARK,
              decision.card, decision.phase, decision.arith, decision.kernel, hidden_states.device, int(hidden_states.shape[0]))
    if decision.kernel in MEASURE_KERNELS:
        # formhp-prec12-1030: the measurement kernels (flashinfer cutlass NVFP4 / vendored Marlin W4A8), per-wave conversion
        from flliper.srt.layers.moe import formhp_exp_measure as _m

        part = _m.tier_call(hidden_states, arena, ids_local, topk_weights, decision.kernel, bound=mapped_slots(arena))
        return _finish(part, hidden_states, out_fp32=out_fp32, add=add, routed_scaling_factor=routed_scaling_factor,
                       inplace=inplace)
    if decision.kernel == "pffp4":
        part = pffp4_resident(hidden_states, arena, ids_local, topk_weights)
        if part is not None:
            return _finish(part, hidden_states, out_fp32=out_fp32, add=add, routed_scaling_factor=routed_scaling_factor,
                           inplace=inplace)
    out = run_chain(hidden_states, arena, ids_local, topk_weights, decision.arith, out_fp32=out_fp32, add=add,
                    routed_scaling_factor=routed_scaling_factor)
    if inplace:
        hidden_states.copy_(out)
        return hidden_states
    return out


# =====================================================================================================================
# references (CPU): the host build, the float64 oracle on the SAME rounded activations, the dense W4A16 oracle
# =====================================================================================================================
def sim_run(h: torch.Tensor, block_cpu: Any, slots: torch.Tensor, weights: torch.Tensor, arith: str, *, nt: Optional[int] = None,
            out_scale: float = 1.0) -> torch.Tensor:
    S = sim_lib()
    h = h.detach().to("cpu").contiguous()
    slots = slots.detach().to("cpu", torch.int32).contiguous()
    weights = weights.detach().to("cpu", torch.float32).contiguous()
    T = int(slots.shape[0])
    out = torch.zeros((T, int(block_cpu.hidden)), dtype=torch.float32)
    ws = torch.zeros(1, dtype=torch.uint8)
    nt = nt_for(T) if nt is None else int(nt)
    a = _args(h, slots, weights, block_cpu, out, ws, MODE[arith], nt, None, out_scale, 0)
    rc = int(S.formhp_exprec_sim_run(ctypes.byref(a)))
    if rc != 0:
        raise ExprecUnavailable(f"host build refused: {RUN_ERRORS.get(rc, rc)}")
    return out


def _vreal_perm() -> torch.Tensor:
    return torch.tensor([2 * (v >> 2) + (v & 1) + 8 * ((v >> 1) & 1) for v in range(16)], dtype=torch.long)


def quant_values(x: torch.Tensor, arith: str) -> torch.Tensor:
    """float64 [R, C]: the value each activation stands for after the ``arith`` rounding (the host build's quantiser, bit for bit;
    w4a16 = the bf16 rounding)."""
    x = x.detach().to("cpu", torch.float32).contiguous()
    if arith == W4A16:
        return x.to(torch.bfloat16).double()
    S = sim_lib()
    R, C = x.shape
    perm = _vreal_perm()
    out = torch.empty((R, C), dtype=torch.float64)
    q = torch.empty(C, dtype=torch.int8)
    sa = torch.empty(C // 16, dtype=torch.float32)
    g = torch.empty(1, dtype=torch.float32)
    for r in range(R):
        row = x[r].contiguous()
        S.formhp_exprec_sim_quant_row(MODE[arith], row.data_ptr(), C, q.data_ptr(), sa.data_ptr(), g.data_ptr())
        real = torch.empty(C, dtype=torch.float64).view(-1, 16)
        real[:, perm] = q.double().view(-1, 16)
        if arith == W4A8:
            val = real * sa.double()[:, None]
        else:
            val = real * sa.double()[:, None] * (float(g) * 0.5)
        out[r] = val.reshape(-1)
    return out


def _dequant_experts(block_cpu: Any) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """float64 (gate [I, H], up [I, H], down [H, I]) per arena slot, from the Marlin bytes (exact inverse + the oracle dequant)."""
    from flliper.srt.formhp_construct import _dequant, _read_native_from_marlin

    out = []
    for s in range(int(block_cpu.num_experts)):
        ne = _read_native_from_marlin(block_cpu, s)
        out.append(tuple(_dequant(p).double() for p in (ne.gate, ne.up, ne.down)))
    return out


def reference(h: torch.Tensor, block_cpu: Any, slots: torch.Tensor, weights: torch.Tensor, arith: str,
              dq: Optional[List[Tuple[torch.Tensor, ...]]] = None) -> torch.Tensor:
    """float64 [T, H]: the oracle with the activations rounded per ``arith`` (x and the SwiGLU h, each with the chain's quantiser)."""
    dq = _dequant_experts(block_cpu) if dq is None else dq
    slots = slots.detach().cpu()
    weights = weights.detach().cpu().double()
    xv = quant_values(h.float(), arith)
    T, k = slots.shape
    E = len(dq)
    out = torch.zeros((T, int(block_cpu.hidden)), dtype=torch.float64)
    for t in range(T):
        for j in range(k):
            e = int(slots[t, j])
            if e < 0 or e >= E:
                continue
            wg, wu, wd = dq[e]
            g = wg @ xv[t]
            u = wu @ xv[t]
            hh = (g / (1.0 + torch.exp(-g))) * u
            hv = quant_values(hh.float().unsqueeze(0), arith)[0]
            out[t] += float(weights[t, j]) * (wd @ hv)
    return out


def rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().cpu(), b.double().cpu()
    den = float(b.pow(2).mean().sqrt())
    return float((a - b).pow(2).mean().sqrt()) / (den if den > 0 else 1.0)


# =====================================================================================================================
# boot self-test and attach
# =====================================================================================================================
def _sample_block(block: Any, n: int) -> Tuple[Any, List[int]]:
    E = int(block.num_experts)
    ids = list(range(min(int(n), E)))
    return block.select(ids), ids


def _routing(T: int, k: int, n: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    slots = torch.randint(0, n, (T, k), generator=g, dtype=torch.int32)
    drop = torch.rand((T, k), generator=g) < 0.3
    slots = torch.where(drop, torch.full_like(slots, -1), slots)
    for t in range(T):  # a token routes to an expert at most once
        seen = set()
        for j in range(k):
            e = int(slots[t, j])
            if e >= 0 and e in seen:
                slots[t, j] = -1
            seen.add(e)
    w = torch.rand((T, k), generator=g, dtype=torch.float32)
    return slots, w


def _capture_selftest(fn: Callable[[], torch.Tensor], device: torch.device) -> Tuple[Any, torch.Tensor]:
    """formhp-d2dnotaus-1029: the self-test's capture -- warm-up on the capture stream, then ONE capture of ``fn`` -> (graph, output).

    Captured in ``capture_error_mode="thread_local"`` and inside ``barlink_abort_gate.pause_polling()``, the pattern of every other
    construct-time capture (FORMHP-MOE-LEAN harness, peer graphs, commit / round graphs). It captured with torch's default "global"
    mode and outside the exclusion: under a global capture CUDA forbids a CUDA call from ANY other thread and invalidates the
    capture, and the barlink watchdog copies the BAR1 status word every 10 ms from its own thread. formb198 TP0
    (FLLIPER_FORMHP_PEER_ORDER=0): "Bar1AbortPollDisarmed: W113 the status copy raised ... operation not permitted when stream is
    capturing", then ExprecSelftestFailed "(... operation failed due to a previous error during capture)" -> boot dead. With the
    PEER-ORDER probe on, its gather A right after attach_card held the peers until this self-test was done and the window was
    missed by timing alone; PEER_ORDER=0 / KERNEL_NO_READBACK=0 skip every gather and the timing went."""
    from flliper.srt.distributed.device_communicators import barlink_abort_gate as _gate

    stream = torch.cuda.Stream(device)
    graph = torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        fn()   # warm-up on the capture stream
        torch.cuda.synchronize(device)
        with _gate.pause_polling(), torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            out = fn()
    return graph, out


def selftest(block: Any, device: torch.device, arith: str, *, T: int = 8, k: int = 10, n_experts: int = 6, seed: int = 29,
             with_pffp4: bool = False) -> Tuple[bool, str, Dict[str, float]]:
    """Transient VRAM (freed after, empty_cache): the copy of ``n_experts`` experts (6 x 2.64 MiB), the chain's workspace and the
    Marlin caches of T <= 96 rows -- under 40 MiB. The chain on ``n_experts`` real experts of ``block`` against (1) the host build (bit-equal fraction; bf16 chain: rel_rms),
    (2) the float64 oracle on the same rounded activations, (3) Marlin W4A16, (4) its own captured replay (bit for bit);
    ``with_pffp4``: also the PFFP4 resident path against the chain. -> (ok, why, numbers)."""
    sub, _ids = _sample_block(block, n_experts)
    n = int(sub.num_experts)
    slots_c, w_c = _routing(T, k, n, seed)
    g = torch.Generator().manual_seed(seed + 1)
    x_c = (torch.randn((T, int(sub.hidden)), generator=g) * 1.5).to(torch.bfloat16)
    x, slots, w = x_c.to(device), slots_c.to(device), w_c.to(device)
    nums: Dict[str, float] = {}
    y = run_chain(x, sub, slots, w, arith, out_fp32=True)
    torch.cuda.synchronize(device)
    y_c = y.cpu()
    if not torch.isfinite(y_c).all():
        return False, "non-finite output", nums
    blk_c = dataclasses.replace(sub, **{f: getattr(sub, f).cpu() for f in ("w13", "s13", "w2", "s2", "gs13", "gs2")},
                                gs13_f32=None, gs2_f32=None)
    ys = sim_run(x_c, blk_c, slots_c, w_c, arith)
    if arith == W4A16:
        nums["sim_rel_rms"] = rel_rms(y_c, ys)
        if nums["sim_rel_rms"] > SIM_A16_REL_RMS_MAX:
            return False, f"vs host build rel_rms {nums['sim_rel_rms']:.3g} > {SIM_A16_REL_RMS_MAX}", nums
    else:
        eq = float((y_c == ys).double().mean())
        nums["sim_bit_equal"] = eq
        if eq < SIM_BIT_EQUAL_MIN:
            nums["sim_rel_rms"] = rel_rms(y_c, ys)
            return False, f"vs host build bit-equal {eq:.4f} < {SIM_BIT_EQUAL_MIN} (rel_rms {nums['sim_rel_rms']:.3g})", nums
    ref = reference(x_c, blk_c, slots_c, w_c, arith)
    nums["ref_rel_rms"] = rel_rms(y_c, ref)
    if nums["ref_rel_rms"] > REF_REL_RMS_MAX:
        return False, f"vs float64 oracle rel_rms {nums['ref_rel_rms']:.3g} > {REF_REL_RMS_MAX}", nums
    from flliper.srt.layers.moe.formhp_marlin_grouped import marlin_masked_moe

    with force(W4A16):
        ym = marlin_masked_moe(x, sub, slots, w).to(torch.float32)
    torch.cuda.synchronize(device)
    nums["marlin_rel_rms"] = rel_rms(y_c, ym.cpu())
    if nums["marlin_rel_rms"] > MARLIN_REL_RMS_MAX[arith]:
        return False, f"vs Marlin W4A16 rel_rms {nums['marlin_rel_rms']:.3g} > {MARLIN_REL_RMS_MAX[arith]}", nums
    # captured replay
    graph, yg = _capture_selftest(lambda: run_chain(x, sub, slots, w, arith, out_fp32=True), device)
    graph.replay()
    torch.cuda.synchronize(device)
    same = bool(torch.equal(yg, y))
    nums["graph_bit_equal"] = 1.0 if same else float((yg == y).double().mean())
    del graph
    if not same:
        return False, f"captured replay differs from the eager call (bit-equal {nums['graph_bit_equal']:.4f})", nums
    if with_pffp4:
        yp = pffp4_resident(x, sub, slots, w, wave=max(1, n // 2))   # two waves: the slot remap is exercised
        if yp is None:
            nums["pffp4"] = -1.0
        else:
            torch.cuda.synchronize(device)
            nums["pffp4_vs_chain_rel_rms"] = rel_rms(yp.cpu(), y_c)
            nums["pffp4_vs_ref_rel_rms"] = rel_rms(yp.cpu(), ref)
            if nums["pffp4_vs_ref_rel_rms"] > 2 * REF_REL_RMS_MAX:
                return False, f"PFFP4 resident path vs float64 oracle rel_rms {nums['pffp4_vs_ref_rel_rms']:.3g}", nums
    return True, "ok", nums


def selftest_measure(block: Any, device: torch.device, kernel: str, *, T: int = 96, k: int = 10, n_experts: int = 6,
                     seed: int = 30) -> Tuple[bool, str, Dict[str, float]]:
    """formhp-prec12-1030: a measurement kernel on ``n_experts`` real experts of ``block`` against Marlin W4A16 (finite, rel_rms
    within MEASURE_REL_RMS_MAX). Transient VRAM: the 6-expert copy, its native / int4 scratch, the rows -- under 60 MiB."""
    from flliper.srt.layers.moe import formhp_exp_measure as _m
    from flliper.srt.layers.moe.formhp_marlin_grouped import marlin_masked_moe

    sub, _ids = _sample_block(block, n_experts)
    n = int(sub.num_experts)
    slots_c, w_c = _routing(T, k, n, seed)
    g = torch.Generator().manual_seed(seed + 1)
    x = (torch.randn((T, int(sub.hidden)), generator=g) * 1.5).to(torch.bfloat16).to(device)
    slots, w = slots_c.to(device), w_c.to(device)
    nums: Dict[str, float] = {}
    _m._IN2.pop((int(sub.w13.data_ptr()), n), None)
    y = _m.tier_call(x, sub, slots, w, kernel)
    with force(W4A16):
        ym = marlin_masked_moe(x, sub, slots, w).to(torch.float32)
    torch.cuda.synchronize(device)
    _m._IN2.pop((int(sub.w13.data_ptr()), n), None)
    yc = y.cpu()
    if not torch.isfinite(yc).all():
        return False, "non-finite output", nums
    nums["marlin_rel_rms"] = rel_rms(yc, ym.cpu())
    if nums["marlin_rel_rms"] > MEASURE_REL_RMS_MAX[kernel]:
        return False, f"vs Marlin W4A16 rel_rms {nums['marlin_rel_rms']:.3g} > {MEASURE_REL_RMS_MAX[kernel]}", nums
    return True, "ok", nums


def _unfit(block: Any, dev: torch.device, kernel: Optional[str]) -> Tuple[str, bool]:
    """``(why there is nothing to judge, is something broken)``; ``("", False)`` where the self-test has something to say. Asked before anything is computed, and nothing is computed here: a result is never
    part of it, and an error that is not named here is none of these reasons."""
    if block is None:
        return "no arena block to test on", False
    if kernel in MEASURE_KERNELS:
        return "", False                               # (libraries of their own: formhp_exp_measure)
    try:
        sup = int(lib().formhp_exprec_device_supported(_dev_index(dev)))
    except ExprecNoLibrary as exc:
        return f"no library: {exc}", exc.broken
    if sup != 1:
        return f"the library has no code for this card (supported={sup})", False
    try:
        _check_block(block, dev)
    except ExprecUnavailable as exc:
        return f"not made for these weights: {exc}", False
    return "", False


def attach_card(arenas: Any, device: Any, role: str, *, emit: Optional[Callable[[str], None]] = None) -> Dict[str, str]:
    """Construction (before any capture): resolve this card's arithmetic per phase, build the library and self-test every phase that
    does not run Marlin. Returns {phase: arith in force}. A failure: ON_FAIL=abort raises ExprecSelftestFailed (the boot stops by
    name), ON_FAIL=w4a16 marks the card + phase for Marlin with an ERROR line. Nothing to judge (:func:`_unfit`): Marlin, whatever
    ON_FAIL says -- no result was wrong, and a server that has another way does not stay down for it."""
    say = emit if emit is not None else logger.info
    dev = torch.device(device)
    card = card_of(dev)
    say(summary_line())
    res: Dict[str, str] = {}
    from flliper.srt import formhp_expert_format as _ef

    fmt = _ef.current()
    if fmt.arena_kind != _ef.ARENA_MARLIN:
        # formhp-gguf-boot-1031: an arena of another kind (GGUF ggml blocks) never reaches Marlin or the exprec chains -- the tier call
        # goes to the format's own masked_moe first (formhp_marlin_grouped) -- so the line and FORMHP-PRECISION name ITS arithmetic,
        # not "w4a16 / marlin"; the precision switches above do not apply to it and nothing is self-tested or converted here
        label = getattr(fmt.ops, "arena_precision", None)
        arith, kern = label(fmt) if callable(label) else (fmt.name, "own-arena")
        say(f"{MARK} role={role} card={card or dev} format={fmt.name} arith={arith} kernel={kern} (the checkpoint's own format; "
            "the expert precision switches select Marlin / exprec chains only and do not apply to this arena)")
        _IN_FORCE[_dev_index(dev)] = {p: (arith, kern) for p in PHASES}
        return {p: arith for p in PHASES}
    if not fmt.exprec_chains:
        # formhp-awqint4-boot-1031: a Marlin arena whose codes the w4a4 / w4a8 chains do not decode (INT4 g128, the group formats): the
        # tier call never reaches them (decide() -> None), so a measurement switch must neither start the NVFP4 chain self-test on this
        # arena (it aborted the boot with "no arena block" / garbage) nor put an arithmetic in force for FORMHP-PRECISION that does not run
        want = {p: configured(card, p) for p in PHASES} if card is not None else {}
        note = "" if all(a == W4A16 for a in want.values()) else (
            f"; the configured {'/'.join(f'{p}={a}' for p, a in want.items())} selects chains that decode E2M1 codes -- not applied")
        say(f"{MARK} role={role} card={card or dev} format={fmt.name} arith=w4a16 kernel=marlin (the checkpoint's own format{note})")
        _IN_FORCE[_dev_index(dev)] = {p: (W4A16, "marlin") for p in PHASES}
        return {p: W4A16 for p in PHASES}
    if card is None and dev.type == "cuda" and torch.cuda.is_available() and tuple(torch.cuda.get_device_capability(dev if dev.index is not None else None)) == (7, 0):
        # formhp-einecode LA9 (plan E6): a V100 is not a 5090/3080 and has NO Marlin either (sm_70) -- its experts are the card profile's own library (kernel_lib 1cat,
        # formhp_onecat_tier / formhp_v100_experts, fp16 arithmetic over the bf16 wire); the exprec chains and their self-test do not apply. ``card_of`` stays None on purpose: every
        # other caller reads None as "not a 5090/3080 -> no exprec chain", which is exactly right for this card.
        say(f"{MARK} role={role} card=v100 arith=w4a16-fp16 kernel=1cat (the card profile's own expert library; no Marlin, no exprec chain, nothing self-tested here)")
        _IN_FORCE[_dev_index(dev)] = {p: (W4A16, "1cat") for p in PHASES}
        return {p: W4A16 for p in PHASES}
    if card is None:
        say(f"{MARK} role={role} device={dev}: not a 5090/3080 -> Marlin w4a16 everywhere")
        _IN_FORCE[_dev_index(dev)] = {p: (W4A16, "marlin") for p in PHASES}
        return {p: W4A16 for p in PHASES}
    kernels: Dict[str, Tuple[str, str]] = {}
    blocks = getattr(arenas, "blocks", {}) or {}
    block = blocks[min(blocks)] if blocks else None
    for phase in PHASES:
        arith = configured(card, phase)
        akern: Optional[str] = None
        if phase == PREFILL:
            # formhp-prec12-1030: the arena calls follow the arena switch (default 5090 w4a16) -- test what will run, nothing else
            arith, akern = effective_prefill(card)
        res[phase] = arith
        if arith == W4A16 and w16_kernel() == "marlin":
            say(f"{MARK} role={role} card={card} phase={phase} arith=w4a16 kernel=marlin")
            kernels[phase] = (W4A16, "marlin")
            continue
        t0 = time.perf_counter()
        unfit, broken = "", False
        try:
            unfit, broken = _unfit(block, dev, akern)
            if unfit:
                ok, why, nums = False, unfit, {}
            elif akern in MEASURE_KERNELS:
                ok, why, nums = selftest_measure(block, dev, akern)
            else:
                T = 8 if phase == DECODE else 96
                pf = card == CARD_5090 and phase == PREFILL and arith == W4A4 and pf_fp4_on()
                ok, why, nums = selftest(block, dev, arith, T=T, with_pffp4=pf)
        except Exception as exc:  # noqa: BLE001 -- every failure is named below
            ok, why, nums = False, f"{type(exc).__name__}: {str(exc).splitlines()[0][:300] if str(exc) else ''}", {}
        finally:
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        ms = (time.perf_counter() - t0) * 1000.0
        num = " ".join(f"{k}={v:.4g}" for k, v in nums.items())
        kern = akern if akern in MEASURE_KERNELS else (
            "pffp4+exprec" if (card == CARD_5090 and phase == PREFILL and arith == W4A4 and pf_fp4_on()) else "exprec")
        if ok:
            say(f"{MARK} role={role} card={card} phase={phase} arith={arith} kernel={kern} selftest=PASSED {num} ms={ms:.0f}")
            kernels[phase] = (arith, kern)
            continue
        if unfit:
            (logger.error if broken else logger.warning)("%s role=%s card=%s phase=%s arith=%s selftest=NOT APPLICABLE(%s) ms=%.0f -> Marlin w4a16 for this card + phase",
                                                         MARK, role, card, phase, arith, unfit, ms)
            _FAILED[(_dev_index(dev), phase)] = unfit
            _FAILED_SAID.add((_dev_index(dev), phase))        # (said here: no call has to say again that a test failed, none did)
            res[phase] = W4A16
            kernels[phase] = (W4A16, "marlin")
            continue
        line = f"{MARK} role={role} card={card} phase={phase} arith={arith} selftest=FAILED({why}) {num} ms={ms:.0f}"
        if on_fail_policy() == "abort":
            logger.error("%s -> boot stops (FLLIPER_FORMHP_EXPREC_ON_FAIL=abort; =w4a16 runs Marlin instead, loudly)", line)
            raise ExprecSelftestFailed(line)
        logger.error("%s -> Marlin w4a16 for this card + phase (FLLIPER_FORMHP_EXPREC_ON_FAIL=w4a16)", line)
        _FAILED[(_dev_index(dev), phase)] = why
        res[phase] = W4A16
        kernels[phase] = (W4A16, "marlin")
    _IN_FORCE[_dev_index(dev)] = kernels
    return res


# =====================================================================================================================
# ZC (zero-copy share of the CPU tier computed on a card): the card's decode arithmetic
# =====================================================================================================================
#: the ZC kernels' mode word (FormhpZcArgs.a16 / FormhpZcSlotArgs.a16): 0 = Q8_0 (= w4a8, the same quantiser as the chain's w4a8),
#: 1 = W4A16 (fp32 activations, formhp-cpuw4a16-1029), 2 = W4A4 (the activations rounded to NVFP4 by the chain's quantiser, then
#: the fp32-activation dot)
ZC_MODE = {W4A8: 0, W4A16: 1, W4A4: 2}


def zc_mode_for(device: Any, phase: str = DECODE) -> Optional[int]:
    """The ZC mode of the card ``device`` in ``phase`` under the switches (ZC follows card AND phase; the zero-copy assist
    runs in the decode / verify window, so its phase is DECODE); None = not a 5090/3080 or the Notaus is off (then ZC computes the
    CPU tier's own arithmetic, as before this branch)."""
    if not master_on():
        return None
    card = card_of(device)
    if card is None:
        return None
    return ZC_MODE[configured(card, phase)]


# =====================================================================================================================
# the VRAM ledger (FORMHP plan posts): what this module adds on top of the Marlin call it replaces
# =====================================================================================================================
def graph_ws_bytes(arith: str, *, E: int = EMAX, H: int = 2560, I: int = 640, k: int = 10, rows: int = GRAPH_MAX_ROWS) -> int:
    """The workspace one captured decode tier call holds in its graph pool (the largest captured window)."""
    if arith == W4A16 and w16_kernel() == "marlin":
        return 0
    return ws_bytes(rows, k, E, H, I, nt_for(rows), MODE[arith])


def ledger_mib(card: str, *, H: int = 2560, I: int = 640, k: int = 10, zc: bool = True) -> Dict[str, float]:
    """MiB this module books on ``card``: the decode graph workspace (the int8 / bf16 chain's buffers of the largest captured
    window), the ZC fake-quant x buffer (w4a4), and on the 5090 the prefill ggml scratch wave of the PFFP4 resident path. The
    prefill chain's workspace is NOT added: in the int8 modes it is at most the Marlin caches it replaces (held scratch on the
    peers, the measured runtime post on the host)."""
    out: Dict[str, float] = {}
    if not master_on():
        return out
    d = configured(card, DECODE)
    gw = graph_ws_bytes(d, H=H, I=I, k=k)
    if gw:
        out["decode graph workspace"] = gw / 2**20
    if zc and d == W4A4:
        out["zc fake-quant x"] = GRAPH_MAX_ROWS * H * 4 / 2**20
    p_arith, p_kern = effective_prefill(card)
    if card == CARD_5090 and p_arith == W4A4 and p_kern == "exprec" and pf_fp4_on():
        out["pffp4 ggml scratch wave"] = pf_wave() * GGML_EXPERT_BYTES / 2**20
    if p_kern in MEASURE_KERNELS:   # formhp-prec12-1030: the measurement kernel's conversion wave (explicit switch only)
        from flliper.srt.layers.moe import formhp_exp_measure as _m

        out[f"{p_kern} measurement wave"] = _m.scratch_mib(p_kern, H=H, I=I)
    return out


def ledger_posts(posts: Any) -> Any:
    """``posts`` with ``exprec_host_gib`` (5090) / ``exprec_peer_gib`` (3080) booked from :func:`ledger_mib` (geometry)."""
    host = ledger_mib(CARD_5090)
    peer = ledger_mib(CARD_3080)
    hg, pg = sum(host.values()) / 1024.0, sum(peer.values()) / 1024.0
    note = lambda d: ", ".join(f"{k} {v:.1f} MiB" for k, v in d.items()) or "nothing (Marlin)"
    posts = posts.with_post("exprec_host_gib", hg, "geometry", f"expert precision (formhp-exprec-1029) on the 5090: {note(host)}")
    return posts.with_post("exprec_peer_gib", pg, "geometry", f"expert precision (formhp-exprec-1029) per 3080: {note(peer)}")
