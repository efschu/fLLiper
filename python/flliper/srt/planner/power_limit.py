# SPDX-License-Identifier: Apache-2.0
"""fnFL2 H57 -- the power limit per card: start row, dating of the time-/rate
references, cut from measured stage rates.

THE LIMITS.
On the metal
(nvidia-smi): nvml0 3080 230 W (max 320), nvml1 5090 400 W (max 600),
nvml2 3080 230 W (max 320).

WHAT HANGS ON THE LIMIT, MEASURED. fnFL2x148 ran the x146 form (cut 29,11,8,
chunk 16384, FR_P 0.26/0.45/0.39) under 525/320 W instead of 400/230 W: the
full chunk per stage became 8-11 % faster (compute PP0 3890.6 -> 3476.3 ms, PP1
4139.8 -> 3792.9, PP2 2298.5 -> 2072.9; P 97k 32,61 -> 30,29 s), decode stayed
within the scatter, VRAM unchanged. Bytes do not hang on the limit, compute time
does -- the same separation that found for the card rates (``rate_env``:
GEMM -12/-22 % after the limit reduction of 05.08., bandwidth unchanged).

THREE PARTS:

1. :func:`read_card_power` / :func:`launch_line` / :func:`state_dict` -- the
   start row ``POWER-LIMIT nvml0=230/320W nvml1=400/600W nvml2=230/320W
   sm_clock_max=...`` (NVML, read-only) and the same content in the
   boot-state JSON. From H57 on every boot carries its limit; before none did --
   the stamps below therefore come from nvidia-smi notes, not from logs.
2. :data:`TIMED_REFERENCES` + :func:`card_library_reference` -- every time-/
   rate reference that the NF planner reads, with the limit per card
   (:class:`LimitStamp`, by UUID), under which it was measured. If the
   current one differs, :func:`reference_lines` prints ``REFERENZ VERALTET
   (Power-Limit ...)`` with its name: one line, NO refusal.
   :data:`LIMIT_NEUTRAL_REFERENCES` (VRAM, PCIe) carry no stamp; the
   VRAM guards W122/W130/W132/W126 only read them and stay untouched.
3. :data:`STAGE_RATES` + :func:`rate_cut_line` -- ms per layer and token per
   card from the P-logs (``Prefill rank batch ... gpu-ms (compute ..)``), one
   set per power limit. If a set matches the CURRENT limit, the planner prints
   the cut that balances the stages, otherwise a line "no rates for <Limit>,
   cut stays pinned". Never applied: the cut stays ONE
   arm variable, ``PP_RATIO`` in ``$FLLIPER_RIG_ROOT/gpu-arb/weg2/arm_fnFL2_long.sh``
   (default 29,11,8) -> ``--pp-stage-ratio`` -> ``solve_p_cut`` (PINNED) ->
   group P's argv; ``PP_ATTN_RATIO`` is not a second choice, but the
   attention number on which this cut lands (the line prints both).

Pure (no torch). NVML only in :func:`read_card_power`, injectable.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import statistics
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from flliper.srt.planner.rate_env import POWER_LIMIT_TOLERANCE_MW, RateEnv

#: One prefix per row type, so that ``grep -c`` counts.
LAUNCH_MARKER = "POWER-LIMIT"
STALE_MARKER = "REFERENZ VERALTET"
UNDATED_MARKER = "REFERENZ UNDATIERT"
SUMMARY_MARKER = "POWER-LIMIT REFERENZEN"
CUT_MARKER = "PP-CUT RATEN-SCHNITT"

#: Limits are set in whole watts, the driver rounds by milliwatts --
#: the same tolerance as ``rate_env`` (there in mW), not a second one.
POWER_TOLERANCE_W = POWER_LIMIT_TOLERANCE_MW / 1000.0


# ---------------------------------------------------------------------------
# 1. die Lesung
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CardPower:
    """A card, as NVML reports it now (Watt/MHz; ``None`` = not readable)."""

    nvml_index: int
    uuid: str
    name: str
    limit_w: Optional[float]
    max_w: Optional[float] = None
    default_w: Optional[float] = None
    sm_clock_max_mhz: Optional[int] = None

    @property
    def label(self) -> str:
        return "nvml%d" % int(self.nvml_index)


@dataclasses.dataclass(frozen=True)
class PowerReading:
    """All cards of a reading. ``error`` says why something is missing."""

    cards: Tuple[CardPower, ...] = ()
    source: str = "nvml"
    error: str = ""

    def by_uuid(self) -> Dict[str, CardPower]:
        return {c.uuid: c for c in self.cards}

    @property
    def known(self) -> bool:
        return bool(self.cards) and all(c.limit_w is not None for c in self.cards)


def _decode(value: object) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _call(obj, attr: str, *args):
    """An NVML query that may be missing or fail (older binding,
    card without power management): ``None`` instead of a made-up value."""
    try:
        return getattr(obj, attr)(*args)
    except Exception:  # noqa: BLE001 -- a missing field is not an error of the boot
        return None


def _watt(mw) -> Optional[float]:
    return None if mw is None else float(mw) / 1000.0


def _float_or_none(value) -> Optional[float]:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _read_nvml(pynvml, source: str) -> PowerReading:
    try:
        count = int(pynvml.nvmlDeviceGetCount())
    except Exception as exc:  # noqa: BLE001
        return PowerReading(
            (), source, "nvmlDeviceGetCount: %s: %s" % (type(exc).__name__, exc)
        )
    clock_sm = getattr(pynvml, "NVML_CLOCK_SM", 1)
    cards: List[CardPower] = []
    for index in range(count):
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            uuid = _decode(pynvml.nvmlDeviceGetUUID(handle))
            name = _decode(pynvml.nvmlDeviceGetName(handle))
        except (
            Exception
        ):  # noqa: BLE001 -- an unreadable card is missing, it is not invented
            continue
        constraints = _call(
            pynvml, "nvmlDeviceGetPowerManagementLimitConstraints", handle
        )
        clock = _call(pynvml, "nvmlDeviceGetMaxClockInfo", handle, clock_sm)
        cards.append(
            CardPower(
                nvml_index=index,
                uuid=uuid,
                name=name,
                # power.limit = what ``nvidia-smi -pl`` sets; the same value with which
                # rate_env stamps the card rates -- compare both stamps
                # the same size.
                limit_w=_watt(
                    _call(pynvml, "nvmlDeviceGetPowerManagementLimit", handle)
                ),
                max_w=_watt(constraints[1]) if constraints else None,
                default_w=_watt(
                    _call(pynvml, "nvmlDeviceGetPowerManagementDefaultLimit", handle)
                ),
                sm_clock_max_mhz=None if clock is None else int(clock),
            )
        )
    missing = [c.label for c in cards if c.limit_w is None]
    error = (
        "NVML reports no card"
        if not cards
        else "limit unreadable on %s" % ",".join(missing) if missing else ""
    )
    return PowerReading(tuple(cards), source, error)


def _read_replay(path: str) -> PowerReading:
    try:
        with open(path) as fh:
            rows = json.load(fh)
        cards = tuple(
            CardPower(
                nvml_index=int(r["index"]),
                uuid=str(r["uuid"]),
                name=str(r["name"]),
                limit_w=_float_or_none(r.get("power_limit_w")),
                max_w=_float_or_none(r.get("power_max_w")),
                default_w=_float_or_none(r.get("power_default_w")),
                sm_clock_max_mhz=(
                    None
                    if r.get("sm_clock_max_mhz") is None
                    else int(r["sm_clock_max_mhz"])
                ),
            )
            for r in rows
        )
    except Exception as exc:  # noqa: BLE001
        return PowerReading(
            (), "replay", "Replay %s unlesbar: %s: %s" % (path, type(exc).__name__, exc)
        )
    known = cards and all(c.limit_w is not None for c in cards)
    return PowerReading(
        cards,
        "replay",
        (
            ""
            if known
            else "Replay without power fields (power_limit_w) -- the running rig is not read"
        ),
    )


def read_card_power(nvml=None) -> PowerReading:
    """Every card that NVML sees: limit, maximum, default, SM max clock.

    Read-only -- the same queries as ``nvidia-smi --query-gpu=power.limit,
    power.max_limit,power.default_limit,clocks.max.sm``. NEVER throws: an
    unreadable NVML yields a reading without limits, and every reference then
    reads as ``undatiert`` instead of ``aktuell`` -- a made-up value could pass
    itself off as fitting.

    Under ``FLLIPER_NVML_REPLAY_JSON`` (desk replay) cards AND
    limits come from the recorded rows (optional fields ``power_limit_w``,
    ``power_max_w``, ``power_default_w``, ``sm_clock_max_mhz``), never from the
    running rig: a replay with live limits would be a boot on two machines.
    ``nvml`` (a pynvml-like object) replaces the binding for tests.
    """
    if nvml is not None:
        return _read_nvml(nvml, "nvml")
    try:
        from flliper.srt.registry import nvml as _registry
    except Exception as exc:  # noqa: BLE001
        return PowerReading(
            (), "nvml", "registry.nvml: %s: %s" % (type(exc).__name__, exc)
        )
    replay = os.environ.get(_registry.ENV_NVML_REPLAY, "")
    if replay:
        return _read_replay(replay)
    try:
        with _registry.nvml_session() as pynvml:
            return _read_nvml(pynvml, "nvml")
    except Exception as exc:  # noqa: BLE001
        return PowerReading((), "nvml", "%s: %s" % (type(exc).__name__, exc))


def _fmt_w(w: Optional[float]) -> str:
    if w is None:
        return "?"
    return "%d" % round(w) if abs(w - round(w)) < 0.05 else "%.1f" % w


def launch_line(reading: PowerReading) -> str:
    """``POWER-LIMIT nvml0=230/320W nvml1=400/600W nvml2=230/320W
    sm_clock_max=nvml0:2100,nvml1:3090,nvml2:2100MHz source=nvml`` -- limit/
    maximum per card in NVML order."""
    cards = sorted(reading.cards, key=lambda c: c.nvml_index)
    if not cards:
        return "%s unknown (%s) -- no time/rate reference is datable" % (
            LAUNCH_MARKER,
            reading.error or "no card",
        )
    limits = " ".join(
        "%s=%s/%sW" % (c.label, _fmt_w(c.limit_w), _fmt_w(c.max_w)) for c in cards
    )
    clocks = ",".join(
        "%s:%s" % (c.label, "?" if c.sm_clock_max_mhz is None else c.sm_clock_max_mhz)
        for c in cards
    )
    tail = " (%s)" % reading.error if reading.error else ""
    return "%s %s sm_clock_max=%sMHz source=%s%s" % (
        LAUNCH_MARKER,
        limits,
        clocks,
        reading.source,
        tail,
    )


def state_dict(reading: PowerReading) -> Dict[str, object]:
    """Same content for ``boot_<TAG>.json`` (``BootState.power_limits``)."""
    return {
        "line": launch_line(reading),
        "source": reading.source,
        "error": reading.error,
        "cards": {
            c.label: {
                "uuid": c.uuid,
                "name": c.name,
                "limit_w": c.limit_w,
                "max_w": c.max_w,
                "default_w": c.default_w,
                "sm_clock_max_mhz": c.sm_clock_max_mhz,
            }
            for c in sorted(reading.cards, key=lambda c: c.nvml_index)
        },
    }


_RX_LAUNCH = re.compile(r"POWER-LIMIT ((?:nvml\d+=[0-9.?]+/[0-9.?]+W\s*)+)")
_RX_LAUNCH_CARD = re.compile(r"nvml(\d+)=([0-9.?]+)/([0-9.?]+)W")
_RX_ORDINAL = re.compile(r"ordinal (\d+) = nvml (\d+) (.+?) (GPU-[0-9a-fA-F-]+) total")


def limits_from_launch_log(text: str) -> Dict[int, float]:
    """``{nvml_index: W}`` from the first ``POWER-LIMIT`` row of a
    launcher log (empty: the boot is older than H57 or did not read NVML)."""
    m = _RX_LAUNCH.search(text)
    if m is None:
        return {}
    return {
        int(i): float(w)
        for i, w, _mx in _RX_LAUNCH_CARD.findall(m.group(1))
        if w != "?"
    }


def ordinal_cards_from_launch_log(text: str) -> List[Tuple[str, int, str]]:
    """``[(uuid, nvml_index, name)]`` in CUDA ordinal = P stage order,
    from the line ``NVML -> CUDA ordinal map`` of the same launcher log."""
    line = next(
        (ln for ln in text.splitlines() if "NVML -> CUDA ordinal map" in ln), ""
    )
    rows = sorted(
        (int(o), int(n), name.strip(), uuid)
        for o, n, name, uuid in _RX_ORDINAL.findall(line)
    )
    return [(uuid, n, name) for _o, n, name, uuid in rows]


# ---------------------------------------------------------------------------
# 2. the stamps and the references
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class LimitStamp:
    """The power limit of ONE card, under which a reference was measured.

    Compared by UUID -- the NVML number can wander between driver sessions;
    ``nvml_index`` only stands for printing. ``limit_w`` ``None`` =
    the reference itself does not know it (card rates without ``rate_env``)."""

    uuid: str
    nvml_index: int
    name: str
    limit_w: Optional[float]

    @property
    def label(self) -> str:
        return "nvml%d" % int(self.nvml_index)


#: The three cards of this rig, as every NF boot prints them (``NVML -> CUDA
#: ordinal map``, fnFL2x148/x160/x162/x163 identical): ordinal 0 = P stage 0 =
#: the 5090, then the 3080 by NVML number.
#: HW-GENERIC 1002: these are the PROVENANCE of the reference rig's measured
#: stamps, keyed by physical UUID on purpose -- every consumer
#: (:func:`stamp_verdict`, :func:`rates_for`) compares by UUID, so another rig
#: (even one of the same calibration classes) gets ``REFERENZ UNDATIERT`` /
#: no rates plus the named HW-UNCALIBRATED note, never a borrowed rate.
RIG_5090 =("GPU-3a000004-0000-4000-8000-000000000004", 1, "NVIDIA GeForce RTX 5090")
RIG_3080_NVML0 = (
    "GPU-5a000005-0000-4000-8000-000000000005",
    0,
    "NVIDIA GeForce RTX 3080",
)
RIG_3080_NVML2 = (
    "GPU-6a000006-0000-4000-8000-000000000006",
    2,
    "NVIDIA GeForce RTX 3080",
)


def rig_stamps(w_5090: float, w_3080: float) -> Tuple[LimitStamp, ...]:
    """The three stamps in P-stage order (5090, nvml0, nvml2)."""
    return (
        LimitStamp(*RIG_5090, float(w_5090)),
        LimitStamp(*RIG_3080_NVML0, float(w_3080)),
        LimitStamp(*RIG_3080_NVML2, float(w_3080)),
    )


#: Where the stamps know what applied. Before H57 no boot wrote its limit.
STAMP_SOURCE_400_230 = (
    "nvidia-smi 2026-09-06 22:17Z (3080 230 W, 5090 400 W) "
    "and 2026-09-24 18:55Z (same); in between only fnFL2x148 (24.09. 11:50-12:10Z) "
    "unter 525/320 W"
)
STAMP_SOURCE_525_320 = (
    "Note 24.09. 11:50Z: "
    "the 3080 went from 230 to 320 W and the 5090 from 400 to 525 W for fnFL2x148 and back "
    "afterwards -- not NVML-stamped"
)


@dataclasses.dataclass(frozen=True)
class TimedReference:
    """A time/rate reference of the planner with its power limit per card."""

    name: str
    source: str
    quantity: str
    consumer: str
    stamps: Tuple[LimitStamp, ...]
    stamp_source: str
    #: How it newly arises under the new limit -- the row tells it too.
    remeasure: str = ""


#: Each time/rate reference that the NF launcher reads in the dry run. The test
#: ``test_every_stamped_name_is_a_live_constant`` binds every name to its
#: Constant; the card-rate library is added dynamically
#: (:func:`card_library_reference`), because it carries its own stamp.
TIMED_REFERENCES: Tuple[TimedReference, ...] = (
    TimedReference(
        name="launcher.MEASURED_MS_PER_LAYER",
        source="boot bsscale 2026-09-07 (Qwen3.8-27B, cut 32,18,14, chunk 4096)",
        quantity="ms per layer and full chunk per stage",
        consumer="PP-CUT solver (timeline: anchor of the card rates, family split) and "
        "PP-CUT depth axis",
        stamps=rig_stamps(400.0, 230.0),
        stamp_source=STAMP_SOURCE_400_230,
        remeasure="a P measurement boot below the new limit, ms per layer from 'Prefill rank batch' "
        "(--pp-cut-measured-ms-per-layer)",
    ),
    TimedReference(
        name="launcher.ATTN_ANCHOR_MS",
        source="measured (0,4 s per attention layer and chunk on "
        "a 3080 at a 262144-token prefix)",
        quantity="ms per attention layer and chunk (deep anchor)",
        consumer="PP-CUT depth axis (Attention/Linear-Split)",
        stamps=rig_stamps(400.0, 230.0)[1:],
        stamp_source=STAMP_SOURCE_400_230,
        remeasure="a 262k prompt below the new limit, deepest chunk on a 3080 stage "
        "(--pp-cut-attn-anchor-ms)",
    ),
    TimedReference(
        name="wake_credit_pd_refs.REFERENCES",
        source="fnFL2x141 + fnFL2x144 + fnFL2x158 (24.09. 09:32Z / 10:25Z / 14:02Z)",
        quantity="flip leg times P->D (deposit/pause/resume/lane-ms)",
        consumer="WAKE-CREDIT (#H14) P->D: leg-ms, credit wait, timed order (the "
        "W126-refusal is a VRAM sum and stays)",
        stamps=rig_stamps(400.0, 230.0),
        stamp_source=STAMP_SOURCE_400_230,
        remeasure="a flip boot below the new limit, wake_credit_pd.pd_reference_from_logs",
    ),
)


@dataclasses.dataclass(frozen=True)
class NeutralReference:
    """A reference whose values do NOT depend on the power limit -- no stamp."""

    name: str
    source: str
    why: str
    gate: str


#: What the planner also reads and why it carries no stamp. This
#: list is the limit of it: the VRAM guards remain untouched.
LIMIT_NEUTRAL_REFERENCES: Tuple[NeutralReference, ...] = (
    NeutralReference(
        "p_card_chunk.P_CARD_REFERENCE_FNFL2",
        "fnFL2x163 + fnFL2x164 + fnFL2x165",
        "VRAM: headroom per P stage (MiB), 4 seats, co-tenant term (H59)",
        "W132",
    ),
    NeutralReference(
        "p_card_chunk.P_CARD_REFERENCE_FNFL2_X160",
        "fnFL2x160",
        "VRAM: headroom per P stage (MiB), 1 seat, historical",
        "W132",
    ),
    NeutralReference(
        "p_card_chunk.P_CARD_REFERENCE_FNFL2_X150",
        "fnFL2x146 + fnFL2x150",
        "VRAM: headroom per P stage (MiB), historical",
        "W132",
    ),
    NeutralReference(
        "launcher.P_PREFILL_TRANSIENT_SUPPORT",
        "fnFL2x118 + fnFL2x141 + fnFL2x145 + fnFL2x146 (chunk 16384; 512/4096/8192 "
        "from further boots)",
        "VRAM: chunk transient per stage (MiB)",
        "PP-CUT ACTIVATION, W131, W132",
    ),
    NeutralReference(
        "expert_residency.D_RESIDENCY_REFERENCE_FNFL2_H39",
        "fnFL2x151 + fnFL2x158",
        "VRAM: D items per rank (MiB)",
        "W122",
    ),
    NeutralReference(
        "expert_residency.D_RESIDENCY_REFERENCE_FNFL2",
        "fnFL2x98 + fnFL2x99 + fnFL2x100",
        "VRAM: D items per rank (MiB)",
        "W122",
    ),
    NeutralReference(
        "expert_residency.D_CARD_REFERENCE_FNFL2_H39",
        "fnFL2x151 + fnFL2x158",
        "VRAM: D headroom per rank (MiB)",
        "W130",
    ),
    NeutralReference(
        "expert_residency.D_CARD_REFERENCE_FNFL2",
        "fnFL2x141 + fnFL2x144",
        "VRAM: D headroom per rank (MiB)",
        "W130",
    ),
    NeutralReference(
        "wake_credit.REFERENCE_FNFL2X114D",
        "fnFL2x114d",
        "VRAM fixed point of the first wake D->P, without time",
        "W126:D->P",
    ),
    NeutralReference(
        "wake_credit_pd_refs.REFERENCES (MiB-Spalten)",
        "fnFL2x141 + fnFL2x144 + fnFL2x158",
        "VRAM: free/floor/demand/release per day",
        "W126:P->D",
    ),
    NeutralReference(
        "pp_crossing_transport.MEASURED_GBPS_BY_LANES",
        "PCIe-Messtabelle",
        "PCIe copy (copy engine, no SM clock)",
        "PP-CUT crossing prices",
    ),
)


def stamp_verdict(
    stamps: Sequence[LimitStamp], reading: Optional[PowerReading]
) -> Tuple[str, List[str]]:
    """``("aktuell"|"veraltet"|"unbekannt", Gruende)``. Veraltet wins: ONE
    card under a different limit suffices, and an unreadable neighbor does not undo a
    measured deviation."""
    live = reading.by_uuid() if reading is not None else {}
    moved: List[str] = []
    unknown: List[str] = []
    for st in stamps:
        card = live.get(st.uuid)
        label = card.label if card is not None else st.label
        if st.limit_w is None:
            unknown.append("%s: reference without stamp" % label)
        elif card is None:
            unknown.append("%s: card %s not in the reading" % (label, st.uuid))
        elif card.limit_w is None:
            unknown.append("%s: limit unreadable" % label)
        elif abs(float(card.limit_w) - float(st.limit_w)) > POWER_TOLERANCE_W:
            moved.append(
                "%s %s->%s W" % (label, _fmt_w(st.limit_w), _fmt_w(card.limit_w))
            )
    if moved:
        return "veraltet", moved
    if unknown:
        return "unbekannt", unknown
    return "aktuell", []


def _stamps_text(stamps: Sequence[LimitStamp]) -> str:
    return " ".join("%s=%sW" % (st.label, _fmt_w(st.limit_w)) for st in stamps)


def _now_text(stamps: Sequence[LimitStamp], reading: Optional[PowerReading]) -> str:
    live = reading.by_uuid() if reading is not None else {}
    out = []
    for st in stamps:
        card = live.get(st.uuid)
        out.append(
            "%s=%sW"
            % (card.label if card else st.label, _fmt_w(card.limit_w) if card else "?")
        )
    return " ".join(out)


def card_library_reference(
    reading: Optional[PowerReading],
    stage_cards: Sequence[object],
    *,
    library=None,
    path: str = "",
) -> Optional[TimedReference]:
    """The measured card-rate library, AS THE SOLVER READS IT.

    ``pp_cut_launch.ms_per_layer_from_card_library`` takes, per card name, the
    first variant with ``gemm_tflops``; its own stamp is ``rate_env``
    (``plimit_mw``). Here the same variant, its limit as
    :class:`LimitStamp` of the card the stage runs on. ``None`` if there is
    no library -- then the solver does not read it either.

    ``stage_cards``: objects with ``uuid``/``nvml_index``/``name`` (the launcher
    passes its ``Card`` list in ordinal order)."""
    if library is None:
        try:
            from flliper.srt.planner.card_rate_pass import (
                card_library_path,
                load_measured_library,
            )

            library = load_measured_library()
            path = path or card_library_path()
        except Exception:  # noqa: BLE001 -- without library no reader, no stamp
            return None
    if library is None:
        return None
    stamps: List[LimitStamp] = []
    for card in stage_cards:
        variant = None
        try:
            for cand in library.variants(str(card.name)) or ():
                if getattr(cand, "gemm_tflops", None):
                    variant = cand
                    break
        except Exception:  # noqa: BLE001
            variant = None
        if variant is None:
            # The solver falls back to the list for this card and says so.
            return None
        env = RateEnv.parse(getattr(variant, "rate_env", None))
        stamps.append(
            LimitStamp(
                str(card.uuid),
                int(card.nvml_index),
                str(card.name),
                None if env is None else env.power_limit_w,
            )
        )
    return TimedReference(
        name="card_library.json (gemm_tflops, card_rate_pass)",
        source=path or "card_rate_pass.card_library_path()",
        quantity="GEMM rate per card name (TFLOP/s)",
        consumer="PP-CUT solver (cost=MEASURED card-rate library) and PDFLIP D-OPERATING-POINTS "
        "decode-bs6",
        stamps=tuple(stamps),
        stamp_source="rate_env of the library (#584, stamped when measuring NVML)",
        remeasure="`python -m flliper.srt.planner.card_rate_pass --run` (GPU, ~30 s for three "
        "cards, book a window)",
    )


def reference_lines(
    reading: Optional[PowerReading],
    references: Sequence[TimedReference] = TIMED_REFERENCES,
    neutral: Sequence[NeutralReference] = LIMIT_NEUTRAL_REFERENCES,
) -> List[str]:
    """Per deviating reference one row ``REFERENZ VERALTET (Power-Limit <card old->new W>): <name> ...``,
    per undatable one ``REFERENZ UNDATIERT``, finally ONE sum row. Never a refusal."""
    lines: List[str] = []
    current: List[str] = []
    for ref in references:
        state, why = stamp_verdict(ref.stamps, reading)
        if state == "aktuell":
            current.append(ref.name)
            continue
        marker = STALE_MARKER if state == "veraltet" else UNDATED_MARKER
        head = (
            "Power-Limit " + ", ".join(why)
            if state == "veraltet"
            else ("Power limit unknown: " + "; ".join(why))
        )
        lines.append(
            "%s (%s): %s [%s; %s] measured at %s, now %s (stamp: %s) -- %s; affects %s. "
            "Keine Verweigerung, VRAM-Riegel unberuehrt."
            % (
                marker,
                head,
                ref.name,
                ref.source,
                ref.quantity,
                _stamps_text(ref.stamps),
                _now_text(ref.stamps, reading),
                ref.stamp_source,
                (
                    (
                        "their time values no longer describe these cards, re-measure"
                        + (": " + ref.remeasure if ref.remeasure else "")
                    )
                    if state == "veraltet"
                    else "whether it still applies cannot be checked"
                ),
                ref.consumer,
            )
        )
    lines.append(
        "%s: %d of %d time/rate references match the limit (%s); limit-neutral, without stamp "
        "(bytes/PCIe, their guards untouched): %s"
        % (
            SUMMARY_MARKER,
            len(current),
            len(references),
            ", ".join(current) or "none",
            ", ".join("%s [%s]" % (n.name, n.gate) for n in neutral),
        )
    )
    return lines


# ---------------------------------------------------------------------------
# 3. Stage rates and the cut they recommend
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class StageRates:
    """Measured compute time per P stage for ONE power limit.

    ``ms_per_chunk[s]``: median of the compute ms (``gpu-ms`` minus wait) over
    all FULL chunks (``#new-token == chunk_tokens``, ``#chunks: 1``) of the
    stage s in the reference logs, at ``stage_layers`` layers. Divided by
    the layer count that is the rate per layer; once more divided by the chunk the
    rate per layer and token. ``stamps[s]``: the card of stage s with its
    limit."""

    name: str
    source: str
    model: str
    trees: str
    fr_p: str
    stage_layers: Tuple[int, ...]
    chunk_tokens: int
    ms_per_chunk: Tuple[float, ...]
    n_chunks: Tuple[int, ...]
    stamps: Tuple[LimitStamp, ...]
    stamp_source: str

    def ms_per_layer(self) -> Tuple[float, ...]:
        return tuple(
            float(m) / float(n) for m, n in zip(self.ms_per_chunk, self.stage_layers)
        )

    def us_per_layer_token(self) -> Tuple[float, ...]:
        return tuple(1000.0 * m / float(self.chunk_tokens) for m in self.ms_per_layer())


_RX_RANK_BATCH = re.compile(
    r"\[[^\]]*?PP(\d+)\] Prefill rank batch, #new-token: (\d+), #cached-token: \d+, "
    r"#chunks: (\d+), gpu-ms: [0-9.]+ \(compute ([0-9.]+), wait [0-9.]+\)"
)


def full_chunk_compute_ms(
    texts: Iterable[str], chunk_tokens: int
) -> Dict[int, List[float]]:
    """``{PP-Stufe: [compute-ms je vollem Chunk]}`` from P logs. Partial chunks
    (last chunk of a prompt, burst packets), folded rows
    (``#chunks`` > 1) and rows without a compute/wait split do not count."""
    out: Dict[int, List[float]] = {}
    for text in texts:
        for m in _RX_RANK_BATCH.finditer(text):
            if int(m.group(2)) != int(chunk_tokens) or int(m.group(3)) != 1:
                continue
            out.setdefault(int(m.group(1)), []).append(float(m.group(4)))
    return out


def stage_rates_from_logs(
    p_logs: Sequence[str],
    *,
    name: str,
    source: str,
    model: str,
    trees: str,
    fr_p: str,
    stage_layers: Sequence[int],
    chunk_tokens: int,
    stamps: Sequence[LimitStamp],
    stamp_source: str,
) -> StageRates:
    """The set from the P-logs of the reference boots; ``ValueError`` if a
    stage has no full chunk (then there is no rate for it)."""
    per = full_chunk_compute_ms(p_logs, chunk_tokens)
    n = len(stage_layers)
    if len(stamps) != n:
        raise ValueError("%s: %d stamps for %d stages" % (name, len(stamps), n))
    empty = [s for s in range(n) if not per.get(s)]
    if empty:
        raise ValueError(
            "%s: no full %d-token chunk on stage(s) %s"
            % (name, chunk_tokens, empty)
        )
    return StageRates(
        name=name,
        source=source,
        model=model,
        trees=trees,
        fr_p=fr_p,
        stage_layers=tuple(int(x) for x in stage_layers),
        chunk_tokens=int(chunk_tokens),
        ms_per_chunk=tuple(round(statistics.median(per[s]), 1) for s in range(n)),
        n_chunks=tuple(len(per[s]) for s in range(n)),
        stamps=tuple(stamps),
        stamp_source=stamp_source,
    )


NF_MODEL = "Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist"

#: 400/230 W -- the limit since 06.09. at the latest. Derived from
#: :func:`stage_rates_from_logs` from the P logs of fnFL2x160 (76ce5580d4,
#: 97k + 259441 tokens), fnFL2x162 (7517ff598d) and fnFL2x163 (ce1dac1984, 97k +
#: Burst), all cut 29,11,8, chunk 16384; fixture
#: ``test/registered/unit/pdflip/fixtures/power_limit_h57/`` (literal
#: 'Prefill rank batch' rows), the test ties the numbers to that.
STAGE_RATES_FNFL2 = StageRates(
    name="P_STAGE_RATES_FNFL2",
    source="fnFL2x160 + fnFL2x162 + fnFL2x163",
    model=NF_MODEL,
    trees="76ce5580d4 / 7517ff598d / ce1dac1984",
    fr_p="0.332,0.605,0.39 (x160) / 0.36,0.64,0.39 (x162, x163); PP2 after the H25-Draft-Posten 0.734",
    stage_layers=(29, 11, 8),
    chunk_tokens=16384,
    ms_per_chunk=(3868.1, 3810.3, 2303.6),
    n_chunks=(30, 30, 30),
    stamps=rig_stamps(400.0, 230.0),
    stamp_source=STAMP_SOURCE_400_230,
)

#: 525/320 W -- fnFL2x148 (1d95257feb, x146 form, 97k prompt), same
#: Derivation. Other residency than the 400/230 set (FR_P 0.26/0.45), hence
#: never priced against it: each entry only recommends for its own limit.
#: ``fr_p`` names, as with every sentence, the ARM value (--pp-cut-expert-device-
#: fraction), so that the row can place it next to that of the running boat.
STAGE_RATES_FNFL2_X148 = StageRates(
    name="P_STAGE_RATES_FNFL2_X148",
    source="fnFL2x148",
    model=NF_MODEL,
    trees="1d95257feb",
    fr_p="0.26,0.45,0.39; PP2 after the H25 draft item 0.734",
    stage_layers=(29, 11, 8),
    chunk_tokens=16384,
    ms_per_chunk=(3476.3, 3792.9, 2072.9),
    n_chunks=(5, 5, 5),
    stamps=rig_stamps(525.0, 320.0),
    stamp_source=STAMP_SOURCE_525_320,
)

STAGE_RATES: Tuple[StageRates, ...] = (STAGE_RATES_FNFL2, STAGE_RATES_FNFL2_X148)


def _csv(values: Iterable) -> str:
    return ",".join(str(int(v)) for v in values)


def _compositions(total: int, parts: int):
    if parts == 1:
        yield (total,)
        return
    for first in range(1, total - parts + 2):
        for rest in _compositions(total - first, parts - 1):
            yield (first,) + rest


def attention_per_stage(
    is_full_attention: Sequence[bool], cut: Sequence[int]
) -> Tuple[int, ...]:
    """Full-attention layers per stage of a contiguous cut --
    the number that ``--pp-attn-stage-ratio`` must state for this cut."""
    out, start = [], 0
    for n in cut:
        out.append(sum(1 for f in is_full_attention[start : start + int(n)] if f))
        start += int(n)
    return tuple(out)


def balanced_cut(
    ms_per_layer: Sequence[float],
    is_full_attention: Sequence[bool],
    pinned: Optional[Sequence[int]] = None,
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[float, ...]]:
    """The contiguous cut with the smallest clock ``max_s(L_s x
    ms_s)``, each stage with at least one full-attention layer (otherwise
    its KV pool is empty, ``derive_pp_layer_split`` refuses it). Tie:
    the cut that moves the fewest layers away from the pinned one."""
    n_layers, n_stages = len(is_full_attention), len(ms_per_layer)
    best = None
    for cut in _compositions(n_layers, n_stages):
        attn = attention_per_stage(is_full_attention, cut)
        if min(attn) < 1:
            continue
        stage_ms = tuple(float(n) * float(m) for n, m in zip(cut, ms_per_layer))
        moved = (
            sum(abs(a - b) for a, b in zip(cut, pinned))
            if pinned is not None and len(pinned) == n_stages
            else 0
        )
        key = (round(max(stage_ms), 6), moved, cut)
        if best is None or key < best[0]:
            best = (key, cut, attn, stage_ms)
    if best is None:
        raise ValueError(
            "no split of %d layers on %d stages gives each stage "
            "an attention layer" % (n_layers, n_stages)
        )
    return best[1], best[2], best[3]


def _stage_limits_text(
    stage_cards: Sequence[object], reading: Optional[PowerReading]
) -> str:
    live = reading.by_uuid() if reading is not None else {}
    out = []
    for card in stage_cards:
        cp = live.get(str(card.uuid))
        out.append(
            "nvml%d=%sW"
            % (int(card.nvml_index), _fmt_w(cp.limit_w) if cp is not None else "?")
        )
    return " ".join(out)


def _foreign_cards_note(
    stage_cards: Sequence[object], rates: Sequence[StageRates]
) -> str:
    """HW-GENERIC 1002: when the stage cards are not the cards ANY rate set
    was measured on (UUID per stage -- the stamps are per physical card, so a
    rate set is never carried to another card, not even one of the same
    class), say so by name: the miss is UNCALIBRATED hardware, not a moved
    power limit. Empty when some rate set names exactly these cards."""
    uuids = [str(getattr(c, "uuid", "") or "") for c in stage_cards]
    if any([st.uuid for st in r.stamps] == uuids for r in rates):
        return ""
    try:
        from flliper.srt.pdflip.card_identity import CODE_UNCALIBRATED, class_label

        labels = ", ".join(class_label(c) for c in stage_cards)
    except Exception:  # noqa: BLE001 -- the note is advisory, the line never refuses
        CODE_UNCALIBRATED, labels = "HW-UNCALIBRATED", "?"
    return (
        " %s: the stage rates were measured on other cards (%s); this boot's stages "
        "run on [%s]. No rate is carried over to them; measure them on this rig "
        "(pinned-cut boot, then `python -m flliper.srt.planner.power_limit --p-log ... "
        "--launch-log ...`)."
        % (
            CODE_UNCALIBRATED,
            "; ".join(
                "%s: %s" % (r.name, ",".join(st.uuid for st in r.stamps)) for r in rates
            ),
            labels,
        )
    )


def rates_for(
    reading: Optional[PowerReading],
    stage_cards: Sequence[object],
    model_name: str,
    rates: Sequence[StageRates] = STAGE_RATES,
) -> Optional[StageRates]:
    """The record of this model, whose stage s ran on the SAME card (UUID) under
    the SAME limit as here; otherwise ``None``."""
    uuids = [str(c.uuid) for c in stage_cards]
    for r in rates:
        if r.model != model_name or len(r.stamps) != len(uuids):
            continue
        if [st.uuid for st in r.stamps] != uuids:
            continue
        if stamp_verdict(r.stamps, reading)[0] == "aktuell":
            return r
    return None


def rate_cut_line(
    reading: Optional[PowerReading],
    *,
    stage_cards: Sequence[object],
    model_name: str,
    is_full_attention: Sequence[bool],
    pinned: Optional[Sequence[int]],
    chunk_tokens: int,
    fr_p: str = "",
    rates: Sequence[StageRates] = STAGE_RATES,
) -> str:
    """The ONE row ``PP-CUT RATEN-SCHNITT``: the cut from measured
    stage rates for the CURRENT power limit, or "no rates for
    <Limit>, cut stays pinned". Only computes; whoever reads the row
    decides -- nothing here changes the cut the boot drives."""
    head = "%s (H57)" % CUT_MARKER
    pin_txt = _csv(pinned) if pinned else "(none, the solver chooses)"
    stay = (
        "cut stays pinned (%s)" % pin_txt
        if pinned
        else "cut stays with the solver"
    )
    own = [r for r in rates if r.model == model_name]
    if not own:
        return (
            "%s ENTFAELLT: the stage rates are measured on %s, this boot runs %s; %s."
            % (
                head,
                ", ".join(sorted({r.model for r in rates})) or "nothing",
                model_name,
                stay,
            )
        )
    now = _stage_limits_text(stage_cards, reading)
    match = rates_for(reading, stage_cards, model_name, own)
    if match is None:
        why = (
            " (Power limit unknown: %s)"
            % ((reading.error if reading is not None else "") or "no reading")
            if reading is None or not reading.known
            else ""
        )
        return (
            "%s: no rates for %s%s, %s. Measured are: %s. Rates for a new limit: "
            "run a boot with a pinned cut, then `python -m "
            "flliper.srt.planner.power_limit --p-log <P.log> --launch-log <front.log>` and the "
            "Add entry in power_limit.STAGE_RATES.%s"
            % (
                head,
                now,
                why,
                stay,
                "; ".join(
                    "%s at %s (%s)" % (r.name, _stamps_text(r.stamps), r.source)
                    for r in own
                ),
                _foreign_cards_note(stage_cards, own),
            )
        )
    per_layer = match.ms_per_layer()
    per_token = match.us_per_layer_token()
    try:
        cut, attn, stage_ms = balanced_cut(per_layer, is_full_attention, pinned)
    except ValueError as exc:
        # A row computes, it never refuses: without a realizable cut
        # the recommendation is dropped with reason.
        return "%s ENTFAELLT: %s; %s." % (head, exc, stay)
    cadence = max(stage_ms)
    if pinned and len(pinned) == len(per_layer):
        pin_ms = [float(n) * m for n, m in zip(pinned, per_layer)]
        pin_attn = attention_per_stage(is_full_attention, pinned)
        pin_txt_full = "pinned %s attn %s -> %s ms, clock %.0f ms" % (
            _csv(pinned),
            _csv(pin_attn),
            "/".join("%.0f" % x for x in pin_ms),
            max(pin_ms),
        )
        delta = (
            " (%+.1f %%)" % (100.0 * (cadence - max(pin_ms)) / max(pin_ms))
            if max(pin_ms)
            else ""
        )
    else:
        pin_txt_full, delta = "no pinned cut", ""
    verdict = (
        "recommended = pinned: the cut is balanced for this limit"
        if pinned and tuple(int(x) for x in pinned) == tuple(cut)
        else "NOT applied (no re-cut): the cut stays the arm variable PP_RATIO "
        "(--pp-stage-ratio); take over with PP_RATIO=%s PP_ATTN_RATIO=%s (PP_ATTN_RATIO "
        "is not a second choice, but the attention number of this cut -- without it "
        "follows the W40-refusal of the pair)" % (_csv(cut), _csv(attn))
    )
    chunk_note = (
        ""
        if int(chunk_tokens) == int(match.chunk_tokens)
        else " This boot chunks %d instead of %d: the stage ratio holds approximately, the "
        "base cost per forward does not." % (int(chunk_tokens), int(match.chunk_tokens))
    )
    return (
        "%s Power-Limit %s = rates %s (%s, cut %s, chunk %d, FR_P %s): full chunk compute "
        "%s ms (median over %s) = %s ms per layer = %s us per layer and token; %s; recommended "
        "%s attn %s -> %s ms, clock %.0f ms%s. %s. Limit: the rates apply at the residency of the "
        "reference (this boot FR_P %s); more layers at one stage lower there the "
        "Expert residency -- whether the cards carry the cut, the dry run says so with the new "
        "PP_RATIO (#140, W132, W126), not this line.%s"
        % (
            head,
            now,
            match.name,
            match.source,
            _csv(match.stage_layers),
            match.chunk_tokens,
            match.fr_p,
            "/".join("%.1f" % x for x in match.ms_per_chunk),
            "/".join(str(n) for n in match.n_chunks),
            "/".join("%.1f" % x for x in per_layer),
            "/".join("%.2f" % x for x in per_token),
            pin_txt_full,
            _csv(cut),
            _csv(attn),
            "/".join("%.0f" % x for x in stage_ms),
            cadence,
            delta,
            verdict,
            fr_p or "?",
            chunk_note,
        )
    )


# ---------------------------------------------------------------------------
# 4. new rates from a boot (CLI)
# ---------------------------------------------------------------------------


def stage_rates_from_boot(
    p_log_text: str,
    launch_log_text: str,
    *,
    name: str,
    source: str,
    model: str = NF_MODEL,
    trees: str = "?",
    fr_p: str = "?",
    stage_layers: Optional[Sequence[int]] = None,
    chunk_tokens: int = 16384,
) -> StageRates:
    """A set from ONE boot starting at H57: rates from the P log, stamps from the
    ``POWER-LIMIT`` and the ``NVML -> CUDA ordinal map`` line of its
    launcher log (``<base>.front.log``). ``ValueError`` without a POWER-LIMIT line:
    a boot that did not write its limit stamps no rate.
    """
    limits = limits_from_launch_log(launch_log_text)
    cards = ordinal_cards_from_launch_log(launch_log_text)
    if not limits or not cards:
        raise ValueError(
            "%s: Launcher log without POWER-LIMIT or NVML-ordinal line -- the boot is "
            "older than H57, its limit is not occupied" % name
        )
    if stage_layers is None:
        m = re.search(r"REALIZED layer split \[([0-9, ]+)\]", launch_log_text)
        if m is None:
            raise ValueError(
                "%s: no 'REALIZED layer split' in the Launcher log; specify --layers"
                % name
            )
        stage_layers = [int(x) for x in m.group(1).split(",")]
    missing = [n for _u, n, _name in cards if n not in limits]
    if missing:
        raise ValueError(
            "%s: POWER-LIMIT line without limit for nvml%s" % (name, missing)
        )
    stamps = [LimitStamp(u, n, nm, limits[n]) for u, n, nm in cards]
    return stage_rates_from_logs(
        [p_log_text],
        name=name,
        source=source,
        model=model,
        trees=trees,
        fr_p=fr_p,
        stage_layers=stage_layers,
        chunk_tokens=chunk_tokens,
        stamps=stamps,
        stamp_source="POWER-LIMIT row of the boot (NVML, H57)",
    )


def _main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        prog="python -m flliper.srt.planner.power_limit",
        description="Print stage rates of a boot (from H57) as a StageRates set.",
    )
    ap.add_argument("--p-log", required=True, help="P-Log des Boots (.P.log)")
    ap.add_argument(
        "--launch-log", required=True, help="Launcher-Log desselben Boots (.front.log)"
    )
    ap.add_argument("--name", default="P_STAGE_RATES_NEU")
    ap.add_argument("--source", default="")
    ap.add_argument("--chunk", type=int, default=16384)
    ap.add_argument(
        "--layers", default="", help="Split, otherwise from 'REALIZED layer split'"
    )
    ap.add_argument("--fr-p", default="?")
    ap.add_argument("--trees", default="?")
    args = ap.parse_args(list(argv) if argv is not None else None)
    with open(args.p_log, errors="replace") as fh:
        p_text = fh.read()
    with open(args.launch_log, errors="replace") as fh:
        l_text = fh.read()
    rates = stage_rates_from_boot(
        p_text,
        l_text,
        name=args.name,
        source=args.source or os.path.basename(args.p_log),
        trees=args.trees,
        fr_p=args.fr_p,
        chunk_tokens=args.chunk,
        stage_layers=[int(x) for x in args.layers.split(",")] if args.layers else None,
    )
    print(repr(rates))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
