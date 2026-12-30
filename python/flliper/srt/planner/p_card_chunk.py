# SPDX-License-Identifier: Apache-2.0
"""fnFL2 H41 -- the P card per stage as a function of the chunk (task #114).

THE FINDING. fnFL2x121/x122 (24.09.) booted the 5090 stage (PP0) with residency
0.45 and 0.40 at chunk 16384, the dry run said FITS, and both died in the
FIRST chunk forward with CUDA-OOM ("Tried to allocate 320.00 MiB ... 28.81 MiB
is free", x122 384/148.81). The solver did not know the chunk at any place at
which the CARD is decided:

* ``pp_cut.solve_expert_fraction_per_stage`` (the #140 edge) computes
  ``layers x (dense + row x buffer) + reserve <= budget`` with ``reserve`` =
  KV alone (#156); activation and chunk are missing ("the upper bound leaves
  NOTHING for KV, draft and activations");
* ``PhasePoolModel.activation_reserve_mib`` (since #114 the chunk item) is
  ONE scalar for all stages and only decides the KV token count -- with
  ``--max-total-tokens 262144`` the KV pool takes 262144 x cell, the rest of the
  budget is left over, and nothing refuses a residency;
* the budget itself is not the card: ``measured free`` lies 4-7 GiB above
  ``rest`` (``unaccounted=+4.150`` x121, ``+7.38`` x146), and what fills the card
  is in no budget item (private graph pools, the general
  cache, the occupancy that grows with the context).

THE BALANCE, per P stage s (torch view, MiB; the same as H33 for D)::

    Kopfraum_s = cap - peak - privat_frei             (PDFLIP-GRAPH-POOL)
    Kopfraum_s(f, c) = K0_s - Puffer_s(f) x L_s x row - KV_s - T_s(c) - Draft_s
                       >= near-OOM (corridor_guard.NEAR_OOM_MIB = 400)

with ``K0_s`` = the measured headroom of the binding point of a reference
boot, normalized to an EMPTY buffer, NO KV, NO chunk transient and no
draft on P (the minimum over the reference boots). ``T_s(c)`` is the
transient of the chunk forward (``[vram-peak]``: allocator peak minus
allocated), MEASURED at support points and linearly interpolated in between;
outside the support points it is refused (W131), never extrapolated. No
reserve, no hand pin: every term is a measurement or the geometry of the
checkpoint.

H59 (fnFL2x164, 4 seats, FR_P 0.410/0.712 = the H41d edge, PP0 dead in the
fourth chunk): not the transient (in the planner definition 3663/3264/3263
MiB, below the support points -- H55's ``transient_mib`` is ``peak - start``
and contains what the chunk leaves behind, see :class:`ChunkWindow`) and
not the seats (1 -> 4 seats: +3 MiB allocated, -3 privat_frei), but the
ROOMMATE: ``cap`` contains the sleeping D rank of the same card, and that
held 84 MiB more in x164's first flip than in the reference x160 and grows
over the flips up to 2004 MiB (x165). The card therefore books the measured
roommate high-water mark against the state at the reference point, the reference carries
its seats as a form key, and the built-in reference is the 4-seat
form (x163 + x164 + x165).

Pure (no torch): the launcher computes it without CUDA.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import msgspec

from flliper.srt.name_compat import tolerant_compile
from flliper.srt.planner import expert_layer_rows as _elr

MIB = float(1 << 20)
GIB_IN_MIB = 1024.0

#: The dry-run rows. ONE prefix per row type, so that ``grep -c`` counts.
ACTIVATION_MARKER = "PP-CUT ACTIVATION"
CARD_MARKER = "PP-CUT P-KARTE"

#: Chunk outside the measured support points: not a number, but a refusal.
UNMEASURED_CODE = "W131 PdFlipPChunkTransientUnmeasured"
#: The card of a P-stage dies in the chunk forward (x121/x122).
CARD_REFUSAL_CODE = "W132 PdFlipPCardChunkOom"
#: a cut that neither a reference of THIS cut nor the re-cut
#: of the measured reference can compute (geometry unknown). Applies to the
#: P-card and both wake credit guards: no guard falls away silently.
RECUT_REFUSAL_CODE = "W167 PdFlipPCutRecutRefused"
#: ONE prefix for the rows of the recut (P-CARD, D->P, P->D).
RECUT_MARKER = "PP-CUT RECUT"

#: ``corridor_guard.NEAR_OOM_MIB`` (bound per test): "one allocation from
#: death, a stopper in any phase". Mirrored here, because corridor_guard torch
#: pulls and the solver has to run without CUDA.
NEAR_OOM_MIB = 400.0

#: Resolution of the ``[vram-peak]`` row (GiB with two digits).
VRAM_PEAK_PRECISION_MIB = 0.005 * GIB_IN_MIB

#: The stage prints a new high-water mark only once it has the last
#: PRINTED exceeds around this step (``vram_family_census.
#: PEAK_HIGHWATER_STEP_GIB``): the measured binding point can go up to this
#: amount lie BELOW the true one. Printed, not deducted (no reserve).
HIGHWATER_STEP_MIB = 0.25 * GIB_IN_MIB


class PChunkUnmeasured(ValueError):
    """W131: a chunk outside the measured support points."""


class PCutRecutRefused(ValueError):
    """W167: the planned cut cannot be converted from the measured reference
    (stage count, layer sum or layer types unknown)."""


def split_text(split: Sequence[int]) -> str:
    return ",".join(str(int(x)) for x in split)


def stage_kind_counts(layer_kinds: Sequence[str], split: Sequence[int]
                      ) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """``(Attention-Layer, lineare Layer)`` per stage of a cut, from the
    ``layer_types`` of the checkpoint (``full_attention`` = attention)."""
    attn, lin, b = [], [], 0
    for n in split:
        a = sum(1 for k in layer_kinds[b:b + int(n)] if str(k) == "full_attention")
        attn.append(a)
        lin.append(int(n) - a)
        b += int(n)
    return tuple(attn), tuple(lin)


def recut_check(ref_split: Sequence[int], split: Sequence[int],
                layer_kinds: Optional[Sequence[str]], what: str) -> None:
    """The reshaping is only defined for the same stage count and the same layer sum,
    and only with the layer types of the checkpoint; otherwise W167."""
    ref_split = [int(x) for x in ref_split]
    split = [int(x) for x in split]
    why = []
    if len(ref_split) != len(split):
        why.append("Stage number %d against %d of the reference" % (len(split), len(ref_split)))
    if sum(ref_split) != sum(split):
        why.append("Layer sum %d against %d of the reference" % (sum(split), sum(ref_split)))
    if any(n <= 0 for n in split):
        why.append("empty stage in the cut %s" % split_text(split))
    if not layer_kinds:
        why.append("Layer types of the checkpoint unknown")
    elif len(layer_kinds) != sum(split):
        why.append("%d layer types for %d layers" % (len(layer_kinds), sum(split)))
    if why:
        raise PCutRecutRefused(
            "%s: %s -- Cut %s is not convertible from the reference (Cut %s): %s. "
            "Give boots of THIS cut as reference or run the measured cut."
            % (RECUT_REFUSAL_CODE, what, split_text(split), split_text(ref_split), "; ".join(why)))


class PCardFormUnmeasured(ValueError):
    """H59: the boot runs more seats than the reference measured -- the
    balance is dropped with names (no number from another form).

    H92c: unless the mamba term is computable (slots of this boot AND the
    reference known, price per slot and stage given) -- then the
    card computes the form, and its row names the remaining seat terms as unmeasured."""


# ---------------------------------------------------------------------------
# 1. the transient as a function of the chunk
# ---------------------------------------------------------------------------


class TransientPoint(msgspec.Struct, frozen=True, kw_only=True):
    """A measured support point: the transient per stage at ``chunk``."""

    chunk: int
    #: ``max(peak - allocated)`` over the ``[vram-peak]`` lines of the full
    #: Chunks, MiB per stage; the maximum over the boots of this point.
    mib: Tuple[float, ...]
    source: str


class TransientSupport(msgspec.Struct, frozen=True, kw_only=True):
    model: str
    points: Tuple[TransientPoint, ...]

    @property
    def chunks(self) -> Tuple[int, ...]:
        return tuple(p.chunk for p in self.points)

    @property
    def n_stages(self) -> int:
        return len(self.points[0].mib) if self.points else 0


_STAGE = r"\[(?:[0-9-]+ [0-9:]+ )?PP(\d+)\]"
_RX_PEAK = re.compile(
    _STAGE + r" \[vram-peak\] (\S+) \((-?\d+) rows\): allocator peak since pools "
    r"([0-9.]+) GiB, allocated now ([0-9.]+), reserved ([0-9.]+), card free "
    r"([0-9.]+) of ([0-9.]+) GiB"
)
_RX_CHUNK = re.compile(
    _STAGE + r" max_total_num_tokens=(\d+), chunked_prefill_size=(-?\d+)"
    r"(?:, max_prefill_tokens=-?\d+, max_running_requests=(\d+))?"
)
#: The timestamp of a rank row (P like D), for the mapping chunk-0-point
#: <-> sleep state of the roommate (H59).
_RX_TS = re.compile(r"^\[([0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:]{8}) ")
_RX_BUFFER = re.compile(
    _STAGE + r" MoE expert-offload active on layer \d+: (\d+)/(\d+) experts "
    r"resident \+ (\d+) scratch \(buffer=(\d+), fraction=([0-9.]+)\)"
)
_RX_CELL = re.compile(_STAGE + r" KV pool sizing: available_bytes=\d+ .*?cell_size=(\d+),")
#: H92c: the Mamba slots that the boot has allocated (after MIN-sync and cap).
_RX_MAMBA = re.compile(_STAGE + r" Mamba Cache is allocated\. max_mamba_cache_size: (\d+),")
_DRAFT_ON_P = "draft pp group built"


def observe_p_log(text: str) -> Dict[str, Dict[int, object]]:
    """What a P log per stage says about chunk, buffer, KV and transient."""
    chunk: Dict[int, int] = {}
    tokens: Dict[int, int] = {}
    seats: Dict[int, int] = {}
    buffer: Dict[int, int] = {}
    experts: Dict[int, int] = {}
    fraction: Dict[int, float] = {}
    cell: Dict[int, int] = {}
    transient: Dict[int, float] = {}
    mamba: Dict[int, int] = {}
    for line in text.splitlines():
        m = _RX_CHUNK.search(line)
        if m:
            s = int(m.group(1))
            tokens[s] = int(m.group(2))
            chunk[s] = int(m.group(3))
            if m.group(4) is not None:
                seats[s] = int(m.group(4))
            continue
        m = _RX_BUFFER.search(line)
        if m:
            s = int(m.group(1))
            if s not in buffer:
                buffer[s] = int(m.group(5))
                experts[s] = int(m.group(3))
                fraction[s] = float(m.group(6))
            continue
        m = _RX_CELL.search(line)
        if m:
            cell.setdefault(int(m.group(1)), int(m.group(2)))
            continue
        m = _RX_MAMBA.search(line)
        if m:
            mamba.setdefault(int(m.group(1)), int(m.group(2)))
            continue
        m = _RX_PEAK.search(line)
        if m:
            s = int(m.group(1))
            rows = int(m.group(3))
            # Only the FULL chunk: a remainder chunk or a decode point is
            # not the transient of this width.
            if s in chunk and rows != chunk[s]:
                continue
            t = (float(m.group(4)) - float(m.group(5))) * GIB_IN_MIB
            transient[s] = max(transient.get(s, 0.0), t)
    return {
        "chunk": chunk,
        "tokens": tokens,
        "seats": seats,
        "buffer": buffer,
        "experts": experts,
        "fraction": fraction,
        "cell": cell,
        "transient": transient,
        "mamba_slots": mamba,
        "draft_on_p": {0: _DRAFT_ON_P in text},
    }


def transient_support_from_logs(
    boots: Sequence[Tuple[str, str]], *, n_stages: int, model: str
) -> TransientSupport:
    """The support points from P logs MEASURED (``boots`` = (name, text)).

    Per boot: the chunk (all stages equal, otherwise no point) and per stage the
    maximum of ``peak - allocated`` over the ``[vram-peak]`` lines of the
    full chunk. Per chunk the maximum over the boots (conservative, as H8
    does with the maximum of the items). A boot missing a stage yields no
    point -- a missing stage is not zero.
    """
    acc: Dict[int, Tuple[List[float], List[str]]] = {}
    for name, text in boots:
        obs = observe_p_log(text)
        chunks = {obs["chunk"].get(s) for s in range(n_stages)}
        if len(chunks) != 1 or None in chunks:
            continue
        c = int(next(iter(chunks)))
        tr = obs["transient"]
        if any(s not in tr for s in range(n_stages)):
            continue
        vals, names = acc.setdefault(c, ([0.0] * n_stages, []))
        for s in range(n_stages):
            vals[s] = max(vals[s], float(tr[s]))
        names.append(name)
    if not acc:
        raise ValueError(
            "no P Transiente (transient) in %s: no boot with [vram-peak] on all %d stages"
            % ([b[0] for b in boots], n_stages)
        )
    return TransientSupport(
        model=model,
        points=tuple(
            TransientPoint(
                chunk=c,
                mib=tuple(round(v, 1) for v in acc[c][0]),
                source="+".join(acc[c][1]),
            )
            for c in sorted(acc)
        ),
    )


#: The measured support points of the Next-Flash-P group (cut 29,11,8),
#: derived from :func:`transient_support_from_logs` from the P logs under
#: $FLLIPER_RIG_ROOT/evidence-665-f1 (the same rows lie as fixture under
#: test/registered/unit/pdflip/fixtures/p_card_h41/; the test
#: ``test_the_shipped_support_is_the_logs_own_measurement`` binds them).
#: GiB from the rows, per point the maximum over the boots:
#:
#:   chunk    PP0 (5090)  PP1 (3080)  PP2 (3080)   Boots
#:     512      0.13        0.13        0.13       x130, x134
#:    4096      0.92        0.82        0.85       x12, x14, x101, x107
#:    8192      1.82        1.63        1.60       x113, x116
#:   16384      3.61        3.21        3.19       x118, x141, x145, x146
#:
#: CORRECTION (add357d7c2): PP2 at 16384 is 3.19 GiB, not 2.43.
#: On PP2 a chunk with draft on P prints TWO extend rows (target-forward
#: 13.09 - 9.91 = 3.18 GiB, after that the draft forward after a peak reset
#: 12.34 - 9.91 = 2.43 GiB, fnFL2x118); read the second. In
#: the H25 form (no draft on P) measures PP2 further 3.18 (x145/x146).
P_TRANSIENT_SUPPORT_FNFL2 = TransientSupport(
    model="Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist",
    points=(
        TransientPoint(chunk=512, mib=(133.1, 133.1, 133.1),
                       source="fnFL2x130+fnFL2x134"),
        TransientPoint(chunk=4096, mib=(942.1, 839.7, 870.4),
                       source="fnFL2x12+fnFL2x14+fnFL2x101+fnFL2x107"),
        TransientPoint(chunk=8192, mib=(1863.7, 1669.1, 1638.4),
                       source="fnFL2x113+fnFL2x116"),
        TransientPoint(chunk=16384, mib=(3696.6, 3287.0, 3266.6),
                       source="fnFL2x118+fnFL2x141+fnFL2x145+fnFL2x146"),
    ),
)


#: H59: die H55-Fensterzeile eines Chunks (``PDFLIP-VRAM-PEAK ... phase=chunk``).
_RX_H55_CHUNK = tolerant_compile(
    _STAGE + r" PDFLIP-VRAM-PEAK rank=\d+ phase=chunk rows=(\d+) n=\d+ .*?"
    r"peak_allocated_mib=(\d+) peak_reserved_mib=(\d+) start_allocated_mib=(\d+) "
    r"transient_mib=(-?\d+) allocated_mib=(\d+) reserved_mib=(\d+) "
    r"card_free_start_mib=(\d+) card_free_mib=(\d+)"
)


class ChunkWindow(msgspec.Struct, frozen=True, kw_only=True):
    """An H55 chunk window of a P stage, MiB (torch view).

    TWO TRANSIENTS, ONE WINDOW (H59). H55 prints ``transient_mib = peak -
    start_allocated``; the planner transient ``T_s(chunk)`` is ``peak -
    allocated NACH dem Chunk`` ([vram-peak], :func:`observe_p_log`). The
    difference is ``persist = allocated_nach - start``: what the chunk
    leaves behind (the chunk output in the PP flight, up to 3 chunks, then
    constant) -- in the planner it stands as chunk GROWTH, not in T. fnFL2x164
    chunk 0: 4074 = 3663 + 411 (PP0), 3914 = 3265 + 649 (PP1), 3914 = 3263 +
    651 (PP2); the "377/627/647 MiB larger transient" is exactly this
    ``persist`` minus the 34/22/4 MiB that x164 lay BELOW the support point.
    """

    stage: int
    rows: int
    peak_mib: float
    peak_reserved_mib: float
    start_mib: float
    end_mib: float
    reserved_mib: float
    card_free_mib: float

    @property
    def transient_h55_mib(self) -> float:
        return self.peak_mib - self.start_mib

    @property
    def transient_planner_mib(self) -> float:
        return self.peak_mib - self.end_mib

    @property
    def persist_mib(self) -> float:
        return self.end_mib - self.start_mib

    @property
    def cap_mib(self) -> float:
        """card free + reserved am Fensterende (die ``cap`` von PDFLIP-GRAPH-POOL)."""
        return self.card_free_mib + self.reserved_mib


def chunk_windows(text: str) -> Dict[int, List[ChunkWindow]]:
    """The H55 chunk windows per P-stage, in log order."""
    out: Dict[int, List[ChunkWindow]] = {}
    for line in text.splitlines():
        m = _RX_H55_CHUNK.search(line)
        if not m:
            continue
        s = int(m.group(1))
        out.setdefault(s, []).append(
            ChunkWindow(
                stage=s,
                rows=int(m.group(2)),
                peak_mib=float(m.group(3)),
                peak_reserved_mib=float(m.group(4)),
                start_mib=float(m.group(5)),
                end_mib=float(m.group(7)),
                reserved_mib=float(m.group(8)),
                card_free_mib=float(m.group(10)),
            )
        )
    return out


#: die the sequences in the chunk (``#969N ADMIT ... bs=N``) and all requests
#: of the chunk with start/end (``#969 EXTENT ... reqs=[('rid', start, end, ...)``).
_RX_ADMIT_BS = re.compile(_STAGE + r" #969N ADMIT .*? bs=(\d+)")
_RX_EXTENT_REQS = re.compile(_STAGE + r" #969 EXTENT n=\d+ fwd=\d+ reqs=\[(.*)\]")
_RX_EXTENT_REQ = re.compile(r"\('([^']*)', (\d+), (\d+), \d+, \d+\)")


class SeqWindow(msgspec.Struct, frozen=True, kw_only=True):
    """a H55 chunk window with its load (sequences in the chunk), its
    depth and its base level (allocated after the chunk) against the first
    single-sequence chunk-0 of the stage in the same boot (``persist_mib``)."""

    stage: int
    seqs: int
    #: Request instance (rid#n; a new start at 0 is a new instance),
    #: only set for a single sequence in the chunk
    inst: str
    chunk_index: int
    rows: int
    depth: int
    peak_mib: float
    end_mib: float
    persist_mib: Optional[float]
    t: str = ""

    @property
    def transient_planner_mib(self) -> float:
        return self.peak_mib - self.end_mib


def seq_windows(text: str, chunk: int) -> Dict[int, List[SeqWindow]]:
    """The H55 chunk windows per stage with sequence number (last ``#969N ADMIT``
    of the stage before; without row 1), request instance and depth (last ``#969
    EXTENT`` of the stage before; without row no window)."""
    c = max(1, int(chunk))
    seqs: Dict[int, int] = {}
    ext: Dict[int, List[Tuple[str, int, int]]] = {}
    inst_n: Dict[Tuple[int, str], int] = {}
    base: Dict[int, float] = {}
    out: Dict[int, List[SeqWindow]] = {}
    for line in text.splitlines():
        m = _RX_ADMIT_BS.search(line)
        if m:
            seqs[int(m.group(1))] = int(m.group(2))
            continue
        m = _RX_EXTENT_REQS.search(line)
        if m:
            s = int(m.group(1))
            reqs = []
            for rid, st, en in _RX_EXTENT_REQ.findall(m.group(2)):
                if int(st) == 0 or (s, rid) not in inst_n:
                    inst_n[(s, rid)] = inst_n.get((s, rid), -1) + 1
                reqs.append((f"{rid}#{inst_n[(s, rid)]}", int(st), int(en)))
            if reqs:
                ext[s] = reqs
            continue
        m = _RX_H55_CHUNK.search(line)
        if not m:
            continue
        s = int(m.group(1))
        if s not in ext:
            continue
        n_seq = seqs.get(s, 1)
        rows, end = int(m.group(2)), float(m.group(7))
        depth = max(e for _, _, e in ext[s])
        if s not in base and n_seq == 1 and rows == c and depth == c:
            base[s] = end
        ts = _RX_TS.search(line)
        inst, start, _e = ext[s][0]
        out.setdefault(s, []).append(SeqWindow(
            stage=s, seqs=n_seq, inst=inst if n_seq == 1 else "", chunk_index=start // c,
            rows=rows, depth=depth, peak_mib=float(m.group(3)), end_mib=end,
            persist_mib=(end - base[s]) if s in base else None,
            t=ts.group(1) if ts else "",
        ))
    return out


def logs_carry_seq_windows(boots: Sequence[Tuple[str, str]]) -> bool:
    """Do ALL logs carry H55 chunk windows and ``#969N ADMIT`` (the
    multi-sequence form H91)? Then the reference is measured from the windows
    (``windows=True``); logs before that (fnFL2x163-165) stay on the old path."""
    return bool(boots) and all(
        _RX_H55_CHUNK.search(text) is not None and _RX_ADMIT_BS.search(text) is not None
        for _name, text in boots
    )


#: Resolution at which the saturation reaches the measured maximum.
GROWTH_SATURATION_MIB = 8.0


def window_growth(windows: Sequence[SeqWindow], chunk: int) -> Optional[Tuple[float, int, float]]:
    """``(MiB je Token, Saettigungs-Chunk, Maximum MiB)`` (MiB per token, saturation chunk, maximum MiB) of the chunk growth.

    The growth is BASE LEVEL (allocated after the chunk), not a transient --
    the transient per chunk is carried by the support point (P_ACTIVATION_MIB). The
    maximum is the highest base level over ALL windows of every load against
    the chunk-0 point of its boot (several live sequences included);
    the rate is the steepest rise within ONE request instance in single-
    sequence chunks of full width (base level at chunk k minus at chunk 0 of the
    instance, per chunk). ``None`` without a maximum or without a rate. The windows
    of all boots go in pooled (instances named uniquely per boot)."""
    top = max((w.persist_mib for w in windows if w.persist_mib is not None), default=None)
    base: Dict[str, float] = {}
    rate_ci = 0.0
    for w in windows:
        if w.seqs != 1 or w.rows != int(chunk) or not w.inst:
            continue
        if w.chunk_index == 0:
            base.setdefault(w.inst, w.end_mib)
            continue
        b = base.get(w.inst)
        if b is not None:
            rate_ci = max(rate_ci, (w.end_mib - b) / w.chunk_index)
    if top is None or rate_ci <= 0.0:
        return None
    top = max(0.0, top)
    sat = max(1, math.ceil((top - GROWTH_SATURATION_MIB) / rate_ci))
    return rate_ci / int(chunk), sat, top


# ---------------------------------------------------------------------------
# NF-KORRIDOR 1023: the P activation in CARD currency
# ---------------------------------------------------------------------------
#
# THE FINDING (NF rc36p, boot ..._1023_214811, P.log): P_ACTIVATION_MIB stood at
# 5984/2952/2944, measured as ``peak_allocated - allocated nach dem Chunk``
# (``transient_planner_mib``) -- and exactly that is what the boot measures again (PP1 2941).
# The CARD however pays in ``reserved``: PP1 idle reserved 13314 (flip resume)
# -> peak_reserved 18668 in the same P phase window = 5354 MiB, free card at
# peak 40 MiB (corridor 858), alloc_retries=1. The difference is (a) the
# allocated drift over the phase (13084 -> 14107..14440, only at the phase end
# back) and (b) the allocator overhang (peak_reserved - peak_allocated,
# 1059-1287 MiB), both grow with the chunk depth. A record in allocated
# currency never books both -- the same class keeps recurring, as long as measurement
# and record have different currencies.
#
# THE DEFINITION. Per P-phase (H55 ``phase=flip leg=resume`` until ``leg=release``
# of the same stage): ``card = max(peak_reserved over the chunk windows of the
# phase) - reserved at resume``. That is everything the phase puts on the card
# above its baseline, in the unit that ``card_free`` sees. No
# reserve, no factor: the maximum of the measurement, rounded up to 8 MiB.

#: Currency of the record (profile_records.CURRENCY_CARD; here as a literal, so that
#: the planner stays torch- and pdflip-free -- the test binds both).
ACTIVATION_CURRENCY_CARD = "card_reserved"

_RX_H55_FLIP = tolerant_compile(
    _STAGE + r" PDFLIP-VRAM-PEAK rank=\d+ phase=flip leg=(resume|release)\b.*? "
    r"reserved_mib=(\d+) card_free_start_mib=\S+ card_free_mib=(\d+)"
)

#: Depth classes (tokens) of the phase table: up to 32k, up to 64k, up to 128k, above.
ACTIVATION_DEPTH_BINS: Tuple[int, ...] = (32768, 65536, 131072, 262144)


class PhaseActivation(msgspec.Struct, frozen=True, kw_only=True):
    """An awake P-phase of a stage, MiB (card currency)."""

    stage: int
    t: str
    base_reserved_mib: float
    peak_reserved_mib: float
    #: max ``peak_allocated - allocated nach dem Chunk`` der vollen Chunks
    #: (the old allocated currency, for comparison)
    alloc_mib: float
    #: max ``peak_reserved - allocated nach dem Chunk`` of the full chunks: the
    #: card transient WITHOUT the phase drift (the P-CARD books the drift as
    #: its own chunk growth; it reads this quantity, not ``card_mib``)
    card_transient_mib: float
    #: deepest position (token) up to which a chunk of the phase computed
    depth: int
    full_chunks: int
    #: smallest free card at window peak (``card_free - (peak_reserved - reserved)``)
    free_at_peak_mib: float

    @property
    def card_mib(self) -> float:
        return self.peak_reserved_mib - self.base_reserved_mib


def p_activation_phases(text: str, chunk: int) -> Dict[int, List[PhaseActivation]]:
    """The watch P phases per stage with full chunk width (>= 95 % of
    ``chunk``; the rest chunk of a prompt is not the width). A phase
    without a full chunk returns nothing -- it measures a smaller width."""
    c = max(1, int(chunk))
    full_rows = int(0.95 * c)
    depth_now: Dict[int, int] = {}
    cur: Dict[int, dict] = {}
    out: Dict[int, List[PhaseActivation]] = {}
    for line in text.splitlines():
        if "#969 EXTENT" in line:
            m = _RX_EXTENT_REQS.search(line)
            if m:
                ends = [int(e) for _r, _s, e in _RX_EXTENT_REQ.findall(m.group(2))]
                if ends:
                    depth_now[int(m.group(1))] = max(ends)
            continue
        if "PDFLIP-VRAM-PEAK" not in line:
            continue
        m = _RX_H55_FLIP.search(line)
        if m:
            s, leg, reserved = int(m.group(1)), m.group(2), float(m.group(3))
            if leg == "resume":
                ts = _RX_TS.search(line)
                cur[s] = dict(t=ts.group(1) if ts else "", base=reserved, peak=reserved,
                              alloc=0.0, ctr=0.0, depth=0, full=0, free=None)
                continue
            ph = cur.pop(s, None)
            if ph is not None and ph["full"]:
                out.setdefault(s, []).append(PhaseActivation(
                    stage=s, t=ph["t"], base_reserved_mib=ph["base"], peak_reserved_mib=ph["peak"],
                    alloc_mib=ph["alloc"], card_transient_mib=ph["ctr"], depth=ph["depth"],
                    full_chunks=ph["full"],
                    free_at_peak_mib=ph["free"] if ph["free"] is not None else float("nan")))
            continue
        m = _RX_H55_CHUNK.search(line)
        if not m:
            continue
        s = int(m.group(1))
        ph = cur.get(s)
        if ph is None:
            continue
        rows, peak, peak_res = int(m.group(2)), float(m.group(3)), float(m.group(4))
        end, reserved, free = float(m.group(7)), float(m.group(8)), float(m.group(10))
        ph["peak"] = max(ph["peak"], peak_res)
        f = free - (peak_res - reserved)
        ph["free"] = f if ph["free"] is None else min(ph["free"], f)
        if rows >= full_rows:
            ph["full"] += 1
            ph["alloc"] = max(ph["alloc"], peak - end)
            ph["ctr"] = max(ph["ctr"], peak_res - end)
        ph["depth"] = max(ph["depth"], depth_now.get(s, 0))
    return out


def _depth_bin(depth: int, bins: Sequence[int]) -> int:
    for b in bins:
        if depth <= b:
            return int(b)
    return int(bins[-1])


class ActivationCardRecord(msgspec.Struct, frozen=True, kw_only=True):
    """The P_ACTIVATION_MIB record in card currency per stage."""

    chunk: int
    #: per stage: max card_mib over all phases, rounded up to 8 MiB
    value: Tuple[int, ...]
    #: depth class -> per stage max card_mib (None = no phase of this depth)
    by_depth: Tuple[Tuple[int, Tuple[Optional[int], ...]], ...]
    #: per stage the deepest measured position -- deeper is NOT measured
    max_depth: Tuple[int, ...]
    #: per stage the old allocated currency (max), for comparison
    alloc_value: Tuple[int, ...]
    #: per stage max ``peak_reserved - allocated nach dem Chunk`` (card without
    #: phase drift, rounded up to 8 MiB): the record of the P-CARD
    pcard_value: Tuple[int, ...]
    n_phases: int
    boots: Tuple[str, ...]
    currency: str = ACTIVATION_CURRENCY_CARD


def _up8(v: float) -> int:
    return int(math.ceil(float(v) / 8.0) * 8)


def p_activation_card_record(
    boots: Sequence[Tuple[str, str]], *, chunk: int, n_stages: int,
    depth_bins: Sequence[int] = ACTIVATION_DEPTH_BINS,
) -> ActivationCardRecord:
    """The record from P logs ``boots`` = (name, text): per stage the maximum of the
    card activation over all watch phases with full chunk. A stage
    without a phase refuses (a missing stage is not null)."""
    best = [None] * n_stages
    alloc = [0.0] * n_stages
    ctr = [0.0] * n_stages
    depth = [0] * n_stages
    table: Dict[int, List[Optional[float]]] = {}
    names: List[str] = []
    n = 0
    for name, text in boots:
        ph = p_activation_phases(text, chunk)
        if not ph:
            continue
        names.append(name)
        for s, lst in ph.items():
            if s >= n_stages:
                continue
            for p in lst:
                n += 1
                best[s] = p.card_mib if best[s] is None else max(best[s], p.card_mib)
                alloc[s] = max(alloc[s], p.alloc_mib)
                ctr[s] = max(ctr[s], p.card_transient_mib)
                depth[s] = max(depth[s], p.depth)
                row = table.setdefault(_depth_bin(p.depth, depth_bins), [None] * n_stages)
                row[s] = p.card_mib if row[s] is None else max(row[s], p.card_mib)
    missing = [s for s in range(n_stages) if best[s] is None]
    if missing:
        raise ValueError(
            "P activation (card) unmeasured on stage(s) %s: no boot in %s carries a watch "
            "P phase with full chunk %d (H55 flip resume/release + phase=chunk)"
            % (missing, [b[0] for b in boots], int(chunk)))
    return ActivationCardRecord(
        chunk=int(chunk),
        value=tuple(_up8(v) for v in best),
        by_depth=tuple((b, tuple(None if v is None else _up8(v) for v in table[b])) for b in sorted(table)),
        max_depth=tuple(depth),
        alloc_value=tuple(_up8(v) for v in alloc),
        pcard_value=tuple(_up8(v) for v in ctr),
        n_phases=n,
        boots=tuple(names),
    )


def activation_record_shortfall(
    value: Sequence[float], currency: str, phases: Dict[int, List[PhaseActivation]],
) -> List[str]:
    """The danger direction: where a P_ACTIVATION record is TOO SMALL.

    A record without card currency is always a finding (it never books drift and
    allocator overhang); plus each measured phase whose card
    activation exceeds the record. Empty = the record carries every phase."""
    out: List[str] = []
    if str(currency) != ACTIVATION_CURRENCY_CARD:
        out.append("P_ACTIVATION_MIB currency %r is not %r: an allocated-currency record never books the "
                   "in-phase drift and the allocator overhang the card pays"
                   % (currency, ACTIVATION_CURRENCY_CARD))
    for s in sorted(phases):
        if s >= len(value):
            out.append("stage %d measured but the record names only %d stages" % (s, len(value)))
            continue
        for p in phases[s]:
            if p.card_mib > float(value[s]):
                out.append("PP%d %s: card %.0f MiB (reserved %.0f -> %.0f, depth %d, %d full chunks) > record %.0f"
                           % (s, p.t, p.card_mib, p.base_reserved_mib, p.peak_reserved_mib, p.depth,
                              p.full_chunks, float(value[s])))
    return out


def unmeasured_text(support: TransientSupport, chunk: int) -> str:
    lo, hi = support.chunks[0], support.chunks[-1]
    return (
        "%s: group P bootet mit --chunked-prefill-size %d, die Chunk-Transiente "
        "is only measured between %d and %d tokens (support points %s, %s). "
        "Outside no extrapolation is done -- the activation peak grows "
        "with the chunk (Attention, QSA-Sidecar, MoE-Dispatch, Marlin-Workspaces) "
        "and this exact gap killed x121/x122. One boot of this "
        "Measure chunk width with [vram-peak] and refresh the support points "
        "(p_card_chunk.transient_support_from_logs)."
        % (UNMEASURED_CODE, int(chunk), lo, hi, list(support.chunks), support.model)
    )


def transient_mib(support: TransientSupport, stage: int, chunk: int) -> Tuple[float, str]:
    """``(T_stage(chunk) MiB, Origin)`` -- linear between the support points.

    Outside ``[min, max]`` of the measured chunks: :class:`PChunkUnmeasured`.
    """
    c = int(chunk)
    pts = support.points
    if not pts or c < pts[0].chunk or c > pts[-1].chunk:
        raise PChunkUnmeasured(unmeasured_text(support, c))
    for p in pts:
        if p.chunk == c:
            return float(p.mib[stage]), "gemessen %s" % p.source
    for a, b in zip(pts, pts[1:]):
        if a.chunk < c < b.chunk:
            w = (c - a.chunk) / float(b.chunk - a.chunk)
            v = float(a.mib[stage]) + w * (float(b.mib[stage]) - float(a.mib[stage]))
            return v, "interpoliert %d[%s]..%d[%s]" % (a.chunk, a.source, b.chunk, b.source)
    raise PChunkUnmeasured(unmeasured_text(support, c))  # pragma: no cover


def transient_vector_mib(support: TransientSupport, chunk: int) -> Tuple[float, ...]:
    return tuple(
        round(transient_mib(support, s, chunk)[0], 1) for s in range(support.n_stages)
    )


def activation_lines(support: TransientSupport, chunk: int) -> Tuple[str, ...]:
    """The dry-run rows ``PP-CUT ACTIVATION chunk=... stageN transient_mib=...``."""
    out = []
    for s in range(support.n_stages):
        v, src = transient_mib(support, s, chunk)
        out.append(
            "%s chunk=%d stage%d transient_mib=%.0f source=%s (Stuetzpunkte %s, "
            "[vram-peak] peak - allocated of the full chunk, maximum over the "
            "Boots; ausserhalb verweigert %s)"
            % (ACTIVATION_MARKER, int(chunk), s, v, src.replace(" ", "="),
               list(support.chunks), UNMEASURED_CODE.split()[0])
        )
    return tuple(out)


# ---------------------------------------------------------------------------
# 2. the P-card: measured headroom, for buffer, KV, chunk, draft and LMEM
#    shifted (H41, H41c)
# ---------------------------------------------------------------------------
#
# H41c (x149 clarified by H47, da80a26a59). The balance per stage at the Chunk-
# index i of a prompt::
#
#   Kopfraum_s(i) = K0_s - rows x L x row - excess x (price - image)
#                   - KV_s - T_s(chunk) - Draft_s - g_s x (token before chunk i)
#                   - LMEM_s
#
# * K0_s: the head room at chunk 0 of the reference (cap - peak - privat_frei),
#   normalized to empty buffer, no KV, no transient, no draft;
# * Over x (price - image): a row above the reference costs the one at chunk 0
#   of a boot with MORE rows measured price (x149 PP0: (4594 - 1300) / 46
#   = 71.6 MiB, image 70.1 -- an UPPER bound, the +73 MiB privat_frei of
#   x149 are stuck in there), never less than the image;
# * g_s: the growth of the peak, from the PEAK values of the reference, and it
#   SATURATES (H41d, measured fnFL2x160: 259441-token prompt, 16 chunks; PP0
#   24490 -> 24839 -> 25160 -> 25480 and after that up to chunk 15 no new
#   high-water mark, PP1 likewise, PP2 after chunk 1): the term is
#   g_s x min(chunk index, last growing chunk) -- PP0 990, PP1 974,
#   PP2 329 MiB, independent of the prompt length. Only a prompt that is LONGER
#   is than the longest of the reference, it is an EXTRAPOLATION (named thus);
# * LMEM_s: the local driver memory of the Arena-Write kernel in run mode
#   (H47): stack = run/32 - 64 B per resident thread, once per card,
#   visible as cap drop between chunk 0 and chunk 1 (x149 PP0 -1457,
#   x146 PP1 -150, PP2 -48). With the H47 fix (``arena_write.
#   RUN_ELEMENT_BYTES``) it is 0; without the fix the measured high mark applies.
#
# The DEATH x149 is NO row price: in chunk 0 x149 lay on the row image
# (1300 measured), it died at LMEM (cap 28951 -> 27494 after
# 'PDFLIP-ARENA-WRITE n=1 ... mode=run'). :func:`death_from_log` recognizes this
# case and does not book it.


class PCardReference(msgspec.Struct, frozen=True, kw_only=True):
    """The head room at chunk 0 of a reference boot per P-stage, the growth
    per chunk and the LMEM item of this reference."""

    source: str
    model: str
    stage_layers: Tuple[int, ...]
    chunk: int
    #: ``headroom(chunk 0) + buffer x L x row + KV + T(chunk)``, MiB;
    #: Minimum over the boots.
    headroom0_mib: Tuple[float, ...]
    #: The terms of the chunk-0 point, for printing.
    headroom_mib: Tuple[float, ...]
    buffer_rows: Tuple[int, ...]
    kv_mib: Tuple[float, ...]
    cap_mib: Tuple[float, ...]
    peak_mib: Tuple[float, ...]
    private_free_mib: Tuple[float, ...]
    draft_on_p: bool
    #: Growth of the peak per token (MiB), from the peak values over the
    #: measured chunk indices; ``growth_measured_chunks`` = up to where.
    growth_mib_per_token: Tuple[float, ...]
    growth_measured_chunks: Tuple[int, ...]
    #: The longest prompt of the reference (token), depth of the guard by default.
    longest_prompt_tokens: int
    #: cap drop after the first run-write of the reference, MiB per stage (H47).
    lmem_mib: Tuple[float, ...]
    #: Price of a row over the reference, MiB (empty = the row image).
    row_card_mib: Tuple[float, ...] = ()
    row_card_source: str = ""
    #: H59 FORM-SCHLUESSEL beside ``chunk``: the seats of the reference (group P
    #: ``--max-running-requests``, read from the row ``max_total_num_tokens=
    #: ..., max_running_requests=N``). A boot with MORE seats is unmeasured
    #: (the balance drops out with names); fewer seats covers the reference
    #: (measured x162 -> x163, 1 -> 4 seats: allocated +3, privat_frei -3 MiB,
    #: Headroom equal).
    seats: int = 1
    #: H59 ROOMMATE: what the SLEEPING D-rank of the same card does at chunk-0-
    #: Point of this reference held (``PDFLIP-DC-BREAKDOWN stage=release
    #: tags=['weights_...`` nvml_proc of the last D-release before that), MiB per
    #: stage; empty = unmeasured. ``cap`` contains it: does it hold in a
    #: later flip, the headroom falls by exactly the difference.
    co_tenant_mib: Tuple[float, ...] = ()
    co_tenant_source: str = ""
    #: H92c: the Mamba slots of the reference (``Mamba Cache is allocated.
    #: max_mamba_cache_size: N`` im P-Log); 0 = ungemessen. ``K0`` enthaelt
    #: the Mamba pool of THIS slot count: a boot with a different slot count costs
    #: per stage (slots - reference slots) x price per slot. The pool depends on
    #: ``--max-mamba-cache-size``, not on the seats (x160 1 seat and
    #: x163-x165 4 seats: all 24 slots).
    mamba_slots: int = 0
    #: the measured maximum of the chunk growth per stage (base level
    #: over all load states, MiB). Set it caps ``Rate x Chunks``: the
    #: Rate is the steepest rise, the saturation rounded -- without cap
    #: the saturation would lie up to a chunk rate above every measurement.
    #: Empty = uncapped.
    growth_cap_mib: Tuple[float, ...] = ()


_RX_EXTENT = re.compile(_STAGE + r" #969 EXTENT n=\d+ fwd=\d+ reqs=\[\('[^']*', (\d+), (\d+)")
_RX_POOL = tolerant_compile(
    _STAGE + r" PDFLIP-GRAPH-POOL rank=\d+ phase=(\S+) .*?private_free_mib=(-?\d+) "
    r".*?peak_mib=(\d+) .*?cap_mib=(\d+) "
)
_RX_EXC = re.compile(_STAGE + r" Scheduler hit an exception")
_RX_RUNWRITE = tolerant_compile(_STAGE + r" PDFLIP-ARENA-WRITE n=\d+ .*mode=run ")
_RX_SLEEP_LMEM = tolerant_compile(_STAGE + r" PDFLIP-SLEEP-LMEM lmem \d+->\d+ MiB released \(stack (\d+)->")
_RX_OOM = re.compile(
    r"OutOfMemoryError: CUDA out of memory\. Tried to allocate ([0-9.]+) (MiB|GiB)\. "
    r"GPU \d+ has a total capacity of [0-9.]+ GiB of which ([0-9.]+) (MiB|GiB) is free\."
    r".*?Of the allocated memory ([0-9.]+) GiB is allocated by PyTorch.*?"
    r"([0-9.]+) (MiB|GiB) is reserved by PyTorch but unallocated"
)

#: From this cap drop between two points of the same stage, it is the
#: Run-Write-LMEM (x149 1457 MiB), no row and no chunk.
LMEM_CAP_DROP_MIB = 1024.0
#: From this stack per thread a PDFLIP-SLEEP-LMEM is the run-write high mark
#: (base 1248-1504 B, run-write PP0 7104 B, x151).
LMEM_STACK_BYTES = 2000


def _mib(v: str, unit: str) -> float:
    return float(v) * (GIB_IN_MIB if unit == "GiB" else 1.0)


class PoolSample(msgspec.Struct, frozen=True, kw_only=True):
    stage: int
    chunk_index: int
    phase: str
    private_free_mib: float
    peak_mib: float
    cap_mib: float
    #: timestamp of the row ("YYYY-MM-DD HH:MM:SS", empty without a stamp).
    t: str = ""

    @property
    def headroom_mib(self) -> float:
        return self.cap_mib - self.peak_mib - self.private_free_mib


def pool_samples(text: str) -> Dict[int, List[PoolSample]]:
    """The forward points (PDFLIP-GRAPH-POOL, without ``post-capture``) per stage with
    their chunk index ``start // chunk`` of the last ``#969 EXTENT`` line."""
    chunk: Dict[int, int] = {}
    start: Dict[int, int] = {}
    out: Dict[int, List[PoolSample]] = {}
    for line in text.splitlines():
        m = _RX_CHUNK.search(line)
        if m:
            chunk[int(m.group(1))] = int(m.group(3))
            continue
        m = _RX_EXTENT.search(line)
        if m:
            start[int(m.group(1))] = int(m.group(2))
            continue
        m = _RX_POOL.search(line)
        if m and m.group(2) != "post-capture":
            s = int(m.group(1))
            if s not in chunk or s not in start or int(m.group(3)) < 0:
                continue
            ts = _RX_TS.search(line)
            out.setdefault(s, []).append(
                PoolSample(
                    stage=s,
                    chunk_index=start[s] // max(1, chunk[s]),
                    phase=m.group(2),
                    private_free_mib=float(m.group(3)),
                    peak_mib=float(m.group(4)),
                    cap_mib=float(m.group(5)),
                    t=ts.group(1) if ts else "",
                )
            )
    return out


# ---------------------------------------------------------------------------
# H59: the roommate of the P card -- the sleeping D rank of the same card
# ---------------------------------------------------------------------------
#
# ``cap`` of a P stage (card free + reserved) contains what OTHER processes
# hold on the card -- in the P phase that is the sleeping D rank
# the same card (PP0/TP0 nvml1, PP1/TP1 nvml0, PP2/TP2 nvml2). It is NICHT
# constant: after its weights release it holds tms_resident (Draft 1556 MiB
# on TP0) + its allocator cache, and it grows from flip to flip
# (measured in 17 boots x145..x164, TP0: first flip 1696-1782, later up to
# 1990 MiB; TP1/TP2 766-774, after the 259k prompt 836-838). fnFL2x164 died
# exactly past that: its first flip held TP0 1782 instead of 1698 (x160, the
# reference) -> cap PP0 28885 instead of 28967, -82 MiB, the card said 458 and
# was 372. The term is the MEASURED span, not a reserve: maximum over
# the measured flips minus what is already in cap at the reference point.

_RX_DORMANT = tolerant_compile(
    r"\[(?:[0-9-]+ [0-9:]+ )?TP(\d+)\] PDFLIP-DC-BREAKDOWN stage=release "
    r"tags=\['weights_[^\]]*\] nvml_proc=(\d+) MiB"
)


def co_tenant_by_flip(d_text: str) -> Dict[int, List[Tuple[str, float]]]:
    """``{D rank: [(timestamp, nvml_proc MiB) per weights release]}`` -- the
    sleep state of the D rank, which the P stage of the same card has as a roommate
    (one value per D->P flip, in log order)."""
    out: Dict[int, List[Tuple[str, float]]] = {}
    for line in d_text.splitlines():
        m = _RX_DORMANT.search(line)
        if not m:
            continue
        ts = _RX_TS.search(line)
        out.setdefault(int(m.group(1)), []).append(
            (ts.group(1) if ts else "", float(m.group(2)))
        )
    return out


def co_tenant_at(d_text: str, rank: int, t: str) -> Optional[float]:
    """The sleep state of D-rank ``rank`` at point in time ``t`` (the last
    weights release at or before ``t``), or ``None``."""
    best: Optional[float] = None
    for ts, mib in co_tenant_by_flip(d_text).get(int(rank), []):
        if ts and t and ts <= t:
            best = mib
    return best


class CoTenantSpan(msgspec.Struct, frozen=True, kw_only=True):
    """The measured maximum of the co-resident per P stage (= the D rank
    of the same card), MiB, over all measured D->P flips."""

    max_mib: Tuple[float, ...]
    source: str


def co_tenant_span_from_logs(
    d_boots: Sequence[Tuple[str, str]], *, n_stages: int
) -> CoTenantSpan:
    """The maximum per D-rank over all weights releases of the D-logs
    (``d_boots`` = (name, text)); a rank without a row is unmeasured (0)."""
    best = [0.0] * n_stages
    where: List[str] = [""] * n_stages
    for name, text in d_boots:
        for r, vals in co_tenant_by_flip(text).items():
            if r >= n_stages:
                continue
            for i, (_t, mib) in enumerate(vals):
                if mib > best[r]:
                    best[r] = mib
                    where[r] = "%s Flip %d" % (name, i + 1)
    return CoTenantSpan(
        max_mib=tuple(best),
        source="; ".join("stage%d %.0f (%s)" % (s, best[s], where[s] or "-") for s in range(n_stages)),
    )


def merge_co_tenant(a: CoTenantSpan, b: CoTenantSpan) -> CoTenantSpan:
    """The maximum of two spans per stage (built-in + fresh D-Logs)."""
    n = max(len(a.max_mib), len(b.max_mib))
    va = tuple(a.max_mib) + (0.0,) * (n - len(a.max_mib))
    vb = tuple(b.max_mib) + (0.0,) * (n - len(b.max_mib))
    return CoTenantSpan(
        max_mib=tuple(max(x, y) for x, y in zip(va, vb)),
        source="%s | %s" % (a.source, b.source),
    )


#: The measured co-tenant peak of the NF form (D: form A, host,worker,
#: worker, FR_D 0.06,0.51,0.48; P-stage s shares the card with D-TPs), from the
#: D-Logs below $FLLIPER_RIG_ROOT/evidence-665-f1 (fixture rows below
#: test/registered/unit/pdflip/fixtures/p_card_h41/*.D.lines; the test
#: ``test_the_shipped_co_tenant_span_is_the_logs_own_measurement`` binds them):
#:
#:   D-rank (card)   first flip   high mark   where
#:   TP0 (nvml1)      1698 / 1782   2004        fnFL2x165 Flip 5
#:   TP1 (nvml0)       768           838        fnFL2x160 Flip 3 (after 259k)
#:   TP2 (nvml2)       766           836        fnFL2x160 Flip 3 (after 259k)
#:
#: TP0 jumps in the second flip by ~+250 (x165 1698 -> 1956) and then creeps
#: by +10..25 MiB per flip (1982, 1994, 2004); x163 fell on the fifth flip to
#: 1816 back. The high-water mark is measured, not limited: a longer
#: run can exceed it (then with --p-card-reference-logs and the
#: refresh D-logs beside it).
P_CARD_CO_TENANT_FNFL2 = CoTenantSpan(
    max_mib=(2004.0, 838.0, 836.0),
    source=(
        "stage0 2004 (fnFL2x165 Flip 5); stage1 838 (fnFL2x160 Flip 3); "
        "stage2 836 (fnFL2x160 Flip 3)"
    ),
)


def headroom_by_chunk_index(text: str) -> Dict[int, Dict[int, float]]:
    """``{stage: {chunk_index: min headroom}}`` (siehe :func:`pool_samples`)."""
    out: Dict[int, Dict[int, float]] = {}
    for s, ss in pool_samples(text).items():
        cur = out.setdefault(s, {})
        for p in ss:
            cur[p.chunk_index] = min(cur.get(p.chunk_index, p.headroom_mib), p.headroom_mib)
    return out


def longest_prompt_tokens(text: str) -> int:
    """The largest extent end of a log (the longest prompt, token)."""
    best = 0
    for line in text.splitlines():
        m = _RX_EXTENT.search(line)
        if m:
            best = max(best, int(m.group(3)))
    return best


class PCardDeath(msgspec.Struct, frozen=True, kw_only=True):
    """A P rank that died at the card, torch view, MiB.

    ``allocated by PyTorch`` in the OOM text contains the free blocks of the
    private pools (H47): actually occupied = occupied - privat_frei. Thus::

        Kopfraum_Tod = cap_Tod - (belegt - privat_frei + Anforderung) - privat_frei
                     = cap_Tod - belegt - Anforderung

    ``cause`` = ``"lmem"``, if between the last point of the stage and the
    death a ``PDFLIP-ARENA-WRITE ... mode=run`` occurred and cap dropped by more than
    :data:`LMEM_CAP_DROP_MIB` (or a PDFLIP-SLEEP-LMEM stack stands above
    :data:`LMEM_STACK_BYTES`) -- then the death is the LMEM item and
    not a row price; otherwise ``"card"``."""

    source: str
    stage: int
    chunk: int
    chunk_index: int
    buffer_rows: int
    cause: str
    headroom_mib: float
    cap_mib: float
    cap_before_mib: float
    used_mib: float
    request_mib: float
    private_free_mib: float
    #: Headroom at death, if cap had not dropped (LMEM case).
    headroom_without_lmem_mib: float


def death_from_log(name: str, text: str) -> Optional[PCardDeath]:
    """The first OOM death of a P-log, or ``None``. The stage is that of the
    last ``Scheduler hit an exception`` line before the OOM text."""
    chunk: Dict[int, int] = {}
    start: Dict[int, int] = {}
    pfree: Dict[int, float] = {}
    cap_last: Dict[int, float] = {}
    runwrite_after: Dict[int, bool] = {}
    big_stack: Dict[int, bool] = {}
    exc_stage: Optional[int] = None
    for line in text.splitlines():
        m = _RX_CHUNK.search(line)
        if m:
            chunk[int(m.group(1))] = int(m.group(3))
            continue
        m = _RX_EXTENT.search(line)
        if m:
            start[int(m.group(1))] = int(m.group(2))
            continue
        m = _RX_POOL.search(line)
        if m:
            s = int(m.group(1))
            pfree[s] = float(m.group(3))
            cap_last[s] = float(m.group(5))
            runwrite_after[s] = False
            continue
        m = _RX_RUNWRITE.search(line)
        if m:
            runwrite_after[int(m.group(1))] = True
            continue
        m = _RX_SLEEP_LMEM.search(line)
        if m and int(m.group(2)) > LMEM_STACK_BYTES:
            big_stack[int(m.group(1))] = True
            continue
        m = _RX_EXC.search(line)
        if m:
            exc_stage = int(m.group(1))
            continue
        m = _RX_OOM.search(line)
        if m and exc_stage is not None:
            s = exc_stage
            if s not in chunk or s not in start or s not in pfree:
                return None
            obs = observe_p_log(text)
            if s not in obs["buffer"]:
                return None
            req = _mib(m.group(1), m.group(2))
            free = _mib(m.group(3), m.group(4))
            alloc = float(m.group(5)) * GIB_IN_MIB
            unalloc = _mib(m.group(6), m.group(7))
            cap = free + alloc + unalloc
            used = alloc - pfree[s]
            head = cap - used - req - pfree[s]
            drop = cap_last[s] - cap
            lmem = (runwrite_after.get(s, False) and drop > LMEM_CAP_DROP_MIB) or big_stack.get(s, False)
            return PCardDeath(
                source=name,
                stage=s,
                chunk=int(chunk[s]),
                chunk_index=int(start[s]) // max(1, int(chunk[s])),
                buffer_rows=int(obs["buffer"][s]),
                cause="lmem" if lmem else "card",
                headroom_mib=round(head, 1),
                cap_mib=round(cap, 1),
                cap_before_mib=cap_last[s],
                used_mib=round(used, 1),
                request_mib=req,
                private_free_mib=pfree[s],
                headroom_without_lmem_mib=round(head + max(0.0, drop), 1),
            )
    return None


def row_card_cost_from_boots(
    reference_boots: Sequence[Tuple[str, str]],
    over_boots: Sequence[Tuple[str, str]],
    *,
    reference: "PCardReference",
    row_mib: float,
) -> Tuple[Tuple[float, ...], str]:
    """Price of a row over the reference, per stage, from the CHUNK-0 point.

    ``k = (Kopfraum_ref(Chunk 0) - Kopfraum_over(Chunk 0) - dKV) / dZeilen``;
    at Chunk 0 there is still no run write and no chunk growth in between.
    A difference in privat_frei is contained in it, so ``k`` is an UPPER
    bound. Never below the row image ``L x row``.
    """
    n = len(reference.stage_layers)
    img = [_elr.stage_total(row_mib, reference.stage_layers, s) for s in range(n)]
    ref0: Dict[int, float] = {}
    for _name, text in reference_boots:
        for s, d in headroom_by_chunk_index(text).items():
            if 0 in d:
                ref0[s] = min(ref0.get(s, d[0]), d[0])
    k = list(img)
    notes: List[str] = []
    for name, text in over_boots:
        obs = observe_p_log(text)
        h = headroom_by_chunk_index(text)
        if obs["chunk"].get(0) != reference.chunk or bool(obs["draft_on_p"][0]) != reference.draft_on_p:
            raise ValueError(
                "Over-Boot %s: Chunk %s / Draft %s, the reference %s has %d / %s"
                % (name, obs["chunk"].get(0), obs["draft_on_p"][0], reference.source,
                   reference.chunk, reference.draft_on_p)
            )
        for s in range(n):
            if s not in obs["buffer"] or 0 not in h.get(s, {}) or s not in ref0:
                continue
            drows = int(obs["buffer"][s]) - int(reference.buffer_rows[s])
            if drows <= 0:
                continue
            kv = float(obs["tokens"].get(s, 0)) * float(obs["cell"].get(s, 0)) / MIB
            val = (ref0[s] - h[s][0] - (kv - float(reference.kv_mib[s]))) / drows
            notes.append(
                "stage%d %.1f MiB/row = (reference %.0f - %s %.0f at chunk 0) / %d rows "
                "(figure %.1f%s)"
                % (s, val, ref0[s], name, h[s][0], drows, img[s],
                   "" if val >= img[s] else "; below that the figure applies")
            )
            k[s] = max(k[s], val)
    return tuple(round(x, 1) for x in k), "; ".join(notes)


def p_card_reference_from_logs(
    boots: Sequence[Tuple[str, str]],
    *,
    stage_layers: Sequence[int],
    row_mib: float,
    support: TransientSupport,
    model: str,
    over_boots: Sequence[Tuple[str, str]] = (),
    d_logs: Optional[Dict[str, str]] = None,
    windows: bool = False,
) -> PCardReference:
    """MEASURE the P card reference from P logs (``boots`` = (name, text)).

    Per stage: the chunk-0 point (minimum over the boots), normalized with
    buffer, KV cell x token and support-point transient; the growth from the
    peak values of the measured chunk indices (per token); the LMEM item as
    cap drop between chunk 0 and the last point; the longest prompt.
    ``over_boots`` (more rows, alive or dead) measure the row price.

    H59: ``d_logs`` (name of the P boot -> text of its D log) supplies the
    roommate at the chunk-0 point of each boot (the sleep state of the D rank
    of the same card, last weights release before it). With it for ALL boots
    the minimum is drawn over ``K0 + roommate`` -- two boots with
    differently full roommates are otherwise not comparable -- and the
    reference names the roommate of its point. The seats (``max_running_
    requests``) are form like the chunk: a reference does not mix them.

    #242b ``windows=True`` (logs with H55 windows and ``#969N ADMIT``, the
    multi-sequence form H91): the chunk-0 point only from a SINGLE-sequence chunk,
    normalized with ITS measured transient (peak minus allocated afterwards,
    the H55 window of the same peak) instead of the support point; the growth only
    from single-sequence chunks of the same request (:func:`window_growth`). The
    high-water marks otherwise mix the load (2-5 sequences in the 16k chunk: PP0
    +2500 MiB transient) into the growth with depth (28.09.: 1942 instead of
    342 MiB per 16k on PP0).
    """
    n = len(stage_layers)
    best: Dict[int, Tuple[float, PoolSample, int, float, Optional[float], str]] = {}
    growth: Dict[int, float] = {}
    gidx: Dict[int, int] = {}
    pooled: Dict[int, List[SeqWindow]] = {}
    pooled_chunk: Dict[int, int] = {}
    gcap: Dict[int, float] = {}
    lmem: Dict[int, float] = {}
    chunks = set()
    draft = set()
    seats = set()
    mamba = set()
    longest = 0
    dl = dict(d_logs or {})
    with_co = bool(dl) and all(name in dl for name, _t in boots)
    for name, text in boots:
        obs = observe_p_log(text)
        samples = pool_samples(text)
        draft.add(bool(obs["draft_on_p"][0]))
        seats.update(obs["seats"].values() or [1])
        mamba.update(obs["mamba_slots"].values())
        longest = max(longest, longest_prompt_tokens(text))
        c0 = int(obs["chunk"].get(0, 0) or 1)
        wins = seq_windows(text, c0) if windows else {}
        for s in range(n):
            if windows:
                # instances unique per boot; also without chunk-0 point of this boot
                pooled.setdefault(s, []).extend(
                    msgspec.structs.replace(w, inst=f"{name}/{w.inst}" if w.inst else "")
                    for w in wins.get(s, [])
                )
                pooled_chunk[s] = c0
            ss = samples.get(s, [])
            first = [p for p in ss if p.chunk_index == 0]
            t_meas: Dict[float, float] = {}
            if windows:
                # the chunk-0 point only as a one-sequence chunk with measured transient
                for w in wins.get(s, []):
                    if w.seqs == 1 and w.chunk_index == 0 and w.depth == c0:
                        t_meas.setdefault(w.peak_mib, w.transient_planner_mib)
                first = [p for p in first if p.peak_mib in t_meas]
            if not first or s not in obs["buffer"] or s not in obs["cell"] or s not in obs["tokens"]:
                continue
            c = int(obs["chunk"][s])
            chunks.add(c)
            p0 = min(first, key=lambda p: p.headroom_mib)
            rows = int(obs["buffer"][s])
            kv = float(obs["tokens"][s]) * float(obs["cell"][s]) / MIB
            if windows:
                t = t_meas[p0.peak_mib]
            else:
                t, _src = transient_mib(support, s, c)
            # NF-GGUF G5: a per-layer row vector prices the stage's own slice; a scalar keeps
            # the exact pre-G5 product (rows x layers x row, same float order)
            _img = (rows * _elr.stage_total(row_mib, stage_layers, s)
                    if _elr.is_layer_vector(row_mib)
                    else rows * int(stage_layers[s]) * float(row_mib))
            h0 = p0.headroom_mib + _img + kv + t
            co = co_tenant_at(dl[name], s, p0.t) if with_co else None
            if with_co and co is None:
                raise ValueError(
                    "P-cards-reference: %s stage %d -- no weights-release of D-rank %d "
                    "before the chunk-0 point (%s) in the D log; the co-resident is unmeasured"
                    % (name, s, s, p0.t or "without timestamp")
                )
            key = h0 + (co or 0.0)
            if s not in best or key < best[s][0] + (best[s][4] or 0.0):
                best[s] = (h0, p0, rows, kv, co, name)
            if not windows:
                last = max(ss, key=lambda p: (p.chunk_index, p.peak_mib))
                if last.chunk_index > 0:
                    g = (last.peak_mib - p0.peak_mib) / (last.chunk_index * c)
                    growth[s] = max(growth.get(s, 0.0), g)
                    gidx[s] = max(gidx.get(s, 0), last.chunk_index)
            lmem[s] = max(lmem.get(s, 0.0), max(0.0, p0.cap_mib - min(p.cap_mib for p in ss)))
    for s, ws in pooled.items():
        wg = window_growth(ws, pooled_chunk[s])
        if wg is not None:
            growth[s], gidx[s], gcap[s] = wg
    missing = [s for s in range(n) if s not in best or s not in growth]
    if missing:
        raise ValueError(
            "P-cards-reference incomplete in %s: stage %s without Chunk-0 point, without "
            "later point (growth), buffer row, KV cell or chunk"
            % ([b[0] for b in boots], missing)
        )
    if len(chunks) != 1 or len(draft) != 1 or len(seats) != 1:
        raise ValueError(
            "P-cards-reference %s mixes Chunks %s, Draft-on-P %s or seats %s; a "
            "Reference is ONE shape"
            % ([b[0] for b in boots], sorted(chunks), sorted(draft), sorted(seats))
        )
    if len(mamba) > 1:
        raise ValueError(
            "P-cards-reference %s mixes Mamba-Slots %s; K0 contains the Mamba pool, "
            "a reference is ONE slot count" % ([b[0] for b in boots], sorted(mamba))
        )
    co_src = ""
    if with_co:
        co_src = "; ".join(
            "stage%d %.0f (%s, D-TP%d am Chunk-0-Punkt %s)"
            % (s, best[s][4], best[s][5], s, best[s][1].t)
            for s in range(n)
        )
    ref = PCardReference(
        source=" + ".join(b[0] for b in boots),
        model=model,
        stage_layers=tuple(int(x) for x in stage_layers),
        chunk=int(next(iter(chunks))),
        headroom0_mib=tuple(round(best[s][0], 1) for s in range(n)),
        headroom_mib=tuple(round(best[s][1].headroom_mib, 1) for s in range(n)),
        buffer_rows=tuple(best[s][2] for s in range(n)),
        kv_mib=tuple(round(best[s][3], 1) for s in range(n)),
        cap_mib=tuple(best[s][1].cap_mib for s in range(n)),
        peak_mib=tuple(best[s][1].peak_mib for s in range(n)),
        private_free_mib=tuple(best[s][1].private_free_mib for s in range(n)),
        draft_on_p=bool(next(iter(draft))),
        growth_mib_per_token=tuple(round(growth[s], 7) for s in range(n)),
        growth_measured_chunks=tuple(gidx[s] for s in range(n)),
        longest_prompt_tokens=int(longest),
        lmem_mib=tuple(round(lmem[s], 1) for s in range(n)),
        seats=int(next(iter(seats))),
        co_tenant_mib=tuple(float(best[s][4]) for s in range(n)) if with_co else (),
        co_tenant_source=co_src,
        mamba_slots=int(next(iter(mamba))) if mamba else 0,
        growth_cap_mib=tuple(round(gcap[s], 1) for s in range(n)) if windows else (),
    )
    if not over_boots:
        return ref
    cost, src = row_card_cost_from_boots(boots, over_boots, reference=ref, row_mib=row_mib)
    return msgspec.structs.replace(ref, row_card_mib=cost, row_card_source=src)


#: HISTORICAL (tree up to 78878cdd58, before H39/H44/H46/H47): the P-card reference
#: from fnFL2x146 (012db511b8) and fnFL2x150 (78878cdd58), both cut 29,11,8,
#: Chunk 16384, FR_P 0.26,0.45,0.39 -> H25 0.733887 (buffer 166/263/408
#: rows), KV 262144 x 7616/3264/2176 B, 97k prompt (97841 tokens). Chunk 0
#: PP0: cap 28953 - peak 21965 - privat_frei 2394 = 4594 MiB; growth of the
#: Peak 320.7 MiB per 16k-chunk (measured up to chunk 3); LMEM items of the
#: reference 0 / 150 / 48 MiB (PP0: run-write failed, fallback paged-copy).
#: Row price over the reference from fnFL2x149 Chunk 0: PP0 71.6 MiB (image
#: 70.1); PP1 26.4 < image -> image. Row 2.4170 MiB (512 experts, 1237.5 MiB
#: per layer). Refresh: ``--p-card-reference-logs`` / ``--p-card-over-logs``.
P_CARD_REFERENCE_FNFL2_X150 = PCardReference(
    source="fnFL2x146 + fnFL2x150",
    model="Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist",
    stage_layers=(29, 11, 8),
    chunk=16384,
    headroom0_mib=(21820.2, 15225.5, 13990.8),
    headroom_mib=(4584.0, 4130.0, 2291.0),
    buffer_rows=(166, 263, 408),
    kv_mib=(1904.0, 816.0, 544.0),
    cap_mib=(28943.0, 18614.0, 18622.0),
    peak_mib=(21965.0, 13490.0, 14430.0),
    private_free_mib=(2394.0, 994.0, 1901.0),
    draft_on_p=False,
    growth_mib_per_token=(0.0195719, 0.0198161, 0.0200806),
    growth_measured_chunks=(3, 3, 1),
    longest_prompt_tokens=97841,
    lmem_mib=(0.0, 150.0, 48.0),
    row_card_mib=(71.4, 26.6, 19.3),
    row_card_source=(
        "stage0 71.4 MiB/row = (reference 4584 - fnFL2x149 1300 at chunk 0) / 46 rows "
        "(figure 70.1); stage1 26.4 MiB/row = (reference 4130 - fnFL2x149 1545 at chunk 0) "
        "/ 98 rows (figure 26.6; below that the figure applies)"
    ),
)


#: HISTORICAL since H59 (1-seat form, tree 76ce5580d4 = H39 repack outside
#: of the tag pools, H44/H46 lanes, H47 run-write fix + LMEM requirement): the
#: P-card reference from fnFL2x160 (FR_P 0.332,0.605,0.39 -> H25 0.733887,
#: buffer 202/342/408 rows, chunk 16384, KV 262144 x 7616/3264/2176 B,
#: ``--max-running-requests 1``), which the 97k AND the 259441-token prompt
#: (16 chunks) ran without OOM. Chunk 0 PP0: cap 28967 - peak 24490 -
#: privat_frei 225 = 4252 MiB; growth 990 / 974 / 329 MiB, saturates after
#: Chunk 3 / 3 / 1 (measured up to chunk 15); no LMEM drop (0 / 2 / 2 MiB).
#: Co-tenants at the chunk-0 point (first flip): D-TP0 1698, TP1 768, TP2 766.
#: It carried the edge 0.410/0.712 (H41d), at which fnFL2x164 died: without
#: co-resident term, its cap was that of a flip with 1698 MiB D-TP0.
P_CARD_REFERENCE_FNFL2_X160 = PCardReference(
    source="fnFL2x160",
    model="Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist",
    stage_layers=(29, 11, 8),
    chunk=16384,
    headroom0_mib=(24011.6, 16054.9, 15756.8),
    headroom_mib=(4252.0, 2859.0, 4057.0),
    buffer_rows=(202, 342, 408),
    kv_mib=(1904.0, 816.0, 544.0),
    cap_mib=(28967.0, 18626.0, 18634.0),
    peak_mib=(24490.0, 15594.0, 14435.0),
    private_free_mib=(225.0, 173.0, 142.0),
    draft_on_p=False,
    growth_mib_per_token=(0.0201416, 0.0198161, 0.0200806),
    growth_measured_chunks=(3, 3, 1),
    longest_prompt_tokens=259441,
    lmem_mib=(0.0, 2.0, 2.0),
    seats=1,
    mamba_slots=24,
    co_tenant_mib=(1698.0, 768.0, 766.0),
    co_tenant_source=(
        "stage0 1698 (fnFL2x160, D-TP0 am Chunk-0-Punkt 2026-09-24 15:07:21); stage1 768 "
        "(fnFL2x160, D-TP1 am Chunk-0-Punkt 2026-09-24 15:07:24); stage2 766 (fnFL2x160, "
        "D-TP2 am Chunk-0-Punkt 2026-09-24 15:07:27)"
    ),
)


#: The measured P card reference of the 4-SITZE-FORM of today's tree (H59):
#: fnFL2x163 (ce1dac1984, FR_P 0.36,0.64,0.39 -> 217/360/408 rows, 97k in
#: 6 chunks, growth up to chunk 3 and then no more high-water mark),
#: fnFL2x164 (2e2aac1e4e = x163 + H55 instruments, FR_P 0.410,0.712 -> 242/
#: 397/408, PP0 died in the fourth chunk at the card) and fnFL2x165 (x163 shape
#: at 2e2aac1e4e: each GRAPH-POOL row equally x163, the H55 windows show
#: the saturation per chunk: PP0 persist +411/+349/+321/+320/+1). All
#: ``--max-running-requests 4``, Chunk 16384, KV 262144 x 7616/3264/2176 B,
#: no draft on P. H92c: all three with ``--max-mamba-cache-size 24``
#: (``Mamba Cache is allocated. max_mamba_cache_size: 24`` per stage) -- K0
#: contains 24 slots x 34.29 / 12.47 / 9.35 MiB.
#:
#: Per stage the minimum of ``K0 + Mitbewohner`` (x163 on all three:
#: PP0 23997.0 + 1698 against x164 23925.1 + 1782; the x164 point was 84 MiB
#: deeper, because its D-TP0 held 1782 instead of 1698 in the first flip -- same
#: card, the same row price, a fuller cohabitant). Growth per token
#: the maximum (x164 PP0 (27977 - 27307) / 2 chunks = 335 MiB per 16k), the
#: Saturation of x163 (chunk 3 / 3 / 1). Transient in the planner definition
#: ([vram-peak] peak - allocated AFTER the chunk) on both 3.58 / 3.19 /
#: 3.19 GiB like x160 -- the support points remain. The model path against
#: x164's own rows (co-tenant 1782): chunk 0..2 1350 / 1015 / 680 MiB
#: computed against 1362 / 1013 / 692 measured, chunk 3 345 < 400 -- there
#: PP0 died (320 MiB requested, 287 free, 627 in split cut).
P_CARD_REFERENCE_FNFL2 = PCardReference(
    source="fnFL2x163 + fnFL2x164 + fnFL2x165",
    model="Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist",
    stage_layers=(29, 11, 8),
    chunk=16384,
    headroom0_mib=(23997.0, 16071.5, 15756.8),
    headroom_mib=(3186.0, 2397.0, 4057.0),
    buffer_rows=(217, 360, 408),
    kv_mib=(1904.0, 816.0, 544.0),
    cap_mib=(28969.0, 18626.0, 18634.0),
    peak_mib=(25565.0, 16082.0, 14438.0),
    private_free_mib=(218.0, 147.0, 139.0),
    draft_on_p=False,
    growth_mib_per_token=(0.0204468, 0.019928, 0.0200806),
    growth_measured_chunks=(3, 3, 1),
    longest_prompt_tokens=97841,
    lmem_mib=(0.0, 2.0, 2.0),
    seats=4,
    mamba_slots=24,
    co_tenant_mib=(1698.0, 768.0, 766.0),
    co_tenant_source=(
        "stage0 1698 (fnFL2x163, D-TP0 am Chunk-0-Punkt 2026-09-24 18:22:41); stage1 768 "
        "(fnFL2x163, D-TP1 am Chunk-0-Punkt 2026-09-24 18:22:44); stage2 766 (fnFL2x163, "
        "D-TP2 am Chunk-0-Punkt 2026-09-24 18:22:47)"
    ),
)


class PCardFit(msgspec.Struct, frozen=True, kw_only=True):
    """A P stage on its card for (Fraction, Chunk, Prompt)."""

    stage: int
    card: str
    fraction: float
    buffer_rows: int
    layer_row_mib: float
    #: Price of a row over the reference (>= layer_row_mib).
    row_card_mib: float
    expert_mib: float
    kv_mib: float
    transient_mib: float
    transient_ref_mib: float
    transient_source: str
    draft_mib: float
    prompt_tokens: int
    last_chunk_index: int
    growth_mib: float
    growth_extrapolated: bool
    lmem_mib: float
    lmem_source: str
    headroom_mib: float
    near_oom_mib: float
    ceiling_fraction: Optional[float]
    ceiling_max_rows: int
    #: H59: the roommate term (measured high-water mark minus the level at
    #: Reference point, >= 0) and its both ends; ``co_tenant_ref_mib``
    #: None = the reference does not know its co-tenant (term 0, named).
    co_tenant_mib: float = 0.0
    co_tenant_ref_mib: Optional[float] = None
    co_tenant_max_mib: Optional[float] = None
    seats: int = 0
    #: H92c: the Mamba term ``(Slots - Referenz-Slots) x Preis je Slot`` (MiB,
    #: negative = fewer slots than the reference); ``mamba_slots``/
    #: ``mamba_ref_slots`` 0 = unmeasured (term 0, named).
    mamba_mib: float = 0.0
    mamba_slots: int = 0
    mamba_ref_slots: int = 0
    #: H92c: seats over the reference. Computed then is ONLY the Mamba term;
    #: the remaining seat terms are unmeasured (the row names it).
    seats_over_reference: int = 0

    @property
    def refused(self) -> bool:
        return self.headroom_mib < self.near_oom_mib

    @property
    def verdict(self) -> str:
        return "STIRBT IM CHUNK-FORWARD" if self.refused else "PASST"


def solve_p_card(
    *,
    reference: PCardReference,
    support: TransientSupport,
    fractions: Sequence[float],
    lru_rows: Sequence[int],
    stage_layers: Sequence[int],
    chunk: int,
    kv_mib: Sequence[float],
    num_experts: int,
    row_mib: float,
    draft_on_p: bool = False,
    draft_mib_last_stage: float = 0.0,
    cards: Sequence[str] = (),
    near_oom_mib: float = NEAR_OOM_MIB,
    prompt_tokens: int = 0,
    lmem_fixed: bool = True,
    use_growth: bool = True,
    seats: int = 0,
    co_tenant: Optional[CoTenantSpan] = None,
    mamba_slots: int = 0,
    mamba_mib_per_slot: Sequence[float] = (),
) -> Tuple[PCardFit, ...]:
    """Per P stage the headroom at the LAST chunk of a prompt of
    ``prompt_tokens`` tokens (0 = the longest prompt of the reference)::

        K0 - rows x image - over x (price - image) - KV - T(chunk) - draft
           - g x (tokens before the last chunk) - LMEM
           - (co-tenant high-water mark - co-tenant at the reference point)
           - (mamba slots - mamba slots of the reference) x price per slot  >= near-OOM

    ``lmem_fixed``: the tree carries the H47 fix (run write in 1-KiB elements)
    -> LMEM 0; otherwise the measured high-water mark per stage (PP0 from x149).
    ``use_growth=False`` is only for the mutant test.

    H59: ``seats`` = the seats of THIS boot (P ``--max-running-requests``; 0 =
    not checked). More seats than the reference: :class:`PCardFormUnmeasured`.
    ``co_tenant`` = the measured co-tenant high-water mark per stage; with a
    reference that knows its co-tenant, every stage costs the difference
    (a later flip with a fuller D cache costs the card exactly as much).

    H92c: ``mamba_slots`` = P's ``--max-mamba-cache-size`` of THIS boot (0 =
    unmeasured), ``mamba_mib_per_slot`` = per stage 1.5588 MiB x linear layers.
    ``K0`` contains the mamba pool of the reference (``reference.mamba_slots``);
    every stage costs the difference -- geometry of the pool, no extrapolation
    (the pool is slots x ``mamba_cache_per_req``). More seats than the
    reference computes the card ONLY with this term; without it it stays
    :class:`PCardFormUnmeasured`. The remaining seat terms (request metadata,
    1 -> 4 seats measured: allocated +3, privat_frei -3 MiB) are unmeasured
    above the reference and are named by name in the row.
    """
    from flliper.srt.planner import expert_residency as _er

    n = len(reference.headroom0_mib)
    if tuple(int(x) for x in stage_layers) != tuple(reference.stage_layers):
        raise ValueError(
            "P card: cut %s, the reference (%s) is measured at %s; the Kopfraum (headroom) of "
            "a stage depends on its layer count. Give boots of THIS cut via "
            "--p-card-reference-logs"
            % (list(stage_layers), reference.source, list(reference.stage_layers))
        )
    mamba_priced = (
        int(mamba_slots) > 0
        and int(reference.mamba_slots) > 0
        and len(mamba_mib_per_slot) == n
    )
    if int(seats) > int(reference.seats) and not mamba_priced:
        raise PCardFormUnmeasured(
            "P-card: %d seats (P --max-running-requests), the reference (%s) is at "
            "%d seats measured; more seats are an unmeasured form (more "
            "concurrent chunks in flight, own states per seat), and the "
            "Mamba term is not computable (slots here %d, reference %d, price per "
            "stage %s). Boots of THIS form via --p-card-reference-logs give"
            % (int(seats), reference.source, int(reference.seats), int(mamba_slots),
               int(reference.mamba_slots), list(mamba_mib_per_slot) or "fehlt")
        )
    if len(fractions) != n or len(lru_rows) != n or len(kv_mib) != n:
        raise ValueError(
            "P-card: %d stages, but %d Fractions / %d LRU / %d KV"
            % (n, len(fractions), len(lru_rows), len(kv_mib))
        )
    prompt = int(prompt_tokens) if int(prompt_tokens) > 0 else int(reference.longest_prompt_tokens)
    c = int(chunk)
    n_chunks = max(1, -(-prompt // c))
    last_idx = n_chunks - 1
    out: List[PCardFit] = []
    for s in range(n):
        layer_mib = _elr.stage_total(row_mib, stage_layers, s)
        rows = _er.buffer_rows(
            local_experts=int(num_experts),
            fraction=float(fractions[s]),
            scratch_rows=int(lru_rows[s]),
        )
        t, src = transient_mib(support, s, c)
        draft = 0.0
        if s == n - 1:
            draft = (int(bool(draft_on_p)) - int(bool(reference.draft_on_p))) * float(
                draft_mib_last_stage
            )
        # H41d: the growth saturates at the last growing chunk of the reference
        # (x160: measured over 16 chunks); beyond that no term.
        sat_idx = min(last_idx, int(reference.growth_measured_chunks[s]))
        growth = (
            float(reference.growth_mib_per_token[s]) * sat_idx * int(reference.chunk)
            if use_growth else 0.0
        )
        if reference.growth_cap_mib:
            growth = min(growth, float(reference.growth_cap_mib[s]))
        ref_last = max(0, -(-int(reference.longest_prompt_tokens) // c) - 1)
        extrapolated = last_idx > ref_last
        if lmem_fixed:
            lmem, lsrc = 0.0, "0 (H47-Fix: Run-Write in 1-KiB-Elementen)"
        else:
            lmem = max(float(reference.lmem_mib[s]), float(P_LMEM_RUN_WRITE_MIB[s]))
            lsrc = "%.0f (without H47 fix: measured run-write high mark)" % lmem
        ref_rows = int(reference.buffer_rows[s])
        row_card = (
            max(layer_mib, float(reference.row_card_mib[s]))
            if reference.row_card_mib
            else layer_mib
        )
        co_ref: Optional[float] = None
        co_max: Optional[float] = None
        co = 0.0
        if reference.co_tenant_mib and s < len(reference.co_tenant_mib):
            co_ref = float(reference.co_tenant_mib[s])
            if co_tenant is not None and s < len(co_tenant.max_mib):
                co_max = float(co_tenant.max_mib[s])
                co = max(0.0, co_max - co_ref)
        mamba = (
            (int(mamba_slots) - int(reference.mamba_slots)) * float(mamba_mib_per_slot[s])
            if mamba_priced else 0.0
        )
        rest = (
            float(reference.headroom0_mib[s]) - float(kv_mib[s]) - t - draft - growth - lmem - co
            - mamba
        )
        over = max(0, int(rows) - ref_rows)
        head = rest - rows * layer_mib - over * (row_card - layer_mib)
        at_ref = rest - ref_rows * layer_mib - float(near_oom_mib)
        if at_ref >= 0.0:
            max_rows = ref_rows + int(math.floor(at_ref / row_card))
        else:
            max_rows = int(math.floor((rest - float(near_oom_mib)) / layer_mib))
        out.append(
            PCardFit(
                stage=s,
                card=str(cards[s]) if s < len(cards) else "stage%d" % s,
                fraction=float(fractions[s]),
                buffer_rows=int(rows),
                layer_row_mib=layer_mib,
                row_card_mib=row_card,
                expert_mib=rows * layer_mib + over * (row_card - layer_mib),
                kv_mib=float(kv_mib[s]),
                transient_mib=t,
                transient_ref_mib=transient_mib(support, s, reference.chunk)[0],
                transient_source=src,
                draft_mib=draft,
                prompt_tokens=prompt,
                last_chunk_index=last_idx,
                growth_mib=growth,
                growth_extrapolated=bool(extrapolated and use_growth),
                lmem_mib=lmem,
                lmem_source=lsrc,
                headroom_mib=head,
                near_oom_mib=float(near_oom_mib),
                ceiling_fraction=_er.largest_fraction_for_rows(
                    local_experts=int(num_experts),
                    scratch_rows=int(lru_rows[s]),
                    max_rows=max_rows,
                ),
                ceiling_max_rows=max_rows,
                co_tenant_mib=co,
                co_tenant_ref_mib=co_ref,
                co_tenant_max_mib=co_max,
                seats=int(seats),
                mamba_mib=mamba,
                mamba_slots=int(mamba_slots) if mamba_priced else 0,
                mamba_ref_slots=int(reference.mamba_slots),
                seats_over_reference=max(0, int(seats) - int(reference.seats)),
            )
        )
    return tuple(out)


def _co_tenant_text(fit: PCardFit) -> str:
    if fit.co_tenant_ref_mib is None:
        return "Roommate unmeasured (reference without D log, term 0)"
    if fit.co_tenant_max_mib is None:
        return "Mitbewohner am Referenzpunkt %.0f, Hochstand ungemessen (Term 0)" % (
            fit.co_tenant_ref_mib
        )
    return "Mitbewohner D-TP%d schlafend %.0f am Referenzpunkt, gemessen bis %.0f -> %.0f MiB" % (
        fit.stage, fit.co_tenant_ref_mib, fit.co_tenant_max_mib, fit.co_tenant_mib
    )


def _mamba_text(fit: PCardFit) -> str:
    if not fit.mamba_slots or not fit.mamba_ref_slots:
        return "Mamba slots unmeasured (here %s, reference %s: term 0)" % (
            fit.mamba_slots or "?", fit.mamba_ref_slots or "?")
    return "Mamba %d slots against %d of the reference -> %+.0f MiB" % (
        fit.mamba_slots, fit.mamba_ref_slots, fit.mamba_mib)


def _seats_text(fit: PCardFit, reference: PCardReference) -> str:
    if not fit.seats_over_reference:
        return ""
    return (
        " | SEATS OVER THE REFERENCE (%d instead of %d): only the Mamba term is computed, "
        "the remaining seat terms are unmeasured (1 -> 4 seats: allocated +3, "
        "privat_frei -3 MiB) -- boots of this shape give per --p-card-reference-logs"
        % (fit.seats, reference.seats)
    )


def recut_reference(reference: "PCardReference", stage_layers: Sequence[int], *,
                    layer_kinds: Optional[Sequence[str]],
                    dense_mib_per_layer: Optional[float],
                    mamba_mib_per_linear_layer_per_slot: Optional[float]) -> "PCardReference":
    """The measured reference converted to a different cut.

    The headroom ``K0`` of a stage (headroom without expert rows, KV and
    transient) loses, per added layer, that layer's dense weights and, per added
    LINEAR layer, its Mamba state (slots of the reference x
    MiB per slot); a released layer gives both back. KV and expert rows
    :func:`solve_p_card` computes anyway from the PLAN (KV per attention layer,
    rows x layers of the stage); transient, growth, cohabitants and cap
    stay per card as measured (PROJECTION for the layer count). A
    measured row price (``row_card_mib``) scales with the layer count.
    Not convertible -> :class:`PCutRecutRefused` (W167)."""
    split = tuple(int(x) for x in stage_layers)
    ref_split = tuple(int(x) for x in reference.stage_layers)
    recut_check(ref_split, split, layer_kinds, CARD_MARKER)
    if dense_mib_per_layer is None or not (float(dense_mib_per_layer) > 0.0):
        raise PCutRecutRefused(
            "%s: %s -- cut %s: dense per layer unknown (%r), the Kopfraum (headroom) cannot be "
            "converted." % (RECUT_REFUSAL_CODE, CARD_MARKER, split_text(split), dense_mib_per_layer))
    rate = float(mamba_mib_per_linear_layer_per_slot or 0.0)
    if int(reference.mamba_slots) > 0 and rate <= 0.0:
        raise PCutRecutRefused(
            "%s: %s -- Cut %s: the reference carries %d Mamba-Slots, the price per "
            "of linear layer and slot is unknown." % (
                RECUT_REFUSAL_CODE, CARD_MARKER, split_text(split), int(reference.mamba_slots)))
    _a0, lin0 = stage_kind_counts(layer_kinds, ref_split)
    _a1, lin1 = stage_kind_counts(layer_kinds, split)
    mamba_lin = int(reference.mamba_slots) * rate
    h0 = tuple(
        round(float(reference.headroom0_mib[s]) - (split[s] - ref_split[s]) * float(dense_mib_per_layer)
              - (lin1[s] - lin0[s]) * mamba_lin, 1)
        for s in range(len(split)))
    row_card = tuple(round(float(reference.row_card_mib[s]) * split[s] / ref_split[s], 1)
                     for s in range(len(split))) if reference.row_card_mib else ()
    return msgspec.structs.replace(
        reference, stage_layers=split, headroom0_mib=h0, row_card_mib=row_card,
        source="%s RECUT %s->%s" % (reference.source, split_text(ref_split), split_text(split)))


def role_stage_map(n_stages: int, n_ref: int) -> Optional[Tuple[int, ...]]:
    """AP2 1006: the reference stage each of ``n_stages`` P stages takes its measured
    row from -- by ROLE (the first stage holds the embedding, the last the head and
    the draft, every other neither): first -> 0, last -> ``n_ref - 1``, middle -> 1.
    ``None`` for fewer than two stages on either side (no role to place)."""
    n, r = int(n_stages), int(n_ref)
    if n < 2 or r < 2:
        return None
    mid = 1 if r > 2 else r - 1
    return tuple(0 if s == 0 else (r - 1 if s == n - 1 else mid) for s in range(n))


def restage_reference(reference: "PCardReference", support: "TransientSupport",
                      co_tenant: "CoTenantSpan", stage_layers: Sequence[int],
                      stage_map: Sequence[int], *,
                      layer_kinds: Optional[Sequence[str]],
                      dense_mib_per_layer: Optional[float],
                      mamba_mib_per_linear_layer_per_slot: Optional[float],
                      ) -> Tuple["PCardReference", "TransientSupport", "CoTenantSpan"]:
    """AP2 1006: the measured reference on a DIFFERENT STAGE COUNT (a P = PP<N>
    of another card count). Live stage ``s`` takes every per-stage term of
    reference stage ``stage_map[s]`` (:func:`role_stage_map`: K0, transient,
    growth, co-tenant, cap, LMEM) and its ``K0`` is shifted by the layers it holds
    more or fewer than that reference stage -- the :func:`recut_reference` rule
    (Dense per layer, Mamba per LINEAR layer x the reference's slots), per stage.
    KV and expert rows come from the PLAN in :func:`solve_p_card` as always.
    A HOCHRECHNUNG for the layer count and a BORROW of the stage row: the caller
    names it. Not derivable -> :class:`PCutRecutRefused` (W167)."""
    split = tuple(int(x) for x in stage_layers)
    ref_split = tuple(int(x) for x in reference.stage_layers)
    smap = tuple(int(m) for m in stage_map)
    why = []
    if len(smap) != len(split) or any(not 0 <= m < len(ref_split) for m in smap):
        why.append("Stage assignment %s does not fit %d stages / %d reference stages"
                   % (list(smap), len(split), len(ref_split)))
    if sum(ref_split) != sum(split):
        why.append("Layer sum %d against %d of the reference" % (sum(split), sum(ref_split)))
    if any(n <= 0 for n in split):
        why.append("empty stage in the cut %s" % split_text(split))
    if not layer_kinds:
        why.append("Layer types of the checkpoint unknown")
    elif len(layer_kinds) != sum(split):
        why.append("%d layer types for %d layers" % (len(layer_kinds), sum(split)))
    if dense_mib_per_layer is None or not (float(dense_mib_per_layer) > 0.0):
        why.append("Dense je Layer unbekannt (%r)" % (dense_mib_per_layer,))
    rate = float(mamba_mib_per_linear_layer_per_slot or 0.0)
    if int(reference.mamba_slots) > 0 and rate <= 0.0:
        why.append("the reference carries %d Mamba slots, the price per linear layer and slot "
                   "ist unbekannt" % int(reference.mamba_slots))
    if support.n_stages not in (len(split), len(ref_split)):
        why.append("Transienten-Stuetzpunkte fuer %d Stufen" % support.n_stages)
    if why:
        raise PCutRecutRefused(
            "%s: %s -- cut %s is from the reference (cut %s) not on %d stages "
            "convertible: %s. Give boots of THIS cut as reference (--p-card-reference-logs)."
            % (RECUT_REFUSAL_CODE, CARD_MARKER, split_text(split), split_text(ref_split),
               len(split), "; ".join(why)))
    _a0, lin0 = stage_kind_counts(layer_kinds, ref_split)
    _a1, lin1 = stage_kind_counts(layer_kinds, split)
    mamba_lin = int(reference.mamba_slots) * rate

    def pick(t):
        return tuple(t[m] for m in smap) if t else t

    h0 = tuple(
        round(float(reference.headroom0_mib[m]) - (split[s] - ref_split[m]) * float(dense_mib_per_layer)
              - (lin1[s] - lin0[m]) * mamba_lin, 1)
        for s, m in enumerate(smap))
    row_card = tuple(round(float(reference.row_card_mib[m]) * split[s] / ref_split[m], 1)
                     for s, m in enumerate(smap)) if reference.row_card_mib else ()
    tag = "RESTAGE %s->%s Stufen %s" % (split_text(ref_split), split_text(split),
                                         ",".join(str(m) for m in smap))
    ref = msgspec.structs.replace(
        reference, stage_layers=split, headroom0_mib=h0, headroom_mib=pick(reference.headroom_mib),
        buffer_rows=pick(reference.buffer_rows), kv_mib=pick(reference.kv_mib),
        cap_mib=pick(reference.cap_mib), peak_mib=pick(reference.peak_mib),
        private_free_mib=pick(reference.private_free_mib),
        growth_mib_per_token=pick(reference.growth_mib_per_token),
        growth_measured_chunks=pick(reference.growth_measured_chunks),
        lmem_mib=pick(reference.lmem_mib), row_card_mib=row_card,
        co_tenant_mib=pick(reference.co_tenant_mib), growth_cap_mib=pick(reference.growth_cap_mib),
        source="%s %s" % (reference.source, tag))
    if support.n_stages == len(split) and len(split) != len(ref_split):
        sup = support   # already staged for the live count (the launcher's inventory view)
    else:
        sup = TransientSupport(model=support.model, points=tuple(
            TransientPoint(chunk=p.chunk, mib=tuple(p.mib[m] for m in smap), source=p.source)
            for p in support.points))
    co = CoTenantSpan(
        max_mib=tuple(float(co_tenant.max_mib[m]) if m < len(co_tenant.max_mib) else 0.0 for m in smap),
        source="%s %s" % (co_tenant.source, tag))
    return ref, sup, co


def recut_card_line(ref_split: Sequence[int], split: Sequence[int],
                    fits: Sequence["PCardFit"], *, dense_mib_per_layer: float,
                    mamba_mib_per_linear_layer: float) -> str:
    """``PP-CUT RECUT ref=<Schnitt> -> <Schnitt> P-KARTE: Decke je Stufe``."""
    decke = " | ".join(
        "stage%d f %s (<= %d Zeilen, Kopfraum %.0f MiB)" % (
            f.stage, "KEINE" if f.ceiling_fraction is None else "%.3f" % f.ceiling_fraction,
            f.ceiling_max_rows, f.headroom_mib) for f in fits)
    return ("%s ref=%s -> %s P-KARTE: Decke %s; K0 je Stufe um Dense %.0f MiB/Layer und Mamba "
            "%.1f MiB moved per linear layer, KV and rows from the plan"
            % (RECUT_MARKER, split_text(ref_split), split_text(split), decke,
               float(dense_mib_per_layer), float(mamba_mib_per_linear_layer)))


def describe_p_card(fit: PCardFit, reference: PCardReference) -> str:
    s = fit.stage
    ceiling = "KEINE" if fit.ceiling_fraction is None else "%.3f" % fit.ceiling_fraction
    return (
        "%s stage%d (%s) prompt=%d: Referenz %s (%d Sitze%s) Kopfraum Chunk 0 %.0f = cap "
        "%.0f - peak "
        "%.0f - privat_frei %.0f MiB at %d rows, KV %.0f, chunk %d; here f %.4f -> %d "
        "Rows (%+.0f MiB; per row over the reference %.1f, image %.1f), KV %.0f (%+.0f), "
        "Transiente %.0f (%+.0f, %s)%s, Chunk-Wachstum am Chunk %d %.0f MiB (%.1f je "
        "16k, saturates after chunk %d, measured over %d token%s), LMEM %s, %s, %s -> "
        "Kopfraum %.0f MiB (near-OOM %.0f) -> "
        "%s | KARTEN-DECKE f %s (<= %d Zeilen)%s"
        % (
            CARD_MARKER,
            s,
            fit.card,
            fit.prompt_tokens,
            reference.source,
            reference.seats,
            (", hier %d" % fit.seats) if fit.seats else "",
            reference.headroom_mib[s],
            reference.cap_mib[s],
            reference.peak_mib[s],
            reference.private_free_mib[s],
            reference.buffer_rows[s],
            reference.kv_mib[s],
            reference.chunk,
            fit.fraction,
            fit.buffer_rows,
            fit.expert_mib - reference.buffer_rows[s] * fit.layer_row_mib,
            fit.row_card_mib,
            fit.layer_row_mib,
            fit.kv_mib,
            fit.kv_mib - reference.kv_mib[s],
            fit.transient_mib,
            fit.transient_mib - fit.transient_ref_mib,
            fit.transient_source,
            (" Draft %+.0f" % fit.draft_mib) if fit.draft_mib else "",
            fit.last_chunk_index,
            fit.growth_mib,
            reference.growth_mib_per_token[s] * 16384,
            reference.growth_measured_chunks[s],
            reference.longest_prompt_tokens,
            ", prompt longer than measured: EXTRAPOLATION" if fit.growth_extrapolated else "",
            fit.lmem_source,
            _co_tenant_text(fit),
            _mamba_text(fit),
            fit.headroom_mib,
            fit.near_oom_mib,
            fit.verdict,
            ceiling,
            fit.ceiling_max_rows,
            _seats_text(fit, reference),
        )
    )


def p_card_refusal_text(
    fits: Sequence[PCardFit], reference: PCardReference, *, chunk: int
) -> Optional[str]:
    bad = [f for f in fits if f.refused]
    if not bad:
        return None
    return (
        "%s (P, chunk %d, prompt %d): the expert residency fits in the budget, but not "
        "auf die KARTE am letzten Chunk -- %s. Gemessen: Kopfraum am Chunk 0 von %s, "
        "shifted by buffer (per row over the reference at the measured price), KV, "
        "Chunk-Transiente, Draft, Chunk-Wachstum der Peak, den Run-Write-LMEM und den "
        "Co-resident high-water mark (sleeping D-rank of the same card); "
        "fnFL2x121 (FR_P[0] 0.45) and x122 (0.40) died in the first 16k chunk, "
        "fnFL2x149 (0.351) in the second at the Run-Write-LMEM (H47), fnFL2x164 (0.410, "
        "4 seats) in the fourth on chunk growth (H59). "
        "Groesste tragbare Fraction je Stufe: %s."
        % (
            CARD_REFUSAL_CODE,
            int(chunk),
            fits[0].prompt_tokens if fits else 0,
            "; ".join(
                "stage%d (%s) f %.4f -> %d Zeilen, Kopfraum %.0f MiB < near-OOM %.0f"
                % (f.stage, f.card, f.fraction, f.buffer_rows, f.headroom_mib, f.near_oom_mib)
                for f in bad
            ),
            reference.source,
            ",".join(
                "KEINE" if f.ceiling_fraction is None else "%.3f" % f.ceiling_fraction
                for f in fits
            ),
        )
    )


#: H47: the run-write LMEM per P-stage WITHOUT fix, MiB -- the measured
#: High watermark (x149/x151 PP0 cap -1457/-1456; x146 PP1 -150, PP2 -48). Law
#: stack = run/32 - 64 B per resident thread (SM x 1536), once per card.
P_LMEM_RUN_WRITE_MIB = (1457.0, 150.0, 48.0)


def arena_write_lmem_fixed() -> bool:
    """Does THIS tree carry the H47 fix (``arena_write.RUN_ELEMENT_BYTES``)?"""
    try:
        from flliper.srt.pdflip import arena_write as _aw
    except Exception:  # noqa: BLE001 -- without module no run write, thus no LMEM
        return True
    return hasattr(_aw, "RUN_ELEMENT_BYTES")
