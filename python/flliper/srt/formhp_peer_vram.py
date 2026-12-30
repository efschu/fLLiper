"""formhp-peervram-1102 (v2, review 74): the two 3080s' VRAM in a prefill chunk -- measured per row, priced by the chunk fit, trimmed on the peer.

Finding (230ai ``..._6237a6311d_1102_205149.D.log`` l.13805 / 14874 / 14877 / 15505; 230ag ``..._862730a3c3_1102_193243.D.log``: 152
peer NEAR-OOM / UNBOOKED lines): TP1 / TP2 (RTX 3080, 20480 MiB) in ``phase=serve`` with "CUDA free at the peak 3 / 13 MiB < 400 (hard line)", ``torch
allocated 345`` flat and the allocator's reserved set 2158 -> 2602 MiB (cache 1813 -> 2257 within 20 s) beside the prefill chunks of 700-900 rows. The peer
ledger books 20077 of 20480 MiB (experts 16815 + non-expert runtime 3262): free 403 MiB at rest. ``formhp_chunk_fit`` priced ONLY the host card
(``decide`` has no peer term), and ``trim_general_cache`` has ONE call site (``ChunkFit.decide``, host process): nothing returned the peers' cache.

BOOKING (review 74 MUST 1) is the ledger's own ratchet and it works per card, step by step: the store (formhp-vram-ledger-1102z3.json, cards 1 / 2)
learned +399 / +389 MiB from the loaded boot 193324 (booked remainder 320, ``serve`` deviation +398.9 / +398.9, min margin -396.6) and books 768
since 203952; the next loaded boot 205858 (1642 s) ends at margin +1.4 / -98.6 MiB (``serve`` +1.1 / +101.1): peer 2 books +101 more next time. Boots
that serve < STEP_DOWN_SERVE_S (the GPU-fault boots of 20:39 / 20:52) neither raise nor lower it. This module adds NOTHING to the plan: a second
blanket booking beside the learned remainder would double count it. What it adds is the INTERIM -- what a boot does while the ratchet has not
converged: the chunk width the peer card carries, and the cache the peer gives back.

* PEER side (``attach_peer`` from ``PeerColdExecutor.__init__``):
  - ``round_start`` (every round, ``PeerColdExecutor.idle_tick``, under the lane boundary): one driver read; under the trim line (hard line + user
    reserve + headroom) the whole-free allocator cache goes back through the host's routine (``trim_general_cache``: measured trigger, measured
    return); the trim is TIMED (cudaFree is a device sync); the card's free and trimmable cache are published on the shared board.
    Switch ``FLLIPER_FORMHP_PEER_VRAM_TRIM`` (default on).
  - ``prefill_begin`` / ``prefill_end(tokens)``: the round's transient = allocator peak since the round began, through ``formhp_peak_watch`` (the
    other components of the process re-base the raw counter: forward_peak before every forward, vram_peak_window at every extend / window end --
    a raw ``reset_peak_memory_stats`` here would truncate theirs and be truncated by them, an UNDER-measure in the OOM direction) minus the
    allocated bytes at the start. Price line a + b x rows over the last 64 rounds with at least ``MIN_ROWS`` rows: b = the Theil-Sen slope
    (``formhp_pdconc.robust_line``, the chunk fit's own line), a = the UPPER residual (``UPPER_Q``) -- not max(MiB / row), which let a fixed part
    seal the width (340 MiB / 64 rows = 5.3 MiB/row; the widenfit lesson).
  - ``note_ledger``: the lowest peak-aware free of the round and the NEAR-OOM count, from the peer ledger's evaluation.
* HOST side (``attach_host`` from ``HostPeerCold.__init__``): ``cap_rows`` -- per peer card ``rows_i = (free_i + trimmable_i - PLAN line - a_i) / b_i``
  (page aligned; the plan line = 1 GB + user reserve, the admission-sizing target of rule 24.10.). Only when that gives less than one page does the
  HARD near-OOM line (400 MiB + user reserve, the floor) serve, as a named soft fallback, with the maximum positive residual as the intercept.
  A card is never refused: below one page's price at the hard line the width is ONE page and the effect line says so. A peer that has not measured a line
  yet is priced by a SEED (``formhp_plan.peer_prefill_transient_mib_for``: COMPUTED, not measured, fused_marlin_moe buffers only) until its first
  rounds measure it; the first measured round's seed / measured ratio is reported. ``FLLIPER_FORMHP_PEER_VRAM_FIT`` (default on) switches the cap, independent of the trim.
* FEATURE-EFFECT ``peer-vram-fit`` (min free, binding card, price source, a / b) and ``peer-vram-trim`` (trims, ms per trim, MiB returned, NEAR-OOM).

formhp-peerroom-1104 (package C, plan v7 rank 3, ``FLLIPER_FORMHP_PEER_ROOM``, default ON): the peer price is NOT a line in the chunk's rows.
Finding (230bl ``..._e927864c93_1104_120613.D.log`` "peer1 binds 2688 rows (free 557 + trimmable 1009 - plan line = 542 MiB; measured price
62 + 0.1749 MiB/row)", 212 ``peer_cap`` refusals; 230bm b up to 0.69 MiB/row): a peer round's transient has two terms and BOTH saturate --
  (1) the cold staging, ``PeerColdExecutor.stage_copy``: raw(l) + Marlin(l) + raw(l + 1) of the window's cold rows (3 x 2.64 MiB each, NVFP4), at most
      the ring (64) = 506 MiB -- the plan books exactly that ("cold ring 506 MiB"). Its rows per window grow with the chunk only until ~2k rows
      (PREFILLCLOCK 230bj+230bl, cold experts per layer: p50 5 at < 512 rows, 17 at 1-1.5k, 43-56 from 2k on);
  (2) the row tensors, at most ONE exchange sub-chunk (2048 rows) at a time: h bf16 + resident partial bf16 + fp32 cast + cold partial fp32 + sum
      fp32 = hidden x 16 B = 0.039 MiB per row (fused_marlin_moe's cache13 / cache2 are HELD, formhp_peer_scratch).
The line over the last 64 rounds (agent load: p50 ~430 rows) measured the RISE of (1) as a per-row slope and extrapolated it: 448 rows priced
62 + 78 = 140 MiB against 482-497 measured, 5511 rows priced 1026 MiB against 555 measured (230bj). The room price is
  price(R) = a + ring_cap x staging_per_ring_row + b x min(R, knee),
a / b fitted on (min(rows, knee), transient - the round's staging bound), b never below the row tensors' physics. The staging is not the chunk's: the
peer sizes its ring to the room (``ring_cap``: the cold rows that fit beside a FULL sub-chunk's row tensors above the card's own line, published as ST_CAP,
which the host's split already respects) instead of the host narrowing every chunk. A chunk then is bound by a peer only when not even ONE ring row
fits beside a full sub-chunk. FEATURE-EFFECT ``peer-room`` (host): peer MiB per row against the physics, peer_cap binds, ring cut, peer NEAR-OOM.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PEERVRAM"
MIB = 1 << 20
#: prefill rounds kept for the price line
WINDOW_ROUNDS = 64
#: a round is a price sample from this many rows (shorter rounds measure the fixed part)
MIN_ROWS = 64
#: the upper residual of the price line's intercept (the line must carry the worst recent rounds, not the median)
UPPER_Q = 0.9
#: the slope below this (MiB per row) is a flat line: the width is bound by the intercept alone
B_MIN = 1e-4
NEAR_OOM_MIB = 400
#: nemochonk-422b-1225 (FORMHP-PEER-RING-AIR): MiB a card keeps free above the hard line (near-OOM + the user's reserve) when its ring of streamed experts is full (:func:`ring_cap`); also in the switch
#: file: 624 = what the 5090's plan line of 1024 left of the rings, to measure the partners' share of a prefill in one run
RING_AIR_ENV, RING_AIR_MIB = "FLLIPER_FORMHP_PEER_RING_AIR_MIB", 100
#: where the next prefill round's larger ring does not fit beside the last one's buffers, a trim gives them back if they are more than this
LEFTOVER_MIB = 32

_P: Dict[str, Any] = {"share": None, "card": 0, "dev": None, "a0": 0, "f0": None, "watch": None, "samples": deque(maxlen=WINDOW_ROUNDS), "minfree": None,
                      "near": 0, "trims": 0, "trim_mib": 0, "trim_ms": 0.0, "said_b": 0.0, "n": 0, "last_free": None, "last_alloc_mib": 0.0,
                      "last_drop_mib": 0.0, "minfree_round": None, "sub": 0, "sblob": 0.0, "phys": 0.0, "line": None, "last_ret": None,
                      "cap_said": None, "cap_said_t": 0.0, "stage": 0.0, "bd_on": False, "bd_tokens": 0, "lent": None}
#: P4 (review s4d): the board-only publisher runs at EVENTS only (the first round after the attach, a prefill round's end, an applied control record) -- ``due`` says one is owed
_PUB: Dict[str, Any] = {"due": True, "cost_us": deque(maxlen=256), "n": 0, "skipped": 0, "last_t": 0.0, "by_age": 0}
#: N1 (delta review): the producer keeps the consumer's freshness contract -- the host counts a free figure stale after ``formhp_vram_haus.FREE_FRESH_S`` (5 s) of the PEER's stamp;
#: a round boundary publishes again when the last publication is older than half of it (a ``time.monotonic()`` compare at the boundary: no thread, no timer)
PUB_MAX_AGE_S = 2.5
#: the host ages a figure against the peer's stamp after this many seconds (= formhp_vram_haus.FREE_FRESH_S; pinned equal by a test)
PUB_STALE_S = 5.0
#: nemochonk-422b-1225: a card whose report is older than that is rung before a width is planned on it, and so long waited for (its report takes 0.1 ms once it looks), looked at every ASK_STEP_S; after a
#: card that stayed silent nobody is rung again for ASK_PAUSE_S
ASK_WAIT_S, ASK_STEP_S, ASK_PAUSE_S = 0.005, 0.0001, 1.0
ASKED: Dict[str, float] = {"n": 0, "silent": 0, "ms_max": 0.0, "next_t": 0.0}


def _now() -> float:
    return time.monotonic()


def hash_uuid(uuid: str) -> float:
    """A 48-bit hash of an NVML UUID as a board value (exact in a float64); 0.0 for an empty UUID."""
    import hashlib

    return float(int(hashlib.sha1(str(uuid).encode()).hexdigest()[:12], 16)) if uuid else 0.0


def _peer_uuid() -> str:
    """The NVML UUID of THIS process's card (once, at the attach: ``current_device_uuid`` enumerates the cards -- never per round)."""
    from flliper.srt.registry import nvml as N

    return N.current_device_uuid() or ""


#: HOST: the physical-card free reader: ``reader(uuid_hash) -> free MiB | None`` (tests inject one)
NVML: Dict[str, Any] = {"reader": None, "handles": None, "err": "", "n": 0, "fail": 0, "us": deque(maxlen=256)}


def set_nvml_reader(fn: Optional[Callable[[int], Optional[float]]]) -> None:
    NVML.update(reader=fn, handles=None, err="")


def _default_nvml_reader(uuid_h: int) -> Optional[float]:
    """nvmlDeviceGetMemoryInfo(handle).free of the card whose UUID hashes to ``uuid_h`` -- a persistent NVML init, the handles resolved once (the container sees every card of the 595
    driver whatever CUDA_VISIBLE_DEVICES says); one driver call per read."""
    if NVML["err"]:
        return None
    if NVML["handles"] is None:
        from flliper.srt.registry import nvml as N

        py = N._pynvml()
        py.nvmlInit()   # reference-counted, kept for the process (no shutdown: the reads must stay cheap)
        hs = {}
        for i in range(py.nvmlDeviceGetCount()):
            h = py.nvmlDeviceGetHandleByIndex(i)
            hs[int(hash_uuid(N._decode(py.nvmlDeviceGetUUID(h))))] = h
        NVML["handles"], NVML["py"] = hs, py
    h = NVML["handles"].get(int(uuid_h))
    return None if h is None else float(NVML["py"].nvmlDeviceGetMemoryInfo(h).free) / MIB


def reserve_taken_mib(card: int, reserve_mib: float) -> float:
    """HOST: how much of the user's reserve on the partner card behind board row ``card`` other programs hold already (``registry.others``): beside its free memory only the rest has to stay free. The card is the
    one :func:`nvml_free_mib` reads. 0 = nothing, or the host's NVML does not see the card (a V100): the whole reserve then. Never raises."""
    if float(reserve_mib) <= 0.0:
        return 0.0
    try:
        v = view(card)
        uh = int(v.get("uuid_h", 0.0)) if v else 0
        if not uh:
            return 0.0
        if _UUIDS is None or uh not in _UUIDS:
            _find_uuids()
        uuid = (_UUIDS or {}).get(uh)
        if not uuid:
            return 0.0
        from flliper.srt.registry.others import left

        r = int(float(reserve_mib)) << 20
        return float(r - left(r, uuid)) / MIB
    except Exception:  # noqa: BLE001 -- no figure: the whole reserve stays free
        return 0.0


#: {hash: UUID} of the cards this driver knows, looked up once
_UUIDS: Optional[Dict[int, str]] = None


def _find_uuids() -> None:
    global _UUIDS
    from flliper.srt.registry import nvml as N

    _UUIDS = {int(hash_uuid(d.uuid)): d.uuid for d in N.list_devices()}


def nvml_free_mib(card: int) -> Optional[float]:
    """HOST: ``_host_nvml_free_mib`` (the host's own NVML), and for a V100 WORLD MEMBER the host's NVML cannot see (595 driver, the V100 are in their own mount namespace) the member's reading over
    its ask socket (z1b27-1115, V100H: ``formhp_peer_vramask.member_free_mib``). None = neither. Never raises."""
    v = _host_nvml_free_mib(card)
    if v is not None or int(card) < 3:
        return v
    try:
        from flliper.srt import formhp_peer_vramask as _nv2

        return _nv2.member_free_mib(int(card))
    except Exception:  # noqa: BLE001 -- no figure, as before
        return None


def _host_nvml_free_mib(card: int) -> Optional[float]:
    """HOST: the driver's free MiB of the PHYSICAL card behind board row ``card`` right now (NVML is the truth for "does it fit"; nothing aged). None = the row names no card, NVML
    cannot answer (named once, ``NVML['err']``): the caller falls back to the peer's own figure with its age check. Never raises."""
    v = view(card)
    uh = int(v.get("uuid_h", 0.0)) if v else 0
    if not uh:
        return None
    t0 = time.perf_counter()
    try:
        out = (NVML["reader"] or _default_nvml_reader)(uh)
    except Exception as exc:  # noqa: BLE001 -- the peer's figure then
        NVML["fail"] += 1
        if not NVML["err"] and NVML["reader"] is None:
            NVML["err"] = f"{type(exc).__name__}: {exc}"
            logger.warning("%s NVML free read unavailable (%s): the 3080 figures fall back to the peers' own publication with its age check", MARK, NVML["err"])
        return None
    NVML["n"] += 1
    NVML["us"].append((time.perf_counter() - t0) * 1e6)
    if out is not None and int(card) not in NVML.setdefault("said", set()):
        NVML["said"].add(int(card))
        logger.info("FORMHP-VRAMBOSS src=nvml card=%d: the free memory is the driver's (nvmlDeviceGetMemoryInfo.free, read at the planning event), %.0f MiB at the first read; the peer's "
                    "publication serves only its allocator cache", int(card), float(out))
    if NVML["n"] % 256 == 1:
        try:
            from flliper.srt import feature_effect as fe

            u = sorted(NVML["us"])
            fe.register("peer-vram-nvml", "nvml_read_us_p50", 0.0, None, cost="one nvmlDeviceGetMemoryInfo per planning event", lower_is_better=True,
                        physics_src="the host's own NVML read of the physical card")
            fe.observe("peer-vram-nvml", u[len(u) // 2])
            fe.observe("peer-vram-nvml", float(NVML["n"]), key="reads")
            fe.observe("peer-vram-nvml", float(NVML["fail"]), key="failed")
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    return None if out is None else float(out)

_H: Dict[str, Any] = {"share": None, "ratio": {}, "stepped": set(), "near_seen": {}, "room_said": False}
#: formhp-peerroom-1104: row-tensor bytes per hidden unit a peer holds for one sub-chunk row (h bf16 2 + resident partial bf16 2 + fp32 cast 4 + cold
#: partial fp32 4 + their sum fp32 4; formhp_worker_forward peer serve loop) -- the physics floor of the room line's slope
ROW_BYTES_PER_HIDDEN = 16
#: a ring-cap change is said when it moved this many rows from the last said one (or ROOM_SAY_S passed) -- the free bytes move every round
ROOM_SAY_ROWS = 4
ROOM_SAY_S = 60.0
#: formhp-peernearoom-1103 (review M2): a peer death at most this many seconds after the NEAR-OOM the PEER stamped on its board row is a near-OOM death
#: of that card (230be: NEAR-OOM, PEER-DEAD; the causal chain is ledger evaluation -> heartbeat stale 5 s x 2 hits)
NEAR_DEATH_WINDOW_S = 15.0
_SEED: List[Tuple[float, float]] = []                                  # the boot's model price once it is a real figure (model_price)

#: test hook: replaces ``torch.cuda`` (CPU tests); production leaves it None
MEM: Dict[str, Any] = {"cuda": None}


def _cols():
    from flliper.srt.layers.moe import formhp_peer_cold as PC

    return PC


def _cuda() -> Any:
    if MEM["cuda"] is not None:
        return MEM["cuda"]
    import torch

    return torch.cuda


class _Torch:
    """``trim_general_cache(torch, ...)`` reads ``torch.cuda.*``."""

    def __init__(self, cuda: Any):
        self.cuda = cuda


def _switch(name: str) -> bool:
    from flliper.srt import formhp_chunk_fit as CF

    return CF._switch(name)


# ---------------------------------------------------------------------------------------------------------------------------------
# the price line
# ---------------------------------------------------------------------------------------------------------------------------------
def fit_price(samples: List[Tuple[int, float]], q: float = UPPER_Q) -> Optional[Tuple[float, float, float]]:
    """``(a MiB, b MiB/row, a_max MiB)`` of the prefill transient over ``(rows, MiB)`` rounds: b = ``formhp_pdconc.robust_line``'s Theil-Sen slope (its
    gate: >= PREFILL_FIT_MIN_ROUNDS rounds, rows spread >= PREFILL_FIT_MIN_SPREAD), a = the ``q``-quantile of the residuals ``MiB - b x rows`` (>= 0;
    the planning intercept: the ~620 MiB corridor above the hard line absorbs the tail), a_max = the MAXIMUM positive residual (review 74b (b): the
    intercept wherever the HARD line is the target, i.e. the fallback). None = not measured yet."""
    from flliper.srt import formhp_pdconc as _pdc

    pts = [(int(r), float(m)) for r, m in samples if int(r) > 0]
    line = _pdc.robust_line(pts)
    if line is None:
        return None
    b = max(0.0, float(line[1]))
    res = sorted(m - b * r for r, m in pts)
    a = max(0.0, res[min(len(res) - 1, int(q * (len(res) - 1) + 0.5))])
    return a, b, max(a, max(0.0, res[-1]))


def fit_room(samples: List[Tuple[int, float]], b_floor: float = 0.0, q: float = UPPER_Q) -> Optional[Tuple[float, float, float]]:
    """formhp-peerroom-1104: ``(a, b, a_max)`` of the peer's ROW term over ``(min(rows, knee), transient - staging)`` rounds. b = the Theil-Sen slope
    (``formhp_pdconc.robust_line``) where its gate passes, else 0 (rounds all at the knee: no slope to measure, the term sits at its saturation), never
    below ``b_floor`` (the row tensors' physics: they exist whatever the fit says); a = the ``q``-quantile of the residuals (>= 0), a_max = the largest
    positive residual (the hard-line intercept). None below PREFILL_FIT_MIN_ROUNDS rounds."""
    from flliper.srt import formhp_chunk_fit as _CF
    from flliper.srt import formhp_pdconc as _pdc

    pts = [(int(r), float(m)) for r, m in samples if int(r) > 0]
    if len(pts) < int(_CF.PREFILL_FIT_MIN_ROUNDS):
        return None
    line = _pdc.robust_line(pts)
    b = max(float(b_floor), max(0.0, float(line[1])) if line is not None else 0.0)
    res = sorted(m - b * r for r, m in pts)
    a = max(0.0, res[min(len(res) - 1, int(q * (len(res) - 1) + 0.5))])
    return a, b, max(a, max(0.0, res[-1]))


def model_price() -> Tuple[float, float]:
    """A SEED, named as one (review 74b (c)): ``formhp_plan.peer_prefill_transient_mib_for`` at the boot's geometry is COMPUTED, not measured
    (formhp_plan.py: it counts the fused_marlin_moe buffers only, and its ``sub_chunk_rows`` is the plan's 2048 while the host passes chunk rows),
    taken here as a line through the origin: MiB per row at 2048 rows. It prices a peer only until that peer measured its own line, and the
    first measured round's seed / measured ratio goes on the effect line (``seed_over_measured``).

    v3.1: asked only when a card needs it (``cap_rows``), and kept per boot in ``_SEED`` once it is a real figure: the geometry is fixed per boot, and the
    lookup imports ``formhp_plan`` (-> ``formhp_construct`` -> ``formhp_control``), which a decision on a host without any peer board must not pull in
    (a CPU test with a stubbed ``torch`` bound the stub into ``formhp_control.torch`` for the whole process: 31 foreign kv_elastic tests failed)."""
    if _SEED:
        return _SEED[0]
    try:
        from flliper.srt import formhp_model_geometry as _fmg
        from flliper.srt import formhp_plan as _fp

        rows = 2048
        got = (0.0, float(_fp.peer_prefill_transient_mib_for(_fmg.boot_geometry(), rows)) / rows)
        if got[1] > 0.0:
            _SEED[:] = [got]
        return got
    except Exception:  # noqa: BLE001 -- no geometry: no model price (the peer caps only once it measured)
        return 0.0, 0.0


# ---------------------------------------------------------------------------------------------------------------------------------
# PEER side
# ---------------------------------------------------------------------------------------------------------------------------------
def attach_peer(share: Any, card: int, device: Any) -> None:
    """``PeerColdExecutor.__init__``: this process publishes on ``share.stats[card]``."""
    _P.update(share=share, card=int(card), dev=device, watch=None, samples=deque(maxlen=WINDOW_ROUNDS), minfree=None, near=0, trims=0, trim_mib=0,
              trim_ms=0.0, said_b=0.0, n=0, last_free=None, a0=0, f0=None, last_alloc_mib=0.0, last_drop_mib=0.0, minfree_round=None,
              sub=0, sblob=0.0, phys=0.0, line=None, last_ret=None, cap_said=None, cap_said_t=0.0, stage=0.0, bd_on=False, bd_tokens=0,
              low_said=float("-inf"), low_n=0, lent=None)
    _PUB.update(due=True, n=0, skipped=0, last_t=0.0, by_age=0)
    try:   # the physical card this row is (the host reads NVML for it itself)
        _row_ = share.stats[int(card)]
        _row_[_cols().ST_PV_UUID] = hash_uuid(_peer_uuid())
    except Exception:  # noqa: BLE001 -- 0 = unknown: the host uses the peer's own figure (with its age check)
        pass
    _PUB["cost_us"].clear()


def room_on() -> bool:
    """``FLLIPER_FORMHP_PEER_ROOM`` (environ.py, default ON; 0 = the linear price of formhp-peervram-1102 and the ring as booked -- bisect only)."""
    return _switch("FLLIPER_FORMHP_PEER_ROOM")


def _room_active() -> bool:
    """The peer side runs the room price: switched on and the knee is known (``set_room_geometry`` with the exchange's sub-chunk rows)."""
    return int(_P["sub"]) > 0 and room_on()


def set_room_geometry(sub_rows: Optional[int], staging_mib_per_ring_row: float, hidden: Optional[int] = None) -> None:
    """formhp-peerroom-1104 (``PeerColdExecutor.__init__``, after ``attach_peer``): the rows knee (the exchange's prefill sub-chunk: the peer holds one
    sub-chunk's row tensors at a time), the MiB one ring row of cold staging holds, the hidden size (the row tensors' physics). Published on the board
    (ST_PV_SUB / ST_PV_SBLOB / ST_PV_PHYS); ``sub_rows`` None / 0 or the switch off publishes 0 = the host prices this card linearly as before."""
    sub = int(sub_rows or 0) if room_on() else 0
    _P["sub"], _P["sblob"] = max(0, sub), max(0.0, float(staging_mib_per_ring_row or 0.0))
    _P["hidden"], _P["phys"] = int(hidden or 0), float(int(hidden or 0) * ROW_BYTES_PER_HIDDEN) / MIB
    row = _row()
    if row is None:
        return
    try:
        PC = _cols()
        row[PC.ST_PV_SUB], row[PC.ST_PV_SBLOB], row[PC.ST_PV_PHYS] = float(_P["sub"]), float(_P["sblob"]), float(_P["phys"])
    except Exception:  # noqa: BLE001 -- an old board: the linear price
        _P["sub"] = 0
        return
    if _P["sub"] > 0:
        logger.info("%s PEERROOM on card=%d: price = a + ring_cap x %.2f MiB staging per ring row + b x min(rows, %d) (row tensors >= %.4f MiB/row = hidden "
                    "x %d B; a / b fitted on the round's transient less its staging bound); the ring the host's split may use = min(ring, the staging that "
                    "fits beside a full sub-chunk above the plan line), never below 1; FLLIPER_FORMHP_PEER_ROOM=0 = the linear price (bisect)", MARK,
                    _P["card"], _P["sblob"], _P["sub"], _P["phys"], ROW_BYTES_PER_HIDDEN)


def row_takes(bytes_per_hidden: int, who: str) -> None:
    """A row of a sub-chunk takes less on this card from now on (FORMHP-PEER-SUMS: one buffer of sums where there were three, seen in a whole pass): the slope of its price may go down as far as that. The price itself is
    measured, as ever. It never goes back up: whoever says this says it for every way his rows can go."""
    was, now = float(_P["phys"]), float(int(_P.get("hidden") or 0) * int(bytes_per_hidden)) / MIB
    row = _row()
    if row is None or not 0.0 < now < was:
        return
    try:
        row[_cols().ST_PV_PHYS] = now
    except Exception:  # noqa: BLE001 -- an old board: the price stays where it was
        return
    _P["phys"] = now
    logger.info("%s PEERROOM card=%d: a row takes %d B a hidden unit at the least, not %d (%s): the price's slope may go down to %.4f MiB/row from %.4f", MARK, _P["card"], int(bytes_per_hidden),
                round(was * MIB / int(_P["hidden"])), who, now, was)


def prefill_active() -> bool:
    """formhp-peerstage-1103: a prefill round is in flight on this peer (its peak watch is open) -- the host's CHUNK-FIT priced it up to the plan line,
    so a side allocation (the swap staging) has no room beside it."""
    return _P["share"] is not None and _P["watch"] is not None


def price_reserved_on() -> bool:
    """``FLLIPER_FORMHP_PEER_VRAM_PRICE_RESERVED`` (environ.py, default ON; 0 = the price from the allocated peak alone, as before)."""
    return _switch("FLLIPER_FORMHP_PEER_VRAM_PRICE_RESERVED")


def _alloc_reserved(cuda: Any, dev: Any) -> Tuple[int, int]:
    """formhp-peerreserved-1103 (review S8): (allocated, reserved) bytes -- ONE raw allocator stats call on the real device (``memory_reserved`` and
    ``memory_allocated`` each flatten the whole nested stats dict, formhp-memstat-1028); the test hook's readers otherwise."""
    if MEM["cuda"] is None:
        try:
            import torch

            idx = dev.index if isinstance(dev, torch.device) and dev.index is not None else torch.cuda.current_device()
            st = torch._C._cuda_memoryStats(int(idx))
            return int(st["allocated_bytes"]["all"]["current"]), int(st["reserved_bytes"]["all"]["current"])
        except Exception:  # noqa: BLE001 -- the public readers
            pass
    return int(cuda.memory_allocated(dev)), int(cuda.memory_reserved(dev))


def detach_peer() -> None:
    _P.update(share=None, watch=None, bd_on=False, bd_tokens=0, lent=None)


def note_event() -> None:
    """P4: something that can move this card's free bytes happened (a prefill round ended, a control / ROWS record was applied): the next round boundary publishes."""
    _PUB["due"] = True


def publish_due() -> bool:
    """P4: the board-only publisher's gate at the round boundary -- True once per event (and once after the attach); a decode round with no event publishes nothing (``skipped`` counts it)."""
    if _PUB["due"]:
        return True
    if _now() - float(_PUB["last_t"]) > PUB_MAX_AGE_S:   # N1: by age -- a figure the host would count stale is never left standing while rounds (or idle polls) pass
        _PUB["due"] = True
        _PUB["by_age"] += 1
        return True
    _PUB["skipped"] += 1
    return False


def _note_publish_cost(us: float) -> None:
    """P4: the cost of one publication in microseconds (p50 / p99 over the last 256) on the FEATURE-EFFECT line ``peer-vram-publish`` (every 64th call; never raises)."""
    _PUB["cost_us"].append(float(us))
    _PUB["n"] += 1
    if _PUB["n"] % 64 != 1:
        return
    try:
        from flliper.srt import feature_effect as fe

        v = sorted(_PUB["cost_us"])
        fe.register("peer-vram-publish", "publish_us_p50", 0.0, None, cost="one driver read + one allocator stats call + ~8 board stores, at events only",
                    lower_is_better=True, physics_src="the peer's own board-only publication")
        fe.observe("peer-vram-publish", v[len(v) // 2])
        fe.observe("peer-vram-publish", v[min(len(v) - 1, int(0.99 * len(v)))], key="publish_us_p99")
        fe.observe("peer-vram-publish", float(_PUB["n"]), key="publishes")
        fe.observe("peer-vram-publish", float(_PUB["skipped"]), key="round_boundaries_skipped")
        fe.observe("peer-vram-publish", float(_PUB["by_age"]), key="publishes_by_age")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def attached() -> bool:
    """This process publishes on a board (``attach_peer`` ran)."""
    return _P["share"] is not None


def board_round_check(round_no: int, owner: Any = None) -> bool:
    """N5 (delta review): at the peer's round boundary -- an open board round of THIS runtime (``owner``) that belongs to an earlier round never reached its last layer: its pool
    context is closed NOW, not at the next prefill window (decode rounds in between would allocate in the pool and the RETURN would NACK). A compare of two ints. -> discarded."""
    if _P.get("bd_on") and _P.get("bd_owner") == owner and _P.get("bd_round") is not None and int(_P["bd_round"]) != int(round_no):
        _board_round_discard()
        return True
    return False


def board_round_rows(rows: int, round_no: Optional[int] = None, owner: Any = None) -> None:
    """formhp-vramboss-s4d-1109 D0b: a prefill round on a peer WITHOUT a cold clock (the boot has no cold share: ``PeerColdExecutor`` / ``PeerPrefillClock`` do not
    exist, 7xa) -- the first prefill window's layer-0 chunk opens the allocator watch (``prefill_begin``), every layer-0 chunk adds its rows. The round's price
    line (``prefill_end``) then joins the board as it does behind the cold clock. Never raises."""
    if _row() is None:
        return
    try:
        if _P.get("bd_on") and round_no is not None and _P.get("bd_round") is not None and int(_P["bd_round"]) != int(round_no) and _P.get("bd_owner") == owner:
            _board_round_discard()   # A9: a round that never reached its last layer left its pool context open -- closed FIRST (else decode rounds allocate in the pool and the RETURN NACKs)
        if not _P.get("bd_on"):
            _P["bd_on"], _P["bd_tokens"], _P["bd_round"], _P["bd_owner"] = True, 0, round_no, owner
            prefill_begin()
            try:   # the round allocates in the lent tails while a peer room stands (the cold clock's ``begin`` does this behind a cold share)
                _P["bd_pool"] = _cols()._enter_room_pool()
            except Exception:  # noqa: BLE001 -- the normal allocator
                _P["bd_pool"] = None
        _P["bd_tokens"] = int(_P.get("bd_tokens", 0)) + int(rows)
    except Exception:  # noqa: BLE001 -- an instrument never stops a round
        _P["bd_on"] = False


def _board_round_discard() -> None:
    """A9: drop an unfinished board round (no price sample): leave its pool context, reset the state."""
    cm, _P["bd_pool"] = _P.get("bd_pool"), None
    _P["bd_on"], _P["bd_tokens"] = False, 0
    _P["bd_discarded"] = int(_P.get("bd_discarded", 0)) + 1
    if cm is not None:
        try:
            _cols()._exit_room_pool(cm)
        except Exception:  # noqa: BLE001
            pass


def board_round_end() -> Optional[float]:
    """The last layer of a round served without a cold clock: close the round opened by ``board_round_rows`` (no-op when none is open). -> the round's transient MiB."""
    if not _P.get("bd_on"):
        return None
    tokens = int(_P.get("bd_tokens", 0))
    _P["bd_on"], _P["bd_tokens"] = False, 0
    cm, _P["bd_pool"] = _P.get("bd_pool"), None
    if cm is not None:   # the round's allocations are done: leave the pool before the measurement (as ``PeerPrefillClock.end``)
        try:
            _cols()._exit_room_pool(cm)
        except Exception:  # noqa: BLE001
            pass
    out = prefill_end(tokens)
    note_event()   # P4: a prefill round moved this card's free bytes -- the next round boundary publishes
    return out


def _row() -> Optional[Any]:
    s = _P["share"]
    if s is None:
        return None
    try:
        return s.stats[_P["card"]]
    except Exception:  # noqa: BLE001 -- no board: nothing published
        return None


_PF2B_OPEN: Dict[str, Any] = {"fn": None, "tried": False}


def _pf2b_streams_open() -> bool:
    """formhp_pf2b_stagesvc.streams_open, looked up once (a peer without the stage service -- a V100 loaded by path, a test -- has none: False)."""
    fn = _PF2B_OPEN["fn"]
    if fn is None and not _PF2B_OPEN["tried"]:
        _PF2B_OPEN["tried"] = True
        try:
            from flliper.srt import formhp_pf2b_stagesvc as _sv

            fn = _PF2B_OPEN["fn"] = _sv.streams_open
        except Exception:  # noqa: BLE001
            fn = None
    try:
        return bool(fn()) if fn is not None else False
    except Exception:  # noqa: BLE001
        return False


def report_awake() -> bool:
    """PEER, woken out of the host's idle: what this card has free NOW goes on the board when its report is old or one is owed -- the host may be planning a prompt's width on it
    (:func:`ask_old_reports`). Nothing is trimmed here (5 to 15 ms, the next round's start does it): the cache is reported beside the free bytes, the host counts both. -> reported."""
    if not attached() or not (_PUB["due"] or _now() - float(_PUB["last_t"]) > PUB_MAX_AGE_S):
        return False
    return round_start(trim=False) is not None


def round_start(now: Optional[float] = None, trim: bool = True) -> Optional[Tuple[int, int]]:
    """Every round on the peer: trim the allocator's whole-free cache when the card's free bytes are under the trim line (``trim``), publish the card's free
    and trimmable bytes. Never raises. -> (free MiB, trimmable MiB) published, or None."""
    row = _row()
    if row is None:
        return None
    try:
        PC = _cols()
        from flliper.srt import formhp_chunk_fit as CF

        cuda = _cuda()
        dev = _P["dev"]
        _t_pub = time.perf_counter()
        free, _total = cuda.mem_get_info(dev)
        _al, _rs = _alloc_reserved(cuda, dev)   # P4: ONE raw allocator stats call (memory_reserved + memory_allocated each flatten the whole nested dict)
        cache = max(0, int(_rs) - int(_al))
        returnable = max(0, cache - int(CF.graph_private_free_bytes()))
        t = time.monotonic() if now is None else float(now)
        free2, cache2 = int(free), cache
        if int(free) < NEAR_OOM_MIB * MIB:
            _note_low(int(free) // MIB, int(returnable) // MIB)
        if not trim:
            pass
        elif CF._switch("FLLIPER_FORMHP_PEER_VRAM_TRIM") and _pf2b_streams_open():
            # formhp-pf2b-layerbound-1121 (32): empty_cache synchronizes on every recorded stream event; a stage episode's streams may hold a wait without
            # a deadline until its END is closed (formhp_pf2b_stagesvc.streams_open) -- the trim waits for the round after the close
            _P["trim_skipped_pf2b"] = int(_P.get("trim_skipped_pf2b", 0)) + 1
        elif CF._switch("FLLIPER_FORMHP_PEER_VRAM_TRIM"):
            n0 = CF.CACHE_TRIM["n"]
            p0 = time.perf_counter()
            # nemochonk-422b-1223: under the line the cache goes back before THIS round, not once a period: the period's trim refused the one before the
            # first wide round, which took 498 MiB more beside 1 258 MiB of its own cache -- 116 MiB left on both 3080s (device nacht30)
            # main-1224: asked where the memory is taken, not by the model's name -- a card that stages cold experts of its own (``ahead``) in any boot; the Qwen's and the 95B's partner cards stage none
            # (0.00 MiB a ring row, starts 5184b5a4d5 / f0e88afad1), there line and period are as they were. Round after round under the line stays the rule of the model it was measured on
            ahead = _staging_ahead_bytes(row, PC) if _P.get("pf_ran") else 0
            line = int(CF.cache_trim_line_bytes()) + ahead
            # nemochonk-422b-1225: the buffers of a smaller ring (the warm-up's 8 rows, 127 MiB) are no room for a larger one's: nacht60's first wide pass left a 3080 456 MiB, every later one some 590
            tight = ahead > int(float(_P["stage"]) * MIB) and int(free) - ahead < hard_line_mib() * MIB
            free2, cache2 = CF.trim_general_cache(_Torch(cuda), int(free), int(cache), int(returnable), t,
                                                  now_please=(ahead > 0 or CF.saturating_model()) and int(free) < line and not _P.get("trim_poor"), line=line,
                                                  min_return_mib=LEFTOVER_MIB if tight else None)
            if CF.CACHE_TRIM["n"] != n0:
                _P["trims"] += 1
                _P["pf_ran"] = False
                _P["trim_poor"] = int(free2) - int(free) < int(returnable) // 2      # what it said it would return is pinned: the next try waits for its period
                _P["trim_mib"] += max(0, (int(free2) - int(free)) // MIB)
                _P["trim_ms"] = (time.perf_counter() - p0) * 1000.0
                returnable = max(0, int(cache2) - int(CF.graph_private_free_bytes()))
        free_mib, ret_mib = int(free2) // MIB, int(returnable) // MIB
        row[PC.ST_PV_FREE], row[PC.ST_PV_RET] = float(free_mib), float(ret_mib)
        try:   # formhp-vramboss-s4-1109 S4d: the free MiB of the tails lent to this peer's normal-prefill pool (0 = nothing lent)
            from flliper.srt import formhp_peer_rows as _prw

            row[PC.ST_PV_POOL] = float(_prw.pool_free_mib()) + lent_mib()
        except Exception:  # noqa: BLE001 -- an instrument: 0
            row[PC.ST_PV_POOL] = 0.0
        row[PC.ST_PV_TRIMS], row[PC.ST_PV_TRIMMIB], row[PC.ST_PV_TRIMMS] = float(_P["trims"]), float(_P["trim_mib"]), float(_P["trim_ms"])
        _P["last_free"], _P["last_ret"] = free_mib, ret_mib
        _t_now = _now()
        row[PC.ST_PV_PUB_T] = float(_t_now)   # N1: the PEER's stamp of this publication (the host ages the figure against it)
        _PUB["last_t"] = _t_now
        # N1: due stays while a trim is still OWED (under the trim line with whole-free cache to return, and this round's trim was refused by its period / a side read)
        _owed = bool(CF._switch("FLLIPER_FORMHP_PEER_VRAM_TRIM") and int(free2) < int(CF.cache_trim_line_bytes()) and int(returnable) >= int(CF.CACHE_TRIM_MIN_RETURN_MIB) * MIB)
        _PUB["due"] = _owed
        _note_publish_cost((time.perf_counter() - _t_pub) * 1e6)
        return free_mib, ret_mib
    except Exception as exc:  # noqa: BLE001 -- an instrument/reclaim never stops a round
        logger.warning("%s round_start failed: %s: %s", MARK, type(exc).__name__, exc)
        return None


def note_standing(mib: float) -> None:
    """qwen-uebertrag-1223: a prefill round just took memory it will not give back and no later round takes again (the relief block at the first relieved window: 253 MiB and more). It is no part
    of what a round costs: priced as one it stood in the line's intercept for :data:`WINDOW_ROUNDS` rounds while the card's free figure had long paid for it. Device 23.12.2026
    (9a82c284cd): "a full prefill sub-chunk lacks 56 MiB ... fixed 284" -- the first 72k prompt of the boot ran in pieces of 1 024 rows, 29.6 s instead of 13."""
    _P["standing"] = float(_P.get("standing") or 0.0) + max(0.0, float(mib))


def set_lent_rows(mib: Optional[Callable[[], float]]) -> None:
    """nemochonk-422b-1225 (FORMHP-PARTNER-LEND): ``mib()`` = the MiB of this card's lent expert rows that are its own to stage in now (formhp_lent_stage): room the card has beside its free bytes."""
    _P["lent"] = mib


def lent_mib() -> float:
    fn = _P.get("lent")
    return 0.0 if fn is None else float(fn())


def _staging_ahead_bytes(row: Any, PC: Any) -> int:
    """nemochonk-422b-1224: what the cold staging of the NEXT prefill round may take at once -- the ring cap this card published x the blobs of a ring row. Device nacht32
    (nacht30, nacht31 the same way): behind a prefill round both 3080s kept 964 MiB of cache and some 900 free, just above the trim line; other tensors had split the two staging
    buffers' blocks, so the next round took both anew (2 x 396 MiB): 1 756 MiB of cache, 116 MiB free. Asked once behind a prefill round (``pf_ran``), never round after round in a
    decode. 0 = no staging figure (a card without a cold share)."""
    try:
        if lent_mib() > 0.0:
            return 0                                                       # (nemochonk-422b-1225: it lies in the arena's lent rows)
        return int(max(0.0, float(row[PC.ST_CAP])) * max(0.0, float(_P["sblob"])) * MIB)
    except Exception:  # noqa: BLE001 -- an old board: the line as before
        return 0


def prefill_begin() -> None:
    """A prefill round starts on the peer (``PeerPrefillClock.begin``): a ``formhp_peak_watch`` opens (it survives every other component's counter
    re-base) and the allocated bytes are the base."""
    if _row() is None:
        return
    _P["pf_ran"] = True
    try:
        from flliper.srt import formhp_peak_watch as PW

        cuda = _cuda()
        if _P["watch"] is not None:
            PW.close(_P["watch"])
        _P["watch"] = PW.open_watch(cuda)
        _P["a0"], _r0 = _alloc_reserved(cuda, _P["dev"])
        _P["standing"] = 0.0
        # formhp-peerreserved-1103 (review S7): the driver's free bytes at the round start -- the round's price is MEASURED against them
        _P["f0"] = int(cuda.mem_get_info(_P["dev"])[0])
        _P["minfree_round"] = None
    except Exception:  # noqa: BLE001
        _P["watch"] = None


def prefill_end(tokens: int, stage_mib: float = 0.0, stage_meas_mib: float = -1.0, sample: bool = True) -> Optional[float]:
    """The round ended: its transient (peak allocated since the watch opened - allocated at the start) joins the price samples (rows >= MIN_ROWS);
    publishes the line ``a + b x rows`` and the round's lowest peak-aware free. -> the round's transient MiB, or None.

    formhp-peerroom-1104: with the room price on, the sample is (min(rows, knee), transient - ``stage_mib``) -- ``stage_mib`` = the round's cold staging
    bound (the most rows one window staged x the blobs a ring row holds, ``PeerColdExecutor.end_round``) -- and the line is ``fit_room``'s (b >= the
    row tensors' physics). The transient itself (the return value, the effect line) is unchanged. ``sample=False``: the round is no measure of the passes this card is priced for."""
    row = _row()
    if row is None:
        return None
    try:
        PC = _cols()
        from flliper.srt import formhp_peak_watch as PW

        out = None
        w, _P["watch"] = _P["watch"], None
        if w is not None:
            cuda = _cuda()
            peak_alloc, peak_res = PW.read(w, cuda)
            PW.close(w)
            alloc_t = max(0, int(peak_alloc) - int(_P["a0"]))
            # formhp-peerreserved-1103 (230be ..._1103_211808.D.log: peer2 price "303 + 0.0574 MiB/row" = 637 MiB at 5824 rows from the ALLOCATED peak;
            # the round took the card from free 1633 to 161 MiB = 1472 MiB, FORMHP-PEER-VRAM after the trims max_reserved 1804-1812 at allocated ~350):
            # the driver pays the allocator's RESERVED growth (the cold blobs of varying size per layer, freed with record_stream on the copy stream,
            # leave segments the next layer cannot reuse -- open item S6). Review S7: the price is MEASURED, not modelled: the driver-free drop of the
            # round = free at the round start - free at the round's peak (free now less the reserved peak above the reserved now: the ledger's
            # peak-aware reading), and the ledger's own peak-aware minimum of the round where it evaluated one (note_ledger). Never below the
            # allocated peak (a round served from the cache drops no driver bytes but holds its tensors).
            drop = 0
            f0 = _P["f0"]
            if f0 is not None:
                f_end = int(cuda.mem_get_info(_P["dev"])[0])
                _a_end, r_end = _alloc_reserved(cuda, _P["dev"])
                drop = max(0, int(f0) - (f_end - max(0, int(peak_res) - int(r_end))))
                if _P["minfree_round"] is not None:      # the ledger's peak-aware evaluations INSIDE this round only
                    drop = max(drop, int(f0) - int(float(_P["minfree_round"]) * MIB))
            standing = int(float(_P.get("standing") or 0.0) * MIB)      # what this round took for good (note_standing) is no price of a round
            if standing:
                alloc_t, drop = max(0, alloc_t - standing), max(0, drop - standing)
            _P["last_alloc_mib"], _P["last_drop_mib"] = alloc_t / MIB, drop / MIB
            _price_effect(alloc_t / MIB, drop / MIB, int(tokens))
            out = (max(alloc_t, drop) if price_reserved_on() else alloc_t) / MIB
            if float(stage_meas_mib) >= 0.0:   # formhp-peerroom-fix-1104: the measured staging peak beside its computed bound (peer-room reads both)
                try:
                    row[PC.ST_PV_STG_MEAS], row[PC.ST_PV_STG_BOUND] = float(stage_meas_mib), max(0.0, float(stage_mib or 0.0))
                except Exception:  # noqa: BLE001 -- an old board
                    pass
            if int(tokens) >= MIN_ROWS and sample:
                room = _room_active()
                stage = max(0.0, float(stage_mib or 0.0)) if room else 0.0
                _P["stage"] = stage
                if room:   # formhp-peerroom-1104: the row term at the knee, the staging split off (it is the ring's, not the chunk's)
                    _P["samples"].append((min(int(tokens), int(_P["sub"])), out - stage))
                else:
                    _P["samples"].append((int(tokens), out))
                _P["n"] += 1
                line = fit_room(list(_P["samples"]), float(_P["phys"])) if room else fit_price(list(_P["samples"]))
                _P["line"] = line
                if line is not None:
                    row[PC.ST_PV_A], row[PC.ST_PV_B], row[PC.ST_PV_AMAX] = float(line[0]), float(line[1]), float(line[2])
                    if line[1] > 1.1 * float(_P["said_b"]) or _P["n"] == 8:
                        _P["said_b"] = line[1]
                        logger.info("%s card=%d price line a=%.0f MiB (a_max=%.0f MiB) + b=%.4f MiB/row over %d prefill rounds (this round %d rows: transient %.0f MiB "
                                    "= max(allocated peak +%.0f, driver-free drop %.0f) price_from=%s; upper residual p%d of the intercept, Theil-Sen slope); "
                                    "free %s MiB, trims=%d returned=%d MiB (last %.1f ms) -- the host's chunk fit prices this card from it; room=%s (staging bound "
                                    "%.0f MiB split off, rows knee %d, physics %.4f MiB/row)", MARK, _P["card"],
                                    line[0], line[2], line[1], len(_P["samples"]), int(tokens), out, _P["last_alloc_mib"], _P["last_drop_mib"],
                                    "driver_drop" if price_reserved_on() else "allocated", int(UPPER_Q * 100), _P["last_free"], _P["trims"],
                                    _P["trim_mib"], _P["trim_ms"], "on" if room else "off", stage, int(_P["sub"]) if room else 0, float(_P["phys"]))
                row[PC.ST_PV_ROUNDS] = float(_P["n"])
        row[PC.ST_PV_LASTMIN] = float(_P["minfree"] if _P["minfree"] is not None else (_P["last_free"] or 0))
        row[PC.ST_PV_NEAR] = float(_P["near"])
        _P["minfree"] = None
        return out
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s prefill_end failed: %s: %s", MARK, type(exc).__name__, exc)
        return None


PVP = "peer-vram-price"
#: hypothesis (formhp-peerreserved-1103 part 2): the peer round's price is what the driver paid; the ratio driver-free drop / allocated peak measures
#: the allocator's waste on the peer (target 1.0 = no fragmentation; 230be ~2.3). While it stays above 1, part 2 narrows the chunk -- open item S6
PVP_TARGET = 1.0


def _pvp_verdict(f, win_s):
    v = f.samples.get("metric", [])
    extra = (f"rounds={int(f.counters.get('rounds', 0))} alloc_mib_p50={_fmt(_pct(f.samples.get('alloc', []), 0.5))} "
             f"drop_mib_p50={_fmt(_pct(f.samples.get('drop', []), 0.5))} price_from={'driver_drop' if price_reserved_on() else 'allocated'}")
    if not v:
        return "OK", "no peer prefill round in the window", extra
    p50 = _pct(v, 0.5)
    if p50 > 1.25:
        return "IMPL_GAP", f"driver drop / allocated peak p50 {p50:.2f} > 1.25: the peer allocator's waste is priced into the chunk width (S6)", extra
    return "OK", f"driver drop / allocated peak p50 {p50:.2f} <= 1.25", extra


def _pct(v, q):
    if not v:
        return 0.0
    s = sorted(v)
    return float(s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))])


def _fmt(x: float) -> str:
    return f"{float(x):.1f}"


def _price_effect(alloc_mib: float, drop_mib: float, rows: int) -> None:
    """FEATURE-EFFECT ``peer-vram-price`` on the peer (Grundregel 02.11.). Never raises."""
    if rows < MIN_ROWS or alloc_mib <= 0.0:
        return
    try:
        from flliper.srt import feature_effect as _fe

        _fe.register(PVP, "drop_over_allocated", PVP_TARGET, 1.0, cost="chunk_width_cut_by_the_honest_peer_price", lower_is_better=True,
                     physics_src="1.0 = the driver pays exactly the round's tensors (no allocator waste)", verdict_fn=_pvp_verdict)
        _fe.count(PVP, "rounds")
        _fe.observe(PVP, float(alloc_mib), key="alloc")
        _fe.observe(PVP, float(drop_mib), key="drop")
        _fe.observe(PVP, float(drop_mib) / float(alloc_mib))
    except Exception:  # noqa: BLE001
        pass


LOW_SAY_EVERY_S = 60.0


def _note_low(free_mib: int, returnable_mib: int) -> None:
    """nemochonk-422b-1223: this card stands under the hard line as a round begins. The ledger reads after the trim and never saw it (nacht30: 116 MiB on both 3080s, "last
    NEAR-OOM never"): counted and stamped on the board here, and said when it begins, then once a minute while it lasts -- it said so in front of every round, 6 692 lines in five minutes (94602ccf9b).
    Never raises."""
    try:
        note_ledger(int(_P["card"]), float(free_mib))
        now = _now()
        _P["low_n"] = int(_P.get("low_n", 0)) + 1
        if now - float(_P.get("low_said", float("-inf"))) < LOW_SAY_EVERY_S:
            return
        _P["low_said"] = now
        logger.warning("%s NEAR-OOM rank=%s card=%s phase=round-start free %d MiB < %d (hard line), %d MiB of returnable cache beside it; seen %d times by now, the card computes on (#%d)", MARK,
                       _P["card"], _P["card"], int(free_mib), int(NEAR_OOM_MIB), int(returnable_mib), int(_P["low_n"]), int(_P["near"]))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_ledger(card: int, free_peak_mib: float) -> None:
    """The peer ledger's peak-aware evaluation (``formhp_vram_ledger._evaluate``): the round's lowest free, the NEAR-OOM count."""
    if _P["share"] is None or int(card) != int(_P["card"]):
        return
    f = float(free_peak_mib)
    _P["minfree"] = f if _P["minfree"] is None else min(_P["minfree"], f)
    if _P["watch"] is not None:                                  # formhp-peerreserved-1103: inside a prefill round (the S7 measured price)
        _P["minfree_round"] = f if _P["minfree_round"] is None else min(_P["minfree_round"], f)
    if f < NEAR_OOM_MIB:
        _P["near"] += 1
        # formhp-peernearoom-1103: on the board AT ONCE with the peer's own time stamp (was only the count, at the round end) -- 230be's NEAR-OOM
        #  came after the round end and the peer never reached another one
        row = _row()
        if row is not None:
            try:
                PC = _cols()
                row[PC.ST_PV_NEAR] = float(_P["near"])
                row[PC.ST_PV_LASTMIN] = float(_P["minfree"])
                row[PC.ST_PV_NEAR_T] = float(time.monotonic())
            except Exception:  # noqa: BLE001 -- an instrument
                pass


def room_line(seed_b: Optional[float] = None) -> Tuple[float, float, str]:
    """(a, b, source) of the peer's own row-term line; unmeasured: the SEED (``model_price``'s slope, COMPUTED -- it counts the held Marlin caches
    too, an over-price while it lasts) floored at the row tensors' physics, the intercept 0 -- the same figures the host reads for this card."""
    line = _P["line"]
    if line is not None:
        return float(line[0]), float(line[1]), "measured"
    b = float(model_price()[1]) if seed_b is None else float(seed_b)
    return 0.0, max(b, float(_P["phys"])), "seed"


def ring_air_mib() -> int:
    try:
        return max(0, int(os.environ.get(RING_AIR_ENV, "") or RING_AIR_MIB))
    except ValueError:
        return RING_AIR_MIB


def ring_cap(ring: int, share: Any = None, now: Optional[float] = None, air: Optional[int] = None) -> int:
    """formhp-peerroom-1104 (package C), PEER side: the ring (cold rows per window) the host's split may hand this card --
    min(``ring``, floor((free + trimmable - LINE - a - b x knee) / staging per ring row)), never below 1: the cold staging is sized to what is left
    above the line once a FULL sub-chunk's row tensors are paid, so no chunk width ever has to make room for it. The staging of a window is bounded by this ring (the host's split respects
    ST_CAP, ``stage_copy`` refuses more than ``ring_max``). ``share`` other than the attached board, the switch off, no knee / staging figure or no
    free bytes read yet: ``ring`` unchanged (the booked wave, as before). ``air`` = another distance than :func:`ring_air_mib`'s. Never raises.

    nemochonk-422b-1225: the LINE is this card's own, the hard line + :func:`ring_air_mib`, not the 5090's plan line (the 1-GB line is a target of plans, no gate at run time). nacht61 raised
    that one from 600 to 1024 MiB for the 5090's own passes: the 3080s' rings fell from 33 experts a window to 6, the V100s' from 10 to 1, the partners' share of the experts a wide pass streams from 66 to
    14 %. The largest residual ``a_max`` stays free as well: the host checks the width of a pass against the hard line with it (:func:`_scan`) and would cut the pass where the ring had taken that room.
    ``FLLIPER_FORMHP_PEER_SOFT_PLAN=0`` (bisect: the host plans the partners to the plan line) = the plan line, as before."""
    ring = int(ring)
    try:
        if (not _room_active() or _P["share"] is None or (share is not None and share is not _P["share"]) or _P["last_free"] is None
                or float(_P["sblob"]) <= 0.0):
            return ring
        a, b, src = room_line()
        top = float(_P["line"][2]) if _P["line"] is not None else a
        have = float(_P["last_free"]) + float(_P["last_ret"] or 0.0)
        hard, air = (float(hard_line_mib()), float(ring_air_mib() if air is None else air)) if _switch("FLLIPER_FORMHP_PEER_SOFT_PLAN") else (float(plan_line_mib()), 0.0)
        left = have - hard - max(a + air, top) - b * float(_P["sub"])
        fit = int(left // float(_P["sblob"])) if left > 0 else 0
        cap = max(1, min(ring, fit))
        t = time.monotonic() if now is None else float(now)
        said = _P["cap_said"]
        if said is None or (cap != said and (abs(cap - said) >= ROOM_SAY_ROWS or t - float(_P["cap_said_t"]) >= ROOM_SAY_S)):
            _P["cap_said"], _P["cap_said_t"] = cap, t
            logger.info("%s PEERROOM card=%d ring=%d cap=%d (free %.0f + trimmable %.0f - line %.0f = %.0f MiB, %.0f of them stay free (%s); row term %s a %.0f (at most %.0f) + b %.4f x knee %d = "
                        "%.0f MiB; staging %.2f MiB a ring row -> fits %d rows%s; the host's split takes at most cap cold rows a window on this card, the "
                        "rest stays with the host card -- no chunk narrowed for the staging)", MARK, _P["card"], ring, cap, float(_P["last_free"]),
                        float(_P["last_ret"] or 0.0), hard, have - hard, air, RING_AIR_ENV, src, a, top, b, int(_P["sub"]), a + b * float(_P["sub"]), float(_P["sblob"]), fit,
                        "; BELOW ONE ROW: runs one" if fit < 1 else "")
        return cap
    except Exception as exc:  # noqa: BLE001 -- the ring as before
        logger.warning("%s PEERROOM ring_cap failed: %s: %s (the ring as booked)", MARK, type(exc).__name__, exc)
        return ring


# ---------------------------------------------------------------------------------------------------------------------------------
# HOST side
# ---------------------------------------------------------------------------------------------------------------------------------
def arm_households_at_boot(source: str) -> Tuple[int, ...]:
    """formhp-haus3080boot-1109 (230v... "FORMHP-VRAMHAUS ARMED card=0/3/4", never card=1/2 -- the only caller was ``HostPeerCold.__init__``, and
    with the peer cold share not open it is never built): arm the TP partner cards' VRAM households (cards 1..PLANNED_PEERS) in the HOST process ONCE at
    boot, whatever the board's state. Called at two boot events -- the board's attach (``attach_host``) and the host construction's end
    (``formhp_construct``, board or not); idempotent (``formhp_vram_haus.register_peers`` skips armed cards under its lock). With a board the free is
    read from it at once, without one (no cold share) the household is armed on its measured lines and takes its free at the first ask / the peer's first
    round start -- never a poll, nothing in the round path. -> the cards armed by THIS call."""
    try:
        from flliper.srt import formhp_topology as _topo
        from flliper.srt import formhp_vram_haus as _vh

        lim = int(_topo.PLANNED_PEERS)
        have = peer_cards()
        cards = [c for c in (have if have else range(1, lim + 1)) if 1 <= int(c) <= lim]
        done = _vh.register_peers(cards, why=str(source))
        # arena3: the SAME ring arming as the V100 join (formhp_arena_ackring.register_card_ring) -- every card with an arena, PF2b numbering: the card IS the rank
        from flliper.srt import formhp_arena_ackring as _ar
        from flliper.srt import formhp_detach as _fd

        for c in cards:
            _ar.register_card_ring(int(c), int(c), _fd.board_dir(), log=lambda m: logger.info("%s %s", MARK, m))
        return done
    except Exception as exc:  # noqa: BLE001 -- named; the households then arm at their first ask as before
        logger.warning("%s household arming at boot (%s) failed: %s: %s", MARK, source, type(exc).__name__, exc)
        return ()


def attach_host(share: Any) -> None:
    _H.update(share=share, ratio={}, stepped=set(), near_seen={}, room_said=False)
    _SEED[:] = []                                                       # a new board = a new boot: the model price is read again
    arm_households_at_boot("peer board attached (HostPeerCold)")       # formhp-haus3080-1109 DEFEKT 1: the board stands -- the households arm NOW (boot event, once)


def detach_host() -> None:
    _H.update(share=None)


def view(card: int) -> Optional[Dict[str, float]]:
    """The peer card's published figures (None: no board)."""
    s = _H["share"]
    if s is None:
        return None
    PC = _cols()
    try:
        r = s.stats[int(card)]
        return {"free": float(r[PC.ST_PV_FREE]), "ret": float(r[PC.ST_PV_RET]), "a": float(r[PC.ST_PV_A]), "b": float(r[PC.ST_PV_B]), "amax": float(r[PC.ST_PV_AMAX]),
                "lastmin": float(r[PC.ST_PV_LASTMIN]), "near": float(r[PC.ST_PV_NEAR]), "trims": float(r[PC.ST_PV_TRIMS]),
                "trim_mib": float(r[PC.ST_PV_TRIMMIB]), "trim_ms": float(r[PC.ST_PV_TRIMMS]), "rounds": float(r[PC.ST_PV_ROUNDS]),
                "near_t": float(r[PC.ST_PV_NEAR_T]), "sub": float(r[PC.ST_PV_SUB]), "sblob": float(r[PC.ST_PV_SBLOB]), "cap": float(r[PC.ST_CAP]),
                "ring": float(r[PC.ST_PV_RING]), "phys": float(r[PC.ST_PV_PHYS]), "stg_meas": float(r[PC.ST_PV_STG_MEAS]),
                "stg_bound": float(r[PC.ST_PV_STG_BOUND]),
                "pool": float(r[PC.ST_PV_POOL]) if hasattr(PC, "ST_PV_POOL") else 0.0,
                "pub_t": float(r[PC.ST_PV_PUB_T]) if hasattr(PC, "ST_PV_PUB_T") else 0.0,
                "uuid_h": float(r[PC.ST_PV_UUID]) if hasattr(PC, "ST_PV_UUID") else 0.0}   # N1: the peer's stamp (0 = a board without the column / never published)   # (a board layout without the column: no pool)
    except Exception:  # noqa: BLE001
        return None


def peer_cards() -> List[int]:
    """formhp-peerroom-1104: every peer row of the board (all rows but the host's, row 0) -- N partner cards, no two-peer assumption
    (2x V100 are coming)."""
    s = _H["share"]
    if s is None:
        return []
    try:
        return list(range(1, int(len(s.stats))))
    except Exception:  # noqa: BLE001
        return []


def ask_old_reports() -> int:
    """HOST, before a width is planned (nemochonk-422b-1225): the cards that ran no round for :data:`PUB_STALE_S` report anew.

    A card reports at its round starts. Behind a pause its figures were no measurement any more, a card the host's NVML does not see counted as full, and the prompt's first pass had ONE row: 16 of the 137
    prompts of an evening ("peer3 binds 1 rows ... STALE"), 232 ms each before the rest went. An old report is not simply taken for true either -- the card may have taken memory since. Such a card
    blocks in the host's idle: the ring that tells it of a control record wakes it, it reads its driver and its allocator, no round, no record. A card that does not answer within :data:`ASK_WAIT_S` (or that
    is not idle) is planned as carefully as before. Never raises. -> the cards that reported."""
    s = _H["share"]
    if s is None:
        return 0
    try:
        col, t0 = _cols().ST_PV_PUB_T, _now()
        old = {c: t for c in peer_cards() if (t := float(s.stats[c][col])) > 0.0 and t0 - t > PUB_STALE_S}
        if not old or t0 < ASKED["next_t"]:
            return 0
        from flliper.srt import formhp_peerwake as _pw

        if not _pw.ring_ctrl():
            return 0
        n, age, p0 = len(old), t0 - min(old.values()), time.perf_counter()
        while old and time.perf_counter() - p0 < ASK_WAIT_S:
            time.sleep(ASK_STEP_S)
            old = {c: t for c, t in old.items() if float(s.stats[c][col]) <= t}
        ms = (time.perf_counter() - p0) * 1e3
        ASKED["n"], ASKED["ms_max"] = ASKED["n"] + 1, max(float(ASKED["ms_max"]), ms)
        if old:
            ASKED["silent"], ASKED["next_t"] = ASKED["silent"] + 1, t0 + ASK_PAUSE_S
        if ASKED["n"] <= 4 or ASKED["n"] % 64 == 0 or (old and ASKED["silent"] <= 8):
            logger.info("%s ASKED %d card(s) that had not reported for %.1f s: %d answered in %.2f ms%s (a width is planned on what they have now; #%d, at most %.2f ms, %d time(s) without every answer)", MARK, n,
                        age, n - len(old), ms, f", card(s) {sorted(old)} did not: planned with care" if old else "", ASKED["n"], ASKED["ms_max"], ASKED["silent"])
        return n - len(old)
    except Exception as exc:  # noqa: BLE001 -- the figures as they are, aged as before
        logger.warning("%s ask_old_reports failed: %s: %s", MARK, type(exc).__name__, exc)
        return 0


def death_counts(why: str, shutdown: bool = False) -> Tuple[bool, str]:
    """formhp-peernearoom-1103 (review M1): may this PEER-DEAD reason be a near-OOM death at all? Only a hang (``heartbeat silent``), a kill (``pid ...
    is gone``) and a peer error that names an OOM; never while the host is shutting down (``host_exit`` / ``board.request_shutdown``: the teardown
    ends every peer), never an orderly exit (``state=exited (host requested shutdown)``) nor another error (``FormhpTierMapDivergence``, ...)."""
    if shutdown:
        return False, "the host is shutting down"
    w = str(why or "").strip().lower()
    if w.startswith("heartbeat silent"):
        return True, "hang (heartbeat silent)"
    if w.startswith("pid ") and " is gone" in w:
        return True, "killed (pid gone)"
    if w.startswith("state=error") and ("out of memory" in w or "outofmemoryerror" in w):
        return True, "peer error naming an OOM"
    return False, "neither a hang, a kill nor an OOM error"


def on_peer_dead(card: int, why: str, *, shutdown: bool = False, now: Optional[float] = None) -> Optional[str]:
    """formhp-peernearoom-1103 (230be: both peers NEAR-OOM, PEER-DEAD, the ledger raised no OOM step -- the torch OOM observer,
    the only writer of an OOM step, never fired on a hang): the host's PeerHealthMonitor callback, ``card`` = the peer's LEDGER / board card (1 + its
    seat, mapped by the caller -- review M4). A death that may be one (``death_counts``, review M1) at most NEAR_DEATH_WINDOW_S after the NEAR-OOM the
    peer stamped on its row (review M2) is a near-OOM death OF THAT CARD (the rule 24.10. OOM strategy):
    ``formhp_vram_ledger.near_oom_death`` -- one step of 128-256 MiB for this card only, once per card and boot, the boot marked as an OOM boot
    (review M3). -> the line said, or None."""
    card = int(card)
    try:
        ok, kind = death_counts(why, shutdown)
        v = view(card)
        t = time.monotonic() if now is None else float(now)
        near_t = 0.0 if v is None else float(v.get("near_t", 0.0))
        age = (t - near_t) if near_t > 0.0 else None
        if not ok or v is None or age is None or not (0.0 <= age <= NEAR_DEATH_WINDOW_S):
            logger.info("%s PEER-DEATH card=%d not a near-OOM death (%s; last NEAR-OOM %s; window %.0f s): %s", MARK, card, kind,
                        "never" if age is None else f"{age:.1f} s before", NEAR_DEATH_WINDOW_S, why)
            return None
        if card in _H["stepped"]:
            return None
        _H["stepped"].add(card)
        from flliper.srt import formhp_vram_ledger as _fvl

        return _fvl.near_oom_death(card, float(v["lastmin"]), f"peer card {card} died ({why}; {kind}) {age:.1f} s after a NEAR-OOM on it "
                                                               f"(count {v['near']:.0f}, lowest free {v['lastmin']:.0f} MiB)")
    except Exception as exc:  # noqa: BLE001 -- the death path never raises from here
        logger.warning("%s PEER-DEATH card=%d classification failed: %s: %s", MARK, card, type(exc).__name__, exc)
        return None


def hard_line_mib() -> int:
    """The floor: the HARD near-OOM line + the user reserve. It is a floor and a named soft fallback, not the target (review 74b (a))."""
    from flliper.srt import formhp_chunk_fit as CF

    return int(NEAR_OOM_MIB + CF.user_reserve_bytes() // MIB)


def plan_line_mib() -> int:
    """The line the chunk width is PLANNED to: the 1-GB plan line + the user reserve (the rule since 24.10.: admission sizing = the plan target;
    the line is soft at runtime, the hard line below it is the floor)."""
    from flliper.srt import formhp_chunk_fit as CF

    return int(CF.plan_line_mib() + CF.user_reserve_bytes() // MIB)


def _width(budget: float, a: float, b: float, page: int, rows: int) -> int:
    """Rows a card with ``budget`` MiB (above the line) carries at the price line ``a + b x rows``; 0 when not even the intercept fits."""
    if b >= B_MIN:
        return int(max(0.0, budget - a) / b) // page * page
    return int(rows) if budget >= a else 0


def _width_room(budget: float, a: float, stage: float, b: float, knee: int, page: int, rows: int) -> int:
    """formhp-peerroom-1104: rows a card with ``budget`` MiB (above the line) carries at ``a + stage + b x min(rows, knee)``. The row term stops at the
    knee (one sub-chunk at a time), so a card that carries the knee carries every width (-> ``rows``); below it the width the row term leaves."""
    fixed = float(a) + float(stage)
    if fixed + max(0.0, float(b)) * float(knee) <= float(budget):
        return int(rows)
    if b < B_MIN:
        return 0
    return min(int(rows), int(max(0.0, float(budget) - fixed) / float(b)) // page * page)


#: the fewest rows a pass is cut to for a partner card: a page of K/V, and 64 rows on a model whose page is one row
LEAST_ROWS = 64


def short_rows(have: float, fixed: float, b: float, knee: int, page: int, rows: int) -> int:
    """The width of a pass for a partner card that is over its line with it. Its FIXED part (``fixed`` = intercept + staging) every width pays, one page included; the rows add ``b`` each, up to the
    knee, because the card computes one sub-chunk at a time. So a card that holds a full sub-chunk holds EVERY width. The line is where the card is planned to stand; memory that is short without running
    out narrows nothing.

    The widest pass whose rows leave half of what they take free beside them: a narrower one frees less than is left anyway and costs its whole time. Where the fixed part alone is more than the card has,
    no width is a way out of it, and the rows are held against all there is.

    Measured: one page, 215 tok/s instead of ~4000 (92787686a3, 14 MiB short); half a sub-chunk, every prompt pass of all five cards cut to 1 024 to 1 792 rows with 312 MiB to spare (94602ccf9b); one page
    with 182 MiB to spare beside a full sub-chunk (94602ccf9b, 254 decisions); one row, 8 tok/s, on a model whose page is one row, with 298 MiB to spare (9e40ed63da)."""
    b, room = max(0.0, float(b)), float(have) - float(fixed)
    room = room if room > 0.0 else max(0.0, float(have))
    n = int(room / (1.5 * b)) if b > 0.0 else int(knee)
    return int(rows) if n >= int(knee) else min(int(rows), max(int(page), LEAST_ROWS, n // int(page) * int(page)))


_SHORT_SAID = {"n": 0}


def _short_say(card: int, ri: int, rows: int, have: float, fixed: float, b: float, knee: int, hard: float) -> None:
    """Loud: the 1st, 2nd, 4th, 8th ... decision with a partner below its line names what it lacks and what it runs."""
    n = _SHORT_SAID["n"] = _SHORT_SAID["n"] + 1
    if n & (n - 1):
        return
    logger.warning("%s SHORT card=%d: a full prefill sub-chunk lacks %.0f MiB above the hard line (free + trimmable %.0f, line %.0f, fixed %.0f, row term %.0f) -- %s, "
                   "%.0f MiB stay free. Something on it is not booked, or booked too low (decision no. %d)", MARK, int(card), fixed + b * knee - (have - hard), have, hard, fixed, b * knee,
                   f"it computes the pass at its full width all the same ({int(ri)} rows)" if int(ri) >= int(rows) else f"the pass is cut to {int(ri)} of {int(rows)} rows", have - fixed - b * min(int(ri), int(knee)), n)


def _as_of_the_pass(card: int, v: Dict[str, float], rows: int) -> Dict[str, float]:
    """nemochonk-422b-1225 (FORMHP-PARTNER-LEND): the ring and the room a card with lent rows has in the coming pass, by the host's book (``formhp_partner_lend.PartnerLend.of_pass``): a wide pass runs behind
    their give-back and is planned before it; one that finds somebody there, or on his way there, stages in the free memory. The rows carry the staging and nothing else: what they hold beyond the ring is no
    memory for the pass's tensors."""
    pl = sys.modules.get("flliper.srt.formhp_partner_lend")
    got = pl.of_pass(card, rows) if pl is not None else None
    return v if got is None else dict(v, cap=got[0], pool=min(float(got[1]), float(got[0]) * float(v["sblob"])))


def small_ring(card: int) -> int:
    """The ring a card with lent rows has in its free memory, as the card itself reckons it (:func:`ring_cap` with ``air=0``), by its figures on the board: the host asks while the board shows the other one."""
    v, most = view(card), int(_cols().SMALL_RING)
    if v is None or v["sblob"] <= 0.0 or v["sub"] <= 0.0:
        return 1
    free = nvml_free_mib(card)
    a, b = (max(v["a"], v["amax"]), v["b"]) if v["a"] > 0.0 or v["b"] > 0.0 else (0.0, max(float(model_price()[1]), v["phys"]))
    left = (v["free"] if free is None else float(free)) + v["ret"] - hard_line_mib() - a - b * v["sub"]
    return max(1, min(most, int(left // v["sblob"]) if left > 0.0 else 0))


def _scan(rows: int, page: int, plan_mib: Optional[int] = None, hard_mib: Optional[int] = None):
    """The per-card width scan both ``cap_rows`` and ``widths`` read (formhp-vramboss-s4-1109 S4a: ``cap_rows``'s loop, moved out unchanged):
    ``(seen, best)`` -- ``seen`` one tuple per priced card ``(card, rows, view+stage+knee, budget, src, a_used, b, line_name)``, ``best`` the card that
    binds (or None)."""
    page = max(1, int(page))
    plan = float(plan_line_mib() if plan_mib is None else plan_mib)
    hard = float(hard_line_mib() if hard_mib is None else hard_mib)
    seed: Optional[Tuple[float, float]] = None                    # the model price is read only for a card that has no line of its own (lazy: v3.1 -- see model_price)
    seen: List[Tuple[int, int, Dict[str, float], float, str, float, float, str]] = []
    best = None
    room_on_host = room_on()
    ask_old_reports()
    for card in peer_cards():                                     # formhp-peerroom-1104: every peer row of the board (N partner cards)
        v = view(card)
        if v is None:
            continue
        v = _as_of_the_pass(card, v, int(rows))
        _nv = nvml_free_mib(card) if (v["free"] > 0.0 or v.get("uuid_h", 0.0) > 0.0) else None
        if _nv is not None:
            # The HOST asks NVML for the physical card's free memory at EVERY planning event -- the truth for (a foreign allocation since the peer's last
            # publication is seen now). Only what NVML does not know stays the peer's: the allocator cache a trim could return (``ret``), counted only while its publication is fresh.
            _fresh = not (v.get("pub_t", 0.0) > 0.0 and _now() - float(v["pub_t"]) > PUB_STALE_S)
            v = dict(v, free=max(1.0, float(_nv)), ret=(v["ret"] if _fresh else 0.0), nvml=1.0)
        if v["free"] <= 0.0:
            continue
        if v.get("nvml") is None and v.get("pub_t", 0.0) > 0.0 and _now() - float(v["pub_t"]) > PUB_STALE_S:
            # N1 (delta review): a figure older than the host's freshness window (against the PEER's stamp) is no measurement: the plan stays careful -- the card is priced with
            # 1 MiB free (one page, the hard-line fallback), named in the note, until its next publication
            v = dict(v, free=1.0, ret=0.0, pool=0.0, stale=1.0, age=_now() - float(v["pub_t"]))
        measured = v["b"] > 0.0 or v["a"] > 0.0
        if not measured or (not _H["ratio"].get(card) and v["b"] > 0.0):
            seed = model_price() if seed is None else seed
        am, bm = seed if seed is not None else (0.0, 0.0)
        knee = int(v["sub"]) if room_on_host else 0               # formhp-peerroom-1104: 0 = the card publishes no knee -> the linear price of 1102
        if knee > 0 and not measured:
            bm = max(bm, v["phys"])                                 # the peer's own seed (room_line): never below the row tensors' physics
        a, b, src = (v["a"], v["b"], "measured") if measured else (am, bm, "seed")
        if measured and not _H["ratio"].get(card) and bm > 0.0 and b > 0.0:
            _H["ratio"][card] = bm / b                           # the first measured line's seed / measured ratio (effect line)
        have = v["free"] + v["ret"] + v.get("pool", 0.0)   # formhp-vramboss-s4-1109 S4d: + the free MiB of the tails lent to the peer's pool (a board without the column: 0)
        # the staging the ring the host's split uses can hold -- read as the split reads ST_CAP (``RateModel.table``: <= 0 = not published = the
        # START_PEER_CAP seed), never a smaller ring than the split takes (formhp-peerroom-fix-1104, review U5)
        stage = (v["cap"] if v["cap"] > 0 else float(_cols().START_PEER_CAP)) * v["sblob"] if knee > 0 else 0.0
        v = dict(v, stage=stage, knee=float(knee))
        if knee > 0:
            ri, line_name, line_mib, a_used = _width_room(have - plan, a, stage, b, knee, page, rows), "plan line", plan, a
        else:
            ri, line_name, line_mib, a_used = _width(have - plan, a, b, page, rows), "plan line", plan, a
        if ri < page:                                            # the plan line yields less than one page: the hard line, a named soft fallback
            a_used = max(a, v["amax"]) if measured else a
            ri = _width_room(have - hard, a_used, stage, b, knee, page, rows) if knee > 0 else _width(have - hard, a_used, b, page, rows)
            line_name, line_mib = "HARD line (soft fallback: the plan line gives < 1 page)", hard
        elif ri < int(rows) and _switch("FLLIPER_FORMHP_PEER_SOFT_PLAN"):
            # formhp-a3width-1110 (b), A3 boot 154037: "peer2 binds 64 rows (free 1005 + trimmable 23 - plan line = 4 MiB)" for the WHOLE 1.5 M-token prefill (~180 tok/s) while
            # 7xc4d's peer with LESS free (679 MiB, budget < 0 -> the hard-line fallback above) carried every width: a cliff -- the card with a hair more than the plan line was
            # held to one page, the card below it ran free. The plan line is a PLAN target, SOFT at run time, hard is the near-OOM line only: when the plan
            # line does not carry the whole width and the hard line carries more, the hard line serves (named). The hard line keeps the conservative intercept (amax).
            a_h = max(a, v.get("amax", a)) if measured else a
            ri_h = _width_room(have - hard, a_h, stage, b, knee, page, rows) if knee > 0 else _width(have - hard, a_h, b, page, rows)
            if ri_h > ri:
                line_name, line_mib = f"HARD line (soft: the plan line carries {int(ri)} rows only)", hard
                a_used, ri = a_h, ri_h
        short = ri < page
        ri = max(page, LEAST_ROWS, ri)
        if knee > 0 and ri < int(rows) and v.get("stale") is None and _switch("FLLIPER_FORMHP_PEER_SHORT_HALF"):
            a_h = max(a, v.get("amax", a)) if measured else a
            wide = short_rows(have - max(0.0, hard - NEAR_OOM_MIB), a_h + stage, b, knee, page, int(rows))      # (a configured reserve stays out of it, as out of the line)
            if wide > ri or short:
                short, ri, a_used, line_mib, line_name = True, max(ri, wide), a_h, hard, line_name if "HARD" in line_name else "HARD line"
                _short_say(card, ri, int(rows), have, a_h + stage, b, knee, hard)
        budget = have - line_mib
        seen.append((card, ri, v, budget, src, a_used, b, line_name))
        if best is None or ri < best[1]:
            best = (card, ri, dict(v, short=1.0 if short else 0.0), budget, src, a_used, b, line_name)
    return seen, best


def widths(rows: int, page: int, plan_mib: Optional[int] = None, hard_mib: Optional[int] = None) -> Dict[int, Dict[str, float]]:
    """formhp-vramboss-s4-1109 S4a: the chunk width EACH peer card carries, ``{card: {"w", "a", "b", "stage", "knee", "have", "budget", "plan", "free",
    "ret", "hard" (the HARD line served), "measured"}}`` -- the same scan ``cap_rows`` takes its minimum from (``min(w)`` over the cards is ``cap_rows``'s width, capped at
    ``rows``). A card that published no free bytes is not in it. Pure reading of the board plus the effect-free side of the scan; never raises."""
    out: Dict[int, Dict[str, float]] = {}
    try:
        seen, _best = _scan(int(rows), int(page), plan_mib, hard_mib)
        plan = float(plan_line_mib() if plan_mib is None else plan_mib)
        for card, ri, v, budget, src, a_used, b, line_name in seen:
            out[int(card)] = {"w": float(ri), "a": float(a_used), "b": float(b), "stage": float(v.get("stage", 0.0)), "knee": float(v.get("knee", 0.0)),
                              "have": float(v["free"] + v["ret"] + v.get("pool", 0.0)), "pool": float(v.get("pool", 0.0)), "budget": float(budget),
                              # (b): "plan" is the line that served -- the hard line when the soft plan line gave way. qwen-uebertrag-1223: also when the plan line gave less than a
                              # page -- a partner's room (S4c / S4d) is asked for what the PASS lacks, not for a 1-GB corridor beside it (device 23.12.: 658 MiB asked where 94 were
                              # missing, 193 of 242 victims without a home, refused at every pass; the line is a planning target, soft at run time)
                              "plan": (float(v["free"] + v["ret"] + v.get("pool", 0.0)) - float(budget)) if "HARD line (soft:" in line_name
                              or ("HARD line" in line_name and _switch("FLLIPER_FORMHP_PEER_ROOM_HARD_LINE")) else plan,
                              "free": float(v["free"]), "ret": float(v["ret"]),
                              "hard": 1.0 if "HARD" in line_name else 0.0, "measured": 1.0 if src == "measured" else 0.0}
    except Exception as exc:  # noqa: BLE001 -- no widths: the caller keeps the host-only width
        logger.warning("%s widths failed: %s: %s", MARK, type(exc).__name__, exc)
    return out


def cap_rows(rows: int, page: int, plan_mib: Optional[int] = None, hard_mib: Optional[int] = None) -> Tuple[int, str, Optional[str]]:
    """The chunk width the peer cards carry (every peer row of the board): ``(rows, note, binding)``; ``binding`` = the card that cut the width, else None.

    Per card, budget = free + trimmable cache - LINE, width = (budget - a) / b on the card's measured line (or the SEED until it measured one),
    page aligned. The LINE is the PLAN line (1 GB + user reserve) with the planning intercept a (q0.9 of the residuals). Only when that gives less
    than ONE page does the HARD line (400 + user reserve) serve, as a NAMED soft fallback, with the maximum positive residual as the intercept;
    below one page there too the chunk runs one page (never refused) and the note says the card cannot carry more. A card that published no free
    bytes is not priced."""
    seen, best = _scan(int(rows), int(page), plan_mib, hard_mib)
    _effect(seen, best, int(rows))
    _room_effect(seen, best, int(rows))
    if best is None or best[1] >= int(rows):
        return int(rows), "", None
    card, ri, v, budget, src, a, b, line_name = best
    room = (f"; room: staging {v['stage']:.0f} MiB (cap {v['cap']:.0f} of ring {v['ring']:.0f} x {v['sblob']:.2f}) + row term to the knee {v['knee']:.0f}, "
            f"formhp-peerroom-1104") if v.get("knee", 0.0) > 0 else ""
    note = (f" peer{card} binds {ri} rows (free {v['free']:.0f} + trimmable {v['ret']:.0f} - {line_name} = {budget:.0f} MiB; {src} price {a:.0f} + "
            f"{b:.4f} MiB/row" + (f", {v['rounds']:.0f} rounds" if src == "measured" else " (COMPUTED, not measured: formhp_plan fused_marlin_moe buffers)")
            + room + (("; BELOW ONE PAGE: runs one page, the card cannot carry more" if ri <= int(page) else
                       f"; BELOW ITS LINE: runs {ri} rows all the same, {v['free'] + v['ret'] + v.get('pool', 0.0) - a - v.get('stage', 0.0) - b * ri:.0f} MiB stay physically free") if v.get("short") else "")
            + (f"; its free figure is STALE ({v.get('age', 0.0):.1f} s since the peer published): one page until it publishes again (formhp-vramboss-s4d-1109 N1)" if v.get("stale") else "")
            + "; formhp-peervram-1102)")
    return ri, note, f"peer{card}"


PRM = "peer-room"
#: formhp-peerroom-1104 hypothesis (package C, plan v7 rank 3; 230bl 212 peer_cap refusals, priced 0.16-0.17 MiB per chunk row against ~0.035 physics):
#: priced at a + ring_cap x staging + b x min(rows, knee), the peers bind a chunk only when not even one ring row fits beside a full sub-chunk.
#: metric = the peer's MiB per row of its row term (b, measured; the seed while unmeasured), target = physics = the row tensors (hidden x 16 B,
#: published by the peer); peer_cap = decisions a peer cut the width (target -90 % against 230bl: <= 10 % of decisions), ring_cut = cold rows a window
#: the room fit took from the ring (they stay with the host card, over the same uplink), near_oom = peer NEAR-OOM evaluations (must stay 0).
PRM_PEER_CAP_SHARE = 0.10
#: formhp-peerroom-fix-1104: allocator rounding between the measured staging and its bound (the caching allocator rounds blocks to 512 B / 2 MiB)
STAGE_TOL_MIB = 2.0


def _room_verdict(f, win_s):
    dec = int(f.counters.get("decisions", 0))
    pc = int(f.counters.get("peer_cap", 0))
    near = int(f.counters.get("near_oom", 0))
    phys = _pct(f.samples.get("phys", []), 0.5)
    b50 = _pct(f.samples.get("metric", []), 0.5)
    cards = sorted({int(k[3:]) for k in f.samples if k.startswith("cap") and k[3:].isdigit()})
    over = int(f.counters.get("staging_over_bound", 0))
    per = " ".join(f"cap_p50_peer{c}={_fmt(_pct(f.samples.get('cap%d' % c, []), 0.5))} ring_peer{c}={_fmt(_pct(f.samples.get('ring%d' % c, []), 0.5))} "
                   f"staging_mib_p50_peer{c}={_fmt(_pct(f.samples.get('stage%d' % c, []), 0.5))}" for c in cards)
    extra = (f"decisions={dec} peer_cap={pc} peer_cap_per_10min={_fmt(600.0 * pc / max(1.0, win_s))} near_oom_delta={near} "
             f"ring_cut_p50={_fmt(_pct(f.samples.get('cut', []), 0.5))} ring_cut_max={_fmt(max(f.samples.get('cut', [0.0]) or [0.0]))} "
             f"seed_priced={int(f.counters.get('seed', 0))} physics_mib_per_row={phys:.4f} rueckhol_ms=0 "
             f"staging_meas_over_bound={over} staging_meas_mib_max={_fmt(max(f.samples.get('stg_meas', [0.0]) or [0.0]))} "
             f"staging_bound_mib_max={_fmt(max(f.samples.get('stg_bound', [0.0]) or [0.0]))} {per}".rstrip())
    if near > 0:
        return "HARM", f"{near} NEAR-OOM evaluation(s) on a peer card under the room price", extra
    if dec == 0:
        return "NO_EFFECT", "no chunk decision priced a peer with a knee", extra
    if over > 0:
        return "IMPL_GAP", (f"the measured cold staging of a peer window exceeded its computed bound {over} time(s) (converter buffers growing with n?): "
                            f"the room price under-books the staging"), extra
    if pc > PRM_PEER_CAP_SHARE * dec:
        return "IMPL_GAP", f"a peer cut the width in {pc} of {dec} decisions (> {PRM_PEER_CAP_SHARE:.0%}): even one ring row does not fit beside a full sub-chunk", extra
    if phys > 0.0 and b50 > 2.0 * phys:
        return "IMPL_GAP", f"peer row term {b50:.4f} MiB/row > 2 x physics {phys:.4f} (allocator waste or an unmodelled row tensor)", extra
    return "OK", f"peer_cap in {pc} of {dec} decisions, row term {b50:.4f} MiB/row (physics {phys:.4f})", extra


def _room_effect(seen, best, rows: int) -> None:
    """formhp-peerroom-1104: FEATURE-EFFECT ``peer-room`` on the host, once per chunk decision that priced a peer with a knee; the ON line once per host
    board. Never raises."""
    try:
        knee = [(c, v, src, b) for c, _ri, v, _bu, src, _a, b, _ln in seen if v.get("knee", 0.0) > 0]
        if not knee:
            return
        if not _H["room_said"]:
            _H["room_said"] = True
            logger.info("%s PEERROOM on (host): %d peer card(s) priced at a + cap x staging + b x min(rows, knee) (knee %s); a peer binds the chunk only when "
                        "one ring row does not fit beside a full sub-chunk; FLLIPER_FORMHP_PEER_ROOM=0 = the linear price (bisect)", MARK, len(knee),
                        "/".join("%.0f" % v["knee"] for _c, v, _s, _b in knee))
        from flliper.srt import feature_effect as _fe

        phys0 = max(float(v.get("phys", 0.0)) for _c, v, _s, _b in knee)
        _fe.register(PRM, "peer_mib_per_row", phys0, phys0, cost="cold_rows_a_window_moved_from_the_peer_to_the_host_card(ring_cut)", lower_is_better=True,
                     physics_src="row tensors of one sub-chunk row on the peer: hidden x 16 B (h bf16 + partial bf16 + fp32 cast + cold partial + sum)",
                     verdict_fn=_room_verdict)
        _fe.count(PRM, "decisions")
        if best is not None and best[1] < rows and best[2].get("knee", 0.0) > 0:
            _fe.count(PRM, "peer_cap")
        for c, v, src, b in knee:
            _fe.observe(PRM, float(b))
            _fe.observe(PRM, float(v.get("phys", 0.0)), key="phys")
            _fe.observe(PRM, float(v["cap"]), key="cap%d" % c)
            _fe.observe(PRM, float(v["ring"]), key="ring%d" % c)
            _fe.observe(PRM, float(v["stage"]), key="stage%d" % c)
            _fe.observe(PRM, max(0.0, float(v["ring"]) - float(v["cap"])), key="cut")
            if v.get("stg_meas", 0.0) > 0.0:   # formhp-peerroom-fix-1104: measured staging beside the bound of the same round
                _fe.observe(PRM, float(v["stg_meas"]), key="stg_meas")
                _fe.observe(PRM, float(v["stg_bound"]), key="stg_bound")
                if v["stg_meas"] > v["stg_bound"] + STAGE_TOL_MIB:
                    _fe.count(PRM, "staging_over_bound")
            if src != "measured":
                _fe.count(PRM, "seed")
            last = _H["near_seen"].get(c)
            if last is not None and v["near"] > last:
                _fe.count(PRM, "near_oom", v["near"] - last)
            _H["near_seen"][c] = v["near"]
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _effect(seen, best, rows: int) -> None:
    try:
        from flliper.srt import feature_effect_lines as _fel

        _fel.peer_vram_fit([(c, v, src, a, b, ri, budget, ln, _H["ratio"].get(c, 0.0)) for c, ri, v, budget, src, a, b, ln in seen],
                           best[0] if (best is not None and best[1] < rows) else 0)
        _fel.peer_vram_trim([(c, v) for c, _ri, v, _bu, _s, _a, _b, _ln in seen])
    except Exception:  # noqa: BLE001 -- an instrument
        pass
