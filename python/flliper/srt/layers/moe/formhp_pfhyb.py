# SPDX-License-Identifier: Apache-2.0
"""Form B prefill: a stream-all window streams only the cold experts worth their uplink bytes; the rest of the live cold rows
stay in host RAM and their ROUTED lookups are computed by the CPU engine (formhp-prefill-1027, ``FORMHP-PFHYB``).

Finding (formb69, boot ``..._5ab17f6914_1026_215104``; the agent workload: 150k cached + 1-5k new tokens per turn): every
prefill chunk >= the stream-all threshold (1152-1280 rows on that boot) streamed EVERY live cold row over the ONE shared Gen4
uplink -- round 4281, 2517 rows: ``cold_split=host:4936,peer1:1536,peer2:1536`` = 8008 expert-layers, 20.6 GiB
(FORMHP-PREFILLBW ``all_gib=20.62``), i.e. >= 0.70 s at 31.5 GB/s nominal (0.85 s at the measured 26 GB/s) for a chunk whose
whole budget at 7000 tok/s is 0.36 s. The uplink bytes per chunk are the physical floor of every chunk below ~10k rows. Two
parts of those bytes buy nothing: live rows the window does not route at all (the measured routed fraction is 0.48 at 512
rows and 0.62 at 1221 rows, FORMHP-COLDSTREAM threshold lines) and rows routed with 1-3 tokens, whose 2.64 MiB cross the
uplink to multiply a few rows.

THE RULE (per stream-all window of ``T`` rows and layer ``l``, a pure function of (l, T) and the round's frozen inputs, so the
host's prefetch of l + 1, the 3080s' pre-assignment and the window's own assignment agree):

* expected rows of a live cold row (expert ``e``): ``lam = T x top_k x share(l, e)``, ``share`` = the swap cascade's decayed
  heat of the layer (the live counter the placement runs on), frozen at the round's layer 0;
* CPU price of the row: ``scale x (P(routed) x per_expert + lam x per_row)`` with ``P = 1 - exp(-lam)`` -- the FORMHP-PREFILL-
  CPUSPLIT terms of this boot (per touched expert, per row, its measured wall/prediction scale; an unrouted row costs nothing);
* stream price of the row: ``t_s`` = the host card's measured copy ms per expert (RateModel ST_H2D), at least the expert's bytes
  over the nominal uplink;
* rows go to the CPU in ascending ``lam`` while (a) the CPU price of the row is at most ``kappa x t_s``
  (``FLLIPER_FORMHP_PFHYB_KAPPA``, default 3: the uplink is the binding resource, the CPU is otherwise idle in prefill) and
  (b) the layer's CPU part stays below the uplink time of the rows still streamed (both run at once: balance), and (c) below
  ``FLLIPER_FORMHP_PFHYB_CPU_MS_MAX`` per window when set;
* the kept rows are split over the three cards exactly as before (formhp_pfbal); a dropped row has no owner on the board, the
  host's stream skips it, and after the window's router the host computes the dropped rows' lookups on the CPU engine (one
  async device->host copy on a side stream, the compute stream is never blocked), uploads only the token rows that have such a
  lookup, and adds them like the routed window's CPU part. A failure there streams the dropped rows on the host card instead
  (named, sampled): never a lost lookup.

Rechnung (heat prior ``formhp-heat-prior-latest.json``, formb69 placement, 26 GB/s): uplink floor of the cold rows at 2517 rows
642 ms -> 403 ms streamed + 393 ms CPU in parallel; at 4096 rows 642 -> 456 + 348 ms; at 16384 rows 642 -> 596 + 84 ms. The prior
is smoother than one prompt's routing, so a real chunk drops more unrouted rows than this.

``FLLIPER_FORMHP_PFHYB`` (default on, rule 14.10.); 0 = every live cold row of a stream-all window streams (the old rule).

TIER ORDER (formhp-prefill4-1027, relayed 27.10.).
formb84 (``..._7b5337f398_1027_080252``)
round 3163, 1072 rows: ``cpu_split=...experts:2946`` (86.0 % of the live rows dropped), ``door_collect 278.2`` -- the host
waited for the CPU part while both 3080s ran their 48 probes. Two terms of THE RULE were wrong for that:

* ``t_s`` was the host card's copy ms per expert -- on the 5090's ingress, which the 3080s' partial reads share (formb83:
  12.1 GB/s), not the uplink's price. The uplink is shared by all three cards: ``t_s`` = the expert's bytes over the measured
  uplink (``FLLIPER_FORMHP_PFHYB_UPLINK_GBPS``, 26 GB/s CE, bl/hw1027_cges3g);
* nothing asked whether the cards get the rows in time anyway. The window's card time ``budget_ms`` (HostPeerCold: the host's
  dense layer + the split's largest fixed term) hides that much uplink, and the cards take ``cards_rows`` within it (both
  3080s' rings, then the host's room at its per-expert cost incl. its thread's issue and ingress): a row goes to the CPU only
  while the uplink time of the rows still streamed exceeds the budget (the uplink binds) or more rows are kept than the cards
  take -- otherwise the 3080s / the 5090 take it.
"""

from __future__ import annotations

import os
import logging
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFHYB"
DEFAULT_KAPPA = 3.0
#: a dropped row routed with at least this many rows in a window is a heat MISS (named on the line)
HEAVY_ROWS = 16
#: the uplink rate the stream price never undercuts (Gen4 x16 nominal)
UPLINK_GBPS_NOMINAL = 31.5
#: formhp-prefill4-1027: the measured shared uplink (H2D/D2H of all three cards over the switch's one x16 port, CE copies,
#: bl/hw1027_cges3g 27.10.: ~26 GB/s) -- the stream price of a row when the cards' window budget is known
UPLINK_GBPS_MEASURED = 26.0
#: formhp-prefill3-1027: a layer whose live cold rows stream in less than this many ms keeps streaming them all (a few MiB over
#: the uplink are cheaper than any CPU part on the host's critical path)
MIN_STREAM_MS_PER_LAYER = 2.0


#: nemochonk-422b-1223: a chunk within this many seconds of the last counted window is the same prompt's next one (0.2-0.3 s between two chunks; another
#: request has a decode between). Wrong = a worse guess, never a wrong sum: the router's lookups are all computed, streamed late or on the CPU
SAME_PROMPT_S = 0.6
#: token rows the heat of earlier requests counts for beside the prompt's own
PRIOR_ROWS = 256.0
FIRST_ENV = "FLLIPER_FORMHP_PFHYB_FIRST"
#: ds41-1227 (:data:`FIRST_ENV`): the share of a window's time in which the link may bring experts ahead for the first piece of a prompt; the rest is for the answers and the ones that are asked for late
FIRST_LINK_SHARE = 0.8


def _now() -> float:
    import time as _time

    return _time.monotonic()


def _env(name: str, default: Any) -> Any:
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- unit context: the default
        return default


def uplink_now() -> float:
    """``FLLIPER_FORMHP_PFHYB_UPLINK_GBPS`` as it stands (also in the switch file, read at a pass's first window): what the cards' one link to host RAM brings, GB/s."""
    v = float(_env("FLLIPER_FORMHP_PFHYB_UPLINK_GBPS", UPLINK_GBPS_MEASURED))
    return v if v > 0 else UPLINK_GBPS_MEASURED


def enabled() -> bool:
    """FLLIPER_FORMHP_PFHYB AND a W4A16 CPU tier (formhp-cpuw4a16-1029: the dropped rows run on the CPU engine, which must not
    compute int8 activations)."""
    if not bool(_env("FLLIPER_FORMHP_PFHYB", True)):
        return False
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as _k

    return _k.tier_can_prefill()  # formhp-expfmt-gguf-1030: W4A16 or a format's own row kernel (GGUF)


#: formhp-pfhost-1028 F4c: rounds a missed expert stays streamed (re-armed by every new miss); FLLIPER_FORMHP_PFHYB_MISS_HOLD_ROUNDS
MISS_HOLD_ROUNDS = 8


def wait_measured_enabled() -> bool:
    """formhp-latte-1029 FLLIPER_FORMHP_PFHYB_WAIT_MEASURED (default on): nothing is dropped to the CPU before the cards' time
    of a stream-all window is measured (the card cap needs it)."""
    v = _env("FLLIPER_FORMHP_PFHYB_WAIT_MEASURED", 1)
    try:
        return str(v).strip().lower() not in ("0", "false", "off", "no")
    except Exception:  # noqa: BLE001
        return True


def card_cap_enabled() -> bool:
    return bool(_env("FLLIPER_FORMHP_PFHYB_CARD_CAP", True))


def switched_on() -> bool:
    """``FLLIPER_FORMHP_PFHYB`` as it stands now: the host asks at the first layer of every pass (``HostPeerCold._follow_switches``). A server that started without the hybrid has nothing to turn on."""
    return bool(_env("FLLIPER_FORMHP_PFHYB", True))


def rescue_enabled() -> bool:
    """formhp-pfgapfix-1029 MISS RESCUE (FLLIPER_FORMHP_PFHYB_RESCUE, default on): a dropped row the router then routed so heavily
    that its CPU price exceeds the select's own bound (kappa x t_s) streams on the host card after all."""
    v = _env("FLLIPER_FORMHP_PFHYB_RESCUE", 1)
    try:
        return str(v).strip().lower() not in ("0", "false", "off", "no")
    except Exception:  # noqa: BLE001
        return True


#: formhp-pfumbau-1029 P1.2 (S6-U5): Basalt's ``stream_all_min`` (src/prefill/prefill.cpp:79, g_stream_all_min = 6144): from this
#: chunk size on Basalt hands the CPU pool nothing (``cpu_maybe ... && !stream_all``, prefill.cpp:2173) -- every non-resident
#: expert streams. Here: a window of at least this many rows drops no row to the CPU.
CPU_MAX_ROWS_DEFAULT = 6144


def cpu_max_rows() -> int:
    """``FLLIPER_FORMHP_PFHYB_CPU_MAX_ROWS`` (also in the switch file, read at a round's first window): the window size from which the hybrid streams every live cold row; 0 = no limit. Unset: 6144,
    Basalt's stream_all_min -- and no limit where a pass costs its distinct experts, not its rows (plan profile ``pass_saturates``, v100-1225).

    WHY NOT THERE. The rule was made for experts of 2.8 MiB. The 422B's are 7.9, and 9600 of them lie in RAM: 5 280 rows took 2.1 s, with 3 000 of them on the link and a thousand light ones on the CPU
    -- the other 5 400 no row had asked for --, 7 041 rows took 4.2 s with all of them on the link, 70 GiB. What the rule guarded against, a CPU part of four seconds, is held by the cap of the cards' own
    time (:meth:`HybridColdSet.freeze`) and by the count of the prompt's own experts since."""
    raw = str(os.environ.get("FLLIPER_FORMHP_PFHYB_CPU_MAX_ROWS", "") or "").strip()
    try:
        if raw:
            return max(0, int(raw))
        from flliper.srt import formhp_plan as _fp

        prof = getattr(_fp, "model_profile", None)
        return 0 if bool((prof() if callable(prof) else {}).get("pass_saturates")) else CPU_MAX_ROWS_DEFAULT
    except Exception:  # noqa: BLE001 -- no number, no plan: the rule
        return CPU_MAX_ROWS_DEFAULT


def window_card_ms(t_light0: float, t_collected: float, wait_in_loop_ms: float) -> float:
    """formhp-pfhost-1028 F4b: the cards' time of a window the CPU part may use -- from the point the host submitted the CPU part
    (``t_light0``, perf_counter s) to the window's last collected partial (``t_collected``), MINUS what the host thread already
    waited for the CPU part inside the collect loop (a range hand-off resolved it there): an overrun must not lengthen the
    measured card time and so raise its own cap."""
    return max(0.0, (float(t_collected) - float(t_light0)) * 1000.0 - max(0.0, float(wait_in_loop_ms)))


class HybridColdSet:
    """``HostPeerCold.hyb``: which live cold rows a stream-all window streams; the rest go to the CPU engine (module docstring)."""

    def __init__(self, *, heat_fn: Callable[[], Optional[np.ndarray]], rows_fn: Callable[[], np.ndarray],
                 cpu_costs_fn: Callable[[], Tuple[float, float, float]], expert_bytes: int, top_k: int = 10,
                 kappa: Optional[float] = None, cpu_ms_max: Optional[float] = None, emit: Optional[Callable[[str], None]] = None):
        self.heat_fn = heat_fn
        self.rows_fn = rows_fn
        self.cpu_costs_fn = cpu_costs_fn
        self.expert_bytes = int(expert_bytes)
        self.top_k = int(top_k)
        self.kappa = float(_env("FLLIPER_FORMHP_PFHYB_KAPPA", DEFAULT_KAPPA) if kappa is None else kappa)
        self.cpu_ms_max = float(_env("FLLIPER_FORMHP_PFHYB_CPU_MS_MAX", 0.0) if cpu_ms_max is None else cpu_ms_max)
        self.emit = emit if emit is not None else logger.info
        #: formhp-prefill3-1027: below this uplink time of a layer's live cold rows nothing is dropped
        self.min_stream_ms = MIN_STREAM_MS_PER_LAYER
        self._share: Optional[np.ndarray] = None
        #: ds41-1228: the same shares for :meth:`likely`, also in a round that drops nothing yet
        self._warm: Optional[np.ndarray] = None
        self._costs = (0.0, 0.0, 1.0)
        self._t_s = 0.0
        #: formhp-prefill4-1027 TIER ORDER: the cards' ms per window of this round (None = unknown: the old rule)
        self._budget: Optional[float] = None
        self._cards_rows: Optional[int] = None
        self.uplink_gbps = uplink_now()
        #: formhp-pfhost-1028 F4b: the cards' measured ms per token row of each stream-all window (latest, per layer) and the
        #: round's cap of the CPU part per layer (frozen at layer 0 for the round's T; no entry = not measured yet = no cap)
        self.card_ms_per_row: Dict[int, float] = {}
        self._card_cap: Dict[int, float] = {}
        self.card_cap_on = card_cap_enabled()
        self._capped_layers: set = set()
        #: formhp-pfhost-1028 F4c: (layer, expert) -> rounds left in which a dropped-and-missed expert is not dropped again;
        #: the misses of the running round wait in _miss_pending (moved at end_round), the round's held set is frozen at freeze()
        self.miss_hold_rounds = int(_env("FLLIPER_FORMHP_PFHYB_MISS_HOLD_ROUNDS", MISS_HOLD_ROUNDS))
        self._hold: Dict[Tuple[int, int], int] = {}
        self._miss_pending: set = set()
        self._held: Dict[int, set] = {}
        #: nemochonk-422b-1223: what THIS prompt's chunks routed so far: layer -> (token rows seen, lookups per expert) of the CPU tier; ``_obs`` = the round's copy
        self._seen: Dict[int, Tuple[int, np.ndarray]] = {}
        self._seen_t = -1e18
        self._obs: Dict[int, Tuple[int, np.ndarray]] = {}
        #: ds41-1227: rows a layer without a count of this prompt streams at least, layers that had none this round
        self._first: Optional[int] = None
        self.first_layers = 0
        self._T = -1
        self.why_off = "not frozen"
        self.round = self._zero()
        self.total = self._zero()
        self.fallbacks = 0
        self.rounds = 0

    @staticmethod
    def _zero() -> Dict[str, float]:
        return {"windows": 0, "live": 0, "kept": 0, "dropped": 0, "pred_ms": 0.0, "res_windows": 0, "cpu_experts": 0,
                "cpu_rows": 0, "cpu_ms": 0.0, "cpu_pred_ms": 0.0, "misses": 0, "unrouted": 0, "tokens_up": 0,
                "rescued": 0, "rescued_rows": 0, "rescued_cpu_ms": 0.0}

    # -- the round's frozen inputs ---------------------------------------------------------------------------------------
    def stream_ms_floor(self) -> float:
        return self.expert_bytes / (UPLINK_GBPS_NOMINAL * 1e6) if self.expert_bytes > 0 else 0.0

    def freeze(self, T: int, h2d_ms_per_expert: float = 0.0, budget_ms: Optional[float] = None,
               cards_rows: Optional[int] = None, first_rows: Optional[int] = None) -> None:
        """At a round's layer 0: the heat shares per layer, the CPU terms and the stream price, fixed for the round.
        ``budget_ms`` (formhp-prefill4-1027 TIER ORDER): the cards' own ms per window; with it the stream price is the uplink's
        and only the rows the uplink cannot deliver within it go to the CPU. ``first_rows`` (ds41-1227): so many rows of a layer
        this prompt has shown nothing of yet are streamed at least (``HostPeerCold._first_rows``); None = the rule as it is."""
        self._T = int(T)
        self.uplink_gbps = uplink_now()
        self._first, self.first_layers = first_rows, 0
        self._big = 0 < cpu_max_rows() <= int(T)  # formhp-pfumbau-1029 P1.2: a big window streams everything (Basalt)
        self._card_cap = ({int(l): pr * float(T) for l, pr in self.card_ms_per_row.items()} if self.card_cap_on else {})
        held: Dict[int, set] = {}
        for (l, e) in self._hold:
            held.setdefault(int(l), set()).add(int(e))
        self._held = held
        if _now() - self._seen_t > SAME_PROMPT_S:
            self._seen = {}
        self._obs = dict(self._seen)
        self._budget = float(budget_ms) if (budget_ms is not None and budget_ms >= 0) else None
        self._cards_rows = int(cards_rows) if (self._budget is not None and cards_rows is not None and cards_rows >= 0) else None
        self._share = self._warm = None
        try:
            heat = self.heat_fn()
        except Exception as exc:  # noqa: BLE001 -- no heat: nothing dropped this round (named on the line)
            heat = None
            self.why_off = f"heat {type(exc).__name__}"
        if heat is None:
            self.why_off = "no heat"
        else:
            h = np.asarray(heat, dtype=np.float64)
            tot = h.sum(axis=1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                self._share = self._warm = np.where(tot > 0, h / np.where(tot > 0, tot, 1.0), 0.0)
            self.why_off = ""
            if self.card_cap_on and not self.card_ms_per_row and wait_measured_enabled():
                # formhp-latte-1029 WAIT MEASURED (formb179 4a2d0214d2 / formb180 ef2e5eaea: the boot's FIRST
                # stream-all window -- a 3776 / 3392-row first pass since the first-pass room lend -- dropped 52 % of the live cold
                # rows on a boot-cold heat with no card cap ("card_cap_ms=0.0", budget_ms=7.81): "misses=937", cpu_rows=111921,
                # cpu_ms=1973.5, door_collect_ms 1666 / 1721; formb179h1 measured the cards in a 320-row first pass and its first
                # stream-all round dropped 19 %, misses=112, door_collect 99.8 ms): no row is dropped before the cards' time of a
                # stream-all window is measured -- this round streams every live row and measures it
                self._share = None
                self.why_off = "cards unmeasured (the first stream-all round streams every live row and measures them)"
        try:
            pe_us, pr_us, scale = self.cpu_costs_fn()
            self._costs = (float(pe_us) / 1000.0, float(pr_us) / 1000.0, max(0.05, float(scale)))
        except Exception:  # noqa: BLE001 -- seeds of the CPU split
            from flliper.srt.layers.moe.formhp_prefill_cpu_split import SEED_CPU_PER_EXPERT_US, SEED_CPU_PER_ROW_US

            self._costs = (SEED_CPU_PER_EXPERT_US / 1000.0, SEED_CPU_PER_ROW_US / 1000.0, 1.0)
        if self._budget is not None and self.expert_bytes > 0:
            self._t_s = max(self.expert_bytes / (self.uplink_gbps * 1e6), self.stream_ms_floor())
        else:
            self._t_s = max(float(h2d_ms_per_expert or 0.0), self.stream_ms_floor())

    def note_routed(self, layer: int, slots_h: torch.Tensor) -> None:
        """nemochonk-422b-1223: the window's routed CPU-tier lookups, every row (streamed or dropped), counted per expert for the prompt's NEXT chunk. nacht16:
        460-930 experts of every pass were dropped by the heat of earlier requests and streamed late, one by one -- in a prompt's second chunk as
        in its first. A new array per note: the running round's choice (``_obs``) never moves."""
        try:
            sl = slots_h.numpy().reshape(-1).astype(np.int64)
            hr = np.asarray(self.rows_fn()[int(layer)])
            e_idx = np.flatnonzero(hr >= 0)
            if not e_idx.size:
                return
            cnt = np.bincount(sl[sl >= 0], minlength=int(hr[e_idx].max()) + 1)
            n = np.zeros(hr.shape[0], dtype=np.float64)
            n[e_idx] = cnt[hr[e_idx].astype(np.int64)]
            T0, n0 = self._seen.get(int(layer), (0, None))
            self._seen[int(layer)] = (T0 + int(slots_h.shape[0]), n if n0 is None else n0 + n)
            self._seen_t = _now()
        except Exception:  # noqa: BLE001 -- no count: the heat alone, as before
            self._seen.pop(int(layer), None)

    def cpu_ms(self, lam: np.ndarray) -> np.ndarray:
        pe, pr, scale = self._costs
        return scale * ((1.0 - np.exp(-lam)) * pe + lam * pr)

    # -- the choice ------------------------------------------------------------------------------------------------------
    @property
    def stream_ms(self) -> float:
        """What a row costs the link in this round."""
        return self._t_s

    def knows(self, layer: int) -> bool:
        """This prompt has shown which experts of ``layer`` it asks for (:meth:`note_routed`)."""
        return int(layer) in self._obs

    def likely(self, layer: int, T: int, most: int, below: Optional[int] = None) -> List[int]:
        """ds41-1228 (FORMHP-HEAT-AHEAD): the CPU rows a window of ``T`` rows of ``layer`` will most likely ask for, the surest first, at most ``most``: by the round's heat shares and what this prompt has shown of the
        layer. Only rows below ``below``, none that is expected less than once. [] = no heat, or nothing of the kind in host RAM."""
        sh = self._warm
        if sh is None or most <= 0 or not 0 <= int(layer) < sh.shape[0]:
            return []
        hr = np.asarray(self.rows_fn()[int(layer)])
        e = np.flatnonzero((hr >= 0) & (hr < (np.iinfo(np.int32).max if below is None else int(below))))
        lam = float(T) * float(max(1, self.top_k)) * sh[int(layer)][e]
        obs = self._obs.get(int(layer))
        if obs is not None and obs[1].shape[0] == sh.shape[1]:
            lam = (obs[1][e] * float(T) + PRIOR_ROWS * lam) / (obs[0] + PRIOR_ROWS)
        first = np.lexsort((hr[e], -lam))[: int(most)]
        return [int(r) for r in hr[e[first]][lam[first] >= 1.0]]

    def prices(self, layer: int, rows: Sequence[int], T: int) -> Optional[Dict[int, float]]:
        """ds41-1228: ms the CPU is expected to take for each of ``rows`` in a stream-all window of ``T`` rows, by the inputs of :meth:`select`; None = this round leaves the CPU nothing."""
        got = self._expected(layer, rows, T)
        return None if got is None else dict(zip((int(r) for r in rows), got[2].tolist()))

    def _expected(self, layer: int, rows: Sequence[int], T: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """(expert, expected lookups, CPU ms) of every one of ``rows``; an unknown expert's are infinite."""
        sh = self._share
        if sh is None or int(T) != self._T or not len(rows) or self._t_s <= 0 or not (0 <= int(layer) < sh.shape[0]):
            return None
        if getattr(self, "_big", False):
            # formhp-pfumbau-1029 P1.2 (S6-U5): no CPU part in a window of >= cpu_max_rows() rows (Basalt prefill.cpp:2173) --
            # formb188: an 8353-row window dropped 2838 experts on a decode-phase heat, cpu_ms=4024 of wall 5618
            return None
        hr = np.asarray(self.rows_fn()[int(layer)])
        e_idx = np.flatnonzero(hr >= 0)
        if e_idx.size == 0:
            return None
        top = int(hr[e_idx].max()) + 1
        row_e = np.full(max(top, max(rows) + 1), -1, dtype=np.int64)
        row_e[hr[e_idx].astype(np.int64)] = e_idx
        r_arr = np.asarray(rows, dtype=np.int64)
        e_of = row_e[r_arr]
        share = np.where(e_of >= 0, sh[int(layer)][np.clip(e_of, 0, sh.shape[1] - 1)], np.inf)  # unknown expert: kept
        lam = float(T) * float(max(1, self.top_k)) * share
        obs = self._obs.get(int(layer))
        if obs is not None and obs[1].shape[0] == sh.shape[1]:
            # the prompt's own count, with the heat as PRIOR_ROWS rows of it (an expert that came onto the CPU tier since has the heat's share only)
            n_e = np.where(e_of >= 0, obs[1][np.clip(e_of, 0, sh.shape[1] - 1)], np.inf)
            lam = np.where(np.isfinite(lam), (n_e * float(T) + PRIOR_ROWS * lam) / (obs[0] + PRIOR_ROWS), lam)
        return e_of, lam, np.where(np.isfinite(lam), self.cpu_ms(np.where(np.isfinite(lam), lam, 0.0)), np.inf)

    def select(self, layer: int, rows: Sequence[int], T: int) -> Tuple[List[int], List[int], float]:
        """(rows streamed, rows dropped to the CPU, predicted CPU ms) of a stream-all window of ``T`` rows. A pure function of
        (layer, T) within a round (frozen at its layer 0)."""
        rows = [int(r) for r in rows]
        got = self._expected(layer, rows, T)
        if got is None:
            return rows, [], 0.0
        r_arr, obs, (e_of, lam, cost) = np.asarray(rows, dtype=np.int64), self._obs.get(int(layer)), got
        order = np.argsort(lam, kind="stable")
        t_s = self._t_s
        U = len(rows) * t_s
        if U < self.min_stream_ms:  # formhp-prefill3-1027: small byte volume -> always stream
            return rows, [], 0.0
        held = self._held.get(int(layer)) if obs is None else None      # (the count says it better than a miss of another prompt)
        C = 0.0
        drop: List[int] = []
        cap = self.cpu_ms_max if self.cpu_ms_max > 0 else math.inf
        # formhp-pfhost-1028 F4b (formb135 A-log: the CPU part 295 ms per chunk, the host waited light 15.6 ms per 1000 tokens):
        # the CPU part of this window never exceeds the cards' measured time of this window -- the host thread joins the CPU
        # part after the last partial, so every ms beyond the cards' time is a ms the host waits
        card_cap = self._card_cap.get(int(layer), math.inf)
        budget, cards = self._budget, self._cards_rows
        n_kept = len(rows)
        # ds41-1227: the heat of other texts does not say what a new one asks for: half of what it left out came late, one by one onto this card, 800 of 1 700 a first piece (DeepSeek-V4.1: 0.3 s behind the second; the
        # 422B 0.25 to 0.66). Until the prompt has shown its own experts only what neither rings nor link can carry stays out
        least = self._first if (obs is None and self._first is not None) else 0
        self.first_layers += least > 0
        for i in order:
            if n_kept <= least:
                break
            if held and int(e_of[i]) in held:
                continue  # formhp-pfhost-1028 F4c: dropped and missed in a recent round -- this expert streams (the cards take it)
            c = float(cost[i])
            # TIER ORDER: the cards get the rest within their own window time and capacity
            if budget is not None and U <= budget and (cards is None or n_kept <= cards):
                break
            if not math.isfinite(c) or c > self.kappa * t_s or C + c > U - t_s or C + c > cap:
                break
            if C + c > card_cap:
                self._capped_layers.add(int(layer))
                break
            C += c
            U -= t_s
            n_kept -= 1
            drop.append(int(r_arr[i]))
        if not drop:
            return rows, [], 0.0
        ds = set(drop)
        return [r for r in rows if r not in ds], sorted(drop), C

    def note_card_ms(self, layer: int, T: int, card_ms: float) -> None:
        """formhp-pfhost-1028 F4b: the cards' measured time of a stream-all window (:func:`window_card_ms`); the next round's
        cap of the CPU part of ``layer`` (scaled to that round's T)."""
        if int(T) > 0 and card_ms >= 0:
            self.card_ms_per_row[int(layer)] = float(card_ms) / float(T)

    def note_window(self, live: int, kept: int, dropped: int, pred_ms: float) -> None:
        st = self.round
        st["windows"] += 1
        st["live"] += int(live)
        st["kept"] += int(kept)
        st["dropped"] += int(dropped)
        st["pred_ms"] += float(pred_ms)

    # -- the residual (the dropped rows' routed lookups) -------------------------------------------------------------------
    def residual_inputs(self, slots_h: torch.Tensor, w_h: torch.Tensor, dropped: Sequence[int]):
        """Host tensors of the window's cold lookups -> (token index int64, slots [n, k] with every other lookup masked, weights,
        touched experts, routed lookups, rows per touched row) of the dropped rows' lookups."""
        sl = slots_h.to(torch.int64)
        top = max(int(sl.max().item()) if sl.numel() else -1, max(dropped)) + 2
        keep = torch.zeros(top, dtype=torch.bool)
        keep[torch.tensor([int(r) + 1 for r in dropped], dtype=torch.int64)] = True
        m = keep.index_select(0, (sl + 1).reshape(-1)).view(sl.shape)
        tok = torch.nonzero(m.any(dim=1), as_tuple=False).reshape(-1)
        if tok.numel() == 0:
            return tok, None, None, 0, 0, {}
        sl_c = torch.where(m, slots_h, torch.full_like(slots_h, -1)).index_select(0, tok)
        w_c = torch.where(m, w_h, torch.zeros_like(w_h)).index_select(0, tok)
        live = sl[m]
        uniq, cnt = torch.unique(live, return_counts=True)
        counts = {int(r): int(n) for r, n in zip(uniq.tolist(), cnt.tolist())}
        return tok, sl_c, w_c, len(counts), int(live.numel()), counts

    def rescue_rows(self, counts: Dict[int, int], far: Optional[int] = None) -> Tuple[List[int], float]:
        """formhp-pfgapfix-1029 MISS RESCUE: ``(rows, cpu ms they would cost)`` of the dropped rows whose ROUTED lookups make their
        CPU price exceed the select's own per-row bound ``kappa x t_s`` -- the select's rule applied to the router's count instead
        of the heat's expectation (``lam``). Those rows stream on the host card (``_hyb_fallback``'s path, one expert copy each)
        instead of costing the CPU ``per_expert + n x per_row``.

        formb188 (``boot_..._902af4c93e_1029_085421``) round 10748, the first prefill after a 290 s decode phase (the heat
        was the decode's): ``FORMHP-PFHYB ... dropped=3498 cpu_experts=2838 cpu_rows=217451 cpu_ms=4024.1 misses=1381``,
        ``FORMHP-PREFILLCLOCK ... tokens=8353 wall_ms=5618.1 ... cold_cpu_ms=3931.5`` (the next 8353-row chunk: 1461.7 ms) -- 77 rows
        per CPU expert at 23.5 us/row against 0.106 ms to stream the expert. The miss hold (F4c) only protects the NEXT rounds.

        ``far`` (ds41-1228): rows from here on are registered with no driver. To load one holds the thread that serves all cards until the card has done everything queued before it. DeepSeek-V4.1, 64 wide passes of 3.2 to
        3.8 s: 0.8 s of each in such calls, for rows of 10 to 24 lookups that are 2 to 5 ms of the CPU's. They stay with it, but for those that take it longer than the call (``formhp_peer_cold.far_to_load``)."""
        if not counts or not rescue_enabled() or self._t_s <= 0:
            return [], 0.0
        pe, pr, _frozen = self._costs
        scale = _frozen
        try:
            pe_us, pr_us, scale = self.cpu_costs_fn()
            pe, pr = float(pe_us) / 1000.0, float(pr_us) / 1000.0
        except Exception:  # noqa: BLE001 -- the round's frozen terms
            pass
        bound = self.kappa * self._t_s
        cost = {int(r): float(scale) * (pe + float(n) * pr) for r, n in counts.items()}
        out = [r for r, c in cost.items() if c > bound]
        if far is not None:
            from flliper.srt.layers.moe.formhp_peer_cold import far_to_load

            out = [r for r in out if r < far] + far_to_load({r: cost[r] for r in out if r >= far}, self.expert_bytes)
        return sorted(out), float(sum(cost[r] for r in out))

    def note_rescue(self, n_rows: int, n_lookups: int, cpu_ms: float) -> None:
        st = self.round
        st["rescued"] += int(n_rows)
        st["rescued_rows"] += int(n_lookups)
        st["rescued_cpu_ms"] += float(cpu_ms)

    def pred_ms_of(self, counts: Dict[int, int]) -> float:
        """The CPU split's price of the actual routed rows (its run() folds measured / predicted into its scale)."""
        if not counts:
            return 0.0
        # formhp-prefill3-1027 (formb77b): priced with the CPU split's LIVE scale -- its run() moves the scale by measured / this
        # prediction once per window; a prediction with the round's frozen scale compounded that factor 48 times a round
        # (round 2415: cpu_pred_ms 1620.6 vs 254 measured -> scale ~1e-7 -> round 2417 dropped 4716 of 5000 rows, the CPU part
        # took 967 ms; later rounds cpu_pred_ms ~1e+27)
        pe, pr, _frozen = self._costs
        try:
            pe_us, pr_us, scale = self.cpu_costs_fn()
            pe, pr = float(pe_us) / 1000.0, float(pr_us) / 1000.0
        except Exception:  # noqa: BLE001
            scale = _frozen
        n = np.asarray(list(counts.values()), dtype=np.float64)
        return float(scale * (len(n) * pe + n.sum() * pr))

    def note_residual(self, n_experts: int, n_rows: int, ms: float, pred_ms: float, counts: Dict[int, int], dropped: int,
                      tokens: int, layer: Optional[int] = None) -> None:
        """``misses`` = dropped rows (experts) the window then routed with >= :data:`HEAVY_ROWS` token rows (the heat said cold, the
        router said hot): their CPU cost grows with those rows (per_row x n), the cards would have taken them for one copy.
        formhp-pfhost-1028 F4c: with ``layer`` given, those experts are held off the drop for :attr:`miss_hold_rounds` rounds
        (from the next round on; 0 = off)."""
        if layer is not None and self.miss_hold_rounds > 0:
            heavy = [int(r) for r, v in counts.items() if v >= HEAVY_ROWS]
            if heavy:
                try:
                    hr = np.asarray(self.rows_fn()[int(layer)])
                    for r in heavy:
                        e = np.flatnonzero(hr == r)
                        if e.size:
                            self._miss_pending.add((int(layer), int(e[0])))
                except Exception:  # noqa: BLE001 -- no row map: no hold (the old rule), never a broken window
                    pass
        st = self.round
        st["res_windows"] += 1
        st["cpu_experts"] += int(n_experts)
        st["cpu_rows"] += int(n_rows)
        st["cpu_ms"] += float(ms)
        st["cpu_pred_ms"] += float(pred_ms)
        st["misses"] += sum(1 for v in counts.values() if v >= HEAVY_ROWS)
        st["unrouted"] += max(0, int(dropped) - len(counts))
        st["tokens_up"] += int(tokens)

    def end_round(self, round_no: int, tokens: int) -> str:
        r, self.round = self.round, self._zero()
        for k in self.total:
            self.total[k] += r[k]
        self.rounds += 1
        capped, self._capped_layers = len(self._capped_layers), set()
        # formhp-pfhost-1028 F4c: age the holds by one round, (re-)arm the experts this round missed
        self._hold = {k: v - 1 for k, v in self._hold.items() if v > 1}
        for k in self._miss_pending:
            self._hold[k] = self.miss_hold_rounds
        self._miss_pending = set()
        if not r["windows"]:
            return ""
        gib = r["dropped"] * self.expert_bytes / 2**30
        line = (f"{MARK} round={round_no} tokens={tokens} windows={int(r['windows'])} live={int(r['live'])} "
                f"streamed={int(r['kept'])} dropped={int(r['dropped'])} "
                f"dropped_pct={100.0 * r['dropped'] / r['live'] if r['live'] else 0.0:.1f} unrouted={int(r['unrouted'])} "
                f"cpu_experts={int(r['cpu_experts'])} cpu_rows={int(r['cpu_rows'])} cpu_ms={r['cpu_ms']:.1f} "
                f"cpu_pred_ms={r['cpu_pred_ms']:.1f} plan_cpu_ms={r['pred_ms']:.1f} misses={int(r['misses'])} "
                f"tokens_up={int(r['tokens_up'])} uplink_gib_saved={gib:.2f} uplink_ms_saved={r['dropped'] * self._t_s:.1f} "
                f"t_s_ms={self._t_s:.4f} kappa={self.kappa:g} cpu_ms_max={self.cpu_ms_max:g} fallbacks={self.fallbacks} "
                f"budget_ms={'-' if self._budget is None else f'{self._budget:.2f}'} "
                f"cards_rows={'-' if self._cards_rows is None else self._cards_rows} "
                f"card_cap={'on' if self.card_cap_on else 'off'} card_capped={capped} "
                f"card_cap_ms={sum(self._card_cap.values()):.1f} miss_held={len(self._hold)} "
                f"rescued={int(r['rescued'])} rescued_rows={int(r['rescued_rows'])} "
                f"rescued_cpu_ms={r['rescued_cpu_ms']:.1f} rescue={'on' if rescue_enabled() else 'off'}"
                + (f" first={self._first}@{self.first_layers}" if self.first_layers else "")
                + (f" off={self.why_off}" if self.why_off else "")
                + (f" big_window=stream-all(T>={cpu_max_rows()}, no CPU part, Basalt stream_all_min)" if getattr(self, "_big", False)
                   else "")
                + " (a stream-all window streams the live cold rows worth their uplink bytes; the rest stay in host RAM and "
                  "their routed lookups run on the CPU engine while the cards work: dropped = rows not streamed, unrouted = "
                  "dropped rows no lookup touched, misses = dropped rows routed with >= "
                  f"{HEAVY_ROWS} rows (heat said cold), plan_cpu_ms = the choice's expected CPU ms, cpu_ms = measured; budget_ms = the "
                  f"cards' own ms per window, cards_rows = the cold rows they take within it (3080 rings first, then the host's "
                  f"room); tier order: a row goes to the CPU only while the uplink time of the streamed rows exceeds the budget "
                  f"or more rows are kept than the cards take; - = the old rule; card_capped = layers whose CPU part stopped at the "
                  f"cards' measured window time, card_cap_ms = the round's sum of those caps; miss_held = experts not dropped for the next "
                  f"{self.miss_hold_rounds} rounds after a miss; rescued = dropped rows the router then routed past the select's bound kappa x "
                  f"t_s, streamed on the host card instead, rescued_cpu_ms = the CPU ms they would have cost))")
        try:
            self.emit(line)
        except Exception:  # noqa: BLE001
            pass
        return line


# ---------------------------------------------------------------------------------------------------------------------
# the device side: one async read after the router, one compact upload of the CPU part
# ---------------------------------------------------------------------------------------------------------------------
class ResidualIO:
    """Off-thread copies for the dropped rows' CPU part: ``begin`` queues slots + weights + the window's rows device->host on a
    side stream behind the router (the compute stream keeps its queue), ``finish`` waits for that copy only; ``upload`` puts the
    compact CPU part on the card and scatters it into a [T, H] fp32 tensor the compute stream waits for."""

    def __init__(self) -> None:
        self._stream = None

    def _side(self, device: Any):
        if self._stream is None:
            self._stream = torch.cuda.Stream(device=device)
        return self._stream

    def begin(self, cpu_slots: torch.Tensor, cpu_w: torch.Tensor, h_wire: torch.Tensor) -> Any:
        if not cpu_slots.is_cuda:
            return ("host", cpu_slots.cpu(), cpu_w.cpu(), h_wire.cpu())
        dev = cpu_slots.device
        cur = torch.cuda.current_stream(dev)
        side = self._side(dev)
        ready = torch.cuda.Event()
        ready.record(cur)
        bufs = []
        from flliper.srt.formhp_capture_gate import pinned_empty as _pinned_empty  # formhp-capgate-cover-1103: a cudaHostAlloc beside a recording is capture-unsafe
        from flliper.srt import formhp_pendfree as _pendfree

        # formhp-pendfree-fix-1104 (review SOLL 1): the sources are read on the side stream only by the three copies below -- held until the side
        # stream passed them (event after the copies), not record_stream'd: torch 2.11 parks a record_stream free for the whole pass while the
        # pass pool routes (230bq: 5 passes with drops kept h_wire, 5120 B/row/layer, to the pass end). None = off / capturing: record_stream.
        pend_tk = _pendfree.hold((cpu_slots, cpu_w, h_wire), (side,), rows=0)
        with torch.cuda.stream(side):
            side.wait_event(ready)
            for t in (cpu_slots, cpu_w, h_wire):
                b = _pinned_empty(t.shape, t.dtype, "pfhyb.pinned")
                b.copy_(t, non_blocking=True)
                if pend_tk is None:
                    t.record_stream(side)
                bufs.append(b)
            done = torch.cuda.Event()
            done.record(side)
        _pendfree.release(pend_tk)  # every read of the sources is queued on the side stream
        return ("cuda", bufs[0], bufs[1], bufs[2], done)

    def rows_to_host(self, h_wire: torch.Tensor) -> Tuple[torch.Tensor, Any]:
        """nemochonk-422b-1225 (FORMHP-PFLEVEL): a routed window's rows device -> host on the side stream, behind what computes them; ``(host tensor, event)`` -- the
        worker thread waits for the event, never this one (``h_wire.cpu()`` was a second wait of the host thread in every window beyond PF_SPLIT_H_BYTES)."""
        if not h_wire.is_cuda:
            return h_wire.cpu(), None
        from flliper.srt import formhp_pendfree as _pendfree
        from flliper.srt.formhp_capture_gate import pinned_empty as _pinned_empty

        side = self._side(h_wire.device)
        tk = _pendfree.hold((h_wire,), (side,), rows=0)
        if tk is None:                                          # switched off, or a capture runs: the one blocking read of before
            return h_wire.cpu(), None
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(h_wire.device))
        with torch.cuda.stream(side):
            side.wait_event(ready)
            b = _pinned_empty(h_wire.shape, h_wire.dtype, "pflevel.rows")
            b.copy_(h_wire, non_blocking=True)
            done = torch.cuda.Event()
            done.record(side)
        _pendfree.release(tk)
        return b, done

    @staticmethod
    def finish(handle: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if handle[0] == "host":
            return handle[1], handle[2], handle[3]
        handle[4].synchronize()
        return handle[1], handle[2], handle[3]

    def upload(self, part: torch.Tensor, tok: torch.Tensor, T: int, H: int, device: Any) -> "CompactPartial":
        """The CPU part ([n, H] for the token rows ``tok``) on the card, compact (no [T, H] tensor: +168 MB at a 16k chunk);
        on a card the copies run on the side stream and the compute stream waits for them."""
        part = part.to(torch.float32)
        dev = torch.device(device)
        if dev.type != "cuda":
            return CompactPartial(tok.to(torch.int64).to(dev), part.to(dev), T, H)
        cur = torch.cuda.current_stream(dev)
        side = self._side(dev)
        from flliper.srt import formhp_pendfree as _pendfree

        from flliper.srt import formhp_oom_retry as _oomr
        from flliper.srt.formhp_pin_fallback import pinned as _pinned        # (the driver may register no more: slower then, not the end of the server)

        with torch.cuda.stream(side):
            (p_host, p_behind), (i_host, i_behind) = _pinned(part.contiguous(), "pfhyb.upload"), _pinned(tok.to(torch.int64).contiguous(), "pfhyb.upload")
            # ds41-1227: beside the pass pool like an answer's landing, and like that once more behind an empty_cache when the card refuses it (start 44 ended here); counted and answered by a narrower next piece
            p_dev, i_dev = _oomr.alloc_staged(lambda: (p_host.to(dev, non_blocking=p_behind), i_host.to(dev, non_blocking=i_behind)), p_host.nbytes + i_host.nbytes, "pfhyb-upload", dev)
            ev = torch.cuda.Event()
            ev.record(side)
        cur.wait_event(ev)
        # formhp-pendfree-fix-1104 (review SOLL 1): allocated on the side stream, read on cur until the compact partial is dropped -- held by a
        # ticket that lives as long as the CompactPartial and releases (event on cur) when it goes, the moment record_stream's event would be
        # recorded; record_stream itself is parked by torch 2.11 for the whole pass while the pass pool routes. None = off / capturing.
        pend_tk = _pendfree.hold((p_dev, i_dev), (cur,), rows=0, on_drop=True)
        if pend_tk is None:
            p_dev.record_stream(cur)
            i_dev.record_stream(cur)
        cp = CompactPartial(i_dev, p_dev, T, H)
        cp.pendfree = pend_tk
        return cp


class CompactPartial:
    """A [T, H] fp32 partial that is zero except the rows ``tok`` (``part`` [n, H]): what the window's two adds need."""

    def __init__(self, tok: torch.Tensor, part: torch.Tensor, T: int, H: int):
        self.tok, self.part, self.T, self.H = tok, part, int(T), int(H)
        self.shape = (self.T, self.H)
        self.pendfree: Any = None  # formhp-pendfree-fix-1104: the ticket that releases part / tok on cur when this partial is dropped

    def add_into(self, total: torch.Tensor) -> torch.Tensor:
        total.index_add_(0, self.tok.to(total.device), self.part.to(device=total.device, dtype=total.dtype))
        return total

    def head_added(self, a: torch.Tensor, m: int) -> torch.Tensor:
        """``a`` ([m, H], a fresh tensor) plus this partial's first ``m`` rows."""
        return self.range_added(a, 0, m)

    def range_added(self, a: torch.Tensor, start: int, n: int) -> torch.Tensor:
        """``a`` ([n, H], a fresh tensor) plus this partial's rows ``[start, start + n)`` -- WITHOUT a host read.

        formhp-pfpipe-1027: the old head selection ``bool((tok < m).any())`` + a boolean gather read the card in EVERY wavefront
        hand-off (range A's rows of a window with a PFHYB CPU part, i.e. nearly every stream-all window): the host thread waited
        there until the 5090 had run the window's whole queued MoE (host tier + cold experts behind their H2D) before it could
        launch range A's dense of the next layer -- the card drained once per layer (formb111/112: handoff_ms 313-349 per 8k
        chunk, 5090 waiting ~383 ms). Rows outside the range add an exact 0.0 to a clamped row (x + 0.0 == x; the order of
        zero adds cannot change a sum), so the values are those of the selective add."""
        if int(self.tok.numel()) == 0:
            return a
        idx = self.tok.to(a.device) - int(start)
        ok = (idx >= 0) & (idx < int(n))
        part = self.part.to(device=a.device, dtype=a.dtype)
        part = torch.where(ok.unsqueeze(1), part, torch.zeros((), dtype=part.dtype, device=part.device))
        a.index_add_(0, idx.clamp(0, int(n) - 1), part)
        return a

    def dense(self) -> torch.Tensor:
        out = torch.zeros((self.T, self.H), dtype=torch.float32, device=self.part.device)
        out.index_copy_(0, self.tok, self.part)
        return out


class RescuedPartial:
    """formhp-pfgapfix-1029: a window's hybrid part when some dropped rows were rescued -- the host card's dense fp32 stream of the
    rescued rows (``dense`` [T, H]) plus the CPU's compact part of the rest (``compact``, or None). Added the way the window adds
    its other parts: the dense one first, then the compact one (each into the window's sum, no intermediate rounding)."""

    def __init__(self, dense: torch.Tensor, compact: Optional[CompactPartial]):
        self.dense, self.compact = dense, compact
        self.shape = tuple(dense.shape)

    def add_into(self, total: torch.Tensor) -> torch.Tensor:
        total += self.dense.to(device=total.device, dtype=total.dtype)
        if self.compact is not None:
            self.compact.add_into(total)
        return total

    def head_added(self, a: torch.Tensor, m: int) -> torch.Tensor:
        return self.range_added(a, 0, m)

    def range_added(self, a: torch.Tensor, start: int, n: int) -> torch.Tensor:
        a = a + self.dense[int(start) : int(start) + int(n)].to(device=a.device, dtype=a.dtype)
        return a if self.compact is None else self.compact.range_added(a, start, n)


# ---------------------------------------------------------------------------------------------------------------------
# formhp-prefill3-1027: the CPU part beside the window (one worker thread; the engine is a ctypes call: the GIL is released)
# ---------------------------------------------------------------------------------------------------------------------
_EXEC: Optional[Any] = None


def _pin_cpu_thread() -> None:
    """formhp-pinning-1027: executor initializer = the first line of the worker thread. Off the CPU tier's worker / poller /
    predictor cpus (nothing reserved in this process = nothing changes). nice stays 0: a window waits for this part."""
    try:
        from flliper.srt.layers.moe.formhp_cpu_tier import pin_background_thread

        pin_background_thread("formhp-pfhyb-cpu", nice=0)
    except Exception as exc:  # noqa: BLE001 - placement is an optimisation, never a lost part
        logger.warning("FORMHP-BG-PIN thread=formhp-pfhyb-cpu failed: %s", exc)


def submit_cpu(fn: Callable[[], Any]) -> Any:
    """Run ``fn`` on the hybrid's worker thread (one, created on first use); returns its future."""
    global _EXEC
    if _EXEC is None:
        from concurrent.futures import ThreadPoolExecutor

        _EXEC = ThreadPoolExecutor(max_workers=1, thread_name_prefix="formhp-pfhyb-cpu", initializer=_pin_cpu_thread)
    return _EXEC.submit(fn)


class PendingCpuPart:
    """The CPU part of one window, computing on the worker: :meth:`resolve` (host thread, idempotent) joins it and returns what
    the window adds -- the uploaded compact part, None (no routed dropped lookup), or the stream fall-back's dense partial when
    the worker raised."""

    def __init__(self, fut: Any, done: Callable[[Any, float], Any], failed: Callable[[BaseException], Any]):
        self.fut, self._done, self._failed = fut, done, failed
        self._resolved = False
        #: nemochonk-422b-1223: ``early()`` (set by the window) -> True once what it had to do is done (:meth:`poll`)
        self.early: Optional[Callable[[], bool]] = None
        import time as _time

        self.t_submit = _time.perf_counter()
        self._value: Any = None
        self.wait_ms = 0.0
        #: ds41-1228: what FORMHP-PASS-TALLY is told of this part once it is added to the rows that go on (:meth:`added`); None = it was told when the part was computed
        self.tell: Optional[Callable[[], None]] = None

    def added(self) -> None:
        """The part is in the rows that go on."""
        tell, self.tell = self.tell, None
        if tell is not None:
            tell()

    def poll(self) -> None:
        """Host thread, while it waits for the partner cards: the part of the join that is ready before the CPU part (the rescued experts' streams)."""
        if self.early is None or self._resolved:
            return
        try:
            if self.early():
                self.early = None
        except Exception:  # noqa: BLE001 -- the join does it, as before
            self.early = None

    def resolve(self) -> Any:
        if self._resolved:
            return self._value
        import time as _time

        t0 = _time.perf_counter()
        try:
            res = self.fut.result()
        except BaseException as exc:  # noqa: BLE001 -- the stream fall-back computes the rows (never a lost lookup)
            self.wait_ms = (_time.perf_counter() - t0) * 1000.0
            self._value = self._failed(exc)
            self._resolved = True
            return self._value
        self.wait_ms = (_time.perf_counter() - t0) * 1000.0
        self._value = self._done(res, self.wait_ms)
        self._resolved = True
        return self._value


# ---------------------------------------------------------------------------------------------------------------------
# ds41-1228 (FORMHP-PFHYB-RANGES): the CPU part of a window whose rows come in ranges
# ---------------------------------------------------------------------------------------------------------------------
RANGES_ENV = "FLLIPER_FORMHP_PFHYB_RANGES"


def ranges_on() -> bool:
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_PFHYB_RANGES.get())


class LightByRange:
    """A job a range instead of one a window: ``jobs`` = ``[(the early range's part or None, first row, rows, PendingCpuPart)]`` in the order of the rows, the last range's behind the early ones.

    WHY. A wavefront hands its first range the rows of layer ``l`` while the partners still compute the second one's, and that range goes on with layer ``l + 1``. The CPU's part was one job over the whole window: it
    could begin when the LAST range was through its router and had to be over before the FIRST one got its rows. On the 422B (nacht74, passes of 6 118 rows in 2 048 and 4 070) it was over 14 to 24 ms behind the last
    range's router, up to 42, the experts it turned out to need after all came 5 to 10 ms behind that -- and the 5090 had its own experts and the streamed ones done after 15.

    WHAT. Range ``r``'s job begins behind range ``r``'s router and covers its rows alone. :meth:`of` is what a hand-off waits for; the window's end joins all of them (:meth:`resolve`, :meth:`add_into`). A range's
    rows are whole when it gets them: its job covers every expert the window left out, and FORMHP-PASS-TALLY hears of it when it is added to the rows that go on, not when it was computed -- a range that went on
    without it shows as lookups nobody computed."""

    def __init__(self, jobs: Sequence[Tuple[Any, int, int, PendingCpuPart]]):
        self.jobs = list(jobs)

    @property
    def early(self) -> Optional[Callable[[], bool]]:
        return next((p.early for _r, _s, _n, p in self.jobs if p.early is not None), None)

    @property
    def wait_ms(self) -> float:
        return sum(p.wait_ms for _r, _s, _n, p in self.jobs)

    @property
    def _resolved(self) -> bool:
        return any(p._resolved for _r, _s, _n, p in self.jobs)

    def poll(self) -> None:
        for _r, _s, _n, p in self.jobs:
            p.poll()

    def of(self, part: Any) -> PendingCpuPart:
        """The job of the early range ``part``: its rows count from the range's first."""
        return next(p for r, _s, _n, p in self.jobs if r is part)

    def resolve(self) -> "LightByRange":
        for _r, _s, _n, p in self.jobs:
            p.resolve()
        return self

    def add_into(self, total: torch.Tensor) -> torch.Tensor:
        """Every range's part into the window's sums; the tally hears of the ones whose rows go on from here (a range that has been handed its rows went on with what was in them then)."""
        for r, s, n, p in self.jobs:
            v, rows = p.resolve(), total[s:s + n]
            if v is not None:
                if hasattr(v, "add_into"):
                    v.add_into(rows)
                else:                                                          # (the fall-back's dense partial)
                    rows += v.to(device=rows.device, dtype=rows.dtype)
            if r is None or not r.handed:
                p.added()
        return total
