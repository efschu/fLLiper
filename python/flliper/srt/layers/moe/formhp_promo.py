# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k46): Basalt's expert-tier PROMOTION RULE for the buffer-swap exchange's
3080 -> 5090 direction, the per-round counters it reads, the measured launch budget and the ROUND RECORDER for the replay simulation.

Why. Production 105d88e0f8 (boot 21.12., FORMHP-BUFSWAP): the 5090 served 62.3 % of the decode expert lookups (FORMHP-RESIDENCY
hit_cum) while the window's own top-K would have served 82.5 % with the same 171.5 slots a layer; the exchange made 672 exchanges in 85 min
(0.02-0.24 a second after the first ten minutes) because its gain gate closed nearly everything (xchg_gate_closed 2 440 661 + gate_below
1 272 492 against gate_passed 1 206) and its usage remembered ~770 rounds (~14 000 tokens). Basalt v0.10.0 on the same model and form
(engine.log 20.12., 202 copies a layer) served 95 % of a conversation's lookups from the card with 15 737 promotions in 87 s:
its rule reacts within a few hundred tokens.

THE RULE (Basalt, per layer, for an expert on a 3080 against the 5090's experts of the same layer):
  * ``uses``  -- lookups the expert was served OFF the 5090 (counted per decode round), halved every ``use_half_rows`` decode rows (128);
    the expert is ADMITTED when uses >= ``admit_uses`` (2).
  * ``looks`` -- every lookup of the expert (hits too), capped at ``look_cap`` (15), halved every ``look_half_rows`` decode rows (256).
  * an admitted expert is PROMOTED when its looks are at least ``margin`` (2) above the VICTIM's: the 5090 expert of the layer with the fewest
    looks, the one looked up longest ago among equals (``stamp``).
Only this direction is decided here; every other pair (3080 <-> V100, the CPU) keeps the exchange's old gate (main).

THE BUDGET (main): the promotions a scan may launch = ``share`` of the tuner's
MEASURED round time over the MEASURED scheduler-thread cost of one launch (the exchange's own launches, an EWMA); at least one, so the rule is
never parked; until a launch was measured: one a scan. ``share`` is the named setting (FLLIPER_FORMHP_PROMO_SHARE, 0.25).

THE RECORDER: one record per decode drain -- the round, the wall clock, the decode rows, the lookups the 5090 served and all lookups, and the
nonzero (layer x E + expert, count) pairs -- into two alternating files of at most ``FLLIPER_FORMHP_PROMO_TRACE_MIB`` each, buffered (one write per
~256 KiB). :func:`read_trace` reads them back for the replay simulation (:func:`simulate`).

Fremdprojekte: Basalt v0.10.0 (MIT): include/basalt/core/tier_policy.hpp (kUseHalfLife 128, kLookCap 15, count_use, crosses), include/basalt/
core/expert_tier.hpp (admit_uses, admit_margin, victim_half_life), src/core/expert_tier_lookup.cpp:114-123 (begin_token: the halvings) and
:833-853 (promote: admission, the margin over the victim, oldest_slot), src/models/mistral5/model.cpp:41-45 (kAdmitUses 2, kClaimsPerRow 128,
kVictimHalfLife 256, kAdmitMargin 2). Taken: the rule and its constants. Not taken: Basalt's copies-as-cache (an expert's home stays in RAM; here
every expert has exactly one home, so a promotion is an exchange with the victim).
"""

from __future__ import annotations

import array
import ctypes
import threading
import logging
import math
import os
import struct
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from flliper.srt import formhp_swallowed as _swallowed
from flliper.srt.formhp_placement import TIER_CPU

logger = logging.getLogger(__name__)

MARK = "FORMHP-PROMO"
ENV_ON = "FLLIPER_FORMHP_PROMO"
TRACE_ENV = "FLLIPER_FORMHP_PROMO_TRACE"
TRACE_DIR_ENV = "FLLIPER_FORMHP_PROMO_TRACE_DIR"
TRACE_MIB_ENV = "FLLIPER_FORMHP_PROMO_TRACE_MIB"
TRACE_MAGIC = b"FHPROMO1"
_REC = struct.Struct("<IdfIQQ")     # round, unix time, decode rows, n pairs, host lookups, all lookups
_HDR = struct.Struct("<8sIIId")     # magic, L, E, top_k, unix time


def _env_on(name: str, default: bool = True) -> bool:
    v = os.environ.get(name)
    if v is None or str(v).strip() == "":
        return default
    return str(v).strip().lower() not in ("0", "false", "off", "no")


def _env_num(name: str, default: float) -> float:
    try:
        v = os.environ.get(name, "")
        return float(v) if str(v).strip() else float(default)
    except ValueError:
        return float(default)


def on() -> bool:
    """``FLLIPER_FORMHP_PROMO`` (default ON): the 3080 -> 5090 direction of the exchange decides by Basalt's rule; 0 = the old gate there too."""
    return _env_on(ENV_ON, True)


@dataclass
class Settings:
    admit_uses: float = 2.0
    margin: float = 2.0
    look_half_rows: float = 256.0
    use_half_rows: float = 128.0
    look_cap: float = 15.0
    share: float = 0.25
    #: nemochonk-1221 (k46i): Basalt's counting -- ONCE per expert and window (the
    #: window's ids deduplicated before the lookup, src/models/mistral5/experts.cpp:290-303), the admission an EVENT that resets the uses
    #: (include/basalt/core/tier_policy.hpp:20-24 count_use; expert_tier_lookup.cpp:165 / :836 ``lk.again``), integer halving once a crossing
    #: (expert_tier_lookup.cpp:115-119, uint16 ``>>= 1``). False = the k46 port (every lookup of every row counted, admission a level ``uses >=
    #: admit_uses``, fractional halving per period crossed): FLLIPER_FORMHP_PROMO_FAITHFUL=0, for the replay comparison
    faithful: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(admit_uses=_env_num("FLLIPER_FORMHP_PROMO_ADMIT_USES", 2.0), margin=_env_num("FLLIPER_FORMHP_PROMO_MARGIN", 2.0),
                   look_half_rows=_env_num("FLLIPER_FORMHP_PROMO_LOOK_HALF_ROWS", 256.0),
                   use_half_rows=_env_num("FLLIPER_FORMHP_PROMO_USE_HALF_ROWS", 128.0), look_cap=_env_num("FLLIPER_FORMHP_PROMO_LOOK_CAP", 15.0),
                   share=_env_num("FLLIPER_FORMHP_PROMO_SHARE", 0.25), faithful=_env_on("FLLIPER_FORMHP_PROMO_FAITHFUL", True))


def _crossings(before: float, n: float, period: float) -> int:
    """Basalt ``crosses``: how many multiples of ``period`` the rows from ``before`` to ``before + n`` pass (0 for a period <= 0)."""
    if period <= 0.0 or n <= 0.0:
        return 0
    return int(math.floor((before + n) / period) - math.floor(before / period))


#: the CPU tier's code (formhp_placement)
TIER_CPU = 3
#: nemochonk-422b-1223 (Counters.seed_from_prompt): Basalt's kSeedTokens / kSeedKeep; experts in host RAM a layer
SEED_TOKENS = 64.0
SEED_KEEP = 0.3
SEED_TOP = 12
#: nemochonk-1223: the scans a prompt-hot expert off the 5090 stays a candidate for without a decode count of its own (:func:`_take_prompt`)
SEED_SCANS = 256.0


def note_prompt(ex: Any, layer: int, row: np.ndarray) -> None:
    """One prefill window's routed lookups of one layer, summed until the answer's first drain takes them (:func:`feed`)."""
    if int(layer) == 0:
        AfterPrompt.prompt(ex, float(np.sum(row)))
    if not _env_on("FLLIPER_FORMHP_PROMO_PROMPT_SEED", True):
        return
    h = ex.__dict__.get("_prompt_hist")
    if h is None:
        h = ex.__dict__["_prompt_hist"] = np.zeros((int(ex.L), int(ex.E)), np.float64)
    r = np.asarray(row, np.float64).reshape(-1)[: h.shape[1]]
    h[int(layer), : r.size] += r


def note_prompt_state(ex: Any, reading: bool, sessions: int) -> None:
    """nemochonk-1223: the scheduler's facts of this iteration -- is a prompt half read (``chunked_req``), how many sessions run (the one whose prompt just
    ended included). While a prompt is half read its routing waits: beside other sessions decode rounds, and their scans, run between two chunks."""
    ex.__dict__["_prompt_state"] = (bool(reading), int(sessions))


def _take_prompt(ex: Any, c: "Counters") -> None:
    """The routing of the prompts read since the last take into the rule's counters: by the first scan behind the last chunk, or the first drain.

    nemochonk-1223, for the 95B (all experts on cards, 5090 against 3080), three things beyond Basalt's seed_usage_from_prompt, which runs at the prompt's
    end and only when no other session decodes:
      * a short follow-up does not wipe a long conversation's looks: its rows age them as decode rows do (half a ``look_half_rows``), SEED_KEEP is the
        floor a long prompt reaches; beside other sessions theirs are not aged at all, the prompt's come on top
      * ADMISSION: the rule only moves an expert that was used twice off the 5090 in decode drains, and those come at the end of a RUN (c13: every 70-220
        rounds of one answer). A prompt-hot expert is a candidate at once; Basalt's Mistral tier counts prompt windows as uses too (experts.cpp learn)
      * half a prompt is no topic: :func:`note_prompt_state`"""
    if ex.__dict__.get("_promo_rule") == "start" and _rule_name() != "start":     # StartHeat is over: what was learnt before it is not the next arm's
        ex.__dict__.pop("_promo_est", None)
        for a in (c.looks, c.uses, c.admitted_now):
            a[:] = 0.0
        ex.__dict__["_promo_rule"] = "-"
    h = ex.__dict__.get("_prompt_hist")
    reading, sessions = ex.__dict__.get("_prompt_state", (False, 1))
    if h is None or reading:
        return
    del ex.__dict__["_prompt_hist"]
    tokens = float(h.sum(axis=1).max()) / float(c.top_k)
    estimate_of(ex, c).prompt(h, tokens, sessions)
    tiers = np.asarray(ex.tables.tier_of)
    # (where experts LIVE in host RAM -- the 422B -- the looks are seeded as Basalt does it: what the prompt used in RAM is what the exchange brings up, and nobody measured the rest there. A model whose
    # experts all have a card, a few of them on the CPU just now because a prompt borrowed their rows, keeps the seed it was measured with)
    from flliper.srt.formhp_chunk_fit import saturating_model

    on_cards = not (saturating_model() and bool((tiers == TIER_CPU).any()))
    keep = SEED_KEEP if not on_cards else 1.0 if sessions > 1 else max(SEED_KEEP, 0.5 ** (tokens / max(1.0, float(c.s.look_half_rows))))
    n = c.seed_from_prompt(h, tokens, tiers, keep=keep, scans=SEED_SCANS if on_cards else 0.0)
    if not on_cards:                                            # nemochonk-422b-1225: the ranks of the exchange with the RAM read the prompt, too, and the replay needs what it says about its answer
        r = ex.__dict__.get("_ram_recent")
        if r is not None:
            r.seed(h, tokens)
        rec = _RECORDERS.get(id(ex))
        if rec is not None and tokens > 0.0:                    # (rows < 0 = a prompt of that many tokens)
            rec.add(c.round, -tokens, np.rint(np.minimum(h / tokens, 1.0) * 255.0), 0.0, 0.0)
    if c.__dict__.get("seeds", 0) in (1, 2, 4, 8) or c.__dict__.get("seeds", 0) % 64 == 0:
        logger.info("%s PROMPT-SEED n=%d tokens=%.0f sessions=%d ram_experts=%d off5090_admitted=%d (the prompt's routing seeds the exchange's looks: old x "
                    "%.2f, the prompt as %g rows, at most %d experts in RAM a layer; FLLIPER_FORMHP_PROMO_PROMPT_SEED=0 = off)", MARK, c.seeds, tokens,
                    sessions, n, c.seed_admitted, keep, min(tokens, SEED_TOKENS), SEED_TOP)


#: nemochonk-1223: how the exchange ranks the experts of a layer -- ``estimate`` (:class:`Estimate`, the default) or ``looks`` (Basalt's tier rule on
#: :class:`Counters`, as before). A run-time switch; only the one in force counts. A third value, ``start``, is for measurements only (:class:`StartHeat`): back to the
#: placement and the knowledge of a fresh boot. ``share`` (:class:`ByShare`) = the rank of the exchange with the RAM, for a model whose experts live there as well
RULE_ENV = "FLLIPER_FORMHP_PROMO_RULE"


def _rule_name() -> str:
    return str(os.environ.get(RULE_ENV, "") or "estimate").strip().lower()


class Estimate:
    """One estimate of what the next rows route, from everything known: the decode since the boot, the prompt just read, the answer so far.

        est = 64 x (S + LONG x p_long) / (n + LONG)            lookups of the expert in 64 rows
        S, n    the decode's lookups and its rows, both halved every ``HALF`` rows
        prompt  counts as at most SEED_TOKENS rows; what S held before is aged by the prompt's own rows, at least SEED_KEEP of it stays (Basalt's two constants)
        p_long  lookups a row over all decode rows since the boot, the last boot's as PRIOR_ROWS more at most, never more than it decoded

    An expert off the 5090 goes up when its estimate is MARGIN above the lowest one there.

    WHY. The counters before it knew one topic at a time: looks of the
    last ~256 rows, nothing of the traffic before. An answer pulled the 5090 over to its own experts, and the next topic began BELOW a placement nobody had touched.
    Replayed on eight real answers of eight topics (c13; an exchange takes a layer six rounds, read off the server's switches), the 5090's share of the lookups in rounds
    0-50 / 50-100 / 100-200 / 200-end, then the first 50 rounds of a follow-up, then the exchanges:
        no exchange                    .577 .577 .577 .577   .577        0
        looks, every round seen        .492 .624 .732 .825   .795   14 774
        looks + prompt seed            .499 .623 .735 .831   .799   14 980
        this, every round seen         .600 .711 .778 .820   .807    8 373
    What a placement could serve that stood at once: the long heat .577, the last answer's own .406, the prompt's .671, prompt and long heat 1:1 .712, the answer's .883."""

    HALF, LONG, MARGIN, PRIOR_ROWS = 256.0, 256.0, 1.0, 4096.0
    #: qwen-uebertrag-1223 (q4): the margin of the pairs BELOW the 5090 (3080 <- V100, V100a <- V100b). A lookup saves four times as much there (measured slopes of the Qwen, 19.12.:
    #: 0.29 / 0.55 / 1.63 / 3.19 us an expert on the 5090 / 3080 / V100a / V100b). Replayed on five cards with made-up topics (48 x 512, arbeit/tor_sim.py), the V100s' share of the
    #: lookups after 400 rounds and the exchanges: 1.0 -> .033, 4 483; 0.5 -> .024, 6 350; 0.25 -> .022, 14 373; the thresholds before any gate .023, 8 862
    LOW_MARGIN = 0.5
    s = None                                     # what :func:`pick` and the scan read of the rule: set below, the same for every estimate

    def __init__(self, L: int, E: int, top_k: int, prior: Optional[np.ndarray] = None):
        self.L, self.E, self.top_k = int(L), int(E), max(1, int(top_k))
        self.S, self.n = np.zeros((self.L, self.E), np.float64), 0.0
        self.total, self.rows = np.zeros((self.L, self.E), np.float64), 0.0
        if prior is not None and np.shape(prior) == (self.L, self.E):
            t = np.asarray(prior, np.float64).sum(axis=1, keepdims=True)
            if (t > 0).all():
                self.rows = min(self.PRIOR_ROWS, float(t.min()) / self.top_k)     # a boot that decoded a hundred rows says as much as a hundred rows
                self.total += np.asarray(prior, np.float64) / t * (self.rows * self.top_k)
        self.stamp, self.admitted_now = np.zeros((self.L, self.E), np.int64), np.ones((self.L, self.E), np.float64)     # no admission: the long heat is the caution
        self._looks: Optional[np.ndarray] = None

    @property
    def looks(self) -> np.ndarray:
        if self._looks is None:
            w = self.LONG if self.rows > 0.0 else 0.0
            self._looks = (self.S + self.total * (w / max(self.rows, 1.0))) * (64.0 / max(self.n + w, 1.0))
        return self._looks

    def observe(self, R: np.ndarray, rows: float, windows: int = 1) -> None:
        """One decode drain of ``rows`` rows. A drain of many rounds is spread over them: what its first rows would have lost to the halving since, it loses."""
        if rows <= 0.0:
            return
        f = 0.5 ** (rows / self.HALF)
        eff = rows if windows <= 1 else self.HALF / math.log(2.0) * (1.0 - f)
        Lr, n = R.shape
        self.S *= f
        self.S[:Lr, :n] += R if eff == rows else np.asarray(R, np.float64) * (eff / rows)
        self.n = self.n * f + eff
        self.total[:Lr, :n] += R
        self.rows += rows
        self._looks = None

    def prompt(self, hist: np.ndarray, tokens: float, sessions: int) -> None:
        """The routing of the prompt just read, ``tokens`` rows of it. Beside other sessions nothing of theirs is aged."""
        if tokens <= 0.0:
            return
        keep, w = (1.0 if sessions > 1 else max(SEED_KEEP, 0.5 ** (tokens / self.HALF))), min(SEED_TOKENS, tokens)
        self.S = self.S * keep + np.asarray(hist, np.float64)[: self.L, : self.E] * (w / tokens)
        self.n = self.n * keep + w
        self._looks = None

    def consume_admitted(self) -> int:
        return 0


Estimate.s = Settings(admit_uses=0.0, margin=Estimate.MARGIN, faithful=True)


#: nemochonk-1223: what an exchange costs the cards and in how many rows it has to earn that (:func:`margin_of`)
PRICE_ENV = "FLLIPER_FORMHP_PROMO_PRICE_MS"
PRICE_MS, PRICE_ROWS, PRICE_SAVING_US, PRICE_MARGIN_MAX, PRICE_MEMO_S = 0.1, 2048.0, 0.65, 8.0, 5.0


def margin_of(saving_us: Optional[float]) -> float:
    """The lead, in lookups in 64 rows, an expert needs over the 5090's lowest one to be worth its exchange: price / (saving a lookup x :data:`PRICE_ROWS` rows).

    WHY: the first 50 rounds after a prompt must not be slower than with the old ranking (23.12.). Any lead of one lookup sent an exchange off, and two copies of
    3.3 MB crossed the switch beside a decode round for it. Device b5e6766289, one session, the same prompts: 99 exchanges behind a follow-up instead of 23, rounds 1-50 slower by 0.19 ms in 9
    of 9 pairs; with every round heard (HEAT_RING=1) 430-1160 an answer, the 5090's share .70 instead of .42 -- and the round 7.75 ms instead of 7.50. An exchange cost the round about 0.1 ms, a
    lookup served by the 5090 instead of a 3080 saves 0.65 us (FORMHP-TIER-COST).
    Replayed over 22 answers of that boot, round by round, with those two prices (margin: exchanges an answer, ms a round against no exchange -- one session | eight):
        1.0: 541, +0.03 | 408, -1.11      3.2: 250, -0.10 | 300, -1.14      5.0: 147, -0.12 | 178, -1.04      8.0: 72, -0.11 | 80, -0.72
    At twice the price 5.0 stays the best but one for either; the first 50 rounds of one session go from +0.07 to -0.13. ``FLLIPER_FORMHP_PROMO_PRICE_MS`` (default 0.1; at run time) 0 = the
    margin of before."""
    try:
        p = float(os.environ.get(PRICE_ENV, "") or PRICE_MS)
    except ValueError:
        p = PRICE_MS
    if p <= 0.0:
        return Estimate.MARGIN
    s = float(saving_us) if saving_us is not None and saving_us > 0.0 else PRICE_SAVING_US
    return min(PRICE_MARGIN_MAX, max(Estimate.MARGIN, 64.0e3 * p / (s * PRICE_ROWS)))


def _saving_us() -> Optional[float]:
    """What a lookup saves on the 5090 against a 3080, by the two cards' measured costs an expert (formhp_tier_cost); None = not measured.

    KNOWN TO BE WRONG WHERE THE 5090 IS THE SLOWEST CARD OF A LAYER (the 95B). The 3080's cost is fitted to the round trip as the 5090 sees it. There the answer lies ready in 97 of 100 layers when the 5090 looks: what is
    measured is the 5090's own time a layer, 124 us with one session, 121 of them its own experts. The figure drifts with it, 2.4 to 5.1 us an expert in one day, the margin of :func:`margin_of` from 2.6 down to 1.1, while the
    3080s' own clock (``compute_layer_us`` in FORMHP-PEERGRAPH) stayed at 36 us a layer with one session and 155 with eight: 5.1 us an expert. The 5090's cost is an old start's (``kept``); by its self-test it is 2.1 us.
    And with the 5090 the slowest a lookup moved up to it saves nothing: the round takes 0.29 ms more for every ten points of the lookups. To be changed once FLLIPER_FORMHP_PROMO_PRICE_MS has been measured there."""
    from flliper.srt import formhp_tier_cost as _tc

    rec = _tc.active()
    if rec is None:
        return None
    fast, slow = rec.measured_slope("host")[0], rec.measured_slope("peer")[0]
    return float(slow) - float(fast) if fast is not None and slow is not None and slow > fast else None


def _price(ex: Any, e: "Estimate") -> None:
    """The estimate's margin by the price of an exchange, asked again every :data:`PRICE_MEMO_S` or when the switch moved -- where the 5090 trades with 3080s alone. A V100 in the chain (its
    records cross the host's RAM, its lookups cost several times a 3080's) keeps the margin it had: that price is not measured."""
    now, key = time.monotonic(), os.environ.get(PRICE_ENV, "")
    memo = e.__dict__.get("_priced")                          # (the estimate's own: one that begins anew is priced at once)
    if memo is not None and memo[1] == key and now - memo[0] < PRICE_MEMO_S:
        return
    try:
        saving = _saving_us()
    except Exception as exc:  # noqa: BLE001 -- counted and named: the price goes by the saving of 23.12.
        saving = None
        _swallowed.note("promo_price", exc, "the exchange's margin goes by the saving measured on 23.12.")
    m = margin_of(saving) if int(np.max(ex.tables.tier_of)) <= 2 else Estimate.MARGIN
    e._priced = (now, key)
    if abs(m - e.s.margin) > 0.25:
        logger.info("%s PRICE margin=%.1f (was %.1f) lookups in 64 rows: an exchange costs %s ms (%s) and earns %s us a lookup within %g rows", MARK, m, e.s.margin,
                    key or f"{PRICE_MS:g}", PRICE_ENV, "%.2f" % saving if saving is not None else f"{PRICE_SAVING_US:g} (not measured here)", PRICE_ROWS)
        e.s = Settings(admit_uses=0.0, margin=m, faithful=True)


def estimate_of(ex: Any, c: "Counters") -> Estimate:
    """The executor's estimate beside its counters (made with them; ``_heat_prior`` = the last boot's decode lookups, when the boot had them)."""
    e = ex.__dict__.get("_promo_est")
    if e is None:
        e = ex.__dict__["_promo_est"] = Estimate(c.L, c.E, c.top_k, ex.__dict__.get("_heat_prior"))
    return e


class StartHeat:
    """``RULE=start``, for measurements: the last boot's decode lookups alone, which a boot places by (``FLLIPER_FORMHP_HEAT_PRIOR``). While an answer runs the exchange
    carries every layer back to that placement; with the next rule the estimate and Basalt's counters begin as after a boot (:func:`_take_prompt`). So every arm of a
    comparison in one boot begins alike, and "no exchange" is held at the start placement, not at what the arm before it left."""

    s = Settings(admit_uses=0.0, margin=0.02, faithful=True)

    def __init__(self, e: "Estimate", prior: np.ndarray):
        p = np.asarray(prior, np.float64)
        self.looks = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-300) * (64.0 * e.top_k)
        self.stamp, self.admitted_now = np.zeros((e.L, e.E), np.int64), np.ones((e.L, e.E), np.float64)

    def consume_admitted(self) -> int:
        return 0


class ByShare:
    """``RULE=share``: the 5090 and the 3080s change places by the rank every other pair of cards and the RAM go by (formhp_ram_rule.Recent, the share of the last rounds an expert was used in), with its margin.

    WHY. A layer's order is one order. By Basalt's counters the 5090 saw another one than the rest: an expert had to be used twice off the 5090 to be looked at, was looked at once for it, and had to lead by two looks
    of at most fifteen, which are halved every 256 rows. On DeepSeek-V4.1, replayed, a third of the pairs that lay the wrong way round between the 5090 and the 3080s lay so because of that alone, nearly half in an
    answer's first sixty rounds."""

    LOW_MARGIN = None                            # (the partners' pairs, too: the rank's own margin)
    #: what the long heat adds between experts of one share (``looks`` count whole numbers, a share is one at the most)
    TIE = 1e-3

    def __init__(self, L: int, E: int):
        self.stamp, self.admitted_now = np.zeros((L, E), np.int64), np.ones((L, E), np.float64)
        self.looks, self.s = np.zeros((L, E), np.float64), Settings(admit_uses=0.0, margin=1.0, faithful=True)

    def now(self, score: np.ndarray, margin: float) -> "ByShare":
        self.looks = score
        if self.s.margin != margin:
            self.s = Settings(admit_uses=0.0, margin=margin, faithful=True)
        return self

    def consume_admitted(self) -> int:
        return 0


def _say_share(ex: Any, T: np.ndarray) -> None:
    """A start asks for ``share`` and nobody keeps that rank up here: said once, with the reason. The scan goes by the counters then (:func:`_by_share`), which is not what the start asked for, and not the default either."""
    from flliper.srt.formhp_chunk_fit import saturating_model
    from flliper.srt.layers.moe import formhp_ram_rule as rr

    r = rr.of(ex)
    kept = r is not None and r.rows > 0.0
    if kept or ex.__dict__.get("_promo_share_off"):
        if kept and ex.__dict__.pop("_promo_share_off", None):
            logger.info("%s RULE share is in force from here on", MARK)
        return
    ex.__dict__["_promo_share_off"] = why = "its plan profile does not say that its experts live in the host's RAM (pass_saturates)" if not saturating_model() else "no expert of it lies in the host's RAM"
    logger.warning("%s RULE share is NOT IN FORCE: nobody keeps the rank of the exchange with the RAM for this model, %s -- the 5090 goes by Basalt's counters (looks) instead; %s=estimate = the default", MARK, why, RULE_ENV)


def _by_share(ex: Any, c: "Counters") -> Any:
    from flliper.srt.layers.moe import formhp_ram_rule as rr

    r = rr.of(ex)
    if r is None or r.rows <= 0.0 or r.short.shape != c.looks.shape:
        return c                                 # (nobody has decoded yet)
    x = ex.__dict__.get("_promo_share")
    if x is None:
        x = ex.__dict__["_promo_share"] = ByShare(*c.looks.shape)
    return x.now(r.score(), rr.margin())


def rule_of(ex: Any, c: "Counters") -> Any:
    """What the scan ranks by now (:data:`RULE_ENV`)."""
    how = _rule_name()
    if how == "share":
        if ex.__dict__.get("_promo_rule") != how:
            ex.__dict__["_promo_rule"] = how
            logger.info("%s RULE share: the 5090 goes by the rank of the exchange with the RAM, as every other card (%s=looks = Basalt's counters)", MARK, RULE_ENV)
        return _by_share(ex, c)
    e = c if how == "looks" else estimate_of(ex, c)
    prior = ex.__dict__.get("_heat_prior")
    if how == "start" and prior is not None:
        st = ex.__dict__.get("_promo_start")
        if st is None:
            st = ex.__dict__["_promo_start"] = StartHeat(e, prior)
        if ex.__dict__.get("_promo_rule") != how:
            ex.__dict__["_promo_rule"] = how
            logger.info("%s RULE start: back to the placement by the last boot's decode heat, the counters begin anew with the next rule (a measurement's switch)", MARK)
        return st
    if e is not c:
        _price(ex, e)
    if ex.__dict__.get("_promo_rule") != how:
        ex.__dict__["_promo_rule"] = how
        logger.info("%s RULE %s%s", MARK, how, "" if e is c else (": up when the estimate is %g lookups in 64 rows above the 5090's lowest; the decode so far halves every %g rows, %g "
                    "rows of the long heat (%s) stand beside it, a prompt counts as %g; %s=looks = Basalt's counters as before" % (
                        e.s.margin, e.HALF, e.LONG, "since the boot and the last boot's decode" if ex.__dict__.get("_heat_prior") is not None else "since the boot", SEED_TOKENS, RULE_ENV)))
    return e


#: nemochonk-1223: the marks of
#: :class:`AfterPrompt`; a pause between two rounds longer than this ends the measure (the answer is over: idle rounds are no decode)
def exchange_books(ex: Any) -> Optional[Dict[str, float]]:
    """What the exchange has done since the boot, for :class:`AfterPrompt`: ms of the thread that launches the rounds, moves, those onto the 5090, those that took one back where he had just come from, loads that found no
    place (in the ring, on the board, for a row no process registered). None = this executor has none."""
    sc, bx = (sys.modules.get(f"flliper.srt.layers.moe.{m}") for m in ("formhp_swap_cascade", "formhp_bufswap_exec"))
    d = getattr(sc, "_INSTALLED", None)
    if d is None or bx is None or getattr(d, "executor", None) is not ex or getattr(d, "_bufswap", None) is None:
        return None
    st, to = bx.STATS, getattr(d, "dir_totals", None) or {}
    return {"thread": float(getattr(d, "thread_ms", 0.0)) + float(st.get("after_launch_ms_sum", 0.0)), "moves": float(sum(to.values())), "up": float(sum(v for k, v in to.items() if k.endswith(">host"))),
            "back": float(getattr(ex, "movebacks", 0) or 0), "gb": float(d._bufswap.expert_bytes()) / 1e9, "waits": float(sum(st.get(k, 0) for k in ("ring_waits", "lease_miss", "board_full", "station_waits", "ram_far_waits")))}


AFTER_ROUNDS = (50, 100, 200)
AFTER_IDLE_S = 1.0


class AfterPrompt:
    """An instrument, one log line a prompt: which share of the routed lookups the 5090 served, and how long a round took, in rounds 1-50, 51-100 and
    101-200 behind it. It reads the card's cumulative counters in the host mirror and takes nothing: the rule hears of the decode exactly when it did before
    (with the host rounds ahead only after the answer, so nothing else can say how the first rounds went). The share is judged by the tables at the end of
    each stretch. ``prefill=`` counts the passes of other requests inside a stretch: its time is not the decode's alone then. ``xchg_ms`` = what the exchange took of the
    launching thread, a round (it was 45 of 100 ms once, and the 5090 stood for it); ``moves`` a round, ``back`` of them, ``to_5090`` in GB/s, ``waits`` = loads that found no place."""

    def __init__(self) -> None:
        self.lookups = 0.0
        self.n = -1                            # -1: the prompt is being read / its first decode round has not come
        self.out: List[str] = []

    @staticmethod
    def prompt(ex: Any, lookups: float) -> None:
        a = ex.__dict__.get("_after")
        if a is None or a.n >= 0:              # a new prompt ends the measure of the last one
            if a is not None:
                a.say(ex)
            a = ex.__dict__["_after"] = AfterPrompt()
        a.lookups += lookups

    def round(self, ex: Any, stats: Any) -> None:
        """One decode round went out (formhp_graph_window). Never raises: a failed read ends this prompt's measure."""
        try:
            now = time.perf_counter()
            if self.n < 0:
                reading, self.sessions = ex.__dict__.get("_prompt_state", (False, 1))
                if not reading:
                    self.n, self.t, self.last, self.seen, self.pf = 0, now, now, stats.heat_peek(), int(getattr(ex, "prefill_windows", 0))
                    self.did = exchange_books(ex)
                    if self.seen is None:
                        ex.__dict__.pop("_after", None)
                return
            if now - self.last > AFTER_IDLE_S:
                self.say(ex)
                return
            self.last = now
            self.n += 1
            if self.n != AFTER_ROUNDS[len(self.out)]:
                return
            heat, pf = stats.heat_peek(), int(getattr(ex, "prefill_windows", 0))
            d = (heat - self.seen).astype(np.float64)            # (uint32: exact across a wrap)
            T = np.asarray(ex.tables.tier_of)[: d.shape[0], : d.shape[1]]
            first = AFTER_ROUNDS[len(self.out) - 1] if self.out else 0
            tot = float(d.sum())
            self.out.append("rounds %d-%d share=%.3f ms=%.2f prefill=%d" % (first + 1, self.n, float(d[T == 0].sum()) / tot if tot > 0 else 0.0,
                                                                            (now - self.t) * 1e3 / (self.n - first), (pf - self.pf) // max(1, int(ex.L))) + self.exchange(ex, now, self.n - first))
            self.t, self.seen, self.pf = now, heat, pf
            if len(self.out) == len(AFTER_ROUNDS):
                self.say(ex)
        except Exception as exc:  # noqa: BLE001 -- an instrument: counted and named
            ex.__dict__.pop("_after", None)
            _swallowed.note("after_prompt", exc, "this prompt gets no AFTER-PROMPT line")

    def exchange(self, ex: Any, now: float, rounds: int) -> str:
        """The exchange's part of a stretch, "" = there is none."""
        was, self.did = getattr(self, "did", None), exchange_books(ex)
        if was is None or self.did is None:
            return ""
        d = {k: v - was[k] for k, v in self.did.items()}
        return " xchg_ms=%.1f moves=%.1f back=%.1f to_5090=%.2fGB/s waits=%d" % (d["thread"] / rounds, d["moves"] / rounds, d["back"] / rounds, d["up"] * self.did["gb"] / max(1e-6, now - self.t), d["waits"])

    def say(self, ex: Any) -> None:
        ex.__dict__.pop("_after", None)
        if self.out:
            on_ = lambda k, d: int(_env_on("FLLIPER_FORMHP_" + k, d))  # noqa: E731
            e = ex.__dict__.get("_promo_est")
            logger.info("%s AFTER-PROMPT tokens=%.0f sessions=%d rule=%s seed=%d ring=%d hold=%d margin=%.1f | %s", MARK,
                        self.lookups / max(1, int(getattr(ex.tuner, "top_k", 0) or 1)), self.sessions, ex.__dict__.get("_promo_rule", "-"),
                        on_("PROMO_PROMPT_SEED", True), on_("HEAT_RING", False), on_("BUFSWAP_XCHG_HOLD", False), e.s.margin if e is not None else 0.0, " | ".join(self.out))


class Counters:
    """The per-(layer, expert) counters of the rule, fed once per decode drain (``observe``) on the scheduler thread. float64 [L, E] (the drains' dtype)."""

    def __init__(self, L: int, E: int, top_k: int, settings: Optional[Settings] = None):
        self.L, self.E, self.top_k = int(L), int(E), max(1, int(top_k))
        self.s = settings or Settings.from_env()
        self.looks = np.zeros((self.L, self.E), np.float64)   # float64 like the drains (no cast a round)
        self.uses = np.zeros((self.L, self.E), np.float64)
        self.stamp = np.zeros((self.L, self.E), np.int64)
        self.rows = 0.0
        self.round = 0
        self.halvings = 0
        self.host_lookups = 0.0
        self.all_lookups = 0.0
        #: k46i (faithful): the admissions (Basalt ``lk.again``) an expert holds -- one per window whose count reached ``admit_uses``, not yet
        #: tried; the scan's candidates are the experts with one; :meth:`consume_admitted` spends one of each after the scan's pick (promoted or not)
        self.admitted_now = np.zeros((self.L, self.E), np.float64)
        self.admissions = 0

    #: nemochonk-1223: experts off the 5090 the last prompt made candidates
    seed_admitted = 0

    def seed_from_prompt(self, hist: np.ndarray, tokens: float, tier: np.ndarray, cpu_tier: int = 3, keep: float = SEED_KEEP, scans: float = 0.0) -> int:
        """nemochonk-422b-1223 (Basalt v0.10.0 seed_usage_from_prompt, models/qwen4exp/serve/tiers.cpp; MIT, procedure taken): the routing of the prompt just
        read seeds the looks, so the first scans of the answer already move what the new topic uses. The old looks keep SEED_KEEP, the prompt adds its
        counts scaled to SEED_TOKENS rows. Experts on a card are always seeded, of those in host RAM the SEED_TOP a layer with the most prompt lookups
        (Basalt: 32 in all, for one card; here four cards of every layer exchange at once). A prompt shorter than SEED_TOKENS is NOT scaled up:
        one lookup in 25 tokens is no hot expert. ``keep`` = what is left of the old looks; ``scans`` > 0: a card expert off the 5090 with ``admit_uses``
        of the scaled lookups is a candidate for that many scans. -> experts in RAM seeded."""
        h = np.asarray(hist, np.float64)
        L, n = min(h.shape[0], self.L), min(h.shape[1], self.E)
        if tokens <= 0 or L <= 0 or not h.any():
            return 0
        h = h[:L, :n]
        cold = np.asarray(tier)[:L, :n] == int(cpu_tier)
        c = np.where(cold, h, 0.0)
        allow = ~cold
        k = min(SEED_TOP, n)
        top = np.argpartition(-c, k - 1, axis=1)[:, :k]
        np.put_along_axis(allow, top, np.take_along_axis(c, top, axis=1) > 0.0, axis=1)
        allow |= ~cold
        self.looks *= keep
        lk = self.looks[:L, :n]
        add = np.where(allow, h, 0.0) * (SEED_TOKENS / max(float(tokens), SEED_TOKENS))
        np.add(lk, add, out=lk)
        np.minimum(lk, self.s.look_cap, out=lk)
        if scans > 0.0:
            cand = (add >= self.s.admit_uses) & (np.asarray(tier)[:L, :n] != 0) & ~cold
            adm = self.admitted_now[:L, :n]
            adm[cand] = np.maximum(adm[cand], scans)
            us = self.uses[:L, :n]                           # (the port before k46i reads the level, not the event)
            us[cand] = np.maximum(us[cand], 0.0 if self.s.faithful else self.s.admit_uses)
            self.seed_admitted = int(np.count_nonzero(cand))
        self.seeds = self.__dict__.get("seeds", 0) + 1
        return int(np.count_nonzero(allow & cold))

    def consume_admitted(self) -> int:
        """k46i: the scan took its pick -- ONE admission of every admitted expert is spent (Basalt: ``lk.again`` lives for the window it was
        counted in, promoted or not; a take of several windows carries one admission per window that admitted, spent one a scan). -> spent."""
        live = self.admitted_now > 0.0
        n = int(np.count_nonzero(live))
        if n:
            np.subtract(self.admitted_now, live, out=self.admitted_now, casting="unsafe")
        return n

    def observe(self, R: np.ndarray, off_host: np.ndarray, decode: Optional[np.ndarray] = None, windows: int = 1) -> float:
        """One drain: ``R`` [L', n] lookups, ``off_host`` [L', n] True where the expert is NOT on the 5090 now, ``decode`` [L'] the layers whose
        row is a decode row (None = all). -> the drain's decode rows (lookups of its first decode layer / top_k). Halves first (Basalt
        begin_token), then counts."""
        R = np.asarray(R)
        Lr, n = int(R.shape[0]), int(R.shape[1])
        if Lr == 0 or n == 0:
            return 0.0
        if decode is not None:
            dm = np.asarray(decode, bool)[:Lr]
            if not dm.any():
                return 0.0
            if not dm.all():
                R = R * dm[:, None]
            first = int(np.flatnonzero(dm)[0])
        else:
            first = 0
        rows = float(R[first].sum()) / float(self.top_k)
        k_l = _crossings(self.rows, rows, self.s.look_half_rows)
        k_u = _crossings(self.rows, rows, self.s.use_half_rows)
        if self.s.faithful:
            # Basalt begin_token (expert_tier_lookup.cpp:115-119): a halving for every window that crosses a period, integer (uint16 >>= 1) --
            # a take of several windows crosses k periods: k halvings, floor(x / 2^k)
            if k_l:
                np.floor(self.looks / float(2 ** min(k_l, 62)), out=self.looks)
                self.halvings += 1
            if k_u:
                np.floor(self.uses / float(2 ** min(k_u, 62)), out=self.uses)
            self.rows += rows
            self.round += 1
            return self._observe_faithful(R, Lr, n, off_host, rows, max(1, int(windows)))
        if k_l:
            self.looks *= 0.5 ** min(k_l, 64)
            self.halvings += 1
        if k_u:
            self.uses *= 0.5 ** min(k_u, 64)
        self.rows += rows
        self.round += 1
        lk = self.looks[:Lr, :n]
        np.add(lk, R, out=lk, casting="unsafe")
        np.minimum(lk, self.s.look_cap, out=lk)
        # the lookups served off the 5090: R x a float mask (a masked ufunc / sum costs ~50 us on [28, 512], a product ~3 us)
        ohf = np.asarray(off_host)[:Lr, :n]
        if ohf.dtype != np.float64:
            ohf = ohf.astype(np.float64)
        tmp = self.__dict__.get("_tmp")
        if tmp is None or tmp.shape != (Lr, n):
            tmp = self._tmp = np.empty((Lr, n), np.float64)
        np.multiply(R, ohf, out=tmp, casting="unsafe")
        us = self.uses[:Lr, :n]
        np.add(us, tmp, out=us)
        np.copyto(self.stamp[:Lr, :n], self.round, where=R > 0)
        tot = float(R.sum())
        self.all_lookups += tot
        self.host_lookups += tot - float(tmp.sum())
        return rows

    def _observe_faithful(self, R: np.ndarray, Lr: int, n: int, off_host: np.ndarray, rows: float, windows: int = 1) -> float:
        """k46i: Basalt's count of the take's windows -- every expert ONCE per window that looked it up (the deduplicated ids, experts.cpp:290-303):
        looks + 1 a window up to the cap (``count_look``, tier_policy.hpp:39-41); an expert served off the 5090 uses + 1 a window, and every time
        its uses reach ``admit_uses`` it is ADMITTED and its uses start over (``count_use``, tier_policy.hpp:20-24; ``lk.again``,
        expert_tier_lookup.cpp:165). A cumulative take of ``windows`` rounds (formhp-heatcum-1120) carries the summed lookups only: the windows
        that looked an expert up are taken as min(lookups, windows) -- exact for a take of one round (the take's dedup), at most the rows of a
        window too high otherwise (an expert some rows of the same window route to). The lookups' own counts (hit-rate instruments) stay per
        lookup."""
        hits = np.minimum(R, float(windows)) if windows > 1 else (R > 0).astype(np.float64)
        seen = hits > 0
        lk = self.looks[:Lr, :n]
        np.add(lk, hits, out=lk, casting="unsafe")
        np.minimum(lk, self.s.look_cap, out=lk)
        off = np.asarray(off_host)[:Lr, :n] > 0
        inc = np.where(off, hits, 0.0)
        us = self.uses[:Lr, :n]
        np.add(us, inc, out=us)
        again = (inc > 0) & (us >= self.s.admit_uses)
        if again.any():
            # count_use over k windows: an admission every admit_uses uses, the rest stays (u0 + k) mod admit_uses. Basalt tries every admission
            # in its own window; a take of several windows hands its admissions to the scans that follow it -- one each a scan
            # (:meth:`consume_admitted`), so an expert keeps as many chances as Basalt's windows gave it, never more
            n_adm = np.floor(us[again] / self.s.admit_uses)
            us[again] = np.mod(us[again], self.s.admit_uses)
            self.admitted_now[:Lr, :n][again] += n_adm
            self.admissions += int(n_adm.sum())
        np.copyto(self.stamp[:Lr, :n], self.round, where=seen)
        tot = float(R.sum())
        self.all_lookups += tot
        self.host_lookups += tot - float(R[off].sum())
        return rows


@dataclass
class Pick:
    """The rule's verdict for every layer at once (:func:`pick`)."""

    hot: np.ndarray        # [L] the admitted 3080 expert with the most looks (valid where has_c)
    cold: np.ndarray       # [L] the victim: the 5090 expert with the fewest looks, the oldest stamp among equals (valid where has_h)
    ok: np.ndarray         # [L] promote: admitted, and looks(hot) >= looks(victim) + margin
    has_c: np.ndarray      # [L] an admitted candidate exists
    has_h: np.ndarray      # [L] a movable 5090 expert exists
    admitted: np.ndarray   # [L, E] uses >= admit_uses


def native_on() -> bool:
    """nemochonk-1221 (k46f) ``FLLIPER_FORMHP_PROMO_NATIVE`` (default ON): the
    rule's verdict for every layer in ONE C call (formhp_csrc/formhp_promo_pick.cpp), bit for bit :func:`pick_numpy`; a library that cannot be
    built or loaded falls back to the numpy form, named once."""
    return _env_on("FLLIPER_FORMHP_PROMO_NATIVE", True)


_NATIVE: Dict[str, Any] = {"lib": None, "done": False, "thread": None, "why": "", "calls": 0}
_NATIVE_LOCK = threading.Lock()


def _native_lib(wait: bool = False) -> Any:
    """The native rule's library, or None while it is not (yet) available -- the numpy form decides then. The build (once per source hash, into
    formhp_pfcpp's cache dir, under its file lock; a compile takes ~0.5 s) runs on its own thread, started by the first call: the scheduler thread never
    waits for a compiler (``wait`` = the tests)."""
    if _NATIVE["lib"] is not None or _NATIVE["done"]:
        return _NATIVE["lib"]
    with _NATIVE_LOCK:
        th = _NATIVE["thread"]
        if th is None:
            th = threading.Thread(target=_native_build, name="formhp-promo-build", daemon=True)
            _NATIVE["thread"] = th
            th.start()
    if wait:
        th.join()
    return _NATIVE["lib"]


def _native_build() -> None:
    """Build and load the native rule (the thread of :func:`_native_lib`); named once either way."""
    try:
        import fcntl
        import hashlib
        import shutil
        import subprocess

        from flliper.srt.layers.moe.formhp_pfcpp import _cache_dir

        csrc = os.path.join(os.path.dirname(os.path.abspath(__file__)), "formhp_csrc")
        h = hashlib.sha256()
        for n in ("formhp_promo_pick.cpp", "formhp_xchg_plan.cpp", "formhp_promo.mk"):
            with open(os.path.join(csrc, n), "rb") as f:
                h.update(f.read())
        out_dir = _cache_dir()
        so = os.path.join(out_dir, f"libformhp_promo_{h.hexdigest()[:16]}.so")
        if not os.path.exists(so):
            with open(os.path.join(out_dir, ".build.lock"), "w") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                if not os.path.exists(so):
                    if shutil.which("make") is None:
                        raise RuntimeError("make not found")
                    tmp = f"{so}.{os.getpid()}.tmp"
                    r = subprocess.run(["make", "-C", csrc, "-f", "formhp_promo.mk", f"PROMO_SO={tmp}", tmp], capture_output=True, text=True)
                    if r.returncode != 0:
                        raise RuntimeError(f"build failed: {(r.stdout + r.stderr)[-800:]}")
                    os.replace(tmp, so)
        L_ = ctypes.CDLL(so)
        f = L_.formhp_promo_pick
        P = ctypes.c_void_p
        f.argtypes = [P, P, P, P, P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, P, ctypes.c_double, ctypes.c_double, P, P]
        f.restype = ctypes.c_int
        h = L_.formhp_heat_fresh
        h.argtypes = [P, P, P, P, P, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, P, P]
        h.restype = ctypes.c_int
        k = L_.formhp_spare_first
        k.argtypes = [P, P, ctypes.c_int32, ctypes.c_int32, P, P, P, P, P, P, P]
        k.restype = ctypes.c_int
        r = L_.formhp_ram_pick
        r.argtypes = [P, P, P, P, ctypes.c_int32, ctypes.c_int32, P, ctypes.c_int32, ctypes.c_int32, P, ctypes.c_double, P, P]
        r.restype = ctypes.c_int
        q = L_.formhp_cpu_spares
        q.argtypes = [P, P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, P]
        q.restype = ctypes.c_int32
        w = L_.formhp_rows_now
        w.argtypes = [P, P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, P, P, ctypes.c_int32, P, P, ctypes.c_int32, P, P, P]
        w.restype = ctypes.c_int
        x = L_.formhp_xchg_plan
        x.argtypes, x.restype = [P, P, ctypes.c_int32, P, P, P, P, P], ctypes.c_int
        if int(L_.formhp_promo_abi()) != 7:
            raise RuntimeError("ABI drift")
        _NATIVE["lib"] = L_
        logger.info("%s NATIVE ON: the rule's verdict for every layer in one C call (%s)", MARK, os.path.basename(so))
    except Exception as exc:  # noqa: BLE001 -- the numpy form decides, named once
        _NATIVE["lib"], _NATIVE["why"] = None, f"{type(exc).__name__}: {exc}"
        logger.warning("%s NATIVE OFF: %s -- the numpy form decides", MARK, _NATIVE["why"][:300])
    finally:
        _NATIVE["done"] = True


def _addr(a: np.ndarray) -> int:
    return int(a.__array_interface__["data"][0])


def _pick_native(c: Counters, T: np.ndarray, movable: np.ndarray, host_tier: int, cand_tiers: Sequence[int], margin: Optional[float] = None) -> Optional[Pick]:
    """ONE native pass over every layer (formhp_promo_pick.cpp); None = not available / a tier code outside int8 (the numpy form decides)."""
    lib = _native_lib()
    if lib is None:
        return None
    T = np.asarray(T)
    L, E = T.shape
    if T.dtype == np.uint8:
        if T.size and int(T.max()) > 127:
            return None
        T = T.view(np.int8)                                  # the same codes (all <= 127): no copy
    elif T.dtype != np.int8:
        if T.size and (int(T.min()) < -128 or int(T.max()) > 127):
            return None
        T = T.astype(np.int8)
    tt = np.ascontiguousarray(T)
    lk = np.ascontiguousarray(c.looks[:L, :E], np.float64)
    adm_src, adm_thr = _admission_view(c)
    us = np.ascontiguousarray(adm_src[:L, :E], np.float64)
    st = np.ascontiguousarray(c.stamp[:L, :E], np.int64)
    mv = np.ascontiguousarray(movable, np.bool_)
    lut = np.zeros(256, np.uint8)
    for t in cand_tiers:
        if -128 <= int(t) <= 127:
            lut[int(t) & 0xFF] = 1
    if not (-128 <= int(host_tier) <= 127):
        return None
    out = np.empty((L, 5), np.int64)
    adm = np.empty((L, E), np.bool_)
    rc = lib.formhp_promo_pick(_addr(lk), _addr(us), _addr(st), _addr(tt), _addr(mv), int(L), int(E), int(host_tier), _addr(lut),
                               float(adm_thr), float(c.s.margin if margin is None else margin), _addr(out), _addr(adm))
    if int(rc) != 0:
        return None
    _NATIVE["calls"] += 1
    return Pick(hot=out[:, 0], cold=out[:, 1], ok=out[:, 2] != 0, has_c=out[:, 3] != 0, has_h=out[:, 4] != 0, admitted=adm)


def _f64_ok(a: Any, shape: Tuple[int, ...]) -> bool:
    return isinstance(a, np.ndarray) and a.dtype == np.float64 and a.shape == shape and a.flags.c_contiguous and a.flags.writeable


def heat_fresh_native(heat: np.ndarray, fresh: np.ndarray, fresh_dec: np.ndarray, fresh_t: np.ndarray, now: float, half_s: float, fresh_min: float,
                      fresh_min_e: float, w: float) -> Optional[Tuple[Optional[np.ndarray], int, int]]:
    """k46f: the fresh decode heat decayed to ``now`` (both fresh arrays, every layer) and the exchange's blend max(usage, fresh share) -- ONE C call,
    bit for bit the numpy forms (CascadeExecutor._fresh_decay + BufSwapHost._heat_with_fresh). -> (out or None = no layer has fresh_min: the usage as it
    is, layers with fresh_min, cells the blend leads); None = not available (the numpy forms decide)."""
    lib = _native_lib() if native_on() else None
    if lib is None or heat.ndim != 2:
        return None
    L, E = heat.shape
    if not (isinstance(heat, np.ndarray) and heat.dtype == np.float64 and heat.flags.c_contiguous and _f64_ok(fresh, (L, E)) and _f64_ok(fresh_dec, (L, E))
            and _f64_ok(fresh_t, (L,))):
        return None
    out = np.empty((L, E), np.float64)
    st = np.zeros(2, np.int64)
    fac = np.zeros(L, np.float64)
    seen = fresh_t == fresh_t                                # CascadeExecutor._fresh_decay's own factors (numpy's power, the same calls)
    if seen.any():
        dt = np.maximum(float(now) - fresh_t[seen], 0.0)
        fac[seen] = np.power(0.5, dt / float(half_s))
    rc = int(lib.formhp_heat_fresh(_addr(heat), _addr(fresh), _addr(fresh_dec), _addr(fresh_t), _addr(fac), int(L), int(E), float(now),
                                   float(fresh_min), float(fresh_min_e), float(w), _addr(out), _addr(st)))
    if rc < 0:
        return None
    return (None if rc == 1 else out), int(st[0]), int(st[1])


#: the LENT code of a pair that has none (formhp_spare_first)
NO_LENT = -(2 ** 31)


def spare_first_native(T: np.ndarray, SL: np.ndarray, layers: Sequence[int], codes: Sequence[int], lents: Sequence[int], caps: Sequence[int],
                       excl: Sequence[Sequence[int]]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """k46g: (first spare row, spare rows) of each (layer, card) pair -- CascadeSwapDriver._spares' card branch (taken = none) in ONE C call over the
    pairs' layers (formhp_spare_first). ``lents[i]`` = the LENT code holding a home on that card too (NO_LENT = none), ``excl[i]`` = the rows the
    rule leaves out besides the homes. None = not available / codes outside int8 (the caller's spare rule decides)."""
    lib = _native_lib() if native_on() else None
    if lib is None:
        return None
    T = np.asarray(T)
    if T.ndim != 2 or T.dtype.kind not in "iu":
        return None
    if any(not (-128 <= int(c) <= 127) for c in codes) or any(int(x) != NO_LENT and not (-128 <= int(x) <= 127) for x in lents):
        return None
    n = len(layers)
    E = int(T.shape[1])
    li = np.asarray(layers, np.int64)
    rows = T[li]                                             # the pairs' layers only (a small gather), then their codes as int8
    if rows.dtype != np.int8:
        if rows.size and (int(rows.min()) < -128 or int(rows.max()) > 127):
            return None
        rows = rows.astype(np.int8)
    rows_t = np.ascontiguousarray(rows)
    rows_s = np.ascontiguousarray(np.asarray(SL)[li], np.int32)
    flat = [int(x) for ex in excl for x in ex]
    eoff = np.zeros(n + 1, np.int32)
    if n:
        eoff[1:] = np.cumsum([len(ex) for ex in excl])
    ex_a = np.asarray(flat or [0], np.int32)
    cd = np.asarray(codes, np.int32)
    ln = np.asarray(lents, np.int32)
    cp = np.asarray(caps, np.int32)
    first = np.empty(max(n, 1), np.int32)
    count = np.empty(max(n, 1), np.int32)
    rc = int(lib.formhp_spare_first(_addr(rows_t), _addr(rows_s), E, int(n), _addr(cd), _addr(ln), _addr(cp), _addr(eoff), _addr(ex_a), _addr(first),
                                    _addr(count)))
    if rc != 0:
        return None
    return first[:n], count[:n]


#: (T, R, their addresses, layers, experts) of the tables :func:`cpu_spares_native` was asked last: looked over once, not at every call
_TABLES: List[Any] = [None]


def cpu_spares_native(T: np.ndarray, R: np.ndarray, l: int, n: int, cpu: int, lent: int) -> Optional[List[int]]:
    """nemochonk-422b-1225: the rows 0 .. ``n`` - 1 of layer ``l`` that no home of the CPU tier and no LENT cell names -- CascadeSwapDriver._spares' CPU branch in one C call over the layer (asked
    twice for every expert that changes places). None = not available / tables of another form (the numpy form decides)."""
    lib = _native_lib() if native_on() else None
    if lib is None:
        return None
    m = _TABLES[0]
    if m is None or m[0] is not T or m[1] is not R:
        if T.ndim != 2 or T.shape != R.shape or T.dtype not in (np.uint8, np.int8) or R.dtype != np.int32 or not (T.flags.c_contiguous and R.flags.c_contiguous):
            return None
        m = _TABLES[0] = (T, R, _addr(T), _addr(R), int(T.shape[0]), int(T.shape[1]))
    _t, _r, at, ar, L, E = m
    if not 0 <= l < L or n < 0:
        return None
    out = (ctypes.c_int32 * max(1, n))()
    k = lib.formhp_cpu_spares(at + l * E, ar + 4 * l * E, E, n, cpu, lent, out)
    return out[:k] if k >= 0 else None


class RowsNow:
    """ds41-1229: CascadeSwapDriver._spares' card branch (``taken`` empty) for every layer and card in ONE C call (formhp_rows_now). ``codes`` = the cards, ``lent`` = the code whose cells keep a row of the
    first card (the 5090's), :data:`NO_LENT` = none. What does not change from one look to the next is laid out once."""

    FIRST, FREE, OWN, HERE, LENT = range(5)

    def __init__(self, codes: Sequence[int], lent: int):
        self.codes, self.lent, self.U = tuple(int(c) for c in codes), int(lent), len(codes)
        self.at = {c: i for i, c in enumerate(self.codes)}
        self._cd, self._ln = np.asarray(self.codes, np.int32), np.asarray([self.lent] + [NO_LENT] * (self.U - 1), np.int32)
        self._fix = (_addr(self._cd), _addr(self._ln))
        self._was: Dict[str, Tuple[Any, Any, int]] = {}

    def _kept(self, name: str, x: Any, make: Callable[[Any], np.ndarray]) -> int:
        """The address of ``make(x)``, made again only for another ``x``."""
        k = self._was.get(name)
        if k is None or k[0] is not x:
            a = make(x)
            k = self._was[name] = (x, a, _addr(a))
        return k[2]

    def look(self, T: np.ndarray, SL: np.ndarray, cap: np.ndarray, first: Optional[np.ndarray], cell: List[int], row: List[int]) -> Optional[np.ndarray]:
        """int32 [5, L, cards]: :data:`FIRST` free row (-1 = none), how many are :data:`FREE`, how many of them are the card's :data:`OWN` (in front of row ``first`` [L], from which on the 5090's are lent;
        None = none is), how many experts live :data:`HERE`, the first free row that is :data:`LENT` (-1 = none). ``cap`` [L, cards] = the cards' rows; ``cell`` / ``row`` = the rows the rule leaves out
        besides the homes, and where (layer * cards + card). None = no library / tables of another form."""
        lib = _native_lib() if native_on() else None
        if lib is None or T.ndim != 2 or T.shape != SL.shape or T.dtype != np.uint8 or SL.dtype not in (np.int16, np.int32) or not (T.flags.c_contiguous and SL.flags.c_contiguous):
            return None
        (L, E), U = T.shape, self.U
        if cap.shape != (L, U):
            return None

        def split(f: Optional[np.ndarray]) -> np.ndarray:
            a = np.full((L, U), np.iinfo(np.int32).max, np.int32)
            if f is not None:
                a[:, 0] = f
            return a

        ce, ro = array.array("i", cell or (0,)), array.array("i", row or (0,))
        out = np.empty((5, L, U), np.int32)
        rc = lib.formhp_rows_now(self._kept("T", T, lambda a: a), self._kept("S", SL, lambda a: a), int(SL.dtype == np.int32), L, E, *self._fix, U, self._kept("cap", cap, lambda a: np.ascontiguousarray(a, np.int32)),
                                 self._kept(f"split{L}", first, split), len(cell), ce.buffer_info()[0], ro.buffer_info()[0], _addr(out))
        return out if int(rc) == 0 else None


def codes_in(T: np.ndarray, codes: Any) -> np.ndarray:
    """k46g: ``np.isin(T, codes)`` for a table of int8 / uint8 tier codes by ONE gather through a 256-entry table (np.isin sorts and searches
    every call); any other dtype or a code outside the dtype's range: np.isin itself."""
    T = np.asarray(T)
    cs = [int(c) for c in codes]
    if T.dtype == np.uint8 and all(0 <= c <= 255 for c in cs):
        lut = np.zeros(256, np.bool_)
        lut[cs] = True
        return lut[T]
    if T.dtype == np.int8 and all(-128 <= c <= 127 for c in cs):
        lut = np.zeros(256, np.bool_)
        lut[[c & 0xFF for c in cs]] = True
        return lut[T.view(np.uint8)]
    return np.isin(T, cs)


def _admission_view(c: Counters) -> Tuple[np.ndarray, float]:
    """(the array the rule's admission reads, its threshold): k46i faithful = the window's admitted set (1.0 / 0.0) against 0.5; the k46 port =
    the uses against ``admit_uses``."""
    if c.s.faithful:
        return c.admitted_now, 0.5
    return c.uses, float(c.s.admit_uses)


def pick(c: Counters, T: np.ndarray, movable: np.ndarray, host_tier: int, cand_tiers: Sequence[int], margin: Optional[float] = None) -> Pick:
    """Basalt's promotion for all layers: candidates = movable experts on one of ``cand_tiers`` (the slower cards) that are admitted; victims = movable
    experts on ``host_tier`` (the card they go up to: the 5090, or a partner above others). ``margin``: this pair's own (None: the rule's).
    k46f: ONE native call (:func:`native_on`), else :func:`pick_numpy` -- the same verdict bit for bit."""
    if native_on():
        got = _pick_native(c, T, movable, host_tier, cand_tiers, margin)
        if got is not None:
            return got
    return pick_numpy(c, T, movable, host_tier, cand_tiers, margin)


def pick_numpy(c: Counters, T: np.ndarray, movable: np.ndarray, host_tier: int, cand_tiers: Sequence[int], margin: Optional[float] = None) -> Pick:
    """The numpy form of :func:`pick` (the reference of the native rule)."""
    T = np.asarray(T)
    L, E = T.shape
    adm_src, adm_thr = _admission_view(c)
    lk, us = c.looks[:L, :E], adm_src[:L, :E]
    admitted = us >= adm_thr
    on_c = None
    for t in cand_tiers:
        on_c = (T == int(t)) if on_c is None else (on_c | (T == int(t)))
    cand = movable & admitted & (on_c if on_c is not None else False)
    on_h = movable & (T == int(host_tier))
    has_c, has_h = cand.any(axis=1), on_h.any(axis=1)
    hot = np.where(cand, lk, -np.inf).argmax(axis=1)
    vl = np.where(on_h, lk, np.inf)
    m = vl.min(axis=1)
    tie = on_h & (lk <= m[:, None])
    cold = np.where(tie, c.stamp[:L, :E], np.iinfo(np.int64).max).argmin(axis=1)
    ar = np.arange(L)
    ok = has_c & has_h & (lk[ar, hot] >= lk[ar, cold] + (c.s.margin if margin is None else margin))
    return Pick(hot=hot, cold=cold, ok=ok, has_c=has_c, has_h=has_h, admitted=admitted)


#: nemochonk-1223: two cards of one speed share what comes up from the slower ones, layer by layer (:func:`evenly`); 0 = the first of them is served first, as before
EVEN_ENV = "FLLIPER_FORMHP_PROMO_EVEN"


def evenly(c: Any, pks: Dict[int, Pick], T: np.ndarray, tiers: Sequence[int], rank: Sequence[int]) -> int:
    """Of the cards with the same rank only one per layer keeps its verdict: the one with less to do there, by the looks of the experts it holds. -> verdicts taken back.

    WHY (v100 and the first 3080 answers 15.5 % of the Qwen's lookups, the second 12.4 %, in every run). A layer makes one exchange a scan and the cards are asked one after the other,
    the fastest first; the two 3080s are equally fast, so the first of them took what the V100s gave up: 2 517 experts against 278 in run 5 (FORMHP-SWAP-SEC dirs). The start placement deals
    evenly (.228 / .226 of the same rounds). All partners of a layer are waited for, so the busier card is the layer's time. The slower cards' hottest expert is the same for both; which of them has
    the colder one to give is not asked -- both verdicts passed their margin."""
    if not _env_on(EVEN_ENV, True):
        return 0
    by: Dict[int, List[int]] = {}
    for u in pks:
        by.setdefault(int(rank[u]), []).append(int(u))
    n, L = 0, int(np.shape(T)[0])
    for us in by.values():
        if len(us) < 2:
            continue
        ok = np.stack([np.asarray(pks[u].ok, bool)[:L] for u in us])
        both = ok.sum(axis=0) > 1
        if not both.any():
            continue
        lk = np.asarray(c.looks)[:L, : np.shape(T)[1]]
        load = np.stack([np.where(np.asarray(T) == int(tiers[u]), lk, 0.0).sum(axis=1) for u in us])
        first = np.where(ok, load, np.inf).argmin(axis=0)
        for i, u in enumerate(us):
            off = both & ok[i] & (first != i)
            if off.any():
                pks[u].ok = np.asarray(pks[u].ok, bool) & ~off
                n += int(off.sum())
    return n


class Budget:
    """Promotions a scan may launch: ``share`` x the measured round / the measured scheduler-thread cost of one launch (EWMA over the scans that
    launched); >= 1; one a scan until a launch was measured."""

    def __init__(self, share: float):
        self.share = max(0.0, float(share))
        self.launch_ms: Optional[float] = None
        self.last = 1
        self.why = "one a scan until a launch is measured"

    def note(self, launch_ms: float, launches: int) -> None:
        if launches <= 0 or launch_ms < 0.0:
            return
        per = float(launch_ms) / float(launches)
        self.launch_ms = per if self.launch_ms is None else 0.8 * self.launch_ms + 0.2 * per

    def per_scan(self, n_layers: int) -> int:
        """nemochonk-1221 (k46e): Basalt
        promotes per layer and step -- every layer whose rule says promote may launch ONE exchange a scan; the executor's one exchange per layer
        at a time stays. Not coupled to the round time or a launch price (:meth:`launches` stays for the replay's comparison)."""
        self.last = max(1, int(n_layers))
        self.why = f"Basalt: one promotion a layer and scan ({self.last} layers)"
        return self.last

    def launches(self, t_round_s: Optional[float], t_source: str = "", pair_s: Optional[float] = None, pair_source: str = "") -> int:
        """The promotions a scan may launch. The cost of one = the larger of the measured launch on this thread and the tuner's MEASURED pair cost
        (``pair_s``: the exchange's scan seconds per pair + the measured slowdown of the rounds with a move in flight -- formhp_swap_tune), so the
        budget prices what a promotion costs the decode, not only its launch."""
        if self.launch_ms is None or self.launch_ms <= 0.0 or t_round_s is None or not t_round_s > 0.0 or t_source != "measured":
            self.last, self.why = 1, ("one a scan: no launch measured yet" if self.launch_ms is None else
                                      f"one a scan: the round time is not measured ({t_source or 'none'})")
            return 1
        cost, how = self.launch_ms, f"launch {self.launch_ms:.3f} ms (measured)"
        if pair_s is not None and pair_source == "measured" and math.isfinite(float(pair_s)) and float(pair_s) * 1e3 > cost:
            cost, how = float(pair_s) * 1e3, f"pair cost {float(pair_s) * 1e3:.3f} ms (measured, formhp_swap_tune)"
        n = int(self.share * float(t_round_s) * 1e3 / cost)
        self.last = max(1, n)
        self.why = f"{self.share:g} x round {float(t_round_s) * 1e3:.2f} ms (measured) / {how} = {self.last}"
        return self.last


# ------------------------------------------------------------------------------------------------------------------- the recorder
class Recorder:
    """Per decode drain one record into two alternating files ``<dir>/formhp-promo-trace-<pid>-{a,b}.bin`` (each at most ``cap_bytes``); the
    pairs are (layer x E + expert) uint16 (uint32 when L x E > 65535) and the count uint8 (capped at 255). Buffered; never raises (a write error
    ends the recording, named once)."""

    def __init__(self, directory: str, L: int, E: int, top_k: int, cap_bytes: int, flush_bytes: int = 256 << 10):
        self.dir = str(directory)
        self.L, self.E, self.top_k = int(L), int(E), int(top_k)
        self.cap = max(1 << 20, int(cap_bytes))
        self.flush_bytes = int(flush_bytes)
        self.idx_dt = np.uint16 if self.L * self.E <= 0xFFFF else np.uint32
        self.paths = [os.path.join(self.dir, f"formhp-promo-trace-{os.getpid()}-{k}.bin") for k in ("a", "b")]
        self.cur = -1
        self.rotations = -1
        self.fd: Optional[int] = None
        self.size = 0
        self.buf = bytearray()
        self.records = 0
        self.dead: Optional[str] = None
        self._open_next()

    def _open_next(self) -> None:
        try:
            if self.fd is not None:
                self._flush()
                os.close(self.fd)
            self.cur = (self.cur + 1) % 2
            self.rotations += 1
            os.makedirs(self.dir, exist_ok=True)
            self.fd = os.open(self.paths[self.cur], os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            hdr = _HDR.pack(TRACE_MAGIC, self.L, self.E, self.top_k, time.time())
            os.write(self.fd, hdr)
            self.size = len(hdr)
        except OSError as exc:
            self._die(f"{type(exc).__name__}: {exc}")

    def _die(self, why: str) -> None:
        if self.dead is None:
            self.dead = why
            logger.warning("%s TRACE stopped: %s (the replay simulation has the records written so far)", MARK, why)
        try:
            if self.fd is not None:
                os.close(self.fd)
        except OSError:
            pass
        self.fd = None

    def _flush(self) -> None:
        if not self.buf or self.fd is None:
            return
        try:
            os.write(self.fd, bytes(self.buf))
            self.size += len(self.buf)
        except OSError as exc:
            self._die(f"{type(exc).__name__}: {exc}")
        self.buf.clear()

    def add(self, rnd: int, rows: float, R: np.ndarray, host_lookups: float, all_lookups: float) -> None:
        if self.dead is not None or self.fd is None:
            return
        flat = np.asarray(R).reshape(-1)
        nz = np.flatnonzero(flat)
        n = int(nz.size)
        self.buf += _REC.pack(int(rnd) & 0xFFFFFFFF, time.time(), float(rows), n, int(host_lookups), int(all_lookups))
        if n:
            self.buf += nz.astype(self.idx_dt).tobytes()
            self.buf += np.minimum(flat[nz], 255).astype(np.uint8).tobytes()
        self.records += 1
        if len(self.buf) >= self.flush_bytes:
            self._flush()
            if self.size >= self.cap:
                self._open_next()

    def close(self) -> None:
        self._flush()
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None


def read_trace(path: str, prompts: bool = False) -> Iterator[Tuple[int, float, float, int, int, np.ndarray]]:
    """The records of one trace file: (round, unix time, rows, host lookups, all lookups, R [L, E] float32). ``prompts``: the prompts between them, too: rows = minus their tokens, R = 255 x
    the lookups a token."""
    with open(path, "rb") as f:
        hdr = f.read(_HDR.size)
        magic, L, E, _k, _t = _HDR.unpack(hdr)
        if magic != TRACE_MAGIC:
            raise ValueError(f"{path}: not a promotion trace (magic {magic!r})")
        idx_dt = np.uint16 if L * E <= 0xFFFF else np.uint32
        isz = np.dtype(idx_dt).itemsize
        while True:
            head = f.read(_REC.size)
            if len(head) < _REC.size:
                return
            rnd, t, rows, n, host, tot = _REC.unpack(head)
            body = f.read(n * (isz + 1))
            if len(body) < n * (isz + 1):
                return
            if rows < 0.0 and not prompts:
                continue
            idx = np.frombuffer(body[: n * isz], idx_dt)
            cnt = np.frombuffer(body[n * isz:], np.uint8)
            R = np.zeros(L * E, np.float32)
            R[idx.astype(np.int64)] = cnt
            yield int(rnd), float(t), float(rows), int(host), int(tot), R.reshape(L, E)


def trace_header(path: str) -> Tuple[int, int, int]:
    with open(path, "rb") as f:
        magic, L, E, k, _t = _HDR.unpack(f.read(_HDR.size))
    if magic != TRACE_MAGIC:
        raise ValueError(f"{path}: not a promotion trace")
    return int(L), int(E), int(k)


# ------------------------------------------------------------------------------------------------------------------- the wiring
_RECORDERS: Dict[int, Recorder] = {}


def _trace_dir() -> str:
    d = os.environ.get(TRACE_DIR_ENV, "") or os.environ.get("FLLIPER_PDFLIP_EVIDENCE_DIR", "") or "/tmp"
    return str(d)


def counters_of(ex: Any) -> Optional[Counters]:
    """The counters the executor carries (created at its first decode drain), None when the rule is off or the executor has none yet."""
    return ex.__dict__.get("_promo") if hasattr(ex, "__dict__") else None


def feed(ex: Any, R: np.ndarray, L: int, n: int, decode: Optional[np.ndarray] = None) -> None:
    """``CascadeExecutor.observe_rows``' hook, once per drain: the counters of the rule and the recorder. Never raises (named once)."""
    if not on() and not _env_on(TRACE_ENV, True):
        return
    try:
        c = ex.__dict__.get("_promo")
        if c is None:
            top_k = int(getattr(getattr(ex, "tuner", None), "top_k", 0) or 0) or 1
            c = ex.__dict__["_promo"] = Counters(int(ex.L), int(ex.E), top_k)
            logger.info("%s ON (nemochonk-1221 k46, Basalt v0.10.0's tier rule for the 3080 -> 5090 exchange): admit after %g uses off the 5090 "
                        "(halved every %g decode rows), promote when the looks (cap %g, halved every %g rows) are %g above the victim's (the 5090 "
                        "expert with the fewest looks, the oldest among equals); launches a scan = %g x the measured round / the measured launch; "
                        "FLLIPER_FORMHP_PROMO=0 = the old gate in this direction too", MARK, c.s.admit_uses, c.s.use_half_rows, c.s.look_cap,
                        c.s.look_half_rows, c.s.margin, c.s.share)
        _take_prompt(ex, c)
        T = np.asarray(ex.tables.tier_of)[:L, :n]
        Rn = np.asarray(R)[:L, :n]
        h0, a0 = c.host_lookups, c.all_lookups
        k = int(getattr(ex, "_take_windows", 1) or 1)
        if _rule_name() in ("looks", "share"):                                   # (the share is counted below, for the exchange with the RAM; these go on for whoever turns the rule back)
            rows = c.observe(Rn, (T != 0).astype(np.float64), decode, windows=k)      # (1.0 where the expert is not on the 5090)
            if rows <= 0.0:
                return
        else:
            # nemochonk-1223: only the rule in force is kept up -- every round, on the round thread: Basalt's counters beside it took five times the estimate's time. Switched
            # to at run time they begin empty (a measurement's arms do anyway: StartHeat)
            Rd = Rn if decode is None else Rn * np.asarray(decode, bool)[:L, None]
            first = 0 if decode is None else int(np.argmax(np.asarray(decode, bool)[:L]))
            rows = float(Rd[first].sum()) / float(c.top_k)
            if rows <= 0.0:
                return
            estimate_of(ex, c).observe(Rd, rows, k)
            c.round += 1
            if _env_on(TRACE_ENV, True):
                tot = float(Rd.sum())
                c.all_lookups += tot
                c.host_lookups += float(Rd[T == 0].sum())
        if (T == TIER_CPU).any():
            from flliper.srt.formhp_chunk_fit import saturating_model

            if saturating_model():                              # nemochonk-422b-1225: experts LIVE in RAM -- the ranks of the exchange with it (elsewhere one is there while a prompt has its row)
                from flliper.srt.layers.moe import formhp_ram_rule as RR

                RR.of(ex, make=True).observe(Rn if decode is None else Rn * np.asarray(decode, bool)[:L, None], rows, k)
        if _rule_name() == "share":
            _say_share(ex, T)
        if _env_on(TRACE_ENV, True):
            rec = _RECORDERS.get(id(ex))
            if rec is None and id(ex) not in _RECORDERS:
                rec = Recorder(_trace_dir(), int(ex.L), int(ex.E), c.top_k, int(_env_num(TRACE_MIB_ENV, 1024.0)) << 20)
                _RECORDERS[id(ex)] = rec
                logger.info("%s TRACE ON: one record per decode drain into %s (two alternating files of at most %d MiB; "
                            "FLLIPER_FORMHP_PROMO_TRACE=0 = off) -- the replay simulation's input (formhp_promo.read_trace / simulate)", MARK,
                            " / ".join(rec.paths), rec.cap >> 20)
            if rec is not None:
                Rd = Rn if decode is None else Rn * np.asarray(decode, bool)[:L, None]
                rec.add(c.round, rows, Rd, c.host_lookups - h0, c.all_lookups - a0)
    except Exception as exc:  # noqa: BLE001 -- the counters stop for this drain, counted and named
        _swallowed.note("promo_feed", exc, "this drain is not counted; the exchange keeps its old gate where the counters are missing")


# ------------------------------------------------------------------------------------------------------------------- the replay simulation
def simulate(rounds: Sequence[np.ndarray], host0: np.ndarray, *, rule: str, settings: Optional[Settings] = None, top_k: int = 1,
             per_round: int = 1, old_gap: float = 241.7, old_decay: float = 0.9991, cand_mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Replay lookups ``rounds`` (each [L, E]) against a 5090 that starts with ``host0`` ([L, E] bool, a fixed count a layer) and exchanges at
    most ``per_round`` experts a layer and round (a promotion is visible from the NEXT round, as a flip at the next boundary). ``rule``:
      * ``"basalt"`` -- :func:`pick` on :class:`Counters`;
      * ``"old"``    -- the exchange's old gain gate on the LONG usage: the hottest off-card expert comes up when its decayed usage (``old_decay``
        a round) is ``old_gap`` lookups above the coldest 5090 expert's (the measured gap of the production boot, FORMHP-SWAP-TUNE
        gap_host_peer=241.7);
      * ``"static"`` -- no exchange.
    -> {"hit": share of the lookups served by the 5090, "moves": exchanges}."""
    s = settings or Settings()
    host = np.array(host0, bool)
    L, E = host.shape
    c = Counters(L, E, top_k, s)
    usage = np.zeros((L, E), np.float64)
    hit = tot = 0.0
    moves = 0
    allc = np.ones((L, E), bool) if cand_mask is None else np.asarray(cand_mask, bool)
    for R in rounds:
        R = np.asarray(R, np.float64)
        hit += float(R[host].sum())
        tot += float(R.sum())
        c.observe(R, ~host)
        usage *= old_decay
        usage += R
        if rule == "static":
            continue
        for _ in range(int(per_round)):
            if rule == "basalt":
                T = np.where(host, 0, 1)
                pk = pick(c, T, allc, 0, (1,))
                if c.s.faithful:
                    c.consume_admitted()          # k46i: the admission is spent by the scan that read it
                ls = np.flatnonzero(pk.ok)
                if not ls.size:
                    break
                host[ls, pk.hot[ls]] = True
                host[ls, pk.cold[ls]] = False
                moves += int(ls.size)
            elif rule == "old":
                hu = np.where(~host & allc, usage, -np.inf)
                cu = np.where(host & allc, usage, np.inf)
                hot, cold = hu.argmax(axis=1), cu.argmin(axis=1)
                ar = np.arange(L)
                ok = np.isfinite(hu[ar, hot]) & np.isfinite(cu[ar, cold]) & (hu[ar, hot] - cu[ar, cold] >= old_gap)
                ls = np.flatnonzero(ok)
                if not ls.size:
                    break
                host[ls, hot[ls]] = True
                host[ls, cold[ls]] = False
                moves += int(ls.size)
            else:
                raise ValueError(f"unknown rule {rule!r}")
    return {"hit": hit / tot if tot > 0 else 0.0, "moves": float(moves)}
