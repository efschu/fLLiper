# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225: which experts change places between the host's RAM and the cards (``formhp_bufswap_exec._ram_exchange``) -- how an expert is ranked and
the verdict for every layer and card at once.

THE RANK (``FLLIPER_FORMHP_RAM_RULE=mix``, the default; ``looks`` = Basalt's counters, as before): the share of the last rounds an expert was used in, as a short
average (half forgotten after 64 decode rows) and a long one (1 024) added up. An expert in RAM goes up when his share is ``FLLIPER_FORMHP_RAM_RULE_MARGIN``
above the card's least one. Both are read at every scan.

Why, replayed on the recorded lookups of the 422B (two sessions, 9 991 + 9 233 rounds; "cold" = the experts in RAM a round uses beyond
the first of each layer -- the first costs nothing, the 5090 is as slow; every other one 0.275 ms). The replay of the looks met the device: cold 54.8 against
57.2 measured, r 0.96 round by round. Fitted on the first session, asked on the second: this rule 38.8 cold with 13.8 exchanges a round, the looks 40.7 with
14.5; on a third one 49.3 with 17.3 against 51.7 with 17.9. The spans hardly matter (15 mixtures within 5 %), three averages give 1 % more, a small neural net over ten of them explains 67.7 % of the coming lookups
against 66.8 % here, the experts of other layers and the same topic nothing that holds on other text: more is not in what an expert did before.

THE PLACES A LAYER NEEDS (``FLLIPER_FORMHP_SLOT_USE``): every USE_EVERY-th round is looked at in the order of these ranks -- how often the r-th of a layer is used. The next boot's plan deals the
cards' rows over the layers by it (formhp_layer_slots, the file beside the heat's). Replayed with the curve of another session: 35.5 -> 28.7, 38.7 -> 33.4, 49.3 -> 48.8 cold.

Fremdprojekte: Basalt v0.10.0 (MIT) tier_policy.hpp (the looks, kept as the other rule; its older one, a second miss within 64 tokens, was weaker). Recency and
frequency in one exponential sum: LRFU (Lee et al. 2001), the idea; no code taken."""

from __future__ import annotations

import logging
import os
from typing import Any, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from flliper.srt.layers.moe import formhp_promo as PM

logger = logging.getLogger(__name__)

RULE_ENV = "FLLIPER_FORMHP_RAM_RULE"
MARGIN_ENV = "FLLIPER_FORMHP_RAM_RULE_MARGIN"
XCHG_V100_ENV = "FLLIPER_FORMHP_XCHG_V100"
#: (half-life in decode rows, weight), the margin as a share of rounds: 0.022 = 5 more exchanges a round for 0.5 ms less waiting for the CPU
SHORT, LONG, MARGIN = (64.0, 0.46), (1024.0, 0.54), 0.034
#: a prompt counts as this many decode rows (Basalt kSeedTokens); its lookups are read as those of rounds of 4 rows
PROMPT_ROWS, ROUND_ROWS = 64.0, 4.0
USE_EVERY = 16
TIER_CPU = 3


class Rank(NamedTuple):
    score: np.ndarray            # [L, E] what ranks
    test: np.ndarray             # [L, E] what the margin is asked of
    margin: Any                  # a number, or f(test of the hot ones, of the cold ones) -> bool
    name: str


class Recent:
    """The two averages, fed once per decode take on the scheduler thread (0.05 ms for 36 x 512)."""

    def __init__(self, L: int, E: int):
        self.short, self.long = np.zeros((int(L), int(E))), np.zeros((int(L), int(E)))
        self._t, self._score = np.empty((int(L), int(E))), None
        self.rows = 0.0
        #: [L, E] in how many of the ``looked`` rounds the r-th best ranked expert of the layer was used, the round's lowest ranked one left out (the first cold expert costs nothing)
        self.use, self.looked = np.zeros((int(L), int(E)), np.int64), np.zeros(int(L), np.int64)
        self._takes = 0
        #: an exchange with the RAM runs and asks :func:`rank`. Without one (a format that has none, Qwen's; its switch off) the experts of the long heat stay on the cards: its plan is the right one
        self.asked = False

    def _mix(self, share: np.ndarray, rows: float) -> None:
        n, m = share.shape
        self._score = None
        for a, (half, _w) in ((self.short, SHORT), (self.long, LONG)):
            d = 0.5 ** (float(rows) / half)
            a *= d
            np.multiply(share, 1.0 - d, out=self._t[:n, :m])
            a[:n, :m] += self._t[:n, :m]
        self.rows += float(rows)

    def observe(self, R: np.ndarray, rows: float, windows: int = 1) -> None:
        w = float(max(1, int(windows)))
        if self.asked and w == 1.0 and self.rows > 0.0 and R.shape == self.short.shape:      # (a take of several rounds does not say which of them used an expert)
            self._takes += 1
            if self._takes % USE_EVERY == 0:
                self._look(R)
        share = np.minimum(R, w)
        self._mix(share if w == 1.0 else share / w, rows)

    def _look(self, R: np.ndarray) -> None:
        """One round's experts by the ranks they had before it (0.8 ms, every USE_EVERY-th round). The boot's warm phases (synthetic tokens) are nobody's traffic."""
        from flliper.srt import formhp_boot_window as bw

        if bw.host_booting():
            return
        used = np.take_along_axis(R > 0.0, np.argsort(-self.score(), axis=1), axis=1)
        any_ = used.any(axis=1)
        used[np.arange(used.shape[0]), used.shape[1] - 1 - used[:, ::-1].argmax(axis=1)] = False
        self.use += used
        self.looked += any_

    def seed(self, hist: np.ndarray, tokens: float) -> None:
        """The routing of a prompt just read, as PROMPT_ROWS rows of a decode that uses the experts as the prompt did."""
        if tokens > 0.0:
            per_row = np.minimum(np.asarray(hist, np.float64)[: self.short.shape[0], : self.short.shape[1]] / float(tokens), 1.0)
            self._mix(1.0 - (1.0 - per_row) ** ROUND_ROWS, min(PROMPT_ROWS, float(tokens)))

    def score(self) -> np.ndarray:
        """The share of the rounds; an average that has not seen its span yet is one over what it has seen. READ ONLY: every exchange of a scan ranks by the same one."""
        if self._score is None:
            self._score = sum((a * (w / (1.0 - 0.5 ** (self.rows / half))) for a, (half, w) in ((self.short, SHORT), (self.long, LONG))), 0.0)
        return self._score


def of(ex: Any, make: bool = False) -> Optional[Recent]:
    r = ex.__dict__.get("_ram_recent") if hasattr(ex, "__dict__") else None
    if r is None and make:
        r = ex.__dict__["_ram_recent"] = Recent(int(ex.L), int(ex.E))
    return r


def dump_use(ex: Any, beside: str) -> str:
    """What the rounds used, for the next boot's plan (the heat dump's thread, formhp_swap_cascade.HeatRecorder). -> the file written, "" = none. Never raises."""
    try:
        from flliper.srt import formhp_layer_slots as ls

        r = of(ex)
        if r is None or not beside or not ls.slot_use_on() or not int(r.looked.min()):
            return ""
        use, looked = r.use.copy(), r.looked.copy()
        out = ls.write_slot_use(ls.slot_use_path(beside), use, looked)
        T = np.asarray(ex.tables.tier_of)
        k = np.minimum((T != TIER_CPU).sum(axis=1), use.shape[1] - 1)
        logger.info("FORMHP-SLOT-USE rounds=%d cold_beyond_first=%.1f a round with this boot's places a layer [%d..%d], as the ranks have it; %s", int(looked.min()),
                    float(sum(use[l, int(k[l]):].sum() / float(looked[l]) for l in range(use.shape[0]))), int(k.min()), int(k.max()),
                    f"written for the next boot's plan: {out}" if out else "the last boot's file stays, this one has seen too little")
        return out
    except Exception as exc:  # noqa: BLE001 -- the next boot plans by the file it has
        logger.warning("FORMHP-SLOT-USE not written (%s: %s)", type(exc).__name__, exc)
        return ""


def name() -> str:
    return "looks" if str(os.environ.get(RULE_ENV, "") or "mix").strip().lower() == "looks" else "mix"


def _on(env: str) -> bool:
    return str(os.environ.get(env, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def recent_on() -> bool:
    """``FLLIPER_FORMHP_RAM_LOOKS=0``: neither rule, the long heat decides, as before."""
    return _on("FLLIPER_FORMHP_RAM_LOOKS")


def xchg_v100_on() -> bool:
    """``FLLIPER_FORMHP_XCHG_V100`` (default ON): the V100 members exchange experts with the host's RAM as the 3080s do. At the boot their arenas get the buffer rows the plan bought
    (formhp_construct.v100_buffer_rows); at every scan 0 leaves them out: they keep the experts they hold."""
    return _on(XCHG_V100_ENV)


def margin() -> float:
    try:
        return float(os.environ.get(MARGIN_ENV, "") or MARGIN)
    except ValueError:
        return MARGIN


def rank(ex: Any, looks: Optional[np.ndarray], heat: np.ndarray, looks_margin: float) -> Optional[Rank]:
    """The rank in force for the scan, None = no counters yet (the caller's long heat decides, as before)."""
    L, E = heat.shape
    r = of(ex)
    if r is not None:
        r.asked = True
    if name() == "mix" and r is not None and r.rows > 0.0 and r.short.shape[0] >= L and r.short.shape[1] >= E:
        s = np.ascontiguousarray(r.score()[:L, :E])
        return Rank(s, s, margin(), "mix")
    if looks is None:
        return None
    return Rank(looks + 0.5 * heat / (float(np.max(heat)) + 1.0), np.ascontiguousarray(looks), float(looks_margin), "looks")


def verdict_numpy(score: np.ndarray, test: np.ndarray, T: np.ndarray, movable: np.ndarray, codes: Sequence[int], open_: np.ndarray, margin_: Any,
                  cpu: int = TIER_CPU) -> Tuple[np.ndarray, np.ndarray]:
    """(hot, cold) int32 [L, cards]: the expert in RAM each card takes now (-1 = none) and the card's least one (-1 = no movable expert). The cards choose in the order of ``codes``, only where
    ``open_`` [L, cards] says so; an expert goes to one card."""
    T, L = np.asarray(T), int(np.shape(T)[0])
    ar, U = np.arange(L), len(codes)
    hot, cold = np.full((L, U), -1, np.int32), np.full((L, U), -1, np.int32)
    ram = np.where(np.asarray(movable) & (T == int(cpu)), score, -np.inf)
    ok = margin_ if callable(margin_) else (lambda h, c: h >= c + float(margin_))
    for u, t in enumerate(codes):
        on = np.asarray(movable) & (T == int(t))
        c = np.where(on, score, np.inf).argmin(axis=1)
        has = on.any(axis=1)
        cold[has, u] = c[has]
        h = ram.argmax(axis=1)
        go = has & np.asarray(open_[:, u], bool) & (ram[ar, h] > -np.inf)
        go[go] = ok(test[ar[go], h[go]], test[ar[go], c[go]])
        hot[go, u] = h[go]
        ram[ar[go], h[go]] = -np.inf
    return hot, cold


def verdict(score: np.ndarray, test: np.ndarray, T: np.ndarray, movable: np.ndarray, codes: Sequence[int], open_: np.ndarray, margin_: Any,
            cpu: int = TIER_CPU) -> Tuple[np.ndarray, np.ndarray]:
    """:func:`verdict_numpy` in one native call where the library is there (formhp_promo: built once, on its own thread)."""
    lib = PM._native_lib() if (PM.native_on() and not callable(margin_)) else None
    T = np.asarray(T)
    L, E = T.shape
    if lib is not None and T.dtype in (np.uint8, np.int8) and 0 < len(codes) <= 16 and all(0 <= int(c) <= 127 for c in (*codes, cpu)) \
            and (not T.size or int(T.max()) <= 127):
        a = [np.ascontiguousarray(score, np.float64), np.ascontiguousarray(test, np.float64), np.ascontiguousarray(T.view(np.int8)),
             np.ascontiguousarray(movable, np.bool_), np.asarray(codes, np.int32), np.ascontiguousarray(open_, np.bool_)]
        hot, cold = np.empty((L, len(codes)), np.int32), np.empty((L, len(codes)), np.int32)
        p = PM._addr
        if int(lib.formhp_ram_pick(p(a[0]), p(a[1]), p(a[2]), p(a[3]), L, E, p(a[4]), len(codes), int(cpu), p(a[5]), float(margin_), p(hot), p(cold))) == 0:
            return hot, cold
    return verdict_numpy(score, test, T, movable, codes, open_, margin_, cpu)
