"""formhp-pf2b-runner-1108 PF2b REGIONS PER EPISODE -- the LEASE of the regions' VRAM: a thin seam between the episode's region opener and the
ONE place that decides VRAM (= the Hauptverteiler,
formhp_vram_haus.BOSS, desk/formhp-vramboss-1109).

    lender = lender_for(booking, episode=e)
    res = lender.lend({card: mib}, rows=W, why=...)     # ONE decision for every TP card, all or nothing -- before any rank allocates (the
                                                         # 3080 processes only allocate what the host's LEND record granted them)
    lender.give_back(why)                                # after the regions are freed (END sent / the episode never left the host)

The lender behind the seam (Hauptverteiler rule: ONE pass need per account -- a card with a stage AND a region is asked ONCE with the sum):
  * the 5090 (card 0): an EXTRA of the running episode (formhp_pf2b_book.add_host_extra) -- the chunk room's own ask adds it. A pass_start /
    regions_lend on the 5090 would replace the chunk room's pass need, and its return would give back the chunk room's whole room. ``via=host-extra``;
  * a STAGE card (the episode's booking holds its pass): the region is INSIDE that one ask (formhp_pf2b_exec._book folds the region's layout
    bytes into the stage need through formhp_pf2b_book.begin -> BOSS.book_episode; ``Booking.region_mib``) -- checked here, ``via=booking``,
    returned by the booking's own end (BOSS.episode_end);
  * every other TP card (an owner without a stage of its own: its request window for the foreign stage senders): ``BOSS.regions_lend(episode,
    {card: (account, MiB)}, rows)`` (consumer pf2b-regions, all cards in one decision, Posten pf2b_regionen) / ``BOSS.regions_return(episode)``,
    ``via=boss``. Hauptverteiler off (FLLIPER_FORMHP_VRAMBOSS=0) or a card without a real account: per card ``pass_start(Ask("pf2b-regions",
    need, min=need))`` / ``pass_end(False)`` (``via=haus``), all or nothing by hand.
No household for a card -> a named refusal (the episode runs today's path).

EFFECT: one ``FORMHP-PF2B-LEASE episode=<e> ... cards=<card>:lend=<MiB>@<ms>,hold=<ms>,ack=<ms>,release=<ms>,give_back=<ms>;...`` line per
episode (:class:`LeaseLog`), the ON line at the first lend, FEATURE-EFFECT ``pf2b-lease`` (MiB x s held per episode -- the boot regions held
their whole size for the whole run).
"""

from __future__ import annotations

import dataclasses
import logging
import time
from typing import Any, Callable, Dict, List, Mapping, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-LEASE"
FE_NAME = "pf2b-lease"
CONSUMER = "pf2b-regions"           # = formhp_vram_haus.Hauptverteiler.regions_lend's consumer
HOST_CARD = 0


@dataclasses.dataclass
class Lease:
    card: int
    mib: float
    ok: bool
    reason: str
    via: str                 # "host-extra" | "booking" | "boss" | "haus"
    ms: float = 0.0
    returned: bool = False


@dataclasses.dataclass
class LendResult:
    ok: bool
    leases: Dict[int, Lease]
    reason: str
    ms: float = 0.0


class RegionLender:
    """Today's lender (module docstring). ``booking`` = the episode's formhp_pf2b_book.Booking; ``haus_get`` / ``boss`` injectable (tests)."""

    name = "vramboss"

    def __init__(self, booking: Any = None, *, episode: int = 0, haus_get: Optional[Callable[[int], Any]] = None, boss: Any = None):
        self.booking, self.episode = booking, int(episode)
        self._get, self._boss = haus_get, boss
        self.leases: Dict[int, Lease] = {}
        self.boss_lent = False

    def _haus(self, card: int) -> Any:
        if self._get is not None:
            return self._get(int(card))
        from flliper.srt import formhp_pf2b_book as _pb

        return _pb._haus_get()(int(card))

    def _boss_or_none(self, accounts: Mapping[int, Any]) -> Any:
        if self._boss is not None:
            return self._boss
        try:
            from flliper.srt import formhp_vram_haus as _vh
        except Exception:  # noqa: BLE001
            return None
        if not _vh.boss_on() or not all(isinstance(a, _vh.Haushalt) for a in accounts.values()):
            return None
        return _vh.BOSS

    def lend(self, mib_by_card: Mapping[int, float], *, rows: int = 0, why: str = "") -> LendResult:
        t0 = time.perf_counter()
        need = {int(c): max(0.0, float(m)) for c, m in mib_by_card.items() if float(m) > 0.0}
        b = self.booking
        grants = dict(getattr(b, "grants", {}) or {}) if b is not None else {}
        covered = dict(getattr(b, "region_mib", {}) or {}) if b is not None else {}
        out: Dict[int, Lease] = {}
        # 1) stage cards: inside the booking's one ask
        for c in sorted(need):
            if c == HOST_CARD or c not in grants:
                continue
            cov = float(covered.get(c, 0.0))
            ok = bool(getattr(grants[c], "ok", True)) and cov + 0.5 >= need[c]
            out[c] = Lease(c, need[c], ok, (f"inside the episode's stage booking ({cov:.1f} MiB region share)" if ok else
                                            f"the stage booking of card {c} carries {cov:.1f} MiB of the region's {need[c]:.1f} MiB"), "booking")
            if not ok:
                return self._refuse(out, out[c].reason, t0)
        # 2) every other TP card except the host: one decision of the Hauptverteiler (or per card by hand)
        rest = {c: m for c, m in need.items() if c != HOST_CARD and c not in grants}
        if rest:
            accs = {c: self._haus(c) for c in rest}
            missing = [c for c, a in accs.items() if a is None]
            if missing:
                return self._refuse(out, f"card {','.join(map(str, missing))}: no VRAM household (regions are lent only through it)", t0)
            boss = self._boss_or_none(accs)
            if boss is not None:
                ok, gr, bwhy = boss.regions_lend(self.episode, {c: (accs[c], rest[c]) for c in rest}, rows=int(rows))
                if not ok:
                    return self._refuse(out, f"Hauptverteiler refused the regions: {bwhy}", t0)
                self.boss_lent = True
                for c in rest:
                    out[c] = Lease(c, rest[c], True, f"Hauptverteiler regions_lend ({getattr(gr.get(c), 'reason', '-')})", "boss")
            else:
                from flliper.srt import formhp_vram_haus as _vh

                taken: List[int] = []
                for c in sorted(rest):
                    g = accs[c].pass_start(_vh.Ask(CONSUMER, rest[c], min_mib=rest[c], need_src="layout", rows=int(rows)))
                    taken.append(c)
                    if not g.ok:
                        for t in taken:
                            accs[t].pass_end(False, why=f"{CONSUMER} refused (all or nothing)")
                        return self._refuse(out, f"card {c}: household refused {rest[c]:.1f} MiB ({g.reason})", t0)
                    out[c] = Lease(c, rest[c], True, f"household ({g.reason})", "haus")
        # 3) the host: an extra of the running episode
        if HOST_CARD in need:
            from flliper.srt import formhp_pf2b_book as _pb

            _pb.add_host_extra(need[HOST_CARD])
            out[HOST_CARD] = Lease(HOST_CARD, need[HOST_CARD], True, "extra of the running episode (the chunk room's ask adds it)",
                                   "host-extra")
        ms = (time.perf_counter() - t0) * 1e3
        for ls in out.values():
            ls.ms = ms
        self.leases.update(out)
        return LendResult(True, out, f"lent ({why})" if why else "lent", ms)

    def _refuse(self, out: Dict[int, Lease], why: str, t0: float) -> LendResult:
        return LendResult(False, {}, why, (time.perf_counter() - t0) * 1e3)

    def give_back(self, why: str, keep: Optional[Mapping[int, str]] = None, objs: Optional[Mapping[int, Any]] = None) -> Dict[int, float]:
        """Every lease of the episode back (the regions are freed) -> card: ms. Never raises (named). ``keep`` = {card: why} (review M3): the regions
        of those cards were NOT freed (their drain / fence failed) -- they stay held for the rest of the boot as NAMED items (the Hauptverteiler's
        ``keep_region``, the host's ``formhp_pf2b_book.keep_host_region``) and are never lent out again; every other lease goes back."""
        done: Dict[int, float] = {}
        live = {c: ls for c, ls in self.leases.items() if not ls.returned}
        keep = dict(keep or {})
        if not live:
            return done
        t0 = time.perf_counter()
        try:
            boss_k = self._boss if self._boss is not None else __import__("flliper.srt.formhp_vram_haus", fromlist=["BOSS"]).BOSS
            for c, kwhy in sorted(keep.items()):
                ls = live.get(int(c))
                if ls is None:
                    continue
                logger.error("%s episode=%d card=%d: region of %.1f MiB KEPT (%s) -- stays held for the rest of the boot, a named item, never reused",
                             MARK, self.episode, int(c), ls.mib, kwhy)
                if ls.via == "host-extra":
                    from flliper.srt import formhp_pf2b_book as _pb

                    _pb.add_host_extra(-ls.mib)               # the live extra of the episode drops, the kept item below carries the region
                kr = getattr(boss_k, "keep_region", None)
                if kr is not None:
                    kr(self.episode, int(c), ls.mib, kwhy, (objs or {}).get(int(c)))       # ONE named item in the Hauptverteiler (all cards, the 5090 too)
            if self.boss_lent:
                boss = self._boss if self._boss is not None else __import__("flliper.srt.formhp_vram_haus", fromlist=["BOSS"]).BOSS
                boss.regions_return(self.episode, why=f"{why}")
                self.boss_lent = False
            for c, ls in sorted(live.items()):
                if int(c) in keep and ls.via == "host-extra":
                    ls.returned = True          # moved to the kept ledger above: the live extra drops, the kept item stays
                if ls.via == "haus" and int(c) in keep:
                    ls.returned = True          # the account's pass stays accounted by the measured free; named by the line above
                    continue
                if ls.via == "haus":
                    a = self._haus(c)
                    if a is not None:
                        a.pass_end(False, why=f"{CONSUMER} back: {why}")
                elif ls.via == "host-extra":
                    from flliper.srt import formhp_pf2b_book as _pb

                    if not ls.returned:
                        _pb.add_host_extra(-ls.mib)
                # via booking: the booking's own end returns the card (formhp_pf2b_book.end -> BOSS.episode_end) -- nothing twice here
                ls.returned = True
        except Exception as exc:  # noqa: BLE001 -- named; the leases stay marked so nothing is given back twice
            logger.warning("%s episode=%d give_back failed: %s: %s", MARK, self.episode, type(exc).__name__, exc)
            for ls in live.values():
                ls.returned = True
        ms = (time.perf_counter() - t0) * 1e3
        for c in live:
            done[c] = ms
        return done


_LENDER: Dict[str, Any] = {"factory": None}


def register_lender(factory: Optional[Callable[..., Any]]) -> None:
    """Another decider registers ``factory(booking, episode=, haus_get=)`` -> an object with ``lend`` / ``give_back`` (None = RegionLender)."""
    _LENDER["factory"] = factory


def lender_for(booking: Any = None, *, episode: int = 0, haus_get: Optional[Callable[[int], Any]] = None) -> Any:
    f = _LENDER["factory"]
    if f is not None:
        return f(booking, episode=episode, haus_get=haus_get)
    return RegionLender(booking, episode=episode, haus_get=haus_get)


_ON = [False]


def on_line(lender: Any) -> None:
    if _ON[0]:
        return
    _ON[0] = True
    logger.info("%s ON lender=%s: the PF2b regions open PER EPISODE (ARM phase) out of a lease of the central VRAM decider and go back at the "
                "episode's end -- nothing is held between episodes (formhp_pf2b_epreg)", MARK, getattr(lender, "name", type(lender).__name__))


class LeaseLog:
    """The per-episode record: per card the lend (MiB, decision ms), hold (alloc + export + holds, ms), ack (LEND sent -> acked, ms), release
    (region freed, ms) and give_back (ms) -- one line at :meth:`line`."""

    def __init__(self, episode: int):
        self.episode = int(episode)
        self.cards: Dict[int, Dict[str, Any]] = {}
        self.t_first: Optional[float] = None
        self.t_last: Optional[float] = None

    def note(self, card: int, ev: str, ms: float, mib: Optional[float] = None) -> None:
        d = self.cards.setdefault(int(card), {})
        d[ev] = float(ms)
        if mib is not None:
            d["mib"] = float(mib)
        now = time.monotonic()
        if self.t_first is None:
            self.t_first = now
        if ev in ("release", "give_back"):
            self.t_last = now

    def held_mib_s(self) -> float:
        if self.t_first is None:
            return 0.0
        dt = max(0.0, (self.t_last or time.monotonic()) - self.t_first)
        return sum(float(d.get("mib", 0.0)) for d in self.cards.values()) * dt

    def line(self, why: str = "") -> str:
        parts = []
        for c in sorted(self.cards):
            d = self.cards[c]
            evs = [f"lend={d.get('mib', 0.0):.1f}MiB@{d.get('lend', 0.0):.1f}ms"]
            for ev in ("hold", "ack", "release", "give_back"):
                evs.append(f"{ev}={d[ev]:.1f}ms" if ev in d else f"{ev}=-")
            parts.append(f"{c}:" + ",".join(evs))
        total = sum(float(d.get("mib", 0.0)) for d in self.cards.values())
        return (f"{MARK} episode={self.episode} mib_total={total:.1f} held_mib_s={self.held_mib_s():.1f} cards={';'.join(parts) or '-'}"
                f" why={why or '-'}")


def effect(log: LeaseLog) -> None:
    """FEATURE-EFFECT pf2b-lease: MiB x s per episode (the boot regions held their full size for the whole run)."""
    try:
        from flliper.srt import feature_effect as fe

        fe.register(FE_NAME, "region_mib_s_per_episode", 0.0, None, cost="lease_refusals", lower_is_better=True,
                    physics_src="layout_bytes")
        fe.observe(FE_NAME, log.held_mib_s())
        fe.count(FE_NAME, "episodes")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def reset_for_tests() -> None:
    _LENDER["factory"] = None
    _ON[0] = False


__all__ = ["Lease", "LendResult", "RegionLender", "LeaseLog", "register_lender", "lender_for", "effect", "MARK", "FE_NAME", "CONSUMER"]
