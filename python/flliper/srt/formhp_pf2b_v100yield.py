# SPDX-License-Identifier: Apache-2.0
"""formhp_pf2b_v100yield -- formhp-pf2b-v100yield-1126 (246): the residents of a V100's lent tail YIELD for one PF2b episode and come home at its end.

A V100 stage with an attention layer needs 2.3-2.7 GiB more than the card has free ("VRAMBOSS ev=peer_room_lend card=3 kept_layers=0 mib=2740"); the room is
the tail of the card's expert rows. Until here the tail was EMPTIED through the cascade: a 'peer-out' job moved its experts to other cards / the CPU, the
tables changed, a 'peer-back' job brought them home after the episode. Z1D47 (23560943f2), the cut with an attention layer on each V100:
"V100-ROOM job=1769 peer-out: 233 move(s)" of a tail of 1090 experts (one job = the mailbox's slots), "SWAP-PEER seat=2 job=1769 prepare n=193 ... ms=534.4
... gbps=1.00", "SWAP job=1769 dropped in staging_down for a FORMHP-KVELASTIC grow", and "episode=1 refused: ... the V100 rooms were not lent within 4
forwards [... tier 4: out-launched job=1769 moved=233 tail=1090, tier 5: out-launched job=1770 moved=206 tail=941 ...]" -- every episode of that cut, ten
jobs a room at 1 GB/s against an episode of 20-40 s.

The plan of 22.11. says what an episode may take, and the decision of 25.11. on the
V100, the way. So no expert
MOVES for an episode's room -- the 3080's form ("SWITCH place ... no table changed; the rows' own experts come back"):

  * the LEND carries the mark ``formhp_peer_rows.YIELD_ROWS_MARK``: the card RELEASES the residents of the lent tail itself (``V100Ingest.release_many``:
    ``g2l = -1``, the slots free, the arena's granules back to the driver) and lends the tail -- milliseconds, no byte leaves the card;
  * the RETURN brings every one of them home into ITS slot from the card's own form copies (``FormStore.get_many``: the ring in host RAM, the 1Cat form
    file behind it; ``ingest_form`` + ``publish`` -- the calls of formhp_pf2b_v100pool (144) and of every heat-exchange LAND), then acks;
  * the host's tables never change: between the LEND and the RETURN's ack no forward of today's path and no decode round may run. The LEND therefore goes
    out with the layer-bound placement (``LayerSwap.place_begin``), and the swap stays ``RETURNING`` until every tier is home -- the gates that hold a
    forward while a 3080's lent layers are out (formhp_pf2b_lbswap.ensure_back, DfRun.offer / .switch) hold it for the V100's residents too, and end by
    name past ``FLLIPER_FORMHP_PF2B_LB_UNLEND_S`` instead of answering with experts that are not there.

Switch ``FLLIPER_FORMHP_PF2B_V100_YIELD`` (default ON; 0 = the cascade empties the tail as before). The card says in its geometry (``"yield": 1``) that it
can; without that word the host keeps the old way.

Two halves, one file: :class:`TailYield` runs in the V100's process (handed to ``formhp_peer_rows.ReleaseLend.yielder``), the functions below it on the
host (scheduler thread)."""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-V100YIELD"
ON_ENV = "FLLIPER_FORMHP_PF2B_V100_YIELD"
#: (249) default ON: the form copies of residents that left are pre-read into the form store's ring during the episode (0 = read at the way home)
PREFETCH_ENV = "FLLIPER_FORMHP_PF2B_V100_YIELD_PREFETCH"
LIVE = 2                                    # formhp_arena_1cat's slot state of a published expert
#: records asked of the form store in one ``get_many`` (formhp_pf2b_v100pool.BATCH: well below the smallest ring)
BATCH = 64

#: HOST: tier -> monotonic time its yield LEND went out (one dict truth test while no tier is away)
AWAY: Dict[int, float] = {}
STATS: Dict[str, Any] = {"go": 0, "tiers": 0, "home": 0, "home_ms": 0.0, "home_ms_max": 0.0, "lost": 0}


#: (251) default ON: the residents come home in groups whose slots are backed in one call (``V100Ingest.ingest_form_many``); 0 = one by one
MANY_ENV = "FLLIPER_FORMHP_PF2B_V100_YIELD_HOME_MANY"
#: (313) default ON: the way home OVERLAPS its parts -- the next groups' records are read in the background while a group is written, and a
#: group's ring slots go back behind its copies' event instead of a wait for the card after every group; 0 = read, write, wait, group by group
OVERLAP_ENV = "FLLIPER_FORMHP_PF2B_V100_YIELD_HOME_OVERLAP"
#: (313) groups whose records are read ahead of the group being written
HOME_AHEAD = 3
#: (314) seconds within which the LENDs of the tail's layers belong to ONE episode (its stage layers are asked into the ring once)
AHEAD_AGAIN_S = 3.0


def home_overlap_on() -> bool:
    return str(os.environ.get(OVERLAP_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


#: formhp-pf2b-v100home-stream-1128 (320): the way home's copies run on the card's own landing stream (default on; 0 = on the calling
#: thread's current stream, as before)
HOME_STREAM_ENV = "FLLIPER_FORMHP_PF2B_V100_YIELD_HOME_STREAM"


def home_stream_on() -> bool:
    return str(os.environ.get(HOME_STREAM_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _many_on() -> bool:
    return os.environ.get(MANY_ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def on() -> bool:
    """``FLLIPER_FORMHP_PF2B_V100_YIELD`` (default ON)."""
    return os.environ.get(ON_ENV, "1").strip().lower() not in ("0", "false", "off", "no")


class YieldLost(RuntimeError):
    """Residents of a V100's tail are not home and cannot be brought home: a forward of today's path would compute without them (named end)."""


# ----------------------------------------------------------------------------------------------------------------------------------------------
# the V100's process
# ----------------------------------------------------------------------------------------------------------------------------------------------
class TailYield:
    """The card's two steps over its own ingest and form store. ``form_fn()`` -> the 1Cat ``FormStore`` (None: no form file attached -- nothing yields)."""

    def __init__(self, ing: Any, form_fn: Callable[[], Any], dev: Any = None, log: Optional[Callable[[str], None]] = None):
        self.ing, self.form_fn, self.dev = ing, form_fn, dev
        self.log = log or (lambda m: logger.info("%s", m))
        self.split: Dict[str, float] = {}
        self.prefetched = 0                       # (249) reads the form store started for residents that left (its ring: pinned memory for the way home)
        #: (320) -> the card's own landing stream (the arena io's: set by the seat's builder); None = the calling thread's current stream
        self.stream_fn: Optional[Callable[[], Any]] = None
        self._lstream_said = False

    def why_not(self, layer: int, occ: Sequence[Tuple[int, int, int]]) -> Optional[str]:
        """None = every resident of ``occ`` ([(slot, state, expert)]) has a way home: a record in the form store. Lists and dict reads only."""
        form = self.form_fn()
        if form is None:
            return "no 1Cat form store is attached to this card's arena (the residents have no form copy to come home from)"
        sup = getattr(self.ing, "form_supported", None)
        if callable(sup) and not sup():
            return "this arena's form takes no form copies (grouped)"
        miss = [int(e) for _s, _st, e in occ if not form.has(int(layer), int(e))]
        if miss:
            return f"the form store has no record of {len(miss)} of them (layer {int(layer)} expert(s) {miss[:4]})"
        return None

    def leave(self, layer: int, occ: Sequence[Tuple[int, int, int]]) -> int:
        """The residents give their slots up (``release_many``: all-or-nothing on its checks). -> how many.

        (249) Their form copies are asked into the form store's ring AT ONCE, in the background (``FormStore.prefetch``, formhp-formprefetch-1117: "the
        caller never waits"): the way home at the episode's end then copies from pinned memory instead of reading ~2.6 MiB a resident from the form
        file while the host waits for the RETURN's ack. As many as the ring takes (its own limit); the rest is read at the way home, as before."""
        es = [int(e) for _s, _st, e in occ]
        if es:
            self.ing.release_many(int(layer), es)
            self._prefetch(int(layer), es)
        return len(es)

    def _prefetch(self, layer: int, es: Sequence[int]) -> None:
        if os.environ.get(PREFETCH_ENV, "1").strip().lower() in ("0", "false", "off", "no"):
            return
        if self._stage_ahead():
            return
        try:
            fn = getattr(self.form_fn(), "prefetch", None)
            if callable(fn):
                self.prefetched += int(fn([(int(layer), int(e)) for e in es]) or 0)
        except Exception as exc:  # noqa: BLE001 -- an optimisation: the way home reads what the ring does not hold
            self.log(f"{MARK} the residents' form copies were not pre-read (layer {int(layer)}: {type(exc).__name__}: {str(exc)[:120]}) -- read at the way home")

    def _stage_ahead(self) -> bool:
        """formhp-pf2b-v100fixed-ahead-1128 (314): the card builds stage layers for THIS episode from the form store (``ahead_keys_fn``, set by the
        member's wiring: the layers of its cut that do not stand for good) -- their records are what the ring is needed for NOW: they are asked into
        it at the LEND, once an episode, instead of the leaving residents' records. -> True = that way (the residents' pre-read is left out).

        Z1D81, v100b: the residents left at :25-:27 ("YIELD: 2860 resident(s) ... pre-reads started"), the ARM read its three layers'
        1536 records behind them ("stage: experts whole 2613") through the same 775-slot ring -- the residents' pre-reads took the file's readers
        first and were pushed out again before the way home ("records read 3229" there all the same). With (313) the way home reads ahead by
        itself. Only with (313) on; a card without such layers pre-reads its residents as before ((249))."""
        fn = getattr(self, "ahead_keys_fn", None)
        if not callable(fn) or not home_overlap_on():
            return False
        try:
            keys = list(fn() or ())
        except Exception:  # noqa: BLE001 -- unknown: the residents' pre-read, as before
            return False
        if not keys:
            return False
        now = time.monotonic()
        if now - float(getattr(self, "_ahead_at", -1e18)) < AHEAD_AGAIN_S:
            return True                      # this episode's LEND asked already (one call a layer of the tail)
        self._ahead_at = now
        try:
            pre = getattr(self.form_fn(), "prefetch", None)
            if callable(pre):
                self.ahead_started = int(getattr(self, "ahead_started", 0)) + int(pre(keys) or 0)
        except Exception as exc:  # noqa: BLE001 -- an optimisation: the ARM reads what the ring does not hold
            self.log(f"{MARK} the episode's stage layers were not pre-read at the LEND ({type(exc).__name__}: {str(exc)[:120]}) -- read at the ARM")
        return True

    def _landing_stream(self) -> Any:
        """formhp-pf2b-v100home-stream-1128 (320): the stream the way home's copies run on -- the card's OWN landing stream (the arena io's, as
        every landing of the swap and the ARM's layer build use it: formhp_pf2b_compute_1cat.lb_pool_routed (158)), or None = the calling
        thread's current stream (the switch off, no such stream on this seat).

        The lend thread never set a stream: its current stream is CUDA's LEGACY DEFAULT stream, on which a copy runs inside the call. Z1D83
        / Z1D84, every episode: v100b "YIELD HOME: 2882-2997 resident(s) ... [records read 214-462 | rows written 5611-5914 | waited for the
        card 19 ms" = 7.9 GiB in 5.9 s, v100a "1739-1822 ... rows written 3289-3511" = 4.7 GiB in 3.5 s -- both cards 1.3 GiB/s on links
        that carry 3.3 (x4) and 6.5 GiB/s (x8), the records in pinned memory ("FORMHP-FORMSTORE OPEN 1cat-nvfp4 ... pinned=1"), nothing left
        to wait for behind the calls. The same finding as (158), there for the ARM: "0.82 GiB/s through the x16 link and 1.08 GiB/s through
        the x4 one (the slower link the faster: not the link) ... against 3.2 / 6.7 GB/s of the swap's own form landing on its stream"."""
        if not home_stream_on():
            return None
        fn = self.stream_fn
        if not callable(fn):
            return None
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 -- named once: the thread's stream, as before
            if not self._lstream_said:
                self._lstream_said = True
                self.log(f"{MARK} the card's landing stream could not be had ({type(exc).__name__}: {str(exc)[:120]}) -- the way home copies on the "
                         "calling thread's stream, as before")
            return None

    def _sync(self) -> None:
        st = self._landing_stream()
        if st is not None:
            try:
                st.synchronize()                                       # (320) the copies of the way home
            except Exception:  # noqa: BLE001 -- the thread's stream below
                pass
        try:
            import torch

            if self.dev is not None and getattr(torch.device(self.dev), "type", "cpu") == "cuda":
                torch.cuda.current_stream(self.dev).synchronize()      # THIS thread's stream only (formhp_pf2b_v100pool._sync: never the whole device)
        except ImportError:
            pass

    def _event(self) -> Any:
        """(313) an event behind what the copies' stream carries now (the group's copies; (320): the landing stream), or None off a card."""
        try:
            import torch

            if self.dev is not None and getattr(torch.device(self.dev), "type", "cpu") == "cuda":
                st = self._landing_stream()
                ev = torch.cuda.Event()
                ev.record(st if st is not None else torch.cuda.current_stream(self.dev))
                return ev
        except Exception:  # noqa: BLE001 -- no event: the caller waits for the card, as before
            pass
        return None

    def home(self, away: Mapping[int, Sequence[Tuple[int, int, int]]]) -> Tuple[Dict[int, int], str]:
        """Every resident of ``away`` ({layer: [(slot, state, expert)]}) back into ITS slot, published where it was, in the lists' order. A failure stops
        the way: -> ({layer: how many of its list are home}, why not or ''). Every copy is through before this returns (the caller acks then).

        formhp-pf2b-v100home-overlap-1128 (313). Z1D81 (a12e156008) 28.11., every episode of the cut 24|4|8|4|8 alike: "YIELD HOME: 2860
        resident(s) of 41 layer(s) back in their slots in 10432.4 ms [records read 3229 | rows written 5045 | waited for the card 2152 ms" on v100b
        (v100a: 1747 in 5707.5 ms [2319 | 3155 | 229]) -- read a group of 64 from the form file, write it, WAIT for the card, the next group; the
        host's decode stood until "the residents of V100 tier(s) [4, 5] are home (44638 ms after their LEND". The three parts ran one behind the
        other although none needs the other's resource (the file's readers, this thread, the bus). Now: while a group is written the records of
        the next ``HOME_AHEAD`` groups are read in the background (``FormStore.prefetch``; what is still to come is KEPT in the ring meanwhile, so
        a read's victim is a record that is home already, never one that is next), a group's ring slots go back behind its copies' event
        (``release_after``) and the card is waited for ONCE, at the end. ``FLLIPER_FORMHP_PF2B_V100_YIELD_HOME_OVERLAP=0`` = the way of before."""
        form = self.form_fn()
        done: Dict[int, int] = {int(l): 0 for l in away}
        if form is None:
            return done, "no 1Cat form store is attached"
        rd = ig = sy = pub = 0.0
        why = ""
        _st0 = self._ing_ms()                              # (318) the arena's own two clocks before the way
        _gr0 = self._granule_ms()                          # (321) ... and the driver calls of a newly backed granule
        groups: List[Tuple[int, List[Tuple[int, int, int]]]] = []
        for l in sorted(away):
            items = [tuple(int(x) for x in o) for o in away[l]]
            groups += [(int(l), items[i: i + BATCH]) for i in range(0, len(items), BATCH)]
        over = home_overlap_on()
        lst = self._landing_stream()                       # (320) the card's own landing stream for every copy of the way
        pre_fn = getattr(form, "prefetch", None) if over else None
        rel_after = getattr(form, "release_after", None) if over else None
        set_keep = getattr(form, "set_keep", None) if callable(pre_fn) else None
        keep0 = frozenset(getattr(form, "keep", frozenset()) or ()) if callable(set_keep) else frozenset()
        left = [(l_, e) for l_, part_ in groups for _s, _st, e in part_]          # the keys still to come, in the way's order
        pre_n = waits = 0
        try:
            for gi, (l, part) in enumerate(groups):
                if callable(pre_fn):
                    try:
                        # what is still to come stays in the ring; the next groups are read while this one is written
                        if callable(set_keep):
                            set_keep(keep0 | frozenset(left))
                        nxt = [(l_, e) for l_, part_ in groups[gi + 1: gi + 1 + HOME_AHEAD] for _s, _st, e in part_]
                        if nxt:
                            pre_n += int(pre_fn(nxt, limit=len(nxt)) or 0)
                    except Exception as exc:  # noqa: BLE001 -- an optimisation: the group's own read serves what is not there
                        pre_fn = None
                        self.log(f"{MARK} the way home reads group by group from here (the read ahead failed: {type(exc).__name__}: {str(exc)[:120]})")
                left = left[len(part):]
                t0 = time.perf_counter()
                recs = form.get_many([(int(l), e) for _s, _st, e in part])
                t1 = time.perf_counter()
                rd += t1 - t0
                n_ok = 0
                try:
                    miss = [e for (_s, _st, e), rec in zip(part, recs) if rec is None]
                    if miss:
                        raise YieldLost(f"the form store has no record of layer {int(l)} expert(s) {miss[:4]}")
                    many = getattr(self.ing, "ingest_form_many", None) if _many_on() else None
                    if callable(many):         # (251) the batch's slots are backed in ONE call: all of it lands, or none of it
                        if lst is not None:
                            many(int(l), [(e, slot, form.views(rec)) for (slot, _st, e), rec in zip(part, recs)], stream=lst)
                        else:
                            many(int(l), [(e, slot, form.views(rec)) for (slot, _st, e), rec in zip(part, recs)])
                        _tp = time.perf_counter()
                        for slot, st, e in part:
                            if st == LIVE:
                                self.ing.publish(int(l), e)
                        pub += time.perf_counter() - _tp
                        n_ok = len(part)
                    else:
                        for (slot, st, e), rec in zip(part, recs):
                            self.ing.ingest_form(int(l), e, form.views(rec), slot=slot)
                            if st == LIVE:
                                self.ing.publish(int(l), e)
                            n_ok += 1
                except Exception as exc:  # noqa: BLE001 -- named; what is home stays home, the rest is asked again
                    why = f"layer {int(l)}: {type(exc).__name__}: {str(exc)[:200]}"
                finally:
                    t2 = time.perf_counter()
                    ig += t2 - t1
                    ev = self._event() if (callable(rel_after) and not why) else None
                    if ev is None:
                        self._sync()                       # the way of before (off a card: nothing to wait for)
                        waits += 1
                        sy += time.perf_counter() - t2
                    for (_slot, _st, e), rec in zip(part, recs):
                        if rec is None:
                            continue
                        if ev is not None:
                            rel_after(int(l), e, ev)       # (313) the slot goes back when the group's copies have read it
                        else:
                            form.release_now(int(l), e)
                done[int(l)] += n_ok
                if why:
                    break
        finally:
            t3 = time.perf_counter()
            self._sync()                                   # every copy of the way is through before the caller acks
            sy += time.perf_counter() - t3
            if callable(set_keep):
                try:
                    set_keep(keep0)
                except Exception:  # noqa: BLE001 -- the keep of before could not be put back: named, the residents are home all the same
                    self.log(f"{MARK} the form ring's keep set could not be put back after the way home")
        _st1 = self._ing_ms()
        _gr1 = self._granule_ms()
        self.split = {"read_ms": rd * 1e3, "ingest_ms": ig * 1e3, "sync_ms": sy * 1e3, "ahead": int(pre_n), "waits": int(waits) + 1,
                      "overlap": int(bool(over)), "claim_ms": _st1[0] - _st0[0], "copy_ms": _st1[1] - _st0[1], "publish_ms": pub * 1e3,
                      "own_stream": int(lst is not None), "granules": {k: _gr1.get(k, 0.0) - _gr0.get(k, 0.0) for k in _gr1}}
        return done, why

    def _granule_ms(self) -> Dict[str, float]:
        """formhp-pf2b-homesplit-1128 (321): the running clocks of what backing a granule costs on this card -- {n, create, unsink, map, access}
        (the arena's driver calls: mem_cache/kv_vmm_backing.commit_span) + {commit, zero} (the ledger: layers/moe/formhp_arena_vmm). {} where
        the card's library keeps none."""
        try:
            vm = getattr(getattr(self.ing, "x", None), "vmm", None)
            out = {k: float(v) for k, v in (getattr(getattr(vm, "arena", None), "span_ms", None) or {}).items()}
            led = getattr(vm, "ledger", None)
            if led is not None:
                out["commit"], out["zero"] = float(getattr(led, "ms_commit", 0.0)), float(getattr(led, "ms_zero", 0.0))
            return out
        except Exception:  # noqa: BLE001 -- an instrument
            return {}

    def _granule_text(self) -> str:
        g = (self.split or {}).get("granules") or {}
        if not g or not g.get("n"):
            return ""
        # kv-vmm-extentindex-1129 (370): what the four driver calls leave of the ledger's commit clock is the arena's own list work (Z1E15,
        # v100a: 1.67-1.79 s of 4.2 s, three sorts of the whole extent list per granule); 'create' holds one free-memory read per granule.
        book = g.get("commit", 0.0) - (g.get("create", 0.0) + g.get("unsink", 0.0) + g.get("map", 0.0) + g.get("access", 0.0))
        return (f"; {int(g.get('n', 0))} granule(s) newly backed: create {g.get('create', 0.0):.0f} | unsink {g.get('unsink', 0.0):.0f} | map "
                f"{g.get('map', 0.0):.0f} | access {g.get('access', 0.0):.0f} | zero fill {g.get('zero', 0.0):.0f} ms; (370) the arena's own "
                f"list work {max(book, 0.0):.0f} ms, of 'create' {g.get('probe', 0.0):.0f} ms reading the card's free memory")

    def _ing_ms(self) -> Tuple[float, float]:
        """formhp-pf2b-homesplit-1128 (318): the arena's running clocks (ms backing slots, ms issuing copies) -- (0, 0) where it keeps none."""
        try:
            st = getattr(self.ing, "stats", None) or {}
            return float(st.get("form_claim_ms", 0.0) or 0.0), float(st.get("form_copy_ms", 0.0) or 0.0)
        except Exception:  # noqa: BLE001 -- an instrument
            return 0.0, 0.0

    def split_line(self) -> str:
        sp = self.split or {}
        # (318) Z1D83 (f057efae99) v100b: "2997 resident(s) ... [records read 462 | rows written 5914 | waited for the card 19 ms" --
        # 7.9 GiB in 5.9 s = 1.3 GiB/s on a 3.3 GiB/s link, the same rate on v100a's wider one: not the bus. Which part of the writing it is
        # (the driver backing the slots' granules, the copy calls, the publishing) no line said.
        return (f"records read {sp.get('read_ms', 0.0):.0f} | rows written {sp.get('ingest_ms', 0.0):.0f} (backing the slots "
                f"{sp.get('claim_ms', 0.0):.0f} + issuing the copies {sp.get('copy_ms', 0.0):.0f} + publishing {sp.get('publish_ms', 0.0):.0f}{self._granule_text()}) | "
                f"waited for the card {sp.get('sync_ms', 0.0):.0f} ms; (320) copies on the card's own landing stream={int(sp.get('own_stream', 0))}; "
                f"pre-reads started this boot {int(self.prefetched)}; (313) overlap={int(sp.get('overlap', 0))}: {int(sp.get('ahead', 0))} record(s) "
                f"read ahead on the way, {int(sp.get('waits', 0))} wait(s) for the card; (314) stage-layer records asked at the LENDs this boot "
                f"{int(getattr(self, 'ahead_started', 0))}")


# ----------------------------------------------------------------------------------------------------------------------------------------------
# the host (scheduler thread)
# ----------------------------------------------------------------------------------------------------------------------------------------------
def go(driver: Any, episode: int = 0) -> List[int]:
    """The episode's point of no return for today's path (the layer-bound placement begins): the yield LEND of every V100 tier that waits for it goes
    out. -> the tiers. No driver / no waiting tier: []."""
    fn = getattr(driver, "peer_room_yield_go", None)
    if not callable(fn):
        return []
    tiers = [int(t) for t in fn() or ()]
    if tiers:
        now = time.monotonic()
        for t in tiers:
            AWAY[t] = now
        STATS["go"] += 1
        STATS["tiers"] += len(tiers)
        logger.info("%s episode=%d: the tail residents of V100 tier(s) %s yield for the episode -- the LEND went out with the placement (released on the "
                    "card, home from its form copies at the RETURN; no cascade job, no table changes, the forwards of today's path wait until they are "
                    "home)", MARK, int(episode), tiers)
    return tiers


def away(driver: Any) -> List[int]:
    """The V100 tiers whose residents are (or may be) away: a yield LEND on the wire / lent / a RETURN on its way."""
    fn = getattr(driver, "peer_room_yield_away", None)
    return [int(t) for t in fn() or ()] if callable(fn) else []


def lost_why() -> str:
    """'' or why a card's residents cannot come home (the card said so at a refused LEND): formhp_peer_rows.HOST_YIELD_LOST."""
    import sys as _sys

    rows = _sys.modules.get("flliper.srt.formhp_peer_rows")
    lost = getattr(rows, "HOST_YIELD_LOST", None) if rows is not None else None
    return "; ".join(f"card {int(c)}: {w}" for c, w in sorted(lost.items())) if lost else ""


def step_home(driver: Any, why: str) -> List[int]:
    """ONE step of the way home (never waits): a lent tier's RETURN is sent, a sent record's ack is read. -> the tiers still away ([]: everyone is home;
    ``AWAY`` is cleared, the wait is said once). Raises :class:`YieldLost` when a card reported residents it cannot bring home."""
    lw = lost_why()
    if lw:
        STATS["lost"] += 1
        raise YieldLost(f"{MARK}: residents of a V100's tail are NOT home and the card cannot bring them home ({lw}) -- a forward of today's path "
                        f"({why}) would compute without them: ended by name instead of a wrong answer")
    fn = getattr(driver, "peer_room_yield_step", None)
    left = [int(t) for t in fn(True, str(why)) or ()] if callable(fn) else []
    if not left and AWAY:
        ms = (time.monotonic() - min(AWAY.values())) * 1e3
        tiers = sorted(AWAY)
        AWAY.clear()
        STATS["home"] += 1
        STATS["home_ms"] += ms
        STATS["home_ms_max"] = max(float(STATS["home_ms_max"]), ms)
        logger.info("%s the residents of V100 tier(s) %s are home (%.0f ms after their LEND; %s) -- today's path may run", MARK, tiers, ms, why)
    return left


#: formhp-pf2b-bootroom-1128 (307): THIS process's card -- its yielder and ingest, registered where the tier builds the yielder (formhp_onecat_tier._yield_attach)
CARD: Dict[str, Any] = {}
BOOT_ROOM_ENV = "FLLIPER_FORMHP_PF2B_V100_BOOT_ROOM"
#: bytes one resident gives back (512 records of 2 764 880 B = 1350.04 MiB a layer, formhp_plan (193)); the release is re-measured by the caller
PER_EXPERT_B = 2764880
BOOT_STATS: Dict[str, float] = {"rooms": 0, "residents": 0, "home_ms": 0.0}


def boot_room_on() -> bool:
    """``FLLIPER_FORMHP_PF2B_V100_BOOT_ROOM`` (default ON): the boot capture of a V100 stage takes the room it lacks from the card's own residents (they come
    home right behind the capture); 0 = the capture is refused when the card's free bytes do not hold it, as before (307)."""
    return str(os.environ.get(BOOT_ROOM_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def register_card(yielder: Any, ing: Any) -> None:
    CARD.update(yielder=yielder, ing=ing)


def boot_room(lack_bytes: int, log: Optional[Callable[[str], None]] = None, per_expert_bytes: Optional[int] = None) -> Dict[int, List[Tuple[int, int, int]]]:
    """formhp-pf2b-bootroom-1128 (307), (and 25.11.).
    Z1D79 + g25ur38: "BOOT-CAPTURE-VRAM check: stage needs 4202 MiB ..., free 4421 MiB / 4439 MiB, near-OOM floor 400 MiB ->
    REFUSED" on the v100b -- the card held 3425 residents (9.0 GiB), the stage with its attention layer fits a 16 GiB card easily. A larger stage post
    freed 18 MiB: "free arena rows are backed only when an expert lands", the post only shrinks the headroom, never the residents that already landed.
    An EPISODE takes its room from the tail's residents ((246): released on the card, home from its own form copies); the capture at the boot did not.

    The same step for the capture: the residents in the HIGHEST occupied slots of every layer -- one more slot a layer per round until ``lack_bytes`` are
    covered -- give their slots up (``TailYield.leave``), each only with a way home (``why_not``). -> {layer: [(slot, state, expert)]} of the ones that
    left ({}: nobody did -- switch off, no yielder on this card, a resident without a form copy; named). The caller brings them home (:func:`boot_home`)."""
    lg = log or (lambda m: logger.info("%s", m))
    per_expert_bytes = int(per_expert_bytes or PER_EXPERT_B)
    y, ing = CARD.get("yielder"), CARD.get("ing")
    if not boot_room_on() or int(lack_bytes) <= 0:
        return {}
    if y is None or ing is None:
        lg(f"{MARK} BOOT-ROOM: this card has no yielder (no 1Cat form store on its arena / {ON_ENV}=0) -- the capture's refusal stands")
        return {}
    try:
        _cap = ing.cap                                   # per layer: a mapping (the raw arena) or a sequence
        caps = {int(l): int(_cap[l]) for l in (_cap.keys() if hasattr(_cap, "keys") else range(len(_cap)))}
    except Exception as exc:  # noqa: BLE001
        lg(f"{MARK} BOOT-ROOM: the arena's layer caps are not readable ({type(exc).__name__}: {exc}) -- the capture's refusal stands")
        return {}
    want = -(-int(lack_bytes) // max(1, int(per_expert_bytes)))
    occ_all = {l: [tuple(int(x) for x in o) for o in ing.tail_occupancy(l, 0, caps[l])] for l in sorted(caps) if caps[l] > 0}
    depth, pick = 0, {}
    deepest = max((len(v) for v in occ_all.values()), default=0)
    while depth < deepest:
        depth += 1
        pick = {l: v[-depth:] for l, v in occ_all.items() if v}
        if sum(len(v) for v in pick.values()) >= want:
            break
    n = sum(len(v) for v in pick.values())
    if n < want:
        lg(f"{MARK} BOOT-ROOM: the card holds {n} resident(s), the capture lacks {int(lack_bytes) >> 20} MiB = {want} -- the capture's refusal stands")
        return {}
    for l, occ in sorted(pick.items()):
        why = y.why_not(l, occ)
        if why is not None:
            lg(f"{MARK} BOOT-ROOM: layer {l}: the {len(occ)} resident(s) in its highest slots cannot yield -- {why}; nobody left, the capture's refusal stands")
            return {}
    left: Dict[int, List[Tuple[int, int, int]]] = {}
    try:
        for l, occ in sorted(pick.items()):
            y.leave(l, occ)
            left[l] = list(occ)
            # the freed slots are LENT until their residents are home: no LAND of the heat exchange may pick one meanwhile (the episode's lend does the same)
            ing.lend_tail(l, min(o[0] for o in occ), caps[l])
    except Exception as exc:  # noqa: BLE001 -- named; what left comes home, the refusal stands
        lg(f"{MARK} BOOT-ROOM: the residents could not leave ({type(exc).__name__}: {str(exc)[:160]}) -- {sum(len(v) for v in left.values())} that had left come home")
        why = boot_home(left, lg)
        if why:
            raise YieldLost(f"{MARK} BOOT-ROOM: residents that left for the boot capture are NOT home ({why})") from exc
        return {}
    BOOT_STATS["rooms"] += 1
    BOOT_STATS["residents"] += n
    lg(f"{MARK} BOOT-ROOM: {n} resident(s) of the card's highest slots ({depth} a layer, {len(pick)} layer(s)) gave their slots up for the boot capture "
       f"(it lacked {int(lack_bytes) >> 20} MiB; ~{n * int(per_expert_bytes) >> 20} MiB back) -- they come home from the card's form copies behind the capture "
       f"({BOOT_ROOM_ENV}=0 = the refusal, as before; formhp-pf2b-bootroom-1128)")
    return pick


def boot_home(away: Mapping[int, Sequence[Tuple[int, int, int]]], log: Optional[Callable[[str], None]] = None) -> str:
    """(307) every resident :func:`boot_room` sent away back into ITS slot. -> '' or why not (the caller ends the rank's start by name: a card that
    serves without its residents answers wrong)."""
    lg = log or (lambda m: logger.info("%s", m))
    if not away:
        return ""
    y, ing = CARD.get("yielder"), CARD.get("ing")
    if y is None or ing is None:
        return "the card's yielder is gone"
    t0 = time.perf_counter()
    for l, occ in away.items():                     # their slots were LENT for the capture: FREE again, then each resident lands in ITS slot
        if occ:
            ing.return_tail(int(l), min(int(o[0]) for o in occ), int(ing.cap[int(l)]))
    done, why = y.home(away)
    ms = (time.perf_counter() - t0) * 1e3
    BOOT_STATS["home_ms"] += ms
    n, total = sum(int(v) for v in done.values()), sum(len(v) for v in away.values())
    if why or n != total:
        return f"{n} of {total} resident(s) are home after {ms:.0f} ms: {why or 'the rest was not brought home'}"
    lg(f"{MARK} BOOT-ROOM: the {total} resident(s) are home ({ms:.0f} ms behind the capture; {getattr(y, 'split_line', lambda: '')()})")
    return ""


def reset_for_tests() -> None:
    CARD.clear()
    BOOT_STATS.update({"rooms": 0, "residents": 0, "home_ms": 0.0})
    AWAY.clear()
    STATS.update({"go": 0, "tiers": 0, "home": 0, "home_ms": 0.0, "home_ms_max": 0.0, "lost": 0})
