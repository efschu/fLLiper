"""FORMHP-LEND-VICTIMS (formhp-f2-1107): where the victims of every host-slot grow went -- a free place of an external partner, or the CPU
tier -- and WHY the CPU when it did.

Boot 230v5m (bs1): ``FORMHP-KVELASTIC grow ... demoted=1281 (standby=1281)``, COLD-SOURCE cold_lk 29 per round of which reserve_lk
28 -- the lend victims of the chunk room / the KV stage landed on RESERVE rows of the CPU tier and the decode paid cold lookups for them,
while the external partners' VRAM was free. Cause there: the partner seats were STATIC (``SWAP-STATIC-SEATS [4, 5]``, swaps=0: no swap
lane), so nothing can be placed on them at run time and ``formhp_v100_room`` was not wired. The order of this module's counterpart in the
elastic (``HostKvElastic.ahead_room_victims``): a victim goes to a free place of a partner WITH a swap lane first; the CPU RESERVE is the
fallback only.

One line per grow that demoted or moved victims (any ``why``: room, stage, standing): ``partner`` = victims that left the host tier for a
partner place since the previous grow (the cascade's room jobs, ``formhp_v100_room.STATS['out_moves']``; these are the ROOM target's moves
only -- stage and standing targets name no victims, by design), ``back`` = moves back since then, ``net`` = partner - back, ``cpu`` = victims
the grow demoted to the CPU tier; ``reason`` names why a victim went to the CPU. NOT counted: a ladder pair that put a victim on a partner
tier (the cascade does not count them; named limit). FEATURE-EFFECT ``lend-victims``: metric = CPU share of a grow's victims,
target 0. Silent without external partners (the 3-card form is untouched). Generic over partner cards: only "external partner seat",
"swap lane" and "free place" appear in the logic. Switch ``FLLIPER_FORMHP_LEND_VICTIMS`` (default on)."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-LEND-VICTIMS"
FE_NAME = "lend-victims"
ENV = "FLLIPER_FORMHP_LEND_VICTIMS"

#: the boot's partner topology: external seats, those with a swap lane, the static ones (no lane), the room job wired?
TOPO: Dict[str, Any] = {"external": (), "lane": (), "static": (), "room": False, "off": ""}
#: cumulative per boot, for the line and the FEATURE-EFFECT extras
STATS: Dict[str, int] = {"grows": 0, "partner": 0, "back": 0, "cpu": 0, "cpu_free_partner": 0,
                         # formhp-raumopfer-1109 R0 (F5): the old COARSE count (every CPU victim of a grow as soon as ANY layer had a free place), the EXACT one (per layer: sum of
                         # min(cpu victims of the layer, its free partner places), room grows only), and the stage / design grows' coarse count apart
                         "cpu_free_partner_coarse": 0, "cpu_free_partner_exact": 0, "cpu_free_partner_stage": 0}
#: formhp-nocpu-1108: the room job counters at the previous grow (``formhp_v100_room.STATS`` out_capped / out_dropped / out_kept) -- their deltas
#: decide the cause a grow names, not the bare size of the mailbox
_LAST: Dict[str, int] = {"out": 0, "back": 0, "capped": 0, "dropped": 0, "kept": 0}


def _flag(name: str, default: bool = True) -> bool:
    return str(os.environ.get(name, "1" if default else "0") or "").strip().lower() not in ("0", "false", "no", "off")


def enabled() -> bool:
    return _flag(ENV)


def reset_for_tests() -> None:
    TOPO.update(external=(), lane=(), static=(), room=False, off="")
    for k in STATS:
        STATS[k] = 0
    _LAST.update(out=0, back=0, capped=0, dropped=0, kept=0)
    GATE.update(refused={}, waits=0)
    BATCH.update(**{k: 0 for k in BATCH})
    for k in _BATCH_NOW:
        _BATCH_NOW[k] = 0
    _BATCH_OPEN["on"] = False


def set_topology(external: Sequence[int], lane: Sequence[int], *, room: bool, off: str = "") -> None:
    """Called once at construction: ``external`` = the external partner seats, ``lane`` = those that take swaps, ``room`` = the partner
    room job is wired (reserve + victims), ``off`` = why it is not (when external seats have a lane)."""
    ext = tuple(sorted(int(s) for s in external))
    ln = tuple(sorted(int(s) for s in lane if int(s) in ext))
    TOPO.update(external=ext, lane=ln, static=tuple(s for s in ext if s not in ln), room=bool(room), off=str(off or ""))


def driver_detail(drv: Any) -> Dict[str, int]:
    """What the cascade driver knows about the partner places right now (None driver / any failure: {}): layers under a NACK hold, the
    mailbox slots per job, the CPU rows pinned for prefill copies, the free places summed over the room tiers and their minimum per layer."""
    out: Dict[str, int] = {}
    if drv is None:
        return out
    try:
        import time as _t

        import numpy as np

        hold = getattr(getattr(drv, "executor", None), "v100_hold", None) or {}
        now = _t.monotonic()
        out["held_layers"] = len({int(l) for (l, _t2), until in hold.items() if until is not None and float(until) > now})
        out["mailbox_slots"] = int(getattr(getattr(drv, "mailbox", None), "slots", 0) or 0)
        out["pinned_rows"] = int(sum(len(r) for r in (getattr(drv, "pinned_cpu_rows", None) or {}).values()))
        try:  # formhp-nocpu-1108: a room job in flight at the grow (it commits after it)
            rjs = drv.room_job_state()
            out["room_inflight"] = int(bool(rjs.inflight))
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        lt = getattr(drv, "lend_tiers_live", None)   # formhp-opferkette-1110: the chain's tiers (3080 homes + V100 homes), not the V100 tiers alone
        tiers = tuple(lt()) if callable(lt) else tuple(getattr(drv, "room_tiers", ()) or ())
        if tiers:
            per = sum(np.asarray(drv._spare_counts(int(t))) for t in tiers)
            out["places_min_layer"] = int(np.min(per))
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    return out


def reason(places_left: Optional[int], topo: Optional[Mapping[str, Any]] = None, *, why: str = "room", cpu: int = 0,
           detail: Optional[Mapping[str, int]] = None, room_target: Optional[bool] = None) -> Tuple[str, str]:
    """``(kind, text)``: why a victim went to the CPU tier (pure; the order is the order of the causes). kind: config (nothing can be
    placed in this configuration), design (this kind of grow names no victims to the partners), physics (no free place left), gap
    (places were free: a NACK hold, the mailbox cap, or the grow decided before the room job moved them)."""
    t = TOPO if topo is None else topo
    d = detail or {}
    if not t["external"]:
        return "config", "no external partner"
    if not t["lane"]:
        return "config", (f"no swap lane: partner seat(s) {list(t['static'])} take no swaps (static, swaps=0) -- nothing can be placed on "
                          "them at run time")
    if not t["room"]:
        return "config", f"partner room job not wired ({t['off'] or 'off'})"
    # a grow is a room target's when the TARGET it served was one (a 'stage ...' grow under a pending prefill room names its victims to the
    # partners: its CPU victims are a gap, not a design); only without that information the why prefix decides
    is_room = bool(room_target) if room_target is not None else str(why).split(" ")[0] == "room"
    if not is_room:
        return "design", ("a grow that did not ask for the lane (the standing room, stage-running, stage-kvstream-top, room-partial, or "
                          "FLLIPER_FORMHP_GROW_LANE=0): its victims are not sent to the partners by design (no swap in the middle of a decode, "
                          "the reserve is the pending room's lend peak)")
    if places_left is not None and places_left <= 0:
        return "physics", "partner places full (0 free)"
    left = "?" if places_left is None else str(int(places_left))
    if int(d.get("held_layers", 0)) > 0:
        return "gap", f"{int(d['held_layers'])} layer(s) under a NACK hold / quarantine (a partner refused a LAND / PREPARE); {left} places free"
    # formhp-nocpu-1108 (boot 230v7m: 70 lines said "mailbox cap: 96 moves per job < N victims" for 49769 CPU victims while those grows' room jobs
    # had moved 505 in all, and only 4 of 47 'out' jobs ever carried a tier's 96): the cap is named only when a room job since the previous grow
    # really carried a tier's whole mailbox share (``room_capped``), never from the bare count
    if not _flag("FLLIPER_FORMHP_ROOM_KEEP_THROUGH_GROW"):   # review a3061ba07 (4): the old label with the switch off (A/B like for like)
        if int(d.get("mailbox_slots", 0)) > 0 and int(cpu) > int(d["mailbox_slots"]):
            return "gap", f"mailbox cap: {int(d['mailbox_slots'])} moves per job < {int(cpu)} victims; {left} places free"
    elif int(d.get("room_capped", 0)) > 0 and int(d.get("mailbox_slots", 0)) > 0:
        return "gap", (f"mailbox cap: {int(d['room_capped'])} room job(s) since the previous grow carried a tier's whole share of "
                       f"{int(d['mailbox_slots'])} moves per job, {int(cpu)} victims; {left} places free")
    if int(d.get("room_dropped", 0)) > 0:
        return "gap", (f"room job dropped: {int(d['room_dropped'])} room 'out' job(s) since the previous grow were dropped before their commit (a KV "
                       f"grow while the DOWN half was still staging, or a kept job that no longer fit); {left} places free")
    if int(d.get("room_inflight", 0)) > 0:
        return "gap", (f"room job in flight: the room 'out' job had not committed at the grow (it lands after it"
                       f"{'; kept through the grow' if int(d.get('room_kept', 0)) > 0 else ''}); {left} places free")
    if d.get("places_min_layer") is not None and int(d["places_min_layer"]) <= 0:
        return "physics", f"a layer of the grow has no free partner place (min per layer 0, {left} free in total)"
    pin = f"; {int(d['pinned_rows'])} CPU rows pinned for prefill copies" if int(d.get("pinned_rows", 0)) > 0 else ""
    return "gap", (f"decided at the grow before the room job moved them ({left} free partner place(s): target not predicted, job still "
                   f"staging or heat drift since the pick{pin})")


#: formhp-nocpu-1108: ``cpu_because`` -- the short key of a reason text (``reason`` / a lane note), by its leading words
_BECAUSE = (("no external partner", "no_partner"), ("no swap lane", "no_swap_lane"), ("partner room job not wired", "room_not_wired"),
            ("a grow that did not ask", "design"), ("partner places full", "no_free_place"), ("a layer of the grow has no free", "no_free_place_layer"),
            ("partner places above", "no_free_place"), ("no host victim", "no_host_victim"), ("mailbox cap", "room_job_capped"),
            ("room job dropped", "room_job_dropped"), ("room job in flight", "room_job_in_flight"), ("decided at the grow", "room_job_late"),
            ("this lend's room grow was refused once", "lane_refused_once"), ("no hold", "price_no_hold"), ("the stage hold has waited", "price_wait"),
            ("the swap cascade is disabled", "cascade_disabled"), ("defect_due_empty", "defect_due_empty"), ("a non-room cascade job is in flight", "foreign_job_in_flight"))


def because_key(kind: str, text: str) -> str:
    """formhp-nocpu-1108: the cause of a grow's CPU victims as one key (``cpu_because=`` on FORMHP-LEND-VICTIMS; '-' without CPU victims)."""
    if kind in ("-", "", None):
        return "-"
    t = str(text or "").strip()
    if "NACK hold" in t:
        return "nack_hold"
    for head, key in _BECAUSE:
        if t.startswith(head):
            return key
    return str(kind or "other")


def on_line() -> str:
    t = TOPO
    if not t["external"]:
        return ""
    nocpu = os.environ.get("FLLIPER_FORMHP_LEND_NOCPU", "1").strip().lower() not in ("0", "false", "off", "no", "")
    if t["lane"] and t["room"] and nocpu:
        # review lendnocpu-1108 F5: the ON line names the rule that holds (it said "refused once per lend / priced" under FLLIPER_FORMHP_LEND_NOCPU too)
        how = (f"swap lane on seat(s) {list(t['lane'])}: a ROOM's victims go to free partner places; the room grow WAITS for the room job's commit "
               "(no price, no once-per-lend cut, no victim budget, a foreign cascade job in flight is waited for; FLLIPER_FORMHP_LEND_NOCPU) and goes to "
               "the CPU RESERVE only when no partner place is free (physics) or a named stall net fired (gap; remembered until the next commit); a KV "
               "STAGE grow keeps its priced hold (FLLIPER_FORMHP_GROW_LANE); FORMHP-KVELASTIC LEND-NOCPU names each lend's wait")
        if t["static"]:
            how += f"; static seat(s) {list(t['static'])} take none"
    elif t["lane"]:
        how = (f"swap lane on seat(s) {list(t['lane'])}: a ROOM's victims go to free partner places first, the CPU RESERVE only as fallback "
               "(a KV STAGE grow waits for the lane and sends its victims there first, FLLIPER_FORMHP_GROW_LANE; a ROOM grow is refused once per lend; BOTH holds are "
               "PRICED -- a stage hold needs a measured end-to-end lane rate (launch -> commit of earlier room jobs), a room hold only happens when it does not "
               "narrow the chunk -- so until a rate is measured, and while chunks are narrower than the room, they are practically OFF (kind=price); the "
               "standing room keeps its victims on the CPU RESERVE by design; ladder pairs are not counted; the per-(layer, tier) caps above the "
               "room's share and the ring spares act only once the cascade passes VictimSet.caps to room_moves(caps_by_layer_tier=...) -- until "
               "then only the per-layer total of the named victims bounds them)" if t["room"] else
               f"swap lane on seat(s) {list(t['lane'])} but the room job is not wired ({t['off'] or 'off'}): every victim goes to the CPU "
               "RESERVE")
        if t["static"]:
            how += f"; static seat(s) {list(t['static'])} take none"
    else:
        how = (f"NO swap lane on any partner seat {list(t['static'])} (swaps=0): every victim goes to the CPU RESERVE and the decode pays "
               "cold lookups for it")
    how += ("; the victims follow the FIXED chain 3080 -> v100a -> v100b -> CPU (FORMHP-LEND-CASCADE: the 5090's coldest go to free 3080 homes, a full 3080 hands "
            "its coldest to the v100a over the relay, a full v100a its coldest to the v100b; never 5090 -> V100 directly)")
    return (f"{MARK} ON: external partner seats {list(t['external'])}; {how}; one line per grow with victims (partner / back / cpu / "
            f"reason); FEATURE-EFFECT {FE_NAME} metric = CPU share of a grow's victims, target 0, verdict AT_PHYSICS when the places are "
            f"full, NO_EFFECT in a configuration that cannot place or for a stage / standing grow by design ({ENV}=0 = off)")


BATCH_NAME = "room-batch"
BATCH: Dict[str, int] = {"return": 0, "mapup": 0, "blocked": 0, "batches": 0}
_BATCH_NOW: Dict[str, int] = {"return": 0, "mapup": 0, "blocked": 0}


_BATCH_OPEN: Dict[str, bool] = {"on": False}


def batch_open() -> None:
    """A room decision with rows still to prefill: a prefill batch is running (ChunkFit.room). Map-ups count only while one is."""
    _BATCH_OPEN["on"] = True


def batch_note(kind: str) -> None:
    """One room event inside the running prefill batch: a ``return`` (the room given back), a ``mapup`` (committed -- only INSIDE a prefill batch: a map-up of
    the hand-back's own fill or of a stage grow outside one is not the batch's), a ``blocked`` Paket-S hold decision."""
    if not (enabled() and kind in _BATCH_NOW):
        return
    if kind == "mapup" and not _BATCH_OPEN["on"]:
        return
    _BATCH_NOW[kind] += 1


def batch_end() -> None:
    """The prefill batch ended (no rows remain): FEATURE-EFFECT ``room-batch`` -- room returns per batch (target 1: at the batch end, before the decode),
    map-ups per batch, and the Paket-S "HOLD BLOCKED" decisions inside a batch (target 0). A batch with no room event books nothing."""
    _BATCH_OPEN["on"] = False
    if not enabled():
        return
    n = dict(_BATCH_NOW)
    for k in _BATCH_NOW:
        _BATCH_NOW[k] = 0
    if not any(n.values()):
        return
    try:
        from flliper.srt import feature_effect as fe

        fe.register(BATCH_NAME, "room_returns_per_prefill_batch", 1.0, 1.0, cost="three counters per room decision", lower_is_better=True,
                    physics_src="one give-back at the batch end, before the decode (prefill first, then decode)", verdict_fn=_batch_verdict)
        BATCH["batches"] += 1
        for k, v in n.items():
            BATCH[k] += v
        fe.observe(BATCH_NAME, float(n["return"]))
        fe.observe(BATCH_NAME, float(n["mapup"]), key="mapups")
        fe.observe(BATCH_NAME, float(n["blocked"]), key="blocked")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _batch_verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    from flliper.srt import feature_effect as fe

    m = f.samples.get("metric", [])
    mu = f.samples.get("mapups", [])
    bl = f.samples.get("blocked", [])
    extra = (f"batches={len(m)} returns_p50={fe.fmt(fe.pct(m, 0.5))} returns_p90={fe.fmt(fe.pct(m, 0.9))} returns_max={fe.fmt(max(m) if m else 0.0)} "
             f"mapups_p50={fe.fmt(fe.pct(mu, 0.5))} mapups_max={fe.fmt(max(mu) if mu else 0.0)} blocked_p50={fe.fmt(fe.pct(bl, 0.5))} "
             f"blocked_max={fe.fmt(max(bl) if bl else 0.0)} (target: 1 return per batch, 0 blocked inside it)")
    if not m:
        return "OK", "no room event in a finished prefill batch", extra
    if fe.pct(m, 0.9) > 1.0 or (bl and fe.pct(bl, 0.9) > 0.0):
        return "IMPL_GAP", (f"room given back {fe.fmt(fe.pct(m, 0.9))}x per batch (p90) / {fe.fmt(fe.pct(bl, 0.9) if bl else 0.0)} hold decisions blocked inside a batch"), extra
    return "OK", "one room return per prefill batch, no blocked hold inside it", extra


GATE_NAME = "room-gate"
GATE: Dict[str, Any] = {"refused": {}, "waits": 0}


def note_room_gate(*, refused: Optional[str] = None, wait_ms: Optional[float] = None, refusals: int = 0, reason: str = "",
                   abandoned: bool = False) -> None:
    """FEATURE-EFFECT ``room-gate`` (formhp-growlane-price-1107): metric = ``gate_wait_ms`` per room ask (refusal start -> the grow ran), target 0 ms,
    and the refusals by reason (ack / prepare / mapup / lane / copies / other). The fix-points: ``ack`` = the peers ack a table record only at their
    next round start (the cascade's ring / pair jobs and the give-back's own records keep one in flight), ``mapup`` = waited for now (the map-up's
    future completing is the event), ``lane`` = priced."""
    if not enabled():
        return
    try:
        from flliper.srt import feature_effect as fe

        fe.register(GATE_NAME, "gate_wait_ms_per_room_ask", 0.0, 0.0, cost="a counter per room decision", lower_is_better=True,
                    physics_src="a granted room needs no wait", verdict_fn=_gate_verdict)
        if abandoned:  # the prefill ended / the room was given back idle while the ask was refused: no gate_wait sample (it would measure a pause)
            GATE["abandoned"] = int(GATE.get("abandoned", 0)) + 1
            fe.count(GATE_NAME, "abandoned")
            return
        if refused is not None:
            GATE["refused"][refused] = int(GATE["refused"].get(refused, 0)) + 1
            fe.count(GATE_NAME, "r_" + str(refused))
        if wait_ms is not None:
            GATE["waits"] = int(GATE["waits"]) + 1
            fe.observe(GATE_NAME, float(wait_ms))
            fe.count(GATE_NAME, "asks_refused_first")
            fe.count(GATE_NAME, "w_" + str(reason or "other"), float(wait_ms))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _gate_verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    from flliper.srt import feature_effect as fe

    m = f.samples.get("metric", [])
    c = f.counters
    rs = ",".join(f"{k[2:]}:{int(v)}" for k, v in sorted(c.items()) if k.startswith("r_")) or "-"
    ws = ",".join(f"{k[2:]}:{fe.fmt(v)}" for k, v in sorted(c.items()) if k.startswith("w_")) or "-"
    extra = (f"abandoned={int(c.get('abandoned', 0))} room_asks_with_a_gate={len(m)} gate_wait_ms_p50={fe.fmt(fe.pct(m, 0.5))} p90={fe.fmt(fe.pct(m, 0.9))} max={fe.fmt(max(m) if m else 0.0)} "
             f"refusals_by_reason={rs} wait_ms_sum_by_reason={ws}")
    if not m and not any(k.startswith("r_") for k in c):
        return "OK", "no room refusal in the window", extra
    top = max(((int(v), k[2:]) for k, v in c.items() if k.startswith("r_")), default=(0, "?"))[1]
    if m and fe.pct(m, 0.9) > 0.0:
        return "IMPL_GAP", f"room asks waited at a gate (p90 {fe.fmt(fe.pct(m, 0.9))} ms); main reason: {top}", extra
    return "OK", "every refused room ask was granted at once on the retry", extra


def _verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    from flliper.srt import feature_effect as fe

    m = f.samples.get("metric", [])
    c = f.counters
    rs = ",".join(f"{k[2:]}:{int(v)}" for k, v in sorted(c.items()) if k.startswith("r_")) or "-"
    bs = ",".join(f"{k[2:]}:{int(v)}" for k, v in sorted(c.items()) if k.startswith("b_")) or "-"
    extra = (f"grows={len(m)} cpu_share_p50={fe.fmt(fe.pct(m, 0.5))} cpu_share_max={fe.fmt(max(m) if m else 0.0)} "
             f"partner_victims={int(c.get('partner', 0))} back={int(c.get('back', 0))} cpu_victims={int(c.get('cpu', 0))} "
             f"wait_ms_p50={fe.fmt(fe.pct(f.samples.get('wait_ms', []), 0.5))} wait_ms_p90={fe.fmt(fe.pct(f.samples.get('wait_ms', []), 0.9))} "
             f"wait_ms_max={fe.fmt(max(f.samples.get('wait_ms', [0.0])))} room_held_ms_p50={fe.fmt(fe.pct(f.samples.get('room_held_ms', []), 0.5))} "
             f"room_held_ms_max={fe.fmt(max(f.samples.get('room_held_ms', [0.0])))} (target 0) waits_p50={fe.fmt(fe.pct(f.samples.get('waits', []), 0.5))} "
             f"waits_p90={fe.fmt(fe.pct(f.samples.get('waits', []), 0.9))} "
             f"by_source=grow-wait:{int(c.get('src_grow-wait', 0))},room:{int(c.get('src_room', 0))},cpu:{int(c.get('src_cpu', 0))} "
             f"cpu_by_kind=config:{int(c.get('cpu_config', 0))},design:{int(c.get('cpu_design', 0))},price:{int(c.get('cpu_price', 0))},physics:{int(c.get('cpu_physics', 0))},"
             f"gap:{int(c.get('cpu_gap', 0))} cpu_reasons={rs} cpu_because={bs} cpu_victims_with_free_partner={int(c.get('cpu_free_partner', 0))} "
             f"(target 0) cpu_free_partner_exact={int(c.get('cpu_free_partner_exact', 0))} cpu_free_partner_coarse={int(c.get('cpu_free_partner_coarse', 0))} "
             f"total_cpu_victims_with_free_partner={STATS['cpu_free_partner']} total_partner={STATS['partner']} total_back={STATS['back']} "
             f"total_cpu={STATS['cpu']}")
    if not m:
        return "OK", "no grow with victims in the window", extra
    cpu = int(c.get("cpu", 0))
    if cpu == 0:
        return "OK", "every victim of the window went to a partner place", extra
    top = max(((int(v), k[2:]) for k, v in c.items() if k.startswith("r_")), default=(0, "?"))[1]
    if int(c.get("cpu_gap", 0)):
        return "IMPL_GAP", (f"{cpu} victim(s) went to the CPU tier (cold lookups in the decode), {int(c.get('cpu_gap', 0))} of them with a "
                            f"partner place free; main reason: {top}"), extra
    if int(c.get("cpu_physics", 0)):
        return "AT_PHYSICS", f"{cpu} victim(s) to the CPU tier: {top}", extra
    if int(c.get("cpu_config", 0)):
        return "NO_EFFECT", f"this configuration cannot place victims on a partner: {top} ({cpu} victim(s) to the CPU tier)", extra
    if int(c.get("cpu_price", 0)) and not int(c.get("cpu_design", 0)):
        return "NO_EFFECT", (f"by price: {int(c.get('cpu_price', 0))} victim(s) went to the CPU tier because holding the grow for the lane would have made the "
                             "prefill narrower or the waiting request wait longer (the prefill never waits)"), extra
    return "NO_EFFECT", (f"by design: a stage / standing grow's {cpu} victim(s) are not sent to the partners (no swap in the middle of a "
                         "decode, the reserve is the pending room's) -- no defect of the partner path"), extra


def _reg() -> None:
    from flliper.srt import feature_effect as fe

    fe.register(FE_NAME, "cpu_share_of_grow_victims", 0.0, 0.0, cost="a counter diff per grow",
                lower_is_better=True, physics_src="a free partner place costs no cold lookup", verdict_fn=_verdict)


def source_of(why: str, room_target: Optional[bool], lane_stat: Optional[Mapping[str, Any]], cpu: int, partner: int) -> str:
    """Where this grow's victims went (the dominant route): ``grow-wait`` = the stage grow waited for the lane (formhp-growlane-1107),
    ``room`` = a room target's out job, ``cpu`` = the CPU tier alone. NOT counted: ``ladder`` pairs (a host victim swapped with a colder
    partner expert, ``ladder_pairs`` -- it never uses a FREE home, so it cannot place a victim on an empty partner place; the cascade does not
    count them)."""
    if lane_stat is not None and partner > 0:
        return "grow-wait"
    if partner > 0 and (room_target or str(why).split(" ")[0] == "room"):
        return "room"
    return "cpu" if cpu > 0 and partner == 0 else ("room" if partner > 0 else "cpu")


def note_grow(demoted: int, why: str, *, standby: int = 0, converted: int = 0, places_left: Optional[int] = None,
              out_moves: int = 0, back_moves: int = 0, detail: Optional[Mapping[str, int]] = None,
              room_target: Optional[bool] = None, lane_stat: Optional[Mapping[str, Any]] = None,
              lane_note: Optional[Tuple[str, str]] = None, room_refusals: int = 0,
              cpu_by_layer: Optional[Mapping[int, int]] = None, places_by_layer: Optional[Mapping[int, int]] = None,
              places_def: str = "") -> Optional[str]:
    """One grow (``HostKvElastic._ahead_line``). ``demoted`` = victims the grow demoted to the CPU tier, ``out_moves`` / ``back_moves`` = the
    partner room jobs' cumulative moves (their deltas since the previous grow), ``places_left`` = free partner places now (None = no room
    job), ``detail`` = :func:`driver_detail`, ``room_target`` = the grow served a room target (None: the ``why`` prefix decides). Returns
    the line (tests)."""
    if not enabled() or not TOPO["external"]:
        return None
    since = max(0, int(out_moves) - _LAST["out"])
    # the moves of THIS grow's wait (lane_stat['moved']); without a wait the room jobs' moves since the previous grow
    partner = min(since, int(lane_stat["moved"])) if lane_stat is not None else since
    other = since - partner
    back = max(0, int(back_moves) - _LAST["back"])
    _LAST["out"], _LAST["back"] = int(out_moves), int(back_moves)
    cpu = int(demoted)
    try:  # formhp-nocpu-1108: the room job's causes since the previous grow (deltas of formhp_v100_room.STATS)
        from flliper.srt import formhp_v100_room as _vr

        vs = _vr.STATS
        deltas = {"room_capped": int(vs.get("out_capped", 0)) - _LAST["capped"], "room_dropped": int(vs.get("out_dropped", 0)) - _LAST["dropped"],
                  "room_kept": int(vs.get("out_kept", 0)) - _LAST["kept"]}
        _LAST["capped"], _LAST["dropped"], _LAST["kept"] = int(vs.get("out_capped", 0)), int(vs.get("out_dropped", 0)), int(vs.get("out_kept", 0))
    except Exception:  # noqa: BLE001 -- an instrument
        deltas = {}
    if partner + cpu == 0:
        return None
    share = cpu / float(partner + cpu)
    STATS["grows"] += 1
    STATS["partner"] += partner
    STATS["back"] += back
    STATS["cpu"] += cpu
    if cpu and lane_note is not None:  # the stage grow's own wait ended on an event and says why (kind none = no victim left -> a gap; price = held back by price)
        kind, why_cpu = ("gap" if lane_note[0] == "none" else lane_note[0]), lane_note[1]
    else:
        kind, why_cpu = (reason(places_left, why=why, cpu=cpu, detail={**dict(detail or {}), **deltas}, room_target=room_target) if cpu
                         else ("-", "-"))
    because = because_key(kind, why_cpu) if cpu else "-"
    # formhp-nocpu-1108: CPU victims while a partner place was free -- target 0
    if places_left is not None:
        try:  # formhp-vramhaus-1108 S2: the free partner places measured at this grow are the household's (Grant.to_partner / to_cpu)
            import sys as _sys

            _vh = _sys.modules.get("flliper.srt.formhp_vram_haus")
            _h = _vh.get(0) if _vh is not None else None
            if _h is not None:
                _h.measure(partner_free_places=int(places_left))
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    free_cpu = cpu if (cpu and places_left is not None and int(places_left) > 0) else 0
    coarse = free_cpu
    exact: Optional[int] = None
    if cpu_by_layer is not None and places_by_layer is not None:
        # formhp-raumopfer-1109 R0 (F5): an expert of layer l can only go to a home of layer l -- the CPU victims that had a free home IN THEIR LAYER
        exact = sum(min(int(n), int(places_by_layer.get(l, 0))) for l, n in cpu_by_layer.items())
    STATS["cpu_free_partner_coarse"] += coarse
    if exact is not None and str(why).split(" ")[0] == "room":
        free_cpu = exact                                 # the headline of a room grow is the exact count
        STATS["cpu_free_partner_exact"] += exact
    elif exact is not None:
        STATS["cpu_free_partner_stage"] += coarse        # stage / design grows are counted apart, not in the room target
        free_cpu = 0
    STATS["cpu_free_partner"] += free_cpu
    src = source_of(why, room_target, lane_stat, cpu, partner)
    wait = (f" waits={int(lane_stat['waits'])} wait_ms={float(lane_stat['wait_ms']):.0f} wait_victims={int(lane_stat['start'])}"
            if lane_stat is not None else "")
    d = detail or {}
    layer_min = d.get("places_min_layer")
    line = (f"{MARK} why={str(why).split(' ')[0] or '?'} victims={partner + cpu} partner={partner} back={back} net={partner - back} cpu={cpu} "
            f"(standby={int(standby)} converted={int(converted)}) cpu_share={share:.3f} free_partner_places="
            f"{'-' if places_left is None else int(places_left)} free_min_per_layer={'-' if layer_min is None else int(layer_min)} "
            f"{('other_moves=' + str(other) + ' ') if other else ''}"
            f"partner_first={partner} released={int(standby)} copied={int(converted)} cpu_victims_with_free_partner={STATS['cpu_free_partner']} "
            f"cpu_victims_any_layer_free={STATS['cpu_free_partner_coarse']} cpu_victims_with_free_partner_stage={STATS['cpu_free_partner_stage']} "
            f"{('places_def=' + places_def + ' ') if places_def else ''}"
            f"cpu_because={because} source={src}{wait} room_refusals_total={int(room_refusals)} kind={kind} reason={why_cpu}")
    logger.info("%s", line)
    try:   # formhp-opferkette-1110: stage 4 of the lend chain (3080 -> v100a -> v100b -> CPU): the CPU victims of this grow with the reason named above
        from flliper.srt import formhp_lend_cascade as _lc

        _lc.note_grow(partner, cpu, kind, why_cpu)
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    try:
        from flliper.srt import feature_effect as fe

        _reg()
        fe.observe(FE_NAME, share)
        fe.count(FE_NAME, "partner", float(partner))
        fe.count(FE_NAME, "back", float(back))
        fe.count(FE_NAME, "cpu", float(cpu))
        fe.count(FE_NAME, "src_" + src, float(partner + cpu))
        if lane_stat is not None:  # M3 / M4: the wait of this grow (TTFT against cold lookups) and its retries
            fe.observe(FE_NAME, float(lane_stat["wait_ms"]), key="wait_ms")
            fe.observe(FE_NAME, float(lane_stat["waits"]), key="waits")
            if str(why).startswith("room"):  # the target of the lane work: 0 ms of prefill held for it
                fe.observe(FE_NAME, float(lane_stat["wait_ms"]), key="room_held_ms")
        if free_cpu:
            fe.count(FE_NAME, "cpu_free_partner", float(free_cpu))
        if exact is not None:   # formhp-raumopfer-1109 R0: the exact count and the old coarse one side by side (the comparison with 7xa)
            fe.count(FE_NAME, "cpu_free_partner_exact", float(exact))
        if coarse:
            fe.count(FE_NAME, "cpu_free_partner_coarse", float(coarse))
        if cpu:
            fe.count(FE_NAME, "b_" + because, float(cpu))
            fe.count(FE_NAME, "cpu_" + kind, float(cpu))
            fe.count(FE_NAME, "r_" + why_cpu.split(":")[0].split(" (")[0].split(";")[0][:48])
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    return line
