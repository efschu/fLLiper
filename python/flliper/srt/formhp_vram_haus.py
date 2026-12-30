# SPDX-License-Identifier: Apache-2.0
"""formhp-vramhaus-1108 FORMHP-VRAMHAUS: EIN zentraler VRAM-Haushalt je Karte (zuerst die 5090 = Host/Decode-Besitzer).

Entwurf und Migrationsplan.


WAS DER HAUSHALT IST
  Eine Instanz je Karte entscheidet, wem der VRAM gehört. Sie kennt die Besitzer (Expertenplätze, Raum, KV, Pass-Transient,
  Pass-Pool, Staging, Reserve, Grundboden) mit GEMESSENEN Größen. Die Bücher führt weiter FORMHP-VRAMLEDGER
  (``formhp_vram_ledger.CardLedger``); der Haushalt ist die Entscheidungsschicht darauf, kein zweites Buch.

REGEL (verbindlich)
  * Was der laufende Pass nicht nachweislich braucht, gehört Decode/Experten.
  * Raum = gemessener Pass-Bedarf - frei über der Planlinie - gemessene freie Bytes des gehaltenen Pass-Pools (vorzeichenbehaftet:
    ein Überschuss geht beim Pass-Start zurück).
  * Pass-Ende: Rückgabe. Stehen bleibt der Raum nur bis zum nächsten Scheduler-Ereignis, und nur wenn der nächste Pass schon
    zugelassen ist (Prefill wartet, Kette offen, kein Decode seither): dessen Pass-Start bemisst ihn neu (Überschuss zurück); ein
    Decode-Batch (``decode_break``), ein Ereignis ohne Pass oder ein Anfrage-Ende geben ihn sofort zurück. Kein Preis, kein Seed,
    keine Frist.
  * Leih-Opfer nie auf die CPU, solange ein VRAM-Platz (eigene Karte oder Partner) frei ist (Stufe S2 setzt das in der Opferwahl
    durch; hier steht es als Entscheidung ``to_partner``/``to_cpu`` in der Antwort).
  * Planlinie (1 GB frei) = Planziel, zur Laufzeit weich; hart nur der Grundboden (near-OOM 400 + OOM-Schritt; die Reserve
    ist im gemessenen "frei" des Hosts schon abgezogen).
  * A promise counts for every other decision from the moment it is given, also where the memory is taken later (24.12.2026). The driver's
    free figure alone never suffices: what was promised and is still to come is taken off it, or the promise is withdrawn first.

NICHT-BLOCKIEREND (Punkte 1-5)
  (1) Der Decode ruft den Haushalt NIE: kein Import im Rundenpfad, kein Lock, keine Rundengrenz-Pause. Dieses Modul fasst kein Gerät
      an; Geräteänderungen laufen über die bestehenden Wege (Post-Op am Rundenkopf, eigene Ströme).
  (2) Der Prefill wartet nur, wo es physikalisch nötig ist: ``Grant.wait`` nennt das physische Ereignis ("victims-moved"),
      ``Grant.max_wait_ms`` die gemessene Obergrenze; nie auf Buchhaltung, Messung, Logging.
  (3) Keine neue Kopplung Decode<->Prefill: der Haushalt hält keinen Zustand, auf den eine Seite wartet.
  (4) Antworten sind O(1) aus einem unveränderlichen Host-Spiegel (``Snapshot``, gelesen ohne Lock). Der eigene Lock wird nur
      nicht-blockierend genommen (``acquire(blocking=False)``); ist er belegt, antwortet die Entscheidung aus dem letzten Spiegel und
      bucht nichts (``stale_answers``).
  (5) Zeilen gehen über eine Warteschlange an einen Hintergrund-Thread: ein hängender Log-Handler hält keine Entscheidung auf.

EREIGNISSE (nur hier wird entschieden; nie Takt/Poll, nie im Rundenpfad)
  pass_start(Ask) -> Grant        Pass-Start (Verbraucher CHUNK-ROOM; künftig PF2b-Stufen, S-E5, KVELASTIC)
  room_landed(mib)                was der Raum nach dem Grow/der Rückgabe wirklich hält (gemessen)
  pass_end(next_admitted)         Pass-Ende: zurück, oder bis zum nächsten Ereignis stehen (nur bei zugelassenem nächsten Pass)
  decode_break()                  ein Decode-Batch wird gebaut, während der Raum steht: sofort zurück
  request_end(aborted)            Anfrage-Ende/-Abbruch -- API; im Betrieb ohne Aufrufer (review A4): die Ein-Ereignis-Regel gibt einen Raum ohne Pass
                                  beim nächsten Rundentick zurück
  swap_commit(...)                Swap-Commit -- API; im Betrieb misst note_relocation am Commit (Ziel, Dauer, Prefill-Kosten) und die Partnerplätze
                                  kommen aus lend_victims.note_grow
  room_refused / ring             S2: physische Ablehnung -> Prefill hält (Landeglocke, Frist), Quittung / Map-up / Opfer läuten
  measure(...) / note_idle(...)   Messwerte (entscheiden nichts)

INSTRUMENTE
  * eine Zeile je Ereignis: ``FORMHP-VRAMHAUS card=N ev=... vorher={...} nachher={...} frei=.. entscheidung=.. grund=..``
  * FEATURE-EFFECT ``vram-haushalt`` (feature_effect_lines.vram_haushalt): frei liegender VRAM über der Planlinie (MiB·s je Minute),
    während Decode-Runden neben verliehenem Raum liefen (kalt: die Opfer rechnen auf CPU/Partner), und gehaltener Raum nach
    Pass-Ende (MiB·s je Minute).

Schalter ``FLLIPER_FORMHP_VRAMHAUS`` (Vorgabe AN); 0 = die alten Stellen entscheiden wie vorher (Rückfall/Bisekt).
"""

from __future__ import annotations

import logging
import math
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Tuple

logger = logging.getLogger(__name__)

#: qwen-uebertrag-1223: a partner card that said no to a room (its victims have no home) is not asked for one of that size again within this many seconds -- the Qwen's second start of 23.12.
#: asked for the same hopeless room at every wide pass, 140 times and more, a tail plan on the scheduler thread each
PEER_ROOM_AGAIN_S = 10.0

MARK = "FORMHP-VRAMHAUS"
#: formhp-return-after-pass-1111: seconds between two RELEND-COST lines
RELEND_LINE_S = 30.0
MIB = 1 << 20
#: qwen-1223: ticks a give stays behind the short pass it let past: the one after the launch (the overlap loop hands the first token out behind it), and one for a pass that was launched a round later
PASS_FIRST_TICKS = 2
#: The one hard physical line (= formhp_vram_ledger.NEAR_OOM_MIB)
NEAR_OOM_MIB = 400
#: the planning target (a plan target, soft at runtime) when the consumer names none
PLAN_FREE_MIB = 1024
#: a free reading older than this is not used for a decision (CHUNK-FIT measures at every pass start; the ledger watch every 250 ms)
FREE_FRESH_S = 5.0

# owner kinds -- every byte of the card belongs to one of them (+ free)
EXPERTS = "experts"          # expert slots on this card (KVELASTIC arena rows), the elastic owner the room lends from
ROOM = "room"                # expert slots lent to the prefill (their bytes are free VRAM the pass may take)
KV = "kv"                    # KV / mamba pools
PASS = "pass"                # the deciding pass's measured need
POOL = "pool"                # the held prefill pass pool's measured reusable free bytes
GRAPH = "graph"              # CUDA graph pools
ARENA = "arena_committed"    # formhp-roomoom-1110: the partner arena's committed MiB (booked from the arena's acks, formhp_vram_arena_acct)
STAGING = "staging"          # booked side transients (swap staging, fill, kv-ahead, decode side round)
MAILBOX = "mailbox"          # peer mailbox (host RAM on the host -- named for the peers)
BAND = "band"                # decode-owner lend bands (LendController / BandLifecycle, S-E3 C.22) -- a future consumer
RESERVE = "reserve"          # user reserve (never touched)
FLOOR = "floor"              # near-OOM 400 + OOM step of this card
KINDS = (EXPERTS, ROOM, KV, PASS, POOL, GRAPH, ARENA, STAGING, MAILBOX, BAND, RESERVE, FLOOR)

# physical wait reasons a Grant may name (nothing else)
WAIT_NONE = ""
WAIT_VICTIMS = "victims-moved"
WAIT_ACK = "record-acked"
WAIT_MAPUP = "mapup-landed"
WAIT_COPIES = "copy-down-ended"   # formhp-kvahead-1110 K1: the KV-AHEAD copy-down thread ends (it runs beside the rounds, on its own thread)
WAIT_STOPPED = "staging-stopped"   # formhp-relocev-1109 S2 (R2): the cascade's staging thread ends its unit (yield_to_kv no longer waits for it on the scheduler thread)
#: formhp-flipwait-1129 (340): the cascade confirmed the stamped buffer-swap flip the room's grow was refused for ("the buffer-swap switch is published for
#: a round head") -- at a ROUND HEAD. (342): it is a round-bound kind, deliberately NOT in PROGRESS_EVENT_KINDS. Z1D97 (04d8471ffb) 29.11., the
#: first boot with (340), which had named it an event kind: "VRAMHAUS ... ev=room_refused kind=flip decode_live=0 ... Pass wartet grund=switch-confirmed: 0 von
#: 1916 ms (schmale Pässe für den Rest), kommt per Ereignis ohne Runde", then "ev=room_granted kind=flip span_ms=2119" (1345, 1855; once 241) and "PFGAP
#: pass=82 rows=228 ... queue_ms=2193.9" where the passes beside it show queue_ms=213-270: three of four short requests stood until the hold's deadline. No
#: decode ran, so no round came -- the held pass WAS the round whose head confirms the flip (before (340) the 64-row pass ran at once and the rest got its
#: room). Without a decode the narrow pass runs as before; with one the rounds bring the confirm ("NOHALT ... avg_ms=119.5 ... avg_rounds=2.90") and
#: ``ring("flip")`` ends the hold.
WAIT_FLIP = "switch-confirmed"
#: (342) the longest a pass is held for a published flip beside a running decode (ms; two average confirms -- a hold that long without the ring has missed
#: it, and the next flip may be published already). The hold of a narrow pass that does not FIT the card (formhp-roomoom-1110) keeps its own bound.
FLIP_HOLD_ENV = "FLLIPER_FORMHP_VRAMHAUS_FLIP_HOLD_MS"
FLIP_HOLD_MS = 300.0


def flip_hold_ms() -> float:
    raw = str(os.environ.get(FLIP_HOLD_ENV, "") or "").strip()
    try:
        return max(0.0, float(raw)) if raw else FLIP_HOLD_MS
    except ValueError:
        return FLIP_HOLD_MS

# S2 (formhp-vramhaus-1108): the room refusals that are PHYSICAL preconditions -- the prefill waits for them (the pass is held back, the decode runs
# meanwhile) instead of running a 64-row pass. kind -> the wait it names. "ack-land": the V100 seat acks a LAND when its swap thread converted the
# experts (asynchronous, progresses without a host round); every other kind progresses only with rounds (a COMMIT is acked at the peers' next round
# start, a map-up commits at a round boundary, the room job moves at cascade ticks).
REFUSAL_WAIT = {"victims": WAIT_VICTIMS, "victims-round": WAIT_VICTIMS, "ack-land": WAIT_ACK, "ack-commit": WAIT_ACK, "ack-prepare": WAIT_ACK, "ack": WAIT_ACK, "mapup": WAIT_MAPUP,
                "stopped": WAIT_STOPPED, "copies": WAIT_COPIES, "flip": WAIT_FLIP}
PROGRESS_WITHOUT_ROUNDS = ("ack-land",)
#: (230v7x5 -> 126 of 130 passes at 64 rows, 112 tok/s): the
#: S2 premise is stale -- the cascade advances its jobs in the scheduler's idle tick (formhp_swap_cascade.scheduler_idle_tick, every
#: iteration), the map thread commits a map-up at the round tick that runs in every iteration, the peers ack PREPARE from their
#: swap threads and COMMIT / LAND from the armed idle kernel (formhp-ackevent-1107, FLLIPER_FORMHP_PEER_ACK_RELEASE). Only a COMMIT without the ack event
#: waits for a peer round.
#: haenger-7xb3-1109 point 3: "ack-prepare" LEFT this list -- the 7x6 premise "the peers ack PREPARE from their swap threads" holds only for a PREPARE the swap thread
#: already started (it acks at its completion); a PREPARE still PENDING in the inbox is applied at the peers' next round boundary, and a pending PREPARE
#: releases no idle armed wait (formhp_control / formhp_v100_peer ``kind_holds_rounds``; the armed kernel runs on it). The refusal text cannot tell the two
#: apart, so it is the round-bound kind: with a decode the hold stays (the decode brings the rounds), without one the narrow pass is the round
#: haenger-7xb3-1109 (230v7xb3, 27x "Pass wartet ... victims-moved: 0 von 11333 ms ... kommt per Ereignis ohne Runde" with no decode and no prefill = no
#: round): a room 'back' job standing PREPARED is acked by the V100 seat only at its next round boundary (formhp_v100_peer.kind_holds_rounds). The victims'
#: relocation behind it therefore needs a ROUND -- a kind of its own, deliberately NOT in PROGRESS_EVENT_KINDS: without a decode the narrow pass IS that round
#: (no victim goes to the CPU, the lend only runs narrow instead of standing still), with a decode the hold stays. == formhp_kv_elastic.BACK_PREPARED_MARK
PROGRESS_EVENT_KINDS = ("victims", "mapup", "ack-land", "ack-commit", "stopped", "copies")   # 7xc: 7xb4 dropped "ack-prepare" (round-bound); relocev S1 / S2 added "ack-commit" (a COMMIT ack rings the bell) and "stopped" (the staging thread's end is an event)
BACK_PREPARED_MARK = "its PREPARE is applied at the peers' next round boundary"


def progresses_without_rounds(kind: str) -> bool:
    """The refusal's precondition moves by events (no host round needed): see PROGRESS_EVENT_KINDS; a COMMIT ack only while the peers' ack event is on."""
    if kind in PROGRESS_EVENT_KINDS and kind != "ack-commit":
        return True
    # review-progress-kinds-7xc-1109: a COMMIT is applied and acked only at a PEER boundary; a PENDING COMMIT releases the armed idle wait itself, but only with
    # FLLIPER_FORMHP_PEER_ACK_RELEASE (the gate below). The bell (relocev S1a) REPORTS an ack, it does not cause one -- no shortcut around that gate.
    if kind in ("ack-commit", "ack"):
        from flliper.srt.formhp_peer_graph import ack_release_on   # the one definition of the switch (einecode S2)

        return ack_release_on()
    return False


def phys_hold_ms() -> float:
    """``FLLIPER_FORMHP_VRAMHAUS_PHYS_HOLD_MS`` (formhp-roomoom-1110, default 3000; 0 = off): the longest a pass whose narrow width does not fit is held."""
    try:
        from flliper.srt.environ import envs

        return max(0.0, float(envs.FLLIPER_FORMHP_VRAMHAUS_PHYS_HOLD_MS.get()))
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        try:
            return max(0.0, float(os.environ.get("FLLIPER_FORMHP_VRAMHAUS_PHYS_HOLD_MS", "") or 3000.0))
        except ValueError:
            return 3000.0


#: formhp-ackhold-1126 (241) -- WIEDERKEHREND, the class of haenger-7xb3-1109. Z1D43 (9ab28fbcc5): the first pass of a 206478-row request asked the room
#: 2396 -> 6858 MiB, "ElasticRefused: the last table record is not acked by both peers yet (COMMIT record 1817 sent 2427 ms ago, unacked seat(s) [0, 1])", then
#: "ev=room_refused kind=ack-commit decode_live=0 n=1 ... Pass wartet grund=record-acked: 0 von 1342597 ms (schmale Pässe für den Rest), kommt per Ereignis ohne
#: Runde" -- and the server took NO request for 22 minutes: "ACK-LAT record 1817 COMMIT: ... seat0=1345235.3, seat1=1345233.8, seat2=2.3, seat3=2.2",
#: "ev=room_granted kind=ack-commit span_ms=1343466 refusals=2 held_passes=1". Two defects in one: (A) the 3080 peers sat BLOCKED in the host's IDLE
#: (formhp_peerwake: no armed spin, no poll -- only an event wakes them), so "the ack comes by an event, no round needed" (``progresses_without_rounds``) did not
#: hold and nobody rang them at this wait; (B) the bound of an unmeasured span without a measured re-lend is "the narrow passes for the rest" -- 3227 passes
#: for that rest. An ack is a matter of milliseconds once the peer LOOKS; a hold on it that outlasts ACK_HOLD_MS waits for a peer that does not look, and the
#: narrow pass behind the bound is the round that makes it look (-> acked).
ACK_HOLD_ENV = "FLLIPER_FORMHP_VRAMHAUS_ACK_HOLD_MS"
#: Only the COMMIT kinds: a LAND is acked by the V100 seat when its swap thread CONVERTED the experts (seconds on its own -- 230v7w2 "LAND record 192 ... not
#: acked", the ack after 3992 ms; test_formhp_vramhaus_episode_1109 ``test_land_ack_chain_waits_for_the_ack_also_without_a_decode``): that wait is work in flight, not a
#: peer that does not look, and it keeps its measured bound. A COMMIT ack is 12-38 ms (p90, formhp_lendack) once the peer looks.
ACK_HOLD_KINDS = ("ack-commit", "ack")
ACK_HOLD_STATS: Dict[str, int] = {"capped": 0, "rung": 0}


def ack_hold_ms() -> float:
    """``FLLIPER_FORMHP_VRAMHAUS_ACK_HOLD_MS`` (formhp-ackhold-1126, default = :func:`phys_hold_ms`, 3000; 0 = no cap, as before): the longest a pass is held for a
    record's ACK while no decode runs."""
    raw = str(os.environ.get(ACK_HOLD_ENV, "") or "").strip()
    if not raw:
        return phys_hold_ms()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return phys_hold_ms()


def ack_hold_cap(kind: str, decode_live: bool, bound: Optional[float]) -> Optional[float]:
    """The bound of a hold on an ACK without a decode, capped (see ACK_HOLD_ENV); None = this hold is not capped (another kind, a live decode -- its rounds bring
    the ack --, no bound, the switch off, or the bound is below the cap already). Pure."""
    if bound is None or bool(decode_live) or str(kind) not in ACK_HOLD_KINDS:
        return None
    cap = ack_hold_ms()
    if cap <= 0.0 or float(bound) <= cap:
        return None
    return cap


def ack_hold_ring(kind: str) -> bool:
    """formhp-ackhold-1126 (A): a pass is held for an ACK and no decode brings a round -- the peers are told NOW, with the two events that exist: CTRL (a peer
    BLOCKED in the host's IDLE looks at its inbox again; ``PeerRinger`` sends it only while its state is IDLE) and the ack ring (``ring_idle_asap``,
    formhp-ackring-1121: a peer ARMED for a round that does not come hears IDLE at the next no-batch iteration; void when IDLE was said in this phase). Never
    raises; True = both asks went out."""
    try:
        from flliper.srt import formhp_peerwake as _pw
        from flliper.srt.managers.scheduler_components import idle_sleeper as _is

        _pw.ring_ctrl()
        _is.ring_idle_asap("haus_hold_" + str(kind))
        ACK_HOLD_STATS["rung"] += 1
        return True
    except Exception:  # noqa: BLE001 -- a wake never breaks the household's decision
        return False


def physical_fit(avail_mib: float, need_mib: float, driver_free_mib: Optional[float] = None, floor_mib: float = NEAR_OOM_MIB) -> Tuple[bool, str]:
    """formhp-roomoom-1110 (7xc4d d15fc67a6: 64 rows, need 585 MiB, avail 0 MiB, driver-free 27 MiB -> the forward's OOM, the scheduler dead): does a pass of
    ``need_mib`` fit the card NOW? -> (fits, why). The ONE hard physical line of the pass must find its bytes (``avail`` = driver-free + the allocator
    cache it can take - the bookings, measured at the decision: CHUNK-FIT) and the card must keep the near-OOM floor (``floor_mib``, 400) in DRIVER-FREE beside it
    when the pass takes driver bytes (the cache part is already reserved: it costs no driver-free). The 1-GB plan line is NOT checked here (a plan target, soft at runtime).
    Pure; ``driver_free_mib`` None = not read (only the avail test)."""
    need = max(0.0, float(need_mib))
    avail = max(0.0, float(avail_mib))
    if need > avail:
        return False, f"avail {avail:.0f} MiB < the pass's price {need:.0f} MiB"
    if driver_free_mib is not None:
        free = max(0.0, float(driver_free_mib))
        # the part of the pass the driver must carry (the cache covers the rest): avail - cache is not known here -- the conservative reading: a card already UNDER the
        # near-OOM floor takes no driver bytes for a pass that does not fit in the cache either; only named when avail itself is thin (< need + floor)
        if free < float(floor_mib) and avail < need + float(floor_mib):
            return False, f"driver-free {free:.0f} MiB < the near-OOM floor {float(floor_mib):.0f} MiB and avail {avail:.0f} MiB leaves no {float(floor_mib):.0f} MiB beside the price {need:.0f} MiB"
    return True, "fits"
#: a wait bound is the p90 of this many measured refusal -> lend spans of the kind at least (fewer: no wait -- measured, never seeded)
WAIT_MIN_SAMPLES = 4
WAIT_KEEP = 32
#: prefill passes kept for the relocation cost (bounded; the cost is computed at the swap commit event)
PASS_KEEP = 256
#: a waiting prefill asks at every scheduler iteration (ms apart): no refusal for this long = the asking prefill went away -- the episode ends
#: unmeasured (its span would carry time nobody waited)
EPISODE_GAP_S = 5.0
#: formhp-vramhaus-1108 EPISODE (230v7x2): relocation jobs kept per direction ("out" = victims to partner
#: places for a lend, "back" = victims home after a return) for the measured re-lend price; the median of the last ones
RELEND_KEEP = 16
#: formhp-haus3080-1109 LEIH-ETA: relocation jobs (moves, job ms) kept for the measured move cost line ``job_ms = fixed + per_move x moves``. 230v7x6
#: (4a0f9ca61): the rate was the LAST job's job_ms / moves -- a 1-move job of 53 / 160 / 340 ms (the job's fixed latency: plan, stage,
#: commit at a round) became "53 / 160 / 340 ms per move" and "323 Opfer x gemessene ms/Zug" read 17267 / 51667 / 109943 ms (refusing every wait) while
#: the 96-move jobs of the same minute ran 150-450 ms (2-5 ms per move). Ordinary least squares over the last jobs (``Haushalt.move_cost``)
RELOC_FIT_KEEP = 64
#: formhp-pfwidth-1109: the ticks-per-move warning is named for the first job and every this-many-th
RELOC_WAIT_WARN_EVERY = 32
#: fewer jobs (or no spread in their move counts): the throughput sum(ms) / sum(moves), no fixed part -- the old single-job value for one job
RELOC_FIT_MIN_JOBS = 3
#: F3: a target-order near-tie -- the order only turns when a card is cheaper by more than max(this many ms, this share of the cheapest total)
BOSS_TIE_MS = 10.0
BOSS_TIE_FRAC = 0.05


def span_kind(kind: str) -> str:
    """The measured-span bucket of a refusal kind: the round-bound "victims-round" shares the "victims" spans (the same relocation, only its PREPARE ack needs a round)."""
    return "victims" if kind == "victims-round" else kind


def classify_refusal(why: str) -> Optional[str]:
    """The physical kind of a chunk room refusal text (formhp_kv_elastic / lend-nocpu / lendack wording), None = not a physical wait."""
    w = str(why or "")
    if "moving to free partner places" in w:
        return "victims-round" if BACK_PREPARED_MARK in w else "victims"
    if "have no CPU copy yet" in w and "the copy-down runs beside the rounds" in w:   # (K2) only with a copy-down that RUNS; "no copy-down could be started" is no wait
        return "copies"   # formhp-kvahead-1110 (Nachreview K1): the KV-AHEAD copy-down has not finished -- its thread's end rings ``ring("copies")``
    if "PREPARE record is not acked" in w:
        return "ack-prepare"
    if "not acked by both peers" in w:
        return "ack-land" if "LAND record" in w else "ack-commit" if "COMMIT record" in w else "ack-prepare" if "PREPARE record" in w else "ack"
    if "map-up to" in w and "map thread" in w:
        return "mapup"
    if "thread is stopping for the KV grow" in w:
        return "stopped"   # formhp-relocev-1109 S2 (R2): yield_to_kv answers at once; the staging thread's end rings the held prefill
    if FLIP_REFUSAL_MARK in w and room_wait_flip_on():
        # formhp-flipwait-1129 (340): the commonest refusal of a room grow was no kind at all -- Z1D95 (fa993bc8fa): 11 of 14 "FORMHP-CHUNK-ROOM
        # host expert slots give ... -> ElasticRefused: the buffer-swap switch is published for a round head" (13 / 13 / 7 / 7 in the four boots before), each one
        # followed by a pass of 64 rows in the room that stood. Z1D92 (9212225d41): "VRAMHAUS ... pass_start ... need=825 rows=256 ... grant room
        # 1292->3072 (+1780)", that refusal, "CHUNK-FIT rows=64 ... need=597 MiB avail=325 MiB", "PDFLIP-VRAM-PEAK ... rows=64 ... card_free_start_mib=1775
        # card_free_mib=351", "VRAMLEDGER NEAR-OOM ... 351 MiB < 400 ... {chunk room lent (held) 1292, prefill chunk 597}" -- the narrow pass that does not fit
        # ran because ``haus_room_wait`` asks the household only for a CLASSIFIED refusal (the hold of formhp-roomoom-1110 for a narrow pass that does not
        # fit sits behind this function). The flip ends by itself: at its round head, or after the IDLE ring the refused change asked for
        # (formhp_swap_cascade._nohalt_yield -> idle_sleeper.ring_idle_asap: the held prefill makes that very iteration "queued work and no batch"); its
        # confirm rings ``ring("flip")``. (342): that reading of the IDLE ring was WRONG at the device -- see WAIT_FLIP: the kind is round-bound, a pass is
        # held for it only beside a running decode.
        return "flip"
    return None


def _p90(xs) -> Optional[float]:
    v = sorted(float(x) for x in xs)
    if not v:
        return None
    return v[min(len(v) - 1, int(math.ceil(0.9 * len(v))) - 1)]


def width_bucket(rows: int) -> int:
    r = int(rows)
    return 64 if r <= 64 else 512 if r <= 512 else 2048 if r <= 2048 else 8192 if r <= 8192 else 16384 if r <= 16384 else 32768  # qwen-1224: passes above the scheduler's piece (formhp_piece)

# room states
IDLE = "idle"                # nothing lent
IN_USE = "in-use"            # lent for the running pass
STANDING = "standing"        # pass ended, the next pass is admitted: stands until the next scheduler event


def fit_move_cost(jobs) -> Tuple[float, float]:
    """LEIH-ETA (formhp-haus3080-1109): ``(fixed ms, ms per move)`` of the relocation jobs ``[(moves, job_ms), ...]``: ordinary least squares
    ``job_ms = fixed + per_move x moves`` (both clamped >= 0; a negative fixed part refits through the origin). Fewer than RELOC_FIT_MIN_JOBS jobs or no
    spread in the move counts: the throughput sum(ms) / sum(moves) with no fixed part. Pure."""
    js = [(float(m), float(t)) for m, t in jobs if float(m) > 0 and float(t) > 0]
    if not js:
        return 0.0, 0.0
    sm = sum(m for m, _ in js)
    st = sum(t for _, t in js)
    n = len(js)
    if n < RELOC_FIT_MIN_JOBS:
        return 0.0, st / sm
    mx, my = sm / n, st / n
    sxx = sum((m - mx) ** 2 for m, _ in js)
    if sxx <= 1e-9:
        return 0.0, st / sm
    b = sum((m - mx) * (t - my) for m, t in js) / sxx
    a = my - b * mx
    if b <= 0:
        # review-haus3080-1109 F2: a move costs bytes -- a non-positive slope is a sampling artefact (e.g. one slow 1-move job beside a few equal
        # 96-move jobs), never "free moves": (mean, 0) priced a 323-move lend at the small jobs' mean (wait bound too short -> the prefill gave up the
        # wait before the relocation landed, the 230v7x2 class). Fall back to the throughput like the no-spread case.
        return 0.0, st / sm
    if a < 0:
        return 0.0, sum(m * t for m, t in js) / sum(m * m for m, _ in js)
    return a, b


def default_surplus_probe() -> Optional[Dict[str, Any]]:
    """formhp-surplus-1109 (review R3 / R4): the ONE measurement a surplus EVENT takes -- ``formhp_chunk_fit.measure_event_avail``: the driver's free bytes read NOW (never the mirror, never an
    aged figure), less what CHUNK-FIT's own ``avail`` takes off (the fill's stream pool, kv-ahead, the swap staging when demanded, the user reserve: the pure ``avail_bytes`` /
    ``books_bytes`` that ``decide`` uses too), the allocator cache NOT counted (mappable only after ``empty_cache``). {avail_mib, line_mib (the driver-room floor line), prefill_waits,
    note} or None without a driver. Module lookup: the household imports no device library."""
    try:
        import sys as _sys

        cf = _sys.modules.get("flliper.srt.formhp_chunk_fit")
        return None if cf is None else cf.measure_event_avail()
    except Exception:  # noqa: BLE001
        return None


def _probe_without_a_question() -> Optional[Dict[str, Any]]:
    """:func:`default_surplus_probe` without asking the scheduler for a startable prefill (that question can open a seat)."""
    cf = sys.modules.get("flliper.srt.formhp_chunk_fit")
    return None if cf is None else cf.measure_event_avail(with_startable=False)


def _placer_event(name: str) -> None:
    """formhp-placer-1113: one event for the central placer's SHADOW (O(1): a counter and the epoch; the module is found by name -- the household imports no cascade code). Never raises."""
    try:
        m = sys.modules.get("flliper.srt.layers.moe.formhp_placer")
        if m is not None:
            m.note_event(name)
    except Exception:  # noqa: BLE001
        pass


def line_margin_mib(m: Mapping[str, Any], plan_line_mib: float) -> float:
    """formhp-surplus3-1109 (delta review A3): the MiB a measurement leaves ABOVE the lines, each arm against its own line, the smaller wins. The plan line (1024, no reserve) is held
    against ``avail`` (driver-free less ALL the books, the user reserve included); the driver-room floor line (``line_mib`` = floor = reserve + near-OOM + OOM step, + the open need)
    against the driver-free less the books WITHOUT the reserve -- the reserve is in each arm once, never in both (it was held twice: a 4096 MiB reserve kept ~8.6 GiB free). A probe
    that names no books / reserve (a test) is read as avail only: the old max(plan, line) rule."""
    arm_plan, arm_floor = line_arms_mib(m, plan_line_mib)
    return min(arm_plan, arm_floor)


def line_arms_mib(m: Mapping[str, Any], plan_line_mib: float) -> Tuple[float, float]:
    """The two arms of ``line_margin_mib`` (named in the event lines: which one bound, the reserve and the floor line behind it)."""
    avail = float(m["avail_mib"])
    reserve = float(m.get("reserve_mib", 0.0) or 0.0)
    return avail - float(plan_line_mib), avail + reserve - float(m.get("line_mib", 0.0) or 0.0)


def refill_hard_line_on() -> bool:
    """``FLLIPER_FORMHP_REFILL_HARD_LINE`` (formhp-hotfix-1111, default ON): the expert refill (``surplus_event``) measures its surplus against the HARD floor line only
    (near-OOM + user reserve + OOM step + the open need) -- the 1-GB plan line is a planning target, never a runtime refusal. 0 = the old min of both arms."""
    return str(os.environ.get("FLLIPER_FORMHP_REFILL_HARD_LINE", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def stage_room_own_on() -> bool:
    """``FLLIPER_FORMHP_PF2B_STAGE_ROOM_OWN`` (formhp-pf2b-stageroom-1202 (473), default ON): the room a PF2b stage takes on a release card is the room of
    ITS grant. A smaller room of another decision that still waits on that card (asked, its LEND not sent) is closed and asked anew at the grant's size.
    0 = any room standing on the card counts as the stage's (before (473)).

    Device, 02.12., twice -- Z1E91 (e21b28c637, g25zr38ks) and Z1E93 (7cf29133c1, g25zr38kg): "FORMHP-PF2B-STAGE card=v100a episode=2
    ARM refused: ... VramRefused: reason=vram need=4538 free=1367 floor=400", the 1 008 556-token request then ran today's path (277.1 / 279.8 s; 155-163 s
    over five cards). Both times episode 1 had run WITHOUT the V100s, and in it the width decision had asked them for a room of its own: "FORMHP-PEER-ROOM
    tier=4 seq=1 YIELD room of 1103 MiB asked" / "tier=5 seq=2 YIELD room of 1103 (1112) MiB asked" ("grund=Peer-Raum k3 1103 MiB, k4 1103 MiB ...") -- a
    yield room waits for an episode's placement, and none came. Episode 2 found "a room of this card already stands" and took it for its own: no
     line, "V100YIELD episode=2: ... tier(s) [4, 5] yield", "peer_room_landed card=3 mib=1103",
    "LEND_ROOM: 20 layer(s) ... YIELD: 387 resident(s)" -- where the episodes that ran say "YIELD room of 8708 (8680, 8802) MiB asked", "tier(s) [4]",
    "landed card=3 mib=8708", "43 layer(s) ... 3353 resident(s)" (Z1E92, Z1E93)."""
    return str(os.environ.get("FLLIPER_FORMHP_PF2B_STAGE_ROOM_OWN", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def rows_book_on() -> bool:
    """``FLLIPER_FORMHP_PF2B_ROWS_BOOK`` (formhp-pf5l2-1113, default ON): a FORCED PF2b test episode books rows above the plan for its place swap; 0 = never (the swap takes what is mapped)."""
    if str(os.environ.get("FLLIPER_FORMHP_PF2B_LAYERBOUND", "1")).strip().lower() not in ("0", "false", "off", "no"):
        return False   # formhp-pf2b-layerbound-1121: the layer-bound form moves no expert to the 5090 -- there is no place swap to book rows for
    return str(os.environ.get("FLLIPER_FORMHP_PF2B_ROWS_BOOK", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: pf5l3f-1114: the room ceiling a PF2b host extra must leave the passes (MiB) when it is carried inside the room in use (named in the refusal)
PF2B_INSIDE_ROOM_PASS_FLOOR_MIB = 1024.0


def extra_inside_room_on() -> bool:
    """``FLLIPER_FORMHP_PF2B_EXTRA_INSIDE_ROOM`` (pf5l3g-1114, default ON; its OWN switch -- review: it was steered by the rows switch): the PF2b host extra and the chunk room's asks during an episode are
    sized NET against the room in use (``Ask.inside_room``)."""
    return str(os.environ.get("FLLIPER_FORMHP_PF2B_EXTRA_INSIDE_ROOM", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def rows_from_room_on() -> bool:
    """``FLLIPER_FORMHP_PF2B_ROWS_FROM_ROOM`` (pf5l3f-1114, default ON): a rows booking that the surplus guards refuse for a state reason (the card is full of experts, a pass has the room) is QUEUED -- the lend ceiling
    of the next pass start gives the MiB back from the room and the next surplus event maps them as held, empty rows. 0 = the booking is refused as in PF5L3e."""
    return str(os.environ.get("FLLIPER_FORMHP_PF2B_ROWS_FROM_ROOM", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def swap_floor_on() -> bool:
    """``FLLIPER_FORMHP_PF2B_SWAP_FLOOR`` (z1b30-1115, default ON): the rows a PF2b place swap holds experts on are a hold floor of the arena (a KV grow / room lend cannot unmap them under the swap). 0 = as before."""
    import os

    return str(os.environ.get("FLLIPER_FORMHP_PF2B_SWAP_FLOOR", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def rows_keep_room_on() -> bool:
    """``FLLIPER_FORMHP_PF2B_ROWS_KEEP_ROOM`` (z1b24-1115, default ON): while rows of a PF2b episode are BOOKED (``_pf2b_rows``) a pass start does not grow the room (the lend would unmap the booked rows: the ladder's
    mapped rows are the leading rows of every layer). 0 = the lend ceiling cap of PF5L3f only (a number, the booked rows are not kept)."""
    return str(os.environ.get("FLLIPER_FORMHP_PF2B_ROWS_KEEP_ROOM", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def rows_in_pass_on() -> bool:
    """``FLLIPER_FORMHP_PF2B_ROWS_IN_PASS`` (z1b20-1115, default ON): the PF2b rows booking of an episode whose pass holds the room (state IN_USE / STANDING) is booked in that decision (``pf2b_rows_book`` relaxes the
    state guard) and a relaxed growth reserves the pass's price net of its pool + the episode's extra -- not the lent room's whole physical size (``_grow_experts``). 0 = PF5L3f/m4: queued at a state refusal,
    the reserve of pf5l3g (max(pending price, lent room, PASS share) + extra)."""
    return str(os.environ.get("FLLIPER_FORMHP_PF2B_ROWS_IN_PASS", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: formhp-bootsurplus-1125 (235): no surplus goes to the experts before the boot's verdict (default on; 0 = every event grows, as before)
BOOT_SURPLUS_ENV = "FLLIPER_FORMHP_SURPLUS_AFTER_BOOT"


def boot_holds_surplus() -> bool:
    """formhp-bootsurplus-1125 (235): True while the host BOOTS (the marker of formhp_boot_window stands: from the host's detach to
    ``FORMHP-CXXWARM BOOT OK`` / ``FAIL``; a marker whose writer is gone or that is older than its cap counts for nothing).

    WIEDERKEHREND (task 31; every boot of the evening of 25.11.: Z1D33's restart, Z1D34, Z1D35 twice -- "FORMHP-CXXWARM BOOT FAIL: 7
    key(s) not recorded / self-tested at boot"). Z1D35 (0dee0ce281): " FORMHP-BOOTWINDOW OPEN ... (host detached, warm phases
    ahead)", " ev=surplus_to_experts quelle=room_landed ... surplus=464 k_cap=134->137 gemappt=378 MiB", "...
    quelle=nachgeholt:mapup-commit ... surplus=879 k_cap=137->143 gemappt=756 MiB" ("FORMHP-SLOTS plan=112 now=126 gap=-14 slots
    (-1775 MiB)") -- and on "VRAMLEDGER OOM rank=0 ... tried 62 MiB with 41 / 35 / 33 / 31 MiB free", "NEAR-OOM ... CUDA
    free at the peak 33 MiB", "CXXWARM BOOT FAIL key=tail:bs8/... by=recording failed: RecordUnsupported: FORMHP-SEGGRAPH name=selacc:
    the key has no graph (dead: error)". The warm phases record graphs nobody booked in the boot plan; the surplus event measured their
    bytes as free and mapped expert rows into them, eleven seconds before they were asked for. A boot is not serving: nothing is won
    by rows above the plan before the verdict, and the plan is all the warm phases can count on. After the verdict the first event
    grows as always."""
    if str(os.environ.get(BOOT_SURPLUS_ENV, "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    try:
        from flliper.srt import formhp_boot_window as _bw

        return bool(_bw.host_booting())
    except Exception:  # noqa: BLE001 -- unknown: the event decides as before
        return False


#: formhp-seatflipwait-1129 (335): a Bestandsschutz seat with victims WAITS when the ceiling's give-back was refused for a published buffer-swap flip (default
#: on; 0 = booked with named victims, as before)
SEAT_WAIT_FLIP_ENV = "FLLIPER_FORMHP_SEAT_BESTAND_WAIT_FLIP"
#: what the cascade answers a KV change with while a stamped flip waits for its round head (layers/moe/formhp_swap_cascade: "the buffer-swap switch is
#: published for a round head (a published flip is not dropped; confirmed when the cards acked)")
FLIP_REFUSAL_MARK = "published for a round head"
#: (336) ... and the other refusal of a give that ends by itself within ms ("an idle peer acks within ms", formhp_kv_elastic ackrel-1028)
ACK_REFUSAL_MARK = "the last table record is not acked"
GIVE_WAIT_MARKS = (FLIP_REFUSAL_MARK, ACK_REFUSAL_MARK)
#: formhp-seatgivewait-1130 (428), WIEDERKEHREND -- the FOURTH refusal of the same hole (after the map-up 11.11., the flip (335), the ack (336)): image Z1E40
#: (228dc9626a) 30.11., warm end, three requests admitted while the experts grew into the warm seats' place: "ev=surplus_to_experts quelle=seat_book
#: entscheidung=nicht abgegeben grund=ElasticRefused: FORMHP-KVELASTIC: the fill thread is finishing a batch (a grow waits for it)", "ev=seat_book n=3
#: bedarf={0:702} live=1 regel=bestand ... entscheidung=gebucht grund=Bestandsschutz (Sitz 3 <= 6); Opfer 702 MiB", "FORMHP-SEATS MAP pair=[0] mib=1568.0",
#: "FORMHP-VRAMLEDGER NEAR-OOM rank=0 card=0 phase=prefill CUDA free at the peak 19 MiB < 400 (hard line) booked=31647 used=32588 delta=+941 open scopes={}".
#: The list of waits named refusal by refusal let every NEW one through. Turned round: EVERY ``ElasticRefused`` of the give is a state of the executor that
#: ends by itself (a thread's batch, a record's ack, a copy-down, a published switch) -- the seat waits for it -- EXCEPT the ones named here, where the
#: experts cannot go lower at this stage and no event will change that (booked with named victims, as before).
GIVE_PERMANENT_MARKS = ("no level pays the stage", "exceed one control record", "no host slot count frees")
#: (428) default on; 0 = only the refusals of ``GIVE_WAIT_MARKS`` wait, as before
SEAT_WAIT_ANY_ENV = "FLLIPER_FORMHP_SEAT_BESTAND_WAIT_ANY"
#: (428) the wait is asked again at every cascade tick; after this many asks IN A ROW without a give the seat is booked with named victims as before (one
#: WARNING line): a refusal that does not end is a defect of its own, the request is not starved for it (a server that does not serve is defective)
SEAT_WAIT_MAX_ENV = "FLLIPER_FORMHP_SEAT_BESTAND_WAIT_MAX"
SEAT_WAIT_MAX_DEFAULT = 400


def seat_wait_any_on() -> bool:
    return str(os.environ.get(SEAT_WAIT_ANY_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def seat_wait_max() -> int:
    try:
        return max(1, int(os.environ.get(SEAT_WAIT_MAX_ENV, SEAT_WAIT_MAX_DEFAULT)))
    except (TypeError, ValueError):
        return SEAT_WAIT_MAX_DEFAULT


#: pd-v100 1223: how long a seat waits for the experts that move out of its rows (seconds, one run of asks); behind it the rows go at once, as before 23.12.
SEAT_MOVE_WAIT_ENV = "FLLIPER_FORMHP_SEAT_MOVE_WAIT_S"
#: qwen-1224: the rows are cleared for a little more than is lacking now: torch's cache and the copies ahead move the card's free bytes by a few MiB until the rows go, and one level more would go with its
#: experts standing in it
SEAT_LACK_MARGIN_MIB = 32.0


#: qwen-1224: the place of the next short question (the item ``kleiner_durchgang``) is there BEFORE the question comes (:meth:`Hauptverteiler.next_question_tick`); 0 = a question that finds no place borrows it, as before
NEXT_QUESTION_ENV = "FLLIPER_FORMHP_NEXT_QUESTION"
NEXT_QUESTION_EVERY_S = 0.25
#: ... and how long the experts may take to come away from its rows (nobody waits for it; formhp_move_first moves some 300 a second over the x2 link)
NEXT_QUESTION_MOVE_S = 10.0


def next_question_on() -> bool:
    return str(os.environ.get(NEXT_QUESTION_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def seat_move_wait_s() -> float:
    try:
        return max(0.0, float(os.environ.get(SEAT_MOVE_WAIT_ENV, "3.0")))
    except ValueError:
        return 3.0


def give_refusal_waits(note: str) -> bool:
    """(335)/(336)/(428) is ``note`` (``shrink_ceiling``'s answer) a refusal the seat WAITS for -- one that ends by itself? Every ``ElasticRefused`` is,
    except ``GIVE_PERMANENT_MARKS`` ("no level pays the stage ..."); an answer that is no refusal of the executor ("the ceiling is at the plan ...", an
    error's name) is no event to wait for: booked with named victims, as before."""
    n = str(note or "")
    if not n.startswith("ElasticRefused"):
        return False
    if any(m in n for m in GIVE_WAIT_MARKS):
        return True
    return seat_wait_any_on() and not any(m in n for m in GIVE_PERMANENT_MARKS)


def seat_wait_flip_on() -> bool:
    return str(os.environ.get(SEAT_WAIT_FLIP_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: formhp-flipwait-1129 (340): a room grow refused for a published buffer-swap flip is a physical wait of the household (default on; 0 = no kind: the
#: narrow pass runs at once, as before)
ROOM_WAIT_FLIP_ENV = "FLLIPER_FORMHP_VRAMHAUS_WAIT_FLIP"


def room_wait_flip_on() -> bool:
    return str(os.environ.get(ROOM_WAIT_FLIP_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")

def surplus_on() -> bool:
    """``FLLIPER_FORMHP_SURPLUS_EXPERTS`` (formhp-surplus-1109, default ON): the 5090's measured VRAM above the plan line goes to expert rows at the events
    (``Hauptverteiler.surplus_event``); 0 = the bytes stay free as before (bisect only)."""
    return str(os.environ.get("FLLIPER_FORMHP_SURPLUS_EXPERTS", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def rest_on() -> bool:
    """``FLLIPER_FORMHP_PF2B_REST`` (default ON, rule 14.10.): the bytes a PF2b episode / a seat pair returns go to the decode at once (waiting seats, then the room's
    expert rows) instead of waiting for the next tick. 0 = only the seat waiters."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PF2B_REST.get())
    except Exception:  # noqa: BLE001
        return str(os.environ.get("FLLIPER_FORMHP_PF2B_REST", "1")).strip().lower() not in ("0", "false", "off", "no")


def enabled() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_VRAMHAUS.get())
    except Exception:  # noqa: BLE001 -- no environ (tests): the raw variable, default ON
        return str(os.environ.get("FLLIPER_FORMHP_VRAMHAUS", "1")).strip().lower() not in ("0", "false", "off", "no")


# ---------------------------------------------------------------------------------------------------------------------------
# the asynchronous line sink (condition 5: a hung handler never holds a decision)
# ---------------------------------------------------------------------------------------------------------------------------
class _LineSink:
    MAX_PENDING = 4096

    def __init__(self) -> None:
        self.q: "queue.SimpleQueue[Tuple[int, str]]" = queue.SimpleQueue()
        self._t: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.dropped = 0
        self.pending = 0
        #: tests read the lines here (appended before the queue: a test never waits on the thread)
        self.lines: list = []
        self.keep_lines = 0

    def _run(self) -> None:
        while True:
            lvl, line = self.q.get()
            try:
                logger.log(lvl, "%s", line)
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            finally:
                self.pending = max(0, self.pending - 1)

    def emit(self, line: str, level: int = logging.INFO) -> str:
        if self.keep_lines:
            self.lines.append(line)
            del self.lines[: max(0, len(self.lines) - self.keep_lines)]
        # review-vramhaus-s1-1108 B4: the real queue depth (``pending`` is updated by two threads without a lock: a drifted count silenced every line)
        if self.q.qsize() > self.MAX_PENDING:  # a hung handler: drop, never grow without bound and never wait
            self.dropped += 1
            return line
        if self._t is None and self._lock.acquire(blocking=False):
            try:
                if self._t is None:
                    self._t = threading.Thread(target=self._run, name="formhp-vramhaus-log", daemon=True)
                    self._t.start()
            finally:
                self._lock.release()
        self.pending += 1
        self.q.put((level, line))
        return line


_LOG = _LineSink()


# ---------------------------------------------------------------------------------------------------------------------------
# value types
# ---------------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Snapshot:
    """The host mirror of ONE card (immutable; a decision reads one reference)."""

    card: int
    total_mib: float
    #: owner kind -> MiB (measured where a measurement exists; ``src`` names the source)
    owners: Mapping[str, float]
    src: Mapping[str, str]
    #: measured free VRAM a new allocation of the pass gets (host: CHUNK-FIT's avail = driver-free + usable allocator cache - booked side
    #: transients - user reserve; the room's lent rows are in it), MiB, at ``free_t``
    free_mib: float
    free_t: float
    #: soft plan line ABOVE that free (plan target, ~1 GB) and the hard floor ABOVE it (near-OOM 400 + OOM step)
    plan_line_mib: float
    hard_floor_mib: float
    #: one slot per layer of the expert arena (bytes of mapped(1)), the room's ceiling, partner places free for victims
    slot_mib: float = 0.0
    room_ceiling_mib: float = 0.0
    #: -1 = not measured (S1: KVELASTIC chooses the victims as before; S2 feeds the cascade's free partner places here)
    partner_free_places: int = -1
    #: the held pass pool's measured reusable free bytes (MemPool snapshot, less the measured creep)
    pool_free_mib: float = 0.0
    #: measured relocation rate of one victim (one expert-layer move) to a partner place: the per-move slope of the job cost line (ms), 0 = unknown
    move_ms_per_slot: float = 0.0
    #: formhp-haus3080-1109 LEIH-ETA: the job cost line's fixed part (ms per relocation job: plan, stage, commit), 0 = not measured
    move_fixed_ms: float = 0.0
    #: MiB of ONE move (one expert on one layer, formhp_plan.expert_layer_bytes) -- converts a grant's slots (``slot_mib`` = one slot on every layer) into
    #: moves; 0 = unknown (a slot then counts as one move, the old arithmetic)
    move_mib: float = 0.0
    #: the card can lend expert rows to a pass (host: the KVELASTIC arena; a 3080 peer: False until S5b unmaps peer rows)
    lend_ok: bool = True
    seq: int = 0
    #: v100lend-host-1110 (contract v2 §5.6): the lent room is IN the driver's free figure -- a V100 RELEASES its tail (the VMM chunks leave the card, NVML-free rises by exactly
    #: those bytes), unlike a 3080 whose lent rows stay mapped (its pool allocates into them, NVML-free does not move). ``free_mib`` of such a card is already
    #: ``NVML - the room's unused part``, so a standing room is NOT added to the decision's base again (``pass_start``: ``target = lack``, not ``room + lack``)
    room_in_nvml: bool = False
    #: formhp-roomoom-1110: the DRIVER's free MiB read AT the planning event (``mem_get_info``, never a mirror), None = not read. ``free_mib`` (CHUNK-FIT's avail) counts the
    #: allocator cache a pass can take; a grant never counts on more FREE than this less the hard floor (the cache's bytes may sit on other streams / in fragments)
    live_free_mib: Optional[float] = None
    #: formhp-roomoom-1110: when ``live_free_mib`` was read (the account's clock); ``live_free_mib`` < 0 = the event's ask gave NO figure (3080 without NVML / a V100 whose ask failed):
    #: the grant counts no free (named), it never takes an older reported value
    live_free_t: float = -1e18

    def free_above_plan(self) -> float:
        return float(self.free_mib) - float(self.plan_line_mib)

    def free_above_hard(self) -> float:
        return float(self.free_mib) - float(self.hard_floor_mib)

    def room_mib(self) -> float:
        return float(self.owners.get(ROOM, 0.0))

    def table(self) -> str:
        own = ",".join(f"{k}:{int(round(v))}" for k, v in self.owners.items() if abs(v) >= 0.5)
        return f"{{{own}}}"


@dataclass(frozen=True)
class Ask:
    """A consumer's request at an event. ``need_mib`` = the MEASURED demand of the intended use (the consumer's measured price of the
    width it wants, WITHOUT any pool credit: the household subtracts the pool's measured free bytes itself), ``min_mib`` = the smallest
    useful use, ``need_src`` "measured" / "seed" (named in the line)."""

    consumer: str
    need_mib: float
    min_mib: float = 0.0
    need_src: str = "measured"
    rows: int = 0
    #: the consumer may take expert slots (room) for the part the free VRAM does not carry
    may_lend: bool = True
    #: the consumer's width needs no room: rows <= the width that fits as it is -- a pass that fits the card above the hard floor books no lend for the soft plan line
    fits_as_is: bool = False
    #: qwen-1224 (FORMHP-SOFT-LINE): the free MiB a pass that runs NOW may count on, down to the card's hard line (``ChunkFit._over_hard``); None = down to the plan line, as an ask that plans
    free_over_mib: Optional[float] = None
    #: S5a: how the need splits into Posten ((name, MiB), ...: pf2b_regionen / pf2b_stufe / pf2b_graph); a label of the ask, never a second decision --
    #: the decision is made on ``need_mib``; empty = no split
    posten: Tuple[Tuple[str, float], ...] = ()
    #: pf5l3f-1114: the ask lives INSIDE the room the running pass holds (the PF2b host extra: the episode IS the prefill, the next passes' own asks carry the extra on top of their price --
    #: formhp_chunk_fit._pf2b_host_extra -- and run narrower): the standing-room NET sizing applies although the room is IN USE; the ceiling must leave the pass a floor
    inside_room: bool = False
    #: formhp-pf2b-roomkeep-1125 (219): MiB of ``need_mib`` the consumer ALREADY HOLDS on this card -- a READY PF2b episode's pass before this one RAN with that
    #: need in this room (its pool, its stream blocks, what it took outside: allocated / cached, this pass's again). The room grows only for what the need is MORE
    covered_mib: float = 0.0
    #: formhp-pf2b-preproom-1125 (222a): MiB the 5090's room may stand at after this ask (0 = no cap) -- a layer-bound PF2b attempt is being prepared and the
    #: episode will ask ITS need; today's pass runs narrower instead of moving victims to the partner cards whose rows the attempt's LEND is binding
    room_cap_mib: float = 0.0


@dataclass(frozen=True)
class Grant:
    ok: bool
    #: signed change of the room: > 0 lend this much more, < 0 give this much back (surplus), MiB
    room_delta_mib: float
    #: the room after the change (what the consumer asks the arena for), MiB
    room_target_mib: float
    from_free_mib: float       # out of free VRAM above the plan line (or, soft, above the hard floor)
    from_pool_mib: float       # out of the held pass pool's measured free bytes
    lend_slots: int            # slots per layer the delta takes (0 = geometry unknown)
    to_partner: int            # victims to partner VRAM places
    to_cpu: int                # victims to the CPU -- only when no VRAM place is free
    wait: str                  # "" or the physical event the prefill waits on
    max_wait_ms: float
    reason: str
    seq: int = 0
    #: what the card can give this use (free above the plan line + pool + the room it may lend + soft) -- a refused all-or-nothing ask (PF2b) cuts its
    #: next episode against it
    covered_mib: float = 0.0
    #: v100lend-host-1110 R4: the victims the ONE place account of ``book_episode`` sent to each partner card's homes (card -> count); empty = no account (the single number ``to_partner``)
    to_partner_by_card: Mapping[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Return:
    give_mib: float
    stand: bool
    reason: str
    seq: int = 0


@dataclass(frozen=True)
class TickFacts:
    """formhp-vramboss-s4-1109 S4b: what the scheduler's round tick knows when the 5090's room stands (``handback_tick``); the hook only gathers these, the
    Hauptverteiler decides (``Hauptverteiler.tick``). One field per fact the old hook formula read."""

    room_mib: float          # ex.transient / MiB
    prefill_waits: bool      # a prefill waits (queue or a chunked request)
    chain_decoded: bool      # a decode round ran in the chain
    next_admitted: int       # requests the next pass takes (long_prefill_waiting), 0 when a decode batch is built / none waits
    kv_blocked: bool         # the decode's KV grow was refused for the room's place since the last look
    decode_batch: bool       # the gate builds a decode batch now (``_HAUS_EV["force"]``)
    event: int               # the scheduler event counter
    why: str                 # the reason text of a pass end


@dataclass(frozen=True)
class WidthPlan:
    """formhp-vramboss-s4-1109 S4: the Hauptverteiler's verdict on the prefill WIDTH of a pass -- a pass must fit on every card, so the host card
    (5090) is priced for ``w`` = min(target, the width the narrowest peer carries). ``room_mib`` / ``price_ms`` = the room a PEER card would need
    and its measured price (S4c; empty in S4a), ``gain_ms`` the pass-line gain that justifies it, ``binding`` = the peer card that cut the width."""

    w: int
    room_mib: Dict[int, float]
    price_ms: Dict[int, float]
    gain_ms: float
    binding: Optional[int]
    why: str


@dataclass(frozen=True)
class SeatAsk:
    """formhp-seats-1109: a decode seat asked at its admission (``formhp_seats.SeatRuntime.want``): ``n_live`` seats in use, ``n_want``
    seats wanted, ``mib`` = the VRAM the missing seat pairs hold per card (0 = the 5090; the peers 0 until stage 4)."""

    n_live: int
    n_want: int
    mib: Mapping[int, float]
    why: str = ""
    #: the seats the boot always had: seats up to it are booked whatever the price (Bestandsschutz)
    base: int = 6
    #: formhp-seatexplore-1110: the CXXWARM-HOLD is on -- no foreign request runs, every request of the scheduler is a warm phase's (``formhp_seats.warm_hold``);
    #: a seat above the base whose T(n) or victim price is unmeasured is then EXPLORED (booked, physical limit kept) instead of waiting for a measurement only these phases can make
    warm_hold: bool = False
    #: formhp-seathold-1110: the boot's engage keeps the seat pairs mapped for the warm phases -- the arena gave their place (``HostKvElastic.set_seat_hold``) and the runtime
    #: checked the driver's free above the hard floor AFTER it; the book names it (rule ``warm-hold``) and counts it as the seats' bytes, not as a room
    hold: bool = False
    #: qwen-sitzraum-1223: the asker makes the place it lacks itself, before it maps (``SeatRuntime._graph_room``: the arena drops the coldest experts of every layer), and gives the
    #: booking back when that fails -- a yes with nothing free yet is then no overbooking
    room: bool = False
    #: pd-v100 1223: the asker's own look at the card said yes (driver free + the torch cache it hands back before the map, less what is on its way): no expert has to leave for these pages
    fits: bool = False
    #: qwen-1224: what the card lacks for these pages and the smallest prompt pass behind them (``SeatRuntime._short_mib``: the very bytes the asker makes room for behind a yes); None = he does not say
    short: Optional[float] = None


@dataclass(frozen=True)
class SeatGrant:
    ok: bool
    n: int
    victims_mib: float
    price_ms: float
    gain: float
    reason: str
    #: "umzug" (pd-v100 1223, refused: the experts of the rows it needs are moving to partner cards) / "free" (over the plan line) / "bestand" (seat <= base) / "gewinn" (measured gain > price) / "erkundung" / "erkundung-hold" (CXXWARM-HOLD, formhp-seatexplore-1110) / "warm-hold" (the boot's seats held for the warm phases, formhp-seathold-1110) / "warten"
    rule: str = ""
    #: formhp-sitze2-1111: the MiB that could STILL be booked physically after this event's measurement (the chunk-fit avail over the hard floor the decision measured); None = unknown.
    #: Only a REFUSAL names it (the figure the next ask compares against); a booked grant keeps None.
    fit_mib: Optional[float] = None


@dataclass(frozen=True)
class GraphGrant:
    """formhp-bigresume-1110: the Hauptverteiler's answer to a graph rung's resume (``Hauptverteiler.graph_resume_book``). ``ok`` = the rung's MiB are on the card at this event
    (the driver's live free less the hard floor covers them); ``live_cap_mib`` = that live figure at the event (None = unreadable); ``victims_mib`` = the MiB the grant had to make
    free first (grown rows given back, cold experts discarded to their RAM copy); ``granted_by`` = ``haus``; ``reason`` names a refusal."""

    ok: bool
    mib: float
    live_cap_mib: Optional[float]
    victims_mib: float
    reason: str
    granted_by: str = "haus"


@dataclass(frozen=True)
class SeatReleaseAsk:
    """formhp-seatcompact-1110: the seat runtime reports FACTS at a request end (``formhp_seats.SeatRuntime._release_verdict``) and asks what to do with its mapped seat
    pairs. It carries no threshold: ``need_pairs`` is the geometry's answer for ``n_live`` (the pairs whose seats carry them), ``blocked`` a fact (a live request holds a
    row / id above those pairs, or the map thread found the pair stranded), ``driver_free_mib`` the driver's free VRAM of the card read at this event."""

    n_live: int
    need_pairs: int
    mapped_pairs: int
    pair_mib: Mapping[int, float]
    blocked: bool = False
    driver_free_mib: Optional[float] = None
    why: str = ""


@dataclass(frozen=True)
class SeatRelease:
    """The Hauptverteiler's instruction: keep ``target_pairs`` pairs mapped (the seat runtime unmaps the rest, after the end fence) and, ``compact``, move a live request
    above the target down first. ``rule``: "frei" (idle seats give their VRAM back to the experts) / "nichts" (nothing above what the live seats need) / "halten"."""

    target_pairs: int
    compact: bool
    why: str
    rule: str = ""
    free_after_mib: Optional[float] = None


class GraphAccount:
    """bs32-1110 A3: the graph rungs of the decode ladder ABOVE the small pool (bs <= ``small``,
    always mapped) are ACCOUNTS of the Hauptverteiler -- one rung one account, one torch_memory_saver tag each. THIS is where "rung k is mapped" is decided; formhp_seats / the
    backend only EXECUTE (map / pause per tag) and report what they did (:meth:`report_state`, :meth:`report_mib`).

    A batch of ``bs`` requests replays the graph of the SMALLEST rung >= bs (the padded bucket), so ``n`` granted seats can replay every rung whose lower neighbour is below ``n``:
    ``needed(n)`` = {rung r : n > the rung below r} (the small pool's ``small`` below the first). 9 seats need only the rung 10 (bs 9 / 10); 12 -> 10, 12; 16 -> 10, 12, 16; the
    rungs above stay unmapped (their MiB are free for the experts). No threshold lives anywhere else. Pure bookkeeping (no device call); one dict write per executor report."""

    def __init__(self) -> None:
        self.small = 8
        self.mib: Dict[int, float] = {}       # rung -> measured MiB (the executor reports it when it pauses the rung's tag)
        self.mapped: Dict[int, bool] = {}     # rung -> physically mapped right now (the executor reports every flip)

    def reset(self) -> None:
        self.small = 8
        self.mib.clear()
        self.mapped.clear()

    def register(self, size: int, small: int) -> None:
        """A decode graph of bucket ``size`` (> ``small``) was captured: the rung exists (born mapped, like every capture)."""
        self.small = int(small)
        self.mib.setdefault(int(size), 0.0)
        self.mapped.setdefault(int(size), True)

    def report_mib(self, size: int, mib: float) -> None:
        self.mib[int(size)] = max(float(mib), self.mib.get(int(size), 0.0))

    def report_state(self, size: int, mapped: bool) -> None:
        self.mapped[int(size)] = bool(mapped)

    def rungs(self) -> list:
        return sorted(self.mib)

    def below(self, size: int) -> int:
        lower = [r for r in self.rungs() if r < int(size)]
        return lower[-1] if lower else self.small

    def needed(self, n_seats: int) -> list:
        return [r for r in self.rungs() if int(n_seats) > self.below(r)]

    def rung_for(self, bs: int) -> Optional[int]:
        """The rung a batch of ``bs`` requests replays (smallest rung >= bs); None at or below the small pool / above every rung."""
        if int(bs) <= self.small:
            return None
        up = [r for r in self.rungs() if r >= int(bs)]
        return up[0] if up else None

    def plan_map(self, n_seats: int) -> Tuple[tuple, float]:
        sizes = tuple(r for r in self.needed(n_seats) if not self.mapped.get(r, True))
        return sizes, float(sum(self.mib.get(r, 0.0) for r in sizes))

    def plan_release(self, n_seats: int) -> Tuple[tuple, float]:
        need = set(self.needed(n_seats))
        sizes = tuple(r for r in self.rungs() if r not in need and self.mapped.get(r, True))
        return sizes, float(sum(self.mib.get(r, 0.0) for r in sizes))

    def mapped_mib(self) -> float:
        return float(sum(m for r, m in self.mib.items() if self.mapped.get(r, True)))

    def mapped_rungs(self) -> int:
        return sum(1 for r in self.mib if self.mapped.get(r, True))


#: the process's one account (the Hauptverteiler instance and a seat runtime without one read the same bookkeeping)
GRAPHS = GraphAccount()


class GraphOnly:
    """The graph decisions without a Hauptverteiler instance (a seat runtime whose boss is off): the same account, no ledger lines."""

    def graph_plan_map(self, n_seats: int, why: str = "") -> Tuple[tuple, float]:
        return GRAPHS.plan_map(n_seats)

    def graph_plan_release(self, n_seats: int, why: str = "") -> Tuple[tuple, float]:
        return GRAPHS.plan_release(n_seats)

    def graph_resume_book(self, size: int, mib: float, why: str = "", room_fn: Any = None) -> "GraphGrant":
        # formhp-bigresume-1110: a seat runtime without a boss instance still books the rung's resume at the process's Hauptverteiler (the ONE decision path)
        return BOSS.graph_resume_book(size, mib, why, room_fn)


GRAPH_ONLY = GraphOnly()


def seat_explore_unmeasured_on() -> bool:
    """formhp-z4seat-1115: a seat above the base with an unmeasured gain / price is explored outside the CXXWARM-HOLD too (default ON; ``FLLIPER_FORMHP_SEAT_EXPLORE_UNMEASURED=0`` = the
    old wait, kept for the tests that pin the wait-for-the-measurement event path)."""
    return str(os.environ.get("FLLIPER_FORMHP_SEAT_EXPLORE_UNMEASURED", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def seat_gain_price(n_now: int, n_new: int, t_ms: Mapping[int, float], tok_per_round: float, price_ms: Optional[float], lifetime_s: Optional[float],
                    cold_tok_s: float = 0.0) -> Tuple[Optional[float], Optional[float], str]:
    """formhp-seats-1109 rule 3 (pure): ``(gain tok/s, price tok/s, why)`` of going from ``n_now`` to ``n_new`` seats. T(n) = DSTEP eff ms per round at
    bs ``n`` (measured, >= 4 windows each, the EFF-GUARD assignment). gain = tok_per_round x (n_new / T(n_new) - n_now / T(n_now)) x 1000. price = the
    out + back ms of the victims (``price_ms``, S4: measured per destination) x the tok/s the decode makes now / the seat's median lifetime + the
    cold rate (EFF-GUARD medians beside a room against without, per second). None gain = T(n_new) or T(n_now) not measured; None price = not measured."""
    t_new, t_now = t_ms.get(int(n_new)), t_ms.get(int(n_now))
    if int(n_now) <= 0:
        # formhp-z4seat-1115 (Z4W2 D-Log Z.72766: ``7 seats wanted, 2 granted ... T(0) ungemessen``): an empty batch has no decode window (``note_seat_window``: bs >= 1), so T(0) can
        # never be measured; its rate is 0, the gain is the whole rate at n_new
        # formhp-seat0b-1121: taken from the Z1 line word for word (desk/z1-auf-basis19 7fb02a347f) in place of step 30 (033d18f922), which answered a KNOWN price
        # of 0 here -- that sent the ask down the UNCHECKED exploration branch: P2B106 / P2B107 booked 8 seats on a full card, "FORMHP-SEATS MAP FAILED
        # pairs=[0, 1, 2]: StateCacheError: cuMemCreate(device 10 MiB) failed: CUDA_ERROR_OUT_OF_MEMORY -- the request keeps waiting", 182 s, boot fail. The
        # price of an unmeasured move stays UNKNOWN; the ask is explored with the physical limit (the branch in seat_book below).
        rate_now, t_now_txt = 0.0, "leerer Batch (Rate 0)"
    else:
        if not t_now or float(t_now) <= 0:
            return None, None, f"T({n_now}) ungemessen"
        rate_now = float(tok_per_round) * int(n_now) / float(t_now) * 1000.0
        t_now_txt = f"T({n_now})={float(t_now):.1f} ms"
    price = None
    if price_ms is not None and lifetime_s and float(lifetime_s) > 0:
        price = float(price_ms) / 1000.0 * rate_now / float(lifetime_s) + float(cold_tok_s)
    if not t_new or float(t_new) <= 0:
        return None, price, f"T({n_new}) ungemessen"
    gain = float(tok_per_round) * (int(n_new) / float(t_new) - (int(n_now) / float(t_now) if int(n_now) > 0 else 0.0)) * 1000.0
    return gain, price, f"{t_now_txt} T({n_new})={float(t_new):.1f} ms"


# ---------------------------------------------------------------------------------------------------------------------------
# the household
# ---------------------------------------------------------------------------------------------------------------------------
class Haushalt:
    """The ONE decider of a card. Public methods are the events; each answers from the current :class:`Snapshot` in O(1)."""

    def __init__(self, card: int, total_mib: float, *, plan_line_mib: float = PLAN_FREE_MIB, hard_floor_mib: float = NEAR_OOM_MIB,
                 clock: Callable[[], float] = time.monotonic, sink: Optional[_LineSink] = None, lend_ok: bool = True, room_in_nvml: bool = False) -> None:
        self.clock = clock
        self.sink = sink if sink is not None else _LOG
        hard = max(0.0, float(hard_floor_mib))
        # review-vramboss-1109 R4: ``lend_ok`` set at construction -- the partner arming (3080 / V100) published it afterwards under a BLOCKING
        # ``with h._lock``; since S1 that is the Hauptverteiler's ONE lock (the scheduler thread arming a V100 at its first ask waited on another card's
        # measurement -- condition 4: a decision never waits)
        self._snap = Snapshot(card=int(card), total_mib=float(total_mib), owners={}, src={}, free_mib=0.0, free_t=-1e18,
                              plan_line_mib=max(hard, float(plan_line_mib)), hard_floor_mib=hard, lend_ok=bool(lend_ok),
                              room_in_nvml=bool(room_in_nvml))
        #: held ONLY to swap the snapshot; decisions take it non-blocking (condition 4). formhp-vramboss-1109: the Hauptverteiler's ONE lock (every card's
        #: account shares it: one lock, one decision path); FLLIPER_FORMHP_VRAMBOSS=0 = a lock per card as before
        self._lock = BOSS.lock_for_account()
        self._seq = 0
        self.state = IDLE
        self._stand_t: Optional[float] = None
        self._stand_mib = 0.0
        #: scheduler event count at the last pass_end that left the room standing (an event without a pass gives it back)
        self.stand_event = -1
        # FEATURE-EFFECT accumulators (MiB*s), folded at events / background measurements only
        self.fe_free_cold_mib_s = 0.0
        self.fe_held_mib_s = 0.0
        #: EPISODE: room standing inside an open prefill episode (MiB*s) -- the episode's price, kept apart from held_after_end (a stand the rule disallows)
        self.fe_episode_held_mib_s = 0.0
        self._stand_episode = False
        self.fe_t0 = clock()
        self._idle_prev: Optional[Tuple[float, int]] = None
        self.counters: Dict[str, int] = {}
        self.stale_answers = 0
        #: the last pass end gave the room back and no pass came since: a repeated give (the return still running, transient > 0 at the next
        #: ticks) is counted, not logged again
        self._gave = False
        # S2: the open physical-wait episode {kind, t0, n, waited, said}, measured spans per kind (ms), the prefill passes (t, rows, ms, during)
        self._wait_ep: Optional[Dict[str, Any]] = None
        #: the room that LANDED last (room_landed) -- the rise that closes a wait episode is measured against it (S2-A)
        self._landed_room = 0.0
        #: lend / need of every lending pass_start (FEATURE-EFFECT lend_over_need; 230v7v median 2.7x)
        self._lend_ratio: list = []
        #: the victims the last lending pass_start sent to partner places (the cold-start bound of a "victims" wait: x the measured relocation ms per slot)
        self._last_to_partner = 0
        self.wait_spans: Dict[str, list] = {}
        self._passes: list = []
        self.fe_wait_ms = 0.0
        self.fe_relocations: list = []
        #: EPISODE: measured relocation job ms per direction ("out" / "back"): a return inside a prefill episode costs one back job + one out job
        self._reloc_ms: Dict[str, list] = {}
        #: LEIH-ETA (formhp-haus3080-1109): (moves, job ms) of the last relocation jobs -> the move cost line; the moves of the last lend's victims
        self._reloc_jobs: list = []
        #: formhp-relocev-1109 S0: the same, per relocation mode (idle | decode | chain | run) -- measured only
        self._reloc_jobs_mode: Dict[str, list] = {}
        self._last_moves = 0
        #: formhp-pfwidth-1109 F-B instrument: per target (partner / v100 / cpu) the wall ms per move of the last relocation jobs, and the jobs' work vs wait split
        self._move_ms_by_target: Dict[str, list] = {}
        self._reloc_work_wait: list = []   # (work_ms, wait_ms) per job
        #: EPISODE-DECODE (formhp-haus3080-1109): the room the last pass_start granted (MiB) -- a decode batch beside a standing room above it ends the episode
        self._last_target: Optional[float] = None
        #: review-vramboss-1109 R2: (room, grant) of the last F3 surplus trim said -- its repeats until it lands are counted, not said again
        self._trim_said: Optional[Tuple[int, int]] = None
        #: formhp-f5bedarf-1110 F5-2: the same cell for the PASS-END stand trim (its own: a pass end trim and a decode-batch trim of one (room, grant) pair are separate decisions)
        self._stand_trim_said: Optional[Tuple[int, int]] = None
        #: formhp-roomoom-1110 ROOM-RETURN: measured spans give-back start -> every lent row back, i.e. the arena mapped again (ms; ``note_returned``), target p90 < 50 ms
        self._returned_spans: list = []
        #: formhp-roomoom-1110 ROOM-GRANTED: the time of the FIRST lending ask not yet landed (``_pass_start``) and the measured spans ask -> landed (ms; ``room_landed``) --
        #: the target: p90 < 50 ms (the victims are discarded, not copied first)
        self._grant_t: Optional[float] = None
        self._granted_spans: list = []
        self._relend_line_t = float("-inf")   # formhp-return-after-pass-1111: the throttle of the RELEND-COST line
        self._gate_waits: list = []             # the decode launch's waits at the hand-back gate (ms), for the RELEND-COST line

    # -- the mirror ---------------------------------------------------------------------------------------------------------
    @property
    def snapshot(self) -> Snapshot:
        return self._snap

    def _publish(self, **kw: Any) -> Snapshot:
        """Swap the mirror (``_lock`` held by the caller)."""
        self._seq += 1
        s = replace(self._snap, seq=self._seq, **kw)
        self._snap = s
        return s

    def _count(self, k: str, n: int = 1) -> None:
        self.counters[k] = self.counters.get(k, 0) + n

    def measure(self, *, free_mib: Optional[float] = None, owners: Optional[Mapping[str, float]] = None,
                src: Optional[Mapping[str, str]] = None, plan_line_mib: Optional[float] = None,
                hard_floor_mib: Optional[float] = None, slot_mib: Optional[float] = None,
                room_ceiling_mib: Optional[float] = None, partner_free_places: Optional[int] = None,
                pool_free_mib: Optional[float] = None, move_ms_per_slot: Optional[float] = None,
                move_fixed_ms: Optional[float] = None, move_mib: Optional[float] = None,
                t: Optional[float] = None, live_free_mib: Optional[float] = None) -> bool:
        """A measured value arrives. Decides nothing. Never waits: a busy lock drops this reading (the next one comes) -> False."""
        if not self._lock.acquire(blocking=False):
            self._count("measure_skipped")
            return False
        try:
            s = self._snap
            kw: Dict[str, Any] = {}
            if free_mib is not None:
                kw.update(free_mib=float(free_mib), free_t=self.clock() if t is None else float(t))
            if owners is not None:
                o = dict(s.owners)
                o.update({k: float(v) for k, v in owners.items()})
                kw["owners"] = o
            if src is not None:
                ss = dict(s.src)
                ss.update(src)
                kw["src"] = ss
            for name, v in (("plan_line_mib", plan_line_mib), ("hard_floor_mib", hard_floor_mib), ("slot_mib", slot_mib),
                            ("room_ceiling_mib", room_ceiling_mib), ("pool_free_mib", pool_free_mib),
                            ("move_ms_per_slot", move_ms_per_slot), ("move_fixed_ms", move_fixed_ms), ("move_mib", move_mib)):
                if v is not None:
                    kw[name] = max(0.0, float(v))
            if partner_free_places is not None:
                kw["partner_free_places"] = max(0, int(partner_free_places))
            if live_free_mib is not None:
                kw["live_free_mib"] = max(0.0, float(live_free_mib)) if float(live_free_mib) >= 0.0 else -1.0
                kw["live_free_t"] = self.clock() if t is None else float(t)
            if kw:
                self._publish(**kw)
            return True
        finally:
            self._lock.release()

    def note_idle(self, free_above_line_mib: float, decode_rounds_total: int, lent: bool, t: Optional[float] = None) -> None:
        """FEATURE-EFFECT feed from the ledger's background evaluation (never the round path): the free VRAM above the runtime line
        that sat beside decode rounds which ran while the room was lent (cold: the victims compute on CPU / partner)."""
        now = self.clock() if t is None else float(t)
        prev = self._idle_prev
        self._idle_prev = (now, int(decode_rounds_total))
        if prev is None:
            return
        dt = max(0.0, min(now - prev[0], FREE_FRESH_S))
        if lent and int(decode_rounds_total) > int(prev[1]) and free_above_line_mib > 0:
            self.fe_free_cold_mib_s += float(free_above_line_mib) * dt
        if int(self._snap.card) == 0 and boss_on():
            BOSS.note_round_sample(bool(lent))   # formhp-vramboss-1109 EFF-GUARD: the DSTEP window's room state (background, never the round path)

    # -- decisions ----------------------------------------------------------------------------------------------------------
    def _decide_lock(self) -> bool:
        ok = self._lock.acquire(blocking=False)
        if not ok:
            self.stale_answers += 1
        return ok

    def move_cost(self, moves: float) -> Tuple[float, str]:
        """LEIH-ETA (formhp-haus3080-1109): the measured ms ``moves`` victims (expert-layer moves) take = the job cost line's fixed part + moves x its
        per-move slope (``note_relocation``: least squares over the last RELOC_FIT_KEEP jobs; fewer / no spread: the throughput, no fixed part). O(1)."""
        s = self._snap
        n = max(0.0, float(moves))
        if not self.move_measured() or n <= 0:
            return 0.0, "nicht gemessen"
        fx = max(0.0, float(s.move_fixed_ms))
        return fx + n * float(s.move_ms_per_slot), (f"{fx:.0f} ms fix + {n:.0f} x {s.move_ms_per_slot:.2f} ms/Zug" if fx > 0
                                                    else f"{n:.0f} x {s.move_ms_per_slot:.2f} ms/Zug")

    def move_measured(self) -> bool:
        s = self._snap
        return s.move_ms_per_slot > 0 or s.move_fixed_ms > 0

    def moves_of_slots(self, slots: int, s: Optional[Snapshot] = None) -> int:
        """LEIH-ETA: the expert-layer moves ``slots`` lent slots (one slot on every layer, ``slot_mib``) carry -- slot MiB / one move's MiB; unknown move
        size: one move per slot (the old arithmetic). 230v7x6: 1 slot = 1068 MiB carried 320-323 victims ("slots 1 opfer partner=1 ... max 15 ms")."""
        s = self._snap if s is None else s
        if int(slots) <= 0:
            return 0
        if s.move_mib > 0 and s.slot_mib > 0:
            return int(round(int(slots) * float(s.slot_mib) / float(s.move_mib)))
        return int(slots)

    def pass_start(self, ask: Ask) -> Grant:
        """pass_start -- decided by the Hauptverteiler (formhp-vramboss-1109, ``BOSS``): this card's account books, the boss decides."""
        return BOSS.pass_start(self, ask)

    def room_landed(self, mib: float) -> None:
        """What the room really holds after the consumer's grow / give-back (a refused grow lent nothing) -- a measurement.

        review-vramhaus-s1-1108 S2-A: the rise is measured against the room that LANDED last (``_landed_room``), never against the mirror ``pass_start``
        wrote ahead (that made every landed grow look flat: no span measured, the wait never armed). A5: the state flags (wait episode, IDLE, the stand)
        are set whatever the mirror's lock does; only the owner row needs it."""
        _placer_event("room_landed")   # formhp-placer-1113
        m = max(0.0, float(mib))
        prev = float(self._landed_room)
        self._landed_room = m
        if self._wait_ep is not None and m > prev + 1e-6:
            self._close_wait(granted=True)   # S2: the lend landed after refusals -- the span is measured
        if m > prev + 1e-6 and self._grant_t is not None:
            self._note_granted(m - prev)
        elif m <= prev + 1e-6 and m <= 0:
            self._grant_t = None   # nothing lent any more: an ask that never landed is no span of a later lend
        if m <= 0:
            self.state = IDLE
            self._end_stand(consumed=False)
        if not self._lock.acquire(blocking=False):
            self._count("measure_skipped")
            return
        try:
            o = dict(self._snap.owners)
            o[ROOM] = m
            self._publish(owners=o)
        finally:
            self._lock.release()
        if m <= 0 and int(self._snap.card) == 0 and BOSS is not None:
            BOSS.surplus_event("room_landed")   # formhp-surplus-1109 F2: the give-back (a prefill's room / an episode trim) landed -- the rows are home, what is over the plan line grows

    def note_gate_wait(self, ms: float, why: str = "") -> None:
        """formhp-return-after-pass-1111: the decode launch waited ``ms`` at the hand-back gate (0 = it started at once, ``why`` = released / back / owed / timeout). O(1)."""
        self._gate_waits.append(max(0.0, float(ms)))
        del self._gate_waits[: max(0, len(self._gate_waits) - 256)]

    def _note_granted(self, rose_mib: float) -> None:
        """formhp-roomoom-1110 ROOM-GRANTED: a lend landed -- the span from its first ask to the landing (ms), the target p90 < 50 ms (7xc4d: ``room_granted`` p90 ~9.6 s, "victims-moved
        max 4089 ms"). One line per landing (the first 8, then every 8th), the figures kept for ``granted_effect``. An instrument: never raises."""
        try:
            t0, self._grant_t = self._grant_t, None
            if t0 is None:
                return
            ms = max(0.0, (self.clock() - float(t0)) * 1e3)
            self._granted_spans.append(ms)
            del self._granted_spans[: max(0, len(self._granted_spans) - 256)]
            self._count("room_granted")
            n = int(self.counters.get("room_granted", 0))
            if self.clock() - self._relend_line_t >= RELEND_LINE_S:
                # formhp-return-after-pass-1111 RELEND-COST (the prefill room goes back whole after every pass before a decode round):
                # what the new lend per pass costs -- the span from the ask to the landing, p50 / p90 of the last landings, and how often the return was taken out of
                # the chunked early return of handback_tick. One line per RELEND_LINE_S, never per landing.
                self._relend_line_t = self.clock()
                v2 = sorted(self._granted_spans)
                hk = sys.modules.get("flliper.srt.formhp_scheduler_hooks")
                taken = int((getattr(hk, "RETURN_AFTER_PASS", None) or {}).get("chunked_break", 0)) if hk is not None else 0
                gw = sorted(self._gate_waits)
                gws = (f"decode waited at the hand-back gate n={len(gw)} p50={gw[len(gw) // 2]:.0f} p90={gw[min(len(gw) - 1, int(math.ceil(0.9 * len(gw))) - 1)]:.0f} "
                       f"max={gw[-1]:.0f} ms") if gw else "decode waited at the hand-back gate n=0"
                logger.info("%s RELEND-COST card=%d n=%d p50=%.0f p90=%.0f ms per re-lend (the room goes back after every prefill pass before a decode round, FLLIPER_FORMHP_RETURN_AFTER_PASS; "
                            "returns taken out of the chunked early return: %d; %s)", MARK, int(self._snap.card), len(v2), v2[len(v2) // 2],
                            v2[min(len(v2) - 1, int(math.ceil(0.9 * len(v2))) - 1)], taken, gws)
            if n <= 8 or n % 8 == 0:
                v = sorted(self._granted_spans)
                p50, p90 = v[len(v) // 2], v[min(len(v) - 1, int(math.ceil(0.9 * len(v))) - 1)]
                self._line("room_granted", f"span_ms={ms:.1f} rose={rose_mib:.0f} MiB n={n}", self._snap.table(), self._snap.table(), self._snap.free_mib,
                           f"gelandet p50 {p50:.0f} p90 {p90:.0f} ms (Ziel p90 < 50 ms)", "Ask -> Landung")
        except Exception as exc:  # noqa: BLE001 -- an instrument
            BOSS.instrument_error("Haushalt._note_granted", exc)

    def note_returned(self, span_ms: float, since_prefill_end_ms: float = -1.0, rows: int = 0, why: str = "", *, map_ms: float = -1.0, copy_ms: float = -1.0,
                      commit_ms: float = -1.0) -> None:
        """formhp-roomoom-1110 ROOM-RETURN: a hand-back CLOSED -- every lent row is back, the arena is mapped again. ``span_ms`` = from the give-back's start (the pass end's decision)
        to the close (``hb['ms_total']``), ``since_prefill_end_ms`` = the executor's own ``ms``. Fed by ``HostKvElastic._handback_log`` (the real event, no timer). Target p90 < 50 ms.
One line per close (the first 8, then every 8th). An instrument: never raises."""
        try:
            ms = max(0.0, float(span_ms))
            self._returned_spans.append(ms)
            del self._returned_spans[: max(0, len(self._returned_spans) - 256)]
            self._count("room_returned")
            n = int(self.counters.get("room_returned", 0))
            if n <= 8 or n % 8 == 0:
                v = sorted(self._returned_spans)
                p50, p90 = v[len(v) // 2], v[min(len(v) - 1, int(math.ceil(0.9 * len(v))) - 1)]
                self._line("room_return", f"span_ms={ms:.1f} map_ms={float(map_ms):.1f} copy_ms={float(copy_ms):.1f} commit_ms={float(commit_ms):.1f} since_prefill_end_ms={float(since_prefill_end_ms):.1f} rows={int(rows)} n={n}", self._snap.table(), self._snap.table(),
                           self._snap.free_mib, f"zurück p50 {p50:.0f} p90 {p90:.0f} ms (Ziel p90 < 50 ms)", why or "Arena wieder gemappt")
        except Exception as exc:  # noqa: BLE001 -- an instrument
            BOSS.instrument_error("Haushalt.note_returned", exc)

    def relend_ms(self) -> Optional[float]:
        """EPISODE: the measured price of giving the room back inside a prefill episode and lending it again -- median back job + median out job
        (``note_relocation``, per direction). None while neither direction was measured (the episode then holds until it ends).
        R9 (formhp-vramboss-s4-1109, design S3): with the Hauptverteiler ON it is first the measured back + out price of the cards the last lend's victims
        went to (``BOSS.relend_from_targets``); the account medians below hold while any of those cards is unmeasured on either side."""
        if boss_on() and int(self._snap.card) == 0:
            # review-vramboss-s4-1109 B4: only the 5090's account -- ``last_targets`` are the 5090 room's victims; a partner card's account (no relocation of its
            # own: ``note_relocation`` is fed for card 0 only) keeps its own medians (None = the one-event rule), as before R9. The price is for the WHOLE
            # standing room (the moves its MiB carry), not for the last lend's moves (a top-up of a few moves priced the episode's bound at a few ms).
            s = self._snap
            room_moves = int(round(s.room_mib() / float(s.move_mib))) if (s.move_mib > 0 and s.room_mib() > 0) else None
            got = BOSS.relend_from_targets(room_moves)
            if got is not None:
                BOSS.relend_basis = got[1]
                return got[0]
        BOSS.relend_basis = ""
        tot, any_ = 0.0, False
        for d in ("back", "out"):
            v = sorted(self._reloc_ms.get(d) or [])
            if v:
                tot += float(v[len(v) // 2])
                any_ = True
        if any_:
            return tot
        # qwen-uebertrag-1223 (q12): since the buffer swap (19.11.) no room job runs, so neither direction above is ever measured -- the episode had no bound and fell back to the
        # one-event rule for good (run 5: "Rückgabe + Neu-Leihe noch nicht gemessen (kein out/back-Job): ... zurück 6844 MiB" with 71 000 rows waiting). The room itself is
        # measured: the ask -> the landing of a lend (ROOM-GRANTED) and the give-back -> the last row home (ROOM-RETURN)
        g, r = sorted(self._granted_spans), sorted(self._returned_spans)
        if g and r:
            BOSS.relend_basis = f"Median Leihe {g[len(g) // 2]:.0f} + Rückgabe {r[len(r) // 2]:.0f} ms am Raum selbst"
            return float(g[len(g) // 2]) + float(r[len(r) // 2])
        return None

    def episode_keeps(self) -> Tuple[bool, str]:
        """episode_keeps -- decided by the Hauptverteiler (formhp-vramboss-1109, ``BOSS``): this card's account books, the boss decides."""
        return BOSS.episode_keeps(self)

    def pass_end(self, next_admitted: bool, event: int = -1, why: str = "", room_mib: Optional[float] = None,
                 episode_open: bool = False) -> Return:
        """pass_end -- decided by the Hauptverteiler (formhp-vramboss-1109, ``BOSS``): this card's account books, the boss decides."""
        return BOSS.pass_end(self, next_admitted, event=event, why=why, room_mib=room_mib, episode_open=episode_open)

    def decode_break(self, room_mib: Optional[float] = None, episode_open: bool = False) -> Return:
        """decode_break -- decided by the Hauptverteiler (formhp-vramboss-1109, ``BOSS``): this card's account books, the boss decides."""
        return BOSS.decode_break(self, room_mib=room_mib, episode_open=episode_open)

    def tick(self, f: "TickFacts") -> Return:
        """The round tick's facts (S4b) -- the Hauptverteiler decides: episode open / decode break / pass end, and the peer rooms' return."""
        return BOSS.tick(self, f)

    def note_pass(self) -> None:
        """note_pass -- decided by the Hauptverteiler (formhp-vramboss-1109, ``BOSS``): this card's account books, the boss decides."""
        BOSS.note_pass(self)

    def standing(self) -> bool:
        """The room stands for an admitted next pass (one attribute read; the gate asks it before a decode batch)."""
        return self.state == STANDING

    def request_end(self, aborted: bool = False) -> Return:
        """request_end -- decided by the Hauptverteiler (formhp-vramboss-1109, ``BOSS``): this card's account books, the boss decides."""
        return BOSS.request_end(self, aborted=aborted)

    def swap_commit(self, *, partner_free_places: Optional[int] = None, move_ms_per_slot: Optional[float] = None,
                    experts_mib: Optional[float] = None) -> bool:
        """Swap-Commit (cascade): partner places / expert slots changed -- a measurement, decides nothing."""
        self._count("swap_commit")
        return self.measure(partner_free_places=partner_free_places, move_ms_per_slot=move_ms_per_slot,
                            owners=None if experts_mib is None else {EXPERTS: experts_mib})

    # -- S2: physical waits instead of narrow passes ----------------------------------------------------------------------------
    def wait_bound_ms(self, kind: str) -> Optional[float]:
        sp = self.wait_spans.get(span_kind(kind)) or []
        return _p90(sp) if len(sp) >= WAIT_MIN_SAMPLES else None

    def wait_median_ms(self, kind: str) -> Optional[float]:
        sp = sorted(self.wait_spans.get(span_kind(kind)) or [])
        return sp[len(sp) // 2] if len(sp) >= WAIT_MIN_SAMPLES else None

    def narrow_pass_ms(self) -> Optional[float]:
        """Median ms of the measured 64-row passes (FORMHP-PFPAUSE), None before WAIT_MIN_SAMPLES of them."""
        v = sorted(p[2] for p in self._passes if int(p[1]) <= 64)
        return v[len(v) // 2] if len(v) >= WAIT_MIN_SAMPLES else None

    def room_refused(self, kind: str, decode_live: bool, t: Optional[float] = None, rest_rows: int = 0,
                     victims: int = 0, phys_short: Optional[str] = None) -> Tuple[bool, float, str]:
        """room_refused -- decided by the Hauptverteiler (formhp-vramboss-1109, ``BOSS``): this card's account books, the boss decides. ``phys_short`` (formhp-roomoom-1110):
        None = the narrow pass fits the card; text = why it does not (``physical_fit``) -- the pass is then held (bounded) instead of run into the OOM."""
        return BOSS.room_refused(self, kind, decode_live, t=t, rest_rows=rest_rows, victims=victims, phys_short=phys_short)

    def _close_wait(self, granted: bool) -> None:
        ep = self._wait_ep
        if ep is None:
            return
        self._wait_ep = None
        # formhp-verein-1111 (review point 4): the closing EVENT of an open room ask for the refill that was refused by it (card 0): remembered once on the executor, delivered at the KV tick
        if int(self._snap.card) == 0 and BOSS is not None:
            try:
                _ex = BOSS._surplus_ex()
                if _ex is not None and getattr(_ex, "_surplus_due", None) is None:
                    _ex._surplus_due = "wait-closed"
            except Exception:  # noqa: BLE001
                pass
        now = self.clock()
        span_ms = (now - float(ep["t0"])) * 1e3
        if granted and now - max(float(ep.get("t_last", ep["t0"])), float(ep.get("hold_until", 0.0))) > EPISODE_GAP_S:
            granted = False   # the lend came long after the last refusal: not this wait's end
        if granted:
            sp = self.wait_spans.setdefault(span_kind(str(ep["kind"])), [])
            sp.append(span_ms)
            del sp[: max(0, len(sp) - WAIT_KEEP)]
            self._count("lend_after")   # formhp-relocev-1109 S0: the lend arrived AFTER the pass start that was refused
            if ep["waited"]:
                self.fe_wait_ms += span_ms
                self._count("wait_granted")
            self._line("room_granted", f"kind={ep['kind']} span_ms={span_ms:.0f} refusals={ep['n']} held_passes={ep['waited']}",
                       self._snap.table(), self._snap.table(), self._snap.free_mib, "Leihe nach Wartestelle" if ep["waited"] else "Leihe",
                       f"Spanne gemessen (p90 {self.wait_bound_ms(str(ep['kind'])) or 0:.0f} ms über {len(sp)})")
        else:
            self._count("wait_aborted")
            self._count("lend_none")   # formhp-relocev-1109 S0: the refused pass's wait ended without a grant

    def note_prefill_pass(self, rows: int, ms: float, t: Optional[float] = None) -> None:
        """A prefill pass ended (FORMHP-PFPAUSE: its rows and extend ms) -- kept for the relocation cost at the next swap commit. O(1)."""
        if int(rows) <= 0 or float(ms) <= 0:
            return
        self._passes.append([self.clock() if t is None else float(t), int(rows), float(ms), False])
        del self._passes[: max(0, len(self._passes) - PASS_KEEP)]

    def note_relocation(self, *, job_id: int, room: str, to_v100: int, to_peer: int, to_cpu: int, moves: int, job_ms: float, rounds: int,
                        t: Optional[float] = None, dests: Optional[Mapping[str, int]] = None, work_ms: Optional[float] = None,
                        mode: str = "", job_kind: str = "", trigger: str = "") -> Dict[str, float]:
        """Swap commit of a job that moved experts (S2 measurement): where the victims went, how long the relocation took, and what
        it cost the prefill -- the passes inside the job's window [commit - job_ms, commit] against same-width passes outside every relocation window
        (ms per row, median). Feeds the measured relocation rate (``move_ms_per_slot``) into the mirror. Bounded work (PASS_KEEP) at the commit event."""
        now = self.clock() if t is None else float(t)
        t0 = now - float(job_ms) / 1e3
        during = [p for p in self._passes if p[0] >= t0]
        for p in during:
            p[3] = True
        base: Dict[int, list] = {}
        for p in self._passes:
            if not p[3]:
                base.setdefault(width_bucket(p[1]), []).append(p[2] / p[1])
        excess = 0.0
        rows = 0
        ms = 0.0
        for p in during:
            b = sorted(base.get(width_bucket(p[1]), []))
            ref = b[len(b) // 2] if b else None
            rows += p[1]
            ms += p[2]
            if ref is not None:
                excess += max(0.0, p[2] - ref * p[1])
        if moves > 0 and job_ms > 0:
            # LEIH-ETA (formhp-haus3080-1109): the job cost line over the last jobs, never the last job alone (a 1-move job is its fixed latency)
            self._reloc_jobs.append((int(moves), float(job_ms)))
            del self._reloc_jobs[: max(0, len(self._reloc_jobs) - RELOC_FIT_KEEP)]
            if mode:   # formhp-relocev-1109 S0: the same jobs per mode (a MEASUREMENT: the decisions above still use the mixed line until the baseline shows the modes apart)
                mj = self._reloc_jobs_mode.setdefault(str(mode), [])
                mj.append((int(moves), float(job_ms)))
                del mj[: max(0, len(mj) - RELOC_FIT_KEEP)]
            fixed, per_move = fit_move_cost(self._reloc_jobs)
            self.measure(move_ms_per_slot=per_move, move_fixed_ms=fixed)
            self._count("reloc_fit")
            if str(room or "") in ("out", "back"):
                r = self._reloc_ms.setdefault(str(room), [])
                r.append(float(job_ms))
                del r[: max(0, len(r) - RELEND_KEEP)]
        if dests:
            # formhp-vramboss-1109 S2: the moves per destination card -> the Hauptverteiler's measured price per target (its target order)
            BOSS.note_dests(dests, float(job_ms), str(room or ""))
            if str(room or "") == "out":
                BOSS.last_targets = {c: int(v) for c, v in ((card_of_dest(k), v) for k, v in dests.items()) if c is not None and int(v) > 0}
        # formhp-pfwidth-1109 F-B instrument (prefill-7xa-ursache-1109.md U2: "Verlagerung an Runden getaktet?"): the relocation's wall ms per move per target
        # kind, and how much of the job's wall was WORK (staging + commit ms of the job) and how much was waiting (scheduler ticks between passes, the peers'
        # acks at their boundary). ``rounds`` is the cascade's tick count (scheduler iterations / round boundaries), NOT decode rounds: the cascade advances one
        # state per tick, and not at all while a forward is in flight (formhp_swap_cascade.scheduler_idle_tick, formhp_cascade_wake.step 'running').
        wait_ms = 0.0
        if moves > 0 and job_ms > 0:
            per_move = float(job_ms) / float(moves)
            for kind, n in (("partner", to_peer), ("v100", to_v100), ("cpu", to_cpu)):
                if int(n) > 0:
                    lst = self._move_ms_by_target.setdefault(kind, [])
                    lst.append(per_move)
                    del lst[: max(0, len(lst) - RELOC_FIT_KEEP)]
        if work_ms is not None and job_ms > 0:
            wait_ms = max(0.0, float(job_ms) - float(work_ms))
            self._reloc_work_wait.append((float(work_ms), wait_ms))
            del self._reloc_work_wait[: max(0, len(self._reloc_work_wait) - RELOC_FIT_KEEP)]
        if moves > 0 and int(rounds) > int(moves):
            self._warn_reloc_wait(job_id, moves, rounds, job_ms, work_ms, wait_ms)
        rec = {"job": float(job_id), "to_v100": float(to_v100), "to_peer": float(to_peer), "to_cpu": float(to_cpu), "moves": float(moves),
               "job_ms": float(job_ms), "rounds": float(rounds), "passes": float(len(during)), "pass_rows": float(rows), "pass_ms": ms,
               "prefill_excess_ms": excess, "work_ms": float(work_ms or 0.0), "wait_ms": float(wait_ms)}
        self.fe_relocations.append(rec)
        del self.fe_relocations[: max(0, len(self.fe_relocations) - 64)]
        self._count("relocations")
        self._line("relocation", f"job={job_id} room={room or '-'} kind={job_kind or '-'} trigger={trigger or '-'} moves={moves} rounds={rounds}", self._snap.table(), self._snap.table(),
                   self._snap.free_mib, f"ziel v100={to_v100} partner={to_peer} cpu={to_cpu} dauer={job_ms:.0f} ms",
                   f"prefill im Jobfenster: {len(during)} Pässe {rows} Zeilen {ms:.0f} ms, Mehrkosten {excess:.0f} ms gegen gleichbreite Pässe "
                   f"außerhalb (Median ms/Zeile je Breite); Arbeit {float(work_ms or 0.0):.0f} ms, Warten {wait_ms:.0f} ms, "
                   f"Ticks je Zug {float(rounds) / max(1, int(moves)):.2f}")
        return rec

    def _warn_reloc_wait(self, job_id: int, moves: int, rounds: int, job_ms: float, work_ms: Optional[float], wait_ms: float) -> None:
        """formhp-pfwidth-1109 F-B instrument: ticks per move > 1 -- a move waited for a tick (a scheduler iteration / a round boundary / a pass end), not for work.
        First line and every ``RELOC_WAIT_WARN_EVERY``-th named (counted ``reloc_wait_warn``); the figures of every job stay in the relocation line."""
        self._count("reloc_wait_warn")
        n = int(self.counters.get("reloc_wait_warn", 0))
        if n != 1 and n % RELOC_WAIT_WARN_EVERY != 0:
            return
        logger.warning("FORMHP-RELOC-PACE WARN job=%s moves=%d rounds=%d ticks_per_move=%.2f wall_ms=%.0f work_ms=%s wait_ms=%.0f (wait %.0f%% of the job): the "
                       "relocation waited for cascade ticks / peer acks (pass boundaries), not for work; n=%d (this line: the first and every %dth)",
                       job_id, int(moves), int(rounds), float(rounds) / max(1, int(moves)), float(job_ms),
                       "-" if work_ms is None else f"{float(work_ms):.0f}", float(wait_ms), 100.0 * float(wait_ms) / max(1e-9, float(job_ms)), n,
                       RELOC_WAIT_WARN_EVERY)

    # -- instruments --------------------------------------------------------------------------------------------------------
    def _end_stand(self, consumed: bool) -> None:
        if self._stand_t is None:
            return
        held = float(self._stand_mib) * max(0.0, self.clock() - float(self._stand_t))
        if self._stand_episode:
            self.fe_episode_held_mib_s += held
        else:
            self.fe_held_mib_s += held
        self._stand_episode = False
        self._stand_t = None
        self._stand_mib = 0.0
        self._count("stand_consumed" if consumed else "stand_released")

    def _line(self, ev: str, what: str, before: str, after: str, free: float, decision: str, reason: str) -> None:
        try:
            # formhp-vramboss-1109: every decision line carries the Hauptverteiler's view of ALL cards (frei / Raum per card, ``~`` = stale reading)
            kt = f" karten={BOSS.brief()}" if boss_on() else ""
            self.sink.emit(f"{MARK} card={self._snap.card} ev={ev} {what} vorher={before} nachher={after} frei={free:.0f} "
                           f"entscheidung={decision} grund={reason} seq={self._seq}{kt}")
        except Exception as exc:  # noqa: BLE001 -- an instrument (formhp-bossfe-1109: named once per boot)
            BOSS.instrument_error("Haushalt._line", exc)

    def _reloc_pace_effect(self, rl: list) -> Dict[str, float]:
        """formhp-pfwidth-1109 F-B instrument: relocation pace figures (ms per move p50 / p90 per target kind partner / v100 / cpu of the last jobs; the jobs' work, wait
        and wait share p50; ticks per move p50; the ticks-per-move warning count)."""
        out: Dict[str, float] = {}
        for kind in ("partner", "v100", "cpu"):
            v = sorted(self._move_ms_by_target.get(kind, []))
            out[f"reloc_move_ms_p50_{kind}"] = float(v[len(v) // 2]) if v else 0.0
            out[f"reloc_move_ms_p90_{kind}"] = float(v[min(len(v) - 1, int(len(v) * 0.9))]) if v else 0.0
        ww = self._reloc_work_wait
        if ww:
            work = sorted(w for w, _ in ww)
            wait = sorted(x for _, x in ww)
            share = sorted(x / max(1e-9, w + x) for w, x in ww)
            out.update(reloc_work_ms_p50=float(work[len(work) // 2]), reloc_wait_ms_p50=float(wait[len(wait) // 2]),
                       reloc_wait_share_p50=float(share[len(share) // 2]))
        else:
            out.update(reloc_work_ms_p50=0.0, reloc_wait_ms_p50=0.0, reloc_wait_share_p50=0.0)
        tpm = sorted(r["rounds"] / max(1.0, r["moves"]) for r in rl)
        out["reloc_ticks_per_move_p50"] = float(tpm[len(tpm) // 2]) if tpm else 0.0
        out["reloc_wait_warn"] = float(self.counters.get("reloc_wait_warn", 0))
        return out


    def effect(self) -> Dict[str, float]:
        """The FEATURE-EFFECT figures per minute since the household started."""
        mins = max(1e-9, (self.clock() - self.fe_t0) / 60.0)
        held = self.fe_held_mib_s
        ep_held = self.fe_episode_held_mib_s
        if self._stand_t is not None:
            cur = float(self._stand_mib) * max(0.0, self.clock() - float(self._stand_t))
            if self._stand_episode:
                ep_held += cur
            else:
                held += cur
        rl = self.fe_relocations
        lr = sorted(self._lend_ratio)
        nar = [p for p in self._passes]
        hw: Dict[str, Any] = {}
        try:   # review A14: the wait's own counts on the effect line (held / early / rung / expired / grant uncapped) and foreign rings
            import sys as _sys

            hk = _sys.modules.get("flliper.srt.formhp_scheduler_hooks")
            hw = dict(getattr(hk, "HAUS_WAIT", None) or {})
        except Exception:  # noqa: BLE001 -- an instrument
            hw = {}
        lb, la, ln = (float(self.counters.get(k, 0)) for k in ("lend_before", "lend_after", "lend_none"))
        fitm = {f"reloc_fit_fixed_ms_{m}": float(fit_move_cost(self._reloc_jobs_mode.get(m) or [])[0]) for m in ("idle", "decode", "chain", "run")}
        import sys as _sys2

        _hk2 = _sys2.modules.get("flliper.srt.formhp_scheduler_hooks")
        hold = sorted(float(x) for x in (getattr(_hk2, "HAUS_CHAIN", None) or {}).get("hold_ms", ())) if _hk2 is not None else []
        chained = {"wait_hold_chained": float(hw.get("chained_held", 0)), "wait_hold_chained_early": float(hw.get("chained_early", 0)),
                   "wait_hold_chained_narrow": float(hw.get("chained_narrow", 0)),
                   # formhp-raumopfer-1109 R4: how long a chain continuation was held for a room lend's victims (ms p50 / p90 over the last holds)
                   "hold_ms_p50": hold[len(hold) // 2] if hold else 0.0, "hold_ms_p90": hold[min(len(hold) - 1, int(0.9 * len(hold)))] if hold else 0.0}
        return {**chained, **fitm, "lend_before": lb, "lend_after": la, "lend_none": ln,
                # formhp-relocev-1109 S0: of the passes with a room demand, the share whose lend was there BEFORE the pass (the room stood); after = a refusal
                # opened a wait episode that a grant closed; none = the episode ended without a grant
                "lend_before_share": (lb / (lb + la + ln)) if (lb + la + ln) > 0 else 0.0,
                "wait_hold_held": float(hw.get("held", 0)), "wait_hold_early": float(hw.get("early", 0)),
                "wait_hold_rung": float(hw.get("rung", 0)), "wait_hold_expired": float(hw.get("expired", 0)),
                "wait_grant_uncapped": float(hw.get("grant_uncapped", 0)), "ring_foreign": float(_RING.get("foreign", 0)),
                "lend_over_need_p50": float(lr[len(lr) // 2]) if lr else 0.0,
                # review A3: the prefill's damage -- the share of measured passes at <= 64 rows (230v7v 29-37 %); a room too small for the width shows here
                "narrow_share": (sum(1 for p in nar if int(p[1]) <= 64) / float(len(nar))) if nar else 0.0,
                "wait_ms_per_min": self.fe_wait_ms / mins, "wait_held": float(self.counters.get("wait_held", 0)),
                "wait_narrow": float(self.counters.get("wait_narrow", 0)), "wait_granted": float(self.counters.get("wait_granted", 0)),
                "relocations": float(len(rl)), "reloc_to_cpu": float(sum(r["to_cpu"] for r in rl)),
                "reloc_to_v100": float(sum(r["to_v100"] for r in rl)), "reloc_to_peer": float(sum(r["to_peer"] for r in rl)),
                "reloc_job_ms_p50": float(sorted(r["job_ms"] for r in rl)[len(rl) // 2]) if rl else 0.0,
                "reloc_prefill_excess_ms": float(sum(r["prefill_excess_ms"] for r in rl)),
                # formhp-pfwidth-1109 F-B instrument: wall ms per move p50/p90 per target, the jobs' work vs wait, ticks per move, the warning count
                **self._reloc_pace_effect(rl),
                "free_cold_mib_s_per_min": self.fe_free_cold_mib_s / mins, "held_after_end_mib_s_per_min": held / mins,
                "episode_held_mib_s_per_min": ep_held / mins, "episode_ticks": float(self.counters.get("episode_tick", 0)),
                "episode_decode_beside": float(self.counters.get("episode_decode_beside", 0)),
                "episode_relend_bound": float(self.counters.get("episode_relend_bound", 0)),
                "episode_kv_break": float(self.counters.get("episode_kv_break", 0)),
                "episode_decode_surplus": float(self.counters.get("episode_decode_surplus", 0)),
                "decode_return": float(self.counters.get("decode_return", 0)), "episode_decode_end": float(self.counters.get("episode_decode_end", 0)),
                "reloc_fit_fixed_ms": float(self._snap.move_fixed_ms), "reloc_fit_ms_per_move": float(self._snap.move_ms_per_slot),
                "reloc_fit_jobs": float(len(self._reloc_jobs)), "pf2b_rebook_mib": _pf2b_rebook_mib(),
                "stale_answers": float(self.stale_answers), "stands": float(self.counters.get("stand", 0)),
                "gives": float(self.counters.get("give", 0)), "decode_breaks": float(self.counters.get("decode_break", 0))}


# ---------------------------------------------------------------------------------------------------------------------------
# the Hauptverteiler (formhp-vramboss-1109): ONE decider for the VRAM of every card, the per-card households are its accounts
# ---------------------------------------------------------------------------------------------------------------------------
BOSS_MARK = "FORMHP-VRAMBOSS"
#: boss FEATURE-EFFECT fold at most this often (the ledger's background evaluation calls every ~250 ms)
BOSS_EFFECT_PERIOD_S = 10.0
#: formhp-bossfe-1109: a card armed this long without ONE measured free gets ONE named ``KONTO card=N ungemessen`` line (its source and why), never silence
KONTO_UNMEASURED_S = 30.0
#: EFF-GUARD: DSTEP windows kept per side (beside a lent room / without one)
EFF_KEEP = 16
#: the Posten of a card's PF2b stage regions lent for one prefill episode
PF2B_REG = "pf2b_regionen"
#: end2-v3: regions of FAILED PF2b episodes held for the rest of the boot (never reused) -- an own Posten of the KONTO, apart from the lent regions
PF2B_KEPT = "pf2b_kept"
#: S5a (Ein Code, 10.11.): the ONE ask of a stage card (3080 and V100 alike) is shown in the KONTO line split into its Posten -- ``pf2b_regionen`` (the
#: episode's region = the layout's bytes), ``pf2b_stufe`` (dense weights of the layers + state / KV + activations + meta + headroom), ``pf2b_graph`` (the
#: V100 stage's graph pool; 0 on an eager card). The Hauptverteiler books them with the ask and takes them off at the episode's END -- nobody else decides
PF2B_STAGE = "pf2b_stufe"
PF2B_GRAPH = "pf2b_graph"
#: the Posten of a stage card's ask (their sum is the ask's need): the ones the Hauptverteiler books and drops with the episode
STAGE_POSTEN = (PF2B_REG, PF2B_STAGE, PF2B_GRAPH)
#: formhp-stage-claim-1111: the Posten of the SWAP staging's room -- asked per cascade job at its launch (``stage_book``), gone at the job's end
#: (``stage_release``). It is exactly what ``formhp_chunk_fit.stage_claimed_bytes()`` shows for the card -- one figure, no double count with chunk_fit.
SWAP_STAGING = "swap-staging"
#: qwen-1224 FORMHP-SMALL-PASS-ROOM: the Posten of the next follow-up's pass on the 5090 (a named item of the Hauptverteiler, not a higher reserve): the experts grow around it
#: (``_grow_experts``), the pass takes it; nobody is refused anything for it. The item is as large as the planner's own price of such a pass and smaller where an expert would stand on the CPU for it
NEXT_PASS = "kleiner_durchgang"
#: qwen-1224: of it, the pages of the next seat pair -- while a pair is left to map
NEXT_PAIR = "naechstes_sitzpaar"


class KeptRegion(NamedTuple):
    episode: int
    card: int
    mib: float
    why: str
    obj: Any
    t_mono: float
    releasable: bool = False     # a V100's stage keeps (formhp-pf2b-qsarunner-1109): released at the V100's ERROR-RESET; a TP region never is


def effguard_on() -> bool:
    """``FLLIPER_FORMHP_VRAMBOSS_EFFGUARD`` (default ON): a decode batch inside an open
    prefill episode gives the standing room back once the measured effective round beside a lent room is worse than without one. 0 = the episode rule."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_VRAMBOSS_EFFGUARD.get())
    except Exception:  # noqa: BLE001
        return str(os.environ.get("FLLIPER_FORMHP_VRAMBOSS_EFFGUARD", "1")).strip().lower() not in ("0", "false", "off", "no")


def boss_on() -> bool:
    """``FLLIPER_FORMHP_VRAMBOSS`` (formhp-vramboss-1109, default ON): one Hauptverteiler with ONE
    lock decides for every card; its global decisions (S2 target order / joint PF2b booking, S3 global return) run. 0 = a lock per card and no global
    decision (the per-card arithmetic is the same either way -- it lives in the Hauptverteiler since S1)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_VRAMBOSS.get())
    except Exception:  # noqa: BLE001 -- no environ (tests): the raw variable, default ON
        return str(os.environ.get("FLLIPER_FORMHP_VRAMBOSS", "1")).strip().lower() not in ("0", "false", "off", "no")


def episode_on() -> bool:
    """``FLLIPER_FORMHP_VRAMHAUS_EPISODE`` (default ON): the room stands across the prefill episode; 0 = pass_end returns as before (one-event rule).
    Moved here from the scheduler hook (formhp-vramboss-s4-1109 S4b: the episode rule is the Hauptverteiler's)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_VRAMHAUS_EPISODE.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        return str(os.environ.get("FLLIPER_FORMHP_VRAMHAUS_EPISODE", "1")).strip().lower() not in ("0", "false", "off", "no")


def tick_on() -> bool:
    """``FLLIPER_FORMHP_VRAMBOSS_TICK`` (formhp-vramboss-s4-1109 S4b, default ON; needs the Hauptverteiler): an episode's end returns the peer rooms of the
    running episode in the same decision. 0 = the same episode rule without the cross-card return."""
    if not boss_on():
        return False
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_VRAMBOSS_TICK.get())
    except Exception:  # noqa: BLE001
        return str(os.environ.get("FLLIPER_FORMHP_VRAMBOSS_TICK", "1")).strip().lower() not in ("0", "false", "off", "no")


def peer_room_on() -> bool:
    """``FLLIPER_FORMHP_VRAMBOSS_PEER_ROOM`` (formhp-vramboss-s4-1109 S4c/d, default ON; needs the width decision): the Hauptverteiler may decide a
    prefill room on a peer card. 0 = no peer room, the 5090 is priced at the narrowest peer's width (S4a)."""
    if not width_on():
        return False
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_VRAMBOSS_PEER_ROOM.get())
    except Exception:  # noqa: BLE001
        return str(os.environ.get("FLLIPER_FORMHP_VRAMBOSS_PEER_ROOM", "1")).strip().lower() not in ("0", "false", "off", "no")


def peer_back_on() -> bool:
    """``FLLIPER_FORMHP_VRAMBOSS_PEER_BACK`` (formhp-vramboss-s4d-1109 D3, default ON): the CPU victims of a peer room return into the freed tail homes as a one-way
    DOWN job ('peer-back') after the RETURN's ack; 0 = they stay until the ring / the pair rule swap them by heat (the price then has no way-home term)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_VRAMBOSS_PEER_BACK.get())
    except Exception:  # noqa: BLE001
        return str(os.environ.get("FLLIPER_FORMHP_VRAMBOSS_PEER_BACK", "1")).strip().lower() not in ("0", "false", "off", "no")


def width_on() -> bool:
    """``FLLIPER_FORMHP_VRAMBOSS_WIDTH`` (formhp-vramboss-s4-1109 S4a, default ON; needs the Hauptverteiler): the host card's room is priced at
    min(target, the narrowest peer's width). 0 = the host prices the target as before."""
    if not boss_on():
        return False
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_VRAMBOSS_WIDTH.get())
    except Exception:  # noqa: BLE001 -- no environ (tests): the raw variable, default ON
        return str(os.environ.get("FLLIPER_FORMHP_VRAMBOSS_WIDTH", "1")).strip().lower() not in ("0", "false", "off", "no")


def post_kind(name: str) -> str:
    """The Posten group of a plan / ledger post name (formhp_vram_ledger.entries_for_card's names)."""
    n = str(name or "").lower()
    if n.startswith("experts"):
        return "experten"
    if n.startswith("runtime"):
        return "laufzeit"
    if n.startswith("drafter"):
        return "drafter"
    if "graph" in n:
        return "graphen"
    if any(k in n for k in ("kv", "mamba", "pool", "state", "cache")):
        return "kv"
    return "dense"


def stage_book_live_on() -> bool:
    """formhp-stagelive-1117: ``FLLIPER_FORMHP_STAGE_BOOK_LIVE`` (default ON) -- a swap staging claim is decided against the card's LIVE free less the hard floor and the user
    reserve; the seats / kept regions / lent room (already on the card, already out of the live free) are not counted a second time. 0 = the double count of before."""
    return os.environ.get("FLLIPER_FORMHP_STAGE_BOOK_LIVE", "1").strip().lower() not in ("0", "false", "off", "no", "")


class Hauptverteiler:
    """formhp-vramboss-1109: the ONE VRAM decider of the host process for all cards (5090 = 0, 3080 = 1/2, V100 = 3/4).

    * ONE lock (``lock``): every card's account (``Haushalt``) shares it; decisions take it non-blocking (condition 4 of the household: a busy lock
      answers from the mirror and books nothing), measurements likewise.
    * The decision rules live HERE (S1: the household's arithmetic moved 1:1 -- ``pass_start``, ``pass_end``, ``decode_break``, ``note_pass``,
      ``request_end``, ``room_refused``, ``episode_keeps``); an account books (mirror, measurements, counters, instruments) and forwards its events.
    * Accounts of all cards with their Posten from real measurements (``konten``): plan posts of the solved boot plan (the ledger's entries),
      user reserve / floor of the plan ledger, the live mirror (free, room, pass, pool, experts; peer board; V100 word).
    * Global decisions (S2/S3): the relocation targets' order by measured price (``target_order``), the PF2b stages of every card in one decision
      (``book_episode``), every card's standing room back in one decision (``episode_end``)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        #: formhp-hostkonto-1111: the HOST sub-account beside the card accounts (None when unavailable)
        try:
            from flliper.srt import formhp_host_konto as _hk

            self.host = _hk.konto()
        except Exception:  # noqa: BLE001 -- the host account is an attachment of the boss, never a requirement
            self.host = None
        self.counters: Dict[str, int] = {}
        self.armed_t: Optional[float] = None
        #: cards whose KONTO line was said with a measured free (once per card and boot)
        self.konto_said: set = set()
        #: formhp-bossfe-1109: cards whose ``ungemessen`` KONTO line was said (once per card and boot); card -> clock reading when it joined
        self.konto_unmeasured_said: set = set()
        self.armed_at: Dict[int, float] = {}
        #: formhp-bossfe-1109: instrument exceptions named once per boot (``where`` -> True)
        self.instr_said: Dict[str, object] = {}
        #: S2 / R7: relocation jobs with ONE destination card -> [(moves, job ms)] (cpu = -1) -- the measured price per target. A job with several destinations
        #: is not split by its moves (that gave every card of the job the same ms per move, the 3080 was never measured alone): it goes to ``_dest_mixed``
        self._dest_jobs: Dict[int, list] = {}
        #: qwen-sitzraum-1223: what of the books lies on the card already (``formhp_chunk_fit.books_laid_bytes``; None = that one; tests set their own)
        self.books_laid_fn: Optional[Callable[[], int]] = None
        #: R7: the parts of MIXED jobs per card -> [(moves, whole job ms)]: only an upper bound (the job ran its parts side by side), never a price
        self._dest_mixed: Dict[int, list] = {}
        #: S3 / R9: per (card, direction "out"/"back") the jobs with ONE card on that side -> [(moves, job ms)] (out: the destination, back: the SOURCE of a
        #: room 'back' job) -- the return + re-lend price of the victims on that card (``relend_from_targets``)
        self._dest_dir_jobs: Dict[Tuple[int, str], list] = {}
        #: R9: where the episode's last return + re-lend bound came from (the text of the episode_keeps line)
        self.relend_basis: str = ""
        #: S3: the cards the last lend's victims went to (card -> moves)
        self.last_targets: Dict[int, int] = {}
        self.last_order: Optional[Tuple[Tuple[int, ...], Tuple[int, ...], str]] = None
        self._fe_last: Optional[float] = None
        #: PF2b regions lent per episode: episode -> {card: (account, MiB)}
        self._regions: Dict[int, Dict[int, Tuple[Any, float]]] = {}
        #: S5a: card -> {Posten: MiB} of the stage ask the Hauptverteiler booked for the running episode (book_episode), dropped at episode_end
        self._stage_posten: Dict[int, Dict[str, float]] = {}
        #: T1.6: the shadow account per card -- card -> (homes, MiB) of the landed-but-unpublished copies (absolute, reported by the swap driver
        #: after every fill / flip / discard). Verwerfbar: before the account refuses another post, :meth:`shadow_recall` calls the card's recall.
        self._shadow: Dict[int, Tuple[int, float]] = {}
        #: formhp-stage-claim-1111: card -> MiB of the live swap-staging claim (empty = no claim stands)
        self._stage_book: Dict[int, float] = {}
        #: qwen-1224: card -> MiB the experts leave to the next small pass (Posten ``kleiner_durchgang``), as of the last surplus event
        self._next_pass: Dict[int, float] = {}
        self._next_pair: Dict[int, float] = {}               # qwen-1224: ... and of it the pages of the next seat pair (Posten ``naechstes_sitzpaar``)
        self._nq_due = ""                                    # qwen-1224 (FORMHP-NEXT-QUESTION): why the item is short of its bytes ("" = it is not), and since when experts move for it
        self._nq_want, self._nq_at = 0.0, 0.0                # (the item in full, MiB; the next look)
        self._nq_move_t0: Optional[float] = None
        #: T1.6: card -> recall fn (n) -> (homes_freed, MiB_freed); registered by the swap driver at its first fill
        self._shadow_recall_fns: Dict[int, Callable[[int], Tuple[int, float]]] = {}
        self._kept_regions: List[KeptRegion] = []     # end2-v3: regions of failed PF2b episodes, held for the rest of the boot (named, strong refs)
        #: EFF-GUARD: the open DSTEP window's samples, the filed windows per side, the verdict (computed when a window is filed: O(1) at the decision)
        self._effs: Dict[str, Any] = {"w": None, "n": 0, "l": 0}
        self._eff_lent: list = []
        self._eff_free: list = []
        #: review-vramboss-1109 R3: the filed windows per LOAD (DSTEP's median verify rows of the window): rows -> {"l": [...], "f": [...]}
        self._eff_by_rows: Dict[int, Dict[str, list]] = {}
        self._eff_rows_last = 0
        self._eff_verdict: Tuple[Optional[bool], str] = (None, "eff-Runde neben/ohne Raum noch nicht gemessen")
        #: S4a: the last width verdict (width, binding card) -- a line only when it changes, else ``plan_width_same``
        self._last_width: Optional[Tuple[int, Optional[int], bool]] = None
        #: S4d book of the peer rooms (card -> {kept, mib, job, state "out"/"lent"/"back"}); S4b reads it at an episode's end
        self._peer_room: Dict[int, Dict[str, Any]] = {}
        self._peer_room_refused: Dict[int, Tuple[float, float]] = {}   # (qwen-uebertrag-1223) card -> (when it said no, to how many MiB)
        #: test switch FLLIPER_FORMHP_VRAMBOSS_PEER_ROOM_FORCE_MIB: the forced room was started (once per boot)
        self._force_room_done: bool = False
        #: P2: a prefill episode is open (a pass started / a tick saw a prefill waiting); a peer room that LANDS after it ended goes straight back
        self._ep_open: bool = False
        #: A5: send -> ack ms of the peer room's records (last 32 per kind)
        self._ack_ms: Dict[str, list] = {}
        #: F3: the order the last ``target_order`` call chose per tiers tuple (the hysteresis: a near-tie keeps the previous head)
        self._order_mem: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
        #: S4a-Nachtrag N1: the widest peer width (min over the peers) seen at the pass starts of the running episode; the floor of the 5090 room's width (a peer
        #: dip inside an episode never shrinks the room, the pass after it would have to grow it again). Reset when the 5090's episode ends or no room is held.
        self._ep_peer_w: int = 0
        #: S4c: decode rounds between two pass starts of one episode (the D of the cold term), the total at the last pass start
        self._ep_rounds: list = []
        self._ep_rounds_last: Optional[int] = None
        #: S4d executor of a peer room's return (set by the cascade glue; None = no mechanism, the book only)
        self.peer_room_executor: Optional[Callable[[int, str], bool]] = None
        #: S4d starter of a peer room (card, kept per layer, MiB) -> None = started, else the refusal text (set by the cascade glue; None = no mechanism)
        self.peer_room_starter: Optional[Callable[[int, Dict[int, int], float], Optional[str]]] = None
        #: formhp-seats-1109: DSTEP eff ms per bs (windows, the EFF-GUARD assignment) -- T(n) of rule 3; the seat lifetimes (s) of the ended requests;
        #: the seats booked per card (MiB); the executors of ``redistribute``: ``seat_waiters`` (FIFO of callables asked first), ``victim_return`` (card, MiB -> MiB
        #: given back to the card's experts, None = no mechanism)
        self._seat_eff: Dict[int, list] = {}
        self._seat_life: list = []
        self._seat_mib: Dict[int, float] = {}
        #: formhp-seathold-1110: the MiB the arena gave the seats for the boot's warm phases (``seat_hold``): an OWN named post "seats held for warmup" (display + line), never a room
        self._seat_held_mib = 0.0
        self._seat_booked_n = 0
        self.seat_tpb = 8
        self.seat_tok_per_round = 2.95   # the 28.10. measurement (content-dependent: only a ratio enters the rule); named in the line
        self._rest: Dict[str, Any] = {"returned_mib": 0.0, "regranted_mib": 0.0, "to_seats_mib": 0.0, "left_mib": 0.0, "regrant_ms": [], "withheld": 0}
        self.seat_waiters: list = []
        #: (who, MiB freed, the refusal's note) of the last give (:meth:`_give_ceiling`); a seat may ask before there was one: it waits for moving experts first
        self._give_last: Optional[Tuple[str, float, str]] = None
        self.seat_event_cb: Optional[Callable[[str], None]] = None
        self.victim_return: Optional[Callable[[int, float], float]] = None
        #: formhp-surplus-1109 F2: the measurement function of a surplus event (None = ``default_surplus_probe``; tests inject one),
        #: the executor of the ceiling (None = the installed KV elastic), the figures of FEATURE-EFFECT ``surplus-experts``
        self.surplus_probe: Optional[Callable[[], Optional[Dict[str, Any]]]] = None
        self.surplus_exec: Any = None
        self._surplus_busy = False
        #: pf5l3f-1114: episode -> {mib, why, note, t} of a rows booking the guards refused for a STATE reason (a pass in use / a room standing / the card full): it is kept (named), the room's lend ceiling is
        #: capped by it at the next pass start (the room gives the MiB back), and the next surplus event serves it before any ordinary growth
        self._pf2b_want: Dict[int, Dict[str, Any]] = {}
        self._pf2b_rows: Dict[int, Dict[str, float]] = {}   # formhp-pf5l2-1113: episode -> {mib, levels} of the rows booked above the plan for a forced PF2b episode
        self._pf2b_rows_note = ""
        self._pf2b_swap_floors: Dict[int, Dict[int, int]] = {}   # z1b30: swap id -> {layer: rows the swap's taken 5090 rows need mapped}
        self._pf2b_swap_holds: set = set()      # pf5l3i (review (a)): place swaps that hold experts on 5090 rows WITHOUT a rows booking behind them (the partial path)
        self._surplus_said: Optional[str] = None
        self._surplus_said_by_card: Dict[int, str] = {}   # formhp-roomoom-1110: the partners' keys (card 0 keeps ``_surplus_said``)
        self._surplus: Dict[str, Any] = {"events": 0, "grown_mib": 0.0, "grown_levels": 0, "given_mib": 0.0, "refused": 0, "rows_va": 0.0, "k_cap": 0.0,
                                         "grown_then_lent_mib": 0.0, "above_plan": {}, "above_plan_hist": {}}
        #: formhp-f5bedarf-1110: target / need of every pass start that granted a room (FEATURE-EFFECT ``f5-bedarf``; 7xc3c p50 2.11)
        self._f5_ratio: list = []

    # -- structure ----------------------------------------------------------------------------------------------------------
    def lock_for_account(self) -> threading.Lock:
        return self.lock if boss_on() else threading.Lock()

    def _count(self, k: str, n: int = 1) -> None:
        self.counters[k] = self.counters.get(k, 0) + n

    @staticmethod
    def _fresh(a: "Haushalt") -> bool:
        try:
            return (a.clock() - float(a.snapshot.free_t)) <= FREE_FRESH_S
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def _measured(a: "Haushalt") -> bool:
        """formhp-bossfe-1109: the account's free was measured at least once (the mirror's source delivered; NOT the 5-s freshness of ``_fresh``)."""
        try:
            return float(a.snapshot.free_t) > -1e17
        except Exception:  # noqa: BLE001
            return False

    def _arena_publish(self, card: int, booked_mib: float) -> None:
        """The post ``arena_committed`` into the card's household (owners) -- a post of the Hauptverteiler like the others, shown in the table."""
        a = _CARDS.get(int(card))
        if a is None:
            return
        if a._lock.acquire(blocking=False):
            try:
                o = dict(a._snap.owners)
                o[ARENA] = float(booked_mib)
                a._publish(owners=o)
            finally:
                a._lock.release()

    def _arena_floor_check(self, card: int, booked_mib: float, line_sink: bool = True) -> None:
        """After a claim: the card's LIVE free (the snapshot's reading of its planning event) less the hard floor below zero is NAMED (the claim already happened on the card; this is
        the physical limit shown, never a refusal of the account's own bookkeeping)."""
        a = _CARDS.get(int(card))
        if a is None:
            return
        s = a._snap
        if s.live_free_mib is not None and float(s.live_free_mib) >= 0.0 and float(s.live_free_mib) - float(s.hard_floor_mib) < 0.0:
            self._count("arena_below_floor")
            self._surplus_say(f"{MARK} card={int(card)} ev=arena_below_floor post={ARENA} committed={booked_mib:.0f} MiB live_free={float(s.live_free_mib):.0f} MiB < floor "
                              f"{float(s.hard_floor_mib):.0f} MiB (the arena's claim took the card under the near-OOM line)", f"arenafloor{int(card)}", card=int(card))

    def arena_ack(self, card: int, delta_bytes: int, committed_mib: float, seq: int, ev: str = "land", layer: int = -1, slots: int = 0,
                  epoch: Optional[int] = None, new_epoch: bool = False, lost: int = 0) -> Optional[Dict[str, Any]]:
        """formhp-roomoom-1110 (Image C, arena3), STREAM: a partner arena's ack -- the DELTA is booked as the post ``arena_committed`` (``formhp_vram_arena_acct``), published into the
        card's household; the arena's ``committed_mib`` is the cross-check, a deviation / seq gap / restart resyncs and is named, never a refusal. ``epoch`` / ``new_epoch`` / ``lost``
        are the ring's own markers (a restarted peer, an overfull ring). Never raises."""
        try:
            from flliper.srt import formhp_vram_arena_acct as _aa

            r = _aa.ACCOUNT.ack(int(card), int(delta_bytes), float(committed_mib), int(seq), str(ev), int(layer), int(slots), epoch=epoch, new_epoch=bool(new_epoch), lost=int(lost))
            if r.get("line"):
                _LOG.emit(str(r["line"]))
            self._count("arena_resync" if r.get("resync") else "arena_ack")
            self._arena_publish(int(card), float(r["booked_mib"]))
            if float(delta_bytes) > 0:
                self._arena_floor_check(int(card), float(r["booked_mib"]))
            return r
        except Exception as exc:  # noqa: BLE001 -- an instrument
            self.instrument_error("Hauptverteiler.arena_ack", exc)
            return None

    def arena_snapshot(self, card: int, committed_mib: float, seq: int, ev: str = "rows") -> Optional[Dict[str, Any]]:
        """SNAPSHOT form (one ack per ROWS record, the transport of today): the arena's figure is the truth; no gap alarm; a restart (seq 1 / lower) is a named epoch. Never raises."""
        try:
            from flliper.srt import formhp_vram_arena_acct as _aa

            r = _aa.ACCOUNT.snapshot(int(card), float(committed_mib), int(seq), str(ev))
            if r.get("line"):
                _LOG.emit(str(r["line"]))
            self._count("arena_resync" if r.get("resync") else "arena_snapshot")
            self._arena_publish(int(card), float(r["booked_mib"]))
            self._arena_floor_check(int(card), float(r["booked_mib"]))
            return r
        except Exception as exc:  # noqa: BLE001 -- an instrument
            self.instrument_error("Hauptverteiler.arena_snapshot", exc)
            return None

    def arena_may_claim(self, card: int, mib: float) -> Tuple[bool, str]:
        """The check of a LAND decision against the card's LIVE free less the hard floor (``live_cap_mib``): (ok, why). Not readable = (True, named)."""
        try:
            from flliper.srt import formhp_vram_arena_acct as _aa

            a = _CARDS.get(int(card))
            floor = float(a.snapshot.hard_floor_mib) if a is not None else float(NEAR_OOM_MIB)
            live = None
            if (a is not None and a.snapshot.live_free_mib is not None
                    and float(a.snapshot.live_free_mib) >= 0.0
                    and (a.clock() - float(a.snapshot.live_free_t)) <= FREE_FRESH_S):
                # formhp-roomoom-1110: the account's own live reading wins when it is fresh -- no second NVML ask
                live = float(a.snapshot.live_free_mib)
            else:
                cap = self.live_cap_mib(int(card))
                live = None if cap is None else cap + floor
            return _aa.ACCOUNT.may_claim(int(card), float(mib), live, floor)
        except Exception:  # noqa: BLE001
            return True, "unreadable"

    def instrument_error(self, where: str, exc: BaseException) -> None:
        """formhp-bossfe-1109 (230v7xa: ``vram-boss`` never printed for 40 min because the line swallowed a TypeError): an instrument exception is NAMED
        once per boot and ``where`` (``FORMHP-VRAMBOSS INSTRUMENT-ERROR where=... exc=...``), never silent. Never raises."""
        try:
            tok = object()
            if self.instr_said.setdefault(where, tok) is not tok:   # atomic under the GIL: two threads never both report ``where``
                return
            _LOG.emit(f"{BOSS_MARK} INSTRUMENT-ERROR where={where} exc={type(exc).__name__}: {exc}", logging.WARNING)
        except Exception:  # noqa: BLE001 -- the report of an instrument error never raises
            pass

    def brief(self) -> str:
        """``{card:f<frei>[/r<raum>][~]}`` of every account (one attribute read per card, no lock; ``~`` = the free reading is stale)."""
        parts = []
        for c in sorted(_CARDS):
            try:
                s = _CARDS[c].snapshot
                r = s.room_mib()
                parts.append(f"{c}:f{s.free_mib:.0f}" + (f"/r{r:.0f}" if r >= 0.5 else "") + ("" if self._fresh(_CARDS[c]) else "~"))
            except Exception as exc:  # noqa: BLE001 -- an instrument
                self.instrument_error("Hauptverteiler.brief", exc)
                continue
        tail = ""
        host = getattr(self, "host", None)
        if host is not None:  # formhp-hostkonto-1111: the host sub-account rides along in the same brief line
            try:
                tail = f" host:{host.snapshot()['total'] / 2 ** 30:.1f}G"
            except Exception as exc:  # noqa: BLE001 -- an instrument
                self.instrument_error("Hauptverteiler.brief.host", exc)
        return "{" + ",".join(parts) + tail + "}"

    def on_arm(self, h: "Haushalt") -> None:
        """An account was armed (an event: boot / board attach / first ask): the ON line once, the account's KONTO line from the plan."""
        self.armed_at.setdefault(int(h.snapshot.card), h.clock())
        if self.armed_t is None:
            self.armed_t = h.clock()
            _LOG.emit(f"{BOSS_MARK} ARMED Hauptverteiler: EIN Objekt, EIN Lock, EIN Entscheidungsweg für den VRAM aller Karten "
                      f"({'an' if boss_on() else 'AUS (FLLIPER_FORMHP_VRAMBOSS=0: je Karte eigener Lock, keine globale Entscheidung)'}); "
                      "Unterkonten = Haushalte je Karte (Buchhalter ohne eigene Entscheidung); Ereignisse pass_start/pass_end/decode_break/"
                      "room_refused/relocation + S2 target_order/book_episode + S3 episode_end; nie Takt/Poll, nie im Rundenpfad")
        self.konto_line(int(h.snapshot.card), "armed")

    # -- accounts from real measurements ------------------------------------------------------------------------------------
    def konten(self) -> Dict[int, Dict[str, Any]]:
        """Every card's account: ``{card: {total, reserve, boden, planlinie, frei, frei_src, fresh, posten: {group: MiB}, live: {owner: MiB}, quelle}}``.
        Plan posts from the solved boot plan (``formhp_vram_ledger.entries_for_card``; the host's own LIVE ledger entries when armed: they carry the
        learned remainder), reserve / floor from the plan ledger, frei + live owners from the account's mirror. Module lookups only; never raises."""
        import sys as _sys

        out: Dict[int, Dict[str, Any]] = {}
        vl = _sys.modules.get("flliper.srt.formhp_vram_ledger")
        pl = None
        led = None
        try:
            pl = vl.plan() if vl is not None else None
        except Exception:  # noqa: BLE001
            pl = None
        try:
            led = vl.current() if vl is not None else None
        except Exception:  # noqa: BLE001
            led = None
        boot = None
        try:
            fc = _sys.modules.get("flliper.srt.formhp_construct")
            pb = fc.get_process_boot() if fc is not None else None
            boot = pb[0] if pb else None
        except Exception:  # noqa: BLE001
            boot = None
        cards = set(int(c) for c in _CARDS) | set(int(c) for c in _V100)
        if pl is not None:
            cards |= set(range(len(pl.cards)))
        for c in sorted(cards):
            k: Dict[str, Any] = {"posten": {}, "live": {}, "quelle": []}
            try:
                ents = None
                if led is not None and int(getattr(led, "card", -1)) == c:
                    ents = list(led.entries.values())
                    k["quelle"].append("ledger live")
                elif boot is not None and vl is not None:
                    ents = vl.entries_for_card(boot, c)
                    k["quelle"].append("boot plan")
                for e in ents or ():
                    g = post_kind(e.name)
                    k["posten"][g] = k["posten"].get(g, 0.0) + float(e.mib)
            except Exception:  # noqa: BLE001 -- no plan posts for this card
                pass
            if pl is not None and c < len(pl.cards):
                try:
                    b = pl.cards[c]
                    k.update(total=float(b.total_mib), reserve=float(b.user_reserve_mib), boden=float(b.floor_mib),
                             rolle=str(getattr(b, "role", "") or ""))
                    k["quelle"].append("plan ledger")
                except Exception:  # noqa: BLE001 -- an incomplete booking: the mirror's figures below
                    pass
            h = _CARDS.get(c)
            if h is not None:
                s = h.snapshot
                k.setdefault("total", float(s.total_mib))
                k.update(frei=float(s.free_mib), gemessen=bool(self._measured(h)), fresh=bool(self._fresh(h)),
                         planlinie=float(s.plan_line_mib), hart=float(s.hard_floor_mib), frei_src=str(s.src.get("frei", "-")), lend_ok=bool(s.lend_ok))
                k["live"] = {kk: float(v) for kk, v in s.owners.items() if abs(float(v)) >= 0.5}
                v = getattr(h, "v100", None)
                if isinstance(v, dict):
                    k["live"].update(v100_swap=float(v.get("swap", 0)), v100_stage=float(v.get("stage", 0)))
                k["quelle"].append("spiegel")
            sm = self.seat_booked_mib(c)
            if sm > 0:
                k["live"]["seats"] = sm   # formhp-seats-1109: the VRAM the booked seat pairs hold
            if c == 0 and self._seat_held_mib > 0:
                k["live"]["seats_held_for_warmup"] = float(self._seat_held_mib)   # formhp-seathold-1110: part of "seats", named apart (the arena's seat_hold, not a room)
            reg = self.regions_mib(c)
            if reg > 0:
                k["posten"][PF2B_REG] = reg   # PF2b stage regions lent for the running episode(s)
            for g, v in sorted(self._stage_posten.get(c, {}).items()):    # S5a: the split of a stage card's ONE ask (regionen / stufe / graph)
                if abs(float(v)) >= 0.5:
                    k["posten"][g] = k["posten"].get(g, 0.0) + float(v)
            kept = self.kept_mib(c)
            if kept > 0:
                k["posten"][PF2B_KEPT] = kept   # end2-v3: regions of failed episodes, held for the rest of the boot (assignment item, never combined with the free)
                k["live"][PF2B_KEPT] = kept
            sh = self._shadow.get(c)            # T1.6: the shadow account (verwerfbar -- the recall gives it back before any other refusal)
            if sh and float(sh[1]) > 0:
                sh_mib = round(float(sh[1]), 3)
                if int(c) in _V100:             # backed card: its arena REALLY holds the copies -- the post is the card's own
                    k["posten"]["schatten"] = k["posten"].get("schatten", 0.0) + sh_mib
                else:                           # Marlin card: the shadow homes lie in already booked spares -- named apart, never double-counted
                    k["schatten_in_spares_mib"] = sh_mib
                k["verwerfbar_mib"] = sh_mib    # the planner sees: this post returns FIRST (shadow_recall), so it need not be hoarded
            sv = self._stage_book.get(c)        # formhp-stage-claim-1111: the live staging claim -- one figure with chunk_fit's stage_claimed_bytes, no double count
            if sv is not None and float(sv) > 0:
                k["posten"][SWAP_STAGING] = float(sv)
            if float(self._next_pass.get(c, 0.0)) > 0:
                pair = min(float(self._next_pass[c]), float(self._next_pair.get(c, 0.0)))
                if pair > 0.0:
                    k["posten"][NEXT_PAIR] = pair
                k["posten"][NEXT_PASS] = float(self._next_pass[c]) - pair
            out[c] = k
        return out

    def konto_line(self, card: int, why: str, note: str = "") -> Optional[str]:
        """One KONTO line for ``card`` (its Posten, its live owners, its free) -- at its arming, once more when its first measured free arrived, and
        (``ungemessen``, ``note`` = the source and why) when it stayed unmeasured past KONTO_UNMEASURED_S."""
        try:
            k = self.konten().get(int(card))
            if k is None:
                return None
            post = ",".join(f"{g}:{v:.0f}" for g, v in sorted(k["posten"].items()) if abs(v) >= 0.5) or "-"
            live = ",".join(f"{g}:{v:.0f}" for g, v in sorted(k["live"].items())) or "-"
            fr = (f"{k['frei']:.0f} ({k.get('frei_src', '-')}{'' if k.get('fresh') else ', alt'})" if "frei" in k and k.get("gemessen", True) else "noch nicht gemessen")
            return _LOG.emit(f"{BOSS_MARK} KONTO card={int(card)} {why}: total={k.get('total', 0.0):.0f} reserve={k.get('reserve', 0.0):.0f} "
                             f"boden={k.get('boden', k.get('hart', 0.0)):.0f} planlinie={k.get('planlinie', 0.0):.0f} frei={fr} posten={{{post}}} "
                             f"live={{{live}}} quelle={'+'.join(k['quelle']) or '-'}" + (f" grund={note}" if note else ""))
        except Exception as exc:  # noqa: BLE001 -- an instrument
            self.instrument_error("Hauptverteiler.konto_line", exc)
            return None

    def _unmeasured_why(self, card: int, h: Optional["Haushalt"]) -> str:
        """formhp-bossfe-1109: why this card's free was never measured -- the mirror's source named (3080: the peer board row, published only by the
        peer's cold executor at its round starts; V100: the board word + the heartbeat)."""
        import sys as _sys

        try:
            if int(card) in _V100:
                v = getattr(h, "v100", None) if h is not None else None
                if h is None or v is None:
                    return "V100-Wort unveröffentlicht (der Peer hat kein Wort mit Tag 0xA5 geschrieben, Haushalt noch nicht angelegt)"
                if not v.get("fresh"):
                    return "V100-Herzschlag veraltet (der Peer beatet nicht: ein veralteter Herzschlag zählt kein frei)"
                return "V100-Wort ohne frei"
            if int(card) != 0:
                pv = _sys.modules.get("flliper.srt.formhp_peer_vram")
                row = pv.view(int(card)) if pv is not None else None
                if row is None:
                    return ("Peer-Board fehlt (kein PEERCOLD-Teilen: die 3080 veröffentlicht ihr frei nur über die geteilte Cold-Arena, "
                            "formhp_peer_vram.round_start im Peer-Rundenstart)")
                return (f"Peer-Board-Zeile unveröffentlicht (free={row.get('free', 0.0):.0f} rounds={row.get('rounds', 0.0):.0f}: der Peer hat noch "
                        "keinen Rundenstart des Cold-Executors veröffentlicht)")
        except Exception as exc:  # noqa: BLE001 -- an instrument
            self.instrument_error("Hauptverteiler._unmeasured_why", exc)
        if int(card) == 0:   # review T5: the host's own account (CHUNK-FIT is its only feeder of ``frei``)
            return ("frei der 5090 kommt aus CHUNK-FIT avail (formhp_chunk_fit, beim Raum-Ask eines Prefills): bisher hat kein Ask ein frei geliefert "
                    "(kein Prefill-Pass seit dem Arming)")
        return "kein frei gemeldet (Quelle ohne Messung)"

    def konto_tick(self) -> None:
        """formhp-bossfe-1109: the KONTO lines owed since the last tick -- ``erste Messung`` of every card whose free was measured (the FIRST reading
        of the mirror's source, whatever its age: a 3080 mirror's read is stamped at the host's ask, a V100's by its heartbeat), and ONE named
        ``ungemessen`` line of a card armed (or V100 registered) KONTO_UNMEASURED_S ago that never measured one. Never raises."""
        for c in sorted(set(_CARDS) | set(_V100)):
            if c in self.konto_said:
                continue
            h = _CARDS.get(c)
            if h is not None and self._measured(h):
                if self.konto_line(c, "erste Messung") is not None:   # review B1: said only when the line was made; a failed one is retried at the next tick
                    self.konto_said.add(c)
                else:   # review N2: named once per card (no konten() entry / the line failed), retried at the next tick
                    self.instrument_error(f"Hauptverteiler.konto_tick.card{c}", RuntimeError("KONTO line not made (no account entry or konto_line failed)"))
            elif c not in self.konto_unmeasured_said:
                t0 = self.armed_at.get(c)
                clock = h.clock if h is not None else time.monotonic
                if t0 is not None and (clock() - t0) >= KONTO_UNMEASURED_S:
                    if self.konto_line(c, "ungemessen", note=self._unmeasured_why(c, h)) is not None:
                        self.konto_unmeasured_said.add(c)

    def effect_tick(self, now: Optional[float] = None) -> bool:
        """The ledger's background evaluation (never the round path), at most every BOSS_EFFECT_PERIOD_S: the KONTO line of every card whose first
        free arrived since (or ``ungemessen``), and FEATURE-EFFECT ``vram-boss``. Never raises; an exception is named once per boot
        (``INSTRUMENT-ERROR``)."""
        try:
            t = time.monotonic() if now is None else float(now)
            if self._fe_last is not None and t - self._fe_last < BOSS_EFFECT_PERIOD_S:
                return False
            self._fe_last = t
            try:
                self.konto_tick()
            except Exception as exc:  # noqa: BLE001 -- named; the FEATURE-EFFECT line below still runs
                self.instrument_error("Hauptverteiler.konto_tick", exc)
            from flliper.srt import feature_effect_lines as _fel

            _fel.vram_boss(self.effect())
            _fel.pf2b_rest(self.rest_effect())   # formhp-seats-1109: what the returned bytes became (MiB)
            _fel.surplus_experts(self.surplus_effect())   # formhp-surplus-1109 F2: what the surplus over the plan line became (MiB), free over the plan line per card
            _fel.f5_bedarf(self.f5_effect())   # formhp-f5bedarf-1110: target / need, the MiB / moves the net sizing saved, the stand trims
            return True
        except Exception as exc:  # noqa: BLE001 -- an instrument
            self.instrument_error("Hauptverteiler.effect_tick", exc)
            return False

    def effect(self) -> Dict[str, float]:
        """The Hauptverteiler's global figures: cards, free above the plan line summed over the fresh accounts, cards below the plan line / the hard floor,
        room lent summed, stale answers summed, the global decisions (S2/S3)."""
        above = below_plan = below_hard = room = stale = fresh = 0.0
        for c, h in list(_CARDS.items()):
            s = h.snapshot
            room += max(0.0, s.room_mib())
            stale += float(h.stale_answers)
            if self._fresh(h):
                fresh += 1
                above += max(0.0, s.free_above_plan())
                below_plan += 1.0 if s.free_above_plan() < 0 else 0.0
                below_hard += 1.0 if s.free_above_hard() < 0 else 0.0
        e = {"cards": float(len(_CARDS)), "cards_fresh": fresh, "free_above_plan_mib": above, "cards_below_plan": below_plan,
             "cards_below_hard": below_hard, "room_mib": room, "stale_answers": stale}
        e["episode_decode_trim"] = float(sum(int(h.counters.get("episode_decode_trim", 0)) for h in _CARDS.values()))
        e["episode_decode_trim_repeat"] = float(sum(int(h.counters.get("episode_decode_trim_repeat", 0)) for h in _CARDS.values()))
        for k in ("target_order", "target_reordered", "book_episode", "book_refused", "episode_end", "episode_end_cross", "episode_end_cards", "reloc_dest", "regions_lend",
                  "regions_refused", "regions_return", "episode_eff_break", "book_unlocked", "plan_width", "plan_width_same", "width_host_capped",
                  "width_lend_saved_mib", "width_floor_lifts", "width_regrow_in_episode",
                  "peer_room_lend_sent", "peer_room_return_nacks", "peer_back_jobs", "peer_back_moves",
                  "peer_out_jobs", "peer_out_moves", "peer_cpu_victims", "peer_cpu_victims_with_free_partner", "peer_room_return_wait", "target_order_hysteresis", "deadband_b11_refused", "plan_width_gain_ms", "plan_width_price_ms", "peer_room_lends", "peer_room_nacks", "peer_room_mib",   # (B10: the pool overflow is counted on the PEER: FE peer-rows spills / spill_peak_mib; a host counter was always 0)
                  
                  "reloc_dest_pure", "reloc_dest_mixed",
                  # review-vramboss-s4-1109 B2/B3: a held room S4a did not shrink; passes S4a made narrower than the peer allowed (+ rows lost)
                  "width_held_kept", "width_s4a_narrower", "width_s4a_narrower_rows"):
            e[k] = float(self.counters.get(k, 0))
        nl, nf = len(self._eff_lent), len(self._eff_free)
        for k, v in list(self.counters.items()):   # A6: the cascade driver's peer-room counters
            if k.startswith("pr_"):
                e[k] = float(v)
        for kind in ("lend", "return", "lend_defer"):   # A5 / N6 (lend_defer = commit -> LEND sent: the time a preflight refusal held the LEND back)
            d = sorted(self._ack_ms.get(kind) or [])
            e[f"{kind}_ack_ms" if kind != "lend_defer" else "lend_defer_ms"] = float(d[len(d) // 2]) if d else 0.0
        e["eff_lent_ms"] = float(sorted(self._eff_lent)[nl // 2]) if nl else 0.0
        e["eff_free_ms"] = float(sorted(self._eff_free)[nf // 2]) if nf else 0.0
        e["eff_lent_windows"], e["eff_free_windows"] = float(nl), float(nf)
        # formhp-bossfe-1109 (review A1): the EFF-GUARD verdict on the line: 1 = worse beside a lent room, 0 = not worse, -1 = not measured yet
        ew = self._eff_verdict[0]
        e["eff_worse"] = -1.0 if ew is None else (1.0 if ew else 0.0)
        return e

    # -- the decisions (S1: the household's rules, moved 1:1; ``a`` = the deciding card's account) ---------------------------------
    def pass_start(self, a: "Haushalt", ask: Ask, *, held: bool = False, dry: bool = False, now: Optional[float] = None,
                   victims: Optional[Tuple[int, int, Mapping[int, int]]] = None) -> Grant:
        """The pass start's decision (``_pass_start``) and, for the 5090, the counter of what a lend took from the rows the surplus had grown (``note_lent_over_ceiling``)."""
        if not dry:
            _placer_event("pass_start")   # formhp-placer-1113
        g = self._pass_start(a, ask, held=held, dry=dry, now=now, victims=victims)
        if not dry:
            self.note_lent_over_ceiling(a, g)
        return g

    def _pass_start(self, a: "Haushalt", ask: Ask, *, held: bool = False, dry: bool = False, now: Optional[float] = None,
                    victims: Optional[Tuple[int, int, Mapping[int, int]]] = None) -> Grant:
        """Pass-Start: the room the measured need lacks (or its surplus).

        free part   = min(need, free above the PLAN line)          (free includes the room's lent rows)
        pool part   = min(rest, the held pass pool's measured free bytes)
        room target = room now + (need - free above plan - pool) , in whole slots, at most the room ceiling, never < 0
                      formhp-f5bedarf-1110 F5-1: a room that STANDS is sized NET -- target = need - free above plan - pool (see ``net`` below)
        soft        = a need the ceiling cuts may take free VRAM down to the HARD floor (soft at runtime)
        victims     = one per newly lent slot: partner VRAM places first; the CPU only for those no VRAM place takes
        wait        = "victims-moved" iff victims go to partner places (the place must be free before it is used)

        v100lend-host-1110: ``victims`` = ``(to_partner, to_cpu, by_card)`` from ``book_episode``'s ONE place account (R4) -- it replaces the per-card ``min(lend_slots,
        partner_free_places)`` split (every card read the same free places, a victim home could be counted twice). A card whose snapshot says ``room_in_nvml`` (a V100
        releasing its tail) has its standing room already taken off its free figure: the base of the decision is 0, not the room."""
        s = a._snap
        # formhp-vramboss-1109 S2: ``held`` = the caller (book_episode) holds the one lock for a joint decision; ``dry`` = compute only (no booking, no line)
        locked = False if dry else (True if held else a._decide_lock())
        try:
            need = max(0.0, float(ask.need_mib))
            # review-vramboss-1109 R5: ``now`` = book_episode's one reading per card for its dry AND its booking pass (the freshness must not flip
            # between them: a dry "ok" booked as a refusal would book a card the joint decision reported as all-or-nothing granted)
            t_now = a.clock() if now is None else float(now)
            fresh = (t_now - s.free_t) <= FREE_FRESH_S
            free_plan = s.free_above_plan() if fresh else 0.0  # stale: no free counted (lends more, the OOM-safe direction)
            if fresh and ask.free_over_mib is not None:
                free_plan = float(ask.free_over_mib)      # qwen-1224 (FORMHP-SOFT-LINE): a pass that runs now, down to the hard line
            live_note = ""
            if s.live_free_mib is not None and (s.live_free_mib < 0.0 or (t_now - float(s.live_free_t)) > FREE_FRESH_S):
                # formhp-roomoom-1110 (all cards): the planning event's own ask gave no figure (-1) or the reading is older than the event (FREE_FRESH_S): NAMED, the free part counts
                # 0 -- never the older reported value (3080 figures were up to 178 s old)
                live_note = (f"no live free reading at this event (card {int(s.card)}: the NVML / vramask ask gave none): the free part counts 0" if s.live_free_mib < 0.0 else
                             f"live free reading {t_now - float(s.live_free_t):.1f} s old (> {FREE_FRESH_S:.1f} s): the free part counts 0")
                free_plan = 0.0 if free_plan > 0.0 else free_plan
            elif fresh and s.live_free_mib is not None:
                # formhp-roomoom-1110 (7xc4d d15fc67a6: avail 512 MiB = driver-free 53 + cache 2470 - the bookings; driver-free 27 MiB, the forward's OOM):
                # a grant never counts on more FREE VRAM than the driver has free AT THE EVENT (mem_get_info) less the hard floor (near-OOM 400 + the OOM step). The cache
                # part of ``avail`` is no free VRAM of the driver; what it cannot carry the lend (the room's slots, whole slots) frees from the experts. The plan line is
                # unchanged (a plan target); this is the one physical line.
                cap = max(0.0, float(s.live_free_mib) - float(s.hard_floor_mib))   # never negative: nothing on stock (the lend covers the need, not a deficit)
                if free_plan > cap:
                    live_note = (f"live driver-free {float(s.live_free_mib):.0f} MiB - floor {float(s.hard_floor_mib):.0f} caps the free part "
                                 f"{max(0.0, free_plan):.0f} -> {cap:.0f} MiB")
                    free_plan = cap
            if s.card == 0 and self._pf2b_rows:
                _pr = self.pf2b_rows_pending_mib()   # formhp-pf5l2-1113: booked rows whose map-up is in flight are spoken for: the grant of the SAME decision does not count them as free
                if _pr > 0.0:
                    live_note = (live_note + "; " if live_note else "") + f"PF2b rows booked, map-up in flight: {_pr:.0f} MiB of the free part are spoken for"
                    free_plan = max(0.0, free_plan - _pr)
            room = s.room_mib()
            pool = max(0.0, s.pool_free_mib)
            lack_old = need - free_plan - pool                   # the old formula's delta on the room (it assumed ``free`` contains the room's lent rows)
            # formhp-f5bedarf-1110 F5-1 (V158 / 7xc3c: 979 pass starts on card 0, target/need p50 2.11, 52 % of the lent MiB and 53 % of the planned victim moves over the need;
            # "room 3442, need 1385, frei 1131 -> grant room 3442->5104 (+1662), opfer zuege=645"): ``free`` is the NVML reading of the card, and a STANDING room
            # is already taken there -- adding the need on top of the room counted the room twice. A standing room is sized NET: target = need - free_plan - pool, i.e.
            # lack = that target - room (> 0: more room; < 0: the surplus goes back through the "surplus back" branch below). A room in return (IN_USE / ``_gave``)
            # is not available -- the old formula stays. Never below need - free above the plan line - pool: free_plan is the plan-line figure (stale: 0), slots round UP.
            inside = bool(getattr(ask, "inside_room", False)) and s.card == 0 and a.state == IN_USE and room > 0.0 and not a._gave and extra_inside_room_on()
            net = room_net_on() and room > 0.0 and ((a.state == STANDING and not a._gave) or inside)
            lack = (lack_old - room) if net else lack_old        # > 0: more room; < 0: surplus
            room_net = room                                       # what of the room the NET sizing takes as "not in the free figure"
            plain_note = ""
            if net and s.card == 0 and bool(getattr(ask, "inside_room", False)):
                # formhp-pf2b-physroom-1125 (181): F5-1's "a standing room is already taken in the free reading" holds for the room's ALIAS-HELD
                # cells (mapped, the pass pool rides them, the driver does not see them free). A PLAIN room -- unmapped rows -- IS the driver's
                # free bytes: taking it off the lack counts those bytes twice. Z1C84 (b7b6b0c441), a PF2b episode whose hold had gone to
                # the driver ("ROOM-LAYOUT at the READY: ... room=7680 MiB alias_held=0 MiB"): "need=10131 ... vorher={room:7680,pool:460,...}
                # frei=3457 entscheidung=grant room 7680->7680 (+0) frei 2433 pool 460 ... grund=fits" -- 7680 + 2433 + 460 >= 10131 on paper, 3457
                # MiB at the driver; the wide pass: "pool 0 -> 3290 MiB", "VRAMLEDGER OOM rank=0 ... tried 160 MiB with 47 MiB free", "Scheduler hit
                # an exception", the server gone. Z1C81 boot 022955 the same arithmetic gave room BACK ("grant room 10752->8448 (-2304)
                # frei 2502"): "tried 20 MiB with 1 MiB free", the server gone. Only the held part is taken off; unknown = the whole room, as before.
                _held = self._alias_held_mib()
                if _held is not None and _held < room - 1e-6:
                    room_net = max(0.0, _held)
                    plain_note = (f"PF2b: {room - room_net:.0f} MiB of the room are plain (in the driver's free bytes), {room_net:.0f} MiB alias-held: "
                                  f"only the held part is taken off the lack")
                    a._count("pf2b_plain_room")
                    lack = lack_old - room_net                    # the plain part stays in the lack
            cov_note = ""
            _cov = float(getattr(ask, "covered_mib", 0.0) or 0.0)
            if lack > 0.0 and _cov > 0.0 and s.card == 0 and room > 0.0 and not a._gave:
                # formhp-pf2b-roomkeep-1125 (219): the second and later stage passes of ONE episode ask the need the pass before them RAN with, in the room it ran
                # in. Z1D21 (49f8edf515): "need=6743(measured) ... vorher={room:6912,pool:4271,experts:8112,pass:6742} ... grant room 6912->9984 (+3072)
                # frei 125 pool 4271 slots 4 ... zuege=1165" -- lack = 6743 - 125 - 4271 = 2347 MiB although pass 0 had just run with 6742 MiB in the 6912 MiB room:
                # its allocations (the stream blocks, the pool beyond the kept pool's free bytes, what it took outside) are no free bytes any more and no pool
                # credit, they are THIS pass's memory again. "KVELASTIC grow ... 81->57 ... demoted=1143", "resident=26 (0 %)" at every multi-pass episode's end.
                # Only what the need is MORE than what ran is asked of the free bytes; the room stays (never a give-back by this rule: lack stays >= 0).
                _more = max(0.0, max(0.0, need - _cov) - max(0.0, free_plan))
                if _more < lack:
                    cov_note = (f"PF2b: the episode's pass before this one RAN with {_cov:.0f} MiB in this room ({room:.0f} MiB) -- its pool, stream blocks and "
                                f"buffers are this pass's; the lack {lack:.0f} -> {_more:.0f} MiB (formhp-pf2b-roomkeep-1125)")
                    lack = _more
                    a._count("pf2b_room_kept")
            _rcap = float(getattr(ask, "room_cap_mib", 0.0) or 0.0)
            if lack > 0.0 and _rcap > 0.0 and s.card == 0 and not a._gave:
                # formhp-pf2b-preproom-1125 (222a): while an attempt is being prepared today's pass grows the room to the episode's need at most (see
                # formhp_pf2b_hostroom.expected_room_bytes: Z1D25 "grant room 7680->12590 (+4910) ... zuege=1748 warte=victims-moved", READY 24 s late).
                # The grant is smaller, the chunk fit decides the pass's width from what stands then (fewer rows -- never an unbooked byte).
                _allowed = max(0.0, max(_rcap, room) - room)
                if lack > _allowed:
                    cov_note = ((cov_note + "; ") if cov_note else "") + (f"PF2b: an episode is being prepared -- today's pass may take the room to "
                                f"{max(_rcap, room):.0f} MiB (the episode's sized need), the lack {lack:.0f} -> {_allowed:.0f} MiB; the pass runs narrower "
                                f"(formhp-pf2b-preproom-1125)")
                    lack = _allowed
                    a._count("pf2b_prep_room_capped")
            soft_note = ""
            if lack > 0.0 and bool(getattr(ask, "fits_as_is", False)) and fresh:
                _phys = float(s.free_mib)
                if s.live_free_mib is not None and float(s.live_free_mib) >= 0.0:
                    _phys = min(_phys, float(s.live_free_mib))
                if need <= _phys - float(s.hard_floor_mib):
                    # formhp-a3width-1110 (A3 boot 154037, Z.30927): "pass_start need=505 rows=64 ... frei=765 -> grant room 0->1516" at EVERY 64-row pass -- the
                    # 1024 MiB plan line was counted as a shortage (lack 764) although the pass fits the card above the hard floor; the grant stayed paper but still
                    # started victim-move jobs (64/min). The plan line is SOFT at runtime, hard is the floor only.
                    soft_note = (f"plan line is soft: the pass (need {need:.0f} MiB) fits above the hard floor ({_phys:.0f} - {float(s.hard_floor_mib):.0f} MiB); "
                                 f"no lend for the {lack:.0f} MiB the plan line lacks")
                    lack = 0.0
                    a._count("soft_plan_line")
            # a partner card lends only once its consumer (PF2b) measured the lendable rows (``room_ceiling_mib``: the field tails its place swap can
            # empty); no ceiling on a peer = nothing to lend (never an unbounded lend)
            ceil_ok = s.card == 0 or s.room_ceiling_mib > 0
            may_lend = bool(ask.may_lend) and bool(s.lend_ok) and ceil_ok
            base = 0.0 if s.room_in_nvml else room   # a release card: the standing room is NOT in free (``free_mib`` excludes its unused part) -- lack is the whole room it needs
            target = max(0.0, base + lack) if may_lend else min(room, max(0.0, base + lack))
            why = [live_note] if live_note else []
            if soft_note:
                why.append(soft_note)
            if plain_note:
                why.append(plain_note)
            if cov_note:
                why.append(cov_note)
            if room > 0.0 and not net:
                # formhp-vramnext-1111 (boot f0c90c054c: 142 pass_starts with room > 0, NOT ONE "F5-1" line -- the bare flag explained nothing):
                # name WHICH condition made the net sizing off. Log only -- every number above this point is computed before the hint and stays
                # exactly as before. The round hook's note_pass (formhp_scheduler_hooks.py:2054 -> ``note_pass``) flips STANDING to IN_USE before
                # the pass start runs, so a miss on ``state`` is the normal case and is spelled out in the hint.
                why.append(_net_off_hint(a, room))
            if lack > 0 and ask.may_lend and not may_lend:
                why.append(f"Peer-Leihweg fehlt ({(_why_no_lend(s) if not s.lend_ok else 'Decke der leihbaren Zeilen nicht gemessen')}): "
                           f"{lack:.0f} MiB über frei + trimmbar nicht leihbar")
            if s.slot_mib > 0 and target > 0:
                target = math.ceil(target / s.slot_mib - 1e-9) * s.slot_mib
            if s.card == 0 and s.room_ceiling_mib > 0 and (self._pf2b_want or self._pf2b_rows):
                # pf5l3f-1114 (review R1 / R3): the rows a PF2b episode wants or has booked are NOT the room's to lend -- the lend ceiling is capped by them, and when the room already holds more (a pass
                # chain's standing room) the surplus branch below gives the MiB back at this pass start; the pass then runs the width the rest pays (named)
                _res = self.pf2b_rows_reserved_mib()
                _eff = max(0.0, float(s.room_ceiling_mib) - _res)
                if target > _eff:
                    why.append(f"PF2b rows {_res:.0f} MiB are not the room's: lend ceiling {s.room_ceiling_mib:.0f} -> {_eff:.0f} MiB")
                    target = _eff
            if s.card == 0 and self._pf2b_rows and rows_keep_room_on() and target > room and self.pf2b_rows_pending_mib() <= 0.0:
                # z1b24-1115 (boot Z1B23 b1724c07ec, D log ..._1116_015722.D.log Z.37686 / 37799-37803): ROWS-BOOK booked 11 levels (1402 MiB, "k_cap=164->175", map-up committed "arena_mib=+1402"), and in the SAME
                # second ``pass_start ... room 8402->11096 (+2694)`` -> KVELASTIC "slots_per_layer=90->69 arena_mib=-2598 demoted=517" lowered the ladder's level k below the booked rows (the mapped rows are the LEADING rows
                # of every layer: a lend that lowers k unmaps the booked top rows first) -> the swap build counted ``mapped_free_rows=0`` (k - occupied = 1 per layer) and refused "792 mapped 5090 rows are needed ... 0 stand".
                # The lend ceiling cap above only moved a NUMBER (12498 -> 11096), it did not keep the rows. Same rule as the swap's hold below (and ``_give_ceiling``: "a pass / seat does not take the booked rows back
                # before the episode ends"): while rows are BOOKED AND MAPPED (a map-up in flight is the other branch: its bytes are reserved against the free part and the room grows to cover, PF5L2 B2) the room does not grow beyond what it is -- the pass runs the width that room pays (named), the rows stay mapped for the swap build that follows
                why.append(f"PF2b rows {self.pf2b_rows_reserved_mib():.0f} MiB are booked for an episode's place swap: the room stays {room:.0f} MiB (grant {target:.0f} -> {room:.0f}); the lend would unmap the booked rows")
                target = room
            if s.card == 0 and self._pf2b_swap_holds and target > room:
                # pf5l3j2 (review a2e1b4ab A1; PF5L3i boot Z.37640-37651: the room's alias rows are the pass pool's memory, a swap that reads experts into rows the room takes corrupts the running pass): while a
                # PF2b place swap holds 5090 rows the room does NOT grow beyond what it already is -- the pass runs the width that room pays (named), never refused for it (as the pf5l3f cap above and ``_give_ceiling``)
                why.append(f"PF2b place swap holds 5090 rows: the room stays {room:.0f} MiB (grant {target:.0f} -> {room:.0f})")
                target = room
            if s.room_ceiling_mib > 0 and target > s.room_ceiling_mib:
                why.append(f"room ceiling {s.room_ceiling_mib:.0f} MiB")
                target = max(room, s.room_ceiling_mib) if room > s.room_ceiling_mib else s.room_ceiling_mib
            exp_now = s.owners.get(EXPERTS)
            if may_lend and exp_now is not None and float(exp_now) >= 0.0:
                # formhp-overbook-1109 (7xb4 "grant room 114->12310 (+12196)" with experts 12016 -> -180; "room 718->3552 (+2834)" with experts 1488 -> -1346): a room is
                # LENT out of the expert rows that are mapped -- room + experts is all there is to lend. The slot rounding above rounded UP past it; the grant is cut to the rows
                # there are (whole slots down, never below the room already lent), named; the pass then runs the width those rows pay
                cap_t = room + float(exp_now)
                if target > cap_t + 1e-6:
                    cut = max(room, math.floor(cap_t / s.slot_mib + 1e-9) * s.slot_mib) if s.slot_mib > 0 else max(room, cap_t)
                    why.append(f"experts mapped {float(exp_now):.0f} MiB: the lend cannot exceed room {room:.0f} + experts = {cap_t:.0f} MiB (grant {target:.0f} -> {cut:.0f})")
                    a._count("lend_capped_by_experts")
                    target = cut
            delta = target - room
            # what the room covers of the lack: the room's CHANGE for an account whose free includes the standing room, the WHOLE room for a release card (``room_in_nvml``: its free
            # excludes the room's unused part, so the standing room is part of what covers the lack, not only what it grows by)
            cover_by = target if s.room_in_nvml else delta
            soft = 0.0
            if lack > 0 and cover_by < lack:
                # a decision PLANS to the plan line; the soft band down to the hard floor is
                # for a runtime surprise, never planned into -- named only
                gap = min(lack - cover_by, max(0.0, s.free_above_hard() - max(0.0, s.free_above_plan()))) if fresh else 0.0
                if gap > 0:
                    why.append(f"the plan line keeps {gap:.0f} MiB between it and the hard floor {s.hard_floor_mib:.0f} (not planned into)")
            covered = need - max(0.0, lack - max(0.0, cover_by) - soft) if lack > 0 else need
            # review-vramhaus-s1-1108 B3: only a consumer that names a minimum is refused; with min 0 every lend helps (it frees VRAM). Before:
            # free far below the plan line + a ceiling cut gave covered < 0 -> no lend at all on a card below the plan line (the OOM direction)
            _ceil_eff = max(0.0, float(s.room_ceiling_mib) - (self.pf2b_rows_reserved_mib() if s.card == 0 else 0.0))   # pf5l3g: the rows a PF2b episode wants / holds are not the passes' either
            if inside and float(ask.min_mib) > 0.0 and s.room_ceiling_mib > 0.0 and need > _ceil_eff - PF2B_INSIDE_ROOM_PASS_FLOOR_MIB:
                # the extra lives inside the room only while the (effective) ceiling still leaves the passes a floor to run in
                covered = 0.0
                why.append(f"the episode's extra {need:.0f} MiB leaves the passes only {max(0.0, _ceil_eff - need):.0f} MiB of the effective room ceiling {_ceil_eff:.0f} "
                           f"(ceiling {s.room_ceiling_mib:.0f} less PF2b rows; floor {PF2B_INSIDE_ROOM_PASS_FLOOR_MIB:.0f} MiB)")
            elif inside and float(ask.min_mib) > 0.0:
                why.append(f"PF2b extra {need:.0f} MiB is carried INSIDE the room in use ({room:.0f} MiB, ceiling {s.room_ceiling_mib:.0f}): net sizing although state=in-use -- the next passes' asks carry it and run narrower")
            ok = float(ask.min_mib) <= 0.0 or covered >= float(ask.min_mib)
            if not ok:
                # nothing useful fits: no lend for a pass that does not get its minimum (a surplus still goes back)
                delta = min(0.0, delta)
                target = room + delta
                why.append(f"min {ask.min_mib:.0f} MiB does not fit (covers {covered:.0f})")
            lend_slots = int(round(max(0.0, delta) / s.slot_mib)) if s.slot_mib > 0 else 0
            measured_places = s.partner_free_places >= 0
            by_card: Mapping[int, int] = {}
            if victims is not None:
                # R4: the one place account decided (to_partner, to_cpu, by card); a victim count never exceeds the slots this grant takes
                measured_places = True
                to_partner, to_cpu, by_card = int(victims[0]), int(victims[1]), dict(victims[2] or {})
            else:
                to_partner = min(lend_slots, s.partner_free_places) if measured_places else 0
                to_cpu = lend_slots - to_partner if measured_places else 0
            wait = WAIT_VICTIMS if to_partner > 0 else WAIT_NONE
            # LEIH-ETA (formhp-haus3080-1109): the victims are expert-layer MOVES (slots x slot MiB / move MiB), priced on the measured job cost line
            moves_partner = a.moves_of_slots(to_partner, s)
            max_wait = a.move_cost(moves_partner)[0] if to_partner > 0 else 0.0
            # formhp-a3width-1110 step ii A (A3 boot 154037, FORMHP-VRAMHAUS ev=pass_start need=505 rows=64 frei=765: EVERY 64-row pass logged
            # "grant room 0->758 ... opfer partner=1 zuege=287 warte=victims-moved max 1508 ms" although ChunkFit.room() never grew -- the deadband
            # brought the same width back, so the grant was pure paper). fits_as_is asks keep their BOOKING (room_target_mib, room_delta_mib, the
            # owner publish below stay as today) but plan NO victims: victims start when room() really grows. The driver-free cap above (formhp-
            # roomoom-1110) and the soft plan-line rule are untouched.
            paper_grant = bool(getattr(ask, "fits_as_is", False)) and lend_slots > 0
            if paper_grant:
                lend_slots = 0
                to_partner = 0
                to_cpu = 0
                wait = WAIT_NONE
                max_wait = 0.0
                moves_partner = 0
                why.append("booked only: the pass runs at the width that fits as it is; victims start when room() really grows")
                a._count("paper_grant")
            if not fresh:
                why.append(f"free reading stale ({t_now - s.free_t:.1f}s): free counted as 0")
            if to_cpu > 0:
                why.append(f"{to_cpu} victims to CPU: no free VRAM place (partner places {s.partner_free_places})")
            if lend_slots > 0 and not measured_places:
                why.append("victims: partner places not measured (S2) -- KVELASTIC chooses as before")
            if delta < 0:
                if net:
                    why.append(f"surplus {-delta:.0f} MiB back (standing room {room:.0f} > net need {max(0.0, lack_old):.0f} = need {need:.0f} - free {max(0.0, free_plan):.0f} "
                               f"- pool {pool:.0f}; F5-1)")
                else:
                    why.append(f"surplus {-delta:.0f} MiB back (need {need:.0f} < free {max(0.0, free_plan):.0f} + pool {pool:.0f})")
            reason = "; ".join(why) or "fits"
            from_free = min(need, max(0.0, free_plan)) + soft
            from_pool = min(max(0.0, need - max(0.0, free_plan)), pool)
            g = Grant(ok=ok, room_delta_mib=delta, room_target_mib=target, from_free_mib=from_free, from_pool_mib=from_pool,
                      lend_slots=lend_slots, to_partner=to_partner, to_cpu=to_cpu, wait=wait, max_wait_ms=max_wait, reason=reason,
                      seq=s.seq, covered_mib=max(0.0, covered), to_partner_by_card=by_card)
            if dry:
                return g
            a._trim_said = None   # review-vramboss-1109 R2: a new grant -- the next surplus trim is a new one
            a._stand_trim_said = None   # formhp-f5bedarf-1110 F5-2: the same for the pass end's stand trim
            before = s.table()
            after = before
            # formhp-a3width-1110 step ii A: a paper grant (fits_as_is) never lands -- it starts no room_granted span (_grant_t) and no wait-time
            # estimate (_last_to_partner / _last_moves feed the bound at Z.2233/2276); the booking itself (_last_target, owners, line) stays.
            if delta > 0 and not paper_grant:
                a._last_to_partner = int(to_partner)
                a._last_moves = int(moves_partner)
                if a._grant_t is None:
                    a._grant_t = t_now   # formhp-roomoom-1110: the lend's FIRST ask (kept until it lands: refusals in between are part of the span)
            a._last_target = float(target)
            if delta > 0 and need > 0:
                a._lend_ratio.append(float(target) / float(need))
                del a._lend_ratio[: max(0, len(a._lend_ratio) - 256)]
            if locked:
                a._end_stand(consumed=True)
                a._gave = False
                o = dict(s.owners)
                o[PASS] = need
                o[ROOM] = target
                if EXPERTS in o:
                    o[EXPERTS] = o[EXPERTS] - delta
                    clamp_experts(a, o, s)
                a.state = IN_USE if target > 0 else IDLE
                after = a._publish(owners=o, partner_free_places=(max(0, s.partner_free_places - to_partner) if (measured_places and s.partner_free_places >= 0)
                                                                     else s.partner_free_places)).table()
            a._count("pass_start")
            self._f5_note(a, s, net=net, need=need, room=room, target=target, delta=delta, lack_old=lack_old, may_lend=may_lend,
                          to_partner=to_partner, moves_partner=moves_partner, measured_places=measured_places)
            if need > 0.0 and room > 0.0 and lack <= 0.0 and need > max(0.0, free_plan - (0.0 if net else room)) + pool:
                a._count("lend_before")   # formhp-relocev-1109 S0: the pass needs the lent room (without it free + pool would not cover) and it STANDS already
            a._line("pass_start", f"consumer={ask.consumer} need={need:.0f}({ask.need_src}) rows={ask.rows} min={ask.min_mib:.0f}",
                       before, after, s.free_mib,
                       f"{'grant' if ok else 'refuse'} room {room:.0f}->{target:.0f} ({delta:+.0f}) frei {from_free:.0f} pool {from_pool:.0f} "
                       f"slots {lend_slots} opfer {f'partner={to_partner} cpu={to_cpu}' if measured_places else 'KE (S2)'}"
                       f"{f' zuege={moves_partner}' if moves_partner != to_partner else ''} warte={wait or '-'}"
                       f"{f' max {max_wait:.0f} ms' if max_wait else ''}{'' if locked else ' (spiegel belegt: ohne Buchung)'}", reason)
            return g
        finally:
            if locked and not held:
                a._lock.release()

    def _f5_note(self, a: "Haushalt", s: Snapshot, *, net: bool, need: float, room: float, target: float, delta: float, lack_old: float, may_lend: bool,
                 to_partner: int, moves_partner: int, measured_places: bool) -> None:
        """formhp-f5bedarf-1110: the figures of FEATURE-EFFECT ``f5-bedarf`` of one booked pass start (counters on the account, O(1), no line, no lock of its own;
        an instrument -- never raises). Saved = what the OLD formula (room + need - free - pool, same slot rounding) would have lent more than this decision."""
        try:
            if need > 0.0 and target > 0.0:
                self._f5_ratio.append(float(target) / float(need))
                del self._f5_ratio[: max(0, len(self._f5_ratio) - 512)]
            if delta > 0.0:
                a._count("f5_lent_n")
                a._count("f5_lent_mib", int(round(delta)))
            if need > 0.0 and room >= need:
                a._count("f5_covered_total")   # the standing room alone covers the measured need
                if delta > 0.0:
                    a._count("f5_covered_lent")   # ... and the pass start lent on top anyway (7xc3c: 218 of 242)
                    a._count("f5_covered_lent_mib", int(round(delta)))
            if not net:
                return
            a._count("f5_net")
            if delta < 0.0:
                a._count("f5_surplus_back_n")
                a._count("f5_surplus_back_mib", int(round(-delta)))
            old_t = max(0.0, room + lack_old) if may_lend else min(room, max(0.0, room + lack_old))
            if s.slot_mib > 0 and old_t > 0:
                old_t = math.ceil(old_t / s.slot_mib - 1e-9) * s.slot_mib
            old_lent = max(0.0, old_t - room)
            saved = max(0.0, old_lent - max(0.0, delta))
            if saved > 0.0:
                a._count("f5_saved_mib", int(round(saved)))
                if s.slot_mib > 0:
                    old_slots = int(round(old_lent / s.slot_mib))
                    old_partner = min(old_slots, s.partner_free_places) if measured_places else 0
                    a._count("f5_saved_slots", max(0, old_slots - int(round(max(0.0, delta) / s.slot_mib))))
                    a._count("f5_saved_moves", max(0, int(a.moves_of_slots(old_partner, s)) - int(moves_partner)))
        except Exception as exc:  # noqa: BLE001 -- an instrument
            self.instrument_error("Hauptverteiler._f5_note", exc)

    def f5_effect(self) -> Dict[str, float]:
        """FEATURE-EFFECT ``f5-bedarf``: target / need of the granted rooms (p50 / p90; target <= 1.35, 7xc3c 2.11), the MiB lent and the MiB / slots / victim moves the NET
        sizing saved against the old formula, the surplus handed back at the pass start, the cases "the standing room covers the need, yet more was lent" (target 0, 7xc3c 218),
        the stand trims at the pass end (n / MiB / repeats)."""
        def tot(k: str) -> float:
            return float(sum(int(h.counters.get(k, 0)) for h in list(_CARDS.values())))

        r = sorted(self._f5_ratio)
        e: Dict[str, float] = {k: tot("f5_" + k) for k in ("lent_n", "lent_mib", "net", "saved_mib", "saved_slots", "saved_moves", "surplus_back_n", "surplus_back_mib",
                                                          "covered_total", "covered_lent", "covered_lent_mib")}
        e["stand_trim_n"], e["stand_trim_mib"], e["stand_trim_repeat"] = tot("stand_trim"), tot("stand_trim_mib"), tot("stand_trim_repeat")
        if r:
            e["target_over_need_p50"] = float(r[len(r) // 2])
            e["target_over_need_p90"] = float(r[min(len(r) - 1, int(math.ceil(0.9 * len(r))) - 1)])
        e["room_net_on"], e["stand_trim_on"] = (1.0 if room_net_on() else 0.0), (1.0 if stand_trim_on() else 0.0)
        return e

    def episode_keeps(self, a: "Haushalt") -> Tuple[bool, str]:
        """EPISODE: a standing room inside an open prefill episode stays -- unless no pass came for longer than a return + re-lend costs (measured)."""
        if a.state != STANDING or a._stand_t is None:
            return True, "Episode offen"
        idle_ms = (a.clock() - float(a._stand_t)) * 1e3
        rl = a.relend_ms()
        if rl is None:
            # review-vramhaus-s1-1108 §9 E2: without a measured return + re-lend the episode had NO bound (a queue that never empties -- every seat taken,
            # bs6 under load -- held the room for minutes beside cold decode rounds; 230v7t). Until the first
            # out/back job is measured the one-event rule of S1 holds: the stand lasts until the next event
            return False, ("Episode offen, aber Rückgabe + Neu-Leihe noch nicht gemessen (kein out/back-Job): Ein-Ereignis-Regel, zurück")
        if idle_ms > rl:
            return False, (f"Episode offen, aber {idle_ms:.0f} ms ohne Pass > gemessene Rückgabe + Neu-Leihe {rl:.0f} ms ({BOSS.relend_basis or 'Median back + out'}): zurück")
        return True, (f"Prefill-Episode offen: steht ({idle_ms:.0f} ms ohne Pass, Rückgabe + Neu-Leihe "
                      + (f"{rl:.0f} ms gemessen: {BOSS.relend_basis or 'Median back + out'}" if rl is not None else "noch nicht gemessen") + "); Decode-Runden beenden sie nicht")

    def pass_end(self, a: "Haushalt", next_admitted: bool, event: int = -1, why: str = "", room_mib: Optional[float] = None,
                 episode_open: bool = False) -> Return:
        """The pass end's decision (``_pass_end``) and, when it ends the 5090's episode (the room goes back, nothing stands), the N1 floor of the room's width
        (``_ep_peer_w``) is forgotten: the next episode starts from its own peer widths."""
        _placer_event("pass_end")   # formhp-placer-1113
        r = self._pass_end(a, next_admitted, event=event, why=why, room_mib=room_mib, episode_open=episode_open)
        try:
            if not r.stand and float(r.give_mib) > 0.0 and int(a.snapshot.card) == 0:
                self._ep_peer_w = 0
        except Exception:  # noqa: BLE001 -- the floor only lifts; a missed reset is caught at the next pass start without a held room
            pass
        # formhp-qmvram-refill-1111 (review BLOCK on da4c738bab, condition 2): NOT here -- at pass_end the return has only
        # been DECIDED, the room is still lent (transient>0); refilling now races the give-back (torch OOM). The refill
        # fires at the return's COMPLETION: room_landed (the room mirror reached 0) and the handback-closed event the KV
        # tick delivers (due()). Order: room back to the experts, then fill up to the card's free measured AT the event (torch.cuda.mem_get_info, the household's reading place --
        # not a clock/poll), then the decode.
        return r

    def _pass_end(self, a: "Haushalt", next_admitted: bool, event: int = -1, why: str = "", room_mib: Optional[float] = None,
                  episode_open: bool = False) -> Return:
        """Pass-Ende. ``next_admitted``: a prefill waits that the next pass takes (gate + seat), the chain is open, no decode ran since.
        Then the room STANDS until the next scheduler event (that pass's ``pass_start`` re-sizes it, a surplus goes back there);
        otherwise it goes back now. A room already standing since an EARLIER event (no pass came) goes back now.

        ``episode_open`` (EPISODE):
        a prefill waits (queue or a chunked request) -- the room stands across decode rounds and ticks without a
        pass; it goes back when the episode ends (no prefill waits) or no pass came for longer than the measured return + re-lend (``episode_keeps``).
        The decode runs beside it (never waits on the household); the victims stay on their partner places (no back job, no new out job)."""
        s = a._snap
        room = s.room_mib() if room_mib is None else max(0.0, float(room_mib))  # the consumer's actual room wins over the mirror
        if room <= 0:
            return Return(0.0, False, "nichts geliehen", s.seq)
        if episode_open and not (a._gave and a.state != STANDING):
            keep, ewhy = a.episode_keeps()
            if keep and a.state == STANDING:
                # already standing for this episode: O(1), no lock, no line (every round tick of the episode asks)
                a._count("episode_tick")
                return Return(0.0, True, ewhy, s.seq)
            if keep:
                a._count("episode_stand")
                r = a.pass_end(True, event=event, why=ewhy, room_mib=room)
                if r.stand:
                    a._stand_episode = True
                return r
            a._count("episode_relend_bound")
            a.state = IN_USE   # the bound ran out: the stand is released below as a plain return
            a._end_stand(consumed=False)
            return a.pass_end(False, event=event, why=ewhy, room_mib=room)
        locked = a._decide_lock()
        try:
            again = a.state == STANDING and event >= 0 and a.stand_event >= 0 and event != a.stand_event
            # review-vramhaus-s1-1108 B2: the last pass end gave the room back and no pass came since (the return still runs): its rest never stands
            # again -- every later handback_tick (the gate's / handback_pre_run's room_step, a tick that sees a newly admitted prefill) drives the
            # return on; the next pass re-sizes at its own pass start (room() reuses what is still held). Before: such a call re-stood the rest and
            # room() never drove the return (a decode batch could launch beside a "standing" half-returned room)
            regive = a._gave and a.state != STANDING
            stand = bool(next_admitted) and not again and not regive
            if stand:
                reason = f"nächster Pass zugelassen ({why or 'Kette offen'}): steht bis zum nächsten Ereignis, dessen Pass-Start bemisst neu"
            elif again:
                reason = "stand seit dem letzten Ereignis, kein Pass kam: zurück"
            elif regive and next_admitted:
                reason = "zurückgegeben seit dem letzten Pass-Ende, kein Pass kam: die Rückgabe läuft weiter"
            else:
                reason = f"kein zugelassener nächster Pass ({why or 'Kette zu'}): alles zurück"
            give = 0.0 if stand else room
            if stand and stand_trim_on():
                # formhp-f5bedarf-1110 F5-2 (7xc3c: the pass end left the WHOLE room standing -- ``give = 0`` -- whatever the last pass start had sized): a stand keeps what the last
                # pass start granted (``_last_target``, NET with F5-1); the rest goes back, the stand and the open chain stay. Same form as the episode trim of ``decode_break``
                # (Return(give > 0, stand=True) = "trim, it stands"; the consumer trims its room to the bytes it keeps); ITS OWN repeat cell ``_stand_trim_said`` (a pass end trim and
                # a decode-batch trim of the same pair are two different decisions, each said once until it lands)
                lt = a._last_target
                if lt is not None and float(lt) > 0.0 and room > float(lt) + max(1.0, float(s.slot_mib)) - 1e-6:
                    return self._stand_trim(a, s, room, float(lt), locked, event, reason)
            if not stand and a._gave and not again:
                # the return of the last pass end is still running (transient > 0 at this tick): counted, the mirror and the line unchanged
                a._count("give_repeat")
                return Return(give, False, reason, s.seq)
            before = s.table()
            after = before
            if locked:
                if stand:
                    if a.state != STANDING:
                        a._stand_t, a._stand_mib = a.clock(), room
                    a.state = STANDING
                    a.stand_event = int(event)
                else:
                    a._end_stand(consumed=False)
                    a.state = IDLE
                    a.stand_event = -1
                    o = dict(s.owners)
                    o[ROOM] = 0.0
                    o[PASS] = 0.0
                    if EXPERTS in o:
                        # formhp-overbook-1109 (7xb2 "vorher={room:2045,experts:9731} nachher={experts:13820}": the pass start had already moved 2045 MiB of the room to the experts
                        # (surplus back), the consumer's room is the 4089 MiB it still held -> +4089 counted the 2045 twice): the mirror credits what the MIRROR lent
                        o[EXPERTS] = o[EXPERTS] + min(room, max(0.0, float(s.room_mib())))
                        clamp_experts(a, o, s)
                    after = a._publish(owners=o).table()
            a._gave = not stand
            a._count("stand" if stand else "give")
            a._line("pass_end", f"next_admitted={int(bool(next_admitted))} event={event}", before, after, s.free_mib,
                       f"{'steht' if stand else 'zurück'} {room:.0f} MiB", reason)
            return Return(give, stand, reason, s.seq)
        finally:
            if locked:
                a._lock.release()

    def _stand_trim(self, a: "Haushalt", s: Snapshot, room: float, lt: float, locked: bool, event: int, reason: str) -> Return:
        """formhp-f5bedarf-1110 F5-2: the pass end leaves the room standing, but only ``lt`` (the last pass start's net grant) of it -- the surplus above goes back. The caller holds
        the decision lock (``locked``); the stand state is that of a plain stand. A repeat of the same (room, grant) pair before it landed is counted, not said again."""
        give = room - lt
        key = (int(round(room)), int(round(lt)))
        if a.state != STANDING and locked:
            a._stand_t, a._stand_mib = a.clock(), room
        if locked:
            a.state = STANDING
            a.stand_event = int(event)
        if a._stand_trim_said == key:
            a._count("stand_trim_repeat")
            return Return(give, True, "Überschuss-Rückgabe läuft (wiederholt)", s.seq)
        a._stand_trim_said = key
        a._gave = False
        a._count("stand")
        a._count("stand_trim")
        a._count("stand_trim_mib", int(round(give)))
        before = s.table()
        after = before
        if locked:
            o = dict(a._snap.owners)
            o[ROOM] = lt
            if EXPERTS in o:
                # the surplus above the last grant that the MIRROR still holds as room goes back to the experts (not the consumer's figure; see decode_break's trim)
                o[EXPERTS] = o[EXPERTS] + min(float(give), max(0.0, float(a._snap.room_mib()) - lt))
                clamp_experts(a, o, a._snap)
            after = a._publish(owners=o).table()
        why = (f"{reason}; Raum {room:.0f} MiB über der letzten Zuteilung {lt:.0f} MiB: nur der Überschuss {give:.0f} MiB zurück, die Zuteilung steht (F5-2)")
        a._line("pass_end", f"next_admitted=1 event={event} trim=1", before, after, s.free_mib, f"zurück {give:.0f} MiB, steht {lt:.0f} MiB", why)
        return Return(give, True, why, s.seq)

    def decode_break(self, a: "Haushalt", room_mib: Optional[float] = None, episode_open: bool = False) -> Return:
        """A decode / verify batch is built while the room stands: it goes back now (the decode gets its experts; the return itself
        runs over the existing non-blocking hand-back path, the decode does not wait on the household). EPISODE: inside an open prefill episode the
        decode runs beside the standing room instead (``episode_keeps``) -- the break comes at the episode's end or its measured re-lend bound."""
        if decode_return_on():
            # formhp-7xb5-1109 F5 (04.11.: prefill first, one chunk behind the other, the decode pauses;
            # 7xb4 live aeb82714d: room 4430-12310 MiB stands "naechster Pass zugelassen", decode rounds run beside it, experts
            # 7.6-10 GiB instead of > 20, cold_total 2660 per round (55 per layer), TIER-HITS host share 2-40 %, peer_rtt p50 17.3 ms > 15.6): a decode batch is built -- NO room stands above
            # the decode's need. The WHOLE room goes back now (the return runs over the existing non-blocking hand-back path, the decode does not wait on the household, nothing
            # brakes it); the next pass is paid by the relocation per EVENT (pass_start's grant waits for the victims), not by a room held across decode rounds. No trim, no
            # episode stand for a decode: what the pass will need again is lent again at its pass_start.
            if a.state == STANDING:
                a._count("decode_break")
            a._count("decode_return")
            if episode_open:
                a._count("episode_decode_end")
            return a.pass_end(False, why="Decode-Batch: kein Raum ueber dem Decode-Bedarf (Prefill-first, Rueckgabe ungebremst)", room_mib=room_mib)
        if episode_open and episode_decode_on():
            # EPISODE-DECODE (formhp-haus3080-1109, 230v7x6 4a0f9ca61): pass_start granted "room 10441->4272 (-6170) surplus back", the
            # consumer's give-back did not land (FORMHP-ROOM-HANDBACK lent_back=0 residue 10441), the episode kept the 10441 MiB standing and 6 seats decoded
            # beside it (POST-RETURN cold ratio 15.23). A room above what the last pass_start granted is no pass's need: beside a
            # decode batch it goes back (rule: what the pass does not need belongs to the decode). Within the grant the episode stands as before.
            s = a._snap
            room = s.room_mib() if room_mib is None else max(0.0, float(room_mib))
            lt = a._last_target
            slack = max(1.0, float(s.slot_mib))
            if lt is not None and room > float(lt) + slack - 1e-6:
                a._count("episode_decode_surplus")
                if boss_on() and float(lt) > 0:
                    # formhp-vramboss-1109 F3 (review-haus3080-1109):
                    # only the SURPLUS above the last grant goes back -- the part the next pass of the same episode
                    # needs stays standing (no back job + out job per pass); the consumer trims its room to the bytes it keeps (ChunkFit.room
                    # haus_keep_bytes). Return(give > 0, stand=True) = "trim, the episode stands"
                    give = room - float(lt)
                    key = (int(round(room)), int(round(float(lt))))
                    if getattr(a, "_trim_said", None) == key:
                        # review-vramboss-1109 R2: the same trim again (it has not landed yet: the give-back's retry wait, a deferred release, the
                        # hand-back gate's room_step) -- counted, no line, no mirror write (room_landed carries what really holds); before: one line at
                        # every decode batch until it landed (the old full return said its repeats as give_repeat without a line)
                        a._count("episode_decode_trim_repeat")
                        return Return(give, True, "Überschuss-Rückgabe läuft (wiederholt)", s.seq)
                    a._trim_said = key
                    a._count("episode_decode_trim")
                    before = s.table()
                    after = before
                    if a._decide_lock():
                        try:
                            o = dict(a._snap.owners)
                            o[ROOM] = float(lt)
                            if EXPERTS in o:
                                # formhp-overbook-1109: the surplus above the last grant that the MIRROR still holds as room goes back to the experts (not the consumer's figure)
                                o[EXPERTS] = o[EXPERTS] + min(float(give), max(0.0, float(a._snap.room_mib()) - float(lt)))
                                clamp_experts(a, o, a._snap)
                            after = a._publish(owners=o).table()
                        finally:
                            a._lock.release()
                    why = (f"decode batch beside {room:.0f} MiB of room above the last grant {float(lt):.0f} MiB: only the surplus {give:.0f} MiB "
                           "goes back, the grant stands for the episode's next pass")
                    a._line("decode_break", "episode=1 trim=1", before, after, s.free_mib, f"zurück {give:.0f} MiB, steht {float(lt):.0f} MiB", why)
                    return Return(give, True, why, s.seq)
                a.state = IN_USE if a.state == STANDING else a.state
                a._end_stand(consumed=False)
                return a.pass_end(False, why=(f"decode batch beside {room:.0f} MiB of room above the last grant {float(lt):.0f} MiB (a surplus "
                                                 "no pass needs): the episode ends"), room_mib=room_mib)
        if episode_open and a.state == STANDING and boss_on() and effguard_on() and int(a.snapshot.card) == 0:
            # formhp-vramboss-1109 EFF-GUARD
            # (live 7x7 vs 7w4: eff-Runde bs1-5 +4-10 %): once the measured effective round beside a lent room is worse than without
            # one, a decode batch ends the episode -- the decode runs with its experts, the next pass lends again (verdict filed in the background: O(1))
            worse, ewhy = self._eff_verdict
            if worse:
                a._count("episode_eff_break")
                self._count("episode_eff_break")
                a.state = IN_USE
                a._end_stand(consumed=False)
                return a.pass_end(False, why=f"decode batch inside the episode: {ewhy} -- worse: the room goes back, the decode has its experts", room_mib=room_mib)
        if episode_open:
            r = a.pass_end(False, why="Decode-Batch", room_mib=room_mib, episode_open=True)
            if r.stand:
                a._count("episode_decode_beside")
                return r
            return r
        if a.state == STANDING:  # review-vramhaus-s1-1108: a broken stand, not every gate room_step of an already running return
            a._count("decode_break")
        return a.pass_end(False, why="Decode-Batch", room_mib=room_mib)

    def note_pass(self, a: "Haushalt") -> None:
        """A prefill pass was sized (chunk_fit_width): a standing room is in use again even when the consumer's room() returns before asking
        (the pass came -- the next tick must not read the stand as "no pass came"). O(1), no lock needed for the state flag."""
        a._gave = False
        if a.state == STANDING:
            a._end_stand(consumed=True)
            a.state = IN_USE
            a.stand_event = -1

    def request_end(self, a: "Haushalt", aborted: bool = False) -> Return:
        """Anfrage-Ende/-Abbruch: a standing room goes back (an admitted pass that will not come)."""
        _placer_event("request_end")   # formhp-placer-1113
        if a.state != STANDING:
            return Return(0.0, False, "nichts stehend", a._snap.seq)
        a._count("request_abort" if aborted else "request_end")
        return a.pass_end(False, why="Anfrage abgebrochen" if aborted else "Anfrage beendet")

    def room_refused(self, a: "Haushalt", kind: str, decode_live: bool, t: Optional[float] = None, rest_rows: int = 0,
                     victims: int = 0, phys_short: Optional[str] = None) -> Tuple[bool, float, str]:
        """A chunk room grow was refused for a PHYSICAL precondition (``classify_refusal``). -> (wait, bound_ms, reason): wait = the prefill pass is held
        back now (the scheduler runs the decode meanwhile -- the decode never waits) because the measured refusal -> lend span of this kind (p90) has not
        run out since the episode's first refusal and the precondition progresses meanwhile (rounds run, or a V100 LAND acks on its own). Otherwise the
        narrow pass runs as before. O(1), no lock, no device."""
        now = a.clock() if t is None else float(t)
        ep = a._wait_ep
        if ep is not None and now - max(float(ep.get("t_last", ep["t0"])), float(ep.get("hold_until", 0.0))) > EPISODE_GAP_S:
            # haenger-7xb3-1109 Fix 2: the episode's OWN hold (the prefill is held back to t0 + bound, 11.3 s in 230v7xb3 > EPISODE_GAP_S) is no gap -- the
            # asks come that far apart because we held them; counted from t_last alone every ask opened a new episode at "0 von 11333 ms" (27x), the
            # bound was never reached and the hold never ended
            a._close_wait(granted=False)
            ep = None
        if ep is None:
            ep = a._wait_ep = {"kind": kind, "t0": now, "n": 0, "waited": 0, "said": None}
        elif ep.get("kind") != kind:
            # review S2-C: a kind change keeps the episode's t0 -- the prefill's wait has ONE total bound (a give-back's map-up after a decode, then a new
            # kind, must not restart the clock)
            ep["kind"], ep["said"] = kind, None
            ep.pop("no_wait", None)
        ep["n"] += 1
        ep["t_last"] = now
        el_ms = (now - float(ep["t0"])) * 1e3
        bound = a.wait_bound_ms(kind)
        bsrc = "p90 gemessen"
        if bound is None and span_kind(kind) == "victims" and a.move_measured() and a._last_to_partner > 0:
            # cold start: no refusal -> lend span measured yet, but the relocation rate is (note_relocation at every room job commit) --
            # the victims of this lend on the measured job cost line bound the first waits; a measurement, never a seed
            bound = a.move_cost(a._last_moves or a._last_to_partner)[0]
            bsrc = "Verlagerungsrate gemessen"
        if span_kind(kind) == "victims" and int(victims) > 0 and a.move_measured():
            # EPISODE (3) (230v7x2 while job 237 moved 298 victims in 9627 ms,
            # then 64-row passes at 3.5 tok/s; the prefill waits briefly for the relocation): the relocation in flight bounds the wait -- the
            # elapsed time + the victims still moving x the measured ms per move, extended only while their number falls (progress); a stalled job ends it
            vb = (now - float(ep["t0"])) * 1e3 + a.move_cost(int(victims))[0]
            n_prev = ep.get("vic_n")
            if n_prev is None or int(victims) < int(n_prev):
                ep["vic_bound"] = max(float(ep.get("vic_bound", 0.0)), vb)
                ep["vic_n"] = int(victims)
            if float(ep.get("vic_bound", 0.0)) > 0.0:
                # review-vramhaus-s1-1108 §10 V1: the running
                # relocation's own bound WINS over the p90 of older spans -- before max(p90, vic_bound): a stalled job (count no longer falling) still held
                # the prefill until the older spans' p90 (they carry the narrow passes that ran beside them). Extended only by progress (above)
                bound = float(ep["vic_bound"])
                bsrc = f"laufende Verlagerung: {int(victims)} Opfer, {a.move_cost(int(victims))[1]} gemessen"
        # the wait is never longer than the narrow passes the rest would take instead (both measured): waiting never loses against the old way
        nar = a.narrow_pass_ms()
        alt = nar * math.ceil(max(1, int(rest_rows)) / 64.0) if (nar is not None and int(rest_rows) > 0) else None
        if bound is None and alt is not None:
            # (230v7w2 -> 64-row passes at 73-254 tok/s
            # beside 3800-4800 tok/s wide passes; 7x -> narrow): the prefill waits for the event (the landing
            # bell rings at the ack / the map-up commit / the victims' commit); before this kind's span is measured the bound is the measured narrow
            # passes for the rest -- it runs narrow only when the measured wait is longer than they are
            bound, bsrc = alt, "schmale Pässe für den Rest (Wartespanne noch nicht gemessen)"
            rl = a.relend_ms()
            if rl is not None and rl < bound:
                # review A15: an unmeasured span's bound is also capped at the measured return + re-lend -- a long rest (300k rows x
                # 0.87 s / 64) must not hang on the bell alone for an hour
                bound, bsrc = rl, "gemessene Neu-Leihe (Wartespanne noch nicht gemessen)"
        if bound is not None and alt is not None and alt < bound:
            bound = alt
        if kind == "flip" and bound is not None and float(bound) > flip_hold_ms():
            # (342) a published flip is confirmed within a few rounds: the hold is never the "narrow passes for the rest" (1.2-2.0 s measured in Z1D97)
            bsrc = f"Umschalt-Haltegrenze (statt {bound:.0f} ms: {'schmale Pässe für den Rest' if (alt is not None and bound == alt) else bsrc})"
            bound = flip_hold_ms()
            a._count("wait_flip_capped")
        _cap = ack_hold_cap(kind, decode_live, bound)
        if _cap is not None:
            # formhp-ackhold-1126 (241, B): Z1D43 "record-acked: 0 von 1342597 ms (schmale Pässe für den Rest)" -- 22 min on an ack; measured spans of
            # this kind are capped too (that very span, 1343466 ms, went into the kind's samples)
            bsrc = f"Quittungs-Haltegrenze (statt {bound:.0f} ms: {'schmale Pässe für den Rest' if (alt is not None and bound == alt) else bsrc})"
            bound = _cap
            ACK_HOLD_STATS["capped"] += 1
            a._count("wait_ack_capped")
        med = a.wait_median_ms(kind)
        exp_src = "Median"
        if span_kind(kind) == "victims" and int(victims) > 0 and a.move_measured():
            # (c): the victims still moving x the measured ms per move is the wait to expect for THIS relocation -- the median of
            # earlier spans carries the narrow passes that ran beside them
            med, exp_src = a.move_cost(int(victims))[0], f"{int(victims)} Opfer: {a.move_cost(int(victims))[1]}"
        elif med is None and bsrc == "Verlagerungsrate gemessen":
            med = a.move_cost(a._last_moves or a._last_to_partner)[0]   # the cold start's expected wait stands in for the median
        # the lend comes not before the narrow passes would have run the rest: waiting would only add (the replay of 230v7v l2/l4: acks after 32-33 s for a
        # 192-row rest). Decided at EVERY refusal against THIS rest (230v7x5: decided once for a 609-row rest, it held for
        # the next request's 276332 rows -> 64-row passes)
        ep["no_wait"] = bool(bound is not None and alt is not None and med is not None and med >= alt)
        if ep.get("no_wait"):
            exp_txt = f"im Median ({med or 0:.0f} ms)" if exp_src == "Median" else f"erwartet ({exp_src} {med or 0:.0f} ms)"
            wait, why = False, f"die Leihe kommt {exp_txt} nicht vor den schmalen Pässen für den Rest ({alt or 0:.0f} ms): kein Warten"
        elif bound is None:
            wait, why = False, f"Obergrenze für {kind} noch nicht gemessen ({len(a.wait_spans.get(span_kind(kind)) or [])} < {WAIT_MIN_SAMPLES} Spannen)"
        elif el_ms >= bound:
            wait, why = False, f"gemessene Obergrenze {bound:.0f} ms überschritten ({el_ms:.0f} ms seit der ersten Ablehnung)"
        elif not decode_live and not progresses_without_rounds(kind):
            wait, why = False, f"{kind} kommt ohne Runde nicht voran und kein Decode läuft"
        else:
            src = "schmale Pässe für den Rest" if (alt is not None and bound == alt) else bsrc
            wait, why = True, (f"{REFUSAL_WAIT.get(kind, kind)}: {el_ms:.0f} von {bound:.0f} ms ({src}), "
                               + ("Decode läuft weiter" if decode_live else "kommt per Ereignis ohne Runde"))
        if not wait and phys_short and (decode_live or progresses_without_rounds(kind)):
            # formhp-roomoom-1110 (7xc4d d15fc67a6): the wait ended (bound / narrow passes cheaper) but the NARROW pass does not fit the card (64 rows, need 585 MiB,
            # avail 0 MiB, driver-free 27 MiB): running it is the OOM (the forward's cudaMalloc, the scheduler dead). The physical limit is the one hard line of the
            # pass is held -- bounded by FLLIPER_FORMHP_VRAMHAUS_PHYS_HOLD_MS from the episode's first refusal, never for good -- and decides again at the next event (the lend's
            # landing rings, a decode round frees cache). Past the bound the pass runs as before.
            pb = phys_hold_ms()
            if pb > 0.0 and el_ms < pb:
                wait, bound = True, max(float(bound or 0.0), pb)
                why = f"{REFUSAL_WAIT.get(kind, kind)}: der schmale Pass passt nicht auf die Karte ({phys_short}); gehalten {el_ms:.0f} von {pb:.0f} ms (physische Grenze, nie darunter)"
                a._count("wait_phys")
            else:
                a._count("wait_phys_expired")
                why = f"{why}; der schmale Pass passt nicht ({phys_short}), die Haltegrenze {pb:.0f} ms ist um ({el_ms:.0f} ms): er läuft"
        if wait:
            ep["waited"] += 1
            ep["hold_until"] = float(ep["t0"]) + float(bound or 0.0) / 1e3   # = the scheduler's HAUS_HOLD deadline (formhp_scheduler_hooks); not a gap
            a._count("wait_held")
            if not decode_live and str(kind) in ACK_HOLD_KINDS:
                ack_hold_ring(kind)   # formhp-ackhold-1126 (241, A): the event this hold waits for is asked for, not hoped for
        else:
            a._count("wait_narrow")
        said = (wait, why.split(":")[0])
        if ep.get("said") != said:
            ep["said"] = said
            a._line("room_refused", f"kind={kind} decode_live={int(bool(decode_live))} n={ep['n']}", a._snap.table(),
                       a._snap.table(), a._snap.free_mib, "Pass wartet" if wait else "schmaler Pass", why)
        return wait, float(bound or 0.0), why

    @staticmethod
    def _victim_cpu_moves(moves: int, targets: Any) -> int:
        """formhp-vramboss-s4d-1109 D3: of ``moves`` victims going out over ``targets`` (the order of ``_victim_cost``), how many land on the CPU -- the only ones that
        come home (a V100 victim computes on its GPU and stays)."""
        left, cpu = int(moves), 0
        for dest, places in list(targets or ()):
            take = left if int(dest) == -1 else min(left, int(places))
            if take <= 0:
                continue
            if int(dest) == -1:
                cpu += take
            left -= take
            if left <= 0:
                break
        return cpu + max(0, left)   # what no target takes goes to the CPU as the rest

    def peer_room_sent(self, card: int, job: int) -> None:
        """Event: the ROWS LEND (OP_LEND_ROOM) of the room on peer ``card`` went out (the cascade's commit of the victims' job, or an empty tail)."""
        b = self.brief()
        self._count("peer_room_lend_sent")
        self._boss_line("peer_room_lend", f"card={int(card)} job={int(job)}", b, b, "gesendet", "Schwanz leer (Opfer weg), ROWS LEND_ROOM an den Peer; ACK beim nächsten Plan-Rand")

    def peer_room_rebook(self, card: int, kept: Mapping[int, int], mib: float) -> None:
        """Event: the RETURN of the room on ``card`` was refused (the pool still holds tensors): the room stays lent, the book entry is back so the next episode end
        asks again (nothing waits)."""
        card = int(card)
        self._peer_room[card] = {"kept": dict(kept or {}), "mib": float(mib), "job": -1, "state": "lent"}
        b = self.brief()
        self._count("peer_room_return_nacks")
        self._boss_line("peer_room_return", f"card={card} mib={float(mib):.0f}", b, b, "NACK (Pool lebt, nächstes Ereignis)", "der Peer gibt nur bei leerem Pool zurück")

    def note_driver(self, card: int, key: str, n: int = 1) -> None:
        """A6 (review s4d): the cascade driver's own peer-room counters (failed, stale, job_dropped, lend_deferred, aborted, tail_plan_us ...) as ``pr_<key>`` on the FE line."""
        self._count("pr_" + str(key), int(n))

    def note_ack_ms(self, card: int, kind: str, ms: float) -> None:
        """A5 (review s4d): send -> ack latency of a peer room's LEND / RETURN record (read at the plan boundary), ``lend_ack_ms`` / ``return_ack_ms`` (median of the last 32)."""
        d = self._ack_ms.setdefault(str(kind), [])
        d.append(float(ms))
        del d[: max(0, len(d) - 32)]

    def peer_rooms_idle(self, prefill_waits: bool) -> bool:
        """P2c (review s4d): the scheduler's tick with NO 5090 room (``transient == 0``): no prefill waits and a peer room still stands / is on its way -> the episode is over, every
        peer room goes back (or aborts: ``peer_room_executor``). An event of the existing hook, no clock. -> a room was asked to go."""
        if prefill_waits or not self._peer_room or not tick_on():
            return False
        self._ep_open = False
        before = self.brief()
        gave = {}
        for c in sorted(self._peer_room):
            if release_room_card(c):
                continue   # v100lend-host-1110: a V100's room belongs to the PF2b episode (its END -> ``episode_end``), never to the 5090's tick
            m = self.peer_room_return(c, "kein Prefill wartet, kein 5090-Raum (Peer-Raum endet mit der Episode)")
            if m > 0.0:
                gave[int(c)] = m
        if gave:
            self._count("episode_end_cross")
            self._boss_line("episode_end", f"karten={sorted(gave)} (nur Peer-Raum)", before, self.brief(), "zurück " + ", ".join(f"k{c} {m:.0f} MiB" for c, m in sorted(gave.items())), "Episode ohne 5090-Raum")
        return True

    def note_peer_out(self, card: int, moves: int, to_cpu: int, cpu_with_free_partner: int) -> None:
        """Event: a peer room's victims job committed (``card`` = the 3080 whose tail it emptied): the victims on the CPU while a partner card still had a free home
        (``cpu_victims_with_free_partner``, the rule 08.11.: target 0) -- counted, said, FEATURE-EFFECT."""
        b = self.brief()
        bad = int(cpu_with_free_partner)   # A1: counted by the driver PER victim layer
        self._count("peer_out_jobs")
        self._count("peer_out_moves", int(moves))
        self._count("peer_cpu_victims", int(to_cpu))
        self._count("peer_cpu_victims_with_free_partner", bad)
        self._boss_line("peer_out", f"card={int(card)} moves={int(moves)} v100={int(moves) - int(to_cpu)} cpu={int(to_cpu)}", b, b,
                        f"cpu_victims_with_free_partner={bad} (Soll 0)",
                        "CPU nur, wenn auf keiner Partnerkarte Platz ist (je Opfer-Schicht geprüft)")

    def note_peer_back(self, card: int, moves: int, job_ms: float) -> None:
        """Event: the way home of a peer room's CPU victims was committed (CPU -> the 3080 ``card``): the counters (FEATURE-EFFECT vram-boss) and the line."""
        b = self.brief()
        self._count("peer_back_jobs")
        self._count("peer_back_moves", int(moves))
        self._boss_line("peer_back", f"card={int(card)} moves={int(moves)}", b, b, f"zurück {int(moves)} Experten von der CPU in {float(job_ms):.0f} ms",
                        "V100-Opfer bleiben (GPU-Rechnung)")

    # -- S4: where the prefill room comes from (a pass must fit on EVERY card) -----------------------------------------------------
    # -- S4c: the measured pass line and the cold rounds of an episode -----------------------------------------------------------------
    def pass_line(self) -> Optional[Tuple[float, float]]:
        """``(F, p)`` of ``pass_ms(w) = F + p x w``: the least-squares line of the host account's last PASS_KEEP prefill passes (FORMHP-PFPAUSE, ``note_prefill_pass``),
        the same fit as the relocation cost (``fit_move_cost``). None = not measured: fewer than RELOC_FIT_MIN_JOBS passes, no spread in the widths, or no
        positive fixed part (then a wider pass gains nothing measurable)."""
        a = _CARDS.get(0)
        if a is None:
            return None
        pts = [(float(p[1]), float(p[2])) for p in list(a._passes)[-PASS_KEEP:] if float(p[1]) > 0 and float(p[2]) > 0]
        if len(pts) < RELOC_FIT_MIN_JOBS or max(w for w, _ in pts) - min(w for w, _ in pts) < 1.0:
            return None
        fx, per = fit_move_cost(pts)
        if fx <= 0.0:
            return None
        return fx, per

    def note_episode_rounds(self, rounds_total: int, same_episode: bool) -> None:
        """Event: a pass starts (``ChunkFit.room``). ``rounds_total`` = every decode round DSTEP saw so far; the difference between two pass starts of ONE
        episode is D, the decode rounds per prefill pass (the cold term of a peer room's price). Bounded (16). O(1)."""
        t = int(rounds_total)
        if same_episode and self._ep_rounds_last is not None and t >= self._ep_rounds_last:
            self._ep_rounds.append(t - self._ep_rounds_last)
            del self._ep_rounds[: max(0, len(self._ep_rounds) - 16)]
        self._ep_rounds_last = t

    def _cold_ms(self, passes: int) -> Tuple[float, str]:
        """The decode's extra ms over ``passes`` prefill passes while a room is lent: (eff round beside a lent room - eff round without) x D x passes. Not
        measured (an EFF-GUARD side or D missing): 0, named."""
        if not self._eff_lent or not self._eff_free or not self._ep_rounds:
            return 0.0, "kalt ungemessen (0)"
        ml, mf = sorted(self._eff_lent)[len(self._eff_lent) // 2], sorted(self._eff_free)[len(self._eff_free) // 2]
        d = sorted(self._ep_rounds)[len(self._ep_rounds) // 2]
        k = max(0.0, float(ml) - float(mf)) * float(d) * float(passes)
        return k, f"kalt {k:.0f} ms ({ml:.1f}-{mf:.1f} ms x D{d} x {passes} Pässe)"

    def _back_ratio(self) -> float:
        """The measured re-lend factor: back price / out price over the cards measured on both sides at 64 moves (``dir_cost``), median (1.0 = not measured:
        back = out)."""
        rs = []
        for c in sorted({c for (c, d) in self._dest_dir_jobs if d == "out"}):
            o, b = self.dir_cost(c, "out", 64.0), self.dir_cost(c, "back", 64.0)
            if o and b:
                rs.append(b / o)
        return sorted(rs)[len(rs) // 2] if rs else 1.0

    def _victim_cost(self, moves: int, targets: Any) -> Optional[Tuple[float, str]]:
        """The measured ms of ``moves`` victims moving out to ``targets`` ([(card, free places)] in the order of ``target_order``; card -1 = the CPU, unlimited,
        the rest only): each destination's own job cost line (``dest_cost``). None = a destination on the way is not measured, or no place."""
        left, out, parts = int(moves), 0.0, []
        # review-vramboss-s4-1109 B5: the CPU only as the rest, LAST -- whatever order the caller's list has (a CPU entry first took every move)
        for dest, places in sorted(list(targets or ()), key=lambda t: int(t[0]) == -1):
            take = left if int(dest) == -1 else min(left, int(places))
            if take <= 0:
                continue
            cost = self.dest_cost(int(dest), take)
            if cost is None:
                return None
            out += cost
            left -= take
            parts.append(f"{take} Züge nach {'CPU' if int(dest) == -1 else 'k%d' % int(dest)} {cost:.0f} ms")
            if left <= 0:
                break
        if left > 0:
            return None
        return out, ", ".join(parts)

    # -- S4: where the prefill room comes from (a pass must fit on EVERY card) -----------------------------------------------------
    def plan_width(self, target: int, rest: int, host_fit: int, page: int, widths: Mapping[int, Mapping[str, float]],
                   need_mib: Optional[Callable[[int], float]] = None, rooms: Optional[Mapping[int, Mapping[str, Any]]] = None,
                   host_targets: Any = None, held: int = 0) -> WidthPlan:
        """Event: a pass starts (``ChunkFit.room``, household path, before the host's ask). ``widths`` = what each peer card carries
        (``formhp_peer_vram.widths``). A pass must fit on EVERY card:
          * S4a, no price: the host card never lends for more than ``w_peer`` = the narrowest peer's width -- ``decide`` cuts the pass to it anyway
            (230bl: 212 peer cuts), so a lend for the wider target moves victims and runs the decode cold for nothing;
          * S4c, only with ``rooms`` (the peer-room mechanism of S4d is there) and only from MEASURED prices: a wider width ``w`` needs a ROOM on the peer
            that binds (``lack_c(w)`` MiB, <= its ceiling, the card lendable); it is chosen when the pass gain ``(ceil(R/w_peer) - ceil(R/w)) x F`` beats
            the room's price (victims out + back + cold decode) and the host's extra price; the best positive score wins, the narrower width on a tie.
            Anything unmeasured (pass line, a destination's cost line) -> no peer room, named in the line.
        ``need_mib(rows)`` (optional) = the host's measured need (the MiB the cut did not lend; the host's extra lack of a wider width). ``rooms[card]`` =
        ``{"lend_ok", "ceiling_mib", "targets": [(card, free places)...]}``; ``host_targets`` the same for the 5090's victims.
        N1 (S4a-Nachtrag, floor): ``w_eff = min(target, max(w_peer now, the episode's widest peer width, the width the held room carries))`` -- a peer dip
        inside an episode (the peer trims, a hard-line fall-back, one short pass) never shrinks the 5090 room, so the next pass does not have to grow it again
        (the chain of lend / move victims / cold decode the S4a cut would cause). ``held`` = the room held now (> 0; 0 = no episode room: the floor of an old
        episode is dropped); ``host_fit`` = the width the held room carries (``rows_fit`` of ``ChunkFit.room``). The floor ends with the episode
        (``pass_end`` without stand, ``episode_end``). Counters ``width_floor_lifts`` / ``width_regrow_in_episode``.
        The answer is arithmetic over the arguments; only the books (counters, the line) need the lock, taken non-blocking -- a busy lock answers without
        booking. Never raises."""
        target = int(target)
        self._ep_open = True   # a pass starts: the prefill episode is open
        try:
            peers = {int(c): float((v or {}).get("w", 0.0)) for c, v in dict(widths or {}).items()}
            peers = {c: w for c, w in peers.items() if w > 0.0}
            if not peers:
                return WidthPlan(target, {}, {}, 0.0, None, "kein Peer-Breitenwert (Board fehlt oder nichts veröffentlicht)")
            bind, w_peer = min(peers.items(), key=lambda kv: (kv[1], kv[0]))
            # N1: the episode's widest peer width (a plain int, written at the scheduler's events only; no room held = no episode: the old floor is dropped)
            held_now = float(held) > 0.0
            ep_max = max(int(self._ep_peer_w) if held_now else 0, int(w_peer))
            self._ep_peer_w = ep_max
            w_held = int(host_fit) if held_now else 0
            if int(w_peer) >= target:
                return WidthPlan(target, {}, {}, 0.0, None, f"jeder Peer trägt die Zielbreite (engster Peer {bind}: {int(w_peer)})")
            pg = max(1, int(page))
            w0 = max(pg, int(w_peer))
            plan = None
            why_room = "Peer-Raum nicht bewertet: Mechanismus S4d fehlt (keine Peer-Raum-Angaben)" if rooms is None else ""
            if rooms is not None and not peer_room_on():
                why_room = "Peer-Raum aus (Schalter)"
            elif rooms is not None:
                plan, why_room = self._peer_room_verdict(target, int(rest), w0, pg, bind, dict(widths), dict(rooms), need_mib, host_targets)
            if plan is None:
                plan = WidthPlan(w0, {}, {}, 0.0, bind, f"peer {bind} binds at {w0}, the host card lends for {w0} only, not for {target} (S4a)" + ("; " + why_room if why_room else ""))
            w_eff = min(target, max(int(w_peer), ep_max, w_held))
            lifted = w_eff > plan.w
            if lifted:   # N1: the floor lifts the width over the peer's width now (and over a narrower S4c verdict)
                fl = f"floor: the episode's widest {ep_max} (held {w_held})"
                plan = replace(plan, w=int(w_eff), why=(f"peer {bind} binds at {int(w_peer)} now, the host card lends for {w_eff}, not for {target} (S4a); {fl}" if not plan.room_mib
                                                         else plan.why + "; " + fl))
            saved = 0.0
            if need_mib is not None:
                try:
                    saved = max(0.0, float(need_mib(target)) - float(need_mib(plan.w)))
                except Exception:  # noqa: BLE001 -- an instrument
                    saved = 0.0
            if not self.lock.acquire(blocking=False):
                return plan
            try:
                self._count("plan_width")
                if lifted:
                    self._count("width_floor_lifts")
                if held_now and plan.w > int(host_fit):   # the held room must GROW for this pass although the episode already held a room (after-effect (a)-(c) of N1)
                    self._count("width_regrow_in_episode")
                if plan.w < target:
                    self._count("width_host_capped")
                    self._count("width_lend_saved_mib", int(round(saved)))   # B7: a SUM of MiB over passes (MiB x passes, a trend figure); the per-pass figure is on the ev=plan_width line ("host-seitig gespart")
                if plan.room_mib:
                    self._count("plan_width_gain_ms", int(round(plan.gain_ms)))
                    self._count("plan_width_price_ms", int(round(sum(plan.price_ms.values()))))
                key = (plan.w, plan.binding, bool(lifted))   # N1: a pass the floor lifted says so even at the same width
                same = self._last_width == key
                self._last_width = key
                if same:
                    self._count("plan_width_same")
            finally:
                self.lock.release()
            if not same:
                b = self.brief()
                pf = "{" + ",".join(f"{c}:{int(x)}" for c, x in sorted(peers.items())) + "}"
                rm = "{" + ",".join(f"{c}:{m:.0f}" for c, m in sorted(plan.room_mib.items())) + "}"
                pr = "{" + ",".join(f"{c}:{m:.0f}" for c, m in sorted(plan.price_ms.items())) + "}"
                self._boss_line("plan_width", f"rest={int(rest)} target={target} host_fit={int(host_fit)} peer_fit={pf}", b, b,
                                f"breite {plan.w} raum={rm} gewinn={plan.gain_ms:.0f} ms preis={pr} (host-seitig gespart {saved:.0f} MiB)", plan.why)
            return plan
        except Exception as exc:  # noqa: BLE001 -- the target as before, named
            logger.warning("%s plan_width failed: %s: %s (the host prices the target)", BOSS_MARK, type(exc).__name__, exc)
            return WidthPlan(target, {}, {}, 0.0, None, f"plan_width failed: {type(exc).__name__}")

    def _peer_room_verdict(self, target: int, rest: int, w0: int, pg: int, bind: int, widths: Dict[int, Mapping[str, float]],
                           rooms: Dict[int, Mapping[str, Any]], need_mib: Optional[Callable[[int], float]], host_targets: Any):
        """S4c: the candidates ``{w0} + {w0 x 2^k <= target} + {target}`` (<= 6) scored by measured numbers; -> (WidthPlan | None, reason text). None = stay at w0."""
        line = self.pass_line()
        # formhp-a3width-1110 (b-1), a COLD start (no measured pass line yet) is no reason to bind the host to the narrowest peer for the whole prefill
        # (A3 boot 154037: "Peer-Raum nicht bewertet: Pass-Gerade ungemessen" -> 64 rows -> no wide pass ever -> no pass line ever: the cold-start trap). Cold: the candidates are scored
        # by the passes they save (the geometry: MiB per row on the peer's price line decides which widths are feasible), unmeasured prices count 0 and are named; the first lend measures.
        cold = line is None
        fx = float(line[0]) if line is not None else 0.0
        a0 = _CARDS.get(0)
        move_mib = float(getattr(getattr(a0, "snapshot", None), "move_mib", 0.0) or 0.0) or max((float((rooms.get(c) or {}).get("move_mib", 0.0)) for c in rooms), default=0.0)
        if move_mib <= 0.0:
            return None, "Peer-Raum nicht bewertet: Zuggröße ungemessen"
        cands, w = [w0], w0 * 2
        while w < target and len(cands) < 5:
            cands.append(w)
            w *= 2
        cands.append(target)
        ratio = self._back_ratio()
        free0 = 0.0
        if a0 is not None:
            free0 = max(0.0, float(a0.snapshot.free_above_plan())) + float(a0.snapshot.pool_free_mib)

        def host_lack(x: int) -> float:
            return max(0.0, float(need_mib(x)) - free0) if need_mib is not None else 0.0
        best = None
        notes = []
        kn_notes: set = set()   # B6: what the cold term was (measured ms / "kalt ungemessen (0)") -- named in the line, never silently 0
        n_w0 = -(-int(rest) // int(w0))
        for x in cands[1:]:
            room, price, ok, why = {}, {}, True, ""
            for c, v in widths.items():
                c = int(c)
                if float(v.get("w", 0.0)) >= x:
                    continue
                knee = float(v.get("knee", 0.0))
                need = float(v.get("a", 0.0)) + float(v.get("stage", 0.0)) + float(v.get("b", 0.0)) * (min(float(x), knee) if knee > 0 else float(x))
                lack = need - (float(v.get("have", 0.0)) - float(v.get("plan", 0.0)))   # ``have`` = free + trimmable + the lent pool's free MiB (formhp_peer_vram)
                if lack <= 0.0:
                    continue
                info = rooms.get(c) or {}
                if not bool(info.get("lend_ok", False)) and str(info.get("lend_why", "")) != "busy":
                    ok, why = False, f"Peer {c} nicht leihbar"
                    break
                # formhp-a3width-1110 (b-2): "busy" = a peer-room request of this very mechanism is in flight (``_peer_room_req``) -- the card BECOMES lendable when it lands; the width is not
                # bound to it (a refused LEND / the switch off stay a real limit: ``lend_why`` refused / off). Named in the verdict below.
                if not bool(info.get("lend_ok", False)):
                    kn_notes.add(f"Peer {c} beschäftigt (Leihe läuft): die Opferkette macht ihn leihbar")
                if lack > float(info.get("ceiling_mib", 0.0)):
                    ok, why = False, f"Peer {c} braucht {lack:.0f} MiB, leihbar {float(info.get('ceiling_mib', 0.0)):.0f}"
                    break
                moves = int(-(-lack // move_mib))
                wk = 1.0
                tail_fn = info.get("tail_fn")
                if tail_fn is not None:
                    # formhp-vramboss-s4d-1109 D2: the tail is CHOSEN by heat (``peer_tail_plan``): the victims are the experts in it (free slots cost nothing), the cold term is
                    # weighted by how hot they are against the tier's mean (no heat known: weight 1); no tail possible (pinned / too few places) -> no room, named
                    tl = tail_fn(float(lack))
                    if tl is None:
                        ok, why = False, f"Schwanz auf Karte {c} unmöglich für {lack:.0f} MiB (gepinnte Experten / zu wenig Plätze)"
                        break
                    moves, moved_heat, mean_heat = int(tl[0]), float(tl[1]), float(tl[2])
                    wk = 0.0 if moves <= 0 else ((moved_heat / float(moves)) / mean_heat if (mean_heat > 0.0 and moved_heat > 0.0) else 1.0)
                vc = self._victim_cost(moves, info.get("targets"))
                if vc is None:
                    # (b-1) the victims' price is unmeasured -> 0, named (kn_notes below); the first job measures it. qwen-sitzraum-1223: with a measured pass line as well (23.12., run 7
                    #  on a boot that had read ten prompts) -- only a lend makes this price, refusing for its lack kept the pass narrow for good
                    vc = (0.0, "ungemessen")
                    kn_notes.add(f"{'Kaltstart: ' if cold else ''}Preis der Opfer von Karte {c} ungemessen (0)")
                kalt, _kn = self._cold_ms(-(-int(rest) // int(x)))
                kn_notes.add(_kn if wk > 0.0 or "ungemessen" in _kn else "kalt 0 ms (leerer Schwanz)")
                kalt = kalt * wk
                # formhp-vramboss-s4d-1109 D3: only the CPU victims come home (CPU -> the 3080, the measured 'peer-back' line of this card; unmeasured = the out price of those
                # moves, conservative); the V100 victims STAY on their GPU (no way home, no price) -- their cold term (kalt) goes on
                cpu_n = self._victim_cpu_moves(moves, info.get("targets"))
                back_ms = 0.0
                if cpu_n > 0 and peer_back_on():
                    bm = self.dir_cost(c, "peer-back", cpu_n)
                    back_ms = float(bm) if bm is not None else vc[0] * (float(cpu_n) / float(max(1, moves)))
                elif cpu_n > 0:
                    back_ms = 0.0   # peer-back off: the CPU victims stay until the ring / the pair rule swap them by heat (named in the switch)
                price[c] = vc[0] + back_ms + kalt
                room[c] = lack
            if not ok:
                notes.append(f"w={x}: {why}")
                continue
            if not room:
                continue          # every peer carries it: the host's S4a width already was w0 ... not reachable (w0 is the minimum); skip
            extra0 = host_lack(x) - host_lack(w0)
            if extra0 > 0.0:
                if need_mib is None or not a0 or host_targets is None:
                    notes.append(f"w={x}: Preis der 5090-Opfer ungemessen")
                    continue
                hv = self._victim_cost(int(-(-extra0 // move_mib)), host_targets)
                if hv is None:                 # as above: named, never a refusal
                    hv = (0.0, "ungemessen")
                    kn_notes.add(f"{'Kaltstart: ' if cold else ''}Preis der 5090-Opfer ungemessen (0)")
                price[0] = hv[0] * (1.0 + ratio)
            gain = (n_w0 - (-(-int(rest) // int(x)))) * fx
            score = gain - sum(price.values())
            if cold:
                score = float(n_w0 - (-(-int(rest) // int(x)))) - 1e-6 * sum(price.values())   # (b-1) passes saved; the (unmeasured) prices only break ties
            if score > 0.0 and (best is None or score > best[0]):
                best = (score, x, room, price, gain)
        if best is None:
            return None, "Peer-Raum lohnt nicht" + ("" if not notes else " (" + "; ".join(notes) + ")") + f": Pass-Gerade F {fx:.0f} ms"
        score, x, room, price, gain = best
        if cold:
            return WidthPlan(int(x), dict(room), dict(price), 0.0, bind,
                             f"Peer-Raum {', '.join('k%d %.0f MiB' % (c, m) for c, m in sorted(room.items()))} (Kaltstart: Pass-Gerade ungemessen, nach Geometrie "
                             f"{n_w0 - (-(-int(rest) // int(x)))} Pässe gespart; {'; '.join(sorted(kn_notes)) or 'Preise ungemessen (0)'}) bei Breite {x} statt {w0} (S4c)"), "Kaltstart"
        why = (f"Peer-Raum {', '.join('k%d %.0f MiB' % (c, m) for c, m in sorted(room.items()))} lohnt: Gewinn {gain:.0f} ms ({n_w0 - (-(-int(rest) // int(x)))} Pässe x "
               f"F {fx:.0f} ms) gegen Preis {sum(price.values()):.0f} ms (Opfer raus+zurück; {'; '.join(sorted(kn_notes)) or 'kalt ungemessen (0)'}) bei Breite {x} statt {w0} (S4c)")
        return WidthPlan(int(x), dict(room), dict(price), float(gain), bind, why), why

    # -- S4b: the 5090's episode rule (moved 1:1 from ``handback_tick``) ------------------------------------------------------------------
    def tick(self, a: "Haushalt", f: TickFacts) -> Return:
        """Event: the scheduler's round tick with a standing room. Rule, 1:1 with the hook's old formula:
          * the episode is open while a prefill waits, the episode switch is on and the decode's KV was not blocked by the room;
          * a decode batch built now -> ``decode_break``; else ``pass_end`` (stands only for an admitted next pass or an open episode);
          * (S4b new) when this ends the 5090's episode (the room goes back, nothing stands), the peer rooms of the running episode go back in the
            SAME decision, one ``ev=episode_end`` line with every card before / after (no reservation outside the prefill)."""
        episode_open = bool(f.prefill_waits) and episode_on() and not f.kv_blocked
        if episode_open and decode_return_on() and (f.chain_decoded or f.decode_batch):
            # formhp-7xb5-1109 F5: a decode round ran in the chain (or is built now) -- the episode does not stand across it; the room goes back unbraked
            a._count("episode_decode_end")
            episode_open = False
        self._ep_open = episode_open
        if f.kv_blocked and f.prefill_waits:
            a._count("episode_kv_break")
        cross = tick_on() and bool(self._peer_room)
        before = self.brief() if cross else ""
        if f.decode_batch:
            r = a.decode_break(room_mib=f.room_mib, episode_open=episode_open)
        else:
            r = a.pass_end(bool(f.next_admitted), event=int(f.event), why=f.why, room_mib=f.room_mib, episode_open=episode_open)
        # the episode is over when the 5090 gave its room back, OR when no episode is open at all (formhp-vramboss-s4d-1109 D1: a peer room that landed AFTER the 5090's own return
        # has no 5090 give to ride on -- it goes back at this tick, else it would stay lent until the next episode ends)
        if cross and not r.stand and (float(r.give_mib) > 0.0 or not episode_open):
            gave = {int(a.snapshot.card): float(r.give_mib)} if float(r.give_mib) > 0.0 else {}
            for c in sorted(self._peer_room):
                if release_room_card(c):
                    continue   # v100lend-host-1110: ends with the PF2b episode, not with the 5090's room
                m = self.peer_room_return(c, f"Episode der 5090 endet ({r.reason})")
                if m > 0.0:
                    gave[int(c)] = m
            if gave:   # (a tick that returned nothing - the peer room is not lent yet - says no line: it asks again at the next event)
                self._count("episode_end_cross")   # B9: its own key -- ``episode_end`` is the PF2b / global return (``episode_end()``)
                self._count("episode_end_cards", len(gave))
                self._boss_line("episode_end", f"karten={sorted(gave)} (5090-Episode + Peer-Raum)", before, self.brief(),
                                "zurück " + ", ".join(f"k{c} {m:.0f} MiB" for c, m in sorted(gave.items())), r.reason)
        return r

    def peer_room_lend(self, card: int, kept: Mapping[int, int], mib: float, why: str = "") -> bool:
        """Event: the width decision chose a room of ``mib`` MiB on peer ``card`` (S4c) and the mechanism (S4d: ``peer_room_starter`` -- empties the tail by a cascade
        job, then sends the ROWS LEND) is asked to begin. The book entry is ``out`` until ``peer_room_landed``. -> True = started (or already standing).
        Without a starter (the mechanism is not wired) or when it refuses: nothing is booked, the line says why (the pass runs at the peer's width)."""
        card = int(card)
        if card in self._peer_room:
            return True
        starter = self.peer_room_starter
        b = self.brief()
        if starter is None:
            self._boss_line("peer_room_lend", f"card={card} mib={float(mib):.0f}", b, b, "nicht gestartet", "Mechanismus S4d fehlt (kein Starter) -- der Pass läuft mit der Peer-Breite")
            return False
        ref = self._peer_room_refused.get(card)
        if ref is not None and float(mib) >= 0.75 * ref[1] and time.monotonic() - ref[0] < PEER_ROOM_AGAIN_S:
            self._count("peer_room_backoff")          # (qwen-uebertrag-1223) this card has just said no to a room of this size: asking costs a tail plan on the scheduler thread, the answer is the same
            return False
        reason = None
        try:
            reason = starter(card, dict(kept or {}), float(mib))
        except Exception as exc:  # noqa: BLE001 -- named; the pass runs at the peer's width
            reason = f"{type(exc).__name__}: {exc}"
        if reason:
            self._count("peer_room_nacks")
            self._peer_room_refused[card] = (time.monotonic(), float(mib))
            self._boss_line("peer_room_lend", f"card={card} mib={float(mib):.0f}", b, b, "nicht gestartet", str(reason))
            return False
        self._peer_room[card] = {"kept": dict(kept or {}), "mib": float(mib), "job": -1, "state": "out"}
        self._boss_line("peer_room_lend", f"card={card} kept_layers={len(kept or {})} mib={float(mib):.0f}", b, self.brief(), "gesendet",
                        why or "Opfer ziehen um, dann ROWS LEND (OP_LEND_ROOM)")
        return True

    def force_peer_room(self, rest: int) -> bool:
        """TEST ONLY (``FLLIPER_FORMHP_VRAMBOSS_PEER_ROOM_FORCE_MIB`` > 0, default 0 = never): at the FIRST pass start of a prefill with a rest >= 8192 rows, a peer room of
        that many MiB on card 1 is started whatever the cost verdict says (the same mechanism: starter -> cascade 'peer-out' job -> ROWS LEND_ROOM). Once per boot. -> started."""
        try:
            from flliper.srt.environ import envs

            mib = float(envs.FLLIPER_FORMHP_VRAMBOSS_PEER_ROOM_FORCE_MIB.get())
        except Exception:  # noqa: BLE001
            mib = float(os.environ.get("FLLIPER_FORMHP_VRAMBOSS_PEER_ROOM_FORCE_MIB", "0") or 0)
        if mib <= 0.0 or self._force_room_done or int(rest) < 8192:
            return False
        self._force_room_done = True
        self._count("peer_room_forced")
        return self.peer_room_lend(1, {}, mib, f"FORCE_MIB={mib:.0f} (Test): das Kostenurteil ist umgangen, der Weg ist derselbe")

    def peer_room_landed(self, card: int, ok: bool, why: str = "") -> None:
        """Event: the peer's ACK / NACK of the ROWS LEND (host: the mechanism's poll). ACK -> the entry is ``lent`` (the peer publishes the pool on the board at its next
        round start); NACK -> the entry goes, the card is not lendable any more (``HOST_NOT_LENDABLE`` is set by the lender)."""
        card = int(card)
        e = self._peer_room.get(card)
        if e is None:
            return
        b = self.brief()
        if ok:
            e["state"] = "lent"
            self._count("peer_room_lends")
            self._count("peer_room_mib", int(round(float(e.get("mib", 0.0)))))
            self._boss_line("peer_room_landed", f"card={card} mib={float(e.get('mib', 0.0)):.0f}", b, b, "geliehen", why or "ACK des Peers")
            if not self._ep_open and tick_on() and not release_room_card(card):
                # P2a (review s4d): the episode ended before the ACK -- no tick will come for a room the 5090 does not hold: it goes straight back (no reservation outside the prefill)
                self.peer_room_return(card, "Episode vor dem ACK beendet")
        else:
            self._peer_room.pop(card, None)
            self._count("peer_room_nacks")
            self._peer_room_refused[card] = (time.monotonic(), float(e.get("mib", 0.0)))
            self._boss_line("peer_room_landed", f"card={card} mib={float(e.get('mib', 0.0)):.0f}", b, b, "NACK", why or "der Peer hat das ROWS LEND abgelehnt")

    def peer_room_return(self, card: int, why: str) -> float:
        """Event: a peer card's room goes back (the episode ended). The book entry goes to ``back``; the executor (S4d: OP_RETURN + the cascade's back plan)
        runs it. -> the MiB the entry held (0 = no room on this card). No executor: the book only (named in the line)."""
        e = self._peer_room.get(int(card))
        if not e:
            return 0.0
        mib = float(e.get("mib", 0.0))
        ok = True
        if self.peer_room_executor is not None:
            try:
                ok = bool(self.peer_room_executor(int(card), str(why)))
            except Exception as exc:  # noqa: BLE001 -- named, the entry stays lent for the next event
                ok = False
                logger.warning("%s peer_room_return card=%d failed: %s: %s", BOSS_MARK, int(card), type(exc).__name__, exc)
        if ok:
            e["state"] = "back"
            self._peer_room.pop(int(card), None)
        else:
            self._count("peer_room_return_wait")
            if e.get("wait_said"):
                return 0.0   # asked again at every tick while the room is not lent yet: said once per room, counted
            e["wait_said"] = True
        b = self.brief()
        self._boss_line("peer_room_return", f"card={int(card)} mib={mib:.0f}", b, b,
                        "zurück" if ok else "NACK (Raum noch nicht geliehen oder Pool lebt, nächstes Ereignis)", why)
        return mib if ok else 0.0

    # -- S2: global decisions -- relocation targets by measured price, the PF2b stages of every card in one booking ----------------
    def _boss_line(self, ev: str, what: str, before: str, after: str, decision: str, reason: str) -> str:
        """One line per global event: every card's frei / Raum before and after (``karten_vorher`` / ``karten_nachher``)."""
        return _LOG.emit(f"{BOSS_MARK} ev={ev} {what} karten_vorher={before} karten_nachher={after} entscheidung={decision} grund={reason}")

    def note_dests(self, dests: Mapping[str, int], job_ms: float, room: str = "") -> int:
        """Swap commit (S2 measurement): the job's moves per destination (FORMHP-SWAP-DIR keys of the moves leaving the host: ``cpu``, ``peerN``, a V100
        tier code; of a room 'back' job the SOURCES of the moves coming home, R9) -> per card (moves, job ms) for the measured price per target.
        R7: only a job with ONE card prices it; a job with several cards (or a key no card is known for) is MIXED -- its parts are kept apart as an upper bound
        (``dest_cost_upper``), never in a price line. A room 'back' job feeds the 'back' side only, not the out price. Bounded (RELOC_FIT_KEEP per card).
        -> cards recorded."""
        if float(job_ms) <= 0:
            return 0
        parts: Dict[int, int] = {}
        unknown = 0
        for k, v in (dests or {}).items():
            m = int(v)
            if m <= 0:
                continue
            c = card_of_dest(str(k))
            if c is None:
                unknown += m
            else:
                parts[c] = parts.get(c, 0) + m
        if not parts:
            return 0
        room_s = str(room or "")
        pure = len(parts) == 1 and unknown == 0
        # formhp-vramboss-s4d-1109 D1/D3: a peer room's jobs: 'peer-out' (3080 tail -> V100 / CPU) counts in the 'out' direction of the destination card, 'peer-back' (CPU -> the 3080,
        # keyed by the RECEIVING 3080's card: the source is always the CPU) is its own side -- the price of the CPU victims' way home, never an out price
        dir_s = {"out": "out", "back": "back", "peer-out": "out", "peer-back": "peer-back"}.get(room_s)
        for c, m in parts.items():
            if pure:
                if room_s not in ("back", "peer-back"):
                    js = self._dest_jobs.setdefault(c, [])
                    js.append((m, float(job_ms)))
                    del js[: max(0, len(js) - RELOC_FIT_KEEP)]
                if dir_s:
                    d = self._dest_dir_jobs.setdefault((c, dir_s), [])
                    d.append((m, float(job_ms)))
                    del d[: max(0, len(d) - RELEND_KEEP)]
            else:
                mx = self._dest_mixed.setdefault(c, [])
                mx.append((m, float(job_ms)))
                del mx[: max(0, len(mx) - RELOC_FIT_KEEP)]
        self._count("reloc_dest")
        self._count("reloc_dest_pure" if pure else "reloc_dest_mixed", len(parts))
        return len(parts)

    def dest_cost(self, card: int, moves: float) -> Optional[float]:
        """The measured ms ``moves`` victims cost on destination ``card`` (its own job cost line from jobs with ONE destination, at least RELOC_FIT_MIN_JOBS
        jobs), None = not measured (a card seen only in mixed jobs stays unmeasured, R7)."""
        js = self._dest_jobs.get(int(card)) or []
        if len(js) < RELOC_FIT_MIN_JOBS:
            return None
        fx, per = fit_move_cost(js)
        if fx <= 0 and per <= 0:
            return None
        return fx + float(moves) * per

    def dest_cost_upper(self, card: int, moves: float) -> Optional[float]:
        """R7: an UPPER bound of ``moves`` victims on ``card`` from the mixed jobs it took part in (their whole ms per move of this card's part, median) --
        named in the order line, never a price. None = no mixed job."""
        mx = [t / m for m, t in (self._dest_mixed.get(int(card)) or []) if m > 0]
        return None if not mx else sorted(mx)[len(mx) // 2] * float(moves)

    def dir_cost(self, card: int, direction: str, moves: float) -> Optional[float]:
        """R9: the measured ms ``moves`` victims cost going ``direction`` ('out' / 'back') on ``card`` (jobs with ONE card on that side, at least
        RELOC_FIT_MIN_JOBS), None = not measured."""
        js = self._dest_dir_jobs.get((int(card), str(direction))) or []
        if len(js) < RELOC_FIT_MIN_JOBS:
            return None
        fx, per = fit_move_cost(js)
        if fx <= 0 and per <= 0:
            return None
        return fx + float(moves) * per

    def relend_from_targets(self, room_moves: Optional[int] = None) -> Optional[Tuple[float, str]]:
        """R9 / S3: the bound of an episode's standing room = the measured return + re-lend price of the cards the last lend's victims went to: per card
        its 'out' price for its moves and its 'back' price for the same moves (``dir_cost``). None while any card is not measured on both sides (or no lend
        was seen) -- the account's median back + median out job holds then (``Haushalt.relend_ms``).
        review-vramboss-s4-1109 B4: ``room_moves`` (the moves the standing room carries) spreads the WHOLE room over the cards in the last lend's proportion
        (a return gives back the room, not the last top-up); the links run side by side (review-vramboss-1109 R7: the wall is the maximum, not the sum), so
        each direction costs its slowest card: max back + max out."""
        tg = {int(c): int(m) for c, m in dict(self.last_targets).items() if int(m) > 0}
        if not tg:
            return None
        n = sum(tg.values())
        scale = (float(room_moves) / float(n)) if (room_moves is not None and int(room_moves) > 0 and n > 0) else 1.0
        back, out, parts = 0.0, 0.0, []
        for c, m0 in sorted(tg.items()):
            m = max(1, int(round(m0 * scale)))
            o, b = self.dir_cost(c, "out", m), self.dir_cost(c, "back", m)
            if o is None or b is None:
                return None
            out, back = max(out, o), max(back, b)
            parts.append(f"{'CPU' if c < 0 else 'k%d' % c}: {m} Züge raus {o:.0f} + zurück {b:.0f} ms")
        what = f"Raum {int(room_moves)} Züge" if scale != 1.0 else "letzte Leihe"
        return back + out, f"gemessene Zielkarten-Preise, {what}, je Richtung die langsamste Karte (" + "; ".join(parts) + ")"

    def target_order(self, tiers: Tuple[int, ...], moves: int = 0, src_card: int = 0, link_gbs: Optional[Mapping[int, float]] = None,
                     hit_rows: float = 0.0, row_bytes: float = 0.0) -> Tuple[int, ...]:
        """The relocation targets (cascade room tiers, the faster link first) in the order the Hauptverteiler chooses -- called on the cascade's plan thread
        when it plans a room job's victims (``_plan_room_v100``), never on the round path. Rules (measured only):
          * a target card whose account is fresh and BELOW its hard floor (near-OOM 400 + OOM step), or whose V100 heartbeat is stale, goes last (physical);
          * every target with its own measured job cost line: ordered by the measured ms of ``moves`` victims (default: the median of its recent jobs);
          * one target not measured: the link order stays (no seed ranks a card).
        F3 (formhp-vramboss-s4d-1109): the price also carries what the card's LINK costs the prefill that reads the victims --
        ``moves x hit_rows x row_bytes / link_gbs[tier]`` ms per prefill pass (``link_gbs`` = the cascade's measured ``peer_link_gbs``, ``hit_rows`` = the measured prefill lookups
        per expert and window, ``row_bytes`` = the request row + partial a row moves); every input measured on every target or no link term at all (unmeasured = the
        old behaviour). A near-tie (within max(10 ms, 5 %)) is no reason to turn the order: the previous head stays, without one the link order decides --
        no [4, 5] <-> [5, 4] flutter. A far card is never refused: it only comes later in the order (the CPU rule below is unchanged).
        The CPU is never a target here: the cascade takes it only for victims no GPU place takes.
        Switch off -> ``tiers`` unchanged. O(tiers); a line only when the chosen order changes."""
        tiers = tuple(int(t) for t in tiers or ())
        if int(src_card) > 0 and boss_on():
            # formhp-vramboss-s4-1109 S4c: the victims of a PEER room (src_card >= 1): never their own card as a target, the CPU (tier 3) only as the rest, last;
            # the GPU targets keep the S2 measured-price order
            gpu = tuple(t for t in tiers if t != 3 and card_of_tier(t) != int(src_card))
            cpu = tuple(t for t in tiers if t == 3)
            return self.target_order(gpu, moves, link_gbs=link_gbs, hit_rows=hit_rows, row_bytes=row_bytes) + cpu if len(gpu) >= 2 else gpu + cpu
        if not boss_on() or len(tiers) < 2:
            return tiers
        self._count("target_order")
        info = []
        ref = int(moves)
        if ref <= 0:
            ms = sorted(int(m) for c in (card_of_tier(t) for t in tiers) if c is not None for m, _ in (self._dest_jobs.get(c) or []))
            ref = ms[len(ms) // 2] if ms else 32
        all_measured = True
        link = {int(k): float(v) for k, v in dict(link_gbs or {}).items()}
        use_link = bool(link) and float(hit_rows) > 0.0 and float(row_bytes) > 0.0 and all(link.get(int(t), 0.0) > 0.0 for t in tiers)
        for i, t in enumerate(tiers):
            c = card_of_tier(t)
            bad, why = False, ""
            a = _CARDS.get(c) if c is not None else None
            if a is not None and self._fresh(a) and a.snapshot.free_above_hard() < 0:
                bad, why = True, f"Karte {c} unter hartem Boden ({a.snapshot.free_mib:.0f} < {a.snapshot.hard_floor_mib:.0f} MiB)"
            v = getattr(a, "v100", None) if a is not None else None
            if isinstance(v, dict) and not int(v.get("fresh", 1)):
                bad, why = True, f"Karte {c} V100-Herzschlag alt"
            cost = self.dest_cost(c, ref) if c is not None else None
            lm = (float(ref) * float(hit_rows) * float(row_bytes) / (link[int(t)] * 1e6)) if use_link else None
            if cost is None:
                all_measured = False
            info.append((bad, (cost + (lm or 0.0)) if cost is not None else None, i, t, c, why, cost, lm))
        if all_measured:
            info.sort(key=lambda x: (x[0], float(x[1]), x[2]))
            # F3 hysteresis: among the cards within the margin of the cheapest, the previous head stays; without one the link order (the lowest index) decides
            good = [x for x in info if not x[0]]
            if len(good) >= 2:
                margin = max(BOSS_TIE_MS, BOSS_TIE_FRAC * float(good[0][1]))
                near = [x for x in good if float(x[1]) - float(good[0][1]) <= margin]
                prev = self._order_mem.get(tiers)
                head = next((x for x in near if prev and int(x[3]) == int(prev[0])), None) or min(near, key=lambda x: x[2])
                if head is not good[0]:
                    info.remove(head)
                    info.insert(info.index(good[0]), head)
                    self._count("target_order_hysteresis")
            def _px(x):
                return (f"k{x[4]} Job {float(x[6]):.0f}" + (f" + Link {link[int(x[3])]:.1f} GB/s Prefill {float(x[7]):.0f}" if x[7] is not None else "")
                        + (f" = {float(x[1]):.0f}" if x[7] is not None else "") + " ms")
            basis = (f"gemessener Preis je Zielkarte für {ref} Züge" + (" mit Linkpreis" if use_link else "") + ": " + ", ".join(_px(x) for x in info)
                     + f" (Gleichstand-Spanne {max(BOSS_TIE_MS, BOSS_TIE_FRAC * float(good[0][1])):.0f} ms: Hysterese, dann Link-Reihenfolge)" if good else "")
        else:
            info.sort(key=lambda x: (x[0], x[2]))
            def _un(x):
                ub = self.dest_cost_upper(x[4], ref) if x[4] is not None else None
                return "ungemessen" + (f" (Obergrenze aus gemischten Jobs {ub:.0f} ms)" if ub is not None else "")
            basis = ("Link-Reihenfolge (nicht jede Zielkarte gemessen: "
                     + ", ".join(f"k{x[4]} {'%.0f ms' % x[1] if x[1] is not None else _un(x)}" for x in info) + ")")
        out = tuple(int(x[3]) for x in info)
        self._order_mem[tiers] = out
        bad = [x[5] for x in info if x[0]]
        if bad:
            basis += "; nach hinten: " + "; ".join(bad)
        if out != tiers:
            self._count("target_reordered")
        key = (tiers, out, "measured" if all_measured else "link")
        if self.last_order is None or self.last_order[:3] != key:
            self.last_order = key
            b = self.brief()
            self._boss_line("target_order", f"ziele={list(tiers)} karten={[card_of_tier(t) for t in tiers]}", b, b,
                            f"reihenfolge {list(out)}{' (geändert)' if out != tiers else ''}", basis)
        return out

    def book_episode(self, asks: Mapping[int, Tuple["Haushalt", Ask]]) -> Tuple[bool, Dict[int, Grant], str]:
        """PF2b stage episode: every stage card's ask in ONE decision under the one lock -- all or nothing (a stage without its range cannot run). Each card's
        grant is computed with the same per-card rule (``pass_start``, dry); only when every card grants are they booked. Nothing is booked and nothing is
        given back on a refusal (before: the cards asked earlier were booked and returned one by one). -> (ok, grants per card, reason of the first
        refusing card). A busy lock: the dry answers stand, nothing is booked (named).

        v100lend-host-1110 R4 (contract v2 §5.7): the victims' homes are ONE account of this decision. ``book_episode`` reads the free partner homes ONCE
        (``formhp_peer_rows.peer_room_info``: every lender's ``targets``), takes from them the free homes INSIDE each lending V100's planned tail (they go away with
        the tail) and then books the victims of every lending card along ITS target order out of that one account -- what finds no home goes to the CPU. No card reads
        the same free places as another (before: each household split ``min(lend_slots, partner_free_places)`` on its own reading). After the booking every RELEASE
        card's room is STARTED in the same event (its tail's bound first, then the victims' jobs: ``peer_room_lend``); a room that cannot start refuses the whole
        episode (all or nothing: the booked accounts go back)."""
        before = self.brief()
        self._count("book_episode")
        grants: Dict[int, Grant] = {}
        why = ""
        locked = self.lock.acquire(blocking=False) if boss_on() else False
        nows = {card: asks[card][0].clock() for card in asks}
        rel: Dict[int, Mapping[str, Any]] = {}
        victims: Dict[int, Tuple[int, int, Mapping[int, int]]] = {}
        try:
            rel = self._account_rows(asks)
            if rel:
                ph1 = {card: self.pass_start(asks[card][0], asks[card][1], dry=True, now=nows[card]) for card in sorted(rel)}
                victims = self._place_account(asks, rel, ph1)
            for card in sorted(asks):
                a, ask = asks[card]
                grants[card] = self.pass_start(a, ask, dry=True, now=nows[card], victims=victims.get(card))
            refused = [c for c in sorted(grants) if not grants[c].ok]
            if refused:
                c = refused[0]
                for c_ in refused:                       # review D5: the discardable shadow answers BEFORE the refusal, every refusing card
                    self.shadow_recall_for(int(c_), float(asks[c_][1].need_mib), why="book_episode")
                why = f"card {c}: household refused {float(asks[c][1].need_mib):.0f} MiB ({grants[c].reason})"
                self._count("book_refused")
            elif not locked:
                # switch off, or the one lock busy (a measurement for microseconds): each card books on its own as before the Hauptverteiler
                if boss_on():
                    self._count("book_unlocked")   # review-vramboss-1109 R5: named on the line below (each card's own line says "ohne Buchung")
                for card in sorted(asks):
                    a, ask = asks[card]
                    grants[card] = self.pass_start(a, ask, now=nows[card], victims=victims.get(card))
            else:
                for card in sorted(asks):
                    a, ask = asks[card]
                    grants[card] = self.pass_start(a, ask, held=True, now=nows[card], victims=victims.get(card))
        finally:
            if locked:
                self.lock.release()
        ok = not why
        if ok and rel:
            rwhy = self._start_release_rooms(rel, grants)
            if rwhy:
                # all or nothing: the booked accounts go back (no room of a failed decision stands), the started rooms were aborted by ``_start_release_rooms``
                for card in sorted(asks):
                    try:
                        asks[card][0].pass_end(False, why=f"pf2b episode not started ({rwhy})")
                    except Exception as exc:  # noqa: BLE001 -- named; the other cards go back
                        self.instrument_error("book_episode.undo", exc)
                why, ok = rwhy, False
                self._count("book_refused")
        if ok:
            for card in sorted(asks):
                if asks[card][1].posten:    # S5a: the split of the stage ask, booked with it (shown in the KONTO line until the episode's end)
                    self._stage_posten[int(card)] = {str(k): float(v) for k, v in asks[card][1].posten}
        dec = "gebucht (alle Karten)" if ok else "nicht gebucht (keine Karte)"
        if ok and not locked and boss_on():
            dec = "bewilligt, Lock belegt: jede Karte bucht einzeln (ohne Buchung, wo belegt)"
        extra = ""
        if victims:
            extra = " opfer={" + ",".join(f"{c}:partner={v[0]}{dict(v[2]) if v[2] else ''}/cpu={v[1]}" for c, v in sorted(victims.items())) + "}"
        self._boss_line("book_episode", f"karten={sorted(asks)} bedarf={{{','.join(f'{c}:{float(asks[c][1].need_mib):.0f}' for c in sorted(asks))}}}{extra}",
                        before, self.brief(), dec, why or "jede Stufenkarte trägt ihren Bedarf")
        return ok, grants, why

    # -- v100lend-host-1110 R4: the one place account of a booking decision ---------------------------------------------------------
    def _account_rows(self, asks: Mapping[int, Tuple["Haushalt", Ask]]) -> Dict[int, Mapping[str, Any]]:
        """The Hauptverteiler's rows of the asking cards that LEND (``peer_room_info``: the cascade mirror, read once for this decision): a RELEASE card (a V100, backend
        'release') drives the account. {} = no mechanism / no release card asks (the decision as before). Scheduler thread."""
        if not any(is_release_card(c) for c in asks):      # (221d) a registered seat OR a world member with a release geometry
            return {}
        import sys as _sys

        pr = _sys.modules.get("flliper.srt.formhp_peer_rows")
        info = pr.peer_room_info() if pr is not None and hasattr(pr, "peer_room_info") else None
        if not info:
            return {}
        return {int(c): row for c, row in info.items() if int(c) in asks and row.get("backend") == "release" and row.get("lend_ok", False)}

    def _place_account(self, asks: Mapping[int, Tuple["Haushalt", Ask]], rel: Mapping[int, Mapping[str, Any]],
                       ph1: Mapping[int, Grant]) -> Dict[int, Tuple[int, int, Mapping[int, int]]]:
        """The victims of every lending release card out of ONE account of the partner homes. -> {card: (to_partner, to_cpu, {partner card: n})}.
        1. ``places[card]`` = the free homes of each card, read once (the rows' ``targets`` name the same count for the same card);
        2. every lender's planned tail frees its OWN free homes: they leave with the tail, so no victim of this decision may take them (``tail_free_fn``);
        3. the victims of a lender = the slots its grant takes minus those free homes; they take homes along ITS target order (the CPU last = the rest)."""
        places: Dict[int, int] = {}
        for row in rel.values():
            for tc, n in row.get("targets") or ():
                if int(tc) >= 0:
                    places.setdefault(int(tc), int(n))
        tail_free: Dict[int, int] = {}
        for c in sorted(rel):
            g = ph1.get(c)
            if g is None or not g.ok or g.room_delta_mib <= 0.0:
                continue
            fn = rel[c].get("tail_free_fn")
            tf = None
            if fn is not None:
                try:
                    tf = fn(float(g.room_target_mib))
                except Exception as exc:  # noqa: BLE001 -- no figure: no free homes counted as leaving (the OOM-safe direction is fewer places)
                    self.instrument_error("place_account.tail_free", exc)
            tail_free[c] = max(0, int(tf or 0))
            places[c] = max(0, places.get(c, 0) - tail_free[c])
        out: Dict[int, Tuple[int, int, Mapping[int, int]]] = {}
        for c in sorted(rel):
            g = ph1.get(c)
            if g is None or not g.ok or g.room_delta_mib <= 0.0:
                continue
            n = max(0, int(g.lend_slots) - tail_free.get(c, 0))
            left, by = n, {}
            for tc, _free in rel[c].get("targets") or ():
                tc = int(tc)
                if left <= 0:
                    break
                if tc < 0:
                    continue   # the CPU is the rest
                k = min(left, places.get(tc, 0))
                if k > 0:
                    by[tc] = k
                    places[tc] -= k
                    left -= k
            out[c] = (n - left, left, by)
        if 0 in asks:
            # the 5090's own victims read the same free homes: what the lenders' tails and victims took is no longer free for it
            try:
                a0 = asks[0][0]
                s0 = a0.snapshot
                if s0.partner_free_places >= 0:
                    claimed = sum(v[0] for v in out.values()) + sum(tail_free.values())
                    g0 = self.pass_start(a0, asks[0][1], dry=True, now=a0.clock())
                    n0 = int(g0.lend_slots)
                    tp0 = min(n0, max(0, int(s0.partner_free_places) - claimed))
                    out[0] = (tp0, n0 - tp0, {})
            except Exception as exc:  # noqa: BLE001 -- named; the 5090 decides on its own reading as before
                self.instrument_error("place_account.host", exc)
        return out

    def _start_release_rooms(self, rel: Mapping[int, Mapping[str, Any]], grants: Mapping[int, Grant]) -> str:
        """After the booking, in the SAME event: every release card whose grant lends starts its room (the cascade: the tail's bound first -- ``_peer_room_start`` sets it before any
        victim job is planned -- then the victims' jobs, then the ROWS LEND; the stage's ARM waits for ``lent``). -> '' or why the episode cannot run (the rooms started so far are
        aborted)."""
        started = []
        for c in sorted(rel):
            g = grants.get(c)
            if g is None or float(g.room_target_mib) <= 0.0:
                continue
            if c in self._peer_room:
                self._stage_room_own(c, float(g.room_target_mib))   # (473) a smaller waiting room of another decision is closed: the stage asks its own below
            if c in self._peer_room:
                started.append(c)   # a room of this card already stands / is on its way (an ask of the same episode): the same room
                continue
            if self.peer_room_lend(c, {}, float(g.room_target_mib), "PF2b-Stufe: Raum aus dem Schwanz der V100 (RELEASE)"):
                started.append(c)
                continue
            for c2 in started:
                self.peer_room_return(c2, "PF2b-Episode nicht gestartet (ein V100-Raum konnte nicht starten)")
            return f"card {c}: V100 room of {float(g.room_target_mib):.0f} MiB could not start (see peer_room_lend)"
        return ""

    def _stage_room_own(self, card: int, want_mib: float) -> bool:
        """formhp-pf2b-stageroom-1202 (473, :func:`stage_room_own_on`): the room standing on release card ``card`` is SMALLER than the stage's grant.
        While its LEND has not gone out (the book's ``out``; the mechanism aborts a waiting room, nothing is on the wire) it is closed -- the caller
        asks the stage's own. A room that cannot be closed any more (lent, or its LEND is on the wire) stays, as before, and the line says by how
        much it is short: the stage's ARM decides. -> True = closed. Never raises."""
        try:
            e = self._peer_room.get(int(card)) or {}
            have, want = float(e.get("mib", 0.0)), float(want_mib)
            if have >= want or not stage_room_own_on():
                return False
            state = str(e.get("state"))
            self._count("stage_room_small")
            if state == "out" and self.peer_room_return(int(card), f"PF2b-Stufe braucht {want:.0f} MiB; hier wartet ein Raum von {have:.0f} MiB einer anderen "
                                                                    f"Entscheidung (sein LEND ist nicht gesendet): geschlossen, die Stufe bittet neu (473)") > 0.0:
                self._count("stage_room_reasked")
                return True
            b = self.brief()
            self._boss_line("peer_room_small", f"card={int(card)} mib={have:.0f} stufe_mib={want:.0f}", b, b, "bleibt",
                            f"der stehende Raum (Zustand {state}) ist nicht mehr schließbar: {want - have:.0f} MiB weniger als die Stufe braucht, ihr ARM entscheidet (473)")
        except Exception as exc:  # noqa: BLE001 -- named; the room stands as before (473)
            self.instrument_error("stage_room_own", exc)
        return False

    # -- S3: global return ------------------------------------------------------------------------------------------------------
    def episode_end(self, why: str, cards: Optional[Any] = None, accounts: Optional[Mapping[int, "Haushalt"]] = None,
                    extra_back: Optional[Mapping[int, float]] = None) -> Dict[int, Return]:
        """Every named card's room back in ONE decision (default: every account holding a room): the PF2b episode end (all stage cards), an end of the
        5090's episode. One boss line with every card before / after; each account books its own return (its pass_end). -> returns per card."""
        accs = dict(accounts) if accounts is not None else {int(c): h for c, h in _CARDS.items()}
        if cards is not None:
            want = set(int(c) for c in cards)
            accs = {c: h for c, h in accs.items() if c in want}
        before = self.brief()
        self._ep_peer_w = 0   # N1: an episode ended -- the width floor goes with it
        out: Dict[int, Return] = {}
        for c in sorted(accs):
            h = accs[c]
            if h is None:
                continue
            out[c] = h.pass_end(False, why=why)
            self._stage_posten.pop(int(c), None)      # S5a: the stage ask's Posten go to 0 with the episode
        gave = {c: r.give_mib for c, r in out.items() if r.give_mib > 0}
        for c in sorted(accs):   # v100lend-host-1110 (contract §5.5 step 9): the PF2b episode ended -> the RELEASE rooms of its V100 cards go back (RETURN at the cascade's plan boundary)
            if release_room_card(c) and c in self._peer_room:
                self.peer_room_return(c, f"PF2b-Episode endet ({why})")
        self._count("episode_end")
        self._count("episode_end_cards", len(gave))
        self._boss_line("episode_end", f"karten={sorted(accs)}", before, self.brief(),
                        "zurück " + (", ".join(f"k{c} {m:.0f} MiB" for c, m in sorted(gave.items())) or "nichts geliehen"), why)
        # formhp-seats-1109 (PF2b-Überreste an den Decode): what the episode returned -- the room and the regions' MiB -- is given away in the SAME
        # event: waiting seats first, then the room's expert rows; nothing waits for "the next time"
        back = {int(c): float(m) for c, m in gave.items()}
        for c, m in (extra_back or {}).items():
            back[int(c)] = back.get(int(c), 0.0) + float(m)
        if back and rest_on():
            self.redistribute(sorted(back), f"pf2b-ende ({why})", returned_mib=back)
        return out

    # -- PF2b regions (episode lend) ---------------------------------------------------------------------------
    def regions_lend(self, episode: int, asks: Mapping[int, Tuple["Haushalt", float]], rows: int = 0) -> Tuple[bool, Dict[int, Grant], str]:
        """PF2b stage regions as a LEND of the Hauptverteiler for ONE prefill episode (event: the episode begins): every card's MiB in one decision
        (``book_episode``, consumer ``pf2b-regions``, all or nothing); on success each account carries the Posten ``pf2b_regionen`` (``konten``) until
        ``regions_return``. One account has one pass need: a card that carries a stage AND regions is asked once with the sum by the caller."""
        a2 = {int(c): (a, Ask("pf2b-regions", float(m), min_mib=float(m), need_src="priced", rows=int(rows))) for c, (a, m) in asks.items()}
        ok, grants, why = self.book_episode(a2)
        if ok:
            self._regions[int(episode)] = {int(c): (a, float(m)) for c, (a, m) in asks.items()}
            self._count("regions_lend")
        else:
            self._count("regions_refused")
        b = self.brief()
        self._boss_line("regions_lend", f"episode={int(episode)} regionen={{{','.join(f'{int(c)}:{float(m):.0f}' for c, (_a, m) in sorted(asks.items()))}}}",
                        b, b, "geliehen" if ok else "nicht geliehen", why or "jede Karte trägt ihre Regionen")
        return ok, grants, why

    def regions_return(self, episode: int, why: str = "pf2b episode end") -> Dict[int, Return]:
        """The episode ended (event): the regions' Posten go to 0 and every card's room goes back in one decision (``episode_end``)."""
        reg = self._regions.pop(int(episode), None) or {}
        if not reg:
            return {}
        self._count("regions_return")
        return self.episode_end(f"{why} (PF2b-Regionen Episode {int(episode)})", accounts={c: a for c, (a, _m) in reg.items()},
                                extra_back={c: m for c, (_a, m) in reg.items()})

    def keep_region(self, episode: int, card: int, mib: float, why: str, obj: Any = None, releasable: bool = False) -> None:
        """end2-v3 (PF2b END2): the region of ``card`` of a FAILED episode (its drain / fence failed) stays physically held -- it leaves the episode's
        Posten and becomes ONE named item (``kept_regions``, the KONTO Posten ``pf2b_kept``), never lent out again, with a STRONG reference to its
        object (no free, no GC) until the process ends. Counted ONCE: the region is already missing in the MEASURED free of the card, so the Posten is
        for the account and the plan's "total minus Posten", never added to a pass need. One boss line."""
        reg = self._regions.get(int(episode)) or {}
        ent = reg.pop(int(card), None)
        sp = self._stage_posten.get(int(card))
        if sp and not ent:      # S5a: a stage card's region (inside its ask) becomes the kept item: it leaves the live Posten ``pf2b_regionen``
            sp[PF2B_REG] = max(0.0, float(sp.get(PF2B_REG, 0.0)) - float(mib))
        self._kept_regions.append(KeptRegion(int(episode), int(card), float(mib), str(why), obj, time.monotonic(), bool(releasable)))
        self._count("regions_kept")
        # review P6.2: the card's PASS share of the episode is closed explicitly (return 0, ROOM of this region 0): the account would otherwise keep its
        # open pass room (ROOM = M) although M is physically held by the kept region. Decisions come from the MEASURED free (it no longer contains M).
        a = ent[0] if ent else _CARDS.get(int(card))
        room_after = -1.0
        if a is not None:
            try:
                a.pass_end(False, why=f"PF2b region kept ({why}) episode {int(episode)}")
                room_after = float(a.snapshot.room_mib())
            except Exception as exc:  # noqa: BLE001 -- named; the kept item stands anyway
                logger.warning("%s keep_region card=%d: pass_end failed: %s: %s", MARK, int(card),
                               type(exc).__name__, exc)
        b = self.brief()
        self._boss_line("regions_kept", f"episode={int(episode)} card={int(card)} region={float(mib):.0f} MiB room_after={room_after:.0f}", b, b,
                        "gehalten (benannter Posten, nie wiederverwendet; Pass-Anteil geschlossen)", why)

    def kept_regions(self) -> List[KeptRegion]:
        return list(self._kept_regions)

    def release_kept(self, card: int, why: str = "ERROR-RESET") -> float:
        """formhp-pf2b-qsarunner-1109: the releasable KEPT items of ``card`` (a V100's kept stage) leave the account at its ERROR-RESET -- never reused as
        a region, the V100's own stage word carries the MiB from there. -> the MiB released (0 = none). A TP region's item is never releasable."""
        gone = [k for k in self._kept_regions if int(k.card) == int(card) and k.releasable]
        if not gone:
            return 0.0
        self._kept_regions[:] = [k for k in self._kept_regions if not (int(k.card) == int(card) and k.releasable)]
        mib = float(sum(k.mib for k in gone))
        self._count("regions_kept_released")
        b = self.brief()
        self._boss_line("regions_kept_released", f"card={int(card)} released={mib:.0f} MiB episodes={[k.episode for k in gone]}", b, b,
                        "freigegeben (ERROR-RESET)", why)
        return mib

    def release_kept_episode(self, episode: int, why: str = "") -> Dict[int, float]:
        """formhp-pf2b-keptlate-1201 (451): the NOT releasable KEPT items of ``episode`` (the TP regions, the host's among them) leave the
        account -- every rank proved itself clean behind that episode (formhp_pf2b_end2.late_proven), the owners free the regions themselves.
        The strong references go with the items. -> {card: MiB} (empty = none). One boss line."""
        gone = [k for k in self._kept_regions if int(k.episode) == int(episode) and not k.releasable]
        if not gone:
            return {}
        self._kept_regions[:] = [k for k in self._kept_regions if not (int(k.episode) == int(episode) and not k.releasable)]
        out: Dict[int, float] = {}
        for k in gone:
            out[int(k.card)] = out.get(int(k.card), 0.0) + float(k.mib)
        self._count("regions_kept_released")
        b = self.brief()
        self._boss_line("regions_kept_released", f"episode={int(episode)} cards={sorted(out)} released={sum(out.values()):.0f} MiB", b, b,
                        "freigegeben (jeder Rang hat danach eine spaetere Episode sauber beendet)", why)
        return out

    def kept_mib(self, card: int) -> float:
        return float(sum(k.mib for k in self._kept_regions if int(k.card) == int(card)))

    def regions_mib(self, card: int) -> float:
        """Regions LENT for running episodes only (end2-v3 P6.1): a KEPT region is the separate item :meth:`kept_mib` (the account shows each once)."""
        return float(sum(float(m) for reg in self._regions.values() for c, (_a, m) in reg.items() if int(c) == int(card)))

    # -- T1.6: the shadow account per card (verwerfbar, Rückruf = FREIGEBEN) -------------------------------------------------------------
    def shadow_set(self, card: int, homes: int, mib: float, why: str = "") -> None:
        """T1.6: the ABSOLUTE shadow account of ``card`` -- (homes, MiB) of the landed-but-unpublished copies, reported by the swap driver after
        every fill / flip / discard, so the account is never a drifting delta. No boss line: the figure rides ``konten`` / the KONTO line."""
        self._shadow[int(card)] = (int(homes), float(mib))
        self._count("shadow_set")

    def shadow_mib(self, card: int) -> float:
        """The MiB the shadows of ``card`` hold (0 when the card carries none)."""
        sh = self._shadow.get(int(card))
        return float(sh[1]) if sh else 0.0

    def shadow_admit(self, card: int, homes: int, mib_per_home: float, backed: bool) -> Tuple[bool, str]:
        """T1.6: the budget ask BEFORE a fill lands shadows on ``card``. A BACKED card (a V100 arena with claim/unclaim: the copies are REAL VRAM)
        answers through :meth:`arena_may_claim` over ``homes x mib_per_home`` -- and since the shadows are VERWERFBAR, one recall round comes FIRST:
        the card's own recalled copies may open the budget right away. A Marlin home is a spare inside an already booked arena -- no new VRAM,
        granted by name. Every answer counts; a refusal (after the recall round) writes ONE boss line."""
        n = max(0, int(homes))
        need = float(n) * float(mib_per_home)
        why = ""
        if backed:
            ok, why = self.arena_may_claim(int(card), need)
            if not ok:
                freed = self.shadow_recall(int(card), need, why="shadow_admit")
                if freed > 0.0:
                    ok, why = self.arena_may_claim(int(card), max(0.0, need - freed))
        else:
            ok, why = True, "spare home, no new VRAM"
        if ok:
            self._count("shadow_admit_ok")
        else:
            self._count("shadow_admit_refused")
            b = self.brief()
            self._boss_line("shadow_admit", f"card={int(card)} homes={n} need={need:.0f} MiB backed={int(bool(backed))}", b, b, "abgelehnt", str(why or ""))
        return bool(ok), str(why or "")

    def shadow_register_recall(self, card: int, fn: Callable[[int], Tuple[int, float]]) -> None:
        """T1.6: the driver hands the card its recall -- ``fn(n)`` frees up to ``n`` shadows and answers ``(homes_freed, MiB_freed)``."""
        self._shadow_recall_fns[int(card)] = fn
        self._count("shadow_recall_armed")

    def shadow_recall_for(self, card: int, need_mib: float, why: str) -> float:
        """review D5: 'verwerfbar' has to hold for EVERY refusal of a card, not only the arena ask -- every decision site that is about to
        refuse on this card calls this first. It runs :meth:`shadow_recall` when the card's shadow account holds MiB; an empty account
        answers without a sound (0.0). -> the MiB that came back."""
        if self.shadow_mib(int(card)) <= 0.0:
            return 0.0
        return self.shadow_recall(int(card), float(need_mib), why)

    def stage_book(self, card: int, mib: float, why: str = "") -> Tuple[bool, str]:
        """formhp-stage-claim-1111 + review F5: the ENTSCHEID before the Belegung -- a cascade job asks here for its job-sized staging room
        (instead of the old flat 256 MiB standing in the books forever). The decision runs on the Hauptverteiler's OWN way: under the card's
        ``_decide_lock`` (busy lock: decide from the mirror, like ``pass_start``'s dry), over the arena claim ``arena_may_claim`` (live free
        less the hard floor -- the real path, nothing patched), and the need is raised by EVERYTHING THAT ALREADY STANDS on this card: the
        booked seats (``seat_booked_mib``), the lent prefill room (the snapshot's ROOM owner), this card's kept regions -- and the card's USER
        RESERVE (rule 24.10.: the reserve keeps functioning; ``_card_reserve_mib``, never eaten by a grant). A card that is not readable answers
        ``(True, 'unreadable')`` by name (arena_may_claim's own form). Accepted: the account carries the Posten ``SWAP_STAGING`` until
        ``stage_release`` -- exactly what ``formhp_chunk_fit.stage_claimed_bytes()`` shows for the card (one figure both sides, no double count).
        One claim per process: a new ask replaces the value. Counts ``stage_book_ok`` / ``stage_book_refused``; a refusal writes ONE boss line,
        throttled like the driver's (first three, then every 32nd -- review: an unthrottled line is a per-round poll in line form)."""
        c = int(card)
        need = max(0.0, float(mib))
        a = _CARDS.get(c)
        locked = False if a is None else a._decide_lock()
        try:
            held = self.seat_booked_mib(c) + self.kept_mib(c)
            if a is not None:
                held += max(0.0, float(a.snapshot.room_mib()))
            if stage_book_live_on():
                # formhp-stagelive-1117 (P2B15 1de79363ac: "stage refused job=5 need=137 MiB (claim 2243 MiB > live free 1313 MiB - floor 400 MiB = 913 MiB)" from the
                # FIRST job on, 9-11 refusals per minute -- every one held the 5090's swaps; a refusal of the distributor is a booking error, hard
                # is only the physical line): the booked seats (mapped at their booking), the kept regions and the lent room are BYTES ON THE CARD -- the live free
                # already excludes them; counting them again refused every staging. The claim is the job's need against live free - floor - user reserve.
                held = 0.0
            reserve = self._card_reserve_mib(c)
            ok, why_s = self.arena_may_claim(c, need + held + reserve) if need > 0.0 else (True, "no staging asked")
            if ok:
                self._stage_book[c] = need
                self._count("stage_book_ok")
            else:
                self._count("stage_book_refused")
                n = int(self.counters.get("stage_book_refused", 0))
                if n <= 3 or n % 32 == 0:                      # throttled like the driver's line: the first three, then every 32nd
                    b = self.brief()
                    self._boss_line("stage_book", f"card={c} need={need:.0f} MiB stands={held:.0f} MiB reserve={reserve:.0f} MiB", b, b,
                                    "abgelehnt", str(why_s or "") + (f" [{why}]" if why else ""))
            return bool(ok), str(why_s or "")
        finally:
            if locked:
                a._lock.release()

    def _card_reserve_mib(self, card: int) -> float:
        """The card's USER reserve (rule 24.10.) -- the plan
        ledger's ``user_reserve_mib`` when the ledger module stands, chunk_fit's runtime keep for the host card otherwise, 0 when nothing is
        registered. A grant never eats it; the decision subtracts it like the hard floor."""
        try:
            import sys as _sys

            vl = _sys.modules.get("flliper.srt.formhp_vram_ledger")
            pl = vl.plan() if vl is not None else None
            if pl is not None and int(card) < len(pl.cards):
                r = max(0.0, float(pl.cards[int(card)].user_reserve_mib))
                if r > 0.0:                                                        # (held against the live free, of which others hold a part of the reserve already)
                    if int(card) == 0:
                        from flliper.srt.registry.others import left

                        return left(int(r) << 20) / (1 << 20)
                    pv = _sys.modules.get("flliper.srt.formhp_peer_vram")
                    r -= pv.reserve_taken_mib(int(card), r) if pv is not None else 0.0
                return r
            if int(card) == 0:
                cf = _sys.modules.get("flliper.srt.formhp_chunk_fit")
                fn = getattr(cf, "user_reserve_bytes", None) if cf is not None else None
                return float(fn()) / (1 << 20) if callable(fn) else 0.0
        except Exception:  # noqa: BLE001 -- no figure: the claim judges against the live free alone
            return 0.0
        return 0.0

    def stage_release(self, card: int, why: str = "") -> None:
        """Job end (event): the card's staging claim goes back -- the Posten leaves the account and chunk_fit sees the claim gone again
        (``stage_claimed_bytes`` -> 0). Idempotent: without a standing claim nothing happens."""
        if self._stage_book.pop(int(card), None) is not None:
            self._count("stage_release")

    def stage_booked_mib(self, card: int = 0) -> float:
        """The MiB the swap staging holds claimed on ``card`` right now (0 = no claim)."""
        return float(self._stage_book.get(int(card), 0.0))

    def shadow_recall(self, card: int, need_mib: float, why: str) -> float:
        """T1.6 'verwerfbar': the recalled shadows of ``card`` go back BEFORE another post of this card is refused -- the account answers first.
        Homes asked = ``ceil(need / MiB per home)``, capped at the account; the callback frees them; the account drops by the answer. -> the MiB
        that became PHYSICALLY free (a Marlin recall answers the bytes at once -- its home returns to the spares; a V100 recall answers without MiB
        until its peer discard really ran, open point T1.6b). Without a registered callback: named, 0.0."""
        c = int(card)
        fn = self._shadow_recall_fns.get(c)
        before = self.brief()
        if fn is None:
            self._count("shadow_recall_no_fn")
            self._boss_line("shadow_recall", f"card={c} need={float(need_mib):.0f} MiB", before, before, "kein Rueckruf registriert", str(why or ""))
            return 0.0
        homes, mib = self._shadow.get(c, (0, 0.0))
        per = (float(mib) / homes) if homes > 0 else float(need_mib)
        need_h = int(math.ceil(float(need_mib) / max(per, 1e-9)))
        got_h, got_mib = fn(min(homes, max(1, need_h)))
        got_h, got_mib = int(got_h), float(got_mib)
        self._shadow[c] = (max(0, homes - got_h), max(0.0, float(mib) - got_mib))
        self._count("shadow_recall")
        after = self.brief()
        self._boss_line("shadow_recall", f"card={c} need={float(need_mib):.0f} MiB homes={min(homes, max(1, need_h))} freed={got_mib:.0f} MiB", before, after,
                        "heime zurueckgerufen", str(why or ""))
        return float(got_mib)

    # -- formhp-seats-1109: decode seats from the Hauptverteiler (stages 2a / 3) ------------------------------------------------------
    def note_seat_window(self, rows: int, eff_ms: float) -> None:
        """A closed DSTEP window (rows = its median verify rows, eff = its effective round): T(bs) of rule 3. Background evaluation only."""
        try:
            bs = max(1, int(round(float(rows) / max(1, int(self.seat_tpb)))))
            lst = self._seat_eff.setdefault(bs, [])
            lst.append(float(eff_ms))
            del lst[: max(0, len(lst) - EFF_KEEP)]
            if len(lst) == WAIT_MIN_SAMPLES and self.seat_event_cb is not None:
                self.seat_event_cb("T(%d) measured" % bs)   # a seat ask that waited for this measurement is asked again (an event, never a clock)
        except Exception:  # noqa: BLE001 -- an instrument feed
            pass

    def note_seat_life(self, seconds: float) -> None:
        """A request ended: its seat's lifetime (the median amortizes a victim move's price)."""
        if float(seconds) > 0:
            self._seat_life.append(float(seconds))
            del self._seat_life[: max(0, len(self._seat_life) - 64)]

    def seat_t_ms(self) -> Dict[int, float]:
        """T(n): the median DSTEP eff of every bs with at least WAIT_MIN_SAMPLES (4) windows."""
        return {bs: sorted(v)[len(v) // 2] for bs, v in self._seat_eff.items() if len(v) >= WAIT_MIN_SAMPLES}

    # ---- the graph rungs above the small pool (bs32-1110 A3): THIS is the decision, formhp_seats executes -----------------------------------------------------------------
    def graph_plan_map(self, n_seats: int, why: str = "") -> Tuple[tuple, float]:
        """EVENT (a seat is wanted: ``SeatRuntime.want``): the rungs ``n_seats`` seats need that are not mapped -> ``(sizes, MiB)``. The MiB ride on the seat ask (the
        free VRAM per NVML at this event decides the whole ask; a refused ask maps nothing). Called with the pair-granular seat count the job will carry."""
        sizes, mib = GRAPHS.plan_map(n_seats)
        self._count("graph_plan_map")
        if sizes:
            self._boss_line("graph_map", f"seats={int(n_seats)} rungen={list(sizes)} mib={mib:.0f}", self.brief(), self.brief(), "angefordert", why or "Sitze bis zur Sprosse")
        return sizes, mib

    def graph_plan_release(self, n_seats: int, why: str = "") -> Tuple[tuple, float]:
        """EVENT (seats / a request ended: ``SeatRuntime._shrink_to``): the rungs above ``n_seats`` seats that are mapped -> ``(sizes, MiB)`` to pause AT ONCE. The bytes
        return through the seat job's ``seat_return`` / ``redistribute`` (the experts get them)."""
        sizes, mib = GRAPHS.plan_release(n_seats)
        self._count("graph_plan_release")
        if sizes:
            self._boss_line("graph_release", f"seats={int(n_seats)} rungen={list(sizes)} mib={mib:.0f}", self.brief(), self.brief(), "freigegeben", why or "Sitze unter der Sprosse")
        return sizes, mib

    def graph_resume_book(self, size: int, mib: float, why: str = "", room_fn: Any = None) -> "GraphGrant":
        """formhp-bigresume-1110 (7xc5c4 f7189ca0b2: ``WEG2-TMS-RESUME cuMemCreate FAILED rc=2 ... tms_resume failed rc=2 tag=seat_graphs_big16 (void ABI: exiting)``, TP0 dead
        with 33 MiB driver-free: the rung's resume mapped its tag beside the Hauptverteiler -- no live cap, no room made first). EVENT: graph rung ``size`` is about to be mapped
        again (``BigPool.resume``): its ``mib`` are an allocation like every other. (1) the driver's free VRAM is read NOW (``live_cap_mib``: live free less the hard floor); the MiB
        fit -> granted. (2) short: the grown rows are given back first (``_give_ceiling`` -> ``shrink_ceiling``), then ``room_fn(mib)`` (the executor the seat runtime installed:
        the arena's seat place, which DISCARDS the coldest experts whose copy lies in host RAM -- the room-discard path, no copy first) makes the rest; the live free is read
        AGAIN. (3) still short -> REFUSED, named (the caller maps nothing: the round takes a smaller rung / waits for the next event). ``room_fn`` is None where the caller cannot
        change the arena (the map thread, which only verifies). Nothing here exits the process. Never raises."""
        need = max(0.0, float(mib))
        self._count("graph_resume_book")
        before = self.brief()
        cap0 = self.live_cap_mib(0)
        victims = 0.0
        note = ""
        try:
            if cap0 is None:
                g = GraphGrant(True, need, None, 0.0, "driver free unreadable: the rung maps on the account's own figure (named)")
            elif need <= cap0:
                g = GraphGrant(True, need, cap0, 0.0, f"{need:.0f} MiB fit in the live free ({cap0:.0f} MiB above the hard floor)")
            else:
                lack = need - cap0
                a = _CARDS.get(0)
                freed = 0.0
                if a is not None and room_fn is not None:   # the arena is changed only where the caller may (scheduler thread); on the map thread (room_fn None) nothing is shrunk
                    got = self._give_ceiling(a, lack, cap0, "graph_resume")
                    freed += max(0.0, float(got) - float(cap0))
                if cap0 + freed < need and room_fn is not None:
                    try:
                        r = room_fn(max(0.0, need - cap0 - freed))
                        d, note = (float(r[0] or 0.0), str(r[1])) if isinstance(r, tuple) else (float(r or 0.0), "")
                    except Exception as exc:  # noqa: BLE001 -- a refused room is a refusal of this resume, named
                        d, note = 0.0, f"{type(exc).__name__}: {str(exc)[:160]}"
                    freed += max(0.0, d)
                victims = freed
                cap1 = self.live_cap_mib(0) if freed > 0.0 else cap0
                cap1 = cap0 if cap1 is None else cap1
                if need <= cap1:
                    g = GraphGrant(True, need, cap1, victims, f"{need:.0f} MiB fit after {victims:.0f} MiB were made free (live {cap0:.0f} -> {cap1:.0f} MiB above the floor)")
                else:
                    g = GraphGrant(False, need, cap1, victims, f"{need:.0f} MiB do not fit: live free {cap1:.0f} MiB above the hard floor after {victims:.0f} MiB made free"
                                   + (f" ({note})" if note else "") + (" -- on the map thread nothing is made free" if room_fn is None else ""))
        except Exception as exc:  # noqa: BLE001 -- the decision never raises into the map thread: a refusal, named
            g = GraphGrant(False, need, cap0, victims, f"the book failed: {type(exc).__name__}: {str(exc)[:160]}")
        self._count("graph_resume_ok" if g.ok else "graph_resume_refused")
        self._boss_line("graph_resume", f"rung={int(size)} bedarf={need:.0f} live={'-' if g.live_cap_mib is None else f'{g.live_cap_mib:.0f}'} opfer={g.victims_mib:.0f} regel={'frei' if g.victims_mib <= 0 else 'opfer'}",
                        before, self.brief(), "gebucht" if g.ok else "abgelehnt", g.reason + (f" [{why}]" if why else ""))
        return g

    def live_cap_mib(self, card: int = 0) -> Optional[float]:
        """formhp-roomoom-1110 (every allocation checks the REAL free memory at its event and never goes under live - 400 MiB): the driver's free MiB of ``card`` read NOW
        (``formhp_peer_vram.nvml_free_mib``, the household's existing reading place; the host card falls back to ``mem_get_info``) less the account's hard floor. None = not readable
        (the caller keeps its own figure). Never negative. Never raises."""
        try:
            a = _CARDS.get(int(card))
            floor = float(a.snapshot.hard_floor_mib) if a is not None else float(NEAR_OOM_MIB)
            live = None
            if a is not None and int(card) in _V100:
                # a V100 has no uuid_h and the host's 595 NVML does not see the 580 cards: its live figure is the planning event's vramask ask (``_v100_refresh``), kept with its time
                sn = a.snapshot
                if sn.live_free_mib is not None and (a.clock() - float(sn.live_free_t)) <= FREE_FRESH_S:
                    return max(0.0, float(sn.live_free_mib) - floor) if sn.live_free_mib >= 0.0 else 0.0
                return 0.0 if sn.live_free_mib is not None else None
            try:
                from flliper.srt import formhp_peer_vram as _pv

                live = _pv.nvml_free_mib(int(card)) if hasattr(_pv, "nvml_free_mib") else None
            except Exception:  # noqa: BLE001
                live = None
            if live is None and int(card) == 0:
                from flliper.srt import formhp_vram_mapper as _vm   # formhp-vram-mapper-1110: the one reading place

                live = _vm.frei(0, "live_cap")
            return None if live is None else max(0.0, float(live) - floor)
        except Exception:  # noqa: BLE001
            return None

    def live_cap_fresh(self, card: int = 0) -> bool:
        """formhp-placer-1113 ZP10B5: is :meth:`live_cap_mib` of ``card`` a real reading? A V100's figure is the planning event's vramask ask and ages out after ``FREE_FRESH_S`` -- ``live_cap_mib``
        then answers 0.0 (the conservative figure for a booking), which is NOT "no room" for a caller that only sizes a plan's staging cap (it must read it as "not readable"). False only for a V100
        whose reading is missing, unreadable (-1) or older than ``FREE_FRESH_S``; True for every other card. Never raises."""
        try:
            a = _CARDS.get(int(card))
            if a is None or int(card) not in _V100:
                return True
            sn = a.snapshot
            return bool(sn.live_free_mib is not None and sn.live_free_mib >= 0.0 and (a.clock() - float(sn.live_free_t)) <= FREE_FRESH_S)
        except Exception:  # noqa: BLE001
            return True

    def seat_booked_mib(self, card: int = 0) -> float:
        return float(self._seat_mib.get(int(card), 0.0))

    def seat_book(self, ask: "SeatAsk") -> "SeatGrant":
        """EVENT: a request is admitted and needs seats (O(1); the lock only non-blocking, a busy lock answers from the mirror and books nothing).
        1. the need fits in the free VRAM over the plan line -> booked, no price. 2. the seat number <= ``ask.base`` (Bestandsschutz: what runs today runs
        on) -> booked, the victims named (their price is named, not decisive). 3. a seat above the base: booked only when the measured gain (DSTEP eff per
        bs) exceeds the measured price (S4 out + back + cold); an unmeasured T(n_new) is booked as an EXPLORATION only while a request waits and the
        victims' price is measured (the next windows of that bs are the measurement). 4. else the request WAITS (per event, never a clock).
        Hard are only the near-OOM floor and the user reserve (both inside the account's measured free)."""
        self._count("seat_book")
        a = _CARDS.get(0)
        need = float(sum(float(v) for v in ask.mib.values()))
        before = self.brief()
        fresh0 = a is not None and self._fresh(a)   # formhp-sitze2-1111: freshness is decided AT EVENT START, BEFORE every measurement of this event -- a slow first probe (torch import) must not age a fresh snapshot out of its own event
        probe_phys: Optional[float] = None          # formhp-sitze2-1111: MiB over the driver-room floor line MEASURED in THIS event (None = this event measured nothing)
        free_over = float(a.snapshot.free_above_plan()) if fresh0 else None
        hard_from_probe = False   # formhp-sitze2x-1111 hard-line: priority for hard_over -- event probe > driver's live reading > mirror
        try:   # the HARD arm decides the map-up wait (the ~1 GB plan line is a plan target, never a runtime gate). The mirror's hard figure as the base;
            # the event's probe and the driver's live reading override it below. None = unreadable -> the wait decision falls back to free_over (OOM-safe, as before).
            hard_over = float(a.snapshot.free_above_hard()) if fresh0 else None
        except Exception:  # noqa: BLE001
            hard_over = None
        if a is not None and surplus_on():
            # formhp-surplus3-1109 (delta review A1): the seat's "free over the plan line" is MEASURED at this event, like the surplus event's -- the mirror is up to FREE_FRESH_S old and F2 does not
            # write it, so after a growth it still shows the bytes the ceiling took (the seat then found the driver empty: DRVROOM REFUSED / MAP FAILED). No measurement: the mirror as before.
            try:
                _m = (self.surplus_probe if self.surplus_probe is not None else default_surplus_probe)()
            except Exception:  # noqa: BLE001
                _m = None
            _held = 0.0
            if _m:
                free_over = line_margin_mib(_m, float(a.snapshot.plan_line_mib))
                try:   # formhp-sitze2x-1111 hard-line: the hard arm of the SAME probe (chunk_fit's avail already carries ceiling_mapup_pending_bytes). One reading, no second measurement.
                    hard_over = float(line_arms_mib(_m, float(a.snapshot.plan_line_mib))[1])
                    hard_from_probe = True
                    probe_phys = hard_over   # formhp-sitze2-1111: the floor-line arm of THIS measurement -- the figure a stale snapshot cannot offer
                except Exception:  # noqa: BLE001
                    pass
                try:   # the same held-back bytes as the surplus event (review R6): the plan's KV-top booking not yet used
                    _ex = self._surplus_ex()
                    _held = float(_ex.kv_top_unmapped_bytes()) / MIB if _ex is not None and hasattr(_ex, "kv_top_unmapped_bytes") else 0.0
                    free_over -= _held
                    hard_over -= _held   # formhp-sitze2x-1111 hard-line: the same KV-top hold-back belongs on the hard arm too
                    if probe_phys is not None:
                        probe_phys -= _held
                except Exception:  # noqa: BLE001
                    pass
        no_place, moving = 0, ""
        live_cap = None
        if a is not None and not ask.hold:
            # formhp-roomoom-1110: the seat's bytes are on the card AT this event -- never counted beyond the driver's live free less the hard floor (per card of the ask)
            caps = [self.live_cap_mib(int(c)) for c in ask.mib if float(ask.mib[c]) > 0.0]
            caps = [c for c in caps if c is not None]
            if caps and not hard_from_probe:   # formhp-sitze2x-1111 hard-line: without the event's probe the driver's LIVE reading (already taken here for the roomoom cap) leads the hard arm
                hard_over = min(caps)
            if caps and free_over is not None and need > 0.0 and min(caps) < free_over:
                live_cap = min(caps)
                free_over = live_cap
        give_refused_mapup = False
        give_refused_flip = False
        give_refused_note = ""
        self._seat_give_wait = False                   # (336) True while the LAST seat answer was the wait for a refused give (formhp_seats re-asks per tick)
        if a is not None and free_over is not None and need > free_over and surplus_on():
            # formhp-surplus-1109 F2 (Abgabe zuerst; closes seats-umsetzung §9.5): rows the surplus grew are the seat's first source -- the ceiling comes down BEFORE the seat
            # map finds no free VRAM ("MAP FAILED"); the victims below are only what the grown rows did not carry
            lack = need - max(0.0, free_over)
            if ask.short is not None and float(ask.short) < lack and self._decodes_now():
                # qwen-1224 (the plan line is no gate at run time): beside a decode the experts give what the CARD lacks, not what the plan line would like. Start 16f, 24.12.2026:
                # 249 MiB were missing, 702 were asked for -- 288 experts were to move where 96 do
                lack = float(ask.short)
            no_place = self._victims_without_place(lack) if int(ask.n_want) > int(ask.base) and lack > 0.0 else 0
            moving = self._experts_move_first(lack + (SEAT_LACK_MARGIN_MIB if lack > 0.0 else 0.0), ask) if not no_place else ""
            gives = lack > 0.0 and not no_place and not moving
            if not gives:
                self._give_last = ("seat_book", 0.0, "")                       # (nothing was asked of the experts here: an older give's refusal is no answer to this seat)
            free_over = self._give_ceiling(a, lack, free_over, "seat_book") if gives else free_over
            if gives and float((self._give_last or ("", 0.0, ""))[1]) > 0.0:
                # qwen-sitzraum-1223 (device 23.12., 2639e5248a): "surplus_to_experts quelle=seat_book entscheidung=abgegeben gegeben=868 MiB", and in the same answer "702 MiB passen
                # nicht in das chunk-fit avail (0 MiB über dem Boden)": the figure was the one from BEFORE the give. Nobody asked again for 17 s, the bytes lay there (the experts take no
                # place back while a seat waits). What the experts just gave is measured again; without a measurement it stands on top of the old figure.
                fresh0, given = False, float(self._give_last[1])
                try:
                    _m2 = (self.surplus_probe if self.surplus_probe is not None else default_surplus_probe)()
                    probe_phys = float(line_arms_mib(_m2, float(a.snapshot.plan_line_mib))[1]) - _held if _m2 else max(0.0, hard_over or 0.0) + given
                except Exception:  # noqa: BLE001 -- no measurement at this event
                    probe_phys = max(0.0, hard_over or 0.0) + given
                hard_over = probe_phys
            hard_ref = max(0.0, hard_over if hard_over is not None else free_over)   # formhp-sitze2x-1111 hard-line: the HARD arm decides the wait -- the plan line stays a plan target
            # (never a runtime gate); a seat that fits under the hard floor line books even beside a running map-up. Unreadable hard figure: the free_over fallback as before.
            if moving and (ask.fits or (need <= hard_ref and not float(ask.short or 0.0) > 0.0)):      # (qwen-1224: .. and the pass behind them has its bytes too)
                moving = ""                            # the pages have their bytes without them: nobody waits for the plan line, and no expert leaves for it beside a decode
            elif moving:
                pass
            elif need > hard_ref and bool(getattr(self._surplus_ex(), "_mapup", None)):
                # formhp-sitze2x-1111 bestand-wait (hf6k: "ev=surplus_to_experts quelle=seat_book entscheidung=nicht abgegeben grund=ElasticRefused: ... a map-up to
                # 149 rows runs" beside "regel=bestand ... Opfer 704 MiB"): the give-back was refused WHILE the experts' map-up runs on the map thread (kv_elastic's ``mapup_busy``
                # refuses every ceiling change meanwhile), so nothing made the named victims free. Remembered here; the Bestandsschutz branch waits INSTEAD of booking.
                give_refused_mapup = True
            elif need > hard_ref and seat_wait_flip_on() and give_refusal_waits(str((getattr(self, "_give_last", None) or ("", 0.0, ""))[2])):
                # formhp-seatflipwait-1129 (335): the SAME hole with another refusal. Z1D91 (d8f8be0819) 29.11., a third request admitted beside two:
                # "ev=surplus_to_experts quelle=seat_book entscheidung=nicht abgegeben grund=ElasticRefused: the buffer-swap switch is published for a round head (a
                # published flip is not dropped; confirmed when the cards acked)", then "ev=seat_book n=3 bedarf={0:702} live=2 regel=bestand ... entscheidung=gebucht
                # grund=Bestandsschutz (Sitz 3 <= 6); Opfer 702 MiB", "FORMHP-SEATS MAP pair=[0] mib=1568.0" -- the pair's pages are mapped through the driver WITHOUT a
                # line check (pdflip/d_seat_vram._room_line_bytes names it) -- "PDFLIP-VRAM-PEAK ... transient_mib=14 ... card_free_start_mib=1101 card_free_mib=67",
                # "VRAMLEDGER NEAR-OOM ... CUDA free at the peak 67 MiB < 400", "VRAM-ABGLEICH card=0 buch=32003 karte=32542 diff=+539". The four other seat asks of
                # that night read "entscheidung=abgegeben gegeben=672..916 MiB" and no line fell. The flip is confirmed
                # at the next round head (a round or two; without a RUN the refused change itself asks for the IDLE ring: formhp_swap_cascade ackring-1121) -- the
                # seat waits for THAT, the seat runtime's block signature moves with the cascade's confirmed flips (formhp_seats._hold_sig_now).
                # (336) ... and with the THIRD refusal, seen with (335) in the image: Z1D94 (36d50f1f2d) "quelle=seat_book entscheidung=nicht abgegeben
                # grund=ElasticRefused: the last table record is not acked by both peers yet", "regel=bestand ... gebucht ... Opfer 702 MiB", "SEATS MAP pair=[0]
                # mib=1568.0", "PDFLIP-VRAM-PEAK ... card_free_start_mib=953 card_free_mib=243", "NEAR-OOM ... 243 MiB < 400". Every refusal that ends by itself
                # within ms to a round (``GIVE_WAIT_MARKS``) makes the seat wait; while it waits the seat runtime asks again at every cascade tick.
                give_refused_flip = True
                give_refused_note = str((getattr(self, "_give_last", None) or ("", 0.0, ""))[2])
        n_new, n_now = int(ask.n_want), int(ask.n_live)
        locked = self.lock.acquire(blocking=False) if boss_on() else False
        try:
            if ask.hold:
                # formhp-seathold-1110: the place of these seats was given by the arena (seat_hold) before the ask and the driver's free above the floor was read after it
                # (formhp_seats.SeatRuntime._warm_hold_map): nothing to decide here -- named and booked as the seats' own bytes, never as a room
                g = SeatGrant(True, n_new, 0.0, 0.0, 0.0, f"seats held for warmup: {need:.0f} MiB (the arena gave the place, seat_hold; no room, no price)", "warm-hold")
            elif free_over is not None and need <= free_over:
                g = SeatGrant(True, n_new, 0.0, 0.0, 0.0, f"{need:.0f} MiB passen in den freien VRAM ({free_over:.0f} MiB über der Planlinie)", "free")
            elif moving:
                self._count("seat_move_wait")
                g = SeatGrant(False, n_new, max(0.0, need - max(0.0, free_over or 0.0)), 0.0, 0.0,
                              f"erst umziehen, dann abgeben: {moving} -- der Sitz wartet, bis in den {need:.0f} MiB niemand mehr steht, kein Experte antwortet dafür von der CPU", "umzug")
            else:
                victims = max(0.0, need - max(0.0, free_over or 0.0))
                price = self._seat_price_ms(a, victims)
                if n_new <= int(ask.base):
                    if victims > 0.0 and give_refused_mapup:
                        # formhp-sitze2x-1111 bestand-wait: Bestandsschutz NAMES its victims, it does not make them free -- with the give-back refused (the experts' map-up in
                        # flight) the map job would run into the driver floor later (rc=-12). The ask waits; the seat runtime re-opens it at the map-up's END (its block signature
                        # moves with MAPUP_STATS["done"] / the ``_mapup`` read -- formhp_seats._note_block/_hold_sig_now), never a clock.
                        self._count("seat_bestand_wait_mapup")
                        g = SeatGrant(False, n_new, victims, float(price or 0.0), 0.0,
                                      f"Bestandsschutz (Sitz {n_new} <= {int(ask.base)}): Opfer {victims:.0f} MiB, das Abgeben der Experten-Zeilen ist abgelehnt "
                                      "(Experten-Map-up in Flug) -- der Sitz wartet, die Anfrage kommt am Ereignis (Map-up fertig) wieder, kein Takt", "warten")
                    elif victims > 0.0 and give_refused_flip and int(getattr(self, "_seat_give_wait_n", 0)) < seat_wait_max():
                        # formhp-seatflipwait-1129 (335)/(336): the victims are NAMED, not free -- the give-back was refused for a state that ends by itself (a
                        # stamped buffer-swap flip before its round head, a table record the peers have not acked yet; (428): any refusal of the executor but
                        # the permanent ones). Booked now, the pair's pages take what the card has left (67 / 243 / 19 MiB at the peak, above). The ask waits;
                        # the seat runtime asks again at the next cascade tick -- at most ``seat_wait_max()`` asks in a row (428).
                        self._count("seat_bestand_wait_give")
                        self._seat_give_wait = True
                        self._seat_give_wait_n = int(getattr(self, "_seat_give_wait_n", 0)) + 1
                        g = SeatGrant(False, n_new, victims, float(price or 0.0), 0.0,
                                      f"Bestandsschutz (Sitz {n_new} <= {int(ask.base)}): Opfer {victims:.0f} MiB, das Abgeben der Experten-Zeilen ist abgelehnt "
                                      f"({give_refused_note[:110]}) -- der Sitz wartet, die Anfrage kommt am naechsten Takt der Kaskade wieder (die Ablehnung endet "
                                      "von selbst: Quittung / Rundenkopf), kein Takt der Uhr", "warten")
                    else:
                        if victims > 0.0 and give_refused_flip:
                            # (428) the refusal did not end within ``seat_wait_max()`` asks: named once per run of waits, then the old answer
                            self._count("seat_bestand_wait_exhausted")
                            logger.warning("%s SEAT-GIVE-WAIT EXHAUSTED: the give-back for seat %d was refused %d time(s) in a row (%s) -- the seat is booked with "
                                           "its %.0f MiB victims NAMED, not free, as before (428); a refusal that does not end is a defect of its own (%s=%d)",
                                           MARK, n_new, int(getattr(self, "_seat_give_wait_n", 0)), give_refused_note[:160], victims, SEAT_WAIT_MAX_ENV,
                                           seat_wait_max())
                        g = SeatGrant(True, n_new, victims, float(price or 0.0), 0.0,
                                      f"Bestandsschutz (Sitz {n_new} <= {int(ask.base)}); Opfer {victims:.0f} MiB, Preis "
                                      f"{'ungemessen' if price is None else f'{price:.0f} ms'} (benannt, nicht entscheidend)", "bestand")
                else:
                    life = sorted(self._seat_life)[len(self._seat_life) // 2] if self._seat_life else None
                    tcur = self.seat_t_ms()
                    lent, free = self._eff_lent, self._eff_free
                    cold = 0.0
                    if lent and free and n_now > 0:   # review 5992667dc8 A2: an empty batch has rate 0, so its cold rate is 0 -- no invented T(0) = 1 ms
                        d = max(0.0, sorted(lent)[len(lent) // 2] - sorted(free)[len(free) // 2])
                        cold = d / max(1.0, sorted(free)[len(free) // 2]) * self.seat_tok_per_round * max(1, n_now) / max(1e-9, tcur.get(n_now, 1.0)) * 1000.0
                    gain, pr, why = seat_gain_price(n_now, n_new, tcur, self.seat_tok_per_round, price, life, cold)
                    if gain is None and pr is not None and "ungemessen" in why and ask.n_want > ask.n_live:
                        self._count("seat_explore")
                        g = SeatGrant(True, n_new, victims, float(price or 0.0), 0.0, f"Erkundung: {why}; Preis gemessen -- die ersten {WAIT_MIN_SAMPLES} "
                                      f"Fenster dieses bs sind die Messung", "erkundung")
                    elif ask.warm_hold and (gain is None or pr is None) and ask.n_want > ask.n_live:
                        # formhp-seatexplore-1110 (7xc3 restart: 231x ``regel=warten ... T(n) ungemessen``, CXXWARM never reached bs6-8, no READY): during the
                        # CXXWARM-HOLD nobody but the warm phases runs, and they are the measurement (T(n) of bs 6-8) -- a seat above the base with an unmeasured T(n) or
                        # victim price is booked as an EXPLORATION. The physical limit stays hard: the seat's bytes must fit the household's chunk-fit avail
                        # (free + cache - graph-private, under the ledger ceiling -- NOT the raw NVML value) above the near-OOM floor, else it is NOT booked and the refusal is named. Outside the HOLD this branch is never taken (the rule below as before).
                        g = self._seat_explore_hold(a, need, victims, price, gain, why, n_new, fresh0, probe_phys)
                    elif gain is not None and pr is not None and gain > pr:
                        g = SeatGrant(True, n_new, victims, float(price or 0.0), float(gain),
                                      f"Gewinn {gain:.1f} tok/s > Preis {pr:.1f} tok/s ({why})", "gewinn")
                    elif ask.n_want > ask.n_live and seat_explore_unmeasured_on():
                        # qwen-sitzraum-1223 (SCHEDULER_RULES R2; a server that does not serve at free seats is defective): a request STANDS at this seat. Gain and price are named, not
                        # decisive, as under Bestandsschutz: what holds the seat back is its bytes (``_seat_explore_hold``: free, or given by experts that all have a place on a partner card).
                        # Four times this rule kept somebody waiting beside a free seat: T(0) unmeasured (15.11.), the price unmeasured (18.11.), "explored once, then the price must be there"
                        # (23.12., two of eight waited 6 s: "T(6)=60.9 ms T(8)=39.9 ms; Preis nicht messbar"), and MEASURED: "Gewinn 94.9 <= Preis 522.7 tok/s", 32 of the 56 refused
                        # seats of 7.12.-18.12. -- half a second of expert moves set against a wait that ends only when another request does.
                        # formhp-z4seat-1115 (Z4W2, 24 x ``SEAT-PHYS wait ... Gewinn/Preis nicht belegt``, bs8 load ran as bs2 with 6 seats free): after the warm phases
                        # a FRESH boot has no T(n), no seat lifetime and no victim cost -- the refusal waited for a measurement only the seat itself makes. The rule 15.11. (a server that
                        # does not serve at free seats is defective) and the rule of 14.11. (a refusal is a booking / measurement fault: the demand is booked and carried out): the
                        # seat is EXPLORED here too, with the SAME physical limit as in the HOLD; beyond it the refusal names what still fits (fit_mib) and the seat runtime asks again with fewer pairs.
                        g = self._seat_explore_hold(a, need, victims, price, gain, why, n_new, fresh0, probe_phys, hold=False, room=bool(ask.room) and not no_place, no_place=no_place,
                                                    named="" if gain is None or pr is None else f"Gewinn {gain:.1f} <= Preis {pr:.1f} tok/s, benannt, nicht entscheidend")
                    else:
                        for c_ in sorted(ask.mib):       # review D5: 'verwerfbar' also holds here -- the card's own shadow answers before the WAIT
                            self.shadow_recall_for(int(c_), victims, why="seat_book")
                        g = SeatGrant(False, n_new, victims, float(price or 0.0), float(gain or 0.0),
                                      "Gewinn/Preis nicht belegt: " + (why if gain is None or pr is None else f"Gewinn {gain:.1f} <= Preis {pr:.1f} tok/s")
                                      + "; der Request wartet (per Ereignis)", "warten", fit_mib=self._seat_phys_fit(a, fresh0, probe_phys))
            if g.ok:  # the book is a plain dict of the scheduler thread; a busy lock (a measurement for microseconds) books the same answer
                self._seat_give_wait_n = 0             # (428) a booked seat ends the run of waits
                self._seat_move_t0 = None
                for c, m in ask.mib.items():
                    self._seat_mib[int(c)] = self._seat_mib.get(int(c), 0.0) + float(m)
                self._seat_booked_n = n_new
                if not locked:
                    self._count("seat_book_stale")
        finally:
            if locked:
                self.lock.release()
        self._count("seat_book_ok" if g.ok else "seat_wait")
        after = self.brief()
        self._boss_line("seat_book", f"n={n_new} bedarf={{{','.join(f'{int(c)}:{float(m):.0f}' for c, m in sorted(ask.mib.items()))}}} live={n_now} regel={g.rule}",
                        before, after, "gebucht" if g.ok else "wartet", g.reason + (f" [{ask.why}]" if ask.why else ""))
        return g

    def _seat_explore_hold(self, a: Optional["Haushalt"], need: float, victims: float, price: Optional[float], gain: Optional[float], why: str,
                           n_new: int, fresh: bool, probe_phys: Optional[float] = None, hold: bool = True, room: bool = False, no_place: int = 0, named: str = "") -> "SeatGrant":
        """formhp-seatexplore-1110: the seat above the base during the CXXWARM-HOLD. Booked as ``erkundung-hold`` while its bytes fit the household's chunk-fit avail
        (free + cache - graph-private, under the ledger ceiling; not the raw NVML value) above the hard (near-OOM) floor; otherwise refused (``warten``) and named. Its own effect line (``FORMHP-SEATS EXPLORE-HOLD``) and counters
        (``seat_explore_hold`` / ``seat_explore_hold_refused``): the 1st and every 16th. O(1); the caller holds the lock non-blocking as the other branches.
        formhp-sitze2-1111: ``fresh`` is the snapshot's freshness decided by the caller AT EVENT START (before this event's measurement), ``probe_phys`` the MiB over the floor line that
        THIS event's surplus measurement showed; the avail is the snapshot figure while fresh, else the measurement, else the named lack.
        qwen-sitzraum-1223 (outside the HOLD): T(n) of eight seats is measured by eight seats only, so a request that waits gets its seat unmeasured (SCHEDULER_RULES R2). Bytes that are not free
        yet are no refusal when the asker makes them itself (``room``) and every expert that goes has a free place on a partner card; ``no_place`` = how many have none: then the seat waits, no
        expert is left on the CPU tier for it (no CPU experts in the decode). ``named``: gain and price ARE measured and speak against the seat -- said in the line, no reason to wait."""
        phys = self._seat_phys_fit(a, fresh, probe_phys)   # formhp-sitze2-1111: fresh at event start -> the mirror's figure; a stale snapshot yields to this event's measurement; neither -> named as missing
        fits = phys is not None and need <= phys
        ok = fits or (room and not hold)
        ck, ckr = ("seat_explore_hold", "seat_explore_hold_refused") if hold else ("seat_explore_unmeasured", "seat_explore_unmeasured_refused")
        self._count(ck if ok else ckr)
        n = self.counters.get(ck, 0) + self.counters.get(ckr, 0)
        what = "Erkundung im CXXWARM-HOLD" if hold else f"Eine Anfrage wartet ({named})" if named else "Erkundung (T(n) / Preis ungemessen)"
        if ok:
            g = SeatGrant(True, n_new, victims, float(price or 0.0), float(gain or 0.0),
                          (f"{what}: {why}; {need:.0f} MiB passen in das chunk-fit avail ({phys:.0f} MiB über dem Boden)" if fits else
                           f"{what}: {why}; {need:.0f} MiB, frei sind {0.0 if phys is None else phys:.0f} MiB über dem Boden -- den Rest geben die kältesten Experten jeder Ebene ab, jeder hat "
                           f"einen freien Platz auf einer Partnerkarte") + ("" if named else " -- die Fenster dieses bs sind die Messung"),
                          "erkundung-hold" if hold else "anfrage" if named else "erkundung")
        else:
            g = SeatGrant(False, n_new, victims, float(price or 0.0), float(gain or 0.0),
                          f"{what} abgelehnt: {need:.0f} MiB passen nicht in das chunk-fit avail "
                          f"({'chunk-fit avail fehlt/veraltet' if phys is None else f'chunk-fit avail {phys:.0f} MiB über dem Boden'}) -- Grenze (avail = frei + Cache - graph-private, "
                          f"nach der Ledger-Decke, nicht der rohe NVML-Wert); {why}" + (f"; {no_place} der verdrängten Experten hätten keinen freien Platz auf einer Partnerkarte, die CPU "
                          f"bekommt keinen" if no_place else ""), "warten", fit_mib=None if phys is None else max(0.0, phys))
        if n <= 1 or n % 16 == 0:
            logger.info("FORMHP-SEATS %s n=%d need=%.0f MiB avail_above_hard=%s verdict=%s why=%s (formhp-seatexplore-1110 / formhp-z4seat-1115: the warm phases / the seat's own windows "
                        "are the measurement; the physical limit stays hard)", "EXPLORE-HOLD" if hold else "EXPLORE-UNMEASURED", int(n_new), float(need),
                        "-" if phys is None else f"{phys:.0f}", "gebucht" if ok else "NICHT gebucht (physische Grenze)", str(why)[:120])
        return g

    def _seat_phys_fit(self, a: Optional["Haushalt"], fresh: bool, probe_phys: Optional[float]) -> Optional[float]:
        """The MiB this event can still book physically (chunk-fit avail above the near-OOM floor, never beyond the driver's live free less the floor): the snapshot figure while it was
        fresh at event start, else THIS event's measurement, else the driver's live free alone; None = none of them (named lack). The figure a refusal names as ``SeatGrant.fit_mib`` (formhp-sitze2-1111, formhp-z4seat-1115)."""
        phys = float(a.snapshot.free_above_hard()) if a is not None and fresh else probe_phys
        lc = self.live_cap_mib(0) if a is not None else None   # formhp-roomoom-1110: never beyond the driver's live free less the floor, read at this event
        if lc is not None:
            phys = lc if phys is None else min(phys, lc)       # qwen-sitzraum-1223: the driver's own reading IS a measurement of this event -- no snapshot is no reason to refuse
        return None if phys is None else max(0.0, float(phys))

    def _seat_price_ms(self, a: Optional["Haushalt"], victims_mib: float) -> Optional[float]:
        """out + back ms of the 5090 expert victims a seat's bytes displace (S4's measured per-destination cost x the measured back ratio); None = unmeasured."""
        try:
            if a is None or victims_mib <= 0:
                return 0.0
            mm = float(a.snapshot.move_mib)
            if mm <= 0:
                return None
            moves = int(math.ceil(victims_mib / mm))
            cost = self._victim_cost(moves, [(-1, moves)])
            if cost is None and a.move_measured():
                # formhp-z4seat-1115 (review, A6): the CPU line needs RELOC_FIT_MIN_JOBS PURE CPU jobs and none exists while partner places are free (Z4W2: 0 CPU-only relocation jobs
                # in 102 ``ev=relocation``), so the price stayed None for ever. The household's measured job cost line over ALL relocation jobs (``move_cost``: fixed + moves x ms/move,
                # least squares over the last jobs) is a measurement too -- used only where the destination's own line is missing.
                cost = (float(a.move_cost(float(moves))[0]), "job cost line (all destinations)")
            if cost is None:
                return None
            return float(cost[0]) * (1.0 + self._back_ratio())
        except Exception:  # noqa: BLE001
            return None

    def seat_hold_stays(self, back_mib: float) -> float:
        """qwen-1224: ``back_mib`` of the arena's place for seats could go back to the experts. -> how much of it stays: as long as the card would have less over its hard line than the next pair with the smallest
        pass behind it, or the next small pass, will ask for (the item :meth:`_next_pass_item`, which every growth of the experts leaves as well). Then nobody has to leave when the next session comes.

        WHAT IT COSTS a single session: 14 of 139 levels, 672 experts, 3 of 100 lookups by the learned heat; its round took 14.32 ms with 126 rows a layer and 14.17 with 132 (16f), 13.46 with 127 (16e).
        0.0 = all of it may go. Never raises."""
        try:
            ex, a, back = self._surplus_ex(), _CARDS.get(0), max(0.0, float(back_mib))
            if back <= 0.0 or a is None or ex is None or not refill_hard_line_on() or self._pf2b_rows or self._pf2b_swap_holds:
                return 0.0
            m = (self.surplus_probe if self.surplus_probe is not None else _probe_without_a_question)()
            if not m:
                return 0.0
            over = line_arms_mib(m, float(a.snapshot.plan_line_mib))[1] - (float(ex.kv_top_unmapped_bytes()) / MIB if hasattr(ex, "kv_top_unmapped_bytes") else 0.0)
            item, words = self._next_pass_item(ex, over)
            stays = min(back, max(0.0, back - max(0.0, over - item))) if item > 0.0 else 0.0
            if stays > 0.0:
                _LOG.emit(f"{MARK} card=0 ev=seat_hold entscheidung=bleibt gegeben={back - stays:.0f} MiB von {back:.0f} grund=über der harten Linie sind {over:.0f} MiB,{words}: der Platz des nächsten Sitzpaars und "
                          "des nächsten kleinen Durchgangs geht nicht an die Experten")
                self.konto_line(0, "Platz des nächsten Sitzpaars gehalten")
            return stays
        except Exception as exc:  # noqa: BLE001 -- the place goes back as before
            self.instrument_error("Hauptverteiler.seat_hold_stays", exc)
            return 0.0

    def seat_hold_note(self, held_mib: float, why: str) -> None:
        """formhp-seathold-1110: the boot's seats held for the warm phases changed to ``held_mib`` (the arena's ``seat_hold``): the named post "seats held for warmup" (one
        line, a display post of card 0, never part of the room mirror)."""
        before = self.brief()
        self._count("seat_hold_note")
        self._seat_held_mib = max(0.0, float(held_mib))
        self._boss_line("seat_hold", f"held={self._seat_held_mib:.0f} MiB", before, self.brief(), "gehalten" if self._seat_held_mib > 0 else "freigegeben",
                        f"seats held for warmup (arena seat_hold, kein Raum-Posten): {why}")

    def seat_return(self, n_after: int, why: str, mib: Optional[Mapping[int, float]] = None) -> None:
        """EVENT: the seats' pages were UNMAPPED (the end fence passed; the map thread reported) -- the bytes leave the seat account and are free for
        ``redistribute``. A failed map gives its booking back the same way (``why`` names it)."""
        self._count("seat_return")
        before = ""
        try:
            before = self.brief()
        finally:                                        # (the bytes are off the account, whatever the line about them comes to)
            for c, m in (mib or {}).items():
                self._seat_mib[int(c)] = max(0.0, self._seat_mib.get(int(c), 0.0) - float(m))
            self._seat_booked_n = int(n_after)
        self._boss_line("seat_return", f"n={int(n_after)} zurück={{{','.join(f'{int(c)}:{float(m):.0f}' for c, m in sorted((mib or {}).items()))}}}", before, self.brief(),
                        "zurückgegeben", why)

    def seat_release(self, ask: "SeatReleaseAsk") -> "SeatRelease":
        """EVENT: a request ended (or the map thread found a pair stranded by an id): the DECISION whether a seat pair is given back, and whether a live request is
        compacted down to make that possible, is made HERE (the single memory distributor decides; the seat runtime only executes). Rule:
        the pairs the live seats do not need go back -- their VRAM is what the experts get (``redistribute`` right
        after the unmap) -- measured against the driver's free VRAM at this event; ``blocked`` (a live request holds a row / id above the target) orders the compaction.
        Nothing is released that a live seat needs (``need_pairs`` is geometry, not policy). O(1), never blocks."""
        _placer_event("seat")   # formhp-placer-1113
        self._count("seat_release")
        a = _CARDS.get(0)
        before = self.brief()
        mapped, need = int(ask.mapped_pairs), int(ask.need_pairs)
        per_pair = float(sum(float(v) for v in ask.pair_mib.values()))
        if mapped <= need:
            g = SeatRelease(mapped, False, f"{mapped} Paare gemappt, {int(ask.n_live)} lebende Sitze brauchen {need}: nichts frei", "nichts", ask.driver_free_mib)
        else:
            give = (mapped - need) * per_pair
            free_after = None if ask.driver_free_mib is None else float(ask.driver_free_mib) + give
            plan = f", frei über der Planlinie {a.snapshot.free_above_plan():.0f} MiB" if a is not None and self._fresh(a) else ""
            g = SeatRelease(need, bool(ask.blocked), f"{mapped - need} Paar(e) = {give:.0f} MiB unbenutzt ({int(ask.n_live)} lebende Sitze brauchen {need}); Treiber-frei "
                            f"{'?' if ask.driver_free_mib is None else f'{float(ask.driver_free_mib):.0f}'} -> {'?' if free_after is None else f'{free_after:.0f}'} MiB{plan}; "
                            f"{'verdichten: eine lebende Zeile / ID liegt über dem Ziel' if ask.blocked else 'nichts im Weg'}", "frei", free_after)
            self._count("seat_release_compact" if ask.blocked else "seat_release_free")
        self._boss_line("seat_release", f"live={int(ask.n_live)} gemappt={mapped} brauchen={need} regel={g.rule} verdichten={int(g.compact)}", before, self.brief(),
                        "freigegeben" if g.rule == "frei" else "gehalten", g.why + (f" [{ask.why}]" if ask.why else ""))
        return g

    def redistribute(self, cards: Any, why: str, returned_mib: Optional[Mapping[int, float]] = None) -> Dict[str, float]:
        """EVENT: bytes are PHYSICALLY free (a seat pair unmapped after its fence; the PF2b episode end). Order: (1) the waiting seat asks (FIFO: each waiter is asked
        again -- it books or waits), (2) the experts get it back: ``victim_return`` (the room's lent expert rows come home NOW, not at the next tick; the default
        ``_room_return`` is the KV elastic's own hand-back primitive ``set_transient``), (3) the rest is free over the plan line. Switch ``FLLIPER_FORMHP_PF2B_REST``
        (default ON): off = only the seat waiters. One line per card: ``zurück vergeben={sitze, experten} rest``; FEATURE-EFFECT ``pf2b-rest``."""
        t0 = time.perf_counter()
        self._count("redistribute")
        out: Dict[str, float] = {"sitze": 0.0, "experten": 0.0, "rest": 0.0}
        fn = self.victim_return if self.victim_return is not None else (self._room_return if rest_on() else None)
        for c in sorted(set(int(x) for x in cards)):
            back = float((returned_mib or {}).get(c, 0.0))
            before = self.brief()
            to_seats = 0.0
            # review M1: the waiters are PERMANENT subscribers (the seat runtime registers once): they are asked at every redistribute, never consumed; only for card 0
            # (the seats' bytes are the 5090's) -- ``to_seats`` is what a waiting ask will take (counted when the waiter says it waits)
            for w in (list(self.seat_waiters) if c == 0 else ()):
                try:
                    to_seats += float(w(c) or 0.0)
                except Exception:  # noqa: BLE001 -- a waiter that fails is asked again at the next event
                    self._count("seat_waiter_error")
            to_exp, note = 0.0, ""
            if fn is not None and back - to_seats > 0:
                try:
                    got = fn(c, back - to_seats)
                    to_exp, note = (float(got[0] or 0.0), str(got[1])) if isinstance(got, tuple) else (float(got or 0.0), "")
                except Exception as exc:  # noqa: BLE001 -- named in the line, counted: the bytes stay free over the plan line
                    to_exp, note = 0.0, f"{type(exc).__name__}: {exc}"
                if to_exp <= 0.0 and note:
                    self._rest["withheld"] += 1
            rest = max(0.0, back - to_seats - to_exp)
            if int(c) == 0 and surplus_on():
                # formhp-surplus-1109 F2 (3): what neither a waiter nor the room's rows took -- and any measured surplus over the plan line -- grows the experts
                self.surplus_event(f"redistribute:{why}", why="rest %.0f MiB" % rest)
            ms = (time.perf_counter() - t0) * 1e3
            r = self._rest
            r["returned_mib"] += back
            r["to_seats_mib"] += to_seats
            r["regranted_mib"] += to_exp
            r["left_mib"] += rest
            r["regrant_ms"].append(ms)
            del r["regrant_ms"][: max(0, len(r["regrant_ms"]) - 64)]
            out["sitze"] += to_seats
            out["experten"] += to_exp
            out["rest"] += rest
            self._boss_line("redistribute", f"quelle={why} karte={c} zurück={back:.0f} MiB vergeben={{sitze:{to_seats:.0f},experten:{to_exp:.0f}}} rest={rest:.0f} "
                            f"ms={ms:.2f}", before, self.brief(), "vergeben" if (to_seats + to_exp) > 0 else "frei über der Planlinie",
                            ("Sitzanfragen zuerst, dann die Experten-Zeilen zurück, der Rest bleibt frei" + (f" [{note}]" if note else "")) if fn is not None
                            else "Sitzanfragen zuerst; Experten-Rückzug AUS (FLLIPER_FORMHP_PF2B_REST=0), der Rest bleibt frei über der Planlinie")
        return out

    # -- formhp-verein-1111 (review BLOCK on b8523db66b, point 1/2): who really blocks the refill ------------------------------------------------
    def seat_waiting(self) -> bool:
        """A seat ask the Hauptverteiler REFUSED is waiting for bytes (``SeatRuntime._blocked_n`` > 0). The seat runtime registers ``rt._waiter`` as a PERMANENT subscriber of
        ``redistribute`` the moment it engages (formhp_seats.install), so ``bool(self.seat_waiters)`` is true for the whole life of the seats -- int11b 11:31..11:33: 12 refusals in
        60 s, 0 growth, 8.6 GiB free. Only a subscriber whose ask is blocked counts as a waiter. A subscriber that is no seat runtime (a plain callable: tests, a double) is read as
        waiting, as before. O(1), never raises."""
        try:
            for w in list(self.seat_waiters):
                owner = getattr(w, "__self__", None)
                blocked = getattr(owner, "_blocked_n", None) if owner is not None else None
                if blocked is None or blocked:
                    return True
                rest = getattr(owner, "rest_wanted", None)      # pd-v100 1223: a wish served in part, its rest is asked for with the next iteration
                if callable(rest) and rest():
                    return True
        except Exception:  # noqa: BLE001 -- doubt = a waiter (the OOM-safe direction)
            return True
        return False

    def seat_serving(self) -> bool:
        """A seat MAP job is in flight right now (``SeatRuntime.map_pending``: inflight kind 'map'): its pages are being created -- the refill must not grow into the bytes it
        booked (the lendmapup class). O(1), never raises; a subscriber without ``map_pending`` is not serving."""
        try:
            for w in list(self.seat_waiters):
                owner = getattr(w, "__self__", None)
                mp = getattr(owner, "map_pending", None) if owner is not None else None
                if callable(mp) and mp():
                    return True
        except Exception:  # noqa: BLE001 -- doubt = serving (the OOM-safe direction)
            return True
        return False

    # -- formhp-surplus-1109 F2: the measured surplus over the plan line goes to the experts, at EVENTS only ----------------------------------------------
    def _alias_held_mib(self) -> Optional[float]:
        """formhp-pf2b-physroom-1125 (181): MiB of the 5090's lent room that are alias-HELD cells at this moment (``ArenaRows.alias_held_bytes``);
        None = unknown (no arena / the switch ``FLLIPER_FORMHP_PF2B_PHYS_ROOM=0``): the net sizing takes the whole room, as before."""
        try:
            if str(os.environ.get("FLLIPER_FORMHP_PF2B_PHYS_ROOM", "1") or "1").strip().lower() in ("0", "false", "no", "off"):
                return None
            fn = getattr(getattr(self._surplus_ex(), "arena", None), "alias_held_bytes", None)
            return float(int(fn())) / float(1 << 20) if callable(fn) else None
        except Exception:  # noqa: BLE001 -- unreadable = unknown
            return None

    def _surplus_ex(self) -> Any:
        if self.surplus_exec is not None:
            return self.surplus_exec
        try:
            from flliper.srt import formhp_kv_elastic as _fke

            return _fke.installed()
        except Exception:  # noqa: BLE001
            return None

    def surplus_event(self, source: str, why: str = "") -> Optional[Dict[str, float]]:
        """EVENT (prefill end = pass_end, a give-back landed = room_landed / the commit of its map-up = ``mapup-commit``, episode end / regions return / seat release = redistribute, REBOOK -- never a clock;
        ``swap_commit`` / ``request_end`` have no caller in operation and are no sources): the 5090's free VRAM
        over the plan line becomes expert rows -- ``HostKvElastic.grow_ceiling`` raises the arena's ceiling by whole levels and the stage machinery maps them up
        (Map-Faden, commit at the round boundary) and fills them with the hottest CPU experts (RING-BACK / fill_free). The decision is O(1) on the mirror; it
        grows ONLY when nothing else owns the bytes: no pass in use, no room lent or standing, no seat waiter, no open room request, a fresh measurement
        (stale: nothing grows -- the OOM-safe direction). A running side transient counts off (a resting staging does not: the plan line covers transients, the
        soft band below it catches peaks, rule 24.10.). Giving it up has priority: a pass / a seat takes the rows back through ``shrink_ceiling`` / the room.
        Switch ``FLLIPER_FORMHP_SURPLUS_EXPERTS`` (default ON). -> {surplus, grown, ...} or None (switched off / re-entered). Never raises."""
        if not surplus_on() or not boss_on() or self._surplus_busy:
            return None
        self._surplus_busy = True
        self._surplus_t0 = time.perf_counter()
        try:
            if self._pf2b_want:
                self._serve_rows_wants(str(source))
            r = self._grow_experts(0, str(source), str(why))
            for c in sorted(k for k in _CARDS if int(k) != 0):   # formhp-roomoom-1110 3b: the partners' idle surplus is measured and named at the same event
                self._grow_experts(int(c), str(source), str(why))
            return r
        except Exception as exc:  # noqa: BLE001 -- an instrument / the bytes stay free
            self.instrument_error("Hauptverteiler.surplus_event", exc)
            return None
        finally:
            self._surplus_busy = False

    def host_home_possible(self, request: bool = False) -> bool:
        """formhp-vahead-1110 (B): "the CPU only when no card in the chain has room" -- does the 5090 itself have a home for one more row? A ring job that must park a coldest 5090 expert asks
        BEFORE it chooses the CPU row: True = the surplus can take a whole level over the plan line right now (virtual rows left above the ceiling, a fresh mirror reading over the
        line by at least one level, no pass in use / room standing / seat waiter / open room request, no transient). A HINT from the mirror (O(1), no measurement, nothing grows here): the
        decision stays here -- ``request=True`` has the surplus event delivered at the KV tick (the executor's ``_surplus_due``, the mechanism of every blocked event), where ``_grow_experts``
        measures and grows or says why not. Never raises; any doubt = False (the ring parks as before)."""
        try:
            if not surplus_on() or not boss_on():
                return False
            a = _CARDS.get(0)
            ex = self._surplus_ex()
            if a is None or ex is None or not hasattr(ex, "grow_ceiling") or not hasattr(ex, "ceiling_room_mib") or not hasattr(ex, "level_mib"):
                return False
            lv = float(ex.level_mib())
            if lv <= 0.0 or float(ex.ceiling_room_mib()) < lv:
                return False
            if a.state in (IN_USE, STANDING) or int(getattr(ex, "transient", 0) or 0) > 0 or self.seat_waiting() or self.seat_serving() or a._wait_ep is not None:
                return False
            s = a.snapshot
            if (a.clock() - float(s.free_t)) > FREE_FRESH_S or float(s.free_mib) - float(s.plan_line_mib) < lv:
                return False
            if request:
                try:
                    ex._surplus_due = "ring-park"
                except Exception:  # noqa: BLE001
                    pass
            return True
        except Exception:  # noqa: BLE001 -- the ring parks as before
            return False

    def _next_pass_item(self, ex: Any, spare_mib: float) -> Tuple[float, str]:
        """qwen-1224 (FORMHP-SMALL-PASS-ROOM): the Posten ``kleiner_durchgang`` -> (MiB, its words for the line). ``spare_mib`` = what the card has over its hard line. The planner's price of the next small pass
        (formhp_chunk_fit.small_pass_room_mib), so that it finds its bytes instead of taking expert rows back in front of itself; less what the experts need here that have no home on a partner card (
        who makes room for it goes to the 3080s and the V100s, never to the CPU; where those are full the item gets smaller). Booked for the account's table. Never raises."""
        want, homeless, pages = 0.0, 0, 0.0
        try:
            cf = sys.modules.get("flliper.srt.formhp_chunk_fit")
            want = float(cf.small_pass_room_mib()) if cf is not None else 0.0
            pair = getattr(sys.modules.get("flliper.srt.formhp_seats"), "next_pair_mib", None)
            if want > 0.0 and callable(pair):                                                  # qwen-1224: ... or the next session's seats and its first pass, whichever is more (one of them at a time)
                pages, behind = (float(x) for x in pair())
                want = max(want, pages + behind if pages > 0.0 else 0.0)
            if want > 0.0 and spare_mib > 0.0 and hasattr(ex, "levels_without_a_place"):
                homeless = int(ex.levels_without_a_place())
            mib = min(want, max(0.0, float(spare_mib) - (homeless * float(ex.level_mib()) if homeless else 0.0)))
        except Exception as exc:  # noqa: BLE001 -- the surplus as before
            self.instrument_error("Hauptverteiler._next_pass_item", exc)
            want = mib = pages = 0.0
        self._next_pass[0], self._next_pair[0] = mib, pages
        lv = float(ex.level_mib()) if hasattr(ex, "level_mib") else 0.0
        self._nq_want, self._nq_due = want, f"{want - mib:.0f} MiB fehlen von {want:.0f}" if lv > 0.0 and want - mib >= lv else ""      # a whole level: the price itself moves by most of one from pass to pass (:meth:`next_question_tick` sees to it)
        return mib, "" if want <= 0.0 else (f" {NEXT_PASS}={mib:.0f}" + (f"(von {want:.0f})" if mib < want else "") + (f" davon_{NEXT_PAIR}={min(mib, pages):.0f}" if pages > 0.0 else "")
                                            + (f" ohne_partnerplatz={homeless}_Ebenen" if homeless else ""))

    def room_back_keeps(self, ex: Any) -> float:
        """qwen-1224: a room's loan goes back to the expert rows. If the next short question would not find its bytes then (the item ``kleiner_durchgang``), what is missing stays with the item: whole
        levels of the lent rows, which nobody has to leave for it, and the ceiling comes down by them. Else the experts stood where they stood before, the next question borrowed the same rows again, and so on
        (start 16, 24.12.2026: 17 of 17 questions, 1 532 MiB each time). Measured as a growth is (the hard line, what is booked); that one leaves the item too and takes whole levels only, so the
        level this rounds up to stays where it is. -> MiB that stay."""
        lv = float(ex.level_mib()) if hasattr(ex, "level_mib") else 0.0
        a = _CARDS.get(0)
        if a is None or lv <= 0.0 or not hasattr(ex, "keep_lent") or not refill_hard_line_on() or self.seat_waiting() or self.seat_serving() or self._pf2b_rows or self._pf2b_swap_holds:
            return 0.0
        m = (self.surplus_probe if self.surplus_probe is not None else _probe_without_a_question)()
        if not m:
            return 0.0
        over = line_arms_mib(m, float(a.snapshot.plan_line_mib))[1] - (float(ex.kv_top_unmapped_bytes()) / MIB if hasattr(ex, "kv_top_unmapped_bytes") else 0.0)
        item, words = self._next_pass_item(ex, over)
        back = float(ex.room_rows_mib())                                                   # what the experts would take back: whole levels, more than the loan was booked with
        short = item - (over - back)
        kept = float(ex.keep_lent(int(-(-short // lv)))) if item > 0.0 and short > 0.0 else 0.0
        if kept > 0.0:
            self.surplus_given(kept, "room-back")
            _LOG.emit(f"{MARK} card=0 ev=surplus_to_experts quelle=room-back entscheidung=bleibt frei gegeben={kept:.0f} MiB von {back:.0f} verliehenen k_cap={int(getattr(ex.arena, 'k_cap', 0))} "
                      f"grund=über der harten Linie blieben sonst {over - back:.0f} MiB,{words}")
        return kept

    def next_question_tick(self, waits: bool = False) -> float:
        """qwen-1224 (FORMHP-NEXT-QUESTION): the item ``kleiner_durchgang`` is short of its bytes, nobody waits for a pass now: the 5090 gives them, for good, before the next question comes and borrows them.

        WHY (start 16g2, 7a43071145, 24.12.2026). Until now the item could only keep what lay free already: growth leaves it out, a loan that goes back leaves whole levels -- of the rows the driver has. The rows a loan
        lent to the pass pool (``alias_held_bytes``) are none of those, so with eight sessions the item stood at 0 to 149 of 1 110 MiB, nearly every short question borrowed 762 or twice 762 MiB (some 140
        loans, 112 to 520 ms each on the scheduler thread, every session standing with it), and a wider item (FLLIPER_FORMHP_SMALL_PASS_ROWS) would never have come about.

        HOW: from the KV tick, outside a RUN, never in front of a waiting question, four times a second at the most. Whole levels off the ceiling, no more than have a free place on a partner card in their layer
        (never the CPU for it); the experts that stand there move first, the 5090 answers for them until they are there (``clear_rows_for``), so the give itself demotes nobody beside a decode. One reading of the
        card a try; nothing due = one attribute read. -> MiB given."""
        if not self._nq_due:
            return 0.0
        now = time.monotonic()
        if waits or now < self._nq_at:
            return 0.0
        self._nq_at = now + NEXT_QUESTION_EVERY_S
        try:
            ex, a = self._surplus_ex(), _CARDS.get(0)
            lv = float(ex.level_mib()) if ex is not None and hasattr(ex, "level_mib") else 0.0
            up = int(getattr(ex.arena, "k_cap", 0)) - int(getattr(ex.arena, "slots_boot", 0)) if lv > 0.0 else 0
            if not next_question_on() or a is None or up <= 0 or not refill_hard_line_on():
                self._nq_due = ""
                return 0.0
            if (a.state in (IN_USE, STANDING) or int(getattr(ex, "transient", 0) or 0) > 0 or a._wait_ep is not None or self.seat_waiting() or self.seat_serving() or self._pf2b_rows or self._pf2b_swap_holds
                    or (hasattr(ex, "surplus_blocked") and ex.surplus_blocked()) or ex.mapup_busy()):
                return 0.0                                                     # somebody has the room or the rows are on their way: their end is the next look
            m = (self.surplus_probe if self.surplus_probe is not None else _probe_without_a_question)()
            if not m:
                return 0.0
            over = line_arms_mib(m, float(a.snapshot.plan_line_mib))[1] - (float(ex.kv_top_unmapped_bytes()) / MIB if hasattr(ex, "kv_top_unmapped_bytes") else 0.0)
            self._next_pass_item(ex, over)                                     # (``_nq_want`` and ``_nq_due`` anew)
            short = self._nq_want - over
            n = min(up, int(-(-short // lv))) if short >= lv else 0
            homes = getattr(ex, "victims_without_place", None)
            while n > 0 and callable(homes) and int(homes(n * lv)) > 0:
                n -= 1
            if n <= 0:
                if self._nq_due:
                    self._surplus_say(f"{MARK} card=0 ev=surplus_to_experts quelle=naechste-frage entscheidung=nicht abgegeben grund={self._nq_due}, kein freier Platz auf einer Partnerkarte für eine Ebene", "nq:platz")
                self._nq_due, self._nq_move_t0 = "", None
                return 0.0
            fn = getattr(ex, "clear_rows_for", None)
            state, why = fn(n * lv) if callable(fn) else ("ready", "")
            if state == "moving":
                self._nq_move_t0 = now if self._nq_move_t0 is None else self._nq_move_t0
                if now - self._nq_move_t0 <= NEXT_QUESTION_MOVE_S:
                    return 0.0
                self._count("next_question_move_late")
            self._nq_move_t0 = None
            if state != "ready":
                self._surplus_say(f"{MARK} card=0 ev=surplus_to_experts quelle=naechste-frage entscheidung=nicht abgegeben grund={state}: {why}", "nq:" + str(state))
                self._nq_due = ""                                              # the next event that finds the item short asks again
                return 0.0
            given = self._give_ceiling(a, n * lv, 0.0, "naechste-frage")
            self._count("next_question_gives")
            self._nq_due = "" if given > 0.0 else self._nq_due
            return given
        except Exception as exc:  # noqa: BLE001 -- the question borrows, as before
            self.instrument_error("Hauptverteiler.next_question_tick", exc)
            self._nq_due, self._nq_move_t0 = "", None
            return 0.0

    def _surplus_ms(self) -> float:
        """The event's own duration so far (ms): in every ``ev=surplus_to_experts`` line (delta review D1: the household's Python is measured where it runs)."""
        return (time.perf_counter() - float(getattr(self, "_surplus_t0", time.perf_counter()))) * 1e3

    def _surplus_say(self, line: str, key: str, card: int = 0) -> None:
        """A line only when the decision changed (the same refusal at every event is one line, not a flood). formhp-roomoom-1110 (review 36da3d08c0): ONE key per card -- the 5090 and
        the partners are visited at every event; a single shared key flipped between them and re-said every line (a log flood)."""
        if int(card) == 0:
            if key != self._surplus_said:
                self._surplus_said = key
                _LOG.emit(line)
            return
        said = self._surplus_said_by_card
        if key != said.get(int(card)):
            said[int(card)] = key
            _LOG.emit(line)

    def _grow_experts(self, card: int, source: str, why: str, cap_mib: Optional[float] = None, pf2b_episode: Optional[int] = None, relax_state: bool = False) -> Dict[str, float]:
        """... ``cap_mib`` / ``pf2b_episode`` (formhp-pf5l2-1113): the PF2b rows booking of a FORCED episode asks the SAME decision for at most ``cap_mib`` MiB of rows and holds the fill (the new
        slots stay free for the episode's place swap, :meth:`pf2b_rows_book`). Both None = the surplus event exactly as before."""
        a = _CARDS.get(int(card))
        st = self._surplus
        if int(card) == 0:
            st["events"] += 1   # (review 36da3d08c0: the partners' visits are not events of the 5090's surplus)
        out: Dict[str, float] = {"surplus": 0.0, "grown": 0.0}
        if a is None:
            return out
        if int(card) != 0:
            return self._peer_surplus_refusal(a, int(card), source, out)
        ex = self._surplus_ex()
        s0 = a.snapshot
        head = (f"{MARK} card={int(card)} ev=surplus_to_experts quelle={source} planlinie={s0.plan_line_mib:.0f}")

        def refuse(grund: str, real: bool = True) -> Dict[str, float]:
            # ``real`` = something blocked a growth that was due (counted as grow_refused); "nothing over the plan line / no virtual row left" is no refusal, just no work
            self._last_refusal = str(grund)   # pf5l3f-1114: the rows booking reads WHY (a state reason is queued, a structural one is not)
            st["refused" if real else "idle"] = st.get("refused" if real else "idle", 0) + 1
            self._count("surplus_refused" if real else "surplus_idle")
            self._surplus_say(f"{head} dauer_ms={self._surplus_ms():.2f} entscheidung=nicht gewachsen grund={grund}", "no:" + grund.split(":")[0])
            return out

        retry = str(source).startswith("nachgeholt:")
        if not retry:
            self._refill_key = None   # a real event: the retry budget is new
            try:   # ... and so is the async-refusal count of the executor (a real event, not a chain of refusals)
                _ex0 = self._surplus_ex()
                if _ex0 is not None:
                    _ex0._ceil_retry = 0
            except Exception:  # noqa: BLE001
                pass

        def due(key: Optional[str] = None) -> None:
            # (delta review D2) a blocker whose END nobody announced (a map-up, a fill, an open return): the event is remembered once on the executor; its KV tick hands it over when the blockers are gone
            # formhp-verein-1111 (review point 4): a STANDING state (pass in use, room stood, seat waiter / serving, open room ask, refused partial) is re-tried ONCE per real event: the retry
            # that meets the same state again does not arm itself (its end is announced by the closing event: pass_end / room_landed / handback-closed / wait-closed) -- no polling per round.
            if key is not None:
                if retry and getattr(self, "_refill_key", None) == key:
                    self._count("surplus_retry_same_state")
                    return
                self._refill_key = key
            try:
                ex._surplus_due = str(source).replace("nachgeholt:", "")
            except Exception:  # noqa: BLE001
                pass

        if ex is None or not hasattr(ex, "grow_ceiling"):
            return refuse("kein KVELASTIC-Ausführer mit Ceiling")
        if cap_mib is None and pf2b_episode is None and boot_holds_surplus():
            # formhp-bootsurplus-1125 (235): the boot's warm phases still record their graphs -- the free bytes are theirs until the verdict
            # (see ``boot_holds_surplus``); remembered once, the first event after the verdict grows
            due("boot-window")
            return refuse("der Boot läuft noch (FORMHP-BOOTWINDOW steht: die Aufwärm-Aufzeichnungen brauchen den freien Speicher): der Überschuss "
                          "geht nach dem Boot-Urteil an die Experten", real=False)
        if getattr(ex, "run_owns_batch", None) is not None and ex.run_owns_batch():
            # formhp-surplus5-1110 (D1-Rest): the decode RUN owns the batch (e.g. the nopause confirm closing a return from loop_step): nothing of the household's Python runs now --
            # remembered once on the executor, delivered at the KV tick outside the RUN (the FIRST check: no measurement, no gate read inside the RUN)
            due()
            return refuse("RUN besitzt den Batch: das Ereignis wird am KV-Tick nachgeholt", real=False)
        room_left = float(ex.ceiling_room_mib()) if hasattr(ex, "ceiling_room_mib") else 0.0
        st["rows_va"] = float(int(getattr(ex.arena, "k_max", 0)) - int(getattr(ex.arena, "slots_boot", 0)))
        st["k_cap"] = float(getattr(ex.arena, "k_cap", 0))
        may_give = (cap_mib is None and pf2b_episode is None and not relax_state and refill_hard_line_on()
                    and int(getattr(ex.arena, "k_cap", 0)) > int(getattr(ex.arena, "slots_boot", 0)))   # qwen-sitzraum-1223: grown rows that can go back when the card stands under its line
        if room_left <= 0 and not may_give:
            return refuse("keine virtuellen Zeilen über der Decke (VA-Kopfraum fehlt oder ausgeschöpft)", real=False)
        # formhp-qmvram-refill-1111 (review BLOCK on da4c738bab): lift the state blockade by STATE, not by the event's name.
        # The refill fills the card's free measured AT the event (torch.cuda.mem_get_info, the household's reading place -- not a clock/poll) minus the hard line in whole places
        # (the room goes back whole after
        # every pass, the next pass re-lends -- re-lending is fine; int10 2620 MiB / int9 host_slots 4645->1716 lay idle).
        # But the event's reading still contains the lent room bytes (transient, torch has not allocated them yet) and the decided
        # pass's price (_pend): growing into either is a torch OOM -- the return runs into ElasticRefused and the decided
        # pass starts without bytes. So the held bytes are RESERVED below (max(_pend_price_floor, transient)); only when the
        # room is back (transient==0) and no pass is decided (_pend==0) is the full surplus free. The concurrency guards
        # (map-up, open handback/fill, seat waiter, open room ask) stay -- they protect a running map, not a held room.
        _transient_mib = float(getattr(ex, "transient", 0) or 0) / MIB
        try:
            from flliper.srt import formhp_chunk_fit as _cf_pend
            _pend_mib = float(_cf_pend.pend_price_floor_mib())
        except Exception:  # noqa: BLE001 -- no fit readable: no pending price reserved
            _pend_mib = 0.0
        # STATE-based (not the event's name): while a pass is active (IN_USE) or the room stands for the next pass
        # (STANDING) the bytes belong to that pass -- the refill waits for the room to be back (state IDLE at
        # room_landed / handback-closed). The rule puts the state to
        # IDLE at the return; lifting by source name (da4c738bab) raced that return.
        # formhp-verein-1111 B1 (review, Live-Beleg int11b 11:31/11:33: 12 Ablehnungen/60 s bei 0 Wachstum, 8,6 GiB frei,
        # host_slots 2011 statt 4411): these four are TRANSIENT states that pass (pass ends, room returns, seat served,
        # room ask closed). The refill must be re-triggered BY EVENT at the END of each (due() -> _surplus_due -> the KV
        # tick re-measures (torch.cuda.mem_get_info at the event) and grows), never silently give up. Before, only the map-up/handback refusals set due();
        # these four returned without it, so in pure decode the refill never restarted (the retry re-measures the card's free per torch.cuda.mem_get_info AT the event -- the household's
        # reading place, not a clock/poll; tag wiederbefuellung-nach-nvml-1111).
        # pf5l3f-1114: ``relax_state`` (ONLY the serve of a queued PF2b rows booking, whose room share the pass start already gave back): the pass's price and the lent room stay RESERVED below
        # (max(_pend, transient)), so the growth takes the bytes the room returned and nothing of the running pass
        if a.state == IN_USE and not relax_state:
            due("in_use")
            return refuse("pass in use: der Pass hat den Raum (Neuversuch am Pass-Ende)")
        if a.state == STANDING and not relax_state:
            due("standing")
            return refuse("Raum verliehen/stehend: die Bytes gehören dem nächsten Pass (Neuversuch bei Rückgabe)")
        if self.seat_waiting():
            due("seat_waiting")
            if not retry and self.seat_event_cb is not None:
                # formhp-seatwake-1121: THIS is the event the refused seat waits for -- bytes came back (a hand-back closed, a room landed, a pass ended) and the
                # refill stands back for the seat. Metal (P2B106, twice; P2B105): the warm phase's ask
                #  was refused one second before the hand-back closed; then this line named the seat that waits
                # -- and nobody told the seat. The refill waited for the seat, the seat for an event: 182 s, BOOT FAIL
                # phase=growbs-narrow-bs8 by=timeout. The seat runtime's own signature check runs in the scheduler tick, which the warm phase does not reach.
                # One call per real event (never on the tick's own retry "nachgeholt:"): the ask comes again and is served or blocks anew.
                try:
                    self.seat_event_cb("surplus:" + str(source))
                    self._count("seat_wake_surplus")
                except Exception:  # noqa: BLE001 -- a waiter that cannot be told keeps its other events
                    pass
            return refuse("Sitz-Warter: ein abgelehnter Sitz wartet auf Bytes (Neuversuch wenn der Sitz bedient ist)")
        if self.seat_serving():
            due("seat_serving")
            return refuse("Sitz-Map läuft: ihre Seiten werden gerade angelegt, die Befüllung wächst nicht hinein (Neuversuch am Ende der Map)")
        if a._wait_ep is not None:
            due("wait_ep")
            return refuse("warter: eine Raumanfrage ist offen (Neuversuch wenn sie schließt: wait-closed)")
        busy = ex.mapup_busy() if hasattr(ex, "mapup_busy") else None
        if busy:
            due()
            return refuse("ElasticRefused: ein Map-up läuft (sein Ende stellt den Rest zu)", real=False)   # (delta review A4: the commit / the hand-back's close is the real event: no refusal)
        if getattr(ex, "_handback", None) is not None or getattr(ex, "_fill_job", None) is not None:
            # delta review A2 / D2: a return is open or its fill runs (its gate holds the decode for its own stages) -- a ceiling map-up would be read as one of them; their end delivers it
            due()
            return refuse("Rückgabe/Fill läuft: ihr Ende stellt den Rest zu (handback-closed / Fill-Ende am KV-Tick)", real=False)
        # the ONE measurement, at the event (review R3 / R4): never the mirror (up to FREE_FRESH_S old, read before the give-back's map-up -- the 7xb2 pattern), never an
        # unreserved raw driver figure; and nothing is written back into the mirror as a "measurement"
        try:
            m = (self.surplus_probe if self.surplus_probe is not None else default_surplus_probe)()
        except Exception:  # noqa: BLE001
            m = None
        if not m:
            return refuse("keine Messung am Ereignis (kein Treiber lesbar): nichts wächst")
        if self.seat_serving() or self.seat_waiting():
            # pd-v100 1223: the measurement asks the scheduler for a free seat, and that question can open one (formhp_chunk_fit.measure_event_avail) -- the guards above looked before it
            due("seat_serving")
            return refuse("Sitz-Map läuft: die Messung hat selbst einen Sitz geöffnet oder gefragt, seine Bytes sind vergeben (Neuversuch am Ende der Map)")
        # formhp-qmvram-refill-1111 (review BLOCK): a waiting prefill no longer refuses the refill -- the rule says the
        # refill fills the card's free measured AT the event (torch.cuda.mem_get_info, the household's reading place -- not a clock/poll) and the next pass re-lends (re-lending is fine).
        # The decided pass's price and the lent
        # room are reserved below (max(_pend, transient)), so the refill never grows into bytes a pass needs; the old
        # "prefill startet" deferral left the bytes idle (int10 2620 MiB). The counter stays for observability.
        if bool(m.get("prefill_waits")):
            self._count("surplus_idle_prefill_starts")
        queue_full = bool(m.get("queue_waits")) and bool(m.get("startable_known")) and not bool(m.get("prefill_waits"))
        if queue_full:
            # delta review A5: requests wait but no seat is free for them (every seat taken): no prefill starts before a seat frees -- the surplus grows (counted: how often the queue stood)
            self._count("surplus_queue_no_seat")
        avail = float(m["avail_mib"])
        line = float(s0.plan_line_mib)
        held = 0.0
        try:   # review R6: the plan's KV-top booking the KV pages have not used yet is driver-free but spoken for
            held = float(ex.kv_top_unmapped_bytes()) / MIB if hasattr(ex, "kv_top_unmapped_bytes") else 0.0
        except Exception:  # noqa: BLE001
            held = 0.0
        # formhp-hotfix-1111 (die ~1 GB frei sind ein PLANZIEL, kein Laufzeit-Gate; hart nur near-OOM 400 + Reserve + OOM-Schritt):
        # the refill is a RUNTIME decision -- it fills against the hard floor arm only. Before, the plan arm (1024) bound: hf3 "gemessen 803 - Linie 1024 = -221
        # MiB" refused 33x a minute with 1207 MiB driver-free, host_slots 2104 of 4648. The plan line stays in the planner / admission sizing, never here.
        surplus = (line_arms_mib(m, line)[1] if refill_hard_line_on() else line_margin_mib(m, line)) - held
        # formhp-qmvram-refill-1111 (review BLOCK on da4c738bab): reserve the held bytes -- the lent room (transient, torch
        # has not allocated it) and the decided pass's price (_pend) are driver-free but spoken for. max() not sum(): the
        # decided pass runs IN the room bytes, counting both would reserve them twice. The refill never grows into them
        # (the OOM race: grow_ceiling mapped into the free room bytes, the return ran into ElasticRefused, the pass OOMed).
        _reserve = max(_pend_mib, _transient_mib)
        if relax_state:
            # pf5l3g-1114 (review A1): a growth served while a pass is IN USE reserves what that pass holds -- its owners[PASS] share -- and the running episode's extra beside the lent room
            # z1b20-1115 (boot Z1B19 e9790ac4a1, D log ..._1115_214634 Z.18257 / 18333 "NOT served at the swap build ... gemessen 7721 [driver-free 8061 - books 340 ...] - Linie 1024 - reserviert 10640 =
            # -3319 MiB"): the reserve was the LENT ROOM's whole physical size (``transient`` 10640 MiB, kept by the deadband after the pass start had booked the room down to 6840 and the pass's price to
            # 5142) -- but the decided pass draws from the driver only its price MINUS the kept pool's credit (5142 - 2736 = 2406 MiB, the figure KVELASTIC itself names: "pending pass needs 2406 MiB"). The
            # room's bytes above that are the card's SURPLUS by the household's own decision (the pass start booked "surplus 3800 MiB back"); counting them as the pass's again was a double book, and the
            # rows of the episode (the pass IS the episode) were refused for it. The pass keeps its price net of the pool, the episode its extra; the room that goes back at the pass end is capped by the
            # measured free as it always is (DEADBAND / partial return), never by a stale transient.
            try:
                from flliper.srt import formhp_pf2b_book as _pbx

                if rows_in_pass_on():
                    _pool_mib = max(0.0, float(getattr(s0, "pool_free_mib", 0.0) or 0.0))
                    _pass_draw = max(0.0, max(_pend_mib, float(s0.owners.get(PASS, 0.0) or 0.0)) - _pool_mib)
                    _reserve = _pass_draw + float(_pbx.host_extra_mib())
                else:
                    _reserve = max(_reserve, float(s0.owners.get(PASS, 0.0) or 0.0)) + float(_pbx.host_extra_mib())
            except Exception:  # noqa: BLE001 -- unreadable: the larger reserve of the unrelaxed guard stays
                pass
        _give_res, _item = _reserve, ""
        if pf2b_episode is None:
            _small, _item = self._next_pass_item(ex, surplus)       # qwen-1224: what grows leaves the next follow-up's pass its bytes (not both: a pass that is decided brings its own price)
            _reserve = max(_reserve, _small)
        if _reserve > 0.0:
            surplus -= _reserve
        out["surplus"] = surplus
        _ap, _af = line_arms_mib(m, line)
        head = (f"{head} frei={avail:.0f} arm_plan={_ap:.0f} arm_floor={_af:.0f} reserve={float(m.get('reserve_mib', 0.0) or 0.0):.0f} floor_line={float(m.get('line_mib', 0.0) or 0.0):.0f}"
                + f" reserviert={_give_res:.0f}" + _item + (" warteschlange=voll-ohne-sitz" if queue_full else ""))
        lv = float(ex.level_mib()) if hasattr(ex, "level_mib") else 0.0
        if _af < 0.0 and may_give:
            if self._short_pass_first(_pend_mib, m.get("free_mib")):
                due("pass_first")
                return refuse("ein kurzer Durchgang ist entschieden und passt: erst er, dann die Zeilen zurück über die Linie (Neuversuch am Pass-Ende)", real=False)
            _af = self._back_over_the_line(a, avail, _af, str(source), free_mib=m.get("free_mib"))
        if room_left <= 0:
            return refuse("keine virtuellen Zeilen über der Decke (VA-Kopfraum fehlt oder ausgeschöpft)", real=False)
        if surplus < max(lv, 1.0):
            return refuse(f"kein Überschuss über der Linie (gemessen {avail:.0f} [{m.get('note', '')}] - Linie {avail - (_af if refill_hard_line_on() else min(_ap, _af)):.0f} - KV-Top noch ungenutzt {held:.0f} - reserviert {_reserve:.0f} = {surplus:.0f} MiB "
                          f"< eine Ebene {lv:.0f} MiB)", real=False)
        # formhp-verein-1111 B1 (review point 5): the 64-MiB async margin (MAPUP_PARTIAL_MARGIN_MIB) belongs to the FLOOR arm only -- the map thread checks the hard line (driver-room floor)
        # later and async, a few MiB in between would ROOM_REFUSED_RC and mapup_finish reset the whole ceiling; the plan arm is a soft target and needs no margin:
        # want = min(arm_plan, arm_floor - margin) - held - reserve. The retry (due() below) re-measures (mem_get_info at the event) and maps the partial size.
        _km = sys.modules.get(type(ex).__module__)   # no import of formhp_kv_elastic from the household (test_round_path_never_imports_the_household)
        _margin = float(getattr(_km, "MAPUP_PARTIAL_MARGIN_MIB", 64))
        _margined = ((_af - _margin) if refill_hard_line_on() else min(_ap, _af - _margin)) - held - _reserve   # formhp-hotfix-1111: the hard arm only
        want = max(0.0, min(_margined, room_left))
        cap0 = int(getattr(ex.arena, "k_cap", 0))
        # ONE retry layer: grow_ceiling maps the partial (as many places as fit above the floor); a refusal sets due() so
        # the KV tick re-measures (mem_get_info at the event) and retries the measured size -- never silently give up (B1).
        if cap_mib is not None:
            want = max(0.0, min(want, float(cap_mib)))
        if pf2b_episode is not None:
            try:   # the fill is held BEFORE the map-up can land: its commit would fill the slots with CPU experts
                ex._pf2b_rows = {"episode": int(pf2b_episode), "mib": 0.0}
            except Exception:  # noqa: BLE001
                pass
        try:
            mapped, note = ex.grow_ceiling(want)
        except BaseException:
            # pf5l3b-1113 (review (a)): grow_ceiling re-raises anything but a RuntimeError (kv_elastic:5370-5374) -- the fill hold set above must not stay for ever (no booking entry,
            # so no release would ever clear it): cleared here, the exception goes on (pf2b_rows_book names it and the episode runs today's path)
            if pf2b_episode is not None:
                try:
                    ex._pf2b_rows = None
                except Exception:  # noqa: BLE001
                    pass
                self._pf2b_rows.pop(int(pf2b_episode), None)
            raise
        cap1 = int(getattr(ex.arena, "k_cap", 0))
        if pf2b_episode is not None:
            if mapped > 0.0:
                self._pf2b_rows[int(pf2b_episode)] = {"mib": float(mapped), "levels": max(0, cap1 - cap0)}
                try:
                    ex._pf2b_rows = {"episode": int(pf2b_episode), "mib": float(mapped)}
                except Exception:  # noqa: BLE001
                    pass
            else:
                try:
                    ex._pf2b_rows = None
                except Exception:  # noqa: BLE001
                    pass
                self._pf2b_rows_note = f"the ceiling raise refused: {note}"
        if mapped <= 0.0:
            if pf2b_episode is not None:
                return refuse(f"ElasticRefused: {note} (PF2b rows booking: no retry)")
            due("grow_refused")   # B1: re-trigger at the KV tick with the freshly measured size (mem_get_info, partial map-up)
            return refuse(f"ElasticRefused: {note} (Neuversuch am KV-Tick mit gemessener Größe)")
        out["grown"] = float(mapped)
        st["grown_mib"] += float(mapped)
        st["grown_levels"] += max(0, cap1 - cap0)
        st["k_cap"] = float(cap1)
        self._count("surplus_grown")
        self._surplus_said = None
        _LOG.emit(f"{head} planlinie={line:.0f} surplus={surplus:.0f} k_cap={cap0}->{cap1} gemappt={mapped:.0f} MiB rest={max(0.0, surplus - mapped):.0f} dauer_ms={self._surplus_ms():.2f} "
                  f"entscheidung=gewachsen grund={note}" + (f" [{why}]" if why else ""))
        return out

    def _peer_surplus_refusal(self, a: "Haushalt", card: int, source: str, out: Dict[str, float]) -> Dict[str, float]:
        """formhp-roomoom-1110 step 3b: a PARTNER card's free VRAM over its plan line (3080 or V100) is the card's idle surplus -- measured at this event (the account's live reading) and
        NAMED. Growing a partner's expert arena is not possible by the 5090's ceiling mechanism: a 3080's experts are born in ONE exportable VMM allocation per layer, dma-buf exported and
        bound into the 5090 through BAR1 (formhp_peer_rows) -- unmapping / re-mapping rows would leave that binding on stale memory, so the arena has no ceiling to raise; a V100 arena is
        not VMM at all. Until a peer-side grow record exists (C's VMM arena for the V100, S5b for the 3080) the idle MiB are refused BY NAME, counted and shown in ``surplus_effect``
        (``peer_idle_mib_c<N>``) -- no card sits on free VRAM unreported. O(1) on the mirror, no new reading. Never raises."""
        try:
            s = a.snapshot
            t_now = a.clock()
            if (t_now - float(s.free_t)) > FREE_FRESH_S or s.live_free_mib is None or float(s.live_free_mib) < 0.0 or (t_now - float(s.live_free_t)) > FREE_FRESH_S:
                return out   # no live figure at this event: nothing to name (the household never takes an older reported value)
            over = float(s.live_free_mib) - float(s.plan_line_mib)
            out["surplus"] = max(0.0, over)
            st = self._surplus
            st.setdefault("peer_idle_mib", {})[int(card)] = max(0.0, over)
            if over <= 0.0:
                return out
            why_not = ("arena not VMM (the V100 expert arena is a plain allocation: no map-up path; it grows over the same code once C's VMM arena stands)" if int(card) in _V100 else
                       "BAR1-exported born arena: one VMM allocation per layer is bound into the 5090, rows cannot be re-mapped (formhp_peer_rows); a peer-side grow record is not built yet")
            self._count("surplus_peer_refused")
            self._surplus_say(f"{MARK} card={int(card)} ev=surplus_to_experts quelle={source} planlinie={s.plan_line_mib:.0f} live_frei={float(s.live_free_mib):.0f} ueber_linie={over:.0f} "
                              f"entscheidung=nicht gewachsen grund={why_not}", f"peer{int(card)}:{int(over // 256)}", card=int(card))
        except Exception as exc:  # noqa: BLE001 -- an instrument
            self.instrument_error("Hauptverteiler._peer_surplus_refusal", exc)
        return out

    # -- formhp-pf5l2-1113: PF2b rows of a FORCED test episode ------------------------------------------------------------------------------------------------
    def pf2b_rows_book(self, episode: int, mib: float, why: str = "") -> Tuple[bool, str]:
        """EVENT (the gate released a forced stage episode, in the SAME room decision, BEFORE the lend): ask the 5090 for ``mib`` MiB of rows ABOVE the plan -- the ceiling is raised by whole levels
        through the surplus's own path (``_grow_experts`` with its guards: no pass in use / no room standing / no seat waiter / no map-up in flight / a fresh measurement, the lent room and the decided
        pass's price reserved, the hard floor), the fill is held (the slots stay free), and the household reserves the pending map-up against the room grant (``pf2b_rows_pending_mib``). The place
        swap's rows come from there. A size that does not pass the guards is a NAMED refusal BEFORE the lend (the episode then runs today's path, the room as today). -> (ok, note). Never raises.

        z1b20-1115: while the PASS holds the room (state IN_USE / STANDING) the booking is made in THIS decision with the state guard relaxed (the pass IS the episode; ``_grow_experts`` reserves the pass's price
        net of its pool + the episode's extra by number, ``FLLIPER_FORMHP_PF2B_ROWS_IN_PASS``, default ON) -- the size that fits is booked (whole levels, the rest of the episode's need streams: PF5L3h); only a card
        with NO bytes above the pass's draw is the named state refusal that is queued as before (the room gives back at the next pass start)."""
        try:
            if not rows_book_on() or not boss_on() or not surplus_on():
                return False, "rows booking is off (switch / household / surplus)"
            if int(episode) in self._pf2b_rows:
                return True, "already booked"
            if self._pf2b_rows:   # pf5l3c-1113 (B1): one booking at a time -- ``ex._pf2b_rows`` and the ceiling's raised levels belong to ONE episode
                other = str(sorted(self._pf2b_rows))
                self._count("pf2b_rows_refused")
                return False, f"the rows of episode {other} are still booked (one booking at a time)"
            a = _CARDS.get(0)
            ex = self._surplus_ex()
            if a is None or ex is None or not hasattr(ex, "grow_ceiling"):
                return False, "no card-0 household / ceiling executor"
            if int(episode) in self._pf2b_want:
                return False, "queued: the rows are served at the next surplus event"
            self._pf2b_rows_note = ""
            self._last_refusal = ""
            # z1b20-1115 (boot Z1B19 Z.18141 / 30922): the PF2b episode IS the pass that holds the room -- the state guard protects that pass's bytes, and the
            # relaxed reserve of ``_grow_experts`` does it by NUMBER (the pass's price net of its pool + the episode's extra), so the rows are booked in this very decision, not left for a later event. Only
            # a state of a running pass / a standing room is relaxed; seat / map-up / return guards and the measurement stay as they are.
            _relax = a.state in (IN_USE, STANDING) and rows_in_pass_on()
            out = self._grow_experts(0, "pf2b-rows", why or "forced PF2b episode", cap_mib=float(mib), pf2b_episode=int(episode), relax_state=_relax)
            ent = self._pf2b_rows.get(int(episode))
            if ent is None:
                note = self._pf2b_rows_note or self._last_refusal or "the surplus guards refused (see the surplus_to_experts line)"
                self._count("pf2b_rows_refused")
                if rows_from_room_on() and self._want_is_state_reason(note):
                    # pf5l3f-1114 (boot 6db857a49d Z.9708 "pass in use", Z.44087 "kein Ueberschuss ... frei=615 ... reserviert=1908"): the card is full of experts and the room is lent -- the bytes for the
                    # rows can only come back FROM THE ROOM. Queued: the next pass start caps the lend by the MiB, the next surplus event maps them as held, empty rows
                    self._pf2b_want[int(episode)] = {"mib": float(mib), "why": str(why), "note": str(note), "t": time.monotonic()}
                    self._count("pf2b_rows_queued")
                    _LOG.emit(f"FORMHP-PF2B-ROWS-BOOK card=0 episode={int(episode)} QUEUED wanted={float(mib):.0f} MiB: {note}; the room's lend is capped by it at the next pass start, the rows are served at the next surplus event")
                    return False, f"queued ({note})"
                _LOG.emit(f"{MARK} card=0 ev=pf2b_rows episode={int(episode)} wanted={float(mib):.0f} MiB entscheidung=nicht gebucht grund={note}")
                return False, note
            self._count("pf2b_rows_booked")
            _LOG.emit(f"FORMHP-PF2B-ROWS-BOOK card=0 episode={int(episode)} rows_mib={ent['mib']:.0f} levels={ent['levels']} wanted={float(mib):.0f} MiB k_cap={int(getattr(ex.arena, 'k_cap', 0))} "
                      f"(the ceiling is raised above the plan for the episode's place swap; the fill is held; released at the episode's end)")
            return True, f"{ent['mib']:.0f} MiB"
        except Exception as exc:  # noqa: BLE001 -- the episode runs today's path
            self.instrument_error("Hauptverteiler.pf2b_rows_book", exc)
            return False, f"{type(exc).__name__}: {exc}"

    def _swap_hold_floors(self) -> Dict[int, int]:
        out: Dict[int, int] = {}
        for fl in self._pf2b_swap_floors.values():
            for l, r in fl.items():
                out[int(l)] = max(int(r), out.get(int(l), 0))
        return out

    def pf2b_swap_hold(self, swap_id: int, on: bool, floors: Optional[Mapping[int, int]] = None) -> None:
        """pf5l3i (review PF5L3h (a); the booked path has the same from ``_pf2b_rows``): a place swap holds experts on 5090 rows the plan took from the MAPPED free rows without a rows booking behind them
        (the partial path: PF5F ``copy: invalid argument`` was a lent-away row under a swap). While one stands the household gives no ceiling back (``_give_ceiling``) and the surplus fill is held
        (``HostKvElastic._fill_held_for_room``): the rows stay mapped and free of new experts until the swap returned them. Idempotent, never raises. The chunk room's own lend of host expert
        rows is NOT covered here (UNBELEGT: it takes victims by the live map, and the swap's experts are host cells then)."""
        try:
            (self._pf2b_swap_holds.add if on else self._pf2b_swap_holds.discard)(int(swap_id))
            ex = self._surplus_ex()
            if ex is not None:
                ex._pf2b_swap_hold = len(self._pf2b_swap_holds)
            # z1b30-1115 (boot Z1B29 1e433dd057, D log ..._062230.D.log Z.38912: "FORMHP-MAP-BOUND REFUSED: 26 host cell(s) ... (L0/e347->row130>=130 ...)" at the swap's commit): the rows the plan took lay in the
            # mapped prefix at the build, a KV-elastic grow ("kv_tokens=196608->262144 slots_per_layer=92->91 arena_mib=-148") took the top level and unmapped rows 130 / 131 of layer 0 under them. The
            # rows were BOOKED (ROWS-BOOK) -- a KV grow is a consumer and must pay from the rest: the swap's rows are a HOLD FLOOR of the arena (``ArenaRows.rows_of`` never below it) until the swap returned them.
            if on and floors:
                self._pf2b_swap_floors[int(swap_id)] = {int(l): int(r) for l, r in floors.items() if int(r) > 0}
            else:
                self._pf2b_swap_floors.pop(int(swap_id), None)
            nfl = -1
            if swap_floor_on() and ex is not None and getattr(ex, "arena", None) is not None and hasattr(ex.arena, "set_hold_floors"):
                merged = self._swap_hold_floors()
                ex.arena.set_hold_floors(merged)
                nfl = len(merged)
            _LOG.emit(f"FORMHP-PF2B-ROWS-HOLD card=0 swap={int(swap_id)} {'hold' if on else 'released'} holds={len(self._pf2b_swap_holds)} floors={nfl if nfl >= 0 else 'off'} layer(s) (the 5090 rows of the place swap stay mapped; no ceiling give-back, no surplus fill, no KV grow below them)")
        except Exception as exc:  # noqa: BLE001
            self.instrument_error("Hauptverteiler.pf2b_swap_hold", exc)

    def pf2b_rows_release(self, episode: Optional[int] = None, why: str = "episode end") -> float:
        """The episode ended / was refused (event): the fill hold goes, the ceiling comes down by the levels it was raised (``shrink_ceiling``: the stage machinery's own give), the fill runs again.
        Idempotent. -> the MiB the shrink freed. Never raises."""
        try:
            eps = [int(episode)] if episode is not None else sorted(set(self._pf2b_rows) | set(self._pf2b_want))
            freed = 0.0
            for e in eps:
                if self._pf2b_want.pop(int(e), None) is not None:
                    _LOG.emit(f"FORMHP-PF2B-ROWS-BOOK card=0 episode={int(e)} queued want dropped ({why})")
                ent = self._pf2b_rows.pop(int(e), None)
                if ent is None:
                    continue
                ex = self._surplus_ex()
                try:
                    ex._pf2b_rows = None
                except Exception:  # noqa: BLE001
                    pass
                if ex is not None and hasattr(ex, "shrink_ceiling"):
                    got, note = ex.shrink_ceiling(float(ent["mib"]))
                    freed += float(got)
                    try:
                        ex._want_fill = True
                    except Exception:  # noqa: BLE001
                        pass
                    _LOG.emit(f"FORMHP-PF2B-ROWS-BOOK card=0 episode={int(e)} released ({why}): {float(got):.0f} MiB of {ent['mib']:.0f} given back ({note})")
                self._count("pf2b_rows_released")
            return freed
        except Exception as exc:  # noqa: BLE001
            self.instrument_error("Hauptverteiler.pf2b_rows_release", exc)
            return 0.0

    @staticmethod
    def _want_is_state_reason(note: str) -> bool:
        """The refusals that pass with the STATE of the card (a pass in use, the room standing, a seat, an open room ask, a map-up / return in flight, no surplus because the card is full) -- not the structural
        ones (no executor, no virtual rows)."""
        n = str(note)
        if n.startswith("the ceiling raise refused: ElasticRefused") and ("alias busy" in n or "map-up" in n or "rows stay owed" in n):
            # z1b26-1115 (boot Z1B25 109cc2feee Z.46676 / 47067 / 51852 / 54629: "ROWS-BOOK late episode=N NOT booked by the household: the ceiling raise refused: ElasticRefused: FORMHP-KVELASTIC: the map-up to 65 rows was refused
            # (alias busy: live pool blocks still sit on the held cells): the rows stay owed" / "a map-up to 80 rows runs on the map thread"): a map-up that is busy or an alias that is held is the STATE of the card at this event,
            # not a structural refusal -- the want is QUEUED (the late booking is tried once per episode) and served at the swap build / the next surplus event; before, the booking was dropped, ``booked=none``, the swap
            # build counted 0 mapped rows and refused "the swap's rows were not booked" (episodes 4 / 8 / 10)
            return True
        return n.startswith(("pass in use", "Raum verliehen", "Sitz-", "warter", "kein Überschuss", "ElasticRefused: ein Map-up", "Rückgabe/Fill", "keine Messung"))

    def pf2b_rows_wanted(self, episode: Optional[int] = None) -> bool:
        return (int(episode) in self._pf2b_want) if episode is not None else bool(self._pf2b_want)

    def pf2b_rows_serve_now(self, episode: int, source: str = "pf2b-swap") -> Tuple[str, str]:
        """pf5l3m4-1114 (PF5L3m3 boot 40bc0d7071 D log Z.16190 / 16239-16252 / 16260: the rows booking of the episode stood QUEUED -- ``kein Überschuss ... reserviert 9120 = -2661 MiB`` -- and the place swap
        was built one second later with ``mapped_free_rows=0`` -> ``XferRefused ... (rows per layer: {})``): the swap's need is an episode posten at the Hauptverteiler and it is served AT THE EVENT that
        needs it (the swap build), not left for a surplus event that the episode does not wait for. Serves the queued want of ``episode`` through the surplus's own path (``_serve_rows_wants``: the same guards,
        the room's share the pass start gave back, the pass's price reserved -- no guard turned) and says what the Hauptverteiler measured, in ONE line, served or not (the figures of the refusal, ``_last_refusal``).
        Never raises. -> ``pf2b_rows_state()`` after the attempt."""
        try:
            ep = int(episode)
            if ep not in self._pf2b_want or self._pf2b_rows:
                return self.pf2b_rows_state()
            if not surplus_on() or not boss_on() or self._surplus_busy:
                return self.pf2b_rows_state()
            self._surplus_busy = True
            self._surplus_t0 = time.perf_counter()
            self._last_refusal = ""
            try:
                self._serve_rows_wants(str(source))
            finally:
                self._surplus_busy = False
            served = ep in self._pf2b_rows
            self._count("pf2b_rows_serve_now_served" if served else "pf2b_rows_serve_now_open")
            if not served:
                _LOG.emit(f"FORMHP-PF2B-ROWS-BOOK card=0 episode={ep} NOT served at the swap build ({source}): {self._last_refusal or self._pf2b_rows_note or 'no reading'} "
                          f"-- the swap's rows are a booking the Hauptverteiler could not pay at this event")
        except Exception as exc:  # noqa: BLE001
            self.instrument_error("Hauptverteiler.pf2b_rows_serve_now", exc)
        return self.pf2b_rows_state()

    def pf2b_rows_reserved_mib(self) -> float:
        """MiB of the room's lend ceiling the PF2b rows own: the queued wants and the booked rows (card 0)."""
        try:
            return float(sum(w["mib"] for w in self._pf2b_want.values()) + sum(e["mib"] for e in self._pf2b_rows.values()))
        except Exception:  # noqa: BLE001
            return 0.0

    def _serve_rows_wants(self, source: str) -> None:
        """pf5l3f-1114: at a surplus event the queued rows bookings are served FIRST (``relax_state``: the room share was given back at the pass start; the pass's price stays reserved), the ordinary growth
        after them. A want that stays unserved is kept (bounded by the episode: ``pf2b_rows_release`` / the gate's sweep drop it). Never raises."""
        for ep in sorted(self._pf2b_want):
            w = self._pf2b_want.get(ep)
            if w is None:
                continue
            if self._pf2b_rows:      # pf5l3g-1114 (review A2): one booking at a time -- ``ex._pf2b_rows`` and the raised levels belong to ONE episode
                break
            try:
                self._pf2b_rows_note = ""
                self._grow_experts(0, "pf2b-rows", w.get("why", ""), cap_mib=float(w["mib"]), pf2b_episode=int(ep), relax_state=True)
                ent = self._pf2b_rows.get(int(ep))
                if ent is not None:
                    self._pf2b_want.pop(int(ep), None)
                    self._count("pf2b_rows_booked")
                    _LOG.emit(f"FORMHP-PF2B-ROWS-BOOK card=0 episode={int(ep)} rows_mib={ent['mib']:.0f} levels={ent['levels']} wanted={float(w['mib']):.0f} MiB (served at the {source} event from the bytes "
                              f"the room gave back; the fill is held; released at the episode's end)")
            except Exception as exc:  # noqa: BLE001
                self.instrument_error("Hauptverteiler._serve_rows_wants", exc)

    def pf2b_rows_booked_mib(self, episode: int) -> float:
        """pf5l3e-1113: the MiB the booking of ``episode`` raised the ceiling by (0 = none)."""
        try:
            return float((self._pf2b_rows.get(int(episode)) or {}).get("mib", 0.0))
        except Exception:  # noqa: BLE001
            return 0.0

    def pf2b_rows_pending_mib(self) -> float:
        """The booked rows whose map-up has not landed yet (the executor says a map-up is in flight): spoken for, so the room grant of the same decision must not count them as free. 0.0 without a booking."""
        if not self._pf2b_rows:
            return 0.0
        try:
            ex = self._surplus_ex()
            busy = ex.mapup_busy() if ex is not None and hasattr(ex, "mapup_busy") else None
            return float(sum(e["mib"] for e in self._pf2b_rows.values())) if busy else 0.0
        except Exception:  # noqa: BLE001
            return 0.0

    def pf2b_rows_state(self) -> Tuple[str, str]:
        """('none' | 'pending' | 'mapped', note): what the place swap waits for."""
        if self._pf2b_want and not self._pf2b_rows:
            return "pending", "the rows are queued: the room gives the MiB back at the next pass start, the next surplus event maps them"
        if not self._pf2b_rows:
            return "none", self._pf2b_rows_note
        return ("pending", "the booked rows' map-up is in flight") if self.pf2b_rows_pending_mib() > 0.0 else ("mapped", "the booked rows are mapped")

    def _short_pass_first(self, pend_mib: float, free_mib: Optional[float]) -> bool:
        """qwen-1223 (FORMHP-CHUNK-SHORT): somebody waits for a pass of the decode window that the card carries as it stands -- what is missing under the line is booked, not taken (24.10.: hard is the
        physical line alone). The rows go behind the pass. Start 12b: 20 of 64 short passes stood 119 ms behind such a give. Never raises."""
        try:
            cf = sys.modules.get("flliper.srt.formhp_chunk_fit")
            if cf is None or free_mib is None or not float(pend_mib) > 0.0 or not cf.pend_short() or float(free_mib) - float(pend_mib) < NEAR_OOM_MIB:
                return False
            self._count("under_line_pass_first")
            ex = self._surplus_ex()
            if ex is not None:
                ex._surplus_behind_pass = PASS_FIRST_TICKS          # (formhp_kv_elastic.scheduler_tick)
            return True
        except Exception as exc:  # noqa: BLE001 -- the give as before
            self.instrument_error("Hauptverteiler._short_pass_first", exc)
            return False

    def _back_over_the_line(self, a: "Haushalt", avail: float, arm_floor: float, source: str, free_mib: Optional[float] = None) -> float:
        """qwen-sitzraum-1223: at rest the measured free less the books (fill, copy-down, swap staging) stands UNDER the hard line. Until now this event only looked for something to hand out; a
        negative figure was named and left. Device 23.12.: four seats closed, the experts took their rows back up to the ceiling (1478 MiB; the seats had returned 1168), "frei=199 [driver-free
        602 - books 403] arm_floor=-201 ... nicht gewachsen", five seconds later the booked staging was laid and 396 MiB were left, the next small pass ran at 395. What is missing the grown rows
        give (whole levels, the coldest experts, a free place on a partner card first); booked bytes that lie on the card already are not missing twice. -> the arm after it. Never raises.
        pd-v100 1223 (move first here too): what is missing is booked, not taken -- while the driver itself has more than the near-OOM line free (``free_mib``) and experts are moving out of
        those rows (:meth:`_under_line_waits`), the give waits for them (run 10: 32 such gives beside a decode, 8.7 GB; in the next window their experts answered from the CPU)."""
        try:
            fn = self.books_laid_fn
            if fn is None:
                from flliper.srt import formhp_chunk_fit as _cf

                fn = _cf.books_laid_bytes
            short = -float(arm_floor) - float(fn()) / MIB
            if short >= 1.0:
                if self._under_line_waits(short, free_mib, source):
                    return arm_floor
                self._count("surplus_under_line")
                self._give_ceiling(a, short, avail, f"{source}:under-line")
                arm_floor = float(arm_floor) + float((self._give_last or ("", 0.0, ""))[1])
        except Exception as exc:  # noqa: BLE001 -- the state stays as it was, named
            self.instrument_error("Hauptverteiler._back_over_the_line", exc)
        return arm_floor

    def _under_line_waits(self, short_mib: float, free_mib: Optional[float], source: str) -> bool:
        """The rows under the line go when nobody stands in them any more (``clear_rows_for``). True = experts are moving out: nothing is given now, ``rows_cleared`` brings the event again. False = give now: nobody
        stands there (nothing decodes, no exchange), no partner card has a place, the driver's free is under the near-OOM line or was not measured, or the move took longer than ``seat_move_wait_s`` -- each of the
        last three said with its figures, their experts answer from the CPU until they are fetched."""
        t0, self._under_line_t0 = getattr(self, "_under_line_t0", None), None
        fn = getattr(self._surplus_ex(), "clear_rows_for", None)
        if not callable(fn) or free_mib is None:
            return False
        now = time.monotonic()
        if float(free_mib) >= NEAR_OOM_MIB:
            state, why = fn(float(short_mib))
            if state == "ready":
                return False
            if state == "moving":
                t0 = now if t0 is None else t0
                if now - t0 <= seat_move_wait_s():
                    self._under_line_t0 = t0
                    self._count("under_line_move_wait")
                    self._surplus_say(f"{MARK} card=0 ev=surplus_to_experts quelle={source}:under-line entscheidung=wartet grund=erst umziehen, dann abgeben: {why}; es fehlen {short_mib:.0f} MiB gebucht, "
                                      f"der Treiber hat {float(free_mib):.0f} MiB frei", "under-line:umzug")
                    return True
                why = f"{why}; {now - t0:.1f} s vorbei"
        else:
            why = f"der Treiber hat nur {float(free_mib):.0f} MiB frei (< {NEAR_OOM_MIB})"
        self._count("under_line_at_once")
        _LOG.emit(f"{MARK} card=0 ev=surplus_to_experts quelle={source}:under-line entscheidung=sofort grund={why}; es fehlen {short_mib:.0f} MiB")
        return False

    def rows_cleared(self) -> None:
        """``formhp_seats.note_rows_cleared``: nobody stands any more in rows somebody asked for. If the give under the line waited for them, its event comes again (now, or at the next KV tick behind a RUN)."""
        if getattr(self, "_under_line_t0", None) is None:
            return
        ex = self._surplus_ex()
        if ex is not None and hasattr(ex, "surplus_notify"):
            ex.surplus_notify("rows-cleared")

    def _victims_without_place(self, lack_mib: float) -> int:
        """qwen-sitzraum-1223: when the 5090's arena gives ``lack_mib`` (whole levels: the coldest experts of every layer alike), how many of those experts find no free place on a partner
        card -- counting the ones already on the CPU tier, which want the same places. 0 = all of them do, or nobody can say (no arena, no partner count: as before). Host tables only."""
        try:
            ex = self._surplus_ex()
            fn = getattr(ex, "victims_without_place", None)
            return max(0, int(fn(float(lack_mib)))) if callable(fn) and lack_mib > 0.0 else 0
        except Exception as exc:  # noqa: BLE001 -- the seat takes its victims as before
            self.instrument_error("Hauptverteiler._victims_without_place", exc)
            return 0

    def _decodes_now(self) -> bool:
        """qwen-1224: a decode round just ended and the exchange can move experts beside it (``formhp_move_first.decodes``). False where there is no exchange or its switch is off: everything as before."""
        mf = sys.modules.get("flliper.srt.layers.moe.formhp_move_first")
        bx = getattr(getattr(self._surplus_ex(), "v100_room", None), "_bufswap", None)
        try:
            return bool(mf is not None and bx is not None and mf.on() and mf.decodes(bx))
        except Exception as exc:  # noqa: BLE001 -- the plan line's figure, as before
            self.instrument_error("Hauptverteiler._decodes_now", exc)
            return False

    def _experts_move_first(self, lack_mib: float, ask: "SeatAsk") -> str:
        """pd-v100 1223 (no expert answers from the CPU in the decode; experten's ``HostKvElastic.clear_rows_for``): before the 5090's arena gives ``lack_mib`` for a seat beside a running decode,
        the experts that stand in those rows move to partner cards of their layer, and the seat's pages come when nobody stands there. "" = the rows can go now (nothing decodes, nobody stands there, no
        exchange, the switch is off) | the reason the seat waits; ``formhp_seats.note_rows_cleared`` rings when they are through. At most ``seat_move_wait_s()`` in one run of asks: a move that does not end
        is a defect of its own, named, and the rows go as before -- a request never waits on it for good. Never raises."""
        try:
            fn = getattr(self._surplus_ex(), "clear_rows_for", None)
            if not callable(fn) or lack_mib <= 0.0 or ask.hold or self._pf2b_rows or self._pf2b_swap_holds:
                return ""
            state, why = fn(float(lack_mib))
            if state == "ready" or (state != "moving" and int(ask.n_want) <= int(ask.base)):      # (no place on a partner card: what always ran runs on, seat_book's rule)
                self._seat_move_t0 = None
                return ""
            t0 = getattr(self, "_seat_move_t0", None)
            if t0 is None or time.monotonic() - t0[1] > 2.5:                                       # a run of asks: nobody asked for longer = a new one
                t0 = (time.monotonic(), 0.0)
            self._seat_move_t0 = (t0[0], time.monotonic())
            if time.monotonic() - t0[0] <= seat_move_wait_s():
                return str(why) or str(state)
            self._count("seat_move_wait_exhausted")
            logger.warning("%s SEAT-MOVE-WAIT EXHAUSTED: %.1f s after the first ask the experts still stand in the rows of seat %d (%s: %s) -- the rows go now, their experts answer from the CPU until "
                           "they are fetched (%s=%.1f)", MARK, time.monotonic() - t0[0], int(ask.n_want), state, why, SEAT_MOVE_WAIT_ENV, seat_move_wait_s())
        except Exception as exc:  # noqa: BLE001 -- the seat takes its victims as before
            self.instrument_error("Hauptverteiler._experts_move_first", exc)
        self._seat_move_t0 = None
        return ""

    def _give_ceiling(self, a: "Haushalt", lack_mib: float, free_over: float, who: str) -> float:
        """The grown ceiling gives ``lack_mib`` back (``HostKvElastic.shrink_ceiling``: heat-ladder victims, partner places first, CPU only without a place) so a seat / a pass
        finds free VRAM. -> the caller's free over the plan line plus the MiB freed (the mirror is not written: a derived figure is no measurement). Never raises."""
        self._give_last = (str(who), 0.0, "")          # formhp-seatflipwait-1129 (335): (who, MiB freed, the refusal's note) of THIS give
        try:
            ex = self._surplus_ex()
            if self._pf2b_rows or self._pf2b_swap_holds:   # formhp-pf5l2-1113: the rows are booked for a PF2b episode's place swap: a pass / seat does not take them back before the episode ends (named); pf5l3i: also while a swap holds rows without a booking
                self._surplus_say(f"{MARK} card=0 ev=surplus_to_experts quelle={who} entscheidung=nicht abgegeben grund=PF2b rows booked for an episode", "give:pf2b-rows")
                return free_over
            if ex is None or not hasattr(ex, "shrink_ceiling") or int(getattr(ex.arena, "k_cap", 0)) <= int(getattr(ex.arena, "slots_boot", 0)):
                return free_over
            freed, note = ex.shrink_ceiling(float(lack_mib))
            if freed > 0:
                self.surplus_given(freed, who)
                _LOG.emit(f"{MARK} card=0 ev=surplus_to_experts quelle={who} entscheidung=abgegeben gegeben={freed:.0f} MiB planlinie={a.snapshot.plan_line_mib:.0f} "
                          f"k_cap={int(getattr(ex.arena, 'k_cap', 0))} grund={note}")
                self._give_last = (str(who), float(freed), "")
                return float(free_over) + float(freed)   # the caller's own figure plus what was freed -- nothing is written into the mirror as a measurement
            self._give_last = (str(who), 0.0, str(note))
            self._surplus_say(f"{MARK} card=0 ev=surplus_to_experts quelle={who} entscheidung=nicht abgegeben grund={note}", "give:" + note.split(":")[0][:40])
        except Exception as exc:  # noqa: BLE001 -- the seat takes its victims as before
            self.instrument_error("Hauptverteiler._give_ceiling", exc)
        return free_over

    def note_lent_over_ceiling(self, a: "Haushalt", g: Any) -> None:
        """formhp-surplus-1109 (counter only): a pass_start that LENDS while the ceiling stands above the plan took, at most, the rows the surplus had grown -- the part of the lend
        the grown rows carried (``grown_then_lent_mib``; the pass waits for the victims as it always did, the rows come back at its end). O(1); never raises."""
        try:
            if int(a.snapshot.card) != 0 or not bool(getattr(g, "ok", False)) or float(getattr(g, "room_delta_mib", 0.0)) <= 0.0:
                return
            ex = self._surplus_ex()
            if ex is None or not hasattr(ex, "level_mib"):
                return
            grown = max(0, int(getattr(ex.arena, "k_cap", 0)) - int(getattr(ex.arena, "slots_boot", 0))) * float(ex.level_mib())
            if grown > 0:
                self._surplus["grown_then_lent_mib"] += min(float(g.room_delta_mib), grown)
        except Exception:  # noqa: BLE001 -- a counter
            pass

    def surplus_given(self, mib: float, why: str) -> None:
        """A pass / a seat took rows back from the grown ceiling (``shrink_ceiling`` or the room): counted for ``grown_then_lent_mib`` / ``given_mib``."""
        self._surplus["given_mib"] += max(0.0, float(mib))
        self._surplus["grown_then_lent_mib"] += max(0.0, float(mib))
        self._count("surplus_given")

    def note_free_above_plan(self, card: int, mib: float) -> None:
        """One sample of a card's free VRAM over its plan line (the ledger's background evaluation): the p50 / p90 of FEATURE-EFFECT ``surplus-experts``."""
        lst = self._surplus["above_plan_hist"].setdefault(int(card), [])
        lst.append(max(0.0, float(mib)))
        del lst[: max(0, len(lst) - 128)]

    def surplus_effect(self) -> Dict[str, float]:
        """FEATURE-EFFECT ``surplus-experts``: the grown rows' MiB, the MiB given up, the ceiling and the virtual rows, refusals, the free VRAM over the plan line per card."""
        st = self._surplus
        eff: Dict[str, float] = {"surplus_to_experts_mib": float(st["grown_mib"]), "ceiling_grows": float(st["grown_levels"]),
                                 "ceiling_shrinks": float(self.counters.get("surplus_given", 0)), "given_mib": float(st["given_mib"]),
                                 "k_cap": float(st["k_cap"]), "rows_va": float(st["rows_va"]), "grow_refused": float(st["refused"]),
                                 "grown_then_lent_mib": float(st["grown_then_lent_mib"]), "events": float(st["events"]),
                                 "peer_refused": float(self.counters.get("surplus_peer_refused", 0))}
        for _c, _v in sorted((st.get("peer_idle_mib") or {}).items()):
            eff[f"peer_idle_mib_c{int(_c)}"] = float(_v)
        worst = 0.0
        _c0_fresh = False
        for c, h in sorted(_CARDS.items()):
            try:
                v = max(0.0, float(h.snapshot.free_above_plan())) if self._fresh(h) else None
            except Exception:  # noqa: BLE001
                v = None
            if v is not None:
                self.note_free_above_plan(int(c), v)
                if int(c) == 0:
                    worst, _c0_fresh = v, True   # (delta review A8) the main figure is card 0 -- F2 fills only the 5090; the peers are keys ``_c<N>``
            hist = sorted(self._surplus["above_plan_hist"].get(int(c)) or [])
            if hist:
                eff[f"free_above_plan_c{int(c)}_p50"] = float(hist[len(hist) // 2])
                eff[f"free_above_plan_c{int(c)}_p90"] = float(hist[min(len(hist) - 1, int(math.ceil(0.9 * len(hist))) - 1)])
        try:
            _ex = self._surplus_ex()
            if _ex is not None and hasattr(_ex, "kv_ahead_effect"):
                eff.update(_ex.kv_ahead_effect())   # formhp-kvahead-1110
        except Exception:  # noqa: BLE001
            pass
        if _c0_fresh:
            eff["free_above_plan_mib"] = worst   # card 0 (delta A8 rest: without a fresh figure of card 0 the main metric is NOT observed -- a 0 would read as "target reached")
        return eff

    def _room_return(self, card: int, mib: float) -> Tuple[float, str]:
        """The default ``victim_return``: the expert rows the 5090 lent as a room (their VRAM is what the pass / the seats took) come back NOW -- the KV elastic's hand-back
        primitive ``set_transient(less)`` (rows map back, the hottest CPU experts are staged for promotion), then the account's mirror (``room_landed``). Only for card 0
        and only while no pass has the room (a lent room in use is the running prefill's). -> (MiB given back, why not / note)."""
        if int(card) != 0:
            return 0.0, f"karte {card}: Peer-/V100-Räume gibt ihr eigener Weg zurück (S4d peer_room_return / A12)"
        a = _CARDS.get(0)
        try:
            from flliper.srt import formhp_kv_elastic as _fke

            ex = _fke.installed()
        except Exception:  # noqa: BLE001
            ex = None
        if ex is None or a is None:
            return 0.0, "kein KVELASTIC-Ausführer installiert"
        old = int(getattr(ex, "transient", 0) or 0)
        if old <= 0:
            return 0.0, "kein Raum verliehen (die Experten-Zeilen stehen)"
        if a.state == IN_USE:
            return 0.0, "ein Pass hat den Raum (Rückgabe am Pass-Ende)"
        new = max(0, old - int(float(mib) * MIB))
        try:
            ex.set_transient(new)
        except Exception as exc:  # noqa: BLE001 -- ElasticRefused (a map-up in flight, no host slot count ...): named, the room's own tick returns it
            return 0.0, f"{type(exc).__name__}: {exc}"
        got = (old - int(getattr(ex, "transient", new) or 0)) / float(MIB)
        try:
            a.room_landed(float(int(getattr(ex, "transient", new) or 0)) / float(MIB))
        except Exception:  # noqa: BLE001 -- the mirror catches up at the next measurement
            pass
        return max(0.0, got), ""

    def rest_effect(self) -> Dict[str, float]:
        """FEATURE-EFFECT ``pf2b-rest``: what the freed bytes became (MiB): returned in, given to waiting seats, given back as expert rows, left free over the plan line."""
        r = self._rest
        v = sorted(r["regrant_ms"])
        return {"returned_mib": r["returned_mib"], "regranted_mib": r["regranted_mib"], "to_seats_mib": r["to_seats_mib"], "left_mib": r["left_mib"],
                "regrant_ms_p90": float(v[min(len(v) - 1, int(math.ceil(0.9 * len(v))) - 1)]) if v else 0.0, "rest_withheld": float(r["withheld"]),
                "redistribute": float(self.counters.get("redistribute", 0))}

    # -- EFF-GUARD ----------
    def note_round_sample(self, lent: bool) -> None:
        """The ledger's background evaluation (host, via ``Haushalt.note_idle``; never the round path): one sample of "the room is lent now". When DSTEP
        closed a window since the last sample (``formhp_dstep.EFF_ROUND['windows']``), the window's effective round (``['last']``) is filed beside a lent
        room (>= 80 % of its samples lent) or without one (<= 20 %); mixed windows are dropped. O(1); never raises."""
        try:
            import sys as _sys

            ds = _sys.modules.get("flliper.srt.formhp_dstep")
            er = getattr(ds, "EFF_ROUND", None) if ds is not None else None
            if not er:
                return
            w = int(er.get("windows", 0) or 0)
            st = self._effs
            if st.get("w") is None:
                st.update(w=w, n=0, l=0)
                return
            st["n"] += 1
            st["l"] += 1 if lent else 0
            if w != int(st["w"]):
                last = er.get("last")
                if last is not None and float(last) > 0:
                    self.note_seat_window(int(er.get("rows", 0) or 0), float(last))  # formhp-seats-1109: T(bs) of rule 3
                share = float(st["l"]) / max(1, int(st["n"]))
                if last is not None and float(last) > 0 and (share >= 0.8 or share <= 0.2):
                    lst = self._eff_lent if share >= 0.8 else self._eff_free
                    lst.append(float(last))
                    del lst[: max(0, len(lst) - EFF_KEEP)]
                    # review-vramboss-1109 R3: filed per load too -- a lent room stands during long prefills, i.e. under more seats than the windows
                    # without one; the effective round grows with the verify rows, so across loads "beside a room" read worse by load alone
                    rows = int(er.get("rows", 0) or 0)
                    self._eff_rows_last = rows
                    b = self._eff_by_rows.setdefault(rows, {"l": [], "f": []})
                    bl = b["l"] if share >= 0.8 else b["f"]
                    bl.append(float(last))
                    del bl[: max(0, len(bl) - EFF_KEEP)]
                    self._eff_verdict = self.eff_beside_room_worse(rows)
                st.update(w=w, n=0, l=0)
        except Exception as exc:  # noqa: BLE001 -- an instrument feed (formhp-bossfe-1109: named once per boot)
            self.instrument_error("Hauptverteiler.note_round_sample", exc)

    def eff_beside_room_worse(self, rows: Optional[int] = None) -> Tuple[Optional[bool], str]:
        """(worse, why) at the load ``rows`` (DSTEP's median verify rows; None = the load of the latest filed window): the median effective round
        beside a lent room against the windows without one AT THE SAME LOAD (both >= WAIT_MIN_SAMPLES windows); None = not measured yet (the episode
        rule stands). review-vramboss-1109 R3: worse only beyond the measured spread of the windows without a room (median beside > their p90) -- a
        median over a median flipped on noise and every flip is a return + re-lend per pass (no hysteresis, no seed: the spread is measured)."""
        if rows is None:
            rows = int(self._eff_rows_last)
        b = self._eff_by_rows.get(int(rows)) or {"l": [], "f": []}
        lw, fw = b["l"], b["f"]
        nl, nf = len(lw), len(fw)
        if nl < WAIT_MIN_SAMPLES or nf < WAIT_MIN_SAMPLES:
            return None, f"eff-Runde neben/ohne Raum bei rows={int(rows)} noch nicht gemessen ({nl}/{nf} < {WAIT_MIN_SAMPLES} Fenster)"
        ml = sorted(lw)[nl // 2]
        mf = sorted(fw)[nf // 2]
        pf = float(_p90(fw) or mf)
        return ml > pf, (f"eff-Runde neben Raum {ml:.2f} ms gegen ohne Raum {mf:.2f} ms (p90 {pf:.2f}; Median {nl}/{nf} DSTEP-Fenster bei "
                         f"rows={int(rows)})")


def card_of_tier(tier: int) -> Optional[int]:
    """The ledger / board card of a cascade tier code: 0 host, 1 / 2 the 3080 peers, 3 the CPU (no card: None), 4, 5, ... the further partner seats
    (formhp_placement.peer_tier: seat s >= 2 -> 4 + s - 2; card = seat + 1, PF2b's RANKS v100a=3, v100b=4)."""
    t = int(tier)
    if t in (0, 1, 2):
        return t
    if t == 3:
        return None
    return t - 1


def card_of_dest(key: str) -> Optional[int]:
    """A FORMHP-SWAP-DIR destination name (``cpu``, ``host``, ``peerN``, a tier code) -> its card; the CPU is -1."""
    k = str(key or "")
    if k == "cpu":
        return -1
    if k == "host":
        return 0
    if k.startswith("peer") and k[4:].isdigit():
        return int(k[4:])
    if k.isdigit():
        return card_of_tier(int(k))
    return None


# ---------------------------------------------------------------------------------------------------------------------------
# one household per card of this process
# ---------------------------------------------------------------------------------------------------------------------------
_CARDS: Dict[int, Haushalt] = {}
_CARDS_LOCK = threading.Lock()
#: formhp-vramboss-1109: THE Hauptverteiler of this process (its lock is every account's lock)
BOSS = Hauptverteiler()


def arm(card: int, total_mib: float, **kw: Any) -> Haushalt:
    with _CARDS_LOCK:
        h = Haushalt(card, total_mib, **kw)
        _CARDS[int(card)] = h
    _LOG.emit(f"{MARK} ARMED card={int(card)} total={float(total_mib):.0f} plan_line={h.snapshot.plan_line_mib:.0f} "
              f"hard_floor={h.snapshot.hard_floor_mib:.0f} (EIN Entscheider je Karte; Ereignisse pass_start/pass_end/decode_break/"
              f"request_end/swap_commit; Paket-S-Hold, Pass-Hold, Linger, LONGREST-Decke, Leih-/Hold-Preise stehen dahinter; "
              f"FLLIPER_FORMHP_VRAMHAUS=0 = alter Pfad)")
    BOSS.on_arm(h)   # formhp-vramboss-1109: the account joins the Hauptverteiler (ON line once, its KONTO line)
    return h


def _pf2b_rebook_mib() -> float:
    try:
        import sys as _sys

        m = _sys.modules.get("flliper.srt.formhp_pf2b_boot")
        return float((getattr(m, "REBOOK", None) or {}).get("mib", 0.0)) if m is not None else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def decode_return_on() -> bool:
    """``FLLIPER_FORMHP_VRAMHAUS_DECODE_RETURN`` (formhp-7xb5-1109 F5, default ON): a decode batch / a decode round in the chain never runs beside a standing room above the
    decode's need -- the whole room goes back before it (prefill-first: chunks one after another, the decode pauses; the next pass is paid by the relocation per event). 0 = the
    EPISODE-DECODE rules of before (surplus trim / the room stands across decode rounds)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_VRAMHAUS_DECODE_RETURN.get())
    except Exception:  # noqa: BLE001
        return str(os.environ.get("FLLIPER_FORMHP_VRAMHAUS_DECODE_RETURN", "1")).strip().lower() not in ("0", "false", "off", "no")


def granted_effect() -> Dict[str, float]:
    """formhp-roomoom-1110 FEATURE-EFFECT ``room-granted``: the spans (ms) from a lend's first ask to its landing, all cards: n / p50 / p90 / max (target p90 < 50 ms), and the
    switch states of the discard / physical hold. Never raises."""
    spans = sorted(float(x) for h in list(_CARDS.values()) for x in list(getattr(h, "_granted_spans", []) or []))
    e: Dict[str, float] = {"n": float(len(spans)), "phys_hold_ms": float(phys_hold_ms())}
    if spans:
        e["p50_ms"], e["max_ms"] = float(spans[len(spans) // 2]), float(spans[-1])
        e["p90_ms"] = float(spans[min(len(spans) - 1, int(math.ceil(0.9 * len(spans))) - 1)])
    rs = sorted(float(x) for h in list(_CARDS.values()) for x in list(getattr(h, "_returned_spans", []) or []))
    e["return_n"] = float(len(rs))
    if rs:
        e["return_p50_ms"], e["return_max_ms"] = float(rs[len(rs) // 2]), float(rs[-1])
        e["return_p90_ms"] = float(rs[min(len(rs) - 1, int(math.ceil(0.9 * len(rs))) - 1)])
    e["wait_phys"] = float(sum(int(h.counters.get("wait_phys", 0)) for h in list(_CARDS.values())))
    e["wait_phys_expired"] = float(sum(int(h.counters.get("wait_phys_expired", 0)) for h in list(_CARDS.values())))
    return e


def _net_off_hint(a: "Haushalt", room: float) -> str:
    """formhp-vramnext-1111: one ``why`` entry naming WHICH of the F5-1 net conditions is off (log only, the decision's numbers are untouched).
    Read only when ``room > 0`` already holds (below the plan line the miss is noise, not worth a line); the state part carries the note_pass
    explanation because the round hook notes the pass BEFORE the next pass start asks, so ``state`` misses by design most of the time."""
    st = a.state
    state_part = f"state={st}"
    if st == IN_USE:
        state_part += " (not standing; note_pass ran before this pass start)"
    return (f"F5-1 net sizing off: {state_part}, room={room:.0f} MiB, gave={bool(a._gave)}, "
            f"switch={'on' if room_net_on() else 'off'}")


def room_net_on() -> bool:
    """``FLLIPER_FORMHP_HAUS_ROOM_NET`` (formhp-f5bedarf-1110 F5-1, default ON): the pass start sizes a STANDING room net (target = need - free above the plan line - pool;
    NVML free already lacks the bytes the standing room holds). 0 = the old formula (room + need - free - pool)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_HAUS_ROOM_NET.get())
    except Exception:  # noqa: BLE001
        return str(os.environ.get("FLLIPER_FORMHP_HAUS_ROOM_NET", "1")).strip().lower() not in ("0", "false", "off", "no")


def stand_trim_on() -> bool:
    """``FLLIPER_FORMHP_HAUS_STAND_TRIM`` (formhp-f5bedarf-1110 F5-2, default ON): the pass end that leaves the room standing trims it to the last pass start's (net) target,
    the rest goes back. 0 = the whole room stands as before."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_HAUS_STAND_TRIM.get())
    except Exception:  # noqa: BLE001
        return str(os.environ.get("FLLIPER_FORMHP_HAUS_STAND_TRIM", "1")).strip().lower() not in ("0", "false", "off", "no")


def episode_decode_on() -> bool:
    """``FLLIPER_FORMHP_VRAMHAUS_EPISODE_DECODE`` (formhp-haus3080-1109, default ON): a decode batch beside a standing episode room ABOVE the last pass_start's
    grant ends the episode (the surplus nobody needs goes back to the decode); 0 = the episode keeps any room across decode batches as before."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_VRAMHAUS_EPISODE_DECODE.get())
    except Exception:  # noqa: BLE001
        return str(os.environ.get("FLLIPER_FORMHP_VRAMHAUS_EPISODE_DECODE", "1")).strip().lower() not in ("0", "false", "off", "no")


def experts_cap_mib(s: "Snapshot", o: Mapping[str, float]) -> float:
    """formhp-overbook-1109: what the card's mapped expert rows can at most be -- the card less its hard floor less the pass's need and the held pool in ``o``
    (``experts`` never exceeds the physical card: 7xb2 / 7xb4 lines showed ``experts:34204`` on a 32607 MiB card). 0 when the card's total is unknown."""
    if float(s.total_mib) <= 0:
        return 0.0
    return max(0.0, float(s.total_mib) - float(s.hard_floor_mib) - float(o.get(PASS, 0.0)) - float(o.get(POOL, 0.0)))


def clamp_experts(a: "Haushalt", o: Dict[str, float], s: "Snapshot") -> None:
    """formhp-overbook-1109 (7xb4 ``..._aeb82714d6_1109_204500``: 6 x ``FORMHP-VRAMHAUS card=0 ... experts:-1346`` / ``experts:-180``; 7xb2 ``experts`` to 34204 MiB on a 32607 MiB
    card): the mirror's experts owner stays inside [0, card - floor - pass - pool] in every published snapshot. The causes are fixed where they arise (the lend is capped at the
    experts that are mapped, the pass end credits what the MIRROR lent, not the consumer's figure); this is the net under them -- counted (``experts_clamped``), never silent."""
    v = o.get(EXPERTS)
    if v is None:
        return
    hi = experts_cap_mib(s, o)
    if v < 0.0:
        o[EXPERTS] = 0.0
        a._count("experts_clamped")
    elif hi > 0.0 and v > hi + 1e-6:
        o[EXPERTS] = hi
        a._count("experts_clamped")


def peer_on() -> bool:
    """``FLLIPER_FORMHP_VRAMHAUS_PEER`` (S5a, default ON): households for the partner cards (3080) in the HOST process, mirrored from the peer board."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_VRAMHAUS_PEER.get())
    except Exception:  # noqa: BLE001
        return str(os.environ.get("FLLIPER_FORMHP_VRAMHAUS_PEER", "1")).strip().lower() not in ("0", "false", "off", "no")


def _peer_lines(card: int) -> Tuple[float, float, float, str]:
    """(total, plan line, hard floor, source) of a peer card: its plan-ledger booking (its own user reserve + near-OOM 400 + its OOM step; plan line =
    its reserve + the 1-GB plan target), else the peer board's lines."""
    try:
        import sys as _sys

        vl = _sys.modules.get("flliper.srt.formhp_vram_ledger")
        pl = vl.plan() if vl is not None else None
        if pl is not None and int(card) < len(pl.cards):
            b = pl.cards[int(card)]
            return float(b.total_mib), float(b.user_reserve_mib) + PLAN_FREE_MIB, float(b.floor_mib), "plan ledger"
    except Exception:  # noqa: BLE001 -- the board's lines below
        pass
    return 0.0, float(PLAN_FREE_MIB), float(NEAR_OOM_MIB), "default lines (no plan ledger)"


def _peer_lines_now(card: int, pv: Any) -> Dict[str, float]:
    """The lines of a partner card whose user reserve others hold a part of already: beside the free memory just read only the rest of it has to stay free. {} = no reserve, the lines of the arming stand."""
    vl = sys.modules.get("flliper.srt.formhp_vram_ledger")
    pl = vl.plan() if vl is not None else None
    r = float(pl.cards[int(card)].user_reserve_mib) if pl is not None and int(card) < len(pl.cards) else 0.0
    if r <= 0.0 or not hasattr(pv, "reserve_taken_mib"):
        return {}
    _total, plan, hard, _src = _peer_lines(int(card))
    taken = pv.reserve_taken_mib(int(card), r)
    return {"plan_line_mib": plan - taken, "hard_floor_mib": hard - taken}


def _peer_lend_ok(card: int) -> bool:
    """S5b-P: a 3080 lends rows while its peer stage pool is on and its peer never refused a LEND (formhp_peer_rows.HOST_NOT_LENDABLE)."""
    import sys as _sys

    pr = _sys.modules.get("flliper.srt.formhp_peer_rows")   # loaded by the S5b-P path when it runs (module lookup: no import in a decision)
    if not bool(pr is not None and pr.enabled() and int(card) not in pr.HOST_NOT_LENDABLE):
        return False
    if int(card) in _V100:
        # v100lend-host-1110: a V100 lends only with the geometry its join reported (and the host accepted): no geometry = no way to know which chunks leave (contract v2 §5.1)
        from flliper.srt import formhp_peer_release as _rel

        return bool(_rel.ready(int(card)))
    return True


def _arm_peer(card: int, why: str) -> Haushalt:
    """Arm the 3080 household of ``card`` with its measured lines (plan ledger: its reserve + near-OOM + OOM step) and its S5b-P lend state."""
    total, plan, hard, src = _peer_lines(int(card))
    h = arm(int(card), total, plan_line_mib=plan, hard_floor_mib=hard, lend_ok=_peer_lend_ok(int(card)))
    h.measure(src={"linien": src})
    h.armed_why = str(why)
    return h


#: formhp-haus3080-1109: the 3080 cards whose households were armed at the board's attach (boot), not at a first ask
_PEERS_AT_BOOT: Dict[int, str] = {}
#: formhp-haus3080boot-1109: cards a ``register_peers`` caller has claimed (checked and set under ``_CARDS_LOCK``; the second caller skips)
_PEERS_CLAIMED: set = set()


def register_peers(cards, why: str = "peer board attached") -> Tuple[int, ...]:
    """formhp-haus3080-1109 DEFEKT 1 (230v7x6 4a0f9ca61: only "FORMHP-VRAMHAUS ARMED
    card=0/3/4" -- the 3080 households were armed at their first ASK, and only PF2b's stage booking / chunk_fit asked, so with PF2b inactive they never
    existed): every TP partner card's household is armed at the EVENT its peer board is attached in the host process (``formhp_peer_vram.attach_host``,
    HostPeerCold construction -- once, at boot; never a poll, never the peer's round path), with its measured lines and its S5b-P lend state; its free
    follows the board at every ask and the ledger's background evaluation (``partner_effect_tick``) like the V100s'. V100 cards (``register_v100``) are
    left to their own mirror. -> the cards armed now."""
    if not enabled() or not peer_on():
        return ()
    done = []
    for c in cards or ():
        c = int(c)
        if c == 0 or c in _V100:
            continue
        with _CARDS_LOCK:   # formhp-haus3080boot-1109: idempotent across callers (construct + board attach race): ONE caller claims the card, the rest skip
            if c in _CARDS or c in _PEERS_CLAIMED:
                continue
            _PEERS_CLAIMED.add(c)
        try:
            h = _arm_peer(c, why)
            _PEERS_AT_BOOT[c] = str(why)
            import sys as _sys

            pv = _sys.modules.get("flliper.srt.formhp_peer_vram")
            v = pv.view(c) if pv is not None else None
            published = bool(v) and (float(v.get("free", 0.0)) > 0 or float(v.get("rounds", 0.0)) > 0)
            if published:
                h.measure(free_mib=float(v.get("free", 0.0)) + float(v.get("ret", 0.0)), src={"frei": "peer board free + trimmable"},
                          t=(float(v["pub_t"]) if float(v.get("pub_t", 0.0)) > 0.0 else None))
            _LOG.emit(f"{MARK} PEER card={c} armed at boot ({why}): lines {h.snapshot.src.get('linien', '?')}, plan line {h.snapshot.plan_line_mib:.0f} "
                      f"hard floor {h.snapshot.hard_floor_mib:.0f} MiB, lend {'on (S5b-P peer rows)' if h.snapshot.lend_ok else 'off (S5b-P not available)'}, "
                      f"free {'from the board' if published else 'at the peer first round start'} (FLLIPER_FORMHP_VRAMHAUS_PEER=0 = no 3080 household)")
            done.append(c)
        except Exception as exc:  # noqa: BLE001 -- named, the next ask arms it as before
            with _CARDS_LOCK:
                _PEERS_CLAIMED.discard(c)
            _LOG.emit(f"{MARK} PEER card={c} not armed at boot: {type(exc).__name__}: {exc} (armed at its first ask)", logging.WARNING)
    return tuple(done)


def _peer_refresh(card: int) -> Optional[Haushalt]:
    """S5a: the 3080 household of ``card`` in the host process -- armed on first use, its free = the peer board's free + trimmable MiB (published by the peer at its
    EVENTS and at least every ``formhp_peer_vram.PUB_MAX_AGE_S`` at a round boundary, formhp_peer_vram.round_start), read HERE at the asking event (no poll, never the
    peer's round path). The free of the PHYSICAL card is asked of NVML at this event (``formhp_peer_vram.nvml_free_mib``: nothing aged, a foreign allocation since the
    peer's last publication is seen now); only the allocator cache a trim could return stays the peer's (``ret``, while fresh). Without NVML / a card UUID the fallback is the peer's
    figure: N1 (delta review): the reading is stamped with the PEER's publication time (``pub_t``, CLOCK_MONOTONIC), never with when the host looked, so
    ``FREE_FRESH_S`` ages it against the publication: a figure the peer did not renew counts no free (the OOM-safe direction). Lending stays off (``lend_ok`` False) until
    S5b unmaps peer rows. None without a board."""
    import sys as _sys

    pv = _sys.modules.get("flliper.srt.formhp_peer_vram")
    v = pv.view(int(card)) if pv is not None else None
    if v is None:
        return None
    h = _CARDS.get(int(card))
    if h is None:
        h = _arm_peer(int(card), "first ask")
    nv = pv.nvml_free_mib(int(card)) if hasattr(pv, "nvml_free_mib") else None   # the physical card's free, read NOW at this planning event
    if nv is not None:
        ret = float(v.get("ret", 0.0)) if not (float(v.get("pub_t", 0.0)) > 0.0 and time.monotonic() - float(v["pub_t"]) > FREE_FRESH_S) else 0.0
        h.measure(free_mib=float(nv) + ret, live_free_mib=float(nv) + ret, src={"frei": "NVML free of the physical card (read at this event) + the peer's trimmable cache"}, **_peer_lines_now(int(card), pv))
    elif float(v.get("free", 0.0)) > 0 or float(v.get("rounds", 0.0)) > 0:   # formhp-haus3080-1109: an unpublished board row (0 / 0) is no measurement
        h.measure(free_mib=float(v.get("free", 0.0)) + float(v.get("ret", 0.0)), live_free_mib=-1.0, src={"frei": "peer board free + trimmable"},
                  t=(float(v["pub_t"]) if float(v.get("pub_t", 0.0)) > 0.0 else None))   # N1: the PEER's stamp (0 = a board without the column: the host's read time as before)
    # S5b-P: rows lendable while the peer stage pool is on and this card's peer never refused a LEND (formhp_peer_rows.HOST_NOT_LENDABLE)
    ok = _peer_lend_ok(int(card))
    _publish_lend_ok(h, ok)
    _peer_ceiling(h, int(card), nv)
    try:   # formhp-roomoom-1110: this planning event is also the READ POINT of the card's arena ack ring (a cheap pending() look, the drain only when it says so)
        from flliper.srt import formhp_vram_arena_acct as _aa

        _aa.drain_arena_acks(BOSS, int(card))
    except Exception:  # noqa: BLE001 -- an instrument of the account
        pass
    return h


def _publish_lend_ok(h: Haushalt, ok: bool) -> None:
    """Publish the household's ``lend_ok`` when it changed (non-blocking: a busy lock keeps the old value until the next event)."""
    if bool(ok) != bool(h.snapshot.lend_ok) and h._lock.acquire(blocking=False):
        try:
            h._publish(lend_ok=bool(ok))
        finally:
            h._lock.release()


def _peer_ceiling(h: Haushalt, card: int, nvml_free: Optional[float] = None) -> Optional[float]:
    """pf2bfix-1110 (B), pf2b5k-1110 (Ae2: ONE function for every partner card -- the 3080s AND the V100, no second one): a partner card's ``room_ceiling_mib`` -- the field tails its place swap can empty (``formhp_peer_rows.lendable_mib``: the cascade mirror's
    ``peer_room_boss_info``, no device read) -- set at the SAME asking / planning event that read the card's free by NVML (free per NVML at the
    planning event, never "reported"). Before this nobody set it for a 3080 (only ChunkFit did, for the host): ``pass_start`` read ``ceil_ok = card == 0 or
    ceiling > 0`` and refused EVERY stage ask beyond free + trimmable with (7xc3: 3099 MiB on
    3080a, covers 133). One household for all five cards: the same field, the same rule, the consumer measures. Without the rows mechanism (module not
    loaded / no driver / switch off) the ceiling stays 0 = nothing to lend, as before. -> the ceiling set, None = no figure. Never raises."""
    import sys as _sys

    if _SCHED_TID[0] is not None and threading.get_ident() != _SCHED_TID[0]:
        # pf2bfix2-1110 (N2): the mirror (``peer_room_boss_info``) is the SCHEDULER thread's reader -- the gate's worker (cover_caps) and the ledger's background
        # evaluation (partner_effect_tick) read the ceiling the scheduler's last planning event set, they never compute it
        return None
    pr = _sys.modules.get("flliper.srt.formhp_peer_rows")   # module lookup, like _peer_lend_ok: no import inside a decision
    fn = getattr(pr, "lendable_mib", None) if pr is not None else None
    if fn is None:
        return None
    try:
        c = fn(int(card))
        if c is None:        # N2: NO reading (no driver / the mirror raised) is not "0 MiB": the ceiling the last good reading set stands
            return None
        c = float(c)
    except Exception as exc:  # noqa: BLE001 -- no figure: the ceiling stays as it was (0 = nothing to lend), named once per card
        if card not in _CEIL_ERR:
            _CEIL_ERR.add(card)
            _LOG.emit(f"{MARK} PEER card={card} room ceiling not read: {type(exc).__name__}: {exc} (ceiling stays {h.snapshot.room_ceiling_mib:.0f} MiB)", logging.WARNING)
        return None
    c = max(0.0, c)
    old = float(h.snapshot.room_ceiling_mib)
    if abs(c - old) < 0.5:
        return c
    if h.measure(room_ceiling_mib=c, src={"decke": "formhp_peer_rows.lendable_mib (cascade mirror: tail rows the place swap can empty), read at the asking event"}):
        _LOG.emit(f"{MARK} PEER card={card} room ceiling {old:.0f} -> {c:.0f} MiB (lendable rows of the mirror; free {'by NVML' if nvml_free is not None else 'from the board'} "
                  f"{h.snapshot.free_mib:.0f} MiB at this event): a stage ask beyond free + trimmable {'can now be lent' if c > 0 else 'has nothing to lend'}")
    return c


#: cards whose ceiling read failed (named once)
_CEIL_ERR: set = set()
#: pf2bfix2-1110 (N2): the SCHEDULER thread's id, registered by ``mark_planning_event`` at the long-rest episode's begin (formhp_pf2b_gate.episode_begin, a scheduler
#: event); None (a unit test, no registration) = every thread may set the ceiling as before
_SCHED_TID: list = [None]


def mark_planning_event() -> None:
    """The scheduler thread's PLANNING EVENT (episode begin): register this thread as the one that reads the peer mirror and refresh the ceiling of every armed 3080
    household NOW, before the gate's worker plans -- the plan and its cap re-measurement then read a ceiling of this event. Never raises."""
    try:
        _SCHED_TID[0] = threading.get_ident()
        for c, h in list(_CARDS.items()):
            if int(c) != 0:   # v100lend-host-1110: the V100 households too (their ceiling = the yield of their tails, the same scheduler-thread reader)
                _peer_ceiling(h, int(c), None)
                if int(c) in _V100:
                    _publish_lend_ok(h, _peer_lend_ok(int(c)) and float(h.snapshot.room_ceiling_mib) > 0.0)
    except Exception as exc:  # noqa: BLE001 -- an instrument of the planning event
        BOSS.instrument_error("mark_planning_event", exc)


# -- V100 households (formhp-vramhaus-1108) ----------------------
#: the V100 peer's slot word 7: :func:`pack_v100_word` (the peer's writer, imported there) and :func:`unpack_v100_word` are the one layout (einecode S2)
V100_VRAM_TAG = 0xA5
#: a heartbeat older than this = the peer's figures are stale (the peer beats every 100 ms, publishes every 5th beat)
V100_STALE_S = 2.0
#: card -> {"read": () -> (word7, beat_ns), "total": MiB, "label": str, "plan": MiB}
_V100: Dict[int, Dict[str, Any]] = {}


def v100_on() -> bool:
    """``FLLIPER_FORMHP_VRAMHAUS_V100`` (default ON): households for the V100 cards, mirrored from their board word; 0 = get(v100 card) is None."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_VRAMHAUS_V100.get())
    except Exception:  # noqa: BLE001
        return str(os.environ.get("FLLIPER_FORMHP_VRAMHAUS_V100", "1")).strip().lower() not in ("0", "false", "off", "no")


def unpack_v100_word(w: int) -> Optional[Dict[str, int]]:
    """The V100's VRAM word -> {free, swap, stage, seq} MiB; None = not published (0 / another tag)."""
    w = int(w)
    if (w >> 56) & 0xFF != V100_VRAM_TAG:
        return None
    return {"free": w & 0xFFFF, "swap": (w >> 16) & 0xFFFF, "stage": (w >> 32) & 0xFFFF, "seq": (w >> 48) & 0xFF}


def pack_v100_word(free_mib: int, swap_mib: int, stage_mib: int, seq: int) -> int:
    """The V100's VRAM word (board slot word 7), the inverse of :func:`unpack_v100_word`: bits 0-15 free MiB, 16-31 swap room MiB, 32-47 PF2b stage MiB, 48-55 a sequence
    byte, 56-63 ``V100_VRAM_TAG``; every figure clamped to 16 bits. THE layout (einecode S2): the V100 peer packs with this function, the host unpacks with its partner."""
    def c(x: int) -> int:
        return max(0, min(0xFFFF, int(x)))

    return c(free_mib) | (c(swap_mib) << 16) | (c(stage_mib) << 32) | ((int(seq) & 0xFF) << 48) | (V100_VRAM_TAG << 56)


def is_release_card(card: int) -> bool:
    """formhp-onecat-lend-1125 (221d): does this card lend by RELEASE? A registered V100 seat (the external partner's join, ``_V100``) -- or a V100 WORLD MEMBER whose
    release geometry the host holds (formhp_peer_release.ready: (221) / (221c)).

    Z1D28 (02c961f56c), the first boot whose members reported a geometry: "VRAMHAUS card=3 ev=pass_start consumer=pf2b-stage need=4619(priced) ...
    entscheidung=grant room 0->2595 (+2595) ... grund=fits" -- the room was GRANTED -- and then nothing for tier 4 / 5 (no victims, no ROWS LEND), the ARM went out,
    "card=v100a episode=1 ARM refused: ... VramRefused: reason=vram need=4320 free=2791", every episode fell to today's path. ``_account_rows`` asked "is an
    asking card in ``_V100``" before it read the release rows: a member is a partner household (``_peer_refresh``), never in ``_V100``, so no release room was
    ever started for it. Never raises."""
    c = int(card)
    if c in _V100:
        return True
    if c < 3:
        return False
    try:
        from flliper.srt import formhp_peer_release as _rel

        return bool(_rel.ready(c))
    except Exception:  # noqa: BLE001 -- no verdict: not a release card
        return False


def register_v100(card: int, read: Callable[[], Tuple[int, int]], total_mib: float, label: str = "", plan_mib: float = 0.0, bdf: str = "",
                  graph_mib: float = 0.0, work_mib: float = 0.0, max_rows: int = 0) -> None:
    """formhp_v100_host.register_v100_households: a SERVING V100 seat's household source (armed at the first ask with a published word). ``bdf`` = the seat's PCI bus id: its free
    memory is read from the V100 NVML helper at every ask (``formhp_peer_vramask``; the peer's word stays the fallback and the source of its swap / stage figures).
    formhp-v100eager-1109 (b1): ``graph_mib`` = the decode round graphs' pool, MEASURED by the peer after its capture (free memory before / after), booked
    as the card's GRAPH owner; ``work_mib`` = the one shared DecodeWork (inside the expert plan, named here beside the pools).
    formhp-v100bs32-1109: ``max_rows`` = the peer's REPORTED decode row cap (reply ``max_decode_rows``; 0 = a peer that reports none: the legacy 64) -- the seat runtime
    lifts its V100 admission cap from it (:func:`v100_max_rows`)."""
    _V100[int(card)] = {"read": read, "total": float(total_mib), "label": str(label), "plan": float(plan_mib), "graph": float(graph_mib),
                        "work": float(work_mib), "bdf": str(bdf or ""), "max_rows": int(max_rows)}
    BOSS.armed_at.setdefault(int(card), time.monotonic())   # formhp-bossfe-1109: the KONTO ``ungemessen`` grace runs from the registration
    _LOG.emit(f"{MARK} V100 card={int(card)} registered ({label}; total {float(total_mib):.0f} MiB, expert plan {float(plan_mib):.0f} MiB, decode graph pools "
              f"{float(graph_mib):.1f} MiB measured + DecodeWork {float(work_mib):.1f} MiB booked as owner {GRAPH}): household mirrored "
              f"from its board word at every ask (free, swap room, PF2b stage)")


def v100_cards() -> Tuple[int, ...]:
    return tuple(sorted(_V100))


def release_room_card(card: int) -> bool:
    """v100lend-host-1110: a card whose room is a RELEASE room (a V100: PF2b's episode lends its tail, the stage window / tensors / graph pools allocate from the freed bytes).
    Its room lives exactly as long as the PF2b episode -- the 5090's own room ticks (S4b) never return it."""
    return int(card) >= 3   # PF2b's card numbering: 0 the 5090, 1 / 2 the 3080s, 3 / 4 the V100s (further partner seats)


def v100_max_rows() -> Optional[int]:
    """formhp-v100bs32-1109: the decode rows every registered V100 seat carries under a graph -- the MINIMUM of their reported caps (a peer that reports none counts the
    legacy ``formhp_rows.V100_LEGACY_MAX_ROWS`` = 64); None = no V100 in the world (no limit). The seat runtime's admission cap is ``this // tokens_per_bs``."""
    if not _V100:
        return None
    from flliper.srt.formhp_rows import V100_LEGACY_MAX_ROWS

    return min(int(src.get("max_rows") or 0) or int(V100_LEGACY_MAX_ROWS) for src in _V100.values())


def v100_legacy_cards() -> Tuple[int, ...]:
    """formhp-sitze16-1110 (review A6): the registered V100 cards whose peer reported NO ``max_decode_rows`` (an old peer: the legacy rows apply) -- told apart from a peer that REPORTED 64."""
    return tuple(sorted(c for c, src in _V100.items() if not int(src.get("max_rows") or 0)))


def partner_effect_tick(now: Optional[float] = None) -> int:
    """The ledger's background evaluation: every armed partner household (3080 mirrors, V100) refreshed and folded into its own line (rate-limited per
    card by ``effect_tick``). Never on the round path; never raises. -> lines folded."""
    n = 0
    for card in sorted(set(c for c in list(_CARDS) if int(c) != 0) | set(_V100)):
        try:
            h = get(int(card))
            if h is not None and effect_tick(h, now):
                n += 1
        except Exception as exc:  # noqa: BLE001
            BOSS.instrument_error(f"partner_effect_tick.card{int(card)}", exc)
    return n


#: the planning event's NVML reading of a V100 is what the booking, the episode price and the ledger tick use; older than this there is NO current figure for them: the planner names
#: the card and gives it no stage -- the board word never fills in (free VRAM per NVML at the planning event, never a reported word)
#: (formhp-v100vramask-1110, ONE ask per planning event on the gate worker, none on the scheduler thread / the tick)
V100_EVENT_READING_MAX_S = 2.5


def _v100_refresh(card: int, now_ns: Optional[int] = None, ask: bool = False, booking: bool = False) -> Optional[Haushalt]:
    """The V100 household of ``card`` -- armed on first use with a published word. Its free memory is, in this order: the PLANNING EVENT's NVML reading of the seat (``ask=True``
    makes it NOW: one ask over the seat's socket, no follow-up when it missed (review F6), the gate
    worker's ``v100_event_ask``; every other caller -- the booking on the scheduler thread, the episode price, the
    ledger tick -- takes the last such reading, with its age, while it is not older than ``V100_EVENT_READING_MAX_S``), else the word's free (a stale heartbeat counts no free:
    the household then reads its free as stale, the OOM-safe direction). Never an ask unless ``ask``. v100lend-host-1110: it LENDS (its tail is RELEASED, ``room_in_nvml``) once its join reported a geometry (``_peer_lend_ok``) AND pf2b5k-1110: its room ceiling (``_peer_ceiling``) is > 0; ``free_effective`` = the planning event's NVML free minus the room's unused part (room and
    stage as they stood AT that event); the ceiling is the yield of its tails (``_peer_ceiling``). formhp-roomoom-1110: the event's NVML reading is also ``live_free_mib`` (the Live-Deckel), the word's free is not (-1)."""
    src = _V100.get(int(card))
    if src is None:
        return None
    w, beat = src["read"]()
    d = unpack_v100_word(w)
    if d is None:
        h0 = _CARDS.get(int(card))     # not published yet (before SERVING / switch off on the peer): an armed household keeps its last figures
        if h0 is not None and isinstance(getattr(h0, "v100", None), dict):
            h0.v100["free_src"] = "none"   # ... but they are not CURRENT (formhp-v100vramask-1110: v100_free_now gives nothing)
        return h0
    h = _CARDS.get(int(card))
    if h is None:
        total = float(src["total"]) or float(d["free"])
        plan, hard, lsrc = float(PLAN_FREE_MIB), float(NEAR_OOM_MIB), "default lines (V100: no plan ledger)"
        h = arm(int(card), total, plan_line_mib=plan, hard_floor_mib=hard, lend_ok=False, room_in_nvml=True)   # until a ceiling is read (``_peer_ceiling`` below): no lend path
        h.measure(src={"linien": lsrc})
    now_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
    fresh = int(beat) > 0 and (now_ns - int(beat)) / 1e9 <= V100_STALE_S
    h.v100 = dict(d, fresh=int(fresh), label=src.get("label", ""))
    _nv2 = None
    asked = False
    if ask and src.get("bdf"):
        try:   # The driver's free memory of the physical V100 (the seat's fresh NVML measurement, ASKED NOW over the seat's path socket -- formhp-v100vramask-1110): nothing aged, a foreign allocation is seen at once
            from flliper.srt import formhp_peer_vramask as _nv2

            r = _nv2.ask_reading(src["bdf"], **({"fresh": True} if booking else {}), alive=lambda: (lambda b: int(b) > 0 and (time.monotonic_ns() - int(b)) / 1e9 <= V100_STALE_S)(src["read"]()[1]))   # ONE ask per planning event, no follow-up (review F6 / never re-check, fix the cause at the source); this is the ONE call site with ask=True -- the scheduler path (ask=False) never asks
            asked = True
            if r is not None:
                src["event"] = {"free": float(r["free"]), "mono_ns": time.monotonic_ns() - int(float(r["age_ms"]) * 1e6), "age_ms": float(r["age_ms"]), "t_ns": int(r["t_ns"])}
            else:
                src.pop("event", None)   # THIS event got no answer: an earlier event's reading must not stand in for it (the word, counted)
        except Exception:  # noqa: BLE001 -- the peer's word
            pass
    _own = {STAGING: float(d["swap"]), PASS: float(d["stage"])}
    if float(src.get("graph", 0.0)) > 0.0:
        _own[GRAPH] = float(src["graph"])   # formhp-v100eager-1109 (b1): the decode graph pools, measured after the capture
    # v100lend-host-1110 (contract v2 §5.6): a V100 RELEASES its lent tail, so the room is IN the driver's free figure. free_effective = free - the room's UNUSED part (room - the stage
    # the peer measured): the part the episode's consumer will fill must not count as free a second time. The correction uses the room and the stage AS THEY STOOD at the reading:
    # the planning event's NVML reading is a snapshot (the booking after it lends the room: the reading does not move, so neither may the room it is corrected by).
    # Invariant: free_effective is the free of BEFORE the room, whatever of it the stage has taken since. (A 3080's lent rows are not in its NVML free: its rule stays.)
    if asked and src.get("event") is not None:
        stage_ev = float(d["stage"])
        try:   # the stage of the SAME answer as the NVML free (one instant), else the heartbeat word's
            ls = _nv2.last_stage_mib(src["bdf"]) if _nv2 is not None else None
            if ls is not None:
                stage_ev = ls
        except Exception:  # noqa: BLE001 -- the word's figure
            pass
        src["event"]["room"], src["event"]["stage"] = float(h.snapshot.room_mib()), stage_ev
    ev = src.get("event")
    ev_age = (now_ns - int(ev["mono_ns"])) / 1e9 if ev else None
    ev_free = None
    if ev is not None and ev_age is not None and ev_age <= V100_EVENT_READING_MAX_S:
        unused_ev = max(0.0, float(ev.get("room", h.snapshot.room_mib())) - float(ev.get("stage", d["stage"])))
        ev_free = float(ev["free"])
        h.v100["fresh"] = 1
        h.v100["free_src"] = "nvml"
        h.v100["free_age_ms"] = round(ev_age * 1e3, 1)
        h.v100["free_t_ns"] = int(ev["t_ns"])
        h.measure(free_mib=max(0.0, ev_free - unused_ev), live_free_mib=ev_free, t=(float(h.clock()) - ev_age), owners=(_own if fresh else None),
                  src={"frei": f"V100 driver free of {src['bdf']} (planning-event NVML ask, {ev_age * 1e3:.0f} ms old) - the room's unused {unused_ev:.0f} MiB"})
    elif fresh:
        unused = max(0.0, float(h.snapshot.room_mib()) - float(d["stage"]))
        h.v100["free_src"] = "none"   # the household still MEASURES from the board word for its own lines (h.measure below keeps it), but no PLANNING reader sees the figure: the planning figure is the event's NVML ask only
        h.v100["free_age_ms"] = round((now_ns - int(beat)) / 1e6, 1)
        h.measure(free_mib=max(0.0, float(d["free"]) - unused), live_free_mib=-1.0, owners=_own,
                  src={"frei": f"V100 board word 7 (seq {d['seq']}) - the room's unused {unused:.0f} MiB"})   # formhp-roomoom-1110: the board word is a reported value, no live reading of this event
    else:
        h.v100["free_src"] = "none"   # no usable reading and a stale heartbeat: the household's last free figure is OLD -- :func:`v100_free_now` gives nothing
    if asked and h.v100["free_src"] != "nvml" and _nv2 is not None:
        try:   # the ask was made and gave nothing: the board word (fresh heartbeat) or no figure at all, counted on the FEATURE-EFFECT line
            _nv2.note_fallback(bool(fresh))
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    # the same planning event: lend state, ceiling (the yield of the tails, read from the scheduler-thread mirror) and the price of one place of THIS card
    _peer_ceiling(h, int(card), ev_free)   # pf2b5k-1110: the lend path stands exactly when the join reported a geometry AND the ceiling is > 0
    _publish_lend_ok(h, _peer_lend_ok(int(card)) and float(h.snapshot.room_ceiling_mib) > 0.0)
    try:
        from flliper.srt import formhp_peer_release as _rel

        g = _rel.geometry(int(card))
        eb = (float(g.expert_bytes) / (1 << 20)) if g is not None else 0.0
        if eb > 0.0 and (abs(h.snapshot.slot_mib - eb) > 1e-6 or abs(h.snapshot.move_mib - eb) > 1e-6):
            h.measure(slot_mib=eb, move_mib=eb)   # one slot = one expert's home on THIS card: lend_slots / victims count experts, not the 3080's layer rows
    except Exception as exc:  # noqa: BLE001 -- the price of a place is a figure of the grant's arithmetic; named
        BOSS.instrument_error("v100_refresh.slot", exc)
    try:   # formhp-roomoom-1110: the V100's planning event reads its ack ring too (the same read point as a 3080's ``_peer_refresh``)
        from flliper.srt import formhp_vram_arena_acct as _aa

        _aa.drain_arena_acks(BOSS, int(card))
    except Exception:  # noqa: BLE001 -- an instrument of the account
        pass
    return h


def _why_no_lend(s: "Snapshot") -> str:
    """v100lend-host-1110 H1: the refusal text of a card that cannot lend, PER KIND of card. A 3080: the ROWS switch / a refused LEND (as before). A V100 (``room_in_nvml``, a release card):
    the geometry its join reported (none / refused by the host's check), a boot ban from a permanent NACK, or the switch -- never the 3080's text for a card that was never built to lend."""
    if not s.room_in_nvml:
        return "Karte gesperrt oder FLLIPER_FORMHP_PEER_ROWS=0"
    try:
        import sys as _sys

        from flliper.srt import formhp_peer_release as _rel

        pr = _sys.modules.get("flliper.srt.formhp_peer_rows")
        if not _rel.ready(int(s.card)):
            return f"V100 {int(s.card)} leiht nicht: keine nutzbare Geometrie ({_rel.why_not(int(s.card))})"
        if pr is not None and int(s.card) in pr.HOST_NOT_LENDABLE:
            return f"V100 {int(s.card)} gesperrt für diesen Boot: {pr.HOST_NOT_LENDABLE[int(s.card)]}"
        if pr is not None and not pr.enabled():
            return "FLLIPER_FORMHP_PEER_ROWS=0"
    except Exception:  # noqa: BLE001 -- the text only
        pass
    return "V100 leiht nicht (Raum läuft schon / Schalter)"


def v100_lend_ceiling(card: int) -> float:
    """v100lend-host-1110 H7: the MiB the V100's household can LEND to a stage episode at most (its ``room_ceiling_mib``: the yield of the tails above the pinned experts / ring
    seed, set at the scheduler thread's planning events) -- 0 when the card cannot lend (no geometry / banned / the switch off / not armed). No device read: the planner
    adds it to the card's measured free (``v100_free_now``, already without the room's unused part) to know what an episode may ask of the card."""
    h = _CARDS.get(int(card)) if int(card) in _V100 else None
    if h is None:
        return 0.0
    s = h.snapshot
    return float(s.room_ceiling_mib) if s.lend_ok else 0.0


class V100Reading(NamedTuple):
    """One V100's free MiB as of a planning event: ``src`` is ``nvml`` ONLY (the seat's NVML, measured at the event -- a board word never becomes this reading); ``t_ns`` = the peer's
    measurement time (wall clock); ``mono_ns`` = the same moment on this host's monotonic clock (the age is ``now - mono_ns``)."""

    free: float
    src: str
    t_ns: int
    mono_ns: int


def v100_event_ask() -> Dict[int, Optional[V100Reading]]:
    """formhp-v100vramask-1110: THE planning event's reading of every registered V100 -- ONE ask per card, made now (the gate worker, ``formhp_pf2b_gate._plan_into``, before
    ``cover_caps`` and ``plan``). The reading (value, age, the peer's ``t_ns``) is kept on the card and is what ``get`` / ``v100_free_now`` -- the booking on the scheduler thread, the
    episode price, the ledger tick, ``formhp_pf2b_stages.rates`` -- return afterwards; none of those asks. -> ``{card: V100Reading | None}``."""
    out: Dict[int, Optional[V100Reading]] = {}
    if not enabled() or not v100_on():
        return out
    for card in sorted(_V100):
        try:
            h = _v100_refresh(int(card), ask=True)
        except Exception as exc:  # noqa: BLE001 -- named once per boot
            BOSS.instrument_error("v100_event_ask", exc)
            h = None
        d = getattr(h, "v100", None) if h is not None else None
        if not d or d.get("free_src") != "nvml":   # no fresh NVML answer at this event (also no board word): this card gets no reading, named by the planner
            out[int(card)] = None
        else:
            ev = _V100[int(card)]["event"]
            out[int(card)] = V100Reading(float(h.snapshot.free_mib), "nvml", int(ev["t_ns"]), int(ev["mono_ns"]))
    return out


class BookingAsk(NamedTuple):
    """formhp-pf2bfresh-1113: the result of ONE V100's FRESH ask at the booking. ``ok`` = the answer to THIS ask (sent and awaited now, deadline ``formhp_peer_vramask.BOOKING_DEADLINE_S``) stands
    as the card's reading (age ``age_ms`` on arrival); not ok = ``why`` names the failure (the peer ``bdf`` / ``label``, ``ms`` = how long the booking's thread waited)."""

    ok: bool
    bdf: str
    label: str
    ms: float
    age_ms: Optional[float]
    why: str


def v100_booking_ask(cards: Any) -> Dict[int, BookingAsk]:
    """formhp-pf2bfresh-1113: the BOOKING
    is a planning event that books VRAM, so it takes a FRESH V100 measurement: for every registered V100 of ``cards`` one ask is sent NOW and THIS ask's answer is awaited (the client's
    deadline, 20 ms, then ``AskLate``; a card that missed a deadline < ``BOOKING_BREAKER_S`` ago is ``BookingSkipped`` at once). ``_v100_refresh(card, ask=True)`` then stores it as the card's event
    reading and measures the household with it -- the figure the booking's ``pass_start`` decides on is the booking's own, not the age-limited one of the gate worker's planning event
    (that one is seconds old when the prefill passes of PFPAUSE queue_ms=17197 stand between the end of the planning and the booking). The age limit is NOT raised.
    Never raises. A card that is not registered / has no ask socket is not asked (absent from the result: nothing to name); a registered one whose ask gave no new reading is
    ``ok=False`` with the reason (the earlier reading is dropped by ``_v100_refresh``: it must not stand in for this event). -> ``{card: BookingAsk}``."""
    out: Dict[int, BookingAsk] = {}
    if not enabled() or not v100_on():
        return out
    for card in sorted({int(c) for c in (cards or ())}):
        src = _V100.get(card)
        if src is None or not src.get("bdf"):
            continue
        bdf, label = str(src["bdf"]), str(src.get("label", "") or "")
        prev = src.get("event")
        t0 = time.perf_counter()
        why = ""
        try:
            _v100_refresh(card, ask=True, booking=True)   # pf2brun-b5-1113: ask_now = the booking's own ask, ITS answer awaited (the pending-event form of the planning event does not wait)
        except Exception as exc:  # noqa: BLE001 -- named in the result
            why = f"{type(exc).__name__}: {exc}"
        ms = (time.perf_counter() - t0) * 1e3
        ev = (_V100.get(card) or {}).get("event")
        if ev is not None and ev is not prev:     # a NEW event dict = the answer of THIS ask (a failed ask pops the old one; ``prev`` can never stand in)
            out[card] = BookingAsk(True, bdf, label, ms, float(ev["age_ms"]), "")
            continue
        (_V100.get(card) or {}).pop("event", None)   # no answer to THIS ask: the gate worker's earlier reading must not stand in for the booking's
        if not why:
            try:
                from flliper.srt import formhp_peer_vramask as _nv

                why = _nv.last_error(bdf)
            except Exception as exc:  # noqa: BLE001
                why = f"{type(exc).__name__}: {exc}"
        out[card] = BookingAsk(False, bdf, label, ms, None, why or "no answer (the board word is not published / no ask was made)")
    return out


def v100_reading_age_ms(card: int) -> Optional[float]:
    """Age (ms) of the planning event's NVML reading of this V100 now, None = there is none (no ask succeeded / switch off). The booking names an episode whose reading is too old
    (``formhp_pf2b_book.V100_READING_MAX_AGE_MS``) instead of asking again."""
    ev = (_V100.get(int(card)) or {}).get("event")
    return None if not ev else (time.monotonic_ns() - int(ev["mono_ns"])) / 1e6


def v100_reading_source(card: int) -> Optional[str]:
    """Which source the household would give this V100's free figure NOW: ``nvml`` ONLY when the planning event's reading is not older than ``V100_EVENT_READING_MAX_S``; None when it is
    too old or there is no measurement at all (the board word is NOT a planning figure). The BOOK line names it beside the reading's age so that no stale figure is booked unseen."""
    a = v100_reading_age_ms(card)
    return None if a is None or a > V100_EVENT_READING_MAX_S * 1e3 else "nvml"


def v100_free_now(card: int) -> Optional[Tuple[float, str]]:
    """formhp-v100vramask-1110: the V100's free MiB as the household has it NOW, without asking anyone: ``(free_mib, "nvml")`` -- ONLY the planning event's NVML reading (its age in
    ``h.v100['free_age_ms']``). A board word is NEVER delivered as a free figure for planning / booking (free per NVML at the planning event, never a reported word).
    None = no household for the card (switch off / not registered / not armed) or no CURRENT NVML reading: the planner then gives that V100 NO stage, named -- it never plans on a seed
    (formhp_pf2b_stages.rates)."""
    if int(card) not in _V100:
        # z1b27-1115 (V100H): a V100 WORLD MEMBER is a partner household (``_peer_refresh``), not a registered seat: its NVML figure is the member's answer over its ask socket (the
        # earlier ask's reading, within the event-reading window -- NEVER an ask here, as for a seat)
        if int(card) >= 3:
            try:
                from flliper.srt import formhp_peer_vramask as _nvm

                f = _nvm.member_free_mib(int(card), ask=False)
                return None if f is None else (float(f), "nvml")
            except Exception:  # noqa: BLE001 -- no figure, as before
                return None
        return None
    h = get(int(card))
    d = getattr(h, "v100", None) if h is not None else None
    if not d or d.get("free_src") != "nvml":
        return None
    return float(h.snapshot.free_mib), str(d["free_src"])


def get(card: int = 0) -> Optional[Haushalt]:
    """The card's household, or None (switch off / not armed): the consumer then runs its old path. A partner card (card != 0) is the host's mirror
    of the peer board (S5a, ``FLLIPER_FORMHP_VRAMHAUS_PEER``), refreshed at this ask."""
    if not enabled():
        return None
    if int(card) in _V100:
        if not v100_on():
            return None
        try:
            return _v100_refresh(int(card))
        except Exception as exc:  # noqa: BLE001 -- the old path (formhp-bossfe-1109: named once per boot)
            BOSS.instrument_error("get.v100", exc)
            return None
    if int(card) != 0:
        if not peer_on():
            return None
        try:
            return _peer_refresh(int(card))
        except Exception as exc:  # noqa: BLE001 -- the old path (formhp-bossfe-1109: named once per boot)
            BOSS.instrument_error("get.peer", exc)
            return None
    return _CARDS.get(int(card))


#: the FEATURE-EFFECT observation is folded at most this often (the ledger evaluates every ~250 ms)
EFFECT_PERIOD_S = 10.0


def effect_tick(h: Haushalt, now: Optional[float] = None) -> bool:
    """Fold the household's figures into FEATURE-EFFECT ``vram-haushalt`` at most every EFFECT_PERIOD_S (background thread). Never raises."""
    try:
        t = h.clock() if now is None else float(now)
        last = getattr(h, "_fe_last", None)
        if last is not None and t - float(last) < EFFECT_PERIOD_S:
            return False
        h._fe_last = t
        from flliper.srt import feature_effect_lines as _fel

        card = int(h.snapshot.card)
        if card == 0:
            _fel.vram_haushalt(h.effect())
            BOSS.effect_tick(t)   # formhp-vramboss-1109: the Hauptverteiler's KONTO lines (first measurement) + FEATURE-EFFECT vram-boss
        else:
            # formhp-vramhaus-1108: a partner household (3080 mirror / V100) has its own line
            e = dict(h.effect())
            e["free_mib"] = float(h.snapshot.free_mib)
            e["armed_at_boot"] = 1.0 if int(card) in _PEERS_AT_BOOT else 0.0
            e["lend_ok"] = 1.0 if h.snapshot.lend_ok else 0.0
            v = getattr(h, "v100", None)
            if isinstance(v, dict):
                e.update(swap_mib=float(v.get("swap", 0)), stage_mib=float(v.get("stage", 0)), fresh=float(v.get("fresh", 0)), v100=1.0)
            _fel.vram_haushalt_card(card, e)
        return True
    except Exception as exc:  # noqa: BLE001 -- an instrument (formhp-bossfe-1109: named once per boot)
        BOSS.instrument_error("effect_tick", exc)
        return False


#: the physical events a held prefill waits for (S2-B): rung since the hold, by kind -- read by the scheduler's early return (S2-D), reset at each hold
_RING: Dict[str, Any] = {"rung": False, "kind": "", "n": 0}


def ring(kind: str) -> bool:
    """Any thread: a physical event a held prefill waits for happened (``ack`` = the open table record acked, ``mapup`` = a give-back's map-up landed,
    ``victims`` = a room job committed its victims' moves). Marks it and rings the RUN's landing bell for a vramhaus arm (module lookup, no import:
    formhp_round_run_sched.note_landing ends that RUN through the engine's boundary word). Never raises. True = a RUN end was asked."""
    # review-vramhaus-s1-1108 Nachtrag W3: a ring wakes a HELD prefill only for the kind it is held for (an ack does not end a map-up hold): a foreign ring cost
    # one decide + grow and a RUN end for nothing (unrelated record acks are frequent). Outside a hold (the attempt window) every kind is recorded; the hold
    # decision keeps only the matching ones (W2, formhp_scheduler_hooks.haus_room_wait)
    if str(kind) == "victims":   # formhp-kvahead-1110: a room job committed its victims' moves -- the KV-AHEAD lane wait refused for them is answered by THIS ring, once (counted, the wait ms named)
        try:
            _ex = BOSS._surplus_ex()
            if _ex is not None and hasattr(_ex, "kv_ahead_deliver"):
                _ex.kv_ahead_deliver("victims", ring=False)
        except Exception:  # noqa: BLE001
            pass
    held = _held_kind()
    if held is not None and not ring_matches(held, kind):
        _RING["foreign"] = int(_RING.get("foreign", 0)) + 1
        return False
    _RING["rung"], _RING["kind"] = True, str(kind)
    _RING["n"] = int(_RING["n"]) + 1
    _RING.setdefault("kinds", set()).add(str(kind))
    try:
        import sys as _sys

        m = _sys.modules.get("flliper.srt.speculative.formhp_round_run_sched")
        return bool(m.note_landing("vramhaus")) if m is not None else False
    except Exception:  # noqa: BLE001 -- the RUN ends by its capped grant
        return False


def ack_posted() -> bool:
    """review A15: the ack bell's dispatcher thread, at every post of an ack writer (formhp_ack_bell.subscribe) -- a prefill held for an ack is rung at
    the ack's ARRIVAL. Only while a hold runs (an unrelated post outside one is not an event of the household); the held prefill reads the ack words
    itself when it asks the grow again (no device read here). O(1), never raises."""
    try:
        held = _held_kind()
        if held is None or not ring_matches(held, "ack"):
            return False
        _RING["post_rings"] = int(_RING.get("post_rings", 0)) + 1
        return ring("ack")
    except Exception:  # noqa: BLE001
        return False


def ring_reset() -> None:
    _RING["rung"], _RING["kind"] = False, ""
    _RING["kinds"] = set()


def ring_matches(held_kind: str, ring_kind: str) -> bool:
    """The ring kind that ends a hold of ``held_kind`` (classify_refusal's kinds): ack-* <- ack, mapup <- mapup, victims <- victims."""
    h, r = str(held_kind or ""), str(ring_kind or "")
    return (h.startswith("ack") and r == "ack") or (span_kind(h) == r and r in ("mapup", "victims", "stopped", "copies", "flip"))


def ring_keep_matching(held_kind: str) -> bool:
    """review Nachtrag W2: at the hold decision -- the rings of the attempt window that match the held kind stay rung (the event came between the refused
    grow and the hold: the next iteration tries once at once), every other ring is dropped. True = still rung."""
    keep = any(ring_matches(held_kind, k) for k in (_RING.get("kinds") or ()))
    _RING["rung"] = bool(keep)
    _RING["kinds"] = set(k for k in (_RING.get("kinds") or ()) if ring_matches(held_kind, k))
    return keep


def _held_kind() -> Optional[str]:
    """The kind a prefill is held for now (formhp_scheduler_hooks.HAUS_HOLD), None = no hold. Module lookup."""
    try:
        import sys as _sys

        m = _sys.modules.get("flliper.srt.formhp_scheduler_hooks")
        h = getattr(m, "HAUS_HOLD", None) if m is not None else None
        return str(h.get("kind") or "") if (h and h.get("active")) else None
    except Exception:  # noqa: BLE001 -- unreadable: every ring counts (the old behaviour)
        return None


def reset_for_tests() -> None:
    with _CARDS_LOCK:
        _CARDS.clear()
    lk = BOSS.lock
    BOSS.__init__()
    BOSS.lock = lk   # the accounts still alive in a test keep the one lock
    _V100.clear()
    try:   # formhp-roomoom-1110: the partner arenas' account is part of the household's bookkeeping
        from flliper.srt import formhp_vram_arena_acct as _aa

        _aa.ACCOUNT.reset()
        _aa.reset_rings()     # the ring readers of the partner arenas are the account's other half (a closed reader holds the mmap)
    except Exception:  # noqa: BLE001
        pass
    _PEERS_AT_BOOT.clear()
    _PEERS_CLAIMED.clear()
    _CEIL_ERR.clear()
    _SCHED_TID[0] = None
    _RING.update(rung=False, kind="", n=0)
