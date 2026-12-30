# SPDX-License-Identifier: Apache-2.0
"""formhp-vram-yield-1130 (416): GIVE a card's VRAM to another user of the card on command, pause the text server meanwhile, go on at "Weiter".



WHAT IT IS. Three commands (``POST /vram/yield`` {card, mib}, ``POST /vram/resume`` {card}, ``GET /vram/state``):

  yield   The request waits for the requests that ARRIVED BEFORE IT (they finish); from its arrival on, NEW text and image requests wait at the
          origin (``request_receiver.IntakeHold``: never broadcast, never admitted -- so the scheduler becomes fully idle under any load and a
          yield cannot starve behind a stream of requests). At the fully idle point the card is given exactly as the image phase gives it
          (``formhp_image_exec.ImagePhaseExec``, the DRY phase: plan -> the expert exchange stands clear -> the Hauptverteiler decides the
          room -> dense weights leave (host mirror first, the rest into the NVMe file) -> the card is READ again -> the need is booked). The
          answer carries the MEASURED free MiB. Then the scheduler thread HOLDS: nothing of the text server runs.
  resume  The card is read first: what the server released must be free again (another process that still holds it = the way back is NOT
          begun, named with both numbers; from then on it is tried again every second -- the intent to go on is stated, there is no
          deadline). Then the way back in the image phase's order (booking, dense weights, room, exchange, every displaced expert on the card
          again), the held requests enter in their arrival order.
  query   The state: idle / waiting / held / resuming / restoring, the free MiB now, what the card could give.

WHILE HELD the scheduler thread reads the tokenizer socket itself (``pull_origin_held``): the yield's own requests are served, health probes
are answered ALIVE (a paused server is not a dead one: a 503 would have a watcher restart it), every other message stays at the origin in
order. The peers' liveness is their own heartbeat thread (``formhp_detach.Heartbeat``), not this loop; the scheduler watchdog judges an
ACTIVE batch only -- there is none.

WHICH CARDS. Card 0 (the host's card, the 5090): with every source the image phase has. The V100 (cards 3 / 4; (421)): through the card's
RELEASE room in its YIELD form (formhp_pf2b_v100yield, the mechanism of PF2b's episodes; Z1E44 "YIELD: 2575 resident(s) of 45
layer(s) gave their slots up ... in 674.9 ms" "YIELD HOME ... back in their slots in 2159.8 ms"): the Hauptverteiler starts the
room (``peer_room_lend``), the LEND goes out at once, the card releases the residents of its tail itself (the arena's granules back to the
driver) -- no expert moves, no table changes. The price of that form is its rule: between the LEND and the RETURN's ack NO forward may run.
So everything of a V100's yield happens while the scheduler thread stands in this module: the wait for the LEND's ack, the hold, and the way
home -- "resume" is answered when every resident is back in its slot, only then does held work enter. Before the LEND the expert exchange stands
clear as it does for card 0: the card waits for its own rounds and for the copies out of a row, for none INTO a row. The card's free is the V100's own
NVML (a fresh ask of its seat). Three things of the existing way are NOT as a yield to another user needs them, each found on the device
(Z1E50, 30.11.) and handled in (423): (a) a V100 is a LATE seat of the control -- the host counts a record acked before the card
worked on it; the card's own answer is read (``lazy_answered``) before its free is measured and before "home" is said; (b) at the end of a
LEND the card starts loading its PF2b stage layers into the freed bytes (3.96 GiB on v100a) -- this LEND carries ``YIELD_AWAY_MARK`` and
the card loads nothing; (c) the tail planner prices a tail by geometry and takes free slots first, a V100's demand arena commits memory
only under OCCUPIED slots (v100b: a "2831 MiB" tail freed 814) -- this room's tail is planned by its residents. The 3080 (cards 1 / 2)
is REFUSED BY NAME: its expert rows are one exported allocation per layer, bound
into the 5090 through BAR1 -- lent inside its own process only, "never unmapped (BAR1 binding stays valid)" (``formhp_peer_rows``).

ONE PHASE AT A TIME on card 0: the executor is the image phase's own, so an image request that arrives during a hold waits at the origin
like a text request.

Fremdprojekte / Vorhandenes: gesucht -- (1) der eigene Endpunkt ``/vram_budget`` (VRAM-Dial, ``managers/vram_dial.py``): stellt das Budget
des VMM-gestuetzten K/V-Schwanzes an Konsens-Grenzen, pausiert den Text nicht, kennt weder Experten-Zeilen noch dichte Gewichte und ist auf
diesem Server aus ("the KV pools are not VMM-backed") -- nicht der Mechanismus, nur die Form (ein Endpunkt je Kommando, benannte Ablehnung
mit Zahlen) uebernommen; (2) llama-swap / Ollama ``keep_alive`` / LocalAI: geben VRAM durch Entladen des ganzen Modells oder Beenden des
Prozesses frei (hier ausgeschlossen); (3) ComfyUI ``model_management.free_memory``: laedt Modelle
zwischen VRAM und RAM um, im eigenen Prozess, ohne Kommando von aussen. Uebernommen wird der EIGENE vorhandene Weg (Bild-Phase (381)-(399):
Raum-Leihe ueber den Hauptverteiler, DenseFree + NVMe-Datei, Buchung, Rueckweg mit Experten-Heimkehr); neu sind nur das Halten ohne Frist,
die Halte-Stelle am Eingang und die drei Endpunkte."""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from flliper.srt import formhp_image_exec as IX
from flliper.srt import formhp_image_phase as IP
from flliper.srt.managers.io_struct import VramYieldReqInput, VramYieldReqOutput

logger = logging.getLogger(__name__)

MARK = "FORMHP-VRAM-YIELD"
#: ``FLLIPER_FORMHP_VRAM_YIELD`` (default ON): the commands exist; 0 = every yield is refused by name
ENV = "FLLIPER_FORMHP_VRAM_YIELD"
#: the Hauptverteiler's consumer name of the room and the ledger's name of the booking
CONSUMER = "vram-yield"
LEDGER_NAME = "vram yield: given to another user of the card"
#: the hold's read of the tokenizer socket waits this long for a message
POLL_MS = 100
#: once "resume" was asked and the card was still in use: the way back is tried again this often (no deadline)
RETRY_S = 1.0
#: (419) the way back restores the card as it was BEFORE the yield; this much less free than that is the driver's own jitter, not another user
BACK_SLACK_MIB = 64.0
#: the hold says one line after this many seconds, then every ``HELD_LINE_EVERY_S``
HELD_LINE_FIRST_S = 60.0
HELD_LINE_EVERY_S = 600.0
MAX_MIB = 65536
ACTIONS = ("yield", "resume", "query")
#: (421) a V100's yield LEND must be acked this long after it went out; past it the room is closed by name (a bound on the START of a
#: release that makes no progress -- not a deadline of the hold)
PEER_LEND_WAIT_S = 30.0
#: (421) the wait for a V100's record ack reads the tokenizer socket this long per look (health probes are answered alive meanwhile)
PEER_POLL_MS = 10
#: whose hold on the exchange between the cards it is that a V100's yield asks for (``BufSwapHost.hold_for_pf2b``)
CLEAR_HOLD = "vram yield"
#: (421) one look at the residents' way home lasts at most this long (then the hold's loop serves its messages and looks again)
PEER_HOME_SLICE_S = 0.25
MIB = 1 << 20


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "off", "no", "")


# ---- the front's half (pure) ---------------------------------------------------------------------------------------------------------------
def request_from_body(action: str, body: Any) -> VramYieldReqInput:
    """The HTTP body of one command -> the request. Raises ``ValueError`` (the route's 400) on a body that cannot be meant."""
    if action not in ACTIONS:
        raise ValueError(f"action {action!r}: one of {ACTIONS}")
    b = body if isinstance(body, dict) else {}
    card = b.get("card", 0)
    if isinstance(card, bool) or not isinstance(card, int) or card < 0 or card > 63:
        raise ValueError(f"card={card!r}: the server's card number (0 = the host's card)")
    mib = 0
    if action == "yield":
        mib = b.get("mib")
        if isinstance(mib, bool) or not isinstance(mib, int) or not 1 <= mib <= MAX_MIB:
            raise ValueError(f"mib={mib!r}: the MiB the card is to give, an integer between 1 and {MAX_MIB}")
    return VramYieldReqInput(action=action, card=int(card), mib=int(mib))


def front_gate(obj: VramYieldReqInput, inflight: Dict[str, Any], now: float) -> Tuple[Optional[VramYieldReqOutput], Optional[VramYieldReqInput]]:
    """The front's decision for a command that arrives while ANOTHER command's call is in flight (the communicator carries one call).
    -> (the answer the front gives itself or None = send it and wait, a message to send WITHOUT waiting for an answer or None). Pure."""
    if not inflight:
        return None, None
    waited = max(0.0, float(now) - float(inflight.get("t", now)))
    act, card, mib = str(inflight.get("action")), int(inflight.get("card", 0)), int(inflight.get("mib", 0))
    what = f"{act} of card {card}" + (f" ({mib} MiB)" if act == "yield" else "")
    if obj.action == "query":
        return VramYieldReqOutput(success=True, message=f"{MARK}: a {what} is on its way since {waited:.0f} s"
                                  + (" -- it waits for the requests that arrived before it; 'resume' withdraws it" if act == "yield" else ""),
                                  state={"card": card, "state": "waiting" if act == "yield" else "resuming", "asked_mib": mib,
                                         "waiting_s": round(waited, 1)}), None
    if obj.action == "resume" and act == "yield" and int(obj.card) == card:
        return (VramYieldReqOutput(success=True, message=f"{MARK}: the waiting {what} is withdrawn after {waited:.0f} s (had it begun in this "
                                   f"very moment, the card is taken back at once)", state={"card": card, "state": "withdrawing"}),
                VramYieldReqInput(action="resume", card=card, reply=False))
    return VramYieldReqOutput(success=False, message=f"{MARK}: a {what} is on its way since {waited:.0f} s -- one command at a time "
                              f"('resume' withdraws a waiting yield)", state={"card": card, "state": "waiting" if act == "yield" else "resuming"}), None


# ---- the scheduler's half ------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class Seams:
    """What the hold needs of its process (the wiring gives the real ones, a test its doubles)."""

    exec_of: Callable[[], Any]                                   # the card's phase executor (formhp_image_exec.ImagePhaseExec); raises with the reason
    pull: Callable[[int], List[Any]]                             # (timeout ms) the tokenizer socket's messages while the loop does not run
    intake: Any                                                  # the origin's IntakeHold (on / held / counters)
    split: Callable[[Any, List[Any]], List[Any]]                 # request_receiver.intake_hold_split
    answer: Callable[[Any, VramYieldReqOutput], None]            # (the request, its answer) to the front
    answer_health: Callable[[Any], None]                         # a health probe is answered ALIVE
    is_health: Callable[[Any], bool]
    free_now: Callable[[], Optional[float]] = lambda: None       # the card's free MiB WITHOUT touching the allocator (a query on a busy server)
    load: Callable[[], Tuple[int, int]] = lambda: (0, 0)         # (running, waiting) requests, for the line
    close_window: Callable[[str], None] = lambda why: None       # the ledger's measuring window closes before the booking goes
    card_id: Callable[[], str] = lambda: ""                      # the card's UUID (what nvidia-smi shows), for the caller
    clock: Callable[[], float] = time.monotonic
    #: (421) the partner cards (None = this process knows none): ``cards()``; ``kind(card)`` -> "release" (a V100 whose tail's residents
    #: YIELD: released on the card, the driver's free rises) / "pool" (a 3080: rows lent inside its own process only) / "moves" (a release
    #: card without the yield form) / "unready" (a V100 that reported no release geometry) / None; ``free(card)`` -> the driver's free MiB
    #: (the card's own NVML) or None; ``ceiling(card)`` -> MiB its tails can release or None; ``lend(card, mib)`` -> (the room is asked and
    #: its LEND went out, why not); ``step(card)`` -> one look at the record's ack: "out" / "lent" (the CARD's own answer is in) / None
    #: (refused: no room) / "refused" (the card's own answer was a refusal: the room stands in the books and must go home);
    #: ``back(card)`` -> the RETURN was accepted; ``home(card, wait_s)`` -> (every resident is back in its slot, why not yet);
    #: ``clear()`` -> None = the exchange between the cards launches nothing any more and has nothing under way, else what it has; ``go_on()`` = it
    #: may launch again
    peer: Any = None


class _PeerBack:
    """(421) A V100's release room behind the face the hold uses of the 5090's executor (``state`` / ``RESTORING`` / ``h.free_mib`` /
    ``line_mib`` / ``end`` / ``last``): the hold, the check before the way back and its retries are ONE code for every card.
    ``coming`` = the RETURN is out and the residents are on their way home (not a failure: the resume's answer waits for them)."""

    IDLE, OPEN, RESTORING = "idle", "open", "restoring"

    def __init__(self, peer: Any, card: int, clock: Callable[[], float]):
        self.peer, self.card, self.clock = peer, int(card), clock
        self.state = self.OPEN
        self.line_mib = float(IP.HARD_LINE_MIB)
        self.last: Dict[str, Any] = {}
        self.coming = False
        self.t_ret = 0.0
        self.h = self

    def free_mib(self) -> float:
        f = self.peer.free(self.card)
        if f is None:
            raise RuntimeError(f"card {self.card}: the driver's free bytes are not readable (the card's NVML gave no answer)")
        return float(f)

    def end(self) -> bool:
        if self.state != self.RESTORING:
            if not self.peer.back(self.card):
                self.last["why"] = (f"card {self.card}: the RETURN of its room was not accepted (FORMHP-VRAMBOSS ev=peer_room_return names why) "
                                    f"-- the text server stays paused; tried again every {RETRY_S:.0f} s")
                return False
            self.state, self.t_ret = self.RESTORING, self.clock()
        ok, why = self.peer.home(self.card, PEER_HOME_SLICE_S)
        self.coming = (not ok) and not str(why).startswith("LOST")
        if not ok:
            self.last["why"] = (f"card {self.card}: the residents of its tail are not home yet, {self.clock() - self.t_ret:.1f} s after the RETURN "
                                f"({why}) -- the text server stays paused until they are")
            return False
        self.last["end_ms"] = (self.clock() - self.t_ret) * 1e3
        self.state = self.IDLE
        return True


class VramYield:
    """The yield of ONE card at a time: the queue of the one waiting command, the hold, the way back."""

    def __init__(self, seams: Seams):
        self.s = seams
        self.queue: List[Tuple[VramYieldReqInput, float]] = []
        self.held: Optional[Dict[str, Any]] = None
        self.lending: Optional[Dict[str, Any]] = None       # (421) a V100's LEND is out, its ack awaited (the thread stands in _peer_give)
        self._wd: List[Any] = []                            # (421) the resumes that came while that LEND was out (they withdraw the yield)
        self._resume_waiter: Any = None                     # (421) the resume whose answer waits for a V100's residents to be home
        self._be: Any = None                                # the backend of the standing hold (the 5090's executor / a _PeerBack)
        self._wait = IX.ExchangeWait()                      # a V100's yield waits for the exchange between the cards (card 0's phase has its own)
        self.resume_asked = False
        self.last_refusal = ""
        self.counters: Dict[str, int] = {"asked": 0, "given": 0, "refused": 0, "withdrawn": 0, "resumed": 0, "resume_refused": 0,
                                         "back_retries": 0, "health_answered": 0}

    # -- the intake (the scheduler's dispatcher; never inside a hold: the hold reads the socket itself) --------------------------------------
    def handle(self, req: VramYieldReqInput) -> Optional[VramYieldReqOutput]:
        act = str(req.action)
        if act == "query":
            return self._out(True, "", req)
        if act == "resume":
            if self.queue:
                qreq, t_in = self.queue.pop(0)
                self._go_on(int(qreq.card))
                self.s.intake.on = False
                self.counters["withdrawn"] += 1
                waited = self.s.clock() - t_in
                logger.info("%s WITHDRAWN card=%d mib=%d after %.1f s of waiting (a resume came before the card was given): the held work enters now",
                            MARK, int(qreq.card), int(qreq.mib), waited)
                self.s.answer(qreq, self._out(False, f"{MARK}: withdrawn by a resume after {waited:.0f} s of waiting -- nothing was given", qreq,
                                              send=False))
                return self._out(True, f"{MARK}: the waiting yield of card {int(qreq.card)} is withdrawn", req)
            return self._out(True, f"{MARK}: nothing is given on card {int(req.card)} -- the text server runs", req)
        if act != "yield":
            return self._out(False, f"{MARK}: action {act!r}: one of {ACTIONS}", req)
        self.counters["asked"] += 1
        why = None
        if not enabled():
            why = f"switched off ({ENV}=0)"
        elif not 1 <= int(req.mib) <= MAX_MIB:
            why = f"mib={int(req.mib)}: between 1 and {MAX_MIB}"
        elif self.queue:
            why = f"a yield of {int(self.queue[0][0].mib)} MiB is already waiting (resume withdraws it)"
        elif int(req.card) != 0:
            why = self._peer_refusal(int(req.card))
        else:
            try:
                self.s.exec_of()
            except Exception as exc:  # noqa: BLE001 -- this process cannot give the card: named
                why = f"this server cannot give card 0 -- {type(exc).__name__}: {str(exc)[:200]}"
        if why is not None:
            self.counters["refused"] += 1
            logger.warning("%s REFUSED card=%d mib=%d at the intake: %s", MARK, int(req.card), int(req.mib), why)
            return self._out(False, f"{MARK}: {why}", req)
        self.queue.append((req, self.s.clock()))
        self._wait = IX.ExchangeWait()
        self.s.intake.on = True
        run, wait = self.s.load()
        logger.info("%s ASK card=%d mib=%d: it waits for the requests that arrived before it (running %d, waiting %d); from now on new text and "
                    "image requests wait at the origin behind it", MARK, int(req.card), int(req.mib), int(run), int(wait))
        return None

    # -- the fully idle point ------------------------------------------------------------------------------------------------------------------
    def _peer_refusal(self, card: int) -> Optional[str]:
        """(421) None = this partner card can be given (a V100 whose tail's residents yield); else why not."""
        kind = None
        try:
            kind = self.s.peer.kind(int(card)) if self.s.peer is not None else None
        except Exception:  # noqa: BLE001 -- unreadable = no such card
            kind = None
        if kind == "release":
            return None
        if kind == "pool":
            return (f"card {card} (a 3080) cannot be given: its expert rows are one exported allocation per layer, bound into the 5090 through "
                    f"BAR1 -- they are lent inside its own process and never unmapped, so nothing there returns bytes to the driver "
                    f"(formhp_peer_rows). Card 0 and the V100 cards can be given")
        if kind == "moves":
            return (f"card {card} (a V100) releases its tail only by moving its experts away with exchange jobs (the yield form is off or the "
                    f"card did not report it: FLLIPER_FORMHP_PF2B_V100_YIELD) -- that way needs the running server and is not this function's")
        if kind == "unready":
            return f"card {card} (a V100) reported no release geometry in this boot (formhp_peer_release.ready) -- it cannot give rows"
        return f"card {card}: this server has no such card to give (card 0 = the host's card; the V100 cards release rows to the driver)"

    def pending(self) -> bool:
        """Does the scheduler's idle tick have work here (a waiting yield)?"""
        return bool(self.queue)

    def _peer_wait(self, card: int, t0: float, want_lent: bool) -> Optional[str]:
        """(421) The thread stands here while a V100's record is out: one look at its ack, then the tokenizer socket (health probes are
        answered alive, a query is served, everything else stays at the origin in order). -> "lent" / None (refused: no room) / "out"
        (``want_lent`` and PEER_LEND_WAIT_S passed) / "refused" (the card's OWN answer to the LEND was a refusal after the host had counted
        the record acked: the room stands in the books and goes home). Without ``want_lent`` it leaves only at "lent", "refused" or None
        (a LEND on the wire cannot be recalled: its ack is awaited, one line a minute)."""
        p = self.s.peer
        next_line = t0 + HELD_LINE_FIRST_S
        while True:
            st = p.step(card)
            if st == "lent" or st is None or st == "refused":
                return st
            now = self.s.clock()
            if want_lent and now - t0 > PEER_LEND_WAIT_S:
                return st
            if not want_lent and now >= next_line:
                next_line = now + HELD_LINE_FIRST_S
                logger.error("%s card=%d: the LEND's ack is still out %.0f s after it was sent -- no forward runs before the card answered",
                             MARK, card, now - t0)
            other: List[Any] = []
            for r in self.s.pull(PEER_POLL_MS):
                if isinstance(r, VramYieldReqInput):
                    if str(r.action) == "resume" and want_lent:
                        self._wd.append(r)               # the yield is withdrawn: its room goes home as soon as the card acked (_peer_give)
                    elif bool(getattr(r, "reply", True)):
                        q = str(r.action) == "query"
                        self.s.answer(r, self._out(q, "" if q else f"{MARK}: card {card} is being released right now -- ask again when the "
                                                   f"state says held", r, send=False))
                elif self.s.is_health(r):
                    self.s.answer_health(r)
                    self.counters["health_answered"] += 1
                else:
                    other.append(r)
            if other:
                self.s.split(self.s.intake, other)

    def _peer_close(self, card: int, t0: float, why: str) -> None:
        """(421) A room that will not be given goes home before anything runs: a LEND on the wire is awaited (it cannot be recalled), a
        lent room returned, its residents awaited. Never raises; no deadline (a forward over residents that are away would be wrong)."""
        p = self.s.peer
        try:
            if p.back(card) and p.step(card) is None:
                ok, _w = p.home(card, PEER_HOME_SLICE_S)
                if ok:
                    return                               # nothing was on the wire: the room is simply gone
            if self._peer_wait(card, t0, want_lent=False) in ("lent", "refused"):
                p.back(card)
            n = 0
            while True:
                ok, w = p.home(card, PEER_HOME_SLICE_S)
                if ok:
                    break
                n += 1
                if n % 240 == 1:                         # once a minute
                    logger.error("%s card=%d: a room that was not given (%s) is not home yet (%s) -- no forward runs before it is", MARK, card,
                                 why[:120], w)
                for r in self.s.pull(PEER_POLL_MS):
                    if self.s.is_health(r):
                        self.s.answer_health(r)
                        self.counters["health_answered"] += 1
                    else:
                        self.s.split(self.s.intake, [r])
        except Exception as exc:  # noqa: BLE001 -- named; the card's own lines say the rest
            logger.error("%s card=%d: closing a room that was not given raised %s: %s", MARK, card, type(exc).__name__, str(exc)[:240])

    def _peer_give(self, req: VramYieldReqInput, t_in: float) -> None:
        """(421) A V100's yield at the fully idle point: the card is READ (its own NVML), the rows it must release are asked of the
        Hauptverteiler as a RELEASE room whose residents yield (the LEND goes out at once), the thread stands until the card acked, the card
        is read AGAIN, the request answered with the measured free MiB -- and the thread HOLDS like for card 0. Never raises."""
        p, card, t0 = self.s.peer, int(req.card), self.s.clock()
        room, free0, sent = 0.0, None, False
        self._wd = []
        try:
            free0 = p.free(card)
            if free0 is None:
                return self._peer_refuse(req, f"card {card}: the driver's free bytes are not readable (the card's NVML gave no answer) -- "
                                              f"nothing is released")
            room = max(0.0, float(req.mib) + float(IP.HARD_LINE_MIB) - float(free0))
            if room > 0.0:
                ceil = p.ceiling(card)
                if ceil is not None and room > float(ceil):
                    return self._peer_refuse(req, f"card {card} has {float(free0):.0f} MiB free and its tails can release {float(ceil):.0f} MiB: "
                                                  f"{int(req.mib)} MiB + the line {IP.HARD_LINE_MIB:.0f} need {room:.0f} MiB of rows -- SHORT by "
                                                  f"{room - float(ceil):.0f} MiB, nothing is released")
                ok, why = p.lend(card, room)
                if not ok:
                    return self._peer_refuse(req, f"card {card}: the release room of {room:.0f} MiB did not start -- {why}")
                sent = True
                self.lending = {"card": card, "t0": t0, "free_before_mib": float(free0), "room_mib": room}
                logger.info("%s RELEASING card=%d mib=%d: free %.0f MiB; a release room of %.0f MiB is asked and its LEND is out (the tail's "
                            "residents give their slots up on the card; no forward runs until they are home again)", MARK, card, int(req.mib),
                            float(free0), room)
                st = self._peer_wait(card, t0, want_lent=True)
                if st != "lent":
                    self.lending = None
                    if st is None or st == "refused":
                        self._peer_close(card, t0, "the card refused the LEND")
                        return self._peer_refuse(req, f"card {card}: the card refused the release (FORMHP-PEER-ROWS / FORMHP-VRAMBOSS "
                                                      f"ev=peer_room_landed name why) -- nothing is given")
                    self._peer_close(card, t0, f"not lent after {PEER_LEND_WAIT_S:.0f} s")
                    return self._peer_refuse(req, f"card {card}: the release room was not lent {PEER_LEND_WAIT_S:.0f} s after its LEND went "
                                                  f"out -- closed, nothing is given")
                if self._wd:                             # a resume came while the LEND was out: nothing is given, the room goes home first
                    self.lending = None
                    self._peer_close(card, t0, "withdrawn by a resume")
                    self.counters["withdrawn"] += 1
                    wd, self._wd = self._wd, []
                    logger.info("%s WITHDRAWN card=%d mib=%d while its room was being released (a resume came): the room is home again, the held "
                                "work enters now", MARK, card, int(req.mib))
                    self.counters["refused"] -= 1        # (_peer_refuse counts a refusal; a withdrawal is none)
                    self._peer_refuse(req, f"withdrawn by a resume while card {card} was being released -- nothing was given")
                    for r in wd:
                        if bool(getattr(r, "reply", True)):
                            self.s.answer(r, self._out(True, f"{MARK}: the waiting yield of card {card} is withdrawn", r, send=False))
                    return None
            free = p.free(card)
            at = float(free0) if free is None else float(free)
        except Exception as exc:  # noqa: BLE001 -- named: the request's answer
            self.lending = None
            if sent:
                self._peer_close(card, t0, f"{type(exc).__name__}")
            return self._peer_refuse(req, f"card {card}: {type(exc).__name__}: {str(exc)[:240]}")
        self.queue.pop(0)
        self.lending = None
        now = self.s.clock()
        self.held = {"card": card, "asked_mib": int(req.mib), "since": now, "free_before_mib": float(free0), "free_at_handover_mib": at,
                     "room_mib": room, "dense_mib": 0.0, "waited_ms": (t0 - t_in) * 1e3, "begin_ms": (now - t0) * 1e3}
        self.resume_asked = False
        self.last_refusal = ""
        self.counters["given"] += 1
        logger.info("%s GIVEN card=%d asked=%d MiB: free now %.0f MiB (before %.0f; the card released %.0f of a room of %.0f), the text server is "
                    "PAUSED until 'resume' -- no deadline | waited %.0f ms for the requests before it, the release took %.0f ms", MARK, card,
                    int(req.mib), at, float(free0), max(0.0, at - float(free0)), room, self.held["waited_ms"], self.held["begin_ms"])
        self._be = _PeerBack(p, card, self.s.clock)
        note = (" (the card's NVML gave NO answer after the release: this is the figure BEFORE it)" if free is None else
                " (LESS than asked: the card's NVML shows what the release really gave)" if at < float(req.mib) else "")
        self.s.answer(req, self._out(True, f"{MARK}: card {card} gives {int(req.mib)} MiB: {at:.0f} MiB are free now{note}, the text server is "
                                     f"paused until 'resume'", req, send=False))
        self._hold(self._be)
        self._be = None

    def _peer_refuse(self, req: VramYieldReqInput, why: str) -> None:
        if self.queue and self.queue[0][0] is req:
            self.queue.pop(0)
        self.s.intake.on = False
        self.counters["refused"] += 1
        logger.warning("%s REFUSED card=%d mib=%d: %s", MARK, int(req.card), int(req.mib), why)
        self.s.answer(req, self._out(False, f"{MARK}: {why}", req, send=False))

    def on_idle(self) -> None:
        """The waiting yield gets the card; then the scheduler thread HOLDS here until a resume took the card back. Never raises."""
        if not self.queue:
            return
        req, t_in = self.queue[0]
        if int(req.card) != 0:
            try:
                busy = self.s.peer.clear()
            except Exception as exc:  # noqa: BLE001 -- unreadable is never "nothing is under way"
                busy = f"it cannot be read: {type(exc).__name__}: {str(exc)[:200]}"
            if busy is not None:
                self._wait_for_exchange(req, busy)
                return
            try:
                self._peer_give(req, t_in)
            finally:
                self._go_on(int(req.card))         # refused, withdrawn or home again
            return
        try:
            ex = self.s.exec_of()
            if ex.state == ex.RESTORING:
                ex.end()                           # an earlier phase's way back first; the yield stays queued
                return
            opened = ex.begin(0, 0, need_mib=float(req.mib), load=False, consumer=(CONSUMER, LEDGER_NAME))
            if not opened:
                return                             # the exchange still has loads in flight: the next idle tick
        except Exception as exc:  # noqa: BLE001 -- PhaseRefused (the card is as it was) or anything else: the request's answer
            self.queue.pop(0)
            self.s.intake.on = False
            self.counters["refused"] += 1
            logger.warning("%s REFUSED card=%d mib=%d: %s", MARK, int(req.card), int(req.mib), str(exc)[:400])
            self.s.answer(req, self._out(False, str(exc) if str(exc).startswith("FORMHP-") else f"{MARK}: {type(exc).__name__}: {str(exc)[:300]}",
                                         req, send=False))
            return
        self.queue.pop(0)
        now = self.s.clock()
        last = getattr(ex, "last", {}) or {}
        before = float(getattr(getattr(ex, "plan", None), "free_mib", 0.0) or 0.0)
        at = float(last.get("free_after_release_mib", before))
        self.held = {"card": 0, "asked_mib": int(req.mib), "since": now, "free_before_mib": before, "free_at_handover_mib": at,
                     "room_mib": float(last.get("room_mib", 0.0) or 0.0), "dense_mib": float(last.get("dense_released_mib", 0.0) or 0.0),
                     "waited_ms": (now - t_in) * 1e3, "begin_ms": float(last.get("begin_ms", 0.0) or 0.0)}
        self.resume_asked = False
        self.last_refusal = ""
        self.counters["given"] += 1
        logger.info("%s GIVEN card=0 asked=%d MiB: free now %.0f MiB (before %.0f; the server released %.0f = room %.0f + dense weights %.0f), the "
                    "text server is PAUSED until 'resume' -- no deadline | waited %.0f ms for the requests before it, the release took %.0f ms",
                    MARK, int(req.mib), at, before, max(0.0, at - before), self.held["room_mib"], self.held["dense_mib"], self.held["waited_ms"],
                    self.held["begin_ms"])
        self._be = ex
        self.s.answer(req, self._out(True, f"{MARK}: card 0 gives {int(req.mib)} MiB: {at:.0f} MiB are free now, the text server is paused until "
                                     f"'resume'", req, send=False))
        self._hold(ex)
        self._be = None

    def _wait_for_exchange(self, req: VramYieldReqInput, busy: str) -> None:
        """The exchange of experts between the cards has something under way yet: asked again at the next idle tick, for ``IX.EXCHANGE_WAIT_S`` at the most
        (every new request waits at the origin behind the yield)."""
        card = int(req.card)
        if self._wait.at is None:
            logger.info("%s card=%d: the exchange of experts between the cards comes to its end first (%s)", MARK, card, busy)
        if not self._wait.over(self.s.clock()):
            return
        self._go_on(card)
        self._peer_refuse(req, f"card {card}: the exchange of experts between the cards has not come to its end within {IX.EXCHANGE_WAIT_S:.0f} s "
                               f"({busy}): its copies need the rows that would go -- nothing is released")

    def _go_on(self, card: int) -> None:
        """The exchange between the cards may launch again: the yield it stood clear for is over, refused or withdrawn. Card 0's phase lets it go with the rest
        of its way back; here only where it has not begun to release anything. Never raises."""
        try:
            if card != 0:
                self.s.peer.go_on()
                return
            ex = self.s.exec_of()
            if ex.state == ex.HOLDING and ex.consumer == CONSUMER:
                ex.end()
        except Exception as exc:  # noqa: BLE001 -- named: the exchange drops a hold nobody ends after a while itself (PF2B-HOLD DEFECT)
            logger.error("%s card=%d: the exchange between the cards was not let go (%s: %s)", MARK, card, type(exc).__name__, str(exc)[:200])

    # -- the hold -------------------------------------------------------------------------------------------------------------------------------
    def _hold(self, ex: Any) -> None:
        """The scheduler thread stays here: the yield's requests are served, health probes answered alive, everything else kept at the
        origin in order. Leaves only when the card is the text server's again."""
        held = self.held
        assert held is not None
        next_try = 0.0
        next_line = held["since"] + HELD_LINE_FIRST_S
        back = False
        while not back:
            try:
                msgs = self.s.pull(POLL_MS)
                other: List[Any] = []
                for r in msgs:
                    if isinstance(r, VramYieldReqInput):
                        if other:                  # order: what came before this command is kept before it is served
                            self.s.split(self.s.intake, other)
                            other = []
                        back = self._serve_held(ex, r) or back
                    elif self.s.is_health(r):
                        self.s.answer_health(r)
                        self.counters["health_answered"] += 1
                    else:
                        other.append(r)
                if other:
                    self.s.split(self.s.intake, other)
                now = self.s.clock()
                if not back and self.resume_asked and (now >= next_try or bool(getattr(ex, "coming", False))):
                    next_try = now + RETRY_S
                    self.counters["back_retries"] += 1
                    back, _why = self._try_back(ex, quiet=True)
                if not back and now >= next_line:
                    next_line = now + HELD_LINE_EVERY_S
                    logger.info("%s HELD card=%d asked=%d MiB since %.0f s (%s; %d request(s) wait at the origin, %d health probe(s) answered "
                                "alive)", MARK, int(held["card"]), int(held["asked_mib"]), now - held["since"],
                                "resume asked, the card is still in use: " + self.last_refusal[:160] if self.resume_asked else "no resume yet",
                                len(self.s.intake.held), self.counters["health_answered"])
            except Exception as exc:  # noqa: BLE001 -- the hold never ends by an error: the weights are not home
                logger.error("%s the hold's loop raised (%s: %s) -- it goes on (the card is not the text server's yet)", MARK, type(exc).__name__,
                             str(exc)[:240])
                time.sleep(0.5)
        self.s.intake.on = False
        self.counters["resumed"] += 1
        logger.info("%s BACK card=%d: held %.1f s for %d MiB, the way back took %.0f ms; %d request(s) that waited at the origin enter now in "
                    "their arrival order", MARK, int(held["card"]), self.s.clock() - held["since"], int(held["asked_mib"]),
                    float((getattr(ex, "last", {}) or {}).get("end_ms", -1.0)), len(self.s.intake.held))
        w, self._resume_waiter = self._resume_waiter, None
        if w is not None:                          # (421) the resume that waited for a V100's residents: answered now, with the way back's time
            self.s.answer(w, self._out(True, f"{MARK}: the text server goes on", w, send=False, back=True))
        self.held = None
        self.resume_asked = False

    def _serve_held(self, ex: Any, r: VramYieldReqInput) -> bool:
        """One of the yield's own requests during the hold. -> True when the card is the text server's again."""
        act = str(r.action)
        if act == "resume":
            self.resume_asked = True
            try:
                ok, why = self._try_back(ex)
            except Exception as exc:  # noqa: BLE001 -- (424) EVERY request of the hold is answered: an unanswered resume blocks the front for good
                ok, why = False, (f"the way back raised {type(exc).__name__}: {str(exc)[:200]} -- the text server stays paused; tried again every "
                                  f"{RETRY_S:.0f} s")
                logger.error("%s RESUME card=%d: %s", MARK, int((self.held or {}).get("card", 0)), why)
            if bool(getattr(r, "reply", True)):
                if not ok and bool(getattr(ex, "coming", False)) and self._resume_waiter is None:
                    self._resume_waiter = r        # (421) a V100's residents are on their way home: the answer comes when they are there
                else:
                    self.s.answer(r, self._out(ok, f"{MARK}: the text server goes on" if ok else f"{MARK}: {why}", r, send=False, back=ok))
            return ok
        if act == "yield" and bool(getattr(r, "reply", True)):
            self.s.answer(r, self._out(False, f"{MARK}: card {int(self.held['card'])} is given already ({int(self.held['asked_mib'])} MiB since "
                                       f"{self.s.clock() - self.held['since']:.0f} s) -- resume first", r, send=False))
            return False
        if bool(getattr(r, "reply", True)):
            self.s.answer(r, self._out(True, "", r, send=False))
        return False

    def _try_back(self, ex: Any, quiet: bool = False) -> Tuple[bool, str]:
        """The way back, if the card allows it. -> (the card is the text server's again, the reason when not)."""
        held = self.held
        assert held is not None
        if ex.state != ex.RESTORING:
            # the card is READ first: what the server released must be free again. The way back maps exactly that; begun over a card
            # another process still holds it would stop half-way (rows without their pages) -- an OOM is a booking error
            try:
                free = float(ex.h.free_mib())
            except Exception as exc:  # noqa: BLE001 -- unreadable is never 'fits'
                return self._refuse(f"the card's free bytes could not be read ({type(exc).__name__}: {str(exc)[:120]}) -- nothing is taken back", quiet)
            gave = max(0.0, held["free_at_handover_mib"] - held["free_before_mib"])
            after = free - gave
            line = float(getattr(ex, "line_mib", IP.HARD_LINE_MIB))
            # (419) the way back restores the card as it was BEFORE the yield -- what must hold is that nobody else took the memory meanwhile,
            # NOT that the card ends above the hard line: device Z1E46 30.11., the card had 321 MiB free before the yield (below the
            # line), nothing was in use by another process, and "would leave 321 (hard line 400)" refused every resume: the server stayed
            # paused until it was rebooted.
            floor = min(line, float(held["free_before_mib"])) - BACK_SLACK_MIB
            if after < floor:
                return self._refuse(f"card {int(held['card'])} has {free:.0f} MiB free now and had {held['free_at_handover_mib']:.0f} at the hand-over: "
                                    f"{max(0.0, held['free_at_handover_mib'] - free):.0f} MiB are still in use by another process. The way back "
                                    f"needs {gave:.0f} MiB and would leave {after:.0f} (the card had {held['free_before_mib']:.0f} free before the "
                                    f"yield, hard line {line:.0f}) -- nothing is taken back, the text server stays paused; tried again every "
                                    f"{RETRY_S:.0f} s (no deadline)", quiet)
            if int(held["card"]) == 0:
                self.s.close_window("vram yield over")
        if not ex.end():
            return self._refuse(str((getattr(ex, "last", {}) or {}).get("why") or "") if isinstance(ex, _PeerBack) else
                                "a step of the way back failed (see the FORMHP-IMAGE-PHASE line: nothing under it is given back before it) -- "
                                f"the text server stays paused; tried again every {RETRY_S:.0f} s", quiet or bool(getattr(ex, "coming", False)))
        return True, ""

    def _refuse(self, why: str, quiet: bool) -> Tuple[bool, str]:
        if not quiet:                              # the retries are silent: the HELD line says where the hold stands
            self.counters["resume_refused"] += 1
            logger.warning("%s RESUME NOT YET card=%d: %s", MARK, int((self.held or {}).get("card", 0)), why)
        self.last_refusal = why
        return False, why

    # -- the state ------------------------------------------------------------------------------------------------------------------------------
    def state(self, back: bool = False) -> Dict[str, Any]:
        st: Dict[str, Any] = {"card": 0, "state": "idle", "line_mib": float(IP.HARD_LINE_MIB), "requests_waiting_at_origin": len(self.s.intake.held)}
        try:
            cid = self.s.card_id()
            if cid:
                st["card_uuid"] = cid
        except Exception:  # noqa: BLE001 -- a label
            pass
        ex = None
        try:
            ex = self.s.exec_of()
        except Exception as exc:  # noqa: BLE001 -- named
            st["unavailable"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        held = None if back else self.held
        if held is not None:
            st["card"] = int(held["card"])
            if self._be is not None:
                ex = self._be                      # (421) the standing hold's own backend (a peer card's release room / the 5090's executor)
        free = None
        try:
            # a hold reads like the executor (the allocator's cache given back first: nothing runs); a running server is only LOOKED at
            free = float(ex.h.free_mib()) if (held is not None and ex is not None) else self.s.free_now()
        except Exception:  # noqa: BLE001
            free = None
        if free is not None:
            st["free_mib"] = round(float(free))
        if self.queue:
            q, t_in = self.queue[0]
            st.update(state="waiting", asked_mib=int(q.mib), waiting_s=round(self.s.clock() - t_in, 1))
        if held is not None:
            st.update(state=("restoring" if (ex is not None and ex.state == ex.RESTORING) else "resuming" if self.resume_asked else "held"),
                      asked_mib=int(held["asked_mib"]), held_s=round(self.s.clock() - held["since"], 1),
                      free_at_handover_mib=round(held["free_at_handover_mib"]), free_before_mib=round(held["free_before_mib"]),
                      released_mib=round(max(0.0, held["free_at_handover_mib"] - held["free_before_mib"])),
                      room_mib=round(held["room_mib"]), dense_mib=round(held["dense_mib"]), waited_ms=round(held["waited_ms"]),
                      release_ms=round(held["begin_ms"]))
            if self.resume_asked and self.last_refusal:
                st["not_back_because"] = self.last_refusal
        elif ex is not None and free is not None and not self.queue:
            try:
                plan = IP.plan_release(1e9, float(free), list(ex.h.sources()), float(getattr(ex, "line_mib", IP.HARD_LINE_MIB)))
                st["giveable_mib"] = max(0, round(float(free) + plan.release_mib - float(getattr(ex, "line_mib", IP.HARD_LINE_MIB))))
            except Exception as exc:  # noqa: BLE001 -- named
                st["giveable_unreadable"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        if back and self.held is not None:
            be = self._be if self._be is not None else ex
            st["card"] = int(self.held["card"])
            st["held_s"] = round(self.s.clock() - self.held["since"], 1)
            st["back_ms"] = round(float((getattr(be, "last", {}) or {}).get("end_ms", -1.0)))
        if self.lending is not None:                # (421) a V100's LEND is out
            st.update(state="releasing", card=int(self.lending["card"]))
        p = self.s.peer
        if p is not None:                           # (421) every partner card: what the driver shows free and whether / how much it can give
            try:
                cards: Dict[str, Any] = {}
                for c in p.cards():
                    k, f = p.kind(c), p.free(c)
                    d: Dict[str, Any] = {"kind": "3080" if k == "pool" else "V100", "can_yield": k == "release"}
                    if f is not None:
                        d["free_mib"] = round(float(f))
                    if k == "release":
                        ce = None if held is not None else p.ceiling(c)     # a hold only looks: no household is refreshed
                        if ce is not None and f is not None:
                            d["giveable_mib"] = max(0, round(float(f) + float(ce) - float(IP.HARD_LINE_MIB)))
                    elif k == "pool":
                        d["why_not"] = "rows are bound into the 5090 through BAR1 and never unmapped"
                    else:
                        d["why_not"] = "no release geometry reported" if k == "unready" else "releases only by exchange jobs (no yield form)"
                    cards[str(int(c))] = d
                st["cards"] = cards
            except Exception as exc:  # noqa: BLE001 -- named
                st["cards_unreadable"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        st["counters"] = dict(self.counters)
        return st

    def _out(self, ok: bool, msg: str, req: Any, send: bool = True, back: bool = False) -> VramYieldReqOutput:
        """The answer to ``req`` (``send`` only says who sends it: the dispatcher returns it, the hold sends it through its seam)."""
        return VramYieldReqOutput(success=bool(ok), message=str(msg), state=self.state(back=back), rid=getattr(req, "rid", None),
                                  http_worker_ipc=getattr(req, "http_worker_ipc", None))


# ---- the wiring into the scheduler process -------------------------------------------------------------------------------------------------
def _free_now() -> Optional[float]:
    try:
        from flliper.srt import formhp_vram_mapper as VM

        f = VM.frei(0, "vram yield query")
        if f is not None:
            return float(f)
    except Exception:  # noqa: BLE001 -- the driver's own reading below
        pass
    try:
        import torch

        return float(torch.cuda.mem_get_info()[0]) / MIB
    except Exception:  # noqa: BLE001
        return None


def _card_id() -> str:
    try:
        import torch

        return "GPU-" + str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
    except Exception:  # noqa: BLE001 -- a label
        return ""


def _close_window(why: str) -> None:
    try:
        from flliper.srt import formhp_vram_ledger as VL

        VL.close_window(why)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


class _RealPeer:
    """(421) The partner cards as the Hauptverteiler (``formhp_vram_haus``) and the exchange's driver know them. A V100's room is a RELEASE room
    in its YIELD form (formhp_pf2b_v100yield): ``peer_room_lend`` asks it, the LEND goes out at once, the card releases its tail's residents
    itself; ``peer_room_return`` + the way home bring them back. Every call runs on the scheduler thread (the mirror's one reader)."""

    @staticmethod
    def _vh() -> Any:
        from flliper.srt import formhp_vram_haus as VH

        return VH

    def __init__(self) -> None:
        self._jobs: Dict[str, int] = {"lend": -1, "ret": -1}     # the control jobs of the standing room's LEND / RETURN

    @staticmethod
    def _sc() -> Any:
        import sys

        return sys.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")   # loaded with the server; never imported for a look

    def _driver(self) -> Any:
        return getattr(getattr(self._vh().BOSS, "peer_room_starter", None), "__self__", None)

    def _room(self, card: int) -> Optional[Dict[str, Any]]:
        drv, sc = self._driver(), self._sc()
        if drv is None or sc is None:
            return None
        return (getattr(drv, "__dict__", {}).get("_peer_room_req") or {}).get(int(sc._tier_of_card(int(card))))

    def _ctl(self) -> Any:
        return (getattr(self._driver(), "__dict__", {}).get("_peer_ctx") or {}).get("control")

    def _answered(self, job: int) -> Optional[bool]:
        """Has the CARD itself answered the latest record? A V100 is a LATE seat: the control counts a record acked without it
        (``FormhpControl.verify``, formhp-v100-1106) -- Z1E50 the host read "lent" 48 ms after the LEND went out, the card worked
        277 ms on it, and the card's free was read before a single resident had left. ``lazy_answered`` (formhp-pf2b-armlazy-1125, built
        for PF2b's ARM) reads the late seats' own ack words; never waits. None = not readable (counted as not answered)."""
        try:
            ctl = self._ctl()
            return bool(ctl.lazy_answered(int(ctl.n_sent), int(job)))
        except Exception:  # noqa: BLE001 -- unreadable is never "answered"
            return None

    def _nacks(self, job: int) -> List[Any]:
        try:
            return list(self._ctl().take_nacks(int(job)) or ()) if int(job) >= 0 else []
        except Exception:  # noqa: BLE001
            return []

    def _demand_residents_mib(self, card: int) -> Optional[float]:
        """A demand arena commits memory only under occupied slots: what the card can release = its residents x the expert's bytes."""
        drv, sc = self._driver(), self._sc()
        if drv is None or sc is None:
            return None
        tier = int(sc._tier_of_card(int(card)))
        geo = sc.CascadeSwapDriver._release_geo(drv, tier)
        if geo is None or not bool(getattr(geo, "demand", False)):
            return None
        import numpy as np

        return float(int(np.count_nonzero(np.asarray(drv.executor.tables.tier_of) == tier)) * int(geo.expert_bytes)) / MIB

    def cards(self) -> List[int]:
        VH = self._vh()
        out = {int(c) for c in VH._CARDS if int(c) != 0} | {int(c) for c in VH._V100}
        try:
            from flliper.srt import formhp_peer_vram as PV

            out |= {int(c) for c in PV.peer_cards()}      # every row of the peer board: a V100 member has no household before its first ask
        except Exception:  # noqa: BLE001 -- the households armed so far
            pass
        return sorted(out)

    def kind(self, card: int) -> Optional[str]:
        VH, c = self._vh(), int(card)
        if c == 0 or c not in self.cards():
            return None
        if not VH.release_room_card(c):
            return "pool"
        if not VH.is_release_card(c):
            return "unready"
        drv, sc = self._driver(), self._sc()
        try:
            ok = drv is not None and sc is not None and bool(sc.CascadeSwapDriver._peer_room_yield_ok(drv, int(sc._tier_of_card(c))))
        except Exception:  # noqa: BLE001 -- unreadable: not the yield form
            ok = False
        return "release" if ok else "moves"

    def _bdf(self, card: int) -> str:
        b = str((self._vh()._V100.get(int(card)) or {}).get("bdf") or "")
        if b:
            return b
        from flliper.srt import formhp_peer_vramask as VA

        return str((VA._member_seat(int(card)) or {}).get("bdf") or "")

    def free(self, card: int) -> Optional[float]:
        c = int(card)
        if self._vh().release_room_card(c):
            try:   # a V100 is visible only to its own NVML: THIS ask's answer is awaited (20 ms), never an earlier event's figure
                from flliper.srt import formhp_peer_vramask as VA

                bdf = self._bdf(c)
                for _ in range(3):
                    r = VA.ask_reading(bdf, fresh=True) if bdf else None
                    if r is not None:
                        return float(r["free"])
                    time.sleep(0.05)
            except Exception:  # noqa: BLE001 -- no figure
                pass
            return None                                  # never an earlier event's figure for a decision of this one
        from flliper.srt import formhp_vram_mapper as VM

        return VM.frei(c, "vram yield")

    def ceiling(self, card: int) -> Optional[float]:
        try:
            r = self._demand_residents_mib(int(card))    # (423) what really leaves a demand arena (an upper bound: pinned experts stay)
            if r is not None:
                return r
        except Exception:  # noqa: BLE001 -- the household's figure below
            pass
        h = self._vh().get(int(card))                    # the card's household, refreshed at this ask (it sets the ceiling of its tails)
        return None if h is None else float(h.snapshot.room_ceiling_mib)

    def clear(self) -> Optional[str]:
        """The guard a PF2b place swap and card 0's phase take, under a name of its own, and never "clear" while something is under way."""
        from flliper.srt import formhp_pf2b_swapbuild as SB

        drv = self._driver()
        bx = getattr(drv, "_bufswap", None)
        if bx is None:
            return None                                  # no exchange between the cards in this server
        bx.hold_for_pf2b(True, CLEAR_HOLD)
        SB.bufswap_hold(drv)                             # waits some milliseconds for the loads in flight
        if bx.idle_for_pf2b():
            return None
        return f"{len(bx.flights)} group(s) in flight, {len(bx.switched)} published"

    def go_on(self) -> None:
        bx = getattr(self._driver(), "_bufswap", None)
        if getattr(bx, "pf2b_hold", None) == CLEAR_HOLD:     # (a PF2b episode's own hold ends with the episode)
            bx.hold_for_pf2b(False, "vram yield over")

    def lend(self, card: int, mib: float) -> Tuple[bool, str]:
        VH, c = self._vh(), int(card)
        if c in VH.BOSS._peer_room or self._room(c) is not None:
            return False, f"a room of card {c} already stands or is on its way"
        drv, sc = self._driver(), self._sc()
        tier = int(sc._tier_of_card(c))
        # (423) the tail is planned HERE, by what its residents hold (a demand arena: a free slot frees nothing), and handed to the starter
        kept, _heat, n_out, why = sc.CascadeSwapDriver._peer_tail_for(drv, tier, float(mib), residents_only=True)
        if not kept:
            return False, str(why or "no tail of that size")
        if not VH.BOSS.peer_room_lend(c, kept, float(mib), f"Abgabe an einen anderen Nutzer der Karte (vram yield): RELEASE-Raum, {int(n_out)} "
                                                           f"Bewohner weichen"):
            return False, "the Hauptverteiler started no room (FORMHP-VRAMBOSS ev=peer_room_lend names the reason)"
        drv._peer_room_put(tier, away=True)              # (423) the LEND's mark: the card loads nothing of its own into the freed bytes
        self._jobs = {"lend": -1, "ret": -1}
        from flliper.srt import formhp_pf2b_v100yield as VY

        VY.go(drv, 0)                                    # the LEND goes out now: nothing of today's path runs from here to the way home's end
        return True, ""

    def step(self, card: int) -> Optional[str]:
        from flliper.srt import formhp_pf2b_v100yield as VY

        drv = self._driver()
        VY.go(drv, 0)                                    # (a room still waiting; a LEND the channel deferred is sent again by the step below)
        fn = getattr(drv, "peer_room_yield_step", None)
        if callable(fn):
            fn(False)                                    # the record's ack is read; never waits
        e = self._vh().BOSS._peer_room.get(int(card))
        if e is None:
            return None
        r = self._room(card) or {}
        if int(r.get("lend_job", -1)) >= 0:
            self._jobs["lend"] = int(r["lend_job"])
        if str(e.get("state")) != "lent":
            return str(e.get("state"))
        if not self._answered(self._jobs.get("lend", -1)):
            return "out"                                 # the host counts the record acked; the CARD's own answer is not in yet
        if self._nacks(self._jobs.get("lend", -1)):
            return "refused"                             # ... and it was a refusal: the room stands in the books and must go home
        return "lent"

    def back(self, card: int) -> bool:
        VH, c = self._vh(), int(card)
        if c not in VH.BOSS._peer_room:
            return True                                  # nothing lent (the yield needed no room / it is back already)
        ok = float(VH.BOSS.peer_room_return(c, "vram yield: Weiter")) > 0.0
        r = self._room(c) or {}
        if int(r.get("ret_job", -1)) >= 0:
            self._jobs["ret"] = int(r["ret_job"])
        return ok

    def home(self, card: int, wait_s: float) -> Tuple[bool, str]:
        from flliper.srt import formhp_pf2b_v100yield as VY

        drv, t_end = self._driver(), time.monotonic() + float(wait_s)
        while True:
            try:
                VY.step_home(drv, f"vram yield card {int(card)}")     # a lent tier's RETURN is sent, a sent record's ack is read
            except VY.YieldLost as exc:
                return False, f"LOST: {str(exc)[:300]}"
            e = self._room(card)
            st = None if not e else str(e.get("state"))
            if e and int(e.get("ret_job", -1)) >= 0:
                self._jobs["ret"] = int(e["ret_job"])
            if st is None or st in ("back", "back-launched"):
                # the host counts the RETURN acked -- the residents are home when the CARD itself answered it (a late seat: _answered)
                if self._answered(self._jobs.get("ret", -1)):
                    bad = self._nacks(self._jobs.get("ret", -1))
                    if bad:
                        return False, f"LOST: the card refused the RETURN after the host had counted it acked ({str(bad[:1])[:200]})"
                    return True, ""
                st = "acked by the host, the card's own answer is still out"
            if time.monotonic() >= t_end:
                # (424) ``e`` is None once the host counted the RETURN acked (the room's entry is gone) -- Z1E51 this line read
                # ``e.get`` there: "the hold's loop raised (AttributeError: 'NoneType' object has no attribute 'get')", the resume was served
                # by the retries but its request was never answered, and the front kept "a resume of card 4 is on its way" for good
                n_ref = int((e or {}).get("ret_nacks", 0) or 0)
                return False, f"its RETURN is {st}" + (f", refused {n_ref} time(s)" if n_ref else "")
            time.sleep(0.003)


def of(sched: Any) -> VramYield:
    """This scheduler's yield (made at the first command; the rank that answers the front)."""
    y = sched.__dict__.get("_vram_yield")
    if y is None:
        from flliper.srt import formhp_image_sched as IS
        from flliper.srt.managers.io_struct import HealthCheckOutput
        from flliper.srt.managers.scheduler_components import request_receiver as RR
        from flliper.srt.managers.utils import is_health_check_generate_req

        rr = sched.request_receiver

        def _load() -> Tuple[int, int]:
            try:
                return len(getattr(sched.running_batch, "reqs", ()) or ()), len(getattr(sched, "waiting_queue", ()) or ())
            except Exception:  # noqa: BLE001 -- a line's numbers
                return 0, 0

        y = sched.__dict__["_vram_yield"] = VramYield(Seams(
            exec_of=lambda: IS._exec_of(sched),
            pull=rr.pull_origin_held,
            intake=rr.intake_hold,
            split=RR.intake_hold_split,
            answer=lambda req, out: IS._answer(sched, req, out),
            answer_health=lambda req: sched.ipc_channels.send_to_tokenizer.send_output(
                HealthCheckOutput(http_worker_ipc=getattr(req, "http_worker_ipc", None))),
            is_health=is_health_check_generate_req,
            free_now=_free_now,
            load=_load,
            close_window=_close_window,
            card_id=_card_id,
            peer=_RealPeer(),
        ))
    return y


def handle(sched: Any, recv_req: VramYieldReqInput) -> Optional[VramYieldReqOutput]:
    """The dispatcher's entry (every rank: control requests are broadcast; only the rank that answers the front acts)."""
    from flliper.srt import formhp_image_sched as IS

    if not IS.answers_front(sched):
        return None
    out = of(sched).handle(recv_req)
    if out is not None and not bool(getattr(recv_req, "reply", True)):
        return None
    return out
