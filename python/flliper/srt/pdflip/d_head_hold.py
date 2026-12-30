"""DQH: a refused D queue head is re-evaluated on a state change, not every round.

NF int18, 08.10. (D log boot_weg2_dkrnfint4h6ablxcbar1dauer10081149_e69f28a7f6_
1008_115011.D.log, TP0): pdflip-28-97 stood at the head of D's queue
 and was refused by the KV gate (``H105d FORM-A-CUT LOAD-BACK ROOM``,
NO_TOKEN) in EVERY scheduler round -- 1245 ``PDFLIP X-GATE ... verdict=admit`` with
its matches, ~4.3 ``#1427 ARENA-DROP freed=0`` and one ``EVICT-FRONTIER-CENSUS``
per decode round. Measured per decode round (Decode rank batch ``t:`` deltas
minus ``gpu-ms``): host gap 5-9 ms at 12:11 (no head), 124-129 ms at 12:14-12:16;
rounds with the evaluation 103.6 ms, rounds without it -3.2 ms.

THE RULE (group D, Form A token cut -- NF only; since formhp-admitlife-1028 also the Form B host, a world of one, whose
fingerprint adds the KV stage and the seat limit): after a pass that built nothing
while requests wait (S42: with or without a refused HOL head, ``pdflip/hol_overtake.py``),
the next passes are not built as long as nothing the verdict reads has changed --
the head, the waiting set, the running set, the landed prefetches, the binding
generation, no chunked continuation -- and at the latest every
``REEVAL_EVERY_PASSES`` passes (the
rank-local room: host arena, write-through acks, evictions). Every input is
replicated and the pass count is the same on every rank, so the group holds and
evaluates on the same iterations (the elif chain of ``get_next_batch_to_run``
keeps the budget site's collectives untouched). The held head stays named: a
throttled ``PDFLIP D-HEAD-HOLD`` line. Nothing is given up -- the head is evaluated
again at the next change and at least every ``REEVAL_EVERY_PASSES`` passes."""

from __future__ import annotations

import logging
from typing import Any, Callable, Iterable, Optional

import msgspec

logger = logging.getLogger(__name__)

#: a held head is evaluated again at the latest after this many held passes
REEVAL_EVERY_PASSES = 16


class HeadHoldState(msgspec.Struct):
    """The armed fingerprint (None = not armed), the held passes since the last
    evaluation, and the totals for the status line."""

    fingerprint: Optional[tuple] = None
    held: int = 0
    held_total: int = 0
    log_n: int = 0
    #: S42r A1: calls of ``should_hold`` -- one per scheduler iteration on every rank alike (the armed budget site
    #: of every rank, or the elif chain), whatever the outcome; the group-wide re-evaluation is phase-locked to it.
    tick: int = 0
    #: formhp-dqh-idle-1103: evaluations an EMPTY running set forced through the hold (every such iteration while the
    #: card idles); beside ``held_total`` it says how much of the hold history was decode-protecting vs idle-time.
    idle_evals: int = 0


def fingerprint(
    *,
    hol_state: Optional[dict],
    waiting: Iterable[Any],
    running: Iterable[Any],
    prefetch_verdicts: Optional[dict],
    continuation: bool,
    generation: Optional[int] = None,
) -> Optional[tuple]:
    """What the waiting queue's verdict reads, as replicated values; None when
    nothing can be held (an empty queue, a chunked continuation runs).

    S42: THE REFUSED HEAD IS NO LONGER A PRECONDITION, only a term. rc11 14:13
    (boot ..._49f9c2ea4d_1018_133242, D TP0, 6 waiting, 902 rounds/min): every
    pass built nothing without a single NO_TOKEN (no ``X-GATE``, no admission
    match: exactly 4.000 ``#1042 EXTENT LIFECYCLE set`` per round, all of them
    the head vote), and ``_pdflip_hol`` still named rid 34-107 -- the refused
    head of 14:09, admitted since, never cleared (``hol_overtake.
    note_head_admitted`` has no caller). With the head required, DQH could not
    arm and every round paid the full head vote (sched_ms 56.9). A pass that
    built nothing is held on the same rule whichever gate of the pass declined
    the queue (park gate, deferred prefetch, room, seats): the waiting and
    running sets, the landed prefetches and the generation are what can change
    its outcome group-wide; what is rank-local or timed is bounded by
    ``REEVAL_EVERY_PASSES``.

    ``generation`` (S42): the HiCache binding generation -- it moves at every
    flip/cutover on every rank alike, so a held queue is evaluated again after a
    flip instead of riding a fingerprint taken in the previous layout."""
    if continuation:
        return None
    waiting_rids = tuple(sorted(str(q.rid) for q in waiting))
    if not waiting_rids:
        return None
    head = (hol_state or {}).get("rid")
    head = str(head) if head is not None and str(head) in waiting_rids else None
    landed = tuple(sorted(str(k) for k, v in (prefetch_verdicts or {}).items() if v))
    running_rids = tuple(sorted(str(r.rid) for r in running))
    return (head, waiting_rids, running_rids, landed, generation)


#: LENDPP-1021: the index of the landed-prefetch term in ``fingerprint``'s tuple (head, waiting, running, landed,
#: generation) -- the one term the pass CONSUMES (``_get_new_batch_prefill_raw`` pops the drain memo)
LANDED_TERM = 3


def same_but_landed(fp: Optional[tuple], armed: Optional[tuple]) -> bool:
    """LENDPP-1021: ``fp`` equals the ARMED fingerprint in every term but the landed prefetches -- what a reader
    sees once the pass's drain memo is consumed (``landed`` reads ``()``) while nothing else changed. Replicated
    terms only."""
    if fp is None or armed is None or len(fp) != len(armed) or len(fp) <= LANDED_TERM:
        return False
    return all(a == b for i, (a, b) in enumerate(zip(fp, armed)) if i != LANDED_TERM)


class DHeadHold:
    """One per scheduler. ``group_d`` is fixed at construction; ``token_cut`` is
    read per call (the Form A plan is installed after the scheduler is built) --
    both group-uniform."""

    def __init__(self, *, group_d: bool, token_cut: Callable[[], bool]):
        self.group_d = bool(group_d)
        self.token_cut = token_cut
        self.state = HeadHoldState()

    @property
    def enabled(self) -> bool:
        return self.group_d and bool(self.token_cut())

    def should_hold(self, fp: Optional[tuple]) -> bool:
        """True = do not build this pass (nothing the verdict reads changed)."""
        st = self.state
        # S42r A1 (review nf-review-s42-1018): THE 16-PASS BOUND IS PHASE-LOCKED TO A REPLICATED TICK. ``held`` is
        # per rank and restarts at every evaluated pass of that rank; after ONE iteration in which the ranks decided
        # differently (a rank-local fingerprint input, e.g. a landed verdict one iteration apart), the ranks hit
        # their 16-pass bound on different iterations for ever -- and since S42 a lone evaluation sees every head
        # arm ABSENT (the holding ranks abstain), so it can admit nothing: the bound that exists for rank-local room
        # and timed gates never re-evaluated the group jointly again until a replicated change (probe: ranks 0/2
        # evaluated on 16/33/50/67, rank 1 on 0/17/34/51/68, group match on none). ``tick`` advances once per call
        # on every rank whatever the outcome, so every ``REEVAL_EVERY_PASSES + 1``-th iteration is a JOINT
        # evaluation, desync or not.
        tick = st.tick  # this iteration's index (0 = the scheduler's first call), replicated
        st.tick = tick + 1
        if fp is None or st.fingerprint is None or not self.enabled:
            return False
        if not fp[2]:
            # formhp-dqh-idle-1103 (start minute of boot 230aq, boot_weg2_dkrnfnvfp4bbar1sw311030244_66060f0908_
            # 1103_024438.D.log): with NOTHING decoding the hold kept six queued heads unevaluated between its
            # throttled re-checks (PDFLIP D-HEAD-HOLD held_total 1..64 at waiting=6 running=0; phase-choice
            # names the same population free_seat_waits=104, window p50 11538 ms). The hold exists to keep the head
            # vote off DECODE rounds; beside an idle card it saves nothing the head could not have used -- every
            # landed prefix or freed slot is waited for a whole throttle interval instead of being seen on the next
            # pass. Evaluate immediately while the running set is empty; the throttle stays for decode rounds.
            st.idle_evals += 1
            st.fingerprint = None
            return False
        if (
            fp != st.fingerprint
            or st.held >= REEVAL_EVERY_PASSES
            or (tick > 0 and tick % (REEVAL_EVERY_PASSES + 1) == 0)
        ):
            st.fingerprint = None
            return False
        st.held += 1
        st.held_total += 1
        self._status(fp)
        return True

    def note_pass(self, *, fp: Optional[tuple], built_nothing: bool) -> None:
        """After an evaluated pass: arm on a refused head, disarm otherwise."""
        st = self.state
        st.fingerprint = fp if (self.enabled and built_nothing and fp is not None) else None
        st.held = 0

    def _status(self, fp: tuple) -> None:
        st = self.state
        st.log_n += 1
        n = st.log_n
        if n <= 4 or (n & (n - 1)) == 0:
            logger.info(
                "PDFLIP D-HEAD-HOLD head=%s held_total=%d waiting=%d running=%d idle_evals=%d (n=%d): the "
                "refused head is evaluated again when the head, the waiting or running set or "
                "a landed prefetch or the binding generation changes, and at the latest every %d "
                "passes -- not in every decode round; the head vote is not measured on a held pass either (S42)",
                fp[0] or "-", st.held_total, len(fp[1]), len(fp[2]), st.idle_evals, n, REEVAL_EVERY_PASSES,
            )


def form_b_dqh_on() -> bool:
    """formhp-admitlife-1028: ``FLLIPER_FORMHP_DQH`` (default ON); an unreadable env layer reads the variable itself."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_DQH.get())
    except Exception:  # noqa: BLE001 -- env layer not up
        import os

        raw = str(os.environ.get("FLLIPER_FORMHP_DQH", "") or "").strip().lower()
        return raw not in ("0", "false", "off", "no")


def build(*, group: str, solo: Optional[Callable[[], bool]] = None) -> DHeadHold:
    """``solo`` (formhp-admitlife-1028): the scheduler's Form B predicate (``_formhp_solo``, set at the detach, so read per
    call like the token cut). The Form B host is a world of one -- every DQH input is its own, nothing to replicate -- and
    its queue head is refused for minutes while the KV sits at the top stage (formb137: 1882 pricings of one head in 105 s,
    sched_ms 15-23 ms per decode round against 1.6-2.3 ms with an empty queue). Form A keeps its token-cut predicate."""
    from flliper.srt import rank_role

    def _active() -> bool:
        if rank_role.form_a_token_cut_active():
            return True
        return bool(solo is not None and solo() and form_b_dqh_on())

    return DHeadHold(group_d=str(group).strip().upper() == "D", token_cut=_active)
