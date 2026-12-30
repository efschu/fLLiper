# SPDX-License-Identifier: Apache-2.0
"""Executable model of the Form B spin-door protocol with an exhaustive interleaving explorer (WP6).

Companion of ``formhp_door.py`` (read its docstring first: protocol, templates, WDSPIN-1023 history).
This file is stdlib-only and CPU-only. It models the protocol at the granularity of ONE shared-memory
access per step (one store or one load), explores EVERY interleaving of the parties by DFS over the
reachable state graph, and checks:

  * no stale read     the payload a party reads after its wait carries the stamp of the awaited seq
  * no lost wakeup    no reachable state in which a party waits and no party can ever make a step
                      (a deadlock), and without any abort source every run completes all rounds
  * abort reaches all if the abort claim was taken, both parties ended (OK or ABORTED), both abort
                      mirrors are set, the diag record is complete; mirrors are never cleared
  * no false abort    a deadline verdict is made on a FRESH read, never on a stale one
  * diag order        the record's "published" word is never visible before its fields

Parties: P = producer (host-card graph), C = consumer (CPU poller or peer replay loop), and optionally
W = one external watchdog that fires once at any point (PEER_GONE / HOST_RELEASE; barlink's
``abortHost`` analogue). W writes ONLY the abort mirrors, never a wait word: a release written by a
party that is not the normal writer of that word creates two writers, and a later normal store would
overwrite the release (the explorer finds exactly this deadlock if W is made to write wait words; see
``ext_writes_release`` and the test). Self-aborting P/C release only the word they normally write.

Time is not modelled; a DEADLINE is an adversarial scheduler choice: whenever a party with a deadline
has just failed a read, "time is up" may fire. That covers the CPU-descheduled case: C simply does not
get a step while P times out, and then resumes at any later point. Probing the abort mirror is modelled
at probe_mask = 0 (after every failed read); the real mask (1023) only delays the probe and a delay
cannot change safety, only latency (the loop is fair).

Memory ordering is represented by program order: a store sequence "payload, trailer, flag" is three
steps, and a mutant that swaps two of them is caught. What is NOT modelled: weak-memory reordering of
loads on the reader (stands for the acquire fence after the spin), PCIe completion timing, payload size
(a stamp word stands for it), epoch restart after an abort (a restart starts from a zeroed mailbox).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterator, List, NamedTuple, Optional, Set, Tuple

from flliper.srt.layers.moe import formhp_door as D

RELEASE = D.RELEASE_WORD

# mutants (each MUST be caught by some configuration; the test asserts it)
MUTANTS: Dict[str, str] = {
    "flag_before_payload": "P stores REQ before the request payload (missing release fence)",
    "done_before_payload": "C stores DONE before the response payload",
    "round_local_seq": "seq restarts every round and the words are zeroed at round start (no absolute counter)",
    "no_fresh_reread": "deadline verdict is taken on the last failed read instead of one fresh read",
    "eq_wait": "wait predicate is == instead of >= (RELEASE_WORD cannot pass)",
    "abort_silent": "aborter writes only the diag record: no mirror, no release",
    "abort_mirror_only_self": "aborter sets only its OWN mirror (the peer is never told)",
    "diag_ready_early": "diag 'published' word is stored before the diag fields",
    "mirror_non_sticky": "each party clears its own abort mirror at round start",
    "ext_writes_release": "release-only protocol where the external watchdog writes the wait words (two writers per word)",
}


@dataclass(frozen=True)
class Config:
    rounds: int = 2
    layers: int = 2
    deadline_p: bool = False      # P's wait on DONE has a deadline
    deadline_c: bool = False      # C's in-round wait on REQ has a deadline (idle wait between rounds: none)
    ext_abort: bool = False       # one external watchdog fires once, anywhere
    use_mirrors: bool = True      # abort mirrors, polled by every wait
    use_release: bool = True      # aborter stores RELEASE_WORD into the word it normally writes
    poller_precheck: bool = True  # C looks at its mirror before publishing DONE
    mutant: Optional[str] = None

    @property
    def n(self) -> int:
        return self.rounds * self.layers


class S(NamedTuple):
    req: int = 0
    done: int = 0
    mirP: int = 0
    mirC: int = 0
    claim: int = 0
    reqpl: int = 0
    resppl: int = 0
    dfields: int = 0
    dready: int = 0
    # party P
    p_pc: str = "S1"
    p_s: int = 1
    p_k: int = 0
    p_aw: int = 0
    p_won: int = 0
    p_last: int = -1
    # party C
    c_pc: str = "WAIT"
    c_s: int = 1
    c_k: int = 0
    c_aw: int = 0
    c_won: int = 0
    c_last: int = -1
    # watchdog
    w_pc: str = "IDLE"
    w_k: int = 0
    w_won: int = 0


Trans = Tuple[str, S, Tuple[str, ...]]  # (label, next state, violations)

_TERMINAL = ("OK", "ABORTED")


class DoorModel:
    def __init__(self, cfg: Config):
        if cfg.mutant is not None and cfg.mutant not in MUTANTS:
            raise ValueError(f"unknown mutant {cfg.mutant!r}")
        if cfg.ext_abort and not cfg.use_mirrors and cfg.mutant != "ext_writes_release":
            raise ValueError("an external abort can only be delivered through the abort mirrors (use_mirrors=True)")
        self.cfg = cfg
        self.m = cfg.mutant
        self.N = cfg.n
        self.L = cfg.layers

    # ------------------------------------------------------------------ helpers
    def want(self, s: int) -> int:
        return (s - 1) % self.L + 1 if self.m == "round_local_seq" else s

    def sat(self, v: int, want: int) -> bool:
        return v == want if self.m == "eq_wait" else v >= want

    def first_of_round(self, s: int) -> bool:
        return (s - 1) % self.L == 0

    def initial(self) -> S:
        st = S()
        if self.cfg.ext_abort:
            return st
        return st._replace(w_pc="NA")

    # abort op lists -------------------------------------------------------------
    def ops_for(self, who: str) -> List[str]:
        c = self.cfg
        if self.m == "abort_silent":
            return ["claim", "dfields", "dready"]
        ops = ["claim"]
        if c.use_mirrors:
            ops += ["mirror_self"] if self.m == "abort_mirror_only_self" else ["mirror_other", "mirror_self"]
        if c.use_release and who in ("P", "C") and self.m != "abort_mirror_only_self":
            ops += ["release"]
        diag = ["dfields", "dready"]
        if self.m == "diag_ready_early":
            diag = ["dready", "dfields"]
        return ops + diag

    def ops_ext(self) -> List[str]:
        ops = ["claim"]
        if self.cfg.use_mirrors:
            ops += ["mirror_P", "mirror_C"]
        if self.m == "ext_writes_release":
            ops += ["release_req", "release_done"]
        return ops + ["dfields", "dready"]

    # ------------------------------------------------------------------ one party-step
    def _abort_op(self, st: S, who: str) -> Iterator[Trans]:
        """Run the next op of ``who``'s abort procedure (who in P, C, W)."""
        if who == "P":
            k, aw, won = st.p_k, st.p_aw, st.p_won
            ops = self.ops_for("P")
        elif who == "C":
            k, aw, won = st.c_k, st.c_aw, st.c_won
            ops = self.ops_for("C")
        else:
            k, won = st.w_k, st.w_won
            aw = D.abort_word(D.ABORT_PEER_GONE, 9, 0)
            ops = self.ops_ext()
        op = ops[k]
        viol: List[str] = []
        new = st
        if op == "claim":
            if st.claim == 0:
                new = new._replace(claim=aw)
                won = 1
            else:
                won = 0
        elif op in ("mirror_other", "mirror_self", "mirror_P", "mirror_C"):
            if op == "mirror_P" or (op == "mirror_other" and who == "C") or (op == "mirror_self" and who == "P"):
                if st.mirP == 0:
                    new = new._replace(mirP=aw)
            else:
                if st.mirC == 0:
                    new = new._replace(mirC=aw)
        elif op == "release":
            new = new._replace(req=RELEASE) if who == "P" else new._replace(done=RELEASE)
        elif op == "release_req":
            new = new._replace(req=RELEASE)
        elif op == "release_done":
            new = new._replace(done=RELEASE)
        elif op == "dfields":
            if won:
                new = new._replace(dfields=1)
        elif op == "dready":
            if won:
                if new.dfields == 0:
                    viol.append("diag_ready_before_fields")
                new = new._replace(dready=aw)
        else:  # pragma: no cover
            raise AssertionError(op)
        k += 1
        done = k >= len(ops)
        if who == "P":
            new = new._replace(p_k=k, p_won=won, p_pc="ABORTED" if done else "ABORTING")
        elif who == "C":
            new = new._replace(c_k=k, c_won=won, c_pc="ABORTED" if done else "ABORTING")
        else:
            new = new._replace(w_k=k, w_won=won, w_pc="OK" if done else "ABORTING")
        yield (f"{who}:abort:{op}", new, tuple(viol))

    def _begin_abort(self, st: S, who: str, reason: int, seq: int) -> S:
        aw = D.abort_word(reason, 0 if who == "P" else 1, seq)
        if who == "P":
            return st._replace(p_pc="ABORTING", p_k=0, p_aw=aw)
        return st._replace(c_pc="ABORTING", c_k=0, c_aw=aw)

    def steps_p(self, st: S) -> Iterator[Trans]:
        pc, s = st.p_pc, st.p_s
        if pc in _TERMINAL:
            return
        if pc == "ABORTING":
            yield from self._abort_op(st, "P")
            return
        if pc == "S1":
            # round start housekeeping of the broken variants
            new = st
            if self.first_of_round(s) and self.m == "mirror_non_sticky":
                new = new._replace(mirP=0)
            if self.first_of_round(s) and s > 1 and self.m == "round_local_seq":
                new = new._replace(req=0)
            if self.m == "flag_before_payload":
                new = new._replace(req=self.want(s))
            else:
                new = new._replace(reqpl=s)
            yield ("P:S1", new._replace(p_pc="S2"), ())
        elif pc == "S2":
            if self.m == "flag_before_payload":
                new = st._replace(reqpl=s)
            else:
                new = st._replace(req=self.want(s))
            yield ("P:S2", new._replace(p_pc="WAIT", p_last=-1), ())
        elif pc == "WAIT":
            w = self.want(s)
            v = st.done
            satisfied = self.sat(v, w)
            if satisfied:
                yield ("P:wait:ok", st._replace(p_pc="ABORTED" if v == RELEASE else "READ"), ())
            else:
                # failed read: remember it (the stale value of the no_fresh_reread mutant), probe the mirror
                if st.p_last != v:
                    yield ("P:wait:fail", st._replace(p_last=v), ())
                if self.cfg.use_mirrors and st.mirP != 0:
                    yield ("P:wait:mirror", st._replace(p_pc="ABORTED"), ())
            if self.cfg.deadline_p:
                if self.m == "no_fresh_reread":
                    # the verdict uses the value of the last FAILED read, even if DONE arrived since
                    if st.p_last != -1 and not self.sat(st.p_last, w):
                        viol = ("false_abort_stale_verdict",) if satisfied else ()
                        yield ("P:wait:timeout", self._begin_abort(st, "P", D.ABORT_DEADLINE_DONE, s), viol)
                elif not satisfied:
                    # one FRESH read decides; it is the same load that just failed, so: abort
                    yield ("P:wait:timeout", self._begin_abort(st, "P", D.ABORT_DEADLINE_DONE, s), ())
        elif pc == "READ":
            viol = () if st.resppl == s else (f"stale_read_P(seq {s}, stamp {st.resppl})",)
            if s >= self.N:
                yield ("P:read", st._replace(p_pc="OK", p_s=s + 1), viol)
            else:
                yield ("P:read", st._replace(p_pc="S1", p_s=s + 1), viol)
        else:  # pragma: no cover
            raise AssertionError(pc)

    def steps_c(self, st: S) -> Iterator[Trans]:
        pc, s = st.c_pc, st.c_s
        if pc in _TERMINAL:
            return
        if pc == "ABORTING":
            yield from self._abort_op(st, "C")
            return
        if pc == "WAIT":
            w = self.want(s)
            v = st.req
            satisfied = self.sat(v, w)
            if satisfied:
                yield ("C:wait:ok", st._replace(c_pc="ABORTED" if v == RELEASE else "READ"), ())
            else:
                if st.c_last != v:
                    yield ("C:wait:fail", st._replace(c_last=v), ())
                if self.cfg.use_mirrors and st.mirC != 0:
                    yield ("C:wait:mirror", st._replace(c_pc="ABORTED"), ())
            in_round = not self.first_of_round(s)
            if self.cfg.deadline_c and in_round:
                if self.m == "no_fresh_reread":
                    if st.c_last != -1 and not self.sat(st.c_last, w):
                        viol = ("false_abort_stale_verdict",) if satisfied else ()
                        yield ("C:wait:timeout", self._begin_abort(st, "C", D.ABORT_DEADLINE_REQ, s), viol)
                elif not satisfied:
                    yield ("C:wait:timeout", self._begin_abort(st, "C", D.ABORT_DEADLINE_REQ, s), ())
        elif pc == "READ":
            viol = () if st.reqpl == s else (f"stale_read_C(seq {s}, stamp {st.reqpl})",)
            nxt = "PRECHECK" if self.cfg.poller_precheck else "RESP"
            yield ("C:read", st._replace(c_pc=nxt), viol)
        elif pc == "PRECHECK":
            if self.cfg.use_mirrors and st.mirC != 0:
                yield ("C:precheck:abort", st._replace(c_pc="ABORTED"), ())
            else:
                yield ("C:precheck:ok", st._replace(c_pc="RESP"), ())
        elif pc == "RESP":
            if self.m == "done_before_payload":
                yield ("C:RESP", st._replace(done=self.want(s), c_pc="DONE"), ())
            else:
                yield ("C:RESP", st._replace(resppl=s, c_pc="DONE"), ())
        elif pc == "DONE":
            if self.m == "done_before_payload":
                new = st._replace(resppl=s)
            else:
                new = st._replace(done=self.want(s))
            nxt_s = s + 1
            if nxt_s > self.N:
                new = new._replace(c_pc="OK", c_s=nxt_s)
            else:
                new = new._replace(c_pc="WAIT", c_s=nxt_s, c_last=-1)
                if self.first_of_round(nxt_s):
                    if self.m == "mirror_non_sticky":
                        new = new._replace(mirC=0)
                    if self.m == "round_local_seq":
                        new = new._replace(done=0)
            yield ("C:DONE", new, ())
        else:  # pragma: no cover
            raise AssertionError(pc)

    def steps_w(self, st: S) -> Iterator[Trans]:
        if st.w_pc == "IDLE":
            yield ("W:fire", st._replace(w_pc="ABORTING", w_k=0), ())
        elif st.w_pc == "ABORTING":
            yield from self._abort_op(st, "W")

    @staticmethod
    def _mono(old: S, new: S) -> Tuple[str, ...]:
        v = []
        if old.mirP != 0 and new.mirP == 0:
            v.append("mirror_cleared(P)")
        if old.mirC != 0 and new.mirC == 0:
            v.append("mirror_cleared(C)")
        return tuple(v)

    def transitions(self, st: S) -> List[Tuple[str, str, S, Tuple[str, ...]]]:
        out = []
        for party, fn in (("P", self.steps_p), ("C", self.steps_c), ("W", self.steps_w)):
            for label, new, viol in fn(st):
                if new != st:
                    out.append((party, label, new, viol + self._mono(st, new)))
        return out

    # ------------------------------------------------------------------ terminal checks
    def is_terminal(self, st: S) -> bool:
        return st.p_pc in _TERMINAL and st.c_pc in _TERMINAL and st.w_pc in ("OK", "NA")

    def final_violations(self, st: S) -> List[str]:
        v: List[str] = []
        if st.claim == 0:
            if not (st.p_pc == "OK" and st.c_pc == "OK"):
                v.append(f"no_abort_but_not_complete(P={st.p_pc}, C={st.c_pc})")
        else:
            if self.cfg.use_mirrors and (st.mirP == 0 or st.mirC == 0):
                v.append(f"abort_did_not_reach_all(mirP={st.mirP != 0}, mirC={st.mirC != 0})")
            if st.dready != st.claim and not (st.dready == 0 and st.dfields == 0):
                v.append("diag_incomplete")
            if st.dready == 0:
                v.append("diag_incomplete")
        return v


@dataclass
class Result:
    cfg: Config
    states: int = 0
    terminals: int = 0
    violations: List[Tuple[str, List[str]]] = field(default_factory=list)  # (message, trace)
    outcomes: Set[Tuple[str, str, str]] = field(default_factory=set)  # (P status, C status, abort reason name)

    @property
    def ok(self) -> bool:
        return not self.violations


def explore(cfg: Config, max_states: int = 3_000_000, stop_at_first: bool = False) -> Result:
    """DFS over every reachable state; violations carry the schedule that reaches them."""
    model = DoorModel(cfg)
    init = model.initial()
    res = Result(cfg)
    parent: Dict[S, Tuple[Optional[S], str]] = {init: (None, "")}
    stack = [init]

    def trace(state: S, extra: str = "") -> List[str]:
        out = [extra] if extra else []
        cur: Optional[S] = state
        while cur is not None:
            prev, lab = parent[cur]
            if lab:
                out.append(lab)
            cur = prev
        out.reverse()
        return out

    while stack:
        st = stack.pop()
        trs = model.transitions(st)
        if not trs:
            if model.is_terminal(st):
                res.terminals += 1
                reason = D.ABORT_REASON_NAMES.get(D.decode_abort_word(st.claim)[0], "?") if st.claim else "none"
                res.outcomes.add((st.p_pc, st.c_pc, reason))
                for msg in model.final_violations(st):
                    res.violations.append((msg, trace(st)))
            else:
                res.violations.append((f"deadlock(P={st.p_pc}@{st.p_s}, C={st.c_pc}@{st.c_s}, req={st.req}, done={st.done})", trace(st)))
            if stop_at_first and res.violations:
                break
            continue
        for party, label, new, viol in trs:
            for msg in viol:
                res.violations.append((msg, trace(st, label)))
            if new not in parent:
                parent[new] = (st, label)
                stack.append(new)
                if len(parent) > max_states:
                    raise RuntimeError(f"state space exceeded {max_states}")
        if stop_at_first and res.violations:
            break
    res.states = len(parent)
    return res


def replay(cfg: Config, schedule: List[Tuple[str, str]]) -> Tuple[S, List[str]]:
    """Run a scripted schedule: each entry is (party, label-prefix). Raises if a step is not enabled.
    Returns (final state, violations seen). Used for the named scenarios in the test file."""
    model = DoorModel(cfg)
    st = model.initial()
    seen: List[str] = []
    for party, prefix in schedule:
        for p, label, new, viol in model.transitions(st):
            if p == party and label.startswith(prefix):
                st = new
                seen.extend(viol)
                break
        else:
            raise AssertionError(f"step {party}:{prefix} not enabled in {st}")
    return st, seen
