"""cxxrec-1111: FORMHP-CXXREC -- the scheduler-side C++ recording state machine (formhp_cxxrec).

The phases of formhp_cxxwarm.plan run INSIDE the scheduler loop (no HTTP, no tokenizer): the machine arms on a GO rid, waits for it
to leave the live lists, then walks its RecPhase list. EVERY phase goes through the queue intake in ONE inject_queue call; before the
feed sits a NON-blocking seat ask (Hooks.seat_ask: True = mapped now, False = next loop iteration), so the machine never waits -- the
next event IS the next loop iteration. Seats and feed decide through Hooks.agree (the TP-rank MIN, two votes per seat pass, R11);
the wall clock only flips through that vote every 64th step. ACTIVE[0] makes the hook sites zero-work once the run is done. CPU
world: FakeHooks drives the machine; SchedHooks is checked against a fake formhp_seats module and the real intake parts.
"""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace

import pytest

from flliper.srt import formhp_cxxrec as rec
from flliper.srt import formhp_cxxwarm as cw

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

MAX_BS, WINDOW, BLOCK, CHUNK, VOCAB = 3, 64, 8, 256, 32000


def _pname(rid: str) -> str:
    """The phase name out of a rec rid ("<REC_PREFIX><name>-[narrow-]<i>-<seq>")."""
    name = rid[len(rec.REC_PREFIX):].rsplit("-", 2)[0]
    if name.endswith("-narrow"):  # the narrow tag sits between the name and the request number; phase names end on "-bs<N>" or bare
        name = name[: -len("-narrow")]
    return name


class FakeHooks(rec.Hooks):
    """Records every call; inject_queue puts the phase's rids into `live`, finish() takes them away again."""

    def __init__(self):
        self.calls = []
        self.live = set()
        self.statuses = []  # read at a phase END (cur still set in _finish_phase)
        self.catchup_statuses = []  # read in the catch-up stage / after the last phase (cur is None)
        self.seat_script = []  # bools popped per seat_ask; exhausted -> True
        self.seat_hard = None  # text -> seat_ask raises Refused with it
        self.seat_raise = None  # an exception INSTANCE -> seat_ask raises it (an unexpected, non-Refused failure)
        self.inject_error = None  # text -> inject_queue raises RuntimeError with it
        self.now_s = 0.0
        self.now_step = 0.0
        self.agree_value = None  # None: pass local_ok through; else this fixed value
        self.agree_fn = None  # callable(local_ok) -> bool; wins over agree_value; None = the old behaviour
        self.flags_fn = None  # callable(list) -> list for agree_flags; None = the flags unchanged
        self.agree_calls = 0
        self.aborted = []  # the rid tuples handed to abort_rids
        self.live_raise = 0  # the next N live_rids calls raise (a failed reading inside the loop step)
        self.now_raise = 0  # the next N now() calls raise (a failed clock reading)
        self.now_raise_at_vote = False  # now() raises in every seat / wait iteration whose iteration counter makes the 64-step timeout vote due
        self.agree_raise = 0  # the next N agree() calls raise (a failed group vote = an unexpected failure inside the loop step)

    def live_rids(self, sched):
        if self.live_raise > 0:
            self.live_raise -= 1
            raise RuntimeError("live lists unreadable")
        return set(self.live)

    def inject_queue(self, sched, specs):
        self.calls.append(("inject_queue", _pname(specs[0]["rid"]), len(specs)))
        if self.inject_error:
            raise RuntimeError(self.inject_error)
        self._add(specs)

    def _add(self, specs):
        for s in specs:
            self.live.add(s["rid"])

    def seat_ask(self, sched, n):
        self.calls.append(("seat_ask", n))
        if self.seat_hard is not None:
            raise rec.Refused(self.seat_hard)
        if self.seat_raise is not None:
            raise self.seat_raise
        if self.seat_script:
            return bool(self.seat_script.pop(0))
        return True

    def seat_exit(self, sched, token):
        self.calls.append(("seat_exit",))

    def cxx_status(self, sched):
        if rec._REC.cur is None:  # catch-up stage or after the last phase (_finish_phase reads WITH cur set)
            if self.catchup_statuses:
                return self.catchup_statuses.pop(0)
            return {}
        if self.statuses:
            return self.statuses.pop(0)
        return {}

    def agree(self, sched, local_ok):
        if self.agree_raise > 0:
            self.agree_raise -= 1
            raise RuntimeError("group vote failed")
        self.agree_calls += 1
        self.calls.append(("agree", bool(local_ok)))
        if self.agree_fn is not None:
            return bool(self.agree_fn(bool(local_ok)))
        return bool(local_ok) if self.agree_value is None else self.agree_value

    def agree_flags(self, sched, flags):
        self.calls.append(("agree_flags", tuple(flags)))
        if self.flags_fn is not None:
            return list(self.flags_fn(list(flags)))
        return list(flags)

    def abort_rids(self, sched, rids):
        self.calls.append(("abort_rids", tuple(rids)))
        self.aborted.append(tuple(rids))

    def now(self):
        if self.now_raise_at_vote and rec._REC.pstate in ("seat", "wait") and rec._REC.iter % 64 == 0:
            raise RuntimeError("clock unreadable at the vote")
        if self.now_raise > 0:
            self.now_raise -= 1
            raise RuntimeError("clock unreadable")
        v = self.now_s
        self.now_s += self.now_step
        return v

    def finish(self, rids=None):
        for r in (list(self.live) if rids is None else rids):
            self.live.discard(r)


def make_sched():
    return SimpleNamespace(
        server_args=SimpleNamespace(max_running_requests=MAX_BS, speculative_draft_window_size=WINDOW, speculative_num_draft_tokens=BLOCK, chunked_prefill_size=CHUNK),
        model_config=SimpleNamespace(vocab_size=VOCAB),
    )


@pytest.fixture(autouse=True)
def _cxxrec_env(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXREC", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_CXXWARM_STRICT", raising=False)
    # CX1B3: this file pins the phase route (one decode phase per selector-accept variant, every bs); the sweep / rung form is pinned in test_formhp_cxxwarm_direkt_b3_1113.py
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_SWEEP", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_RUNGS", "0")
    # CX1B3 review d: the form (rungs / sweep) is voted ONCE at the start by the group (+2 collectives) and the two gates always vote; the vote sequence of the phase route is pinned here
    # without them (they are pinned in test_formhp_cxxwarm_direkt_b3_1113.py)
    monkeypatch.setattr(rec, "_group_form", lambda sched, hooks, sa, max_bs: (None, False))
    rec.reset_for_tests()
    yield
    rec.reset_for_tests()


def _arm(hooks):
    """GO request arrives while still live, then finishes: armed -> the next step builds the phases."""
    go = rec.GO_PREFIX + "1"
    hooks.live.add(go)
    rec.note_request_in(go)
    hooks.finish([go])


def drive(sched, hooks, steps=800):
    """One step per loop iteration; after EVERY step the test lets the phase's rids finish."""
    batches = []
    for _ in range(steps):
        n0 = len(hooks.calls)
        rec.step(sched, hooks)
        batches.append(hooks.calls[n0:])
        hooks.finish()
        if rec.status()["done"]:
            return batches
    return batches


# ---- 1: seats and positions ----------------------------------------------------------------------------

def test_build_phases_seats():
    base = cw.plan(MAX_BS, WINDOW, BLOCK, CHUNK)
    phases = rec.build_phases(MAX_BS, WINDOW, BLOCK, CHUNK)
    names = [p.name for p in phases]
    assert names.count("prime") == 1
    assert [n for n in names if n != "prime"] == [p.name for p in base]  # every planned name survives in the planned order
    gi = names.index("grow")
    assert names[gi + 1] == "prime"  # prime sits directly after grow
    by = {p.name: p for p in phases}
    prime = by["prime"]
    assert prime.bs == MAX_BS and prime.max_new == 1 and prime.seats == 1  # PARALLEL with full prompts on ONE seat
    assert prime.prompt_len == WINDOW + 64
    assert prime.temperature == 0.0 and prime.top_p is None
    assert prime.per_req is None and prime.prompt_base == 0 and prime.narrow is False
    assert by["prewarm"].seats == 1 and by["grow"].seats == 1
    assert by["growbs-sampling-bs3"].seats == MAX_BS
    assert by["greedy-bs2"].seats == 2 and by["vartopp-bs1"].seats == 1  # default seats = bs
    assert hasattr(by["greedy-bs2"], "seats")  # the ONE booking field; route/serial are gone
    assert "route" not in by["greedy-bs2"].__dataclass_fields__ and "serial" not in by["greedy-bs2"].__dataclass_fields__


# ---- 2: request specs -----------------------------------------------------------------------------------

def test_phase_specs():
    phases = rec.build_phases(MAX_BS, WINDOW, BLOCK, CHUNK)
    by = {p.name: p for p in phases}
    prime = by["prime"]
    specs = rec.phase_specs(prime, VOCAB)
    assert len(specs) == MAX_BS
    for i, s in enumerate(specs):
        assert len(s["ids"]) == WINDOW + 64  # FULL prompts, the same ids the follow-up phases use (the radix tree keeps them)
        assert s["ids"] == cw.prompt_ids(i, WINDOW + 64, VOCAB)
        assert s["sp"] == {"max_new_tokens": 1, "ignore_eos": True, "temperature": 0.0}
        assert s["rid"].startswith(rec.REC_PREFIX) and cw.is_warm_rid(s["rid"]) and not cw.is_narrow_rid(s["rid"])
    g = by["greedy-bs2"]
    gs = rec.phase_specs(g, VOCAB, seq=7)
    assert len(gs) == 2 and gs[0]["rid"] == f"{rec.REC_PREFIX}greedy-bs2-0-7"
    for s in gs:
        assert s["sp"]["max_new_tokens"] == g.max_new and s["sp"]["ignore_eos"] is True
        assert s["sp"]["temperature"] == 0.0 and "top_p" not in s["sp"]
        assert s["ids"] == cw.prompt_ids(gs.index(s), WINDOW + 64, VOCAB)
    ds = rec.phase_specs(by["default-bs2"], VOCAB)
    assert len(ds) == 2 and all("temperature" not in s["sp"] for s in ds)
    vs = rec.phase_specs(by["vartopp-bs1"], VOCAB)
    assert len(vs) == 1 and vs[0]["sp"]["top_p"] == 0.9 and vs[0]["sp"]["top_k"] == -1  # per_req wins
    assert rec.phase_specs(by["grow"], VOCAB)[0]["sp"] == {"max_new_tokens": 1, "ignore_eos": True, "temperature": 0.0}


# ---- 3: arming, and the steering rids ---------------------------------------------------------------------

def test_go_and_abort_arms():
    st = rec.status()
    assert st["state"] == "idle" and st["done"] is False and st["ok"] is False and st["fail_kind"] == ""
    assert st["phase"] == "" and st["pstate"] == "" and st["phase_idx"] == 0 and st["phases"] == 0 and st["nokey"] == []
    rec.note_request_in(rec.ABORT_PREFIX + "1")  # abort in idle: without effect
    assert rec.status()["state"] == "idle" and rec.ACTIVE[0] is False
    rec.note_request_in("x")
    assert rec.status()["state"] == "idle"
    rec.note_request_in(rec.GO_PREFIX + "1")
    st = rec.status()
    assert st["state"] == "armed" and st["go"] is True and rec.ACTIVE[0] is True
    rec.note_request_in(rec.GO_PREFIX + "2")  # arm only from idle
    assert rec.status()["state"] == "armed"
    rec.note_request_in(rec.ABORT_PREFIX + "1")  # abort in armed: a named BOOT FAIL at once
    st = rec.status()
    assert st["state"] == "failed" and st["ok"] is False and st["fail_kind"] == "abort"
    assert st["fail"] == "aborted by the boot" and rec.ACTIVE[0] is False


def test_waits_for_go_request_to_finish():
    hooks, sched = FakeHooks(), make_sched()
    go = rec.GO_PREFIX + "1"
    hooks.live.add(go)
    rec.note_request_in(go)
    assert rec.status()["state"] == "armed"
    rec.step(sched, hooks)  # the GO request is still live -> nothing happens
    assert rec.status()["state"] == "armed" and rec.status()["phases"] == 0
    hooks.finish([go])
    rec.step(sched, hooks)
    st = rec.status()
    assert st["state"] == "run" and st["phase_idx"] == 0
    assert st["phases"] == len(rec.build_phases(MAX_BS, WINDOW, BLOCK, CHUNK))


# ---- 4: happy path order ---------------------------------------------------------------------------------

def test_happy_path_order():
    hooks, sched = FakeHooks(), make_sched()
    _arm(hooks)
    batches = drive(sched, hooks)
    calls = hooks.calls
    phases = rec.build_phases(MAX_BS, WINDOW, BLOCK, CHUNK)
    by = {p.name: p for p in phases}
    # every phase: seat_ask(seats) + BOTH votes BEFORE the ONE inject_queue; feed result voted too
    # (the armed -> run and the phase-start transitions log nothing, so only the busy steps show up)
    compact = [b for b in batches if b]
    first = compact[0]
    assert first == [("seat_ask", 1), ("agree", True), ("agree", True), ("inject_queue", "prewarm", 1), ("agree", True)]
    # the phase END is voted (ONE agree per wait iteration), then seats back + the group vote on the dead keys (asked at EVERY phase end)
    assert compact[1] == [("agree", True), ("seat_exit",), ("agree", True)]
    for ph in phases:
        i_in = next(i for i, c in enumerate(calls) if c[0] == "inject_queue" and c[1] == ph.name)
        assert calls[i_in - 3] == ("seat_ask", ph.seats)
        assert calls[i_in - 2] == ("agree", True) and calls[i_in - 1] == ("agree", True)
        assert calls[i_in + 1] == ("agree", True)  # the feed vote
        assert calls[i_in + 2] == ("agree", True)  # the phase-end vote (the rids are gone)
        assert calls[i_in + 3] == ("seat_exit",)
    # ALL k requests of a phase in ONE inject_queue call, in ONE step: exactly one inject per phase, prime parallel too
    inj = [c for c in calls if c[0] == "inject_queue"]
    assert len(inj) == len(phases) and ("inject_queue", "prime", MAX_BS) in inj
    assert [c[2] for c in inj] == [ph.bs for ph in phases]
    assert sum(1 for c in calls if c[0] == "seat_ask") == len(phases)
    assert sum(1 for c in calls if c[0] == "seat_exit") == len(phases)
    st = rec.status()
    assert st["state"] == "done" and st["ok"] is True and st["fail"] == "" and st["pstate"] == ""
    assert st["phase"] == "" and st["phase_idx"] == len(phases) and st["phases"] == len(phases)
    assert rec.ACTIVE[0] is False


# ---- 5: the seat wait is event-driven, never blocking ------------------------------------------------------

def test_seats_wait_without_blocking():
    hooks, sched = FakeHooks(), make_sched()
    hooks.seat_script = [False] * 5  # the Hauptverteiler grants after five loop iterations
    _arm(hooks)
    batches = []
    for expected in range(8):  # armed + start + five Nein + the granting pass
        n0 = len(hooks.calls)
        rec.step(sched, hooks)
        batches.append(hooks.calls[n0:])
        hooks.finish()
        if expected == 4:
            st = rec.status()
            assert st["state"] == "run" and st["pstate"] == "seat" and st["phase"] == "prewarm"
    compact = [b for b in batches if b]  # the armed -> run and start transitions log nothing
    assert compact[0] == [("seat_ask", 1), ("agree", True), ("agree", False)]  # ONE ask + BOTH votes per loop iteration
    assert compact[:5] == [compact[0]] * 5  # five Nein -> five short passes, never a waiting loop inside step
    assert sum(1 for b in compact[:6] for c in b if c[0] == "seat_ask") == 6  # at most ONE ask per step
    flat = compact[5]
    assert ("inject_queue", "prewarm", 1) in flat  # the granting answer feeds in the SAME loop iteration
    assert flat.index(("seat_ask", 1)) < flat.index(("inject_queue", "prewarm", 1))
    assert rec.status()["pstate"] == "wait"


# ---- 6: the seat timeout is a voted transition --------------------------------------------------------------

def test_seat_wait_times_out_voted():
    hooks, sched = FakeHooks(), make_sched()
    hooks.seat_script = [False] * 80  # never granted
    hooks.now_step = 1000.0  # the clock jumps with every read
    _arm(hooks)
    steps = 0
    while steps < 80 and not rec.status()["done"]:
        rec.step(sched, hooks)  # no finish needed: the phase sits in the seat sub-state
        steps += 1
    st = rec.status()
    assert steps <= 65 and st["state"] == "failed" and st["ok"] is False and st["fail_kind"] == "timeout"
    assert "seats not granted" in st["fail"] and hooks.agree_calls >= 3
    assert rec.ACTIVE[0] is False
    # constant clock: the wall alone NEVER ends the wait between the voting steps
    rec.reset_for_tests()
    h2, sched2 = FakeHooks(), make_sched()
    h2.seat_script = [False] * 300
    h2.now_step = 0.0
    _arm(h2)
    for _ in range(200):
        rec.step(sched2, h2)
    st = rec.status()
    assert st["state"] == "run" and st["pstate"] == "seat" and st["fail"] == ""


# ---- 6b: the OTHER rank's timeout vote aborts, the local clock alone never does ------------------------------

def test_timeout_vote_from_another_rank_aborts_seat_wait():
    hooks, sched = FakeHooks(), make_sched()
    hooks.now_step = 0.0  # locally nothing ever expires
    hooks.seat_script = [False] * 80
    seen = {"it": None, "n": 0}

    def agree_fn(local_ok):
        # per loop iteration the seat pass asks BOTH votes; on the 64th step the timeout vote is the THIRD one --
        # only THAT one the other rank answers with False, everything else passes through
        it = rec._REC.iter
        if seen["it"] != it:
            seen["it"], seen["n"] = it, 0
        seen["n"] += 1
        if it % 64 == 0 and seen["n"] == 3:
            return False
        return local_ok

    hooks.agree_fn = agree_fn
    _arm(hooks)
    steps = 0
    while steps < 80 and not rec.status()["done"]:
        rec.step(sched, hooks)
        steps += 1
    st = rec.status()
    assert steps <= 65 and st["state"] == "failed" and st["fail_kind"] == "timeout"
    assert "seats not granted" in st["fail"]
    assert rec.ACTIVE[0] is False


def test_timeout_vote_from_another_rank_aborts_wait():
    hooks, sched = FakeHooks(), make_sched()
    hooks.now_step = 0.0  # locally nothing ever expires

    def agree_fn(local_ok):
        # in "wait" the ONLY agree is the timeout vote -- the other rank says no although the local clock is fine;
        # the seat-pass votes (state "seat") pass through so the phase reaches "wait" at all
        if rec._REC.pstate == "wait" and local_ok:
            return False
        return local_ok

    hooks.agree_fn = agree_fn
    _arm(hooks)
    steps = 0
    while steps < 80 and not rec.status()["done"]:
        rec.step(sched, hooks)  # no finish(): the rids stay live, the phase sits in "wait"
        steps += 1
    st = rec.status()
    assert steps <= 65 and st["state"] == "failed" and st["fail_kind"] == "timeout"
    assert st["fail"].startswith("phase ") and "timeout after" in st["fail"]
    assert rec.ACTIVE[0] is True and st["draining"] is True  # the phase's requests still live: the machine drains first (see test_drain_*)


# ---- 7: hard seat refusal and the two-vote seat pass --------------------------------------------------------

def test_seat_hard_refusal_and_vote():
    hooks, sched = FakeHooks(), make_sched()
    hooks.seat_hard = "wanted above the cap"
    _arm(hooks)
    assert drive(sched, hooks)
    st = rec.status()
    assert st["state"] == "failed" and st["fail_kind"] == "seats"
    assert "seats refused" in st["fail"] and "wanted above the cap" in st["fail"] and "prewarm" in st["fail"]
    # another rank says no on the HARD vote -> failed for the whole group
    rec.reset_for_tests()
    h2 = FakeHooks()
    h2.agree_value = False
    _arm(h2)
    assert drive(make_sched(), h2)
    st = rec.status()
    assert st["state"] == "failed" and st["fail_kind"] == "seats" and "not all ranks agree" in st["fail"]
    # per WAITING seat pass exactly BOTH votes are asked; the feed adds its own third vote
    rec.reset_for_tests()
    h3 = FakeHooks()
    h3.seat_script = [False]
    _arm(h3)
    batches = drive(make_sched(), h3, steps=8)
    compact = [b for b in batches if b]
    assert compact[0] == [("seat_ask", 1), ("agree", True), ("agree", False)]
    assert compact[1].count(("agree", True)) == 3 and ("inject_queue", "prewarm", 1) in compact[1]


# ---- 8: a throwing feed is voted and returns the seats ------------------------------------------------------

def test_feed_exception_is_voted():
    hooks, sched = FakeHooks(), make_sched()
    hooks.inject_error = "boom in the intake"
    _arm(hooks)
    assert drive(sched, hooks)
    st = rec.status()
    assert st["state"] == "failed" and st["fail_kind"] == "feed"
    assert "prewarm" in st["fail"] and "boom in the intake" in st["fail"]
    calls = hooks.calls
    i_in = next(i for i, c in enumerate(calls) if c[0] == "inject_queue")
    assert calls[i_in + 1] == ("agree", False)  # the FAILED feed goes through the vote
    assert calls[i_in + 2] == ("seat_exit",)  # seats back on the failure path
    before = len(calls)
    rec.step(sched, hooks)
    assert len(calls) == before and rec.status()["state"] == "failed"


# ---- 9: dead keys -------------------------------------------------------------------------------------------

def test_dead_key_fails_strict(monkeypatch):
    hooks, sched = FakeHooks(), make_sched()
    hooks.statuses = [{"tail": {"bs1/x": "dead"}, "dead_why": {"bs1/x": "no key"}}]
    _arm(hooks)
    assert drive(sched, hooks)
    st = rec.status()
    assert st["state"] == "failed" and st["fail_kind"] == "dead_key" and "dead key tail:bs1/x" in st["fail"]
    # STRICT=0: the FAIL line is still logged, the phases run on
    rec.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_STRICT", "0")
    h2, sched2 = FakeHooks(), make_sched()
    h2.statuses = [{"tail": {"bs1/x": "dead"}, "dead_why": {"bs1/x": "no key"}}]
    _arm(h2)
    assert drive(sched2, h2)
    st = rec.status()
    assert st["state"] == "done" and st["ok"] is True and st["fail"] == "" and st["fail_kind"] == ""


# ---- 9b: the dead-key DECISION is group-wide, the log lines stay local ------------------------------------------

def test_dead_key_decision_is_voted(monkeypatch):
    hooks, sched = FakeHooks(), make_sched()

    def agree_fn(local_ok):
        # the DEAD vote is the agree right after the seat_exit of a phase end; everything else passes through
        prev = hooks.calls[-2] if len(hooks.calls) >= 2 else None
        return prev is None or prev[0] != "seat_exit"

    hooks.agree_fn = agree_fn  # locally NO dead key; the other rank saw one -> its No ends the run
    _arm(hooks)
    assert drive(sched, hooks)
    st = rec.status()
    assert st["state"] == "failed" and st["fail_kind"] == "dead_key" and st["fail"] == "dead key on another rank"
    assert hooks.agree_calls == 5  # seat hard + ready + feed + the phase-end vote + the DEAD vote at this phase end
    # STRICT=0: the No is log-grade only, every phase still asks its ONE dead vote and the run goes on
    rec.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_STRICT", "0")
    h2, sched2 = FakeHooks(), make_sched()
    h2.agree_fn = lambda ok: True  # this half measures the COUNT, not the No
    phases = rec.build_phases(MAX_BS, WINDOW, BLOCK, CHUNK)
    _arm(h2)
    batches = drive(sched2, h2)
    ends = [b for b in batches if b and ("seat_exit",) in b]
    assert len(ends) == len(phases)  # ONE dead-key vote at EVERY phase end, on every pass
    assert all(b == [("agree", True), ("seat_exit",), ("agree", True)] for b in ends)
    st = rec.status()
    assert st["state"] == "done" and st["ok"] is True


# ---- 10: the NO-KEY finding ----------------------------------------------------------------------------------

def test_nokey_finding(caplog):
    hooks, sched = FakeHooks(), make_sched()
    # phase ends #1..#5 carry no tail, #6 is greedy-bs1 with a status that only knows bs2 -> NO-KEY for bs1
    hooks.statuses = [{}] * 5 + [{"tail": {"bs2/x": "armed"}}]
    _arm(hooks)
    with caplog.at_level(logging.ERROR, logger="flliper.srt.formhp_cxxrec"):
        assert drive(sched, hooks)
    lines = [r.getMessage() for r in caplog.records if "NO-KEY" in r.getMessage()]
    assert len(lines) == 1 and "phase=greedy-bs1" in lines[0] and "bs1 " in lines[0]
    assert rec.status()["nokey"] == [1]
    assert rec.status()["state"] == "done"  # the finding never changes the state -- the verdict names it
    # with a key of the batch size present: no finding
    rec.reset_for_tests()
    caplog.clear()
    h2 = FakeHooks()
    h2.statuses = [{"tail": {"bs1/x": "armed", "bs2/x": "armed", "bs3/x": "armed"}}]
    _arm(h2)
    assert drive(make_sched(), h2)
    assert rec.status()["nokey"] == []
    assert not [r for r in caplog.records if "NO-KEY" in r.getMessage()]


# ---- 11: catch-up appends phases ------------------------------------------------------------------------------

def test_catchup_adds_phases():
    hooks, sched = FakeHooks(), make_sched()
    hooks.catchup_statuses = [{"tail": {"bs2/track=True/interval=256": "warm"}}]  # once warm at the catch-up, then always clean
    _arm(hooks)
    assert drive(sched, hooks)
    names = [c[1] for c in hooks.calls if c[0] == "inject_queue"]
    assert any(n.startswith("catchup1-") for n in names)
    assert "catchup1-greedy-bs2" in names  # cw.catchup_phases ran for real
    assert rec.status()["state"] == "done" and rec.status()["ok"] is True
    assert rec.status()["phases"] > len(rec.build_phases(MAX_BS, WINDOW, BLOCK, CHUNK))  # the extra phases joined the list


# ---- 11b/11c: the catch-up follows the GROUP vector, not the local reading ------------------------------------------

def test_catchup_follows_another_rank():
    hooks, sched = FakeHooks(), make_sched()
    passes = {"n": 0}

    def flags_fn(flags):
        if len(flags) != 4 * MAX_BS:   # the seg gate's vote (MAX_BS flags) is not the catch-up vector
            return list(flags)
        passes["n"] += 1
        if passes["n"] == 1:
            # locally NOTHING is warm; the other rank still misses bs2's wide tail key: inverted slot 4 False -> group warm
            return [i != 4 for i in range(len(flags))]
        return list(flags)

    hooks.flags_fn = flags_fn
    _arm(hooks)
    assert drive(sched, hooks)
    names = [c[1] for c in hooks.calls if c[0] == "inject_queue"]
    assert "catchup1-greedy-bs2" in names and any(n.startswith("catchup1-") for n in names)
    st = rec.status()
    assert st["state"] == "done" and st["ok"] is True
    assert st["phases"] > len(rec.build_phases(MAX_BS, WINDOW, BLOCK, CHUNK))
    afs = [c for c in hooks.calls if c[0] == "agree_flags" and len(c[1]) == 4 * MAX_BS]   # the catch-up vector (the seg gate's all-True vote has MAX_BS flags)
    assert len(afs) == 2  # vote in EVERY catch-up pass: pass 1 warm (the other rank), pass 2 clean -> done
    assert len(afs[0][1]) == 4 * MAX_BS and all(afs[0][1])  # locally clean: the inverted vector enters all-True


def test_catchup_group_says_nothing_warm():
    hooks, sched = FakeHooks(), make_sched()
    hooks.catchup_statuses = [{"tail": {"bs2/track=True/interval=256": "warm"}}]  # locally bs2 is still warm
    hooks.flags_fn = lambda flags: [True] * len(flags)  # the group MIN says: everything armed
    _arm(hooks)
    assert drive(sched, hooks)
    names = [c[1] for c in hooks.calls if c[0] == "inject_queue"]
    assert not any(n.startswith("catchup") for n in names)  # the group decides, the local reading does not
    afs = [c for c in hooks.calls if c[0] == "agree_flags" and len(c[1]) == 4 * MAX_BS]   # the catch-up vector (the seg gate's all-True vote has MAX_BS flags)
    assert len(afs) == 1 and afs[0][1][4] is False  # bs2 wide-tail IS locally warm: inverted False in slot (bs2-1)*4+0
    st = rec.status()
    assert st["state"] == "done" and st["ok"] is True
    assert st["phases"] == len(rec.build_phases(MAX_BS, WINDOW, BLOCK, CHUNK))


# ---- 12: the streamer filter and the steering rids --------------------------------------------------------------

def test_drop_rec_outputs_passes_ctl_rids():
    phase = SimpleNamespace(rid=rec.REC_PREFIX + "greedy-bs1-0-1")
    go = SimpleNamespace(rid=rec.GO_PREFIX + "1")
    ab = SimpleNamespace(rid=rec.ABORT_PREFIX + "1")
    plain = SimpleNamespace(rid="user-1")
    assert rec.is_ctl_rid(go.rid) and rec.is_ctl_rid(ab.rid) and not rec.is_ctl_rid(phase.rid)
    assert rec.ACTIVE[0] is False
    mixed = [go, ab, phase, plain]
    assert rec.drop_rec_outputs(mixed) is mixed  # zero-work while no recording runs: the SAME list
    rec.ACTIVE[0] = True
    try:
        out = rec.drop_rec_outputs(mixed)
        assert out == [go, ab, plain] and out is not mixed  # the GO answer must reach the tokenizer manager
        plain_only = [go, plain]
        assert rec.drop_rec_outputs(plain_only) is plain_only
    finally:
        rec.ACTIVE[0] = False


# ---- 13: zero work once the run is over --------------------------------------------------------------------------

def test_zero_work_after_done():
    hooks, sched = FakeHooks(), make_sched()
    _arm(hooks)
    assert drive(sched, hooks)
    assert hooks.calls and rec.ACTIVE[0] is False
    before, agrees = len(hooks.calls), hooks.agree_calls
    rec.step(sched, hooks)
    rec.step(sched, hooks)
    assert len(hooks.calls) == before and hooks.agree_calls == agrees  # no hook call after done
    lst = [SimpleNamespace(rid=rec.REC_PREFIX + "x")]
    assert rec.drop_rec_outputs(lst) is lst


# ---- 14/15: the switch, evaluated once ----------------------------------------------------------------------------

def test_enabled_is_cached(monkeypatch):
    assert rec.enabled() is True
    monkeypatch.setenv("FLLIPER_FORMHP_CXXREC", "0")
    assert rec.enabled() is True  # cached at the first read: env moves nothing until the reset
    rec.reset_for_tests()
    assert rec.enabled() is False
    assert rec.ACTIVE[0] is False


def test_disabled_is_a_noop(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXREC", "0")
    rec.reset_for_tests()  # re-evaluate the cached switch after the env move
    hooks, sched = FakeHooks(), make_sched()
    rec.note_request_in(rec.GO_PREFIX + "1")
    assert rec.status()["state"] == "idle" and rec.ACTIVE[0] is False
    rec.step(sched, hooks)
    assert rec.status()["state"] == "idle" and hooks.calls == []


# ---- 16: SchedHooks.seat_ask against a fake Hauptverteiler book -------------------------------------------------------

def test_schedhooks_seat_ask(monkeypatch):
    pkg = pytest.importorskip("flliper.srt")  # seat_ask imports `from flliper.srt import formhp_seats` -- patch BOTH lookup paths
    hooks, sched = rec.SchedHooks(), SimpleNamespace()

    class Rt:
        def __init__(self):
            self.engaged = True
            self.zp = SimpleNamespace(cap_seats=8)
            self.granted = 0
            self.wants = []
            self.drains = 0

        def want(self, n):
            self.wants.append(n)
            if len(self.wants) >= 2:  # the MAP job lands between two loop iterations: granted rises on the SECOND ask
                self.granted = n

        def drain(self):
            self.drains += 1

    rt = Rt()
    fake = SimpleNamespace(runtime=lambda: rt)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_seats", fake)
    monkeypatch.setattr(pkg, "formhp_seats", fake, raising=False)
    assert hooks.seat_ask(sched, 4) is False  # first pass: not mapped yet -- no waiting inside the call
    assert hooks.seat_ask(sched, 4) is True  # second pass: drained -> granted 4
    assert rt._warm_sched is sched and rt.wants == [4, 4] and rt.drains == 4  # drain/want/drain, hold visible for the scheduler
    with pytest.raises(rec.Refused, match="above the cap"):
        hooks.seat_ask(sched, 9)
    assert rt.wants == [4, 4]  # the hard refusal happens BEFORE booking anything
    fake.runtime = lambda: None
    assert hooks.seat_ask(sched, 4) is True  # no seat runtime: nothing to book


# ---- 17: SchedHooks.inject_queue -- ONE call, real intake parts --------------------------------------------------------

def test_schedhooks_inject_queue_single_call():
    pytest.importorskip("flliper.srt.managers.io_struct")
    pytest.importorskip("flliper.srt.sampling.sampling_params")
    from flliper.srt.managers.io_struct import TokenizedGenerateReqInput

    by = {p.name: p for p in rec.build_phases(MAX_BS, WINDOW, BLOCK, CHUNK)}
    specs = rec.phase_specs(by["greedy-bs2"], VOCAB)
    assert len(specs) == 2
    recv_calls = []
    sched = SimpleNamespace()
    sched.process_input_requests = lambda recv_reqs: recv_calls.append(list(recv_reqs))
    sched.model_config = SimpleNamespace(vocab_size=VOCAB)  # tokenizer stays absent: normalize/verify handle None
    rec.SchedHooks().inject_queue(sched, specs)
    assert len(recv_calls) == 1  # ALL k requests in ONE process_input_requests, one loop iteration
    recv = recv_calls[0]
    assert len(recv) == 2 and all(isinstance(r, TokenizedGenerateReqInput) for r in recv)
    assert [r.rid for r in recv] == [s["rid"] for s in specs]
    for r in recv:
        assert len(r.input_ids) == WINDOW + 64
        assert r.sampling_params.is_normalized is True and r.sampling_params.max_new_tokens == by["greedy-bs2"].max_new


# ---- 13: a rank-local reading or an unexpected exception BEFORE a vote never skips the vote (review, hang class) -------------

def test_seat_ask_unexpected_exception_is_voted():
    hooks, sched = FakeHooks(), make_sched()
    hooks.seat_raise = RuntimeError("boom")
    _arm(hooks)
    assert drive(sched, hooks)
    st = rec.status()
    assert st["state"] == "failed" and st["fail_kind"] == "seats"
    assert "RuntimeError" in st["fail"] and "boom" in st["fail"]
    calls = hooks.calls
    i = next(i for i, c in enumerate(calls) if c[0] == "seat_ask")
    # BOTH votes ran after the failed ask, the first one (hard) with False: the other ranks do not hang in the all_reduce
    assert calls[i + 1] == ("agree", False) and calls[i + 2] == ("agree", False)


def test_dead_keys_read_failure_still_votes(monkeypatch):
    def boom(st):
        raise RuntimeError("status shape")

    monkeypatch.setattr(cw, "dead_keys", boom)
    hooks, sched = FakeHooks(), make_sched()
    _arm(hooks)
    batches = drive(sched, hooks)
    st = rec.status()
    assert st["state"] == "done" and st["ok"] is True  # the reading failed -> safe default (nothing dead), the run goes on
    ends = [b for b in batches if ("seat_exit",) in b]
    assert ends and all(b[b.index(("seat_exit",)) + 1] == ("agree", True) for b in ends)  # the dead vote ran at EVERY phase end


def test_catchup_read_failure_still_votes(monkeypatch):
    def boom(st):
        raise RuntimeError("status shape")

    monkeypatch.setattr(cw, "warm_keys", boom)
    hooks, sched = FakeHooks(), make_sched()
    _arm(hooks)
    assert drive(sched, hooks)
    afs = [c for c in hooks.calls if c[0] == "agree_flags" and len(c[1]) == 4 * MAX_BS]   # the catch-up vector (the seg gate's all-True vote has MAX_BS flags)
    assert len(afs) == 1 and len(afs[0][1]) == 4 * MAX_BS and all(afs[0][1])  # nothing warm on this rank: the inverted vector is all True
    st = rec.status()
    assert st["state"] == "done" and st["ok"] is True


def test_feed_specs_failure_is_voted(monkeypatch):
    hooks, sched = FakeHooks(), make_sched()
    _arm(hooks)

    def boom(ph, vocab, seq=0):
        raise RuntimeError("no specs")

    monkeypatch.setattr(rec, "phase_specs", boom)
    assert drive(sched, hooks)
    st = rec.status()
    assert st["state"] == "failed" and st["fail_kind"] == "feed"
    assert "RuntimeError" in st["fail"] and "no specs" in st["fail"]
    calls = hooks.calls
    assert not any(c[0] == "inject_queue" for c in calls)
    i = max(i for i, c in enumerate(calls) if c[0] == "agree")
    assert calls[i] == ("agree", False) and calls[i + 1] == ("seat_exit",)  # the FAILED feed goes through the vote, the seats go back


# ---- 14: a failure DRAINS the phase's requests on every rank before the filter ends (re-review B) -----------------------------

def _to_wait(hooks, sched):
    """Arm and step until the first phase sits in 'wait' with its requests live (no finish())."""
    _arm(hooks)
    for _ in range(20):
        rec.step(sched, hooks)
        if rec.status()["pstate"] == "wait":
            return
    raise AssertionError("never reached wait")


def test_wait_timeout_drains_before_the_filter_ends():
    hooks, sched = FakeHooks(), make_sched()
    hooks.agree_fn = lambda ok: False if (rec._REC.state == "run" and rec._REC.pstate == "wait" and ok) else ok  # another rank times the phase out
    _to_wait(hooks, sched)
    rids = sorted(hooks.live)
    mine = SimpleNamespace(rid=rids[0])
    for _ in range(80):
        if rec.status()["state"] == "failed":
            break
        rec.step(sched, hooks)
    st = rec.status()
    assert st["state"] == "failed" and st["fail_kind"] == "timeout" and st["draining"] is True and rec.ACTIVE[0] is True
    assert rec.drop_rec_outputs([mine]) == []  # the filter is STILL on: the aborted request's answer is not streamed
    rec.step(sched, hooks)  # first drain iteration: abort on this rank
    assert hooks.aborted == [tuple(rids)]
    assert rec.status()["draining"] is True and rec.ACTIVE[0] is True  # the requests still live
    for _ in range(3):
        rec.step(sched, hooks)
    assert hooks.aborted == [tuple(rids)]  # aborted ONCE, not per iteration
    hooks.finish()
    rec.step(sched, hooks)
    assert rec.status()["draining"] is False and rec.ACTIVE[0] is False
    lst = [mine]
    assert rec.drop_rec_outputs(lst) is lst  # zero work again once the drain is over


def test_abort_rid_during_wait_drains():
    hooks, sched = FakeHooks(), make_sched()
    _to_wait(hooks, sched)
    rids = sorted(hooks.live)
    rec.note_request_in(rec.ABORT_PREFIX + "1")
    st = rec.status()
    assert st["state"] == "failed" and st["fail_kind"] == "abort" and st["draining"] is True and rec.ACTIVE[0] is True
    rec.step(sched, hooks)
    assert hooks.aborted == [tuple(rids)]
    hooks.finish()
    rec.step(sched, hooks)
    assert rec.ACTIVE[0] is False and rec.status()["draining"] is False


def test_failure_without_live_requests_ends_at_once():
    hooks, sched = FakeHooks(), make_sched()
    hooks.seat_hard = "above the cap"
    _arm(hooks)
    assert drive(sched, hooks)
    st = rec.status()
    assert st["state"] == "failed" and st["draining"] is False and rec.ACTIVE[0] is False
    assert hooks.aborted == []


def test_drain_gives_up_at_the_cap(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    monkeypatch.setattr(rec, "DRAIN_MAX_ITERS", 3)
    hooks, sched = FakeHooks(), make_sched()
    hooks.agree_fn = lambda ok: False if (rec._REC.state == "run" and rec._REC.pstate == "wait" and ok) else ok
    _to_wait(hooks, sched)
    for _ in range(80):
        if rec.status()["state"] == "failed":
            break
        rec.step(sched, hooks)
    for _ in range(3):
        rec.step(sched, hooks)  # the rids never leave
    assert rec.status()["draining"] is False and rec.ACTIVE[0] is False
    assert any("drain gave up after 3 iterations" in m for m in caplog.messages)


def test_unexpected_step_error_drains():
    hooks, sched = FakeHooks(), make_sched()
    _to_wait(hooks, sched)
    rids = sorted(hooks.live)
    hooks.agree_raise = 1  # the group vote of the wait iteration itself fails: an unexpected failure inside the step
    rec.step(sched, hooks)
    st = rec.status()
    assert st["state"] == "failed" and st["fail_kind"] == "error" and "RuntimeError" in st["fail"]
    assert st["draining"] is True and rec.ACTIVE[0] is True
    rec.step(sched, hooks)
    assert hooks.aborted == [tuple(rids)]


def test_schedhooks_abort_rids_calls_the_scheduler_abort():
    abort_mod = pytest.importorskip("flliper.srt.managers.io_struct")
    seen = []

    def abort_request(recv):
        seen.append(recv.rid)
        if recv.rid == "formhp-cxxwarm-rec-x-1":
            raise RuntimeError("cannot abort this one")

    sched = SimpleNamespace(abort_request=abort_request)
    rec.SchedHooks().abort_rids(sched, ["formhp-cxxwarm-rec-x-0", "formhp-cxxwarm-rec-x-1", "formhp-cxxwarm-rec-x-2"])
    assert seen == ["formhp-cxxwarm-rec-x-0", "formhp-cxxwarm-rec-x-1", "formhp-cxxwarm-rec-x-2"]  # one failing rid does not stop the others
    assert isinstance(abort_mod.AbortReq(rid="r"), abort_mod.AbortReq)


# ---- 15: the boot's WAIT request is parked on a side list and released by the run's end (event, not a poll) ----------------------

class HeldSched:
    """The scheduler's queue entry as the recorder sees it: _add_request_to_queue is where a released request lands."""

    def __init__(self):
        self.queued = []

    def _add_request_to_queue(self, req):
        self.queued.append(req.rid)


def _wait_req(n=1):
    return SimpleNamespace(rid=rec.WAIT_PREFIX + str(n))


def test_wait_request_is_held_until_done_then_released_once():
    hooks, sched = FakeHooks(), make_sched()
    q = HeldSched()
    _arm(hooks)
    for _ in range(3):
        rec.step(sched, hooks)
    assert rec.status()["state"] == "run" and rec.ACTIVE[0] is True
    w = _wait_req()
    assert rec.hold_wait_req(q, w) is True  # parked
    assert q.queued == []
    # EVERY other request goes on at once, also while a WAIT is parked (main's condition: nothing else is held back)
    plain = SimpleNamespace(rid="chat-123")
    phase = SimpleNamespace(rid=rec.REC_PREFIX + "greedy-bs1-0-1")
    assert rec.hold_wait_req(q, plain) is False and rec.hold_wait_req(q, phase) is False
    assert len(rec._REC.held) == 1
    assert drive(sched, hooks) and rec.status()["state"] == "done"
    assert q.queued == [w.rid]  # released ONCE, at done
    assert rec.ACTIVE[0] is False and rec._REC.held == []


def test_wait_request_released_at_a_failure_without_live_requests():
    hooks, sched = FakeHooks(), make_sched()
    hooks.seat_hard = "above the cap"
    q = HeldSched()
    _arm(hooks)
    rec.step(sched, hooks)  # armed -> run
    assert rec.hold_wait_req(q, _wait_req()) is True
    assert drive(sched, hooks)
    assert rec.status()["state"] == "failed" and q.queued == [rec.WAIT_PREFIX + "1"]


def test_wait_request_released_only_after_the_drain():
    hooks, sched = FakeHooks(), make_sched()
    hooks.agree_fn = lambda ok: False if (rec._REC.state == "run" and rec._REC.pstate == "wait" and ok) else ok
    q = HeldSched()
    _to_wait(hooks, sched)
    assert rec.hold_wait_req(q, _wait_req()) is True
    for _ in range(80):
        if rec.status()["state"] == "failed":
            break
        rec.step(sched, hooks)
    assert rec.status()["draining"] is True and q.queued == []  # failed but still draining: the HTTP side must not start the fallback yet
    assert rec.hold_wait_req(q, _wait_req(2)) is True  # a WAIT arriving during the drain is parked too
    rec.step(sched, hooks)
    assert q.queued == []
    hooks.finish()
    rec.step(sched, hooks)
    assert rec.status()["draining"] is False and q.queued == [rec.WAIT_PREFIX + "1", rec.WAIT_PREFIX + "2"]


def test_wait_request_released_by_the_abort_steering_rid():
    hooks, sched = FakeHooks(), make_sched()
    q = HeldSched()
    _arm(hooks)
    rec.step(sched, hooks)
    assert rec.hold_wait_req(q, _wait_req()) is True
    rec.note_request_in(rec.ABORT_PREFIX + "1")  # no live phase request yet: ends at once
    assert rec.status()["fail_kind"] == "abort" and q.queued == [rec.WAIT_PREFIX + "1"]


def test_wait_request_not_held_outside_a_run():
    q = HeldSched()
    assert rec.hold_wait_req(q, _wait_req()) is False  # idle: it goes into the queue like any request (the HTTP side then sees "never armed")
    assert rec._REC.held == []


def test_release_failure_is_swallowed(caplog):
    caplog.set_level(logging.ERROR)

    class Boom:
        def _add_request_to_queue(self, req):
            raise RuntimeError("queue closed")

    hooks, sched = FakeHooks(), make_sched()
    _arm(hooks)
    rec.step(sched, hooks)
    assert rec.hold_wait_req(Boom(), _wait_req()) is True
    assert drive(sched, hooks) and rec.status()["state"] == "done"  # the run's end never raises
    assert any("release of the held WAIT request" in m and "queue closed" in m for m in caplog.messages)


def test_drop_rec_outputs_passes_the_wait_rid():
    rec.ACTIVE[0] = True
    w = SimpleNamespace(rid=rec.WAIT_PREFIX + "7")
    phase = SimpleNamespace(rid=rec.REC_PREFIX + "greedy-bs1-0-1")
    assert rec.drop_rec_outputs([w, phase]) == [w]  # the WAIT answer must reach the tokenizer manager (it IS the HTTP response)


def test_drain_end_is_a_group_decision_and_releases_in_the_same_iteration():
    """Two ranks, two different readings of 'no recording request lives any more': this rank sees the end at once, the other one three
    iterations later. The drain end (filter off, parked WAIT into the queue) is the group's MIN, so it happens in ONE iteration on both."""
    hooks, sched = FakeHooks(), make_sched()
    q = HeldSched()
    asks = []

    def agree_fn(ok):
        if rec._REC.state == "run" and rec._REC.pstate == "wait":
            return False  # another rank times the phase out: the machine fails and starts to drain
        if rec._REC.state == "failed" and rec._REC.draining:
            asks.append(rec._REC.drain_iter)
            other_rank_gone = rec._REC.drain_iter >= 4  # the other rank still sees a live rid before its 4th drain iteration
            return bool(ok) and other_rank_gone
        return ok

    hooks.agree_fn = agree_fn
    _to_wait(hooks, sched)
    assert rec.hold_wait_req(q, _wait_req()) is True
    for _ in range(80):
        if rec.status()["state"] == "failed":
            break
        rec.step(sched, hooks)
    hooks.finish()  # THIS rank's live list is empty from now on
    ends = []
    for i in range(1, 7):
        rec.step(sched, hooks)
        ends.append((i, rec.status()["draining"], list(q.queued)))
        if not rec.status()["draining"]:
            break
    assert ends[0][1] is True and ends[0][2] == []  # iteration 1: this rank is gone, the group is not -> nothing is released
    assert ends[1][1] is True and ends[2][1] is True and ends[2][2] == []  # still waiting for the other rank
    assert ends[-1][0] == 4 and ends[-1][1] is False and ends[-1][2] == [rec.WAIT_PREFIX + "1"]  # the group's iteration: filter off AND release
    assert rec.ACTIVE[0] is False
    assert asks == [1, 2, 3, 4]  # ONE vote per drain iteration, on every iteration


def test_drain_votes_in_every_iteration_also_while_locally_not_gone():
    """This rank still sees a live recording request for two iterations: it must STILL take part in the vote of those iterations (the other
    ranks vote, a rank that skips the vote leaves them in the all_reduce)."""
    hooks, sched = FakeHooks(), make_sched()
    q = HeldSched()
    asks = []

    def agree_fn(ok):
        if rec._REC.state == "run" and rec._REC.pstate == "wait":
            return False  # the phase times out on another rank: the machine fails and drains
        if rec._REC.state == "failed" and rec._REC.draining:
            asks.append((rec._REC.drain_iter, bool(ok)))
        return ok

    hooks.agree_fn = agree_fn
    _to_wait(hooks, sched)
    assert rec.hold_wait_req(q, _wait_req()) is True
    for _ in range(80):
        if rec.status()["state"] == "failed":
            break
        rec.step(sched, hooks)
    rec.step(sched, hooks)  # drain iteration 1: abort, the rids are still live here
    rec.step(sched, hooks)  # iteration 2: still live
    assert q.queued == [] and rec.status()["draining"] is True
    hooks.finish()
    rec.step(sched, hooks)  # iteration 3: gone here
    assert asks == [(1, False), (2, False), (3, True)]  # a vote in EVERY iteration, with the local reading as the flag
    assert rec.status()["draining"] is False and q.queued == [rec.WAIT_PREFIX + "1"]


# ---- 16: the phase END in "wait" is a group decision (ONE vote per iteration), a failed reading votes "not gone" ---------------------

def test_phase_end_is_a_group_decision():
    hooks, sched = FakeHooks(), make_sched()
    asks = []
    other_gone_from = {"iter": None}

    def agree_fn(ok):
        if rec._REC.state == "run" and rec._REC.pstate == "wait":
            asks.append((rec._REC.iter, bool(ok)))
            return bool(ok) and other_gone_from["iter"] is not None and rec._REC.iter >= other_gone_from["iter"]
        return ok

    hooks.agree_fn = agree_fn
    _to_wait(hooks, sched)
    base = rec._REC.iter
    other_gone_from["iter"] = base + 4  # the other rank sees the end four iterations after the wait began
    rec.step(sched, hooks)
    rec.step(sched, hooks)  # this rank still sees live rids: it STILL votes, with False
    assert asks[:2] == [(base + 1, False), (base + 2, False)]
    hooks.finish()  # this rank sees the end from now on
    rec.step(sched, hooks)  # iteration base+3: gone here, not on the other rank -> the phase goes on
    assert asks[2] == (base + 3, True) and rec.status()["pstate"] == "wait" and ("seat_exit",) not in hooks.calls
    rec.step(sched, hooks)  # iteration base+4: the group's iteration -> the phase ends, seats back
    assert asks[3] == (base + 4, True) and ("seat_exit",) in hooks.calls
    # exactly ONE phase-end vote per wait iteration; the fifth entry is the dead-key vote of the same iteration (asked inside _finish_phase)
    assert [a[0] for a in asks] == [base + 1, base + 2, base + 3, base + 4, base + 4]


def test_failed_live_reading_votes_not_gone_and_does_not_fail(caplog):
    caplog.set_level(logging.WARNING)
    hooks, sched = FakeHooks(), make_sched()
    _to_wait(hooks, sched)
    hooks.finish()
    hooks.live_raise = 1  # this rank cannot read its live lists in this iteration
    n0 = len(hooks.calls)
    rec.step(sched, hooks)
    assert ("agree", False) in hooks.calls[n0:]  # it still votes, "not gone"
    assert rec.status()["state"] == "run" and rec.status()["pstate"] == "wait"  # no failure, no phase end
    assert any("live-list reading in phase" in m for m in caplog.messages)
    rec.step(sched, hooks)  # the next iteration reads fine -> the phase ends
    assert ("seat_exit",) in hooks.calls


# ---- 17: a failed clock / a failed late step never skips a vote (hint on 8e4a413b3e) ------------------------------------------------

def test_phase_end_clock_failure_does_not_skip_the_dead_vote(caplog):
    caplog.set_level(logging.WARNING)
    hooks, sched = FakeHooks(), make_sched()
    _to_wait(hooks, sched)
    hooks.finish()
    hooks.now_raise = 1  # the wall-time log line of _finish_phase reads the clock and fails
    n0 = len(hooks.calls)
    rec.step(sched, hooks)
    got = hooks.calls[n0:]
    assert got == [("agree", True), ("seat_exit",), ("agree", True)]  # the phase-end vote, the seats back, the DEAD vote: none skipped
    assert rec.status()["state"] == "run" and rec.status()["phase_idx"] == 1
    assert any("wall-time line failed" in m for m in caplog.messages)


def test_timeout_clock_failure_votes_not_expired():
    hooks, sched = FakeHooks(), make_sched()
    hooks.seat_script = [False] * 200
    hooks.now_raise_at_vote = True
    _arm(hooks)
    for _ in range(70):
        rec.step(sched, hooks)
    asks = [c for c in hooks.calls if c[0] == "agree"]
    assert len(asks) == 2 * (len([c for c in hooks.calls if c[0] == "seat_ask"])) + 1  # two votes per seat pass + the timeout vote of iteration 64
    assert rec.status()["state"] == "run" and rec.status()["pstate"] == "seat"  # "not expired", no failure, the machine just keeps waiting


def test_catchup_error_after_the_vector_vote_ends_failed_without_a_following_vote(monkeypatch):
    def boom(base, warm, attempt):
        raise RuntimeError("catchup_phases failed")

    monkeypatch.setattr(cw, "catchup_phases", boom)
    hooks, sched = FakeHooks(), make_sched()
    hooks.flags_fn = lambda flags: [i != 4 for i in range(len(flags))] if len(flags) == 4 * MAX_BS else list(flags)  # the group says: bs2 wide tail key still warm
    _arm(hooks)
    assert drive(sched, hooks)
    st = rec.status()
    assert st["state"] == "failed" and st["fail_kind"] == "error" and "catchup_phases failed" in st["fail"]
    assert len([c for c in hooks.calls if c[0] == "agree_flags" and len(c[1]) == 4 * MAX_BS]) == 1  # the vector vote ran BEFORE the failing call
    assert rec.ACTIVE[0] is False and st["draining"] is False

