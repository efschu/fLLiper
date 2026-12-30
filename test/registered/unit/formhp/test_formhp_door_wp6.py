"""WP6: Form B spin-door protocol -- constants, layout, header generation, exhaustive model.

Design: nf-formb-design-1025.md 3.1 / 4.4 / R6. CPU-only, stdlib + pytest. The exhaustive exploration
covers every interleaving of <= 3 rounds x 2 layers for the clean protocol in 20 configurations
(deadlines on P / C, external watchdog, mirror+release / mirror-only / release-only) and then checks
that every mutant of MUTANTS is caught by at least one configuration, so a green run says the checker
can fail.
"""

import itertools
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

from flliper.srt.layers.moe import formhp_door as D
from flliper.srt.layers.moe import formhp_door_model as M
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-a-test-cpu")

ROUNDS, LAYERS = 3, 2


def _configs():
    out = {}
    for dp, dc, ext in itertools.product([0, 1], [0, 1], [0, 1]):
        for mir, rel in [(1, 1), (1, 0), (0, 1)]:
            if ext and not mir:
                continue  # an external abort can only travel through the mirrors (model rejects it)
            out[(dp, dc, ext, mir, rel)] = dict(
                deadline_p=bool(dp), deadline_c=bool(dc), ext_abort=bool(ext), use_mirrors=bool(mir), use_release=bool(rel)
            )
    return out


CONFIGS = _configs()


# ------------------------------------------------------------------ constants / words / layout
def test_constants_are_unique_and_consistent():
    names = [n for n, _, _ in D.DOOR_CONSTANTS]
    assert len(names) == len(set(names))
    assert D.RELEASE_WORD == (1 << 64) - 1
    assert D.OFF_REQ != D.OFF_DONE and D.OFF_REQ // D.LINE_BYTES != D.OFF_DONE // D.LINE_BYTES
    assert D.OFF_DIAG + D.DIAG_WORDS * D.WORD_BYTES <= D.CTRL_BYTES
    assert D.PROBE_MASK & (D.PROBE_MASK + 1) == 0  # 2^k - 1


def test_door_seq_is_absolute_and_invertible():
    seqs = [D.door_seq(r, l, 48) for r in range(3) for l in range(48)]
    assert seqs == list(range(1, 3 * 48 + 1))
    assert all(D.split_seq(D.door_seq(r, l, 48), 48) == (r, l) for r in (0, 1, 7) for l in (0, 5, 47))
    with pytest.raises(ValueError):
        D.door_seq(0, 48, 48)
    with pytest.raises(ValueError):
        D.split_seq(0)


def test_abort_word_roundtrip_and_nonzero():
    for reason in range(1, 7):
        w = D.abort_word(reason, 3, 12345)
        assert w != 0 and w != D.RELEASE_WORD
        assert D.decode_abort_word(w) == (reason, 3, 12345)
    assert D.abort_word(1, 0, 0) != 0


def test_layout_default_and_variants_have_no_overlap():
    for rows, hidden, topk, nslot in [(8, 2560, 10, 1), (4, 2560, 10, 1), (2048, 2560, 10, 2), (1, 64, 2, 3)]:
        lay = D.MailboxLayout(rows, hidden, topk, nslot)
        D.check_layout(lay)
        assert lay.total_bytes % D.LINE_BYTES == 0
    lay = D.MailboxLayout()
    assert lay.total_bytes == D.CTRL_BYTES + lay.req_slot_bytes + lay.resp_slot_bytes


def test_bytes_mailbox_roundtrip_and_alignment():
    mb = D.BytesMailbox()
    mb.publish_request(5, 4, b"\x01\x02\x03")
    assert mb.load_u64(D.OFF_REQ) == 5
    assert mb.read_request(5) == (4, 5)
    mb.publish_response(5, 4)
    assert mb.load_u64(D.OFF_DONE) == 5 and mb.read_response(5) == (4, 5)
    with pytest.raises(ValueError):
        mb.load_u64(3)
    with pytest.raises(OverflowError):
        mb.publish_request(6, D.C["FORMHP_DOOR_MAX_ROWS"] + 1)
    mb.beat()
    mb.beat()
    assert mb.load_u64(D.OFF_BEAT) == 2


# ------------------------------------------------------------------ spin_wait reference loop
class FakeClock:
    def __init__(self, step=10):
        self.t, self.step = 0, step

    def __call__(self):
        self.t += self.step
        return self.t


def test_spin_wait_ok_release_timeout_abort_and_fresh_reread():
    # satisfied immediately
    assert D.spin_wait(lambda: 7, 7, lambda: 0, 100) == (D.WAIT_OK, 7)
    # a skipped value still satisfies >=
    assert D.spin_wait(lambda: 9, 7, lambda: 0, 100) == (D.WAIT_OK, 9)
    # RELEASE_WORD passes the compare and is reported as ABORTED
    assert D.spin_wait(lambda: D.RELEASE_WORD, 7, lambda: 0, 100) == (D.WAIT_ABORTED, D.RELEASE_WORD)
    # timeout when nothing arrives
    code, _ = D.spin_wait(lambda: 0, 7, lambda: 0, 100, clock_ns=FakeClock())
    assert code == D.WAIT_TIMEOUT
    # the word arrives exactly at the deadline read: the fresh re-read must see it (OK, not TIMEOUT)
    seq = iter([0] * 11 + [7])
    code, v = D.spin_wait(lambda: next(seq), 7, lambda: 0, 100, clock_ns=FakeClock())
    assert (code, v) == (D.WAIT_OK, 7)
    # abort mirror probed only every probe_mask+1 failed reads
    probes = []
    state = {"n": 0}

    def load_abort():
        probes.append(state["n"])
        return 1 if len(probes) == 2 else 0

    def load_word():
        state["n"] += 1
        return 0

    code, _ = D.spin_wait(load_word, 7, load_abort, None, probe_mask=3)
    assert code == D.WAIT_ABORTED and probes == [4, 8]
    # idle wait (deadline None) never times out: stop it through the mirror
    n = {"i": 0}

    def ab():
        n["i"] += 1
        return 1 if n["i"] > 5 else 0

    assert D.spin_wait(lambda: 0, 1, ab, None, probe_mask=0)[0] == D.WAIT_ABORTED


# ------------------------------------------------------------------ generated header == source of truth
def test_header_is_in_sync_with_constants():
    path = D.header_path()
    assert os.path.exists(path), "run: python -m flliper.srt.layers.moe.formhp_door --emit-header"
    assert open(path).read() == D.emit_header()
    assert D.main(["--check"]) == 0


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc needed for the header cross-check")
def test_header_functions_match_python():
    """Compile the generated header and compare its inline functions with the Python ones."""
    lay_cases = [(8, 2560, 10, 1), (4, 2560, 10, 2), (1, 64, 2, 3), (2048, 2560, 10, 2)]
    src = ['#include <stdio.h>', f'#include "{os.path.basename(D.header_path())}"', "int main(void){"]
    for rows, hidden, topk, nslot in lay_cases:
        for seq in (1, 2, 7, 97):
            src.append(
                f'printf("%llu %llu %llu %llu %llu %llu\\n",'
                f"(unsigned long long)formhp_req_slot_off({seq},{rows},{hidden},{topk},{nslot}),"
                f"(unsigned long long)formhp_resp_slot_off({seq},{rows},{hidden},{topk},{nslot}),"
                f"(unsigned long long)formhp_door_total_bytes({rows},{hidden},{topk},{nslot}),"
                f"(unsigned long long)formhp_req_trailer_off({rows},{hidden},{topk}),"
                f"(unsigned long long)formhp_resp_trailer_off({rows},{hidden}),"
                f"(unsigned long long)formhp_door_seq({seq},3,48));"
            )
    src.append('printf("%llu %llu %llu %llu\\n",(unsigned long long)formhp_abort_word(4,9,123456),'
               "(unsigned long long)formhp_abort_reason(formhp_abort_word(4,9,123456)),"
               "(unsigned long long)formhp_abort_who(formhp_abort_word(4,9,123456)),"
               "(unsigned long long)formhp_abort_seq(formhp_abort_word(4,9,123456)));")
    src.append('printf("%d %d %d\\n", formhp_wait_satisfied(5,5), formhp_wait_satisfied(4,5), formhp_wait_satisfied(FORMHP_DOOR_RELEASE_WORD,5));')
    src.append("return 0;}")
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(D.header_path(), tmp)
        c = os.path.join(tmp, "t.c")
        open(c, "w").write("\n".join(src))
        subprocess.check_call(["gcc", "-Wall", "-Werror", "-o", os.path.join(tmp, "t"), c], cwd=tmp)
        out = subprocess.check_output([os.path.join(tmp, "t")], text=True).strip().splitlines()
    expect = []
    for rows, hidden, topk, nslot in lay_cases:
        lay = D.MailboxLayout(rows, hidden, topk, nslot)
        for seq in (1, 2, 7, 97):
            expect.append(
                f"{lay.req_slot_off(seq)} {lay.resp_slot_off(seq)} {lay.total_bytes} {lay.req_trailer_off} "
                f"{lay.resp_trailer_off} {D.door_seq(seq, 3, 48)}"
            )
    w = D.abort_word(4, 9, 123456)
    expect.append(f"{w} 4 9 123456")
    expect.append("1 0 1")
    assert out == expect


# ------------------------------------------------------------------ exhaustive model
@pytest.mark.parametrize("key", sorted(CONFIGS))
def test_clean_protocol_every_interleaving(key):
    r = M.explore(M.Config(rounds=ROUNDS, layers=LAYERS, **CONFIGS[key]))
    assert r.ok, r.violations[:2]
    assert r.terminals >= 1
    dp, dc, ext, mir, rel = key
    if not (dp or dc or ext):
        # no abort source: every interleaving completes every round, nothing else is reachable
        assert r.outcomes == {("OK", "OK", "none")}
        assert r.states < 1000


def test_abort_sources_are_actually_reached():
    """The explorer must reach the abort paths it claims to cover (guards against a vacuous model)."""
    r = M.explore(M.Config(rounds=ROUNDS, layers=LAYERS, deadline_p=True, deadline_c=True, ext_abort=True))
    reasons = {o[2] for o in r.outcomes}
    assert {"none", "deadline_done", "deadline_req", "peer_gone"} <= reasons or {"deadline_done", "deadline_req", "peer_gone"} <= reasons
    assert ("ABORTED", "ABORTED", "deadline_done") in r.outcomes
    assert ("ABORTED", "OK", "deadline_done") in r.outcomes  # C had already finished its last seq
    assert r.states > 10000


def test_two_rounds_two_layers_and_one_by_one():
    for rounds, layers in [(1, 1), (1, 2), (2, 1), (2, 2)]:
        r = M.explore(M.Config(rounds=rounds, layers=layers, deadline_p=True, deadline_c=True, ext_abort=True))
        assert r.ok, (rounds, layers, r.violations[:2])


def test_cpu_descheduled_scenario():
    """C (the CPU poller) gets no CPU while P times out; later it resumes and must neither publish a
    DONE anybody consumes nor hang. Scripted schedule of the model."""
    cfg = M.Config(rounds=1, layers=2, deadline_p=True)
    st, viol = M.replay(
        cfg,
        [("P", "P:S1"), ("P", "P:S2"), ("P", "P:wait:fail"), ("P", "P:wait:timeout")]
        + [("P", "P:abort:claim"), ("P", "P:abort:mirror_other"), ("P", "P:abort:mirror_self"),
           ("P", "P:abort:release"), ("P", "P:abort:dfields"), ("P", "P:abort:dready")],
    )
    assert st.p_pc == "ABORTED" and not viol
    assert D.decode_abort_word(st.claim)[0] == D.ABORT_DEADLINE_DONE
    assert st.mirC != 0 and st.req == D.RELEASE_WORD and st.done == 0  # nobody published DONE
    # C wakes up late: it is released and leaves without touching DONE
    model = M.DoorModel(cfg)
    steps = 0
    while st.c_pc not in ("OK", "ABORTED"):
        trs = [t for t in model.transitions(st) if t[0] == "C"]
        assert trs, "C is stuck"
        st = trs[0][2]
        steps += 1
        assert steps < 10
    assert st.c_pc == "ABORTED" and st.done == 0 and st.resppl == 0
    assert model.is_terminal(st) and not model.final_violations(st)


def test_late_done_after_abort_is_not_consumed():
    """P times out, aborts; C (slow, not stuck) still stores DONE afterwards. P is gone, nothing reads it."""
    cfg = M.Config(rounds=1, layers=1, deadline_p=True)
    st, _ = M.replay(
        cfg,
        [("P", "P:S1"), ("P", "P:S2"), ("C", "C:wait:ok"), ("C", "C:read"), ("C", "C:precheck:ok"),
         ("P", "P:wait:fail"), ("P", "P:wait:timeout")],
    )
    model = M.DoorModel(cfg)
    while st.p_pc == "ABORTING":
        st = next(t for t in model.transitions(st) if t[0] == "P")[2]
    while st.c_pc not in ("OK", "ABORTED"):
        st = next(t for t in model.transitions(st) if t[0] == "C")[2]
    assert st.p_pc == "ABORTED" and st.c_pc == "OK" and st.done == 1
    assert model.is_terminal(st) and not model.final_violations(st)


@pytest.mark.parametrize("mutant", sorted(M.MUTANTS))
def test_every_mutant_is_caught(mutant):
    caught = []
    for key, kw in CONFIGS.items() if mutant != "ext_writes_release" else []:
        r = M.explore(M.Config(rounds=ROUNDS, layers=LAYERS, mutant=mutant, **kw), stop_at_first=True)
        if not r.ok:
            caught.append(key)
    if mutant == "ext_writes_release":
        # release-only protocol + a watchdog that writes the wait words: two writers, the later normal
        # store overwrites the release and C waits forever. The clean model forbids this config.
        r = M.explore(
            M.Config(rounds=ROUNDS, layers=LAYERS, ext_abort=True, use_mirrors=False, use_release=True,
                     deadline_p=True, mutant=mutant),
            stop_at_first=True,
        )
        assert not r.ok and r.violations[0][0].startswith("deadlock")
        with pytest.raises(ValueError):
            M.explore(M.Config(rounds=1, layers=1, ext_abort=True, use_mirrors=False))
        return
    assert caught, f"mutant {mutant} ({M.MUTANTS[mutant]}) survived every configuration"


def test_mutant_failure_kinds():
    """Each mutant is caught for the RIGHT reason (not by an unrelated artefact)."""
    expect = {
        "flag_before_payload": "stale_read_C",
        "done_before_payload": "stale_read_P",
        "round_local_seq": "stale_read",
        "no_fresh_reread": "false_abort_stale_verdict",
        "eq_wait": "deadlock",
        "abort_silent": "deadlock",
        "abort_mirror_only_self": "deadlock",
        "diag_ready_early": "diag_ready_before_fields",
        "mirror_non_sticky": "mirror_cleared",
    }
    for mutant, prefix in expect.items():
        kinds = set()
        for kw in CONFIGS.values():
            r = M.explore(M.Config(rounds=ROUNDS, layers=LAYERS, mutant=mutant, **kw), stop_at_first=True)
            kinds |= {v[0].split("(")[0] for v in r.violations[:1]}
        assert any(k.startswith(prefix) for k in kinds), (mutant, kinds)


def test_violation_carries_a_replayable_schedule():
    r = M.explore(M.Config(rounds=1, layers=1, mutant="flag_before_payload"), stop_at_first=True)
    msg, trace = r.violations[0]
    assert msg.startswith("stale_read_C") and trace
    # the trace is a schedule: feeding it to replay() reproduces the violation
    _, seen = M.replay(M.Config(rounds=1, layers=1, mutant="flag_before_payload"), [(t.split(":")[0], t) for t in trace])
    assert any(v.startswith("stale_read_C") for v in seen)


def test_header_is_not_hand_edited_marker():
    assert open(D.header_path()).read().startswith("/* GENERATED by")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
