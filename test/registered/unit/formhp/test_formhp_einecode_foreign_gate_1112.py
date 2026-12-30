# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode-rangstart-e (12.11.2026, Linie A stage e): the pre-launch gate and the rc-78 rule of a foreign rank live in the server.

``entrypoints/foreign_rank_gate.py`` takes over what ``v100_init.sh`` did for the peers it started: preflight (a static fault, rc 78 semantics), the card must be EMPTY (v100_init's
60 s / 5 s step / 64 MiB rule, boot time only), the prebuilt sm70 library check in the rank's own environment (a miss is a WARNING + JIT fallback env, the rule of aecf487ad9), and
the meaning of an exit code (78 = static). Pinned:

(1) classify_exit
(2) preflight: missing python / entry / wrapper = ForeignRankStaticFault with exit_code 78
(3) card_empty_wait: free at once, frees up after a step, still busy = ForeignRankRetry, card missing = static, no bdf = skipped named; limits from the environment
(4) graphlib_gate: ok keeps the spec; rc != 0 -> PREBUILT_ONLY=0 on the env + WARN (never a refusal); no dir configured, check off = named lines; the check runs
    ``wrapper python -I entry --graphlib check`` in the rank's own env
(5) run_gate order + the gate switch; the engine runs the gate inside the launch closure, after the card binding, before the payload; the died-error carries the rc-78 note
Mutants: a missing entry not a static fault; the check failure refusing; the empty wait never timing out.
"""
from __future__ import annotations

import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from flliper.srt.entrypoints import foreign_rank as fr  # noqa: E402
from flliper.srt.entrypoints import foreign_rank_cards as fc  # noqa: E402
from flliper.srt.entrypoints import foreign_rank_gate as g  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
ENGINE = os.path.join(ROOT, "python", "flliper", "srt", "entrypoints", "engine.py")


def _files(tmp_path):
    py = tmp_path / "python"
    py.write_text("")
    en = tmp_path / "entry.py"
    en.write_text("")
    wr = tmp_path / "wrap.sh"
    wr.write_text("#!/bin/sh\n")
    wr.chmod(0o755)
    return str(py), str(en), str(wr)


def _spec(tmp_path, **kw):
    p, e, w = _files(tmp_path)
    base = dict(tp_rank=3, python=p, entry=e, wrapper=w, bdf="0000:14:00.0")
    base.update(kw)
    return fr.ForeignRankSpec(**base)


def _card(used, bdf="0000:14:00.0"):
    return fc.CardInfo(index=1, uuid="GPU-x", bdf=bdf, total_mib=16384, used_mib=used, name="V100")


# ---------------------------------------------------------------------------------------------------------------- (1)
@pytest.mark.parametrize("code,kind", [(None, "running"), (0, "clean"), (78, "static"), (1, "error"), (3, "error"), (-9, "signal"), (-11, "signal")])
def test_classify_exit(code, kind):
    assert g.classify_exit(code) == kind


# ---------------------------------------------------------------------------------------------------------------- (2)
def test_preflight_ok(tmp_path):
    g.preflight(_spec(tmp_path))
    g.preflight(_spec(tmp_path, wrapper=""))


@pytest.mark.parametrize("field,needle", [("python", "python"), ("entry", "entry"), ("wrapper", "wrapper")])
def test_preflight_missing_is_a_static_fault_with_exit_code_78(tmp_path, field, needle):
    s = _spec(tmp_path, **{field: str(tmp_path / "nope")})
    with pytest.raises(g.ForeignRankStaticFault, match=needle) as ei:
        g.preflight(s)
    assert ei.value.exit_code == 78 and isinstance(ei.value, fr.ForeignRankError)


# ---------------------------------------------------------------------------------------------------------------- (3)
def test_card_empty_at_once(tmp_path):
    assert g.card_empty_wait(_spec(tmp_path), environ={}, cards_fn=lambda w: [_card(12)]) == 12


def test_card_frees_up_after_a_step(tmp_path):
    seq = iter([[_card(900)], [_card(900)], [_card(3)]])
    slept = []
    used = g.card_empty_wait(_spec(tmp_path), environ={}, cards_fn=lambda w: next(seq), sleep=slept.append, monotonic=lambda: 0.0)
    assert used == 3 and slept == [5.0, 5.0], "v100_init's step"


def test_card_still_busy_after_the_wait_is_a_retry_not_a_static_fault(tmp_path):
    t = [0.0]

    def mono():
        return t[0]

    def sleep(s):
        t[0] += s

    with pytest.raises(g.ForeignRankRetry, match="still holds 900 MiB") as ei:
        g.card_empty_wait(_spec(tmp_path), environ={}, cards_fn=lambda w: [_card(900)], sleep=sleep, monotonic=mono)
    assert not isinstance(ei.value, g.ForeignRankStaticFault), "a busy card is cured by a restart, a missing one is not"
    assert t[0] >= 60


def test_card_limits_come_from_the_environment(tmp_path):
    env = {g.ENV_EMPTY_MIB: "1000", g.ENV_EMPTY_WAIT_S: "0", g.ENV_EMPTY_STEP_S: "1"}
    assert g.card_empty_wait(_spec(tmp_path), environ=env, cards_fn=lambda w: [_card(900)]) == 900
    with pytest.raises(g.ForeignRankRetry):
        g.card_empty_wait(_spec(tmp_path), environ={**env, g.ENV_EMPTY_MIB: "100"}, cards_fn=lambda w: [_card(900)], sleep=lambda s: None)


def test_card_missing_is_static_and_no_bdf_is_skipped_named(tmp_path, caplog):
    with pytest.raises(g.ForeignRankStaticFault, match="no card with bdf"):
        g.card_empty_wait(_spec(tmp_path), environ={}, cards_fn=lambda w: [_card(0, bdf="0000:99:00.0")])
    with caplog.at_level("WARNING"):
        assert g.card_empty_wait(_spec(tmp_path, bdf=""), environ={}, cards_fn=lambda w: pytest.fail("no query without a bdf")) == 0
    assert "no bdf" in caplog.text


# ---------------------------------------------------------------------------------------------------------------- (4)
def test_graphlib_ok_keeps_the_spec_and_runs_the_check_in_the_ranks_own_env(tmp_path):
    seen = {}

    def runner(argv, env, timeout):
        seen.update(argv=argv, env=env, timeout=timeout)
        return 0, "FORMHP-V100-GRAPHLIB-CHECK OK path=/x.so\n"

    s = _spec(tmp_path, env=(("FLLIPER_FORMHP_GRAPH_LIB_DIR", "/lib/graph"),))
    out = g.graphlib_gate(s, environ={"FLLIPER_FORMHP_THING": "1", "PYTHONPATH": "/server"}, runner=runner)
    assert out == s
    assert seen["argv"] == [s.wrapper, s.python, "-I", s.entry, "--graphlib", "check"] and seen["timeout"] == 180.0
    assert seen["env"]["FLLIPER_FORMHP_THING"] == "1" and seen["env"]["FLLIPER_FORMHP_GRAPH_LIB_DIR"] == "/lib/graph" and "PYTHONPATH" not in seen["env"]


def test_graphlib_failure_is_a_warning_with_the_jit_fallback_never_a_refusal(tmp_path, caplog):
    s = _spec(tmp_path, env=(("FLLIPER_FORMHP_GRAPH_LIB_DIR", "/lib/graph"),))
    with caplog.at_level("WARNING"):
        out = g.graphlib_gate(s, environ={}, runner=lambda a, e, t: (3, "FORMHP-V100-GRAPHLIB-CHECK MISS path=/lib/graph/x.so\n"))
    assert dict(out.env)[g.PREBUILT_ONLY_ENV] == "0" and dict(out.env)["FLLIPER_FORMHP_GRAPH_LIB_DIR"] == "/lib/graph"
    assert "graphlib WARN" in caplog.text and "MISS" in caplog.text and "FALLBACK" in caplog.text


def test_graphlib_without_a_directory_or_with_the_check_off_is_named_and_does_not_run(tmp_path, caplog):
    boom = lambda a, e, t: pytest.fail("no check")  # noqa: E731
    with caplog.at_level("INFO"):
        s = _spec(tmp_path)
        assert g.graphlib_gate(s, environ={}, runner=boom) == s
        s2 = _spec(tmp_path, env=(("FLLIPER_FORMHP_GRAPH_LIB_DIR", "/d"),))
        assert g.graphlib_gate(s2, environ={g.ENV_GL_CHECK: "0"}, runner=boom) == s2
    assert "graphlib NONE" in caplog.text and "graphlib check OFF" in caplog.text


def test_graphlib_timeout_counts_as_a_failure_with_the_fallback(tmp_path):
    s = _spec(tmp_path, env=(("FLLIPER_FORMHP_GRAPH_LIB_DIR", "/d"),))
    out = g.graphlib_gate(s, environ={}, runner=lambda a, e, t: (124, "timeout after 180 s"))
    assert dict(out.env)[g.PREBUILT_ONLY_ENV] == "0"


# ---------------------------------------------------------------------------------------------------------------- (5)
def test_run_gate_order_and_switch(tmp_path):
    order = []
    s = _spec(tmp_path, env=(("FLLIPER_FORMHP_GRAPH_LIB_DIR", "/d"),))
    out = g.run_gate(s, environ={}, runner=lambda a, e, t: order.append("graphlib") or (0, ""), cards_fn=lambda w: order.append("cards") or [_card(0)])
    assert order == ["cards", "graphlib"] and out == s
    with pytest.raises(g.ForeignRankStaticFault):
        g.run_gate(_spec(tmp_path, entry=str(tmp_path / "nope")), environ={}, runner=lambda *a: pytest.fail("preflight first"), cards_fn=lambda w: pytest.fail("preflight first"))
    off = g.run_gate(_spec(tmp_path, entry=str(tmp_path / "nope")), environ={g.ENV_GATE: "0"}, runner=lambda *a: pytest.fail("gate off"))
    assert off.entry.endswith("nope"), "the gate switch off skips everything (named in the log)"


def test_engine_gates_every_foreign_rank_before_the_first_process_of_the_launch():
    src = open(ENGINE).read()
    bind = src.index("foreign_rank_cards.bound_specs_from_env()")
    gate = src.index("foreign_rank_gate.gate_all(_foreign_cards, server_args.tp_size)", bind)
    clo = src.index("def _launch_foreign(", gate)
    loop = src.index("for pp_rank in pp_rank_range:", gate)
    first_mp = src.index("proc = mp.Process(", gate)
    assert bind < gate < clo < loop < first_mp, "binding, then the gate of ALL ranks, then the closure and the loops, then the first mp.Process"
    assert "_foreign_gated.get(_tp_rank)" in src[clo:loop], "the closure launches the GATED spec"
    assert "run_gate(" not in src[clo:loop], "no second gate per rank inside the closure"


def test_the_died_error_of_a_foreign_rank_carries_the_rc_78_note():
    src = open(ENGINE).read()
    a = src.index("def _scheduler_died_error")
    seg = src[a:a + 900]
    assert "foreign_rank_gate.death_note(proc.name, proc.exitcode)" in seg and "isinstance(proc, foreign_rank.ForeignRankProc)" in seg
    assert "STATIC fault" in g.death_note("foreign_TP3", 78) and g.death_note("foreign_TP3", 1) == "" and g.death_note("foreign_TP3", None) == ""


# ---------------------------------------------------------------------------------------------------------------- mutants
def _mut(tmp_path, old, new):
    import importlib.util

    src = open(g.__file__).read()
    assert src.count(old) == 1, old
    p = tmp_path / "gate_mut.py"
    p.write_text(src.replace(old, new))
    spec = importlib.util.spec_from_file_location("gate_mut", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules["gate_mut"] = m
    spec.loader.exec_module(m)
    return m


def test_mutant_missing_entry_not_static_is_red(tmp_path):
    m = _mut(tmp_path, '    for what, path in (("python", spec.python), ("entry", spec.entry)):\n        if not os.path.isfile(path):\n            raise ForeignRankStaticFault(', '    for what, path in (("python", spec.python), ("entry", spec.entry)):\n        if not os.path.isfile(path):\n            raise fr.ForeignRankError(')
    with pytest.raises(fr.ForeignRankError) as ei:
        m.preflight(_spec(tmp_path, entry=str(tmp_path / "nope")))
    assert not isinstance(ei.value, m.ForeignRankStaticFault) and getattr(ei.value, "exit_code", None) != 78, "the mutant loses the rc-78 meaning (pinned above)"


def test_mutant_graphlib_failure_refusing_is_red(tmp_path):
    m = _mut(tmp_path, "        keep = tuple(kv for kv in spec.env if kv[0] != PREBUILT_ONLY_ENV)\n", "        raise ForeignRankStaticFault('graphlib check failed')\n        keep = ()\n")
    with pytest.raises(m.ForeignRankStaticFault):
        m.graphlib_gate(_spec(tmp_path, env=(("FLLIPER_FORMHP_GRAPH_LIB_DIR", "/d"),)), environ={}, runner=lambda a, e, t: (3, "MISS"))
    # the real one never refuses (test_graphlib_failure_is_a_warning_with_the_jit_fallback_never_a_refusal)


def test_mutant_empty_wait_never_times_out_is_red(tmp_path):
    m = _mut(tmp_path, "        if monotonic() - t0 >= wait_s:", "        if False:")
    n = [0]

    def sleep(s):
        n[0] += 1
        if n[0] > 50:
            raise AssertionError("the mutant waits forever")

    with pytest.raises(AssertionError, match="waits forever"):
        m.card_empty_wait(_spec(tmp_path), environ={}, cards_fn=lambda w: [_card(900)], sleep=sleep, monotonic=lambda: 0.0)


# ---------------------------------------------------------------------------------------------------------------- (6) stage e2: the PREP step of v100_init.sh
def _shm(tmp_path):
    d = tmp_path / "shm"
    d.mkdir()
    for n in ("formhp-detach-abc.board", "formhp-swaps-1016-56fc0d4a", "formhp-v100-handshake-r3.json", "formhp-v100-reply-r3.json", "formhp-v100-handshake-r4.json",
              "formhp-v100-reply-r4.json", "formhp-v100-handshake-r9.json", "other-file.txt", "formhp-detach-keep.txt"):
        (d / n).write_text("x")
    return d


def test_stale_files_of_a_dead_boot_are_removed_by_exact_name_and_nothing_else(tmp_path):
    d = _shm(tmp_path)
    removed = g.clean_stale_shm([3, 4], shm_dir=str(d))
    assert sorted(removed) == ["formhp-detach-abc.board", "formhp-swaps-1016-56fc0d4a", "formhp-v100-handshake-r3.json", "formhp-v100-handshake-r4.json",
                               "formhp-v100-reply-r3.json", "formhp-v100-reply-r4.json"]
    assert sorted(os.listdir(d)) == ["formhp-detach-keep.txt", "formhp-v100-handshake-r9.json", "other-file.txt"], "rank 9 is not named, .txt is not a board"


def test_a_file_a_process_holds_open_is_kept(tmp_path):
    d = _shm(tmp_path)
    held = open(d / "formhp-detach-abc.board")   # this very process holds it: the live board of a running boot
    try:
        removed = g.clean_stale_shm([3], shm_dir=str(d))
    finally:
        held.close()
    assert "formhp-detach-abc.board" not in removed and (d / "formhp-detach-abc.board").exists()
    assert not (d / "formhp-v100-handshake-r3.json").exists()


def test_cleanup_without_a_directory_is_named_and_does_nothing(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        assert g.clean_stale_shm([3], shm_dir=str(tmp_path / "nope"), environ={}) == []
        assert g.clean_stale_shm([3], environ={}) == []
    assert "skipped" in caplog.text


def test_the_directory_comes_from_the_environment(tmp_path):
    d = _shm(tmp_path)
    assert "formhp-v100-reply-r3.json" in g.clean_stale_shm([3], environ={"FLLIPER_FORMHP_SHM_DIR": str(d)})


def test_the_cleanup_runs_inside_gate_all_before_any_card_is_asked():
    src = open(g.__file__).read()
    a = src.index("def gate_all(")
    seg = src[a:a + 2600]
    assert seg.index("clean_stale_shm(") < seg.index("card_empty_wait(") < seg.index("graphlib_gate("), "PREP first, then the card, then the library (v100_init's order)"


def test_mutant_cleanup_removing_a_held_file_is_red(tmp_path):
    m = _mut(tmp_path, "        if _held_open(f):", "        if False:")
    d = _shm(tmp_path)
    held = open(d / "formhp-detach-abc.board")
    try:
        removed = m.clean_stale_shm([3], shm_dir=str(d))
    finally:
        held.close()
    assert "formhp-detach-abc.board" in removed, "the mutant removes the live board; the real function keeps it (pinned above)"


# ---------------------------------------------------------------------------------------------------------------- (7) conditions B1 / B2 / R3 / R6
def test_shm_dir_is_explicit_on_the_rank_and_a_missing_one_is_static(tmp_path):
    s = _spec(tmp_path)
    out = g.ensure_shm_dir(s, {"FLLIPER_FORMHP_SHM_DIR": str(tmp_path / "shm2")})
    assert out.args[-2:] == ("--shm-dir", str(tmp_path / "shm2")) and os.path.isdir(tmp_path / "shm2"), "created like v100_init's mkdir -p, handed over as a flag"
    own = _spec(tmp_path, args=("--shm-dir", str(tmp_path / "own")))
    assert g.ensure_shm_dir(own, {"FLLIPER_FORMHP_SHM_DIR": "/ignored"}) == own, "the rank's own --shm-dir wins and is not doubled"
    with pytest.raises(g.ForeignRankStaticFault, match="no shm dir"):
        g.ensure_shm_dir(s, {})
    with pytest.raises(g.ForeignRankStaticFault, match="cannot be created"):
        g.ensure_shm_dir(s, {"FLLIPER_FORMHP_SHM_DIR": "/proc/definitely/not/here"})


def test_external_peers_env_is_set_when_unset_and_must_equal_the_count_otherwise():
    env = {}
    assert g.sync_external_peers(2, env) == 2 and env["FLLIPER_FORMHP_EXTERNAL_PEERS"] == "2"
    assert g.sync_external_peers(2, {"FLLIPER_FORMHP_EXTERNAL_PEERS": "2"}) == 2
    with pytest.raises(g.ForeignRankStaticFault, match="FLLIPER_FORMHP_EXTERNAL_PEERS=3 but 2 foreign rank"):
        g.sync_external_peers(2, {"FLLIPER_FORMHP_EXTERNAL_PEERS": "3"})
    with pytest.raises(g.ForeignRankStaticFault, match="not a number"):
        g.sync_external_peers(2, {"FLLIPER_FORMHP_EXTERNAL_PEERS": "two"})
    with pytest.raises(g.ForeignRankStaticFault):
        g.sync_external_peers(0, {"FLLIPER_FORMHP_EXTERNAL_PEERS": "2"})


def _bound(tmp_path, ranks):
    base = _spec(tmp_path)
    return {r: fr.ForeignRankSpec(tp_rank=r, python=base.python, entry=base.entry, wrapper=base.wrapper, bdf=f"0000:1{r}:00.0") for r in ranks}


def test_gate_all_runs_every_check_for_every_rank_in_order_and_cleans_once(tmp_path):
    shm = tmp_path / "shm"
    shm.mkdir()
    (shm / "formhp-v100-handshake-r3.json").write_text("x")
    log = []
    env = {"FLLIPER_FORMHP_SHM_DIR": str(shm)}
    out = g.gate_all(_bound(tmp_path, [3, 4]), 3, environ=env, runner=lambda a, e, t: log.append("gl") or (0, ""),
                     cards_fn=lambda w: log.append("card") or [_card(0, "0000:13:00.0"), _card(0, "0000:14:00.0")])
    assert sorted(out) == [3, 4] and all(o.args[-2:] == ("--shm-dir", str(shm)) for o in out.values())
    assert env["FLLIPER_FORMHP_EXTERNAL_PEERS"] == "2", "ranks 3 and 4 lie outside a TP world of 3"
    assert not (shm / "formhp-v100-handshake-r3.json").exists(), "the PREP step ran"
    assert log == ["card", "card"], "two cards asked, no graphlib check without a configured dir (no runner call)"


def test_gate_all_refuses_before_asking_a_card_when_a_rank_is_missing_a_file(tmp_path):
    b = _bound(tmp_path, [3, 4])
    b[4] = fr.ForeignRankSpec(tp_rank=4, python=b[3].python, entry=str(tmp_path / "nope"), wrapper=b[3].wrapper, bdf="0000:14:00.0")
    with pytest.raises(g.ForeignRankStaticFault, match="entry"):
        g.gate_all(b, 3, environ={"FLLIPER_FORMHP_SHM_DIR": str(tmp_path / "s")}, cards_fn=lambda w: pytest.fail("no card query before every preflight passed"))
    assert not os.path.exists(tmp_path / "s"), "nothing created either"


def test_gate_all_switch_off_returns_the_specs_untouched(tmp_path):
    b = _bound(tmp_path, [3])
    assert g.gate_all(b, 3, environ={g.ENV_GATE: "0"}) == b
