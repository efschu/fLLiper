# SPDX-License-Identifier: Apache-2.0
"""v100vmm-1110: the G0 FRAME ``v100_vmm_g0_1110.py`` (steps as a list, per card, 30 s per step, Xid abort, ``VMM-G0`` lines) -- written and dry-run on the CPU, never on a GPU by
this strand (the planner drives G0 through v100_vmm_g0_1110.sh). The dry run uses a fake VMM driver with the device's invariants and a CPU memory model;
every ``--fault`` must turn the result into FAIL at the step that owns it."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import ast
import importlib.util
import os
import pathlib
import subprocess
import sys
import time

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

HERE = pathlib.Path(__file__).parent
G0_PY = HERE / "v100_vmm_g0_1110.py"
KV_PY = HERE.parents[3] / "python" / "flliper" / "srt" / "mem_cache" / "kv_vmm_backing.py"
_SPEC = importlib.util.spec_from_file_location("v100_vmm_g0_1110", str(G0_PY))
G0 = importlib.util.module_from_spec(_SPEC)
sys.modules["v100_vmm_g0_1110"] = G0
_SPEC.loader.exec_module(G0)


def _run(*args):
    r = subprocess.run([sys.executable, "-I", str(G0_PY), "--kv-path", str(KV_PY), "--dry-run", *args], capture_output=True, text=True, timeout=300)
    return r.returncode, r.stdout


def test_the_frame_imports_no_flliper_and_kv_vmm_backing_is_loaded_by_path():
    for p in (G0_PY, KV_PY):
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert node.level > 0 or (node.module or "").split(".")[0] != "flliper", (p.name, node.lineno)
            if isinstance(node, ast.Import):
                assert all(a.name.split(".")[0] != "flliper" for a in node.names), (p.name, node.lineno)
    assert "spec_from_file_location" in G0_PY.read_text()


STEP_NAMES = ["attrs", "sink_multimap", "create_map", "yield_delta", "graph_live", "drift_cycles", "bar1_pin"]


def test_the_step_list_holds_the_minimum_steps_fast_deciders_first_each_with_its_own_deadline():
    assert [n for n, _s, _f in G0.STEPS] == STEP_NAMES
    assert {n: s for n, s, _f in G0.STEPS} == {"attrs": 10, "sink_multimap": 60, "create_map": 60, "yield_delta": 30, "graph_live": 120, "drift_cycles": 120, "bar1_pin": 60}
    assert G0.LIMITS["commit_first_s"] == 2.0 and G0.LIMITS["unmap_ms"] == 0.10 and G0.LIMITS["remap_ms"] == 0.15 and G0.LIMITS["pin_325_ms"] == 5.0
    assert G0.LIMITS["nvml_yield_mib"] == 4.0 and G0.LIMITS["nvml_back_mib"] == 8.0 and G0.LIMITS["drift_mib"] == 16.0 and G0.LIMITS["graph_p99_extra_ms"] == 2.0
    assert G0.BIG >= 6000 and G0.BIG_FIRST == 5000 and G0.BIG_LENT[1] - G0.BIG_LENT[0] >= G0.LIMITS["sink_places"] and G0.CYCLES == 20


def test_dry_run_passes_both_cards_serially_with_the_contract_lines_and_a_summary_per_card():
    rc, out = _run()
    assert rc == 0, out
    lines = [ln for ln in out.splitlines() if ln.startswith("VMM-G0")]
    assert lines[-1] == "VMM-G0 RESULT PASS"
    r3 = [i for i, ln in enumerate(lines) if "card=r3" in ln]
    r4 = [i for i, ln in enumerate(lines) if "card=r4" in ln]
    assert r3 and r4 and max(r3) < min(r4), "the cards run serially, r3 first"
    for c in ("r3", "r4"):
        for s in STEP_NAMES:
            assert any(ln.startswith(f"VMM-G0 step={s} card={c} ok ") for ln in lines), (c, s)
        assert f"VMM-G0 CARD card={c} PASS" in lines
        summ = [ln for ln in lines if ln.startswith(f"VMM-G0 SUMMARY card={c} result=PASS")]
        assert summ and all(k in summ[0] for k in ("commit_first_s=", "unmap_p50_ms=", "remap_p50_ms=", "sink_places=", "nvml_yield_mib=", "graph_p99_base_ms=",
                                                    "graph_p99_during_ms=", "graph_unmap_stall_ms=", "drift_mib=", "pin325_ms=")), summ
    g = [ln for ln in lines if ln.startswith("VMM-G0 step=graph_live card=r3")][0]
    assert "worst_replay_overlapping_an_unmap_ms=" in g and "unmap_ms_idle_p50=" in g and "unmap_ms_loaded_p50=" in g      # the timeline of the un-maps against the replays


FAULTS = [("no-vmm", "attrs", 1), ("nvml-short", "sink_multimap", 1), ("no-sink", "sink_multimap", 1), ("leak", "create_map", 1), ("slow-commit", "create_map", 1),
          ("few-sink", "create_map", 1), ("graph-stall", "graph_live", 1), ("graph-wrong", "graph_live", 1), ("drift", "drift_cycles", 1), ("pin-runs2", "bar1_pin", 1),
          ("xid", "sink_multimap", 3)]


@pytest.mark.parametrize("fault,step,code", FAULTS, ids=[f[0] for f in FAULTS])
def test_every_fault_turns_the_result_into_fail_at_its_step_with_its_exit_code(fault, step, code):
    rc, out = _run("--fault", fault, "--cards", "r3=x,r4=y")
    assert rc == code, out
    lines = out.strip().splitlines()
    assert lines[-1] == ("VMM-G0 RESULT XID" if code == 3 else "VMM-G0 RESULT FAIL")
    assert any(ln.startswith(f"VMM-G0 step={step} card=r3 FAIL") for ln in lines), out
    summ = [ln for ln in lines if ln.startswith("VMM-G0 SUMMARY card=r3")][0]
    assert f"failed={step}" in summ and ("result=XID" if code == 3 else "result=FAIL") in summ
    r4 = [ln for ln in lines if "card=r4" in ln]
    assert (not r4) if code == 3 else bool(r4), "a FAIL ends THIS card and the next card runs; an Xid ends them all"


def test_a_hanging_step_is_cut_at_its_own_deadline_and_the_next_card_still_runs():
    rc, out = _run("--fault", "hang", "--deadline-scale", "0.1", "--cards", "r3=x,r4=y", "--only", "attrs")
    assert rc == 1 and "step=attrs card=r3 FAIL step longer than its deadline of 1 s" in out and "step=attrs card=r4 FAIL" in out


def test_the_total_budget_ends_the_run_with_124():
    rc, out = _run("--total-s", "0")
    assert rc == 124 and out.strip().splitlines()[-1] == "VMM-G0 RESULT TIMEOUT" and "total time exceeded" in out


def test_a_3080_profile_runs_the_same_steps_and_skips_only_the_580_pin():
    rc, out = _run("--profile", "3080", "--cards", "3080=0000:18:00.0")
    assert rc == 0, out
    assert "step=bar1_pin card=3080 ok skipped (NV_ESC_NVV_BAR1_PIN is the 580 nvidia_v patch" in out
    for s in STEP_NAMES[:-1]:
        assert f"step={s} card=3080 ok " in out


def test_a_fault_without_dry_run_is_refused_with_exit_2():
    r = subprocess.run([sys.executable, "-I", str(G0_PY), "--kv-path", str(KV_PY), "--fault", "leak"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "needs --dry-run" in r.stdout


def test_no_final_leaves_the_aggregate_to_the_wrapper():
    rc, out = _run("--no-final", "--cards", "r3=0000:14:00.0")
    assert rc == 0 and "RESULT" not in out and "VMM-G0 CARD card=r3 PASS" in out


def test_only_runs_the_named_steps():
    rc, out = _run("--only", "attrs")
    assert rc == 0 and out.count(" step=") == 4 and "step=create_map" not in out        # per card: preflight + attrs


def test_a_step_is_a_list_entry_a_new_one_hangs_in_and_a_failing_one_stops_the_card_and_closes_the_arena():
    said, closed = [], []

    class Arena:
        def close(self):
            closed.append(1)

    def s_ok(env, st):
        st["arena"] = Arena()
        G0.metric(st, "k", 5)
        return "fine"

    def s_bad(env, st):
        raise G0.StepFail("because")

    def s_never(env, st):
        raise AssertionError("must not run after a failed step")
    res = G0.run_card("rX", None, said.append, steps=[("a", 30, s_ok), ("b", 30, s_bad), ("c", 30, s_never)], xid_fn=lambda: 0)
    assert res == "FAIL" and closed == [1]
    assert any("step=a card=rX ok fine" in s for s in said) and any("step=b card=rX FAIL because" in s for s in said) and said[-1] == "VMM-G0 CARD card=rX FAIL"
    assert "VMM-G0 SUMMARY card=rX result=FAIL failed=b k=5" in said
    assert not any("step=c" in s for s in said)


def test_a_step_longer_than_its_deadline_is_cut_by_sigalrm_and_named():
    said = []

    def s_slow(env, st):
        t0 = time.time()
        while time.time() - t0 < 10:
            time.sleep(0.05)
        return "late"
    t0 = time.time()
    res = G0.run_card("rX", None, said.append, steps=[("slow", 1, s_slow)], xid_fn=lambda: 0)
    assert res == "FAIL" and time.time() - t0 < 5 and any("FAIL step longer than its deadline of 1 s" in s for s in said)


def test_a_new_xid_after_a_step_ends_the_card_as_XID_and_the_step_after_it_never_runs():
    said, n = [], [0]

    def xid():
        n[0] += 1
        return 0 if n[0] < 3 else 2

    res = G0.run_card("rX", None, said.append, steps=[("a", 5, lambda e, s: "x"), ("b", 5, lambda e, s: "y"), ("c", 5, lambda e, s: "z")], xid_fn=xid)
    assert res == "XID" and any("step=b card=rX FAIL 2 new Xid line(s)" in s for s in said) and not any("step=c" in s for s in said)
    assert any(s.startswith("VMM-G0 SUMMARY card=rX result=XID failed=b") for s in said)


def test_the_preflight_does_not_count_the_driver_reserved_block_of_a_5xx_card():
    """Boot-gap finding 10.11.: nvidia-smi showed 0 MiB, the v1 free (total - free) showed 551 MiB = the reserved block. An EMPTY card with 551 reserved passes, and says so."""
    rc, out = _run("--fake-reserved-mib", "551", "--cards", "r3=x")
    assert rc == 0, out
    assert "step=preflight card=r3 ok PREFLIGHT used=0 MiB (before context, NVML v2) limit=200 ok (driver-reserved memory not counted)" in out


def test_the_preflight_fails_when_another_process_holds_551_mib_and_nothing_is_touched():
    rc, out = _run("--fake-reserved-mib", "551", "--fake-foreign-mib", "551", "--cards", "r3=x,r4=y")
    assert rc == 1, out
    assert "step=preflight card=r3 FAIL PREFLIGHT used=551 MiB (before context, NVML v2) limit=200 FAIL" in out and "step=preflight card=r4 FAIL" in out
    assert "step=attrs" not in out, "no step ran on a busy card"
    assert "VMM-G0 SUMMARY card=r3 result=FAIL failed=preflight" in out


def test_the_limit_is_200_mib_not_relaxed():
    assert _run("--fake-foreign-mib", "200", "--cards", "r3=x")[0] == 0
    rc, out = _run("--fake-foreign-mib", "201", "--cards", "r3=x")
    assert rc == 1 and "step=preflight card=r3 FAIL PREFLIGHT used=201 MiB (before context, NVML v2) limit=200 FAIL" in out


def test_the_real_machine_asks_nvml_v2_for_used_and_falls_back_to_nvidia_smi(monkeypatch):
    src = G0_PY.read_text()
    assert "nvmlMemory_v2" in src and "memory.used" in src and "def nvml_used_mib" in src
    import types as _t
    calls = []
    fake_nvml = _t.SimpleNamespace(nvmlInit=lambda: None, nvmlMemory_v2=2, nvmlDeviceGetHandleByPciBusId=lambda b: "h")

    def v2(h, version=None):
        calls.append(version)
        return _t.SimpleNamespace(used=10 * (1 << 20), reserved=551 * (1 << 20), free=0, total=0)
    fake_nvml.nvmlDeviceGetMemoryInfo = v2
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)
    real = object.__new__(G0.Real)
    real.bdf = "0000:14:00.0"
    assert real.nvml_used_mib() == 10.0 and calls == [2]
    def v1(h, version=None):
        if version is not None:
            raise TypeError("no v2")
        return _t.SimpleNamespace(used=551 * (1 << 20), free=0, total=0)
    fake_nvml.nvmlDeviceGetMemoryInfo = v1
    monkeypatch.setattr(G0.subprocess, "run", lambda *a, **k: _t.SimpleNamespace(stdout="00000000:11:00.0, 0\n00000000:14:00.0, 3\n"))
    assert real.nvml_used_mib() == 3.0                     # the nvidia-smi figure of THIS bdf, never total - free
    monkeypatch.setattr(G0.subprocess, "run", lambda *a, **k: _t.SimpleNamespace(stdout=""))
    with pytest.raises(RuntimeError):
        real.nvml_used_mib()


# ---- 10.11. (gap 7xc5b2): the pre-flight reads BEFORE the CUDA context; "311 MiB before our context" were our OWN context -----------------------------------------------------

def test_the_preflight_reads_before_the_context_is_built_and_our_own_311_mib_do_not_fail_it(monkeypatch, capsys):
    order = []

    class Env:
        def __init__(self):
            order.append("make_env")

        def nvml_used_mib(self):
            return 311.0                                   # after the context: 311 MiB are ours

        def dmesg(self):
            return 0

    monkeypatch.setattr(G0, "measure_before_context", lambda bdf, dry=False, foreign_mib=0: (order.append("measure"), 0.0)[1])
    monkeypatch.setattr(G0, "make_env", lambda a, bdf: Env())
    monkeypatch.setattr(G0, "run_card", lambda name, env, say, *a, **k: (order.append("run_card"), "PASS")[1])
    rc = G0.main(["--kv-path", str(KV_PY), "--cards", "r3=x", "--no-final"])
    out = capsys.readouterr().out
    assert rc == 0 and order == ["measure", "make_env", "run_card"], (order, out)
    assert "step=preflight card=r3 ok PREFLIGHT used=0 MiB (before context, NVML v2) limit=200 ok" in out
    assert "VMM-G0 info card=r3 CONTEXT overhead=311 MiB (after context, no limit)" in out      # information only, the limit does not apply to it
    assert "before our context" not in out


def test_dry_run_with_an_own_context_of_311_mib_passes_and_reports_the_overhead():
    """The fake env builds a 311 MiB context. Measured BEFORE it the card is empty (OK); measured after (the old order) it would FAIL at 311 > 200."""
    rc, out = _run("--fake-context-mib", "311", "--cards", "r3=x")
    assert rc == 0, out
    assert "step=preflight card=r3 ok PREFLIGHT used=0 MiB (before context, NVML v2) limit=200 ok" in out
    assert "VMM-G0 info card=r3 CONTEXT overhead=311 MiB (after context, no limit)" in out


def test_311_mib_held_before_the_context_fail_the_preflight_with_the_right_message_and_no_env_is_built(monkeypatch, capsys):
    built = []
    monkeypatch.setattr(G0, "measure_before_context", lambda bdf, dry=False, foreign_mib=0: 311.0)
    monkeypatch.setattr(G0, "make_env", lambda a, bdf: built.append(1))
    rc = G0.main(["--kv-path", str(KV_PY), "--cards", "r3=x", "--no-final"])
    out = capsys.readouterr().out
    assert rc == 1 and built == [], (built, out)
    assert "step=preflight card=r3 FAIL PREFLIGHT used=311 MiB (before context, NVML v2) limit=200 FAIL: another process holds VRAM -- nothing touched" in out
    assert "VMM-G0 SUMMARY card=r3 result=FAIL failed=preflight" in out
    rc2, out2 = _run("--fake-foreign-mib", "311", "--cards", "r3=x")                         # the same through the dry-run path
    assert rc2 == 1 and "PREFLIGHT used=311 MiB (before context, NVML v2) limit=200 FAIL" in out2 and "step=attrs" not in out2


def test_preflight_only_reads_every_card_builds_no_env_and_runs_no_step(monkeypatch, capsys):
    built = []
    monkeypatch.setattr(G0, "measure_before_context", lambda bdf, dry=False, foreign_mib=0: 0.0)
    monkeypatch.setattr(G0, "make_env", lambda a, bdf: built.append(1))
    rc = G0.main(["--kv-path", str(KV_PY), "--cards", "r3=x,r4=y", "--preflight-only"])
    out = capsys.readouterr().out
    assert rc == 0 and built == [] and out.count("step=preflight") == 2 and " step=attrs" not in out and "CONTEXT" not in out, out
    rc, out = _run("--preflight-only", "--fake-foreign-mib", "300")
    assert rc == 1 and out.count("FAIL") >= 2 and "step=attrs" not in out


def test_the_pre_flight_function_imports_no_torch_and_no_cuda():
    """No torch / cuda import before the reading: the measuring function and measure_before_context contain none (Real's own __init__ is the only place that imports them)."""
    for fn in ("nvml_used_mib_bdf", "measure_before_context"):
        node = next(n for n in ast.parse(G0_PY.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == fn)
        mods = [(a.name if isinstance(n, ast.Import) else n.module or "") for n in ast.walk(node) for a in (n.names if isinstance(n, (ast.Import, ast.ImportFrom)) else [])]
        assert not any(m.split(".")[0] in ("torch", "cuda") for m in mods), (fn, mods)
    r = subprocess.run([sys.executable, "-I", "-c", f"import runpy,sys; sys.argv=['x']; m=runpy.run_path({str(G0_PY)!r}, run_name='g0'); print('torch' in sys.modules)"], capture_output=True, text=True, timeout=120)
    assert r.stdout.strip().endswith("False"), r


# ---- 10.11. (gap 7xc5c): yield_delta "NVML-free rose by -26.0 MiB, the computed yield is 32 MiB" on r3 AND r4 (identical, deterministic) -------------------------------------------------
# Cause: the boot reading of the small arena (st["free_boot"]) is taken in sink_multimap BEFORE the torch side's first fill_ / D2H copy / sync (lazy kernel-module load + allocator = ~58 MiB of OTHER growth);
# yield_delta was the first step to compare against it: 32 - 58 = -26. Same NVML path both times, 2 MiB granule, the yield is a multiple of it (create_map's 5000 MiB yield was exact on the same card).

def _g0_args(*extra):
    return ["--kv-path", str(KV_PY), "--dry-run", "--cards", "r3=x", "--no-final", "--only", "sink_multimap,yield_delta,drift_cycles", *extra]


def test_the_field_failure_is_reproduced_by_the_old_reference_and_the_lazy_growth_is_58_mib(capsys):
    env = G0.Fake("x", str(KV_PY), None, "v100", 551, 0, 0, 58)
    st = {}
    arena = env.new_arena(reserve=G0.SMALL * 2 * env.granule())
    g = env.granule()
    f_boot = env.nvml_free_total()[0]
    arena.commit_range(0, G0.SMALL * g)
    f_boot = env.nvml_free_total()[0]            # old: the reference BEFORE any torch use
    env.fill(arena, 0, g, 1)                     # the first torch use: lazy init lands here
    arena.decommit_span(0, G0.LENT_FROM * g, G0.SMALL * g)
    gain = (env.nvml_free_total()[0] - f_boot) / G0.MIB
    assert gain == 32 - 58 == -26, gain          # exactly the field line


def test_with_58_mib_of_lazy_init_the_run_passes_because_the_warmup_puts_it_before_the_first_reading(capsys):
    rc = G0.main(_g0_args("--fake-lazy-mib", "58"))
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "step=yield_delta card=r3 ok yield_mib=32.0 computed_mib=32" in out and "drift_since_boot_mib=+0.0" in out


def test_without_the_warmup_other_growth_is_named_in_the_line_not_subtracted_and_not_a_failure(capsys, monkeypatch):
    monkeypatch.setattr(G0.Fake, "warmup", lambda self, g: None)
    rc = G0.main(_g0_args("--fake-lazy-mib", "58"))
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "step=yield_delta card=r3 ok yield_mib=32.0 computed_mib=32" in out and "drift_since_boot_mib=-58.0" in out     # reported, not wiped out


def test_a_yield_that_is_really_short_still_fails_the_limit_is_not_relaxed(capsys):
    rc = G0.main(["--kv-path", str(KV_PY), "--dry-run", "--cards", "r3=x", "--no-final", "--fault", "nvml-short", "--only", "sink_multimap,yield_delta", "--fake-lazy-mib", "58"])
    out = capsys.readouterr().out
    assert rc == 1 and "FAIL" in out, out
    assert G0.LIMITS["nvml_yield_mib"] == 4.0 and G0.LIMITS["nvml_back_mib"] == 8.0 and G0.LIMITS["drift_mib"] == 16.0


def test_drift_cycles_measures_from_its_own_start_and_the_drift_fault_still_fails(capsys):
    rc = G0.main(["--kv-path", str(KV_PY), "--dry-run", "--cards", "r3=x", "--no-final", "--fault", "drift", "--only", "sink_multimap,drift_cycles", "--fake-lazy-mib", "58"])
    out = capsys.readouterr().out
    assert rc == 1 and "step=drift_cycles card=r3 FAIL" in out, out


def test_settled_free_reads_until_two_readings_agree():
    seq = iter([100, 90, 80, 80, 80])
    env = type("E", (), {"sync": lambda s: None, "nvml_free_total": lambda s: (next(seq), 0)})()
    assert G0.settled_free(env, gap_s=0.0) == 80


def test_a_soft_fail_prints_the_same_fail_line_but_the_card_continues_and_the_verdict_is_fail_at_the_end():
    said = []

    def s_a(env, st):
        return "fine"

    def s_soft(env, st):
        raise G0.SoftFail("pinned")

    def s_c(env, st):
        return "late-but-running"
    res = G0.run_card("rX", None, said.append, steps=[("a", 30, s_a), ("b", 30, s_soft), ("c", 30, s_c)], xid_fn=lambda: 0)
    assert res == "FAIL"
    assert any("step=b card=rX FAIL pinned" in s for s in said)
    assert any("step=c card=rX ok late-but-running" in s for s in said)                      # the card CONTINUED after the soft FAIL
    assert any(s.startswith("VMM-G0 SUMMARY card=rX result=FAIL failed=b") for s in said)
    assert said[-1] == "VMM-G0 CARD card=rX FAIL"


def test_the_first_soft_fail_names_the_verdict_and_a_second_soft_step_still_runs():
    said = []

    def s_first(env, st):
        raise G0.SoftFail("first")

    def s_second(env, st):
        raise G0.SoftFail("second")
    res = G0.run_card("rX", None, said.append, steps=[("a", 30, s_first), ("b", 30, s_second)], xid_fn=lambda: 0)
    assert res == "FAIL"
    assert any("step=a card=rX FAIL first" in s for s in said) and any("step=b card=rX FAIL second" in s for s in said)
    assert any(s.startswith("VMM-G0 SUMMARY card=rX result=FAIL failed=a") for s in said)     # the FIRST soft step counts


def test_a_hard_stepfail_after_a_soft_one_wins_and_still_ends_the_card():
    said = []

    def s_soft(env, st):
        raise G0.SoftFail("soft")

    def s_hard(env, st):
        raise G0.StepFail("hard")

    def s_never(env, st):
        raise AssertionError("must not run after a hard fail")
    res = G0.run_card("rX", None, said.append, steps=[("a", 30, s_soft), ("b", 30, s_hard), ("c", 30, s_never)], xid_fn=lambda: 0)
    assert res == "FAIL"
    assert any(s.startswith("VMM-G0 SUMMARY card=rX result=FAIL failed=b") for s in said)     # the hard error wins over the soft one
    assert not any("step=c" in s for s in said)

