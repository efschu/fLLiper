# SPDX-License-Identifier: Apache-2.0
"""vmm_export_g0_1110 (the 3080 export probe "(c)"): written and dry-run on the CPU, never on a GPU by this strand. The dry run uses G0's fake VMM driver plus a model of the dma-buf
export / holder / BAR1 binding; every ``--xfault`` must turn the result into FAIL at the step that owns it. Sibling of test_formhp_v100vmm_g0_1110 (same frame)."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

import ast
import importlib.util
import os
import pathlib
import re
import subprocess
import sys
import types

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

HERE = pathlib.Path(__file__).parent
PROBE = HERE / "vmm_export_g0_1110.py"
KV_PY = HERE.parents[3] / "python" / "flliper" / "srt" / "mem_cache" / "kv_vmm_backing.py"
TREE = HERE.parents[3] / "python"
STEPS = ["x_attrs", "export_range", "export_hold", "bar1_binding", "unmap_held", "unmap_staged", "rehold_after_remap", "unexport_control", "export_cycles", "graph_live_held", "drift_cycles_held", "teardown"]

# the probe itself, loaded by path (the sibling test_formhp_v100vmm_g0_1110.py does the same with G0): the direct tests drive FakeX without a subprocess
_SPEC = importlib.util.spec_from_file_location("vmm_export_g0_1110", str(PROBE))
P = importlib.util.module_from_spec(_SPEC)
sys.modules["vmm_export_g0_1110"] = P
_SPEC.loader.exec_module(P)


class _RecXp:
    """Records the staged release: which helper ran, with which argument, in which order."""

    def __init__(self):
        self.calls = []

    def release(self, h):
        self.calls.append(("hold", h))

    def close_fd(self, fd):
        self.calls.append(("fd", fd))

    def close_keep(self, gi):
        self.calls.append(("keep", gi))


def _run(*args):
    r = subprocess.run([sys.executable, "-I", str(PROBE), "--kv-path", str(KV_PY), "--tree-python", str(TREE), "--dry-run", "--cards", "3080=0000:00:00.0",
                        "--importer-bdf", "0000:00:01.0", *args], capture_output=True, text=True, timeout=300)
    return r.returncode, r.stdout


def test_the_probe_imports_flliper_only_inside_the_real_exporter():
    tree = ast.parse(PROBE.read_text())
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert all(not (isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "flliper") for n in top)
    inside = [n for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) for n in ast.walk(f) if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("flliper")]
    assert inside, "the real exporter imports barlink_bar1 from the tree"
    assert "RealExporter" in PROBE.read_text() and "bb.Holder()" in PROBE.read_text() and "dmabuf_fd" in PROBE.read_text()


def test_dry_run_passes_with_the_expected_lines_in_order():
    rc, out = _run("--no-final")
    assert rc == 0, out
    lines = [ln for ln in out.splitlines() if ln.startswith("VMM-XG0")]
    got = [ln.split()[1].split("=")[1] for ln in lines if ln.startswith("VMM-XG0 step=") and " ok " in ln and "preflight" not in ln]
    assert got == STEPS, got
    assert any(ln.startswith("VMM-XG0 SUMMARY card=3080 result=PASS") and "unmap_held_yield_mib=32.0" in ln and "release_failed=0" in ln for ln in lines)
    xa = next(ln for ln in lines if ln.startswith("VMM-XG0 step=x_attrs "))
    assert "writer=owner_resource1_wc" in xa and "NOT tested" in xa, xa          # the writer is the OWNER card's BAR1 mapping, not a kernel on the importer
    assert any(ln.startswith("VMM-XG0 SUMMARY") and "writer=owner_resource1_wc" in ln for ln in lines), out
    assert "VMM-XG0 CARD card=3080 PASS" in lines
    byname = {ln.split()[1].split("=")[1]: ln for ln in lines if ln.startswith("VMM-XG0 step=")}
    assert "range_api=rc=1" in byname["export_range"] and "holds=32" in byname["export_hold"] and "stale_write_isolated=ok" in byname["unmap_held"]
    assert "stale_write_not_in_new_memory=ok" in byname["rehold_after_remap"] and "fds_constant=ok" in byname["drift_cycles_held"]
    assert "skipped (unmap_held gave the yield" in byname["unmap_staged"], byname["unmap_staged"]
    ctrl = byname["unexport_control"]
    assert "yield_with_8_exports_open_mib=32.0" in ctrl and "yield_after_dropping_them_mib=32.0" in ctrl and "verdict=exports_do_not_pin" in ctrl, ctrl
    assert any(ln.startswith("VMM-XG0 SUMMARY") and "control_yield_open_mib=32.0" in ln and "control_verdict=exports_do_not_pin" in ln for ln in lines), out
    cyc = byname["export_cycles"]                                  # option (a) as steady operation: every cycle gives its 8 MiB back, no fd grows, no offset is stolen
    assert "cycles=20x4" in cyc and "cycle_yield_mean_mib=8.0" in cyc and "fds_constant=ok" in cyc \
        and "bar1_offset_reuse_same=0 other=0" in cyc, cyc
    assert any(ln.startswith("VMM-XG0 SUMMARY") and "export_cycles_drift_mib=0.0" in ln and "export_drop_p50_ms=" in ln for ln in lines), out


def test_a_working_range_api_is_reported_not_failed():
    rc, out = _run("--no-final", "--xfault", "range-api")
    assert rc == 0 and "range_api=ok one_export_over_16_granules" in out, out


def test_bar1_reuse_counts_a_recycled_offset_and_names_the_hazard():
    """The holder hands the SAME BAR1 offset to another granule after a release: the step still passes (nothing is lost), but it must NAME what a stale peer offset then hits."""
    rc, out = _run("--no-final", "--xfault", "bar1-reuse")
    assert rc == 0, out
    line = [ln for ln in out.splitlines() if "step=export_cycles card=3080 ok" in ln]
    assert line, out
    assert re.search(r"other=([1-9][0-9]*)", line[0]), line[0]
    assert "must be quiesced" in line[0], line[0]


def test_an_export_that_leaks_its_keep_fds_fails_the_cycles():
    rc, out = _run("--no-final", "--xfault", "export-leak")
    assert rc == 1, out
    line = [ln for ln in out.splitlines() if "step=export_cycles card=3080 FAIL" in ln]
    assert line and "leaked export" in line[0], out
    assert "fds_constant=FAIL" in line[0], out


@pytest.mark.parametrize("fault,stepname,needle", [
    ("stale-alias", "rehold_after_remap", "aliases the NEW memory"),               # a stale binding writes into the re-mapped (recycled) memory
    ("hold-fails", "export_hold", "DMABUF_HOLDER_IOC_HOLD failed"),
    ("binding-dead", "bar1_binding", "binding is not live"),
    ("fd-leak", "drift_cycles_held", "leaked export"),
])
def test_every_hard_xfault_turns_the_result_into_fail_at_its_step(fault, stepname, needle):
    rc, out = _run("--no-final", "--xfault", fault)
    assert rc == 1, out
    line = [ln for ln in out.splitlines() if f"step={stepname} card=3080 FAIL" in ln]
    assert line and needle in line[0], out
    after = STEPS[STEPS.index(stepname) + 1:]
    assert not any(f"step={s} card=3080 ok" in out for s in after), "the card is aborted at its first FAIL"


@pytest.mark.parametrize("fault", ["export-pins", "pin-hold", "pin-keep"])
def test_a_pin_fault_fails_soft_at_unmap_held_and_the_card_continues(fault):
    """unmap_held fails SOFT since Q3: the FAIL and its message stay, but the step runs to its end and the card continues (a later unmap_staged works on the pinned state)."""
    rc, out = _run("--no-final", "--xfault", fault)
    assert rc == 1, out
    line = [ln for ln in out.splitlines() if "step=unmap_held card=3080 FAIL" in ln]
    assert line and "export PINS the pages" in line[0], out
    summary = [ln for ln in out.splitlines() if ln.startswith("VMM-XG0 SUMMARY")]
    assert summary and "result=FAIL failed=unmap_held" in summary[0], out
    assert "release_failed=0" in summary[0], out
    assert any("step=rehold_after_remap card=3080" in ln for ln in out.splitlines()), \
        "the card continued after the soft FAIL"
    ctrl = [ln for ln in out.splitlines() if "step=unexport_control card=3080 ok" in ln]
    assert ctrl and "verdict=exports_pin" in ctrl[0] and "yield_with_8_exports_open_mib=16.0" in ctrl[0] \
        and "yield_after_dropping_them_mib=32.0" in ctrl[0], out
    cyc = [ln for ln in out.splitlines() if "step=export_cycles card=3080 ok" in ln]
    assert cyc and "cycle_yield_mean_mib=8.0" in cyc[0], out             # the staged (a) release gives back what a still-open export pins


def test_a_failed_cumemrelease_is_named_at_unmap_held():
    rc, out = _run("--no-final", "--xfault", "release-fails")
    assert rc == 1, out
    line = [ln for ln in out.splitlines() if "step=unmap_held card=3080 FAIL" in ln]
    assert line and "cuMemRelease failed" in line[0] and "kv_vmm_backing.py:757" in line[0], out
    assert "export PINS" not in line[0], out
    summary = [ln for ln in out.splitlines() if ln.startswith("VMM-XG0 SUMMARY")]
    assert summary and "release_failed=16" in summary[0], out


# the staged release: which stage gives the pinned memory back -- the first stage whose cumulative yield passes 1 MiB names yield_starts_at
@pytest.mark.parametrize("fault,first", [("export-pins", "dmabuf_fd_close"), ("pin-hold", "hold_release"), ("pin-keep", "keep_fds_close")])
def test_unmap_staged_names_the_stage_where_the_yield_starts(fault, first):
    rc, out = _run("--no-final", "--xfault", fault)
    assert rc == 1, out
    stage_lines = [ln for ln in out.splitlines() if ln.startswith("VMM-XG0 stage=")]
    names = ["hold_release", "dmabuf_fd_close", "keep_fds_close"]
    assert [ln.split()[1].split("=")[1] for ln in stage_lines] == names, out
    for i, ln in enumerate(stage_lines):                # before the starting stage nothing came back, from it on the full yield stands
        want = 0.0 if i < names.index(first) else 32.0
        assert float(ln.split("cumulative_mib=")[1].split()[0]) == want, ln
    step_line = [ln for ln in out.splitlines() if "step=unmap_staged card=3080 ok" in ln]
    assert step_line and f"yield_starts_at={first}" in step_line[0] and "total=32.0 of 32" in step_line[0], out
    summary = [ln for ln in out.splitlines() if ln.startswith("VMM-XG0 SUMMARY")]
    assert summary and "failed=unmap_held" in summary[0] and f"staged_yield_starts_at={first}" in summary[0] \
        and "staged_keep_fds_close_mib=32.0" in summary[0], out
    for s in ("rehold_after_remap", "graph_live_held", "drift_cycles_held", "teardown"):
        assert f"step={s} card=3080 ok" in out, out


def test_unmap_staged_skips_when_unmap_held_failed_on_the_release():
    rc, out = _run("--no-final", "--xfault", "release-fails")
    assert rc == 1, out
    step_line = [ln for ln in out.splitlines() if "step=unmap_staged card=3080 ok" in ln]
    assert step_line and "release_failed" in step_line[0], out
    assert not any(ln.startswith("VMM-XG0 stage=") for ln in out.splitlines()), out


def test_pin_other_keeps_the_page_pinned_through_all_three_stages():
    rc, out = _run("--no-final", "--xfault", "pin-other")
    assert rc == 1, out
    line = [ln for ln in out.splitlines() if "step=unmap_staged card=3080 FAIL" in ln]
    assert line and "only 0.0 of 32 MiB came back" in line[0] and "yield_starts_at=none" in line[0], out
    stage_lines = [ln for ln in out.splitlines() if ln.startswith("VMM-XG0 stage=")]
    assert len(stage_lines) == 3 and all("cumulative_mib=0.0" in ln for ln in stage_lines), out


# the staged per-granule release: every fault pins the released page through exactly ONE kind of open reference; the page falls free when THAT reference closes
@pytest.mark.parametrize("fault,order,drops", [
    (None, ("release", "fd", "keep"), [1, 1, 1, 1]),                              # no fault: the un-map gives the granule back right away
    ("export-pins", ("release", "keep", "fd"), [0, 0, 0, 1]),                     # only the dma-buf fd's close gives it back -- neither the hold nor the keep fds
    ("pin-hold", ("release", "fd", "keep"), [0, 1, 1, 1]),                        # only the hold's release gives it back
    ("pin-keep", ("release", "fd", "keep"), [0, 0, 0, 1]),                        # only the keep fds' close gives it back -- release and fd before it change nothing
])
def test_a_pinned_granule_falls_free_only_when_its_own_reference_closes(fault, order, drops):
    P.OPTS["importer"] = "0000:00:01.0"                      # info() names an importer even for a directly built FakeX
    env = P.FakeX("x", str(KV_PY), None, "3080", fault)
    g = env.granule()
    arena = env.new_arena(reserve=64 * g)
    arena.commit_range(0, 32 * g)
    handle = P._granule_handles(arena)[20]
    fd = env.xp.export_handle(arena, 20, handle)
    hid, _off, _length = env.xp.hold(fd)
    start = env.drv.physical()
    assert handle in env.drv.handles, "the committed granule owns a physical handle of its own"
    assert arena.decommit_span(0, 20 * g, 21 * g) == g, "the arena released exactly granule 20's handle"     # the export and the hold STAY open
    ops = {"release": lambda: env.xp.release(hid), "fd": lambda: env.xp.close_fd(fd), "keep": lambda: env.xp.close_keep(20)}
    seen = [env.drv.physical()]
    for name in order:
        ops[name]()
        seen.append(env.drv.physical())
    assert seen == [start - d * g for d in drops], seen


def test_drop_granule_releases_hold_then_closes_fd_then_keep():
    xp = _RecXp()
    env = types.SimpleNamespace(xp=xp)
    st = {"x": {"holds": {5: (7, 4096, 2 * 1024 * 1024)}, "fds": {5: 11}}}
    P._drop_granule(env, st, 5)
    assert xp.calls == [("hold", 7), ("fd", 11), ("keep", 5)], xp.calls
    assert st["x"]["holds"] == {} and st["x"]["fds"] == {}


@pytest.mark.parametrize("fault,stepname", [("no-vmm", "x_attrs"), ("graph-stall", "graph_live_held"), ("drift", "drift_cycles_held"), ("leak", "unmap_held")])
def test_g0_faults_still_fail_in_the_held_variants(fault, stepname):
    rc, out = _run("--no-final", "--xfault", fault)
    assert rc == 1 and f"step={stepname} card=3080 FAIL" in out, out


def test_the_leak_fault_breaks_the_unexport_control():
    """leak: cuMemRelease returns OK but the page is never given back -> the control CANNOT tell export-pinning from a dead un-map and must name it."""
    rc, out = _run("--no-final", "--xfault", "leak")
    assert rc == 1, out
    line = [ln for ln in out.splitlines() if "step=unexport_control card=3080 FAIL" in ln]
    assert line and "control broken" in line[0], out


def test_no_stale_write_skips_only_the_stale_checks():
    rc, out = _run("--no-final", "--no-stale-write")
    assert rc == 0 and "stale_write_isolated=skipped" in out and "stale_write_not_in_new_memory=skipped" in out, out
    rc, out = _run("--no-final", "--no-stale-write", "--xfault", "stale-alias")
    assert rc == 0, "without the stale writes the alias fault is not exercised (that is what the flag means)"


def test_an_xfault_without_dry_run_is_refused():
    r = subprocess.run([sys.executable, "-I", str(PROBE), "--kv-path", str(KV_PY), "--xfault", "export-pins"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "needs --dry-run" in r.stdout


def test_the_command_line_and_the_expected_lines_are_in_the_docstring():
    doc = PROBE.read_text()
    for needle in ("COMMAND LINES", "--importer-bdf", "--tree-python", "EXPECTED LINES", "option (a)", "/srv/flliper/htsglang-gpu/.venv/bin/python",
                   "unmap_staged", "unexport_control", "export_cycles", "yield_starts_at", "writer=owner_resource1_wc", "NOT TESTED"):
        assert needle in doc, needle


def test_the_docstring_keeps_the_graph_live_held_column_unmangled():
    """A predecessor squashed the column gap into ``graph_live_heldG0's``; the four spaces between the step name and its description must stay."""
    doc = PROBE.read_text()
    assert "graph_live_held    G0's" in doc, [ln for ln in doc.splitlines() if "graph_live_held" in ln][:2]
    assert "graph_live_heldG0" not in doc
