# SPDX-License-Identifier: Apache-2.0
"""v100_bench_t04_1110: pure-logic layer of the V100 micro bench -- stats against numpy, the exact line/step/summary formats, the Rep field builders on a FakeClock, run_reps warm separation and the no-sync guard, Reporter accounting, select_ids, the VRAM arithmetic against the spec's literal example plan, and every CLI usage error."""

from __future__ import annotations

import math
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import v100_bench_t04_1110 as B  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

SCRIPT = pathlib.Path(B.__file__).resolve()
TREE = str(SCRIPT.parents[4] / "python")


def _sub(*args):
    """The bench script in a process of its own (style of test_formhp_v100_unpin_probe_1110):
    sys.executable -I, CUDA_VISIBLE_DEVICES empty, minimal PATH. -> (rc, stdout+stderr)"""
    r = subprocess.run([sys.executable, "-I", str(SCRIPT), *args], capture_output=True, text=True,
                       timeout=240, env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                                         "CUDA_VISIBLE_DEVICES": ""})
    return r.returncode, r.stdout + r.stderr

# ---------------------------------------------------------------- stats


@pytest.mark.parametrize("vals", [[4.0], [1.0, 2.0, 3.0, 4.0], [4.0, 1.0, 3.0, 2.0, 5.0], [1.0, 2.0, 10.0],
                                  [3.5, 1.25, 7.75, 0.5, 9.0, 2.0, 6.0]])
def test_stats_matches_numpy_percentile(vals):
    s = B.stats(vals)
    assert s["n"] == len(vals)
    assert s["p50"] == pytest.approx(np.percentile(vals, 50))
    assert s["p90"] == pytest.approx(np.percentile(vals, 90))
    assert s["max"] == pytest.approx(np.percentile(vals, 100))
    assert s["min"] == pytest.approx(np.percentile(vals, 0))


def test_stats_single_and_empty():
    s = B.stats([42.0])
    assert s == dict(p50=42.0, p90=42.0, max=42.0, min=42.0, n=1)
    e = B.stats([])
    assert e["n"] == 0
    for k in ("p50", "p90", "max", "min"):
        assert math.isnan(e[k])


def test_fmt_num():
    assert B.fmt_num(1.5) == "1.5000"
    assert B.fmt_num(float("nan")) == "nan"


# ---------------------------------------------------------------- lines


def test_line_format_and_order_and_types():
    got = B.line("v100a", "ingest_wall", batch=1, ms_per_expert_p50=2.5, n=20, warm_ms=9.0)
    assert got == ("V100-BENCH card=v100a rank=3 what=ingest_wall batch=1 "
                   "ms_per_expert_p50=2.5000 n=20 warm_ms=9.0000")
    assert B.line("v100b", "move_check", bitequal=1) == "V100-BENCH card=v100b rank=4 what=move_check bitequal=1"
    assert B.line("v100a", "x", empty=None) == "V100-BENCH card=v100a rank=3 what=x"
    with pytest.raises(B.BenchError):
        B.line("v100c", "x")


def test_step_line_formats():
    assert B.step_line("preflight", "v100a", True, "import ok") == "V100-BENCH step=preflight card=v100a ok import ok"
    assert B.step_line("shm", "v100b", False, "no shm") == "V100-BENCH step=shm card=v100b FAIL no shm"
    assert B.step_line("warm", "v100a", True) == "V100-BENCH step=warm card=v100a ok"
    assert not B.step_line("warm", "v100a", True).endswith(" ")


# ------------------------------------------------------- Rep field builders


def test_kernel_fields_divides_by_batch_and_keeps_order():
    rep = B.Rep(warm_ms=10.0, ms=[20.0, 40.0], enqueue_ms=[1.0, 2.0])
    f = B.kernel_fields(rep, batch=4)
    assert list(f) == ["ms_per_expert_p50", "ms_per_expert_p90", "ms_per_expert_max", "n", "warm_ms", "enqueue_ms_p50"]
    # stats([20,40]): p50=30, inclusive p90 = 20 + 0.9*(40-20) = 38, max=40; divided by batch=4
    assert f["ms_per_expert_p50"] == pytest.approx(7.5)
    assert f["ms_per_expert_p90"] == pytest.approx(9.5)
    assert f["ms_per_expert_max"] == pytest.approx(10.0)
    assert f["n"] == 2
    assert f["warm_ms"] == pytest.approx(10.0)          # warm span raw (already one batch)
    assert f["enqueue_ms_p50"] == pytest.approx(1.5)    # enqueue is per BATCH: raw
    no_enq = B.kernel_fields(B.Rep(warm_ms=1.0, ms=[2.0], enqueue_ms=[]), batch=1)
    assert "enqueue_ms_p50" not in no_enq
    assert no_enq["ms_per_expert_p50"] == pytest.approx(2.0)


def test_bw_fields_rate_per_rep_then_percentile():
    ms = [2.0, 100.0, 101.0]
    nbytes = B.PAYLOAD_BYTES
    rep = B.Rep(warm_ms=3.0, ms=list(ms), enqueue_ms=[])
    f = B.bw_fields(rep, nbytes)
    assert list(f) == ["gbps_p50", "gbps_p90", "gbps_min", "n", "warm_ms"]
    # definition implemented: rate FIRST per rep, percentiles over the rate list
    rates = sorted(B.PAYLOAD_BYTES / (m * 1e-3) / 1e9 for m in ms)          # independent recompute
    assert f["gbps_p50"] == pytest.approx(rates[1])                          # median of rates
    expected_p90 = rates[1] + 0.8 * (rates[2] - rates[1])                    # linear interp at h=(3-1)*0.9
    assert f["gbps_p90"] == pytest.approx(expected_p90)
    assert f["gbps_min"] == pytest.approx(rates[0])                          # rate of the SLOWEST rep
    assert f["n"] == 3
    assert f["warm_ms"] == pytest.approx(3.0)
    # NOT the rate of the interpolated span: rate(p90 ms) would be ~0.02743
    p90_ms = ms[1] + 0.8 * (ms[2] - ms[1])
    rate_of_p90_ms = nbytes / (p90_ms * 1e-3) / 1e9
    assert abs(f["gbps_p90"] - rate_of_p90_ms) > 1e-3


# ---------------------------------------------------------------- run_reps


def test_run_reps_warm_separated_and_call_count():
    calls = []
    rep = B.run_reps(lambda: B.FakeClock([10.0, 20.0, 30.0, 40.0]), lambda: calls.append(1), reps=3, warm=1)
    assert len(calls) == 4                              # warm + reps
    assert rep.warm_ms == pytest.approx(10.0)
    assert rep.ms == [pytest.approx(20.0), pytest.approx(30.0), pytest.approx(40.0)]
    assert len(rep.enqueue_ms) == 3                     # aligned with ms, warm excluded


def test_run_reps_sync_guard_raises_for_no_sync_clock():
    def fn():
        with B.SyncGuard():
            B.fake_sync()
    with pytest.raises(B.BenchError):
        B.run_reps(lambda: B.FakeClock([1.0, 2.0, 3.0]), fn, reps=2, warm=1)


def test_run_reps_wall_clock_tolerates_sync():
    def fn():
        B.fake_sync()
    rep = B.run_reps(B.WallClock, fn, reps=3, warm=1)
    assert B.WallClock.no_sync is False
    assert len(rep.ms) == 3


def test_run_reps_rejects_bad_reps_and_short_clock():
    with pytest.raises(B.BenchUsage):
        B.run_reps(B.WallClock, lambda: None, reps=0)
    with pytest.raises(B.BenchError):                   # clock collected 2 spans for warm+reps=4
        B.run_reps(lambda: B.FakeClock([1.0, 2.0]), lambda: None, reps=3, warm=1)


# ---------------------------------------------------------------- Reporter


def _reporter():
    rec: list = []

    def sink(text, flush=True):
        rec.append(text)
    return B.Reporter("v100a", print_fn=sink), rec


def test_reporter_pass_path_summary_and_final():
    r, rec = _reporter()
    r.step("preflight", True, "fine")
    assert len(rec) == 1                                # printed immediately
    r.measured(B.line("v100a", "ingest_wall", batch=1, ms_per_expert_p50=2.5))
    r.measured(B.line("v100a", "h2d_pinned", batch=16, bytes=16))
    got = r.summary("v100a")
    assert got == ("V100-BENCH SUMMARY card=v100a rank=3 bdf=0000:14:00.0 result=PASS failed=- lines=2 rc=0")
    assert r.final(B.EXIT_PASS) == ["V100-BENCH RESULT PASS", "V100-BENCH EXIT 0"]
    assert rec[-2:] == ["V100-BENCH RESULT PASS", "V100-BENCH EXIT 0"]


def test_reporter_fail_path_failed_list_and_rc():
    r, _ = _reporter()
    r.step("warm", False, "slow")
    r.step("twin-check", False, "mismatch")
    r.step("shm", True)
    got = r.summary("v100a")
    assert got == ("V100-BENCH SUMMARY card=v100a rank=3 bdf=0000:14:00.0 result=FAIL failed=warm,twin-check lines=0 rc=1")
    assert r.final(B.EXIT_FAIL) == ["V100-BENCH RESULT FAIL", "V100-BENCH EXIT 1"]
    assert r.final(B.EXIT_NOSTART)[1] == "V100-BENCH EXIT 2"


# ------------------------------------------------------------- select_ids


def test_select_ids_held_then_landing():
    mask = [False, False, False] + [True] * 131 + [False]
    held, land = B.select_ids(mask)
    assert held == list(range(3, 67))
    assert len(held) == 64
    assert land == list(range(67, 133))
    assert len(land) == 66
    assert held[0] == 3 and land[-1] == 132


def test_select_ids_not_enough_names_numbers():
    mask = [True] * 100
    with pytest.raises(B.BenchError) as ei:
        B.select_ids(mask)
    msg = str(ei.value)
    assert "select:" in msg and "100" in msg and "130" in msg


# ------------------------------------------------------------------ vram


PLAN = dict(slots=512, arena=353900544, workspace=78643200, prefill=17971200, decode=1029248,
            tables=34816, graphs=1310720, context=416284672, total=869174400)


def test_vram_need_arithmetic_against_literal_plan():
    need = B.vram_need(PLAN)
    assert need["arena"] == 353900544 and need["context"] == 416284672
    assert need["dev_payloads"] == 64 * 2764992 == 176959488
    assert need["export_out"] == 176959488
    assert need["h2d_target"] == max(176959488, 256 * 1048576) == 268435456
    assert need["temporaries"] == 160 * 1048576 == 167772160
    # hand-computed sum before margin (independent literals):
    before = 869174400 + 176959488 + 176959488 + 268435456 + 167772160
    assert before == 1659300992
    assert need["margin"] == before * 25 // 100 == 414825248
    assert need["need_bytes"] == before + need["margin"] == 2074126240
    # ceil(2074126240 / 1048576): 1978 MiB = 2074083328 falls short -> 1979
    assert need["need_mib"] == 1979
    assert need["need_bytes"] <= 1979 * 1048576 and need["need_bytes"] > 1978 * 1048576


def test_vram_need_custom_payload_count_and_big_block():
    need = B.vram_need(PLAN, n_payloads=8, big_mib=64)
    assert need["dev_payloads"] == 8 * 2764992
    assert need["h2d_target"] == max(8 * 2764992, 64 * 1048576) == 67108864


def test_vram_line_exact():
    need = B.vram_need(PLAN)
    got = B.vram_line("v100a", need)
    assert got == ("V100-BENCH step=vram card=v100a need_mib=1979 "
                   "(arena=353900544 workspace=78643200 prefill=17971200 decode=1029248 "
                   "context=416284672 dev_payloads=176959488 export_out=176959488 "
                   "h2d_target=268435456 temporaries=167772160 margin=414825248)")


# -------------------------------------------------------------------- CLI


def test_parser_defaults():
    ns = B.parse([])
    assert ns.layer == 0 and ns.held == 64 and ns.spare == 64 and ns.slab == 64
    assert ns.batches == [1, 16, 64]
    assert ns.reps == {1: 20, 16: 10, 64: 5}
    assert ns.big_mib == 256 and ns.total_s == pytest.approx(900.0)
    assert ns.only is None and ns.with_launch is False and ns.dry_run is False
    assert ns.card is None and ns.bdf is None and ns.tree_python is None
    assert ns.ckpt == B.DEFAULT_CKPT


def test_parser_overrides():
    ns = B.parse(["--card", "v100b", "--bdf", "0000:5e:00.0", "--only", "a,c,d",
                  "--batches", "2,8", "--reps", "9,4", "--dry-run", "--with-launch"])
    assert ns.card == "v100b" and ns.bdf == "0000:5e:00.0"
    assert ns.only == ["a", "c", "d"]
    assert ns.batches == [2, 8] and ns.reps == {2: 9, 8: 4}
    assert ns.dry_run is True and ns.with_launch is True


def test_parser_usage_errors_exit_2():
    assert issubclass(B.BenchUsage, B.BenchError) and B.BenchUsage.exit_code == 2
    for argv in (["--card", "v100c"],                                  # unknown card
                 ["--batches", "1,16", "--reps", "20"],                # length mismatch
                 ["--spare", "8", "--batches", "16", "--reps", "10"],  # batch > spare
                 ["--batches", "1,x", "--reps", "20,10"],              # non-integer
                 ["--only", "x"],                                      # bad part token
                 ["--held", "0"]):
        with pytest.raises(B.BenchUsage):
            B.parse(argv)


# ------------------------------------------------------------ S2: guard wiring


def test_guard_wraps_fn_in_enter_exit_order():
    log: list = []

    class _Ctx:
        def __enter__(self):
            log.append("enter")
            return self

        def __exit__(self, *exc):
            log.append("exit")
            return False

    class GuardClock(B.FakeClock):
        def guard(self):
            return _Ctx()

    def fn():
        log.append("fn")

    rep = B.run_reps(lambda: GuardClock([1.0, 2.0, 3.0, 4.0]), fn, reps=3, warm=1)
    assert log == ["enter", "fn", "exit"] * 4          # guard around EVERY call, warm included
    assert len(rep.ms) == 3


def test_runtime_error_inside_span_becomes_bench_error():
    def fn():
        raise RuntimeError("boom: sync detected")
    with pytest.raises(B.BenchError) as ei:
        B.run_reps(B.WallClock, fn, reps=2)
    assert "boom: sync detected" in str(ei.value)


# ------------------------------------------------------------- S2: CPU helpers


def test_check_paths_with_tmp_tree(tmp_path):
    tree = tmp_path / "py"
    moe = tree / "flliper" / "srt" / "layers" / "moe"
    (moe / "formhp_v100_container").mkdir(parents=True)
    for name in ("formhp_v100_experts.py", "formhp_arena_1cat.py"):
        (moe / name).write_text("")
    (moe / "formhp_v100_container" / "v100_rank.py").write_text("")
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    (ckpt / "model.safetensors.index.json").write_text("{}")
    ns = B.parse(["--tree-python", str(tree), "--ckpt", str(ckpt)])
    checks = dict((w, ok) for w, ok, _m in B.check_paths(ns))
    assert checks == {"tree": True, "experts": True, "arena": True, "rank": True,
                      "config": True, "index": True}
    (ckpt / "config.json").unlink()
    checks = dict((w, ok) for w, ok, _m in B.check_paths(ns))
    assert checks["config"] is False and checks["index"] is True


def test_shm_check_small_ok_and_absurd_fails():
    st = os.statvfs("/dev/shm")
    free = st.f_bavail * st.f_bsize
    ok, msg = B.shm_check(1 << 20)
    assert ok == (free >= (1 << 20) + B.SHM_RESERVE_BYTES), msg   # env-fair expectation
    bad_ok, bad_msg = B.shm_check(1 << 60)
    assert bad_ok is False and str(1 << 60) in bad_msg


def test_expected_lines_counts_and_only_filter():
    ns = B.parse([])
    items = B.expected_lines(ns, "v100a")
    assert len(items) == 27                        # 4x3 + 2x3 + (2x3+1) + 2 measured lines
    assert items[0] == "what=ingest_wall batch=1"
    assert items[-2:] == ["what=move_home batch=1", "what=move_check"]
    only_a = B.expected_lines(B.parse(["--only", "a"]), "v100b")
    assert len(only_a) == 12 and all(i.startswith("what=ingest_") for i in only_a)
    only_bd = B.expected_lines(B.parse(["--only", "b,d"]), "v100a")
    assert len(only_bd) == 8 and only_bd[0] == "what=export_wall batch=1"


def test_estimate_runtime_monotone_in_reps_and_big_mib():
    base = B.estimate_runtime_s(B.parse([]))
    more_reps = B.estimate_runtime_s(B.parse(["--reps", "40,20,10"]))
    bigger_big = B.estimate_runtime_s(B.parse(["--big-mib", "512"]))
    assert base < more_reps and base < bigger_big
    assert base > B.FIXED_SETUP_S                  # work+slack on top of the fixed part


def test_main_usage_error_returns_2(capsys):
    rc = B.main(["--card", "v100c"])
    out = capsys.readouterr().out
    assert rc == 2
    assert "V100-BENCH RESULT FAIL usage:" in out
    assert "V100-BENCH EXIT 2" in out


# ------------------------------------------------------- S2: dry-run subprocess


def test_dry_run_small_grid_subprocess_passes():
    if not os.path.isdir(B.DEFAULT_CKPT):
        pytest.skip("checkpoint not on this box")     # runs on the rig, skips on the test box
    rc, out = _sub("--dry-run", "--tree-python", TREE, "--batches", "1,2", "--reps", "2,2",
                   "--spare", "8", "--held", "8")
    lines = out.strip().splitlines()
    assert rc == 0, out
    assert lines[-2:] == ["V100-BENCH RESULT PASS", "V100-BENCH EXIT 0"]
    assert " FAIL " not in out
    for card, rank in (("v100a", "3"), ("v100b", "4")):
        for step in ("preflight", "import", "ckpt", "select", "payload", "shm"):
            assert "step=%s card=%s ok" % (step, card) in out
        assert "rank=%s" % rank in out
    assert "payload" in out and "bytes=2764992" in out
    ns = B.parse(["--batches", "1,2", "--reps", "2,2", "--spare", "8", "--held", "8"])
    items = B.expected_lines(ns, "v100a")
    assert len(items) == 19                        # 4x2 + 2x2 + (2x2+1) + 2
    for item in items:
        assert ("%s expect %s" % (B.TAG, item)) in out
    assert out.count("expect what=") == 2 * len(items)      # both cards
    assert out.count("expect runtime_s=") == 2      # the runtime line is per card too
    assert lines[-3].startswith("V100-BENCH expect runtime_s=") and "cards=2 mib=" in lines[-3]


def test_dry_run_full_defaults_subprocess():
    if not os.path.isdir(B.DEFAULT_CKPT):
        pytest.skip("checkpoint not on this box")     # runs on the rig, skips on the test box
    rc, out = _sub("--dry-run", "--tree-python", TREE)
    assert rc == 0, out
    import re
    m = re.search(r"step=vram card=v100a need_mib=(\d+) ", out)
    assert m and int(m.group(1)) >= 1900           # spec example lands at 1979
    assert "need_mib=" in out and "bytes=2764992" in out


def test_dry_run_missing_ckpt_fails_cleanly(tmp_path):
    ck = tmp_path / "ckpt-empty"
    ck.mkdir()                                       # empty dir: exists, but no config.json/index
    rc, out = _sub("--dry-run", "--tree-python", TREE, "--ckpt", str(ck),
                   "--held", "4", "--spare", "4", "--batches", "1", "--reps", "2")
    assert rc == 1, out
    assert "step=preflight card=v100a FAIL" in out
    assert "step=ckpt card=v100a FAIL" in out
    assert "V100-BENCH RESULT FAIL" in out and "V100-BENCH EXIT 1" in out
    assert "Traceback" not in out                  # clean FAIL lines, no traceback
