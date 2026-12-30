# SPDX-License-Identifier: Apache-2.0
"""LA14: the evidence script devtools/formhp_v100_rank_boot_zeigt.py counts, in a D log, what proves the V100 ranks came up as ranks of the world. FAKE logs: a good boot passes every check,
the LA13A boot form (lean peer lines, no TP3/TP4, no reply) fails the named ones, an unreadable log is rc 2. CPU only, never -n."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = pathlib.Path(__file__).resolve()
while ROOT.name != "test" and ROOT != ROOT.parent:
    ROOT = ROOT.parent
SCRIPT = ROOT.parent / "devtools" / "formhp_v100_rank_boot_zeigt.py"
spec = importlib.util.spec_from_file_location("zeigt_script", SCRIPT)
Z = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Z)


def _good():
    L = []
    for r, sec in ((0, 0), (1, 0), (2, 1), (3, 3), (4, 3)):
        L.append(f"[2026-11-15 12:00:{sec:02d} TP{r}] Init torch distributed rank={r}")
    L.append("[2026-11-15 12:02:00 TP3] FORMHP-PF2B-STAGE MEMBER REPLY rank=3 card=v100a -> /dev/shm/x.json (pf2b_stage=1 pf2b_owner=1 pf2b_end2=1 stage_compute=1)")
    L.append("[2026-11-15 12:02:00 TP4] FORMHP-PF2B-STAGE MEMBER REPLY rank=4 card=v100b -> /dev/shm/y.json (pf2b_stage=1 pf2b_owner=1 pf2b_end2=1 stage_compute=1)")
    L.append("[2026-11-15 12:02:01 TP0] FORMHP-PF2B-QSA CAPABLE v100=v100a,v100b not_capable=[]")
    L.append("[2026-11-15 12:05:00 TP3] FORMHP-PEERGRAPH rank=3 seat=2 rounds=10 x=1 rows_served=80 served_rounds=10 expert_lookups=0 lookups_per_round=0.0")
    L.append("[2026-11-15 12:06:00 TP3] FORMHP-PEERGRAPH rank=3 seat=2 rounds=900 x=1 rows_served=7200 served_rounds=900 expert_lookups=345600 lookups_per_round=384.0")
    L.append("[2026-11-15 12:06:00 TP4] FORMHP-PEERGRAPH rank=4 seat=3 rounds=900 x=1 rows_served=7200 served_rounds=900 expert_lookups=69120 lookups_per_round=76.8")
    return L


def _verdicts(lines, **kw):
    return {n: v for n, v, _d in Z.analyse(lines, **kw)}


def test_a_good_boot_passes_every_check():
    assert set(_verdicts(_good()).values()) == {"PASS"}


def test_the_last_peergraph_line_counts_not_the_first():
    lines = [x for x in _good() if "rank=3 seat=2 rounds=900" not in x]          # only the zero-lookups line of rank 3 is left
    assert _verdicts(lines)["expert-lookups"] == "FAIL"


def test_the_lean_peer_form_fails_the_named_checks():
    lines = ["[v100rank 09:44:30] V100-LEAN TMS dir=x", "V100-RANK entry tp_rank=3", "[v100peer 09:44:32] rank 3 waiting", "FORMHP-SCHEDULER-RANK rank 3 profile sm70 runner x"]
    lines += [x for x in _good() if " TP3]" not in x and " TP4]" not in x]
    v = _verdicts(lines)
    assert v["no-lean-peer"] == "FAIL" and v["tp-lines"] == "FAIL" and v["start-window"] == "NO-DATA"
    detail = {n: d for n, _v, d in Z.analyse(lines)}
    assert detail["no-lean-peer"].startswith("4 line(s)")


def test_a_late_member_start_fails_the_window():
    lines = [x.replace("12:00:03 TP4", "12:09:30 TP4") for x in _good()]
    assert _verdicts(lines, window_s=120.0)["start-window"] == "FAIL"
    assert _verdicts(lines, window_s=900.0)["start-window"] == "PASS"


def test_no_reply_for_the_v100_cards_fails_qsa():
    lines = _good() + ["[2026-11-15 12:02:02 TP0] FORMHP-PF2B-STAGES STAGE-CARDS no stage on v100a(no reply),v100b(no reply) (was -)"]
    assert _verdicts(lines)["qsa-capable"] == "FAIL"


def test_the_main_returns_0_1_2(tmp_path, capsys):
    good = tmp_path / "good.log"
    good.write_text("\n".join(_good()))
    bad = tmp_path / "bad.log"
    bad.write_text("[v100rank 1] x\n")
    assert Z.main([str(good)]) == 0
    assert Z.main([str(bad)]) == 1
    assert Z.main([str(tmp_path / "nope.log")]) == 2
    assert "no-lean-peer" in capsys.readouterr().out
