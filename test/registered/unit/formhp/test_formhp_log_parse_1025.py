# SPDX-License-Identifier: Apache-2.0
"""Falsifier for devtools/formhp_log_parse.py (spec 6 WP13 log parser).

Runs the stdlib parser on a SYNTHETIC boot log built from the real emitter,
salted with the traps the logindex design names: prose mentions of the
marker (#995), a malformed line, a duplicate round, non-ASCII bytes, and a
log with no round line at all (an answer, not a failure). Also pins the
parser's key mirror against the emitter so the two cannot drift.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import importlib.util
import json
import os
import pathlib

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_instruments as fi

_PARSER = pathlib.Path(__file__).resolve().parents[4] / "devtools" / "formhp_log_parse.py"
_spec = importlib.util.spec_from_file_location("formhp_log_parse", _PARSER)
lp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lp)


def test_mirror_matches_emitter():
    assert lp.ROUND_KEYS == fi.ROUND_KEYS
    assert tuple(lp.VERDICTS) == tuple(fi.VERDICTS)
    assert lp.COLD_KILL_PER_LAYER == fi.COLD_KILL_PER_LAYER
    assert lp.ROUND_PREFIX.decode() == fi.ROUND_PREFIX


def _write_log(tmp_path, rounds, extra=()):
    lines = ["boot start", "INFO unrelated line with round=3 and cold_total=9"]
    for r in rounds:
        lines.append("[TP0] INFO " + r)
        lines.append("INFO decode batch bs=1 tok/s 99.0")
    lines.extend(extra)
    p = tmp_path / "boot.log"
    p.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return str(p)


def test_synthetic_log_aggregates(tmp_path):
    # 3 genuine rounds: mean cold 1, 2 (with an overflow layer), 5 (COLD_KILL)
    c1 = [1] * 48
    c2 = [2] * 48
    c2[4] = 8
    c3 = [5] * 48
    rounds = [
        fi.round_line(0, c1, [0.1], [0.2]),
        fi.round_line(1, c2, [0.3], [0.4], overflow_layers=[4], swap_bytes=2048),
        fi.round_line(2, c3, [0.5], [0.6], swap_bytes=1024),
    ]
    prose = [
        "WARN the FORMHP-ROUND line is emitted once per round",
        "see FORMHP-ROUND: counts",
    ]
    malformed = "INFO FORMHP-ROUND round=9 layers=48 cold_total=oops"
    dup = "INFO " + rounds[0]
    path = _write_log(tmp_path, rounds, prose + [malformed, dup])
    s = lp.parse_log(path)
    assert s["n_genuine"] == 4  # three + the duplicate of round 0
    assert s["n_prose_mentions"] == 2
    assert s["n_malformed"] == 1 and s["malformed"][0]["line_no"] > 1
    assert "oops" in s["malformed"][0]["sample"] or "non-numeric" in s["malformed"][0]["reason"]
    assert s["duplicate_rounds"] == [0]
    assert s["verdict_counts"] == {"OK": 2, "WINDOW_OVERFLOW": 1, "COLD_KILL": 1}
    assert s["ingest_complete"] is True
    assert s["bytes_read"] == os.path.getsize(path)
    # (48 + 48*2+6 + 48*5 + 48) / (4*48)
    want = (48 + (96 + 6) + 240 + 48) / (4 * 48)
    assert s["cold_per_layer_mean"] == pytest.approx(want)
    assert "4 rounds" in s["cold_per_layer_mean_denominator"]
    assert s["cold_max_seen"] == 8 and s["overflow_rounds"] == 1
    assert s["swap_bytes_total"] == 3072 and s["swap_rounds"] == 2
    assert s["swap_bytes_max_round"] == 2048
    assert s["cold_kill_aggregate"] is False  # mean 1.9 < 4.1
    assert s["cold_count_histogram"]["8"] == 1
    assert sum(s["cold_count_histogram"].values()) == 4 * 48
    assert s["cold_per_layer_mean_by_layer"][4] == pytest.approx((1 + 8 + 5 + 1) / 4)
    # c estimate: mean unique cold per layer / (0.9 * 4 rows * 10 experts)
    assert s["c_estimate"] == pytest.approx(want / 36.0)


def test_kill_aggregate_trips_above_the_spec_line(tmp_path):
    rounds = [fi.round_line(i, [5] * 48) for i in range(3)]
    s = lp.parse_log(_write_log(tmp_path, rounds))
    assert s["cold_per_layer_mean"] == pytest.approx(5.0)
    assert s["cold_kill_aggregate"] is True


def test_zero_round_log_is_an_answer(tmp_path):
    path = _write_log(tmp_path, [], ["the FORMHP-ROUND marker is mentioned here"])
    s = lp.parse_log(path)
    assert s["n_genuine"] == 0 and s["n_prose_mentions"] == 1
    assert s["cold_kill_aggregate"] is None and "complete ingest" in s["note"]


def test_non_utf8_and_cli(tmp_path, capsys):
    p = tmp_path / "b.log"
    p.write_bytes(b"\xff\xfe junk\n" + fi.round_line(0, [1] * 48).encode() + b"\n")
    out_json = tmp_path / "out.json"
    assert lp.main([str(p), "--json-out", str(out_json)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["n_genuine"] == 1
    assert json.loads(out_json.read_text())["n_genuine"] == 1
    assert lp.main([str(tmp_path / "missing.log")]) == 2


def test_parser_agrees_with_the_emitter_parser(tmp_path):
    line = fi.round_line(4, [0, 1, 2, 3] * 12, [0.2, 0.4], [0.1], [3], 77)
    ours = fi.parse_round_line(line)
    theirs = lp._parse_fields(line[len(fi.ROUND_PREFIX):].strip())
    for k in fi.ROUND_KEYS:
        assert ours[k] == theirs[k], k
