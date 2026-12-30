# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222: the heat dump writes the DECODE-only counts beside it (``formhp-heat-decode.json``).

The heat file keeps the prefill windows (residency-1109: ``mark_prefill`` books them apart, ``decode_counts()`` takes them out -- for
FORMHP-RESIDENCY only). In 9daa13d28b's operation 38 % of the dump's lookups were prefill (3.9 M of 10.3 M), and taking them out flat
failed the boot's own decode-only obergrenze_pct (96.7 % vs 85.7 %): the decode share of the 32 coldest 5090 cells could only be bounded,
not read. CPU only."""

import json
import os

import numpy as np

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

from flliper.srt.layers.moe import formhp_swap_cascade as sc


def _recorder(tmp_path):
    rec = sc.HeatRecorder(2, 4, path=str(tmp_path / "formhp-heat-live.json"))
    rec.add(0, np.array([50.0, 10.0, 0.0, 1.0]))       # decode
    rec.add(0, np.array([0.0, 100.0, 40.0, 0.0]))      # a prefill window: add() (the heat file) + mark_prefill()
    rec.mark_prefill(0, np.array([0.0, 100.0, 40.0, 0.0]))
    rec.add(1, np.array([0.0, 0.0, 7.0, 3.0]))         # decode
    return rec


def test_the_dump_writes_the_decode_counts_beside_the_heat_file(tmp_path):
    rec = _recorder(tmp_path)
    p = rec.dump()
    heat = json.load(open(p))
    dec_path = tmp_path / sc.DECODE_FILE
    dec = json.load(open(dec_path))
    meta = json.load(open(f"{dec_path}.meta.json"))
    assert dec == {"0": [50.0, 10.0, 0.0, 1.0], "1": [0.0, 0.0, 7.0, 3.0]}           # the prefill window is out, no tie-break
    assert round(heat["0"][1]) == 110 and round(heat["0"][2]) == 40                  # the heat file unchanged: prefill in it
    assert meta["schema"] == sc.DECODE_SCHEMA and meta["decode_lookups"] == 71.0 and meta["prefill_lookups"] == 140.0
    assert not any(n.startswith(sc.DECODE_FILE + ".tmp") for n in os.listdir(tmp_path))  # atomic replace, nothing left behind


def test_mutant_a_decode_file_from_the_raw_counts_carries_the_prefill(tmp_path, monkeypatch):
    """MUTANT (the decode file written from the heat counts, the prefill windows not taken out): the test above catches it -- the
    prefill-hot cells (0,1) and (0,2) carry their window."""
    rec = _recorder(tmp_path)
    monkeypatch.setattr(rec, "prefill_acc", np.zeros_like(rec.prefill_acc))
    rec.dump()
    dec = json.load(open(tmp_path / sc.DECODE_FILE))
    assert dec["0"] != [50.0, 10.0, 0.0, 1.0] and dec["0"][1] == 110.0 and dec["0"][2] == 40.0


def test_a_failing_decode_file_never_fails_the_heat_dump(tmp_path, monkeypatch, caplog):
    rec = _recorder(tmp_path)

    def boom(path):
        raise OSError("disk full")

    monkeypatch.setattr(rec, "dump_decode", boom)
    p = rec.dump()
    assert p and os.path.exists(p) and rec.dumps == 1
    assert any("decode dump" in r.getMessage() and "disk full" in r.getMessage() for r in caplog.records)
