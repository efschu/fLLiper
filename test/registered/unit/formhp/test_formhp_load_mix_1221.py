# SPDX-License-Identifier: Apache-2.0
"""cauto (the width is weighed): formhp_load_mix arms only on the Form B host, copies
the scheduler's own counters (prefill tokens, generated tokens, prefill / decode gpu ms, decode rounds, the width), writes them beside the
heat dump as one entry per boot (merged, the newest MAX_BOOTS kept, atomic), the launch reads the sum; no file / a broken file: the measured
mix of 21.12., named; a reporter gone writes nothing; the heat dump calls the writer and the MetricsReporter arms it.
MUTANT caught: a writer that replaces the other boots' entries instead of merging. CPU only."""
from __future__ import annotations

import inspect
import json
import os
import textwrap
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_load_mix as lm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Reporter:
    """A MetricsReporter stand-in (a plain class: weakly referable like the real one)."""

    def __init__(self, p, g, rank, width):
        self.tp_rank, self.prefill_tokens_total, self.gen_tokens_total = rank, p, g
        self.rank_prefill_log = types.SimpleNamespace(cum={"gpu_ms": 1234.56})
        self.decode_round_log = types.SimpleNamespace(cum_gpu_ms=789.01, cum_rounds=42)
        self.scheduler = types.SimpleNamespace(server_args=types.SimpleNamespace(chunked_prefill_size=width))


def _reporter(p=1000, g=100, rank=0, width=8192):
    return _Reporter(p, g, rank, width)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    saved = dict(lm._ARM)
    yield
    lm._ARM.clear()
    lm._ARM.update(saved)


def test_it_arms_only_on_the_form_b_host(monkeypatch):
    assert not lm.arm(_reporter(rank=1))
    monkeypatch.setenv("FLLIPER_FORMHP", "0")
    assert not lm.arm(_reporter())
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    r = _reporter()
    assert lm.arm(r) and lm._ARM["width"] == 8192


def test_the_snapshot_carries_the_boot_plans_predicted_window(monkeypatch):
    from flliper.srt import formhp_construct as fc

    r = _reporter()
    lm.arm(r)
    plan = types.SimpleNamespace(layer_plan=types.SimpleNamespace(metrics={"after_max_branch_us": 4234.84}))
    monkeypatch.setattr(fc, "get_process_boot", lambda: (plan, "host"))
    assert lm.snapshot()["window_us"] == 4234.8
    monkeypatch.setattr(fc, "get_process_boot", lambda: None)
    assert lm.snapshot()["window_us"] is None


def test_the_snapshot_copies_the_schedulers_counters():
    r = _reporter(p=5000, g=400)
    lm.arm(r)
    s = lm.snapshot()
    assert (s["prefill_tokens"], s["gen_tokens"], s["prefill_ms"], s["decode_ms"], s["decode_rounds"], s["width"]) == \
        (5000, 400, 1234.6, 789.0, 42, 8192)


def _writes_one_entry_per_boot_and_the_launch_reads_the_sum(tmp_path) -> None:
    heat = tmp_path / "formhp-heat-live.json"
    r1 = _reporter(p=900, g=100)
    lm.arm(r1)
    lm._ARM["key"] = "boot-a"
    assert lm.dump_beside(str(heat)) == str(tmp_path / lm.FILE)
    r1.prefill_tokens_total, r1.gen_tokens_total = 1800, 200        # the same boot later: its entry is updated, not added
    lm.dump_beside(str(heat))
    r2 = _reporter(p=100, g=50, width=4096)
    lm.arm(r2)
    lm._ARM["key"] = "boot-b"
    lm.dump_beside(str(heat))
    d = json.loads((tmp_path / lm.FILE).read_text())
    assert d["schema"] == lm.SCHEMA and sorted(d["boots"]) == ["boot-a", "boot-b"]
    mix = lm.read(str(tmp_path))
    assert (mix.prefill_tokens, mix.gen_tokens, mix.boots) == (1900, 250, 2) and abs(mix.ratio - 7.6) < 1e-9 and lm.FILE in mix.how


def test_it_writes_one_entry_per_boot_and_the_launch_reads_the_sum(tmp_path):
    _writes_one_entry_per_boot_and_the_launch_reads_the_sum(tmp_path)


def test_the_newest_boots_are_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(lm, "MAX_BOOTS", 3)
    heat = tmp_path / "h.json"
    alive = []                                       # the reporters live as long as their boots (the arm holds them weakly)
    for i in range(5):
        alive.append(_reporter(p=10 * (i + 1), g=1))
        lm.arm(alive[-1])
        lm._ARM["key"] = f"b{i}"
        lm.dump_beside(str(heat))
    assert sorted(json.loads((tmp_path / lm.FILE).read_text())["boots"]) == ["b2", "b3", "b4"]


def test_no_file_or_a_broken_file_is_the_measured_mix_of_21_12(tmp_path):
    mix = lm.read(str(tmp_path))
    assert (mix.prefill_tokens, mix.gen_tokens, mix.boots, mix.how) == (*lm.MEASURED_MIX, 0, lm.MEASURED_MIX_HOW)
    (tmp_path / lm.FILE).write_text("{not json")
    assert lm.read(str(tmp_path)).how == lm.MEASURED_MIX_HOW


def test_a_reporter_gone_writes_nothing(tmp_path):
    r = _reporter()
    lm.arm(r)
    del r
    assert lm.snapshot() is None and lm.dump_beside(str(tmp_path / "h.json")) == ""


def test_the_heat_dump_writes_it_and_the_reporter_arms_it():
    from flliper.srt.layers.moe import formhp_swap_cascade as sc
    from flliper.srt.managers.scheduler_components import metrics_reporter as mrmod

    assert "_flm.dump_beside(path)" in inspect.getsource(sc.HeatRecorder._dump_load_mix)      # (called by the dump whether the heat file changes hands or not: test_formhp_heat_file_1223)
    assert "_flm.arm(self)" in inspect.getsource(mrmod)


def test_mutant_a_writer_that_replaces_the_other_boots_is_caught(tmp_path, monkeypatch):
    src = textwrap.dedent(inspect.getsource(lm.dump_beside))
    old = 'd["boots"][str(_ARM["key"])] = snap'
    assert src.count(old) == 1
    ns = dict(lm.__dict__)
    exec(src.replace(old, 'd["boots"] = {str(_ARM["key"]): snap}'), ns)
    monkeypatch.setattr(lm, "dump_beside", ns["dump_beside"])
    with pytest.raises(AssertionError):
        _writes_one_entry_per_boot_and_the_launch_reads_the_sum(tmp_path)
