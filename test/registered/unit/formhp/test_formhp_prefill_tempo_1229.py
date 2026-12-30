# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PREFILL-TEMPO: what computing so many tokens takes, by the server's own prompts -- of this start, and right behind it of the last ones."""
import json
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_boot_measure as B  # noqa: E402
from flliper.srt import formhp_prefill_tempo as T  # noqa: E402
from flliper.srt import formhp_round_side as RS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def store(monkeypatch, tmp_path):
    path = str(tmp_path / "m.json")
    monkeypatch.setenv("FLLIPER_FORMHP_BOOT_MEASURE_FILE", path)
    monkeypatch.setattr(RS, "_on", False)                                          # (who notes something writes it himself, at once)
    T._reset_for_tests(), B._PEND_TOOK.clear()
    yield path
    T._reset_for_tests(), B._PEND_TOOK.clear(), B._ACTIVE.clear()


def _start(boot):
    """Another start of the same server."""
    T._reset_for_tests()
    B.arm("k", chunk_rows=8192, boot=boot, model="m", card_total_mib=32607)
    return T.arm()


def test_nobody_has_measured_anything_yet():
    assert T.seconds(10_000) is None
    T.note(100, 1.0)                                                               # (some tokens behind a cached prompt: no word about thousands)
    T.note(5_000, 0.0)
    assert T.seconds(10_000) is None


def test_between_two_sizes_and_beyond_them():
    for _ in range(3):
        T.note(10_000, 4.0), T.note(100_000, 23.0)
    assert T.seconds(10_000) == pytest.approx(4.0) and T.seconds(100_000) == pytest.approx(23.0)
    assert T.seconds(55_000) == pytest.approx(13.5) and T.seconds(5_000) == pytest.approx(2.0) and T.seconds(400_000) == pytest.approx(92.0) and T.seconds(0) == 0.0


def test_the_middle_one_of_the_last_prompts_of_a_size_counts():
    for s in (4.0, 60.0, 4.2, 3.8):                                                # (one of them stood behind others' prompts)
        T.note(10_000, s)
    assert T.seconds(10_000) == pytest.approx(4.2)
    for _ in range(T.KEEP):                                                        # a server that has become faster
        T.note(12_000, 2.4)
    assert T.seconds(10_000) == pytest.approx(2.0)


def test_right_behind_a_start_the_last_one_counts(store):
    """Then every conversation is on the disk, and no prompt has been computed yet."""
    assert _start("b1") == 0
    for _ in range(3):
        T.note(10_000, 4.0), T.note(100_000, 23.0)
    assert set(json.load(open(store))["k"]["prefill"]["b1"]["by"]) == {"14", "17"}
    assert _start("b2") == 2 and T.seconds(100_000) == pytest.approx(23.0)
    T.note(100_000, 90.0), T.note(100_000, 80.0)                                   # the first prompts of a start compile their kernels: not yet
    assert T.seconds(100_000) == pytest.approx(23.0)
    T.note(100_000, 20.0), T.note(100_000, 20.0), T.note(100_000, 20.0)
    assert T.seconds(100_000) == pytest.approx(20.0) and T.seconds(10_000) == pytest.approx(4.0)
    assert _start("b3") == 2 and T.seconds(100_000) == pytest.approx(20.0) and T.seconds(10_000) == pytest.approx(4.0)        # of each size the last start that has measured it
    B.arm("another model", chunk_rows=8192, boot="b4")
    T._reset_for_tests()
    assert T.arm() == 0 and T.seconds(10_000) is None


def test_the_first_start_that_measures_prompts_goes_by_the_passes_of_the_last_one(tmp_path):
    """422B: 1 945 tokens a second. The clock of the passes has it from the start before, per model and cards, and hands it on when it is made."""
    from flliper.srt import formhp_class_cost as C

    path = str(tmp_path / "seed.json")
    assert C.write_prefill("rig", {"tok_s": 2000.0}, path)
    clock = lambda key: C.PrefillClock([], 0, key, bytes_row=1, emit=lambda _s: None, path=path, persist=False)  # noqa: E731
    clock("rig")
    assert T.arm() == 0 and T.seconds(10_000) == pytest.approx(5.0)
    T.note(10_000, 4.0)
    assert T.seconds(10_000) == pytest.approx(4.0)                                 # (one prompt says more)
    T._reset_for_tests()
    clock("another rig")
    assert T.seconds(10_000) is None


def test_a_figure_that_stays_is_not_written_again(store, monkeypatch):
    wrote = []
    _start("b1")
    monkeypatch.setattr(B, "note_prefill", lambda table: wrote.append(dict(table)))
    for s in (4.0, 4.1, 3.9, 4.0, 4.1, 4.05):
        T.note(10_000, s)
    assert len(wrote) == 1 and wrote[0] == {14: (10_000, 4.0)}
    for _ in range(T.KEEP):
        T.note(10_000, 3.0)
    assert len(wrote) == 2


def test_a_store_that_cannot_be_read_is_no_harm(store):
    _start("b1")
    for bad in ("{", '{"k": {"prefill": {"b0": 5, "b1": {"by": {"14": ["x"], "17": [0, 5]}}}}}'):
        open(store, "w").write(bad)
        assert T.arm() == 0 and T.seconds(10_000) is None


def _req(n, cached, began, ended, out=()):
    return types.SimpleNamespace(origin_input_ids=range(n), cached_tokens=cached, output_ids=list(out), time_stats=types.SimpleNamespace(forward_entry_time=began, prefill_finished_time=ended))


def test_a_prompt_is_a_sample_of_what_was_computed_of_it():
    T.on_prefilled(_req(30_000, 20_000, 100.0, 104.0))
    assert T.seconds(10_000) == pytest.approx(4.0)
    T._reset_for_tests()
    for r in (_req(30_000, 20_000, 0.0, 104.0), _req(30_000, 20_000, 100.0, 104.0, [5]), types.SimpleNamespace(), _req(30_000, 30_000, 100.0, 104.0)):      # no clock; taken back while it answered; ..
        T.on_prefilled(r)
    assert T.seconds(10_000) is None


def test_the_result_path_tells_it_every_prompt():
    """Where the first token of a prompt comes in, before it stands in ``output_ids``."""
    import inspect

    from flliper.srt.managers.scheduler_components import batch_result_processor as P

    src = inspect.getsource(P)
    at = src.index("_formhp_prefill_tempo.on_prefilled(req)")
    assert src.rindex("req.time_stats.set_prefill_finished_time()", 0, at) < at < src.index("req.output_ids.append(next_token_id)", at)
