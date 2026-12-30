"""The C++ round engine's recordings are booked with what they were measured to hold, and with the keys the rounds with a penalty add. Real functions: the boot's profile, the runtime items the slot plan and the
ledger read, the line that names an overrun. Every docstring names its MUTANT."""
from __future__ import annotations

import logging
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt.speculative import formhp_cxx_tail as ct  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=6, suite="base-a-test-cpu")
#: batch sizes -> MiB, as the engine's line said it
MEASURED = {2: 24.8, 8: 67.4}


@pytest.fixture(autouse=True)
def _engine_on(monkeypatch):
    monkeypatch.setattr(rl, "enabled", lambda: True)
    monkeypatch.setattr(rl, "stage_on", lambda name: name == "tail")
    monkeypatch.delenv("FLLIPER_FORMHP_PENALTY", raising=False)
    fp.set_model_profile(None)
    yield
    fp.set_model_profile(None)


def _boot(monkeypatch, drafter):
    monkeypatch.setattr(fc, "_ml5_pool_checkpoint", lambda d: True)
    fc._ml5_plan_profile(types.SimpleNamespace(posts=None, model_dir="x", drafter=drafter))


@pytest.mark.parametrize("seats, plain, more", [(2, 26, 6), (4, 40, 10), (8, 68, 20)])
def test_the_boot_of_the_mtp_books_what_was_measured_and_the_rounds_with_a_penalty(monkeypatch, seats, plain, more):
    """MUTANT: the measured value is left out; the families of the penalties are left out; as much for two requests as for eight; the DFlash2 gets the MTP's figure."""
    monkeypatch.setattr(fp, "plan_seats", lambda: seats)
    _boot(monkeypatch, "mtp")
    assert fp.cxxloop_record_booked_mib() == plain + more and plain >= MEASURED.get(seats, 0) > plain - 2 or seats == 4
    items = fp.host_runtime_items_gib(types.SimpleNamespace(prefill_graph_pool_gib=0.0))
    assert round(1024 * (items[fp.CXXLOOP_RECORD_ITEM] + items[fp.CXXLOOP_RECORD_MORE_ITEM])) == plain + more
    prof = fp.model_profile()
    assert prof["host_item_phases"][fp.CXXLOOP_RECORD_MORE_ITEM] == prof["host_item_phases"][fp.CXXLOOP_RECORD_ITEM] == "capture" and f"{plain} measured for {seats} batch sizes + {more}" in prof["host_runtime_items_why"]
    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "0")
    _boot(monkeypatch, "mtp")
    assert fp.cxxloop_record_booked_mib() == plain
    _boot(monkeypatch, "dflash2")
    assert fp.cxxloop_record_booked_mib() == fp.cxxloop_record_pool_mib() and fp.CXXLOOP_RECORD_MORE_ITEM not in fp.model_profile()["host_runtime_items"]
    monkeypatch.setattr(rl, "enabled", lambda: False)
    _boot(monkeypatch, "mtp")
    assert fp.CXXLOOP_RECORD_MORE_ITEM not in fp.model_profile()["host_runtime_items"]


@pytest.mark.parametrize("seats, keys, mib", [(1, 3, 23), (4, 12, 31), (8, 24, 42)])
def test_a_dflash2_books_as_many_recordings_as_its_boot_makes(monkeypatch, seats, keys, mib):
    """The Qwen. Measured with 16 keys: 26, 32 and 34 MiB. MUTANT: the eight of the formula; a figure of its own instead of the boot's count; the ledger waits for it at the load, where nothing has been recorded."""
    from flliper.srt import formhp_cxxwarm as cw
    from flliper.srt import formhp_vram_ledger as vl

    monkeypatch.delenv("FLLIPER_FORMHP_CXXWARM_PENALTY", raising=False)
    monkeypatch.setattr(fp, "plan_seats", lambda: seats)
    warmed = [p.name for p in cw.plan(seats, 2048, 8, 8192) if p.name.startswith(("greedy-bs", "default-bs", "penalty-bs"))]
    assert fp.cxxloop_record_keys() == keys == len(warmed)
    assert fp.cxxloop_record_pool_mib() == fp.host_post_pool_items_mib()[fp.CXXLOOP_RECORD_ITEM] == fp.cxxloop_record_booked_mib() == mib
    assert vl._RUNTIME_ITEM_PHASE[fp.CXXLOOP_RECORD_ITEM] == "capture"
    if seats == 8:
        monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "0")
        assert fp.cxxloop_record_keys() == 16 and 34 <= fp.cxxloop_record_pool_mib() == 35


def test_a_model_with_rounds_of_its_own_books_neither_recordings_nor_tables(monkeypatch):
    """DeepSeek-V4.1 (models/deepseek_v41_ahead): the engine has no line in its log. MUTANT: it books either all the same; the profile does not say it."""
    monkeypatch.setattr(fc, "_is_deepseek_v41", lambda d: True)
    monkeypatch.setattr(fc, "_ml5_pool_checkpoint", lambda d: False)
    monkeypatch.setattr(fc, "ds41_round_items", lambda d, talks: {})                      # (they are read from the model's folder, and there is none)
    fc._ml5_plan_profile(types.SimpleNamespace(posts=None, model_dir="x", drafter=None, talks=None))
    assert fp.model_profile()["source"].startswith("DeepSeek") and not {fp.CXXLOOP_RECORD_ITEM, fp.PENALTY_ITEM} & set(fp.host_post_pool_items_mib()) and fp.penalty_tables_mib() == 0
    fp.set_model_profile(None)
    assert {fp.CXXLOOP_RECORD_ITEM, fp.PENALTY_ITEM} <= set(fp.host_post_pool_items_mib())


def test_more_rows_than_the_formula_was_for_are_still_booked(monkeypatch):
    """Above 8 seats, whichever is more. MUTANT: the rows are forgotten."""
    monkeypatch.setattr(fp, "cxxloop_record_keys", lambda: 3)
    monkeypatch.setattr(fp, "lane_rows_max", lambda: 512)
    assert fp.cxxloop_record_pool_mib() == 64
    monkeypatch.setattr(fp, "cxxloop_record_keys", lambda: 1 // 0)
    assert fp.cxxloop_record_pool_mib() == 64


def test_the_line_that_names_an_overrun_knows_the_whole_booking(monkeypatch, caplog):
    """MUTANT: the line compares with the formula alone and calls the measured, booked recordings an overrun."""
    monkeypatch.setattr(fp, "plan_seats", lambda: 8)
    _boot(monkeypatch, "mtp")
    monkeypatch.setattr(ct, "_mem_snapshot", lambda: None)
    t = ct.CxxTail(types.SimpleNamespace())
    t.pool_mib = MEASURED[8]
    with caplog.at_level(logging.INFO, logger=ct.logger.name):
        t._book_pool(None)
    assert "booked=88" in caplog.text and "raise the booking" not in caplog.text
    t.pool_mib = 88.5
    with caplog.at_level(logging.INFO, logger=ct.logger.name):
        t._book_pool(None)
    assert "raise the booking to the measured value" in caplog.text
