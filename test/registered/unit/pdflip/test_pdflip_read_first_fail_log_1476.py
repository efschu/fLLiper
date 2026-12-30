"""1476: Instrument 'log first failed page in the read thread'.

The read of pdflip-9-40 broke off at page 47-50 of 1501 because a batch
delivered less than expected (cache_controller.py, terminate point in
`_page_transfer`): `completed_tokens != prev_completed_tokens +
len(batch_hashes) * page_size`. Open was: WHICH page/hash delivered
nothing. The new env-switch instrument FLLIPER_PDFLIP_READ_FIRST_FAIL_LOG
(default OFF) logs exactly at this point one line:

  PDFLIP READ-FIRST-FAIL rid=... batch_first_hash=<hex8> batch_pages=...
  expected_tokens=... completed_tokens=... prev_completed=... page_size=...

Tests only the read thread path (no GPU, no Docker): `_page_transfer`
on a minimal controller with an under-delivering page_get_func.
"""

import logging
from types import SimpleNamespace

import torch

from flliper.test.ci.ci_register import register_cpu_ci
from flliper.srt.environ import envs
from flliper.srt.managers.cache_controller import (
    STORAGE_BATCH_SIZE,
    HiCacheController,
    PrefetchOperation,
)

register_cpu_ci(est_time=5, suite="stage-a-pdflip-unit")

MARKER = "PDFLIP READ-FIRST-FAIL"
HASH_A = "0123abcd" + "00" * 28  # hex page hash (64 hex chars, sha256)
HASH_B = "ffeeddcb" + "11" * 28


def _make_controller(under_deliver_pages: int) -> SimpleNamespace:
    """Minimal-Controller: nur die Attribute, die `_page_transfer` liest."""
    page_size = 2
    calls = {"n": 0}

    def page_get_func(operation, batch_hashes, batch_host_indices, extra_info):
        # Returns only the first `under_deliver_pages` pages of the batch:
        # the Store does not return the remaining pages (the 1476 case).
        for h in batch_hashes[:under_deliver_pages]:
            assert h in (HASH_A, HASH_B)
            operation.increment(page_size)

    return SimpleNamespace(
        page_size=page_size,
        page_get_func=page_get_func,
        draft_tier_armed=lambda tag: False,  # no draft L3 read in this test
        _draft_read_broke_the_claim=lambda op, i, flags: False,
    )


def _make_operation() -> PrefetchOperation:
    assert STORAGE_BATCH_SIZE >= 2  # both hashes land in ONE batch
    op = PrefetchOperation(
        request_id="req-1476",
        host_indices=torch.arange(4, dtype=torch.int64),  # 2 pages x page_size 2
        token_ids=[1, 2, 3, 4],
    )
    op.hash_value = [HASH_A, HASH_B]
    return op


def _marker_records(caplog: logging.Handler) -> list[str]:
    return [r.getMessage() for r in caplog.records if MARKER in r.getMessage()]


def test_read_first_fail_log_off_by_default(caplog):
    """Switch off (default) = no row, even on under-delivery."""
    caplog.set_level(logging.WARNING, logger="flliper.srt.managers.cache_controller")
    assert not envs.FLLIPER_PDFLIP_READ_FIRST_FAIL_LOG.get()  # Default False
    ctrl = _make_controller(under_deliver_pages=1)
    op = _make_operation()

    HiCacheController._page_transfer(ctrl, op)

    assert op.is_terminated()  # same behavior as before the instrument
    assert _marker_records(caplog) == []


def test_read_first_fail_log_on_logs_exactly_one_line(caplog):
    """Switch on + batch with underdelivery = exactly one row with all fields."""
    caplog.set_level(logging.WARNING, logger="flliper.srt.managers.cache_controller")
    ctrl = _make_controller(under_deliver_pages=1)
    op = _make_operation()

    with envs.FLLIPER_PDFLIP_READ_FIRST_FAIL_LOG.override(True):
        HiCacheController._page_transfer(ctrl, op)

    records = _marker_records(caplog)
    assert len(records) == 1, records
    line = records[0]
    expected = (
        "PDFLIP READ-FIRST-FAIL rid=req-1476 "
        "batch_first_hash=0123abcd "
        "batch_pages=2 "
        "expected_tokens=4 "
        "completed_tokens=2 "
        "prev_completed=0 "
        "page_size=2"
    )
    assert line == expected, line
    assert op.is_terminated()
