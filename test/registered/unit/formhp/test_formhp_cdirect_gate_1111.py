"""formhp-cdirect-1111 (A4, review R3 Expertentausch; live: int12b 3ac2578315 14:35 "FORMHP-SWAP DISABLED ... ZeroGlobalsError: DOWN mailbox job 18 seat0:0 ...
gs13 / gs2" -- the first slot, BOTH words zero, with ``src_tier=cpu source=store``, ``tier_of=3`` and the source row finite).

A flip job's ``cdirect`` items (CPU -> 3080) are written by the 5090 STRAIGHT into the 3080's spare slot over BAR1 (cpu_mail_emit, stage 2c): their
mailbox slot is never written, so it reads zero. ``_mailbox_down_gate`` (and the DOWN-GATE-DIAG after it) walked ``job.down`` including them -> a
ZeroGlobalsError on a slot nobody should read -> the drop / swap off. The BAR1 side of those items is gated by ``_down_landed_gate``
(``landed_scale_gate``); the mailbox gate takes only the items whose payload really sits in the mailbox, and says so on one boot line.
"""
from __future__ import annotations

import logging
import types

import pytest
import torch

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

import test_formhp_nanscale_1029 as nz
import test_formhp_down_quarantine_1110 as dq

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver


def _mb(slots=8, seats=4):
    sc.put_verify_reset()
    codec = sc.MarlinPayloadCodec.from_block(nz._block(1))
    need = sc.SwapMailbox.bytes_needed(codec, slots, seats)
    return sc.SwapMailbox(torch.zeros(need, dtype=torch.uint8), codec, slots, seats)


def _world(cdirect):
    """Slot k=0: a cdirect item (never written in the mailbox = all zero); slot k=1: a real mailbox item (put, finite)."""
    mb = _mb()
    mb.put_block_run(0, sc.DOWN, 1, 5, 7, [101], nz._block(1), [0])
    d = object.__new__(D)
    d.mailbox = mb
    job = types.SimpleNamespace(id=5, flip=True, cdirect=set(cdirect),
                                down=[(0, 0, 7, 100, sc.TIER_CPU, 3), (0, 1, 7, 101, sc.TIER_HOST, 0)])
    return d, job


def test_a_cdirect_item_is_not_gated_on_its_never_written_mailbox_slot(caplog):
    d, job = _world({(7, 100)})
    caplog.set_level(logging.INFO, logger=sc.logger.name)
    D._mailbox_down_gate(d, job)                                              # no raise: the zero slot 0 is not this item's payload
    line = next(r.getMessage() for r in caplog.records if "DOWN-GATE-CDIRECT" in r.getMessage())
    assert "job=5" in line and "cdirect_skipped=1" in line and "mailbox_gated=1" in line   # the boot line that proves it


def test_without_the_cdirect_mark_the_zero_slot_still_trips_the_gate():
    d, job = _world(set())                                                    # control: the old behaviour for a real mailbox item
    with pytest.raises((sc.ScaleNonfiniteError, sc.ZeroGlobalsError), match="layer=7 expert=100"):
        D._mailbox_down_gate(d, job)


def test_a_bad_mailbox_item_beside_a_cdirect_one_is_still_caught():
    d, job = _world({(7, 100)})
    row = d.mailbox.rows(0, sc.DOWN, 1, 1)
    for f in ("gs13", "gs2"):
        off, nb = d.mailbox.codec.offsets[f]
        row[0, sc._HDR_BYTES + off:sc._HDR_BYTES + off + nb] = 0
    with pytest.raises((sc.ScaleNonfiniteError, sc.ZeroGlobalsError), match="layer=7 expert=101"):
        D._mailbox_down_gate(d, job)                                          # the gate is not blind: only the cdirect items are left out


def test_the_boot_line_speaks_once_per_job(caplog):
    d, job = _world({(7, 100)})
    caplog.set_level(logging.INFO, logger=sc.logger.name)
    D._mailbox_down_gate(d, job)
    D._mailbox_down_gate(d, job)                                              # the LAND retries: the same job, the same line is not repeated
    assert len([r for r in caplog.records if "DOWN-GATE-CDIRECT" in r.getMessage()]) == 1


def test_no_cdirect_no_line(caplog):
    d, job = _world(set())
    job.down = job.down[1:]
    caplog.set_level(logging.INFO, logger=sc.logger.name)
    D._mailbox_down_gate(d, job)
    assert not [r for r in caplog.records if "DOWN-GATE-CDIRECT" in r.getMessage()]


def test_the_diag_names_no_cdirect_pair(caplog):
    d = dq._diag_drv([1.5, 1.5, 1.5, 1.5], (0.0, 0.0))
    job = dq._job(msg_id=9, down=[(0, 0, 15, 313, 3, 2), (0, 1, 15, 314, 0, 2)])  # 314 = the table's last column (E=315)
    job.cdirect = {(15, 313)}
    d._srcq_fresh = [(15, 313), (15, 314)]
    caplog.set_level(logging.ERROR, logger=sc.logger.name)
    D._down_gate_diag(d, job, sc.ZeroGlobalsError(dq.MAILBOX_MSG))
    lines = [r.getMessage() for r in caplog.records if "DOWN-GATE-DIAG" in r.getMessage()]
    assert len(lines) == 1 and "expert=314" in lines[0]                        # the cdirect pair 313 is no PACK_OR_COPY suspect
    assert not [ln for ln in lines if "expert=313" in ln]
