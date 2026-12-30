"""formhp-putverify-1111: note_writer pins the last writer of every mailbox slot (job, path, layer, expert) on all write paths --
put_block_run / put_block_runs / put_fields_run / copy_slot, plus invalidate (aborted-job cleanup) and the relay target slot.
"""
from __future__ import annotations

import torch

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

import test_formhp_nanscale_1029 as nz

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _mb(slots=8, seats=4):
    codec = sc.MarlinPayloadCodec.from_block(nz._block(1))
    need = sc.SwapMailbox.bytes_needed(codec, slots, seats)
    return sc.SwapMailbox(torch.zeros(need, dtype=torch.uint8), codec, slots, seats)


def test_note_writer_records_the_put():
    mb = _mb()
    mb.note_writer(0, sc.DOWN, 3, 2, 42, "put_fields_run", [7, 7], [100, 101])
    assert "job=42" in mb.last_writer_line(0, sc.DOWN, 3)
    assert "path=put_fields_run" in mb.last_writer_line(0, sc.DOWN, 3)
    assert "expert=100" in mb.last_writer_line(0, sc.DOWN, 3)
    assert "expert=101" in mb.last_writer_line(0, sc.DOWN, 4)
    assert mb.last_writer_line(0, sc.DOWN, 5) == "-"          # never written


def test_invalidate_is_noted_and_a_put_overwrites_it():
    mb = _mb()
    mb.invalidate(0, sc.DOWN, 3, 1)                          # aborted-job cleanup
    assert "path=invalidate" in mb.last_writer_line(0, sc.DOWN, 3)
    mb.note_writer(0, sc.DOWN, 3, 1, 99, "put_fields_run", [7], [100])   # a later put takes the slot
    assert "job=99" in mb.last_writer_line(0, sc.DOWN, 3)
    assert "path=put_fields_run" in mb.last_writer_line(0, sc.DOWN, 3)


def test_copy_slot_notes_the_destination():
    mb = _mb()
    codec = mb.codec
    # stage a valid source UP slot, then copy it to a DOWN slot
    blk = nz._block(1)
    f = {k_: getattr(blk, k_)[0:1] for k_ in sc.block_fields(blk)}
    mb.put_block_run(0, sc.UP, 0, 5, 7, [100], blk, [0])
    mb.copy_slot(0, sc.UP, 0, 1, sc.DOWN, 2, job=5, layer=7, expert=100)
    lw = mb.last_writer_line(1, sc.DOWN, 2)
    assert "path=copy_slot" in lw and "job=5" in lw and "expert=100" in lw