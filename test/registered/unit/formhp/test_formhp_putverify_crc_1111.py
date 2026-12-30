"""formhp-putverify-1111 P1/P2/P3: the DOWN-OVERWRITE pin names its overwriter.
P1: the gate asks ``hasattr(mb, "last_writer_line")`` (it asked for ``last_writer``, which does not exist: every line read ``last_writer[-]``).
P2: note_writer stamps (path code, pid, job, ns) into the shared slot header bytes 16..31; reader_mark reads it back.
P3: every DOWN put holds the crc of the slot's gs words (put_block_run / put_block_runs / put_fields_run); the gate compares again -- a payload-only
overwrite reads CHANGED with the age since the put; an invalidated slot holds no put crc.
"""
from __future__ import annotations

import logging
import types

import pytest
import torch

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

import test_formhp_nanscale_1029 as nz

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver


def _mb(slots=8, seats=4):
    sc.put_verify_reset()
    codec = sc.MarlinPayloadCodec.from_block(nz._block(1))
    need = sc.SwapMailbox.bytes_needed(codec, slots, seats)
    return sc.SwapMailbox(torch.zeros(need, dtype=torch.uint8), codec, slots, seats)


def _zero_gs(mb, k):
    row = mb.rows(0, sc.DOWN, k, 1)
    for f in ("gs13", "gs2"):
        off, nb = mb.codec.offsets[f]
        row[0, sc._HDR_BYTES + off:sc._HDR_BYTES + off + nb] = 0                              # the overwriter hits ONLY the payload; the header stays valid


# ------------------------------------------------------------------ P2
def test_writer_mark_in_shared_header():
    mb = _mb()
    mb.note_writer(0, sc.DOWN, 3, 1, 42, "put_fields_run", [7], [100])
    mark = mb.reader_mark(0, sc.DOWN, 3)
    assert "code=3" in mark and "job=42" in mark and "rank=" in mark and "ns=" in mark
    b = mb._base(0, sc.DOWN, 3)
    assert mb.tensor[b:b + 16].view(torch.int32).tolist() == [0, 0, 0, 0]   # header words 0..15 untouched by the mark


def test_every_put_path_leaves_its_mark():
    mb = _mb()
    blk = nz._block(1)
    mb.put_block_run(0, sc.DOWN, 0, 5, 7, [100], blk, [0])
    assert "code=1" in mb.reader_mark(0, sc.DOWN, 0) and "job=5" in mb.reader_mark(0, sc.DOWN, 0)
    mb.put_block_runs(0, sc.DOWN, 6, [(2, 7, 101, 0)], {7: blk})
    assert "code=2" in mb.reader_mark(0, sc.DOWN, 2) and "job=6" in mb.reader_mark(0, sc.DOWN, 2)
    mb.invalidate(0, sc.DOWN, 0, 1)
    assert "code=5" in mb.reader_mark(0, sc.DOWN, 0)          # an aborted job's cleanup is the last writer


# ------------------------------------------------------------------ P3
def test_the_put_holds_the_gs_crc_and_a_payload_overwrite_reads_changed():
    mb = _mb()
    blk = nz._block(1)
    mb.put_block_run(0, sc.DOWN, 0, 5, 7, [100], blk, [0])                    # host path 1
    mb.put_block_runs(0, sc.DOWN, 6, [(2, 7, 101, 0)], {7: blk})              # host path 2 (the seat0:85 shape)
    for k in (0, 2):
        st, age = sc.check_put_crc(0, sc.DOWN, k, mb.codec, mb.rows(0, sc.DOWN, k, 1)[0])
        assert st == "match" and age >= 0.0
    _zero_gs(mb, 2)
    st, age = sc.check_put_crc(0, sc.DOWN, 2, mb.codec, mb.rows(0, sc.DOWN, 2, 1)[0])
    assert st == "CHANGED" and age >= 0.0


def test_an_invalidated_slot_holds_no_put_crc_and_no_record_is_no_state():
    mb = _mb()
    blk = nz._block(1)
    mb.put_block_run(0, sc.DOWN, 0, 5, 7, [100], blk, [0])
    mb.invalidate(0, sc.DOWN, 0, 1)
    st, age = sc.check_put_crc(0, sc.DOWN, 0, mb.codec, mb.rows(0, sc.DOWN, 0, 1)[0])
    assert st == "no_put_crc" and age == -1.0
    st, _ = sc.check_put_crc(0, sc.DOWN, 5, mb.codec, mb.rows(0, sc.DOWN, 5, 1)[0])
    assert st == "no_put_crc"


# ------------------------------------------------------------------ P1: the gate's pin line
def _gate(mb, job_id=5, layer=7, expert=100, k=0):
    d = object.__new__(D)
    d.mailbox = mb
    job = types.SimpleNamespace(id=job_id, down=[(0, k, layer, expert, sc.TIER_HOST, 0)])
    return d, job


def test_the_gate_pin_names_the_last_writer_the_crc_state_and_the_mark(caplog):
    mb = _mb()
    blk = nz._block(1)
    mb.put_block_run(0, sc.DOWN, 0, 5, 7, [100], blk, [0])
    _zero_gs(mb, 0)
    d, job = _gate(mb)
    caplog.set_level(logging.ERROR, logger=sc.logger.name)
    with pytest.raises((sc.ScaleNonfiniteError, sc.ZeroGlobalsError)):
        D._mailbox_down_gate(d, job)
    line = next(r.getMessage() for r in caplog.records if "DOWN-OVERWRITE" in r.getMessage())
    assert "last_writer[job=5 path=put_block_run" in line        # P1: before, "last_writer[-]"
    assert "gs_crc=CHANGED" in line                              # P3
    assert "mark[code=1 " in line and "job=5" in line            # P2
