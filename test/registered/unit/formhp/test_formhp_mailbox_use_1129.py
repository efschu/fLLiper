# SPDX-License-Identifier: Apache-2.0
"""formhp-mailbox-use-1129 (357): how much of the swap mailbox a process ever writes.

Host RAM: the mailbox is 4077 MiB of pinned host RAM for four seats (193 slots a seat and direction, sized 08.11. for the form in
which every job went through it); since the BAR1 lanes the 3080 seats move straight into the cards' slots and "the mailbox keeps the CPU moves
and the checksum fallback". The line says the highest slot a process wrote per seat and direction. CPU only, plain pytest, never -n."""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

import test_formhp_cdirect_gate_1111 as CG  # noqa: E402  -- the mailbox fixture
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402


def test_357_the_line_names_the_highest_slot_written_per_seat_and_direction():
    mb = CG._mb(slots=8, seats=4)
    first = mb.use_line()
    assert first is not None and "highest slot written by THIS process since its boot: none" in first and "at most 0 of 8 slots" in first
    assert mb.use_line() is None                                   # silent while no peak rises
    mb.note_writer(0, sc.DOWN, 0, 3, 7, "put_block_run", [1, 1, 1], [4, 5, 6])
    mb.note_writer(2, sc.UP, 4, 2, 7, "put_fields_run", [1, 1], [4, 5])
    ln = mb.use_line()
    assert "seat0 down 3/8 (written 3)" in ln and "seat2 up 6/8 (written 2)" in ln and "at most 6 of 8 slots" in ln
    assert "4 seat(s) x 2 directions x 8 slots" in ln
    mb.note_writer(0, sc.DOWN, 0, 2, 8, "put_block_run", [1, 1], [4, 5])      # more writes below the peak: the count rises, the peak does not
    assert mb.use_line() is None
    assert "seat0 down 3/8 (written 5)" in mb.use_line(force=True)


def test_357_an_invalidation_is_no_use():
    mb = CG._mb(slots=8, seats=4)
    mb.use_line()
    mb.note_writer(1, sc.DOWN, 0, 8, -1, "invalidate", [-1] * 8, [-1] * 8)
    assert mb.use_line() is None
    mb.invalidate(1, sc.DOWN, 0, 8)
    assert mb._use == {}


def test_357_the_lines_cover_the_mailboxes_of_the_process_and_the_switch_silences_them(monkeypatch):
    mb = CG._mb(slots=8, seats=4)
    mb.note_writer(3, sc.DOWN, 1, 1, 9, "relay", [2], [3])
    got = [ln for ln in sc.mailbox_use_lines(force=True) if "seat3 down 2/8" in ln]
    assert len(got) == 1 and got[0].startswith("FORMHP-SWAP-MAILBOX-USE pid=")
    monkeypatch.setenv(sc.ENV_MAILBOX_USE, "0")
    assert sc.mailbox_use_lines(force=True) == []
    monkeypatch.delenv(sc.ENV_MAILBOX_USE)
    assert sc.mailbox_use_on() is True                             # the default is ON


def test_357_the_rank_thread_writes_them_beside_the_ring_traffic(monkeypatch):
    from flliper.srt.pdflip import mem_rank as mr

    monkeypatch.setitem(sys.modules, "flliper.srt.layers.moe.formhp_formstore", types.SimpleNamespace(traffic_lines=lambda: ["T1"]))
    monkeypatch.setitem(sys.modules, "flliper.srt.layers.moe.formhp_swap_cascade", types.SimpleNamespace(mailbox_use_lines=lambda: ["M1", "M2"]))
    assert mr.formstore_traffic() == ["T1", "M1", "M2"]

    def boom():
        raise RuntimeError("x")

    monkeypatch.setitem(sys.modules, "flliper.srt.layers.moe.formhp_formstore", types.SimpleNamespace(traffic_lines=boom))
    assert mr.formstore_traffic() == ["M1", "M2"]                  # one failing reader does not silence the other
