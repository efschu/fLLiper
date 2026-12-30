# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1224: an arena the driver does not take whole is page-locked in pieces (device nacht24 .. nacht34: cudaHostRegister of 86.8 GB -> 2, the 5090 read RAM at 8 - 10 GB/s)."""
from __future__ import annotations

import mmap
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_cold_stream as CS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

GU, DOWN = 5000, 3000                                # an expert of 8000 bytes: like the 8 292 352 of the 422B it begins on a page only now and then


def _arena(layers=8, rows=64):                       # (8000 x 64 = 125 pages: a cut fits at every 64th expert)
    mm = mmap.mmap(-1, layers * rows * (GU + DOWN) + 3 * mmap.PAGESIZE)
    flat = torch.frombuffer(mm, dtype=torch.uint8)
    out, at = {}, 0
    for l in range(layers):
        out[l] = []
        for _ in range(rows):
            out[l].append(types.SimpleNamespace(gu=flat[at: at + GU], down=flat[at + GU: at + GU + DOWN], _arena=mm))
            at += GU + DOWN
    return mm, out


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(CS, "_pin_piece_bytes", lambda: 200_000)


def _driver(limit, taken):
    def register(addr, size):
        if size > limit:
            return 2
        taken.append((addr, size))
        return 0
    return register


def test_the_pieces_cover_the_arena_and_no_matrix_lies_across_two(small):
    mm, ar = _arena()
    taken = []
    rep = CS.pin_cold_arenas(ar, _driver(600_000, taken))
    assert rep.pinned == 1 and rep.failed == 0 and rep.pieces == rep.pieces_of == len(taken) >= 5
    assert rep.pinned_bytes == len(mm) == sum(n for _a, n in taken)
    assert all(a % mmap.PAGESIZE == 0 for a, _n in taken) and all(a + n == b for (a, n), (b, _m) in zip(taken, taken[1:]))
    for rows in ar.values():
        for e in rows:
            for t in (e.gu, e.down):
                p, n = t.data_ptr(), t.numel()
                assert sum(a <= p and p + n <= a + s for a, s in taken) == 1, "a copy over two registrations is no pinned copy"
    assert "pieces=" in rep.line()


def test_whole_when_the_driver_takes_it_and_off_by_the_switch(small, monkeypatch):
    mm, ar = _arena()
    taken = []
    rep = CS.pin_cold_arenas(ar, _driver(1 << 40, taken))
    assert len(taken) == 1 and rep.pinned_bytes == len(mm) and rep.pieces_of == 0
    monkeypatch.setattr(CS, "_pin_piece_bytes", lambda: 0)
    taken.clear()
    rep = CS.pin_cold_arenas(ar, _driver(600_000, taken))
    assert not taken and rep.failed == 1 and rep.pinned == 0 and "error 2" in rep.error


def test_what_is_registered_stays_when_a_later_piece_is_refused(small):
    _mm, ar = _arena()
    n = [0]

    def register(addr, size):
        if size > 600_000:
            return 2
        n[0] += 1
        return 0 if n[0] <= 3 else 2

    rep = CS.pin_cold_arenas(ar, register)
    assert rep.pieces == 3 < rep.pieces_of and n[0] == 4 and 0 < rep.pinned_bytes < len(_mm) and rep.failed == 0
    rep = CS.pin_cold_arenas(ar, lambda a, s: 2)
    assert rep.failed == 1 and rep.pinned == 0 and rep.pinned_bytes == 0


def test_cuts_with_the_size_of_this_models_expert():
    e = 8_292_352
    blobs = [(1 << 21, 0)] + [((1 << 21) + i * e, e) for i in range(600)]
    cuts = CS.pin_cuts(blobs, 1 << 21, 600 * e, 1 << 30)
    assert len(cuts) == 5 and sum(n for _a, n in cuts) == 600 * e and all((a - (1 << 21)) % e == 0 and a % 4096 == 0 for a, _n in cuts)


def _limited(total, taken):
    """A driver that pins ``total`` bytes in all."""
    def register(addr, size):
        if sum(n for _a, n in taken) + size > total:
            return 2
        taken.append((addr, size))
        return 0

    def unregister(addr):
        taken[:] = [(a, n) for a, n in taken if a != addr]
        return 0
    return register, unregister


@pytest.mark.parametrize("room", [1.0, 0.8])
def test_a_large_arena_leaves_the_driver_room_whether_it_was_refused_or_just_fitted(small, monkeypatch, room):
    """nemochonk-422b-1225: the arena went in to the last byte of what the driver pins, the first staging buffer behind it was refused. MUTANT: without the give-back 0 bytes are left."""
    mm, ar = _arena()
    monkeypatch.setattr(CS, "_large_arena", lambda size: True)
    monkeypatch.setattr(CS, "SPARE_PIN_BYTES", 300_000)
    locked, taken = [], []
    monkeypatch.setattr(CS, "lock_rest", lambda cuts, mlock=None: locked.extend(cuts) or 0)
    base = torch.frombuffer(mm, dtype=torch.uint8).data_ptr()
    reg, unreg = _limited(int(len(mm) * room), taken)
    got, n, of = CS._pin_pieces(ar, mm, base, len(mm), reg, unreg)
    assert got == sum(b for _a, b in taken) and n == len(taken) >= 1
    assert int(len(mm) * room) - got >= 300_000                                 # what comes later fits
    assert got + sum(b for _a, b in locked) == len(mm) and reg(1, 200_000) == 0 # and nothing of the arena may be paged out


def test_a_small_arena_that_fits_keeps_every_piece(small, monkeypatch):
    mm, ar = _arena()
    monkeypatch.setattr(CS, "_large_arena", lambda size: False)
    taken = []
    reg, unreg = _limited(1 << 40, taken)
    got, n, of = CS._pin_pieces(ar, mm, torch.frombuffer(mm, dtype=torch.uint8).data_ptr(), len(mm), reg, unreg)
    assert got == len(mm) and n == of
