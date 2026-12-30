# SPDX-License-Identifier: Apache-2.0
"""A model's large buffers go to the host at a sleep only when they are not what the last copy holds (pdflip/sleep_staging.py): the rotary tables of the 27B and its drafter, 192 MiB, never change."""
from __future__ import annotations

import os
import random

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.pdflip import sleep_staging as SS

ROWS = (SS._KEEP_FROM // (4 * 64)) + 3


@pytest.fixture(autouse=True)
def card(monkeypatch, tmp_path):
    """Host memory stands for the card's."""
    monkeypatch.setattr(SS, "_KEPT", {})
    monkeypatch.setattr(SS, "_TOLD", [])
    monkeypatch.setattr(SS, "_BENCH_FROM", SS._of_torch)
    monkeypatch.setattr(SS, "_on_card", lambda _buf: True)
    monkeypatch.setenv("FLLIPER_PDFLIP_SWITCH_FILE", str(tmp_path / "switches.json"))
    return tmp_path


def _model(seed=0, **more):
    m, g = torch.nn.Module(), torch.Generator().manual_seed(seed)
    m.register_buffer("cos_sin_cache", torch.rand(ROWS, 1, 64, generator=g))
    m.register_buffer("scale", torch.rand(7, generator=g))
    for name, buf in more.items():
        m.register_buffer(name, buf)
    return m


def _slept(m):
    """One sleep and the wake behind it: the pages are fresh, then the stash is back. -> what of it was not copied"""
    from flliper.srt.managers.scheduler_components.weight_updater import _import_static_state

    was = {n: b.clone() for n, b in m.named_buffers()}
    stash = SS.export_static_state_host(m)
    kept = SS.LAST_EXPORT["kept"]
    for _n, b in m.named_buffers():
        b.fill_(1) if b.dtype == torch.bool else b.fill_(-77)
    assert [n for n, _b in stash["buffers"]] == list(was)
    _import_static_state(m, stash)
    assert all(torch.equal(b, was[n]) for n, b in m.named_buffers())
    return kept


def test_a_table_that_has_not_changed_is_copied_once():
    m, size = _model(), ROWS * 64 * 4
    assert [_slept(m) for _ in range(3)] == [0, size, size]
    m.cos_sin_cache[ROWS // 2, 0, 5] += 1
    assert [_slept(m) for _ in range(2)] == [0, size]
    m.scale[3] = 9                                                      # small ones are copied every time
    assert _slept(m) == size


def test_a_copy_is_never_written_again():
    """The stash of one sleep holds what it was given, whatever the next one finds."""
    m = _model()
    first = dict(SS.export_static_state_host(m)["buffers"])["cos_sin_cache"]
    was = first.clone()
    m.cos_sin_cache.zero_()
    second = dict(SS.export_static_state_host(m)["buffers"])["cos_sin_cache"]
    assert torch.equal(first, was) and not second.any() and first.data_ptr() != second.data_ptr()


def test_two_models_with_a_table_of_the_same_name():
    a, b = _model(1), _model(2)
    for _ in range(2):
        for m in (a, b):
            _slept(m)
    c = torch.nn.Module()
    c.register_buffer("cos_sin_cache", a.cos_sin_cache.view(torch.int32).clone())
    d = torch.nn.Module()
    d.register_buffer("cos_sin_cache", a.cos_sin_cache.reshape(1, ROWS, 64).clone())
    assert _slept(c) == 0 and _slept(d) == 0, "the same bytes under another type or shape are another table"


def test_what_cannot_be_looked_at_is_copied_every_time():
    m = _model(turned=torch.rand(64, ROWS).t(), odd=torch.zeros(SS._KEEP_FROM + 2, dtype=torch.uint8), mask=torch.zeros(5, dtype=torch.bool))
    size = ROWS * 64 * 4
    assert [_slept(m) for _ in range(2)] == [0, size]


@pytest.mark.parametrize("who", ["the file", "its own value"])
def test_switched_off_all_of_it_is_copied(card, monkeypatch, who):
    m = _model()
    _slept(m)
    if who == "the file":
        (card / "switches.json").write_text('{"FLLIPER_PDFLIP_STATIC_STASH_KEPT": "0"}')
    else:
        monkeypatch.setenv("FLLIPER_PDFLIP_STATIC_STASH_KEPT", "0")
    assert [_slept(m) for _ in range(2)] == [0, 0]


def test_the_drafters_table_goes_the_same_way():
    draft, target = torch.nn.Module(), _model(3)
    draft.register_buffer("cos_sin_cache", torch.rand(ROWS, 1, 128))
    was = draft.cos_sin_cache.clone()
    for want in (0, ROWS * 128 * 4):
        SS.export_static_state_host(target)
        before = dict(SS.LAST_EXPORT)
        stash = SS.export_draft_static_state(draft, target)
        assert SS.LAST_DRAFT_EXPORT["kept"] == want and SS.LAST_EXPORT == before
        draft.cos_sin_cache.zero_()
        assert SS.import_draft_static_state(draft, stash) == 1 and torch.equal(draft.cos_sin_cache, was)


def _mark(t):
    bench = torch.empty(SS._BENCH, dtype=torch.uint8).fill_(0xA5)
    return SS.fingerprint(t, bench)


def _sees(t, change, what):
    """What is changed changes the number, and put back it is the old one."""
    was, mark = t.clone(), _mark(t)
    change(t)
    assert not torch.equal(t, was) and _mark(t) != mark, what
    t.copy_(was)
    assert _mark(t) == mark


def test_the_fingerprint_sees_every_word_and_its_place():
    rnd = random.Random(7)
    n = 2 * SS._STEP + 777                                              # words of 32 bits: two whole steps and a rest
    t = torch.randint(-2 ** 31, 2 ** 31 - 1, (n,), dtype=torch.int32)
    assert _mark(t) == _mark(t.view(torch.float32).view(-1, 1)) and len(_mark(t)) == 3 * 8
    for at in (0, 1, SS._STEP - 1, SS._STEP, n - 1, *(rnd.randrange(n) for _ in range(6))):
        for bit in (0, 1, 15, 30, 31):
            _sees(t, lambda t: t.__setitem__(at, int(t[at]) ^ (1 << bit if bit < 31 else -2 ** 31)), (at, bit))
    for a, b in [(5, 6), (3, SS._STEP + 3)] + [tuple(rnd.sample(range(n), 2)) for _ in range(6)]:
        _sees(t, lambda t: t.__setitem__([a, b], t[[b, a]]), (a, b))
    _sees(t, lambda t: t[4096: 8192].copy_(t[40960: 45056].clone()), "a page with the contents of another")
    _sees(t, lambda t: t[: SS._STEP].copy_(t[SS._STEP: 2 * SS._STEP].clone()), "a step with the contents of the next")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16], ids=str)
def test_the_same_change_in_every_word_does_not_cancel_out(dtype):
    """A table with every sign turned, or all 0 become all 1, changes the same bits in each of its words."""
    n = 4 * 2 * SS._STEP // dtype.itemsize
    for t in (torch.rand(n, dtype=dtype), torch.full((n,), 0.5, dtype=dtype), torch.zeros(n, dtype=dtype)):
        _sees(t, lambda t: t.neg_() if t.any() else t.fill_(1), "all of them")
        _sees(t, lambda t: t[::2].neg_() if t.any() else t[::2].fill_(1), "every second one")
        _sees(t, lambda t: t[: n // 2].neg_() if t.any() else t[n // 2:].fill_(1), "one half")


@pytest.mark.parametrize("start", ["random", "all alike"])
def test_no_bit_that_changes_in_every_word_is_missed(start):
    """Every single one of the 32, in all words and in every second word."""
    t = torch.randint(-2 ** 31, 2 ** 31 - 1, (SS._STEP,), dtype=torch.int32) if start == "random" else torch.full((SS._STEP,), 0x3F800000, dtype=torch.int32)
    for bit in range(32):
        mask = 1 << bit if bit < 31 else -2 ** 31
        _sees(t, lambda t: t.bitwise_xor_(mask), bit)
        _sees(t, lambda t: t[1::2].bitwise_xor_(mask), bit)


def test_where_it_cannot_be_compared_all_of_it_is_copied(monkeypatch, caplog):
    def no(*_a, **_k):
        raise RuntimeError("not there")

    m = _model()
    _slept(m)
    monkeypatch.setattr(SS, "fingerprint", no)
    assert [_slept(m) for _ in range(2)] == [0, 0]
    assert sum("cannot be compared" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize("breaks", ["", "the comparison", "the card is full"])
def test_the_room_for_the_comparison_is_booked_and_goes_at_once(tmp_path, monkeypatch, breaks):
    """It is in the card's book before it is taken, and neither there nor on the card any more when the first table is copied."""
    from types import SimpleNamespace as NS

    from flliper.srt.managers.pdflip_memory_saver import VramCredit
    from flliper.srt.pdflip import wake_room as WR

    book, said, mem = VramCredit("card", credit_dir=str(tmp_path / "book")), [], {}

    def malloc(_dev, n):
        said.append(("taken", n, dict(book.read()["posts"])))
        if breaks == "the card is full":
            raise RuntimeError("cudaMalloc returned cudaError 2")
        t = torch.empty(n + 64, dtype=torch.uint8)
        at = (t.data_ptr() + 63) // 64 * 64
        mem[at] = t
        return at
    wu = NS(_pdflip_group_name=lambda: "D", _pdflip_credit_reader=lambda epoch: (book, str(epoch)),
            _pdflip_xchg_device_ops=lambda: NS(raw_malloc=malloc, raw_free=lambda at: said.append(("back", mem.pop(at).numel() - 64, dict(book.read()["posts"])))))
    SS.bench_from(lambda n, dev: WR.lent(wu, "7", "compare", n, dev))
    real, pin = SS.fingerprint, SS._gated_pin_if
    if breaks == "the comparison":
        monkeypatch.setattr(SS, "fingerprint", lambda *_a: 1 / 0)
    else:
        monkeypatch.setattr(SS, "fingerprint", lambda *a: (said.append(("used", dict(book.read()["posts"]))), real(*a))[1])
    monkeypatch.setattr(SS, "_gated_pin_if", lambda *a, **k: (said.append(("copied", bool(mem), dict(book.read()["posts"]))), pin(*a, **k))[1])
    m, size, want = _model(), ROWS * 64 * 4, 2 * 8 * SS._STEP
    kept = [_slept(m) for _ in range(2)]
    assert not mem and not book.read()["posts"]
    first, post = said[: [x[0] for x in said].index("copied") + 1], {"compare:D": [want, 0]}
    if breaks:
        assert kept == [0, 0] and first[0] == ("taken", want, post) and first[-1] == ("copied", False, {})
    else:
        there = {"compare:D": [want, want]}
        assert kept == [0, size] and first == [("taken", want, post), ("used", there), ("back", want, there), ("copied", False, {})]
