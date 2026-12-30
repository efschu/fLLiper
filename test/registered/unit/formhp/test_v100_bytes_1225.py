# SPDX-License-Identifier: Apache-2.0
"""v100-1225 (FORMHP-V100-BYTES): a V100 holds the bytes of every expert at home on it against his record.

The host's audit of the live experts read no row of a V100 ("skipped"), the minute's look holds tables against tables: a wrong byte in a row was nobody's to find. Here the card of
test_formhp_v100_lost_copy_1224, every class its own (lane, loader, ingest, records, the pass), with a real form file beside it (test_formhp_v100_mend_1224), and the 422B's: a real EXL3 library and its ingest over a
small checkpoint on disk."""
from __future__ import annotations

import os
import sys
import threading
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_v100_experts_exl3_1121 as E3  # noqa: E402
import test_formhp_v100_lost_copy_1224 as LC  # noqa: E402
from test_formhp_v100_experts_exl3_1121 import rig  # noqa: E402, F401 -- the EXL3 library over a checkpoint
from test_formhp_v100_lost_copy_1224 import card, sim  # noqa: E402, F401
from test_formhp_v100_mend_1224 import filed  # noqa: E402, F401
from flliper.srt import formhp_model_switches as MS  # noqa: E402
from flliper.srt import formhp_pf2b_switches as SW  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_peer as BP  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_bytes as VB  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_copies as VC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
VA, VB_, CPU, DONE, NSH = LC.VA, LC.VB, LC.CPU, LC.LN.DONE, LC.NSH


class Lock:
    """The lock that holds records and loads off, and who asks it."""

    def __init__(self):
        self.held, self.times = False, 0

    def __enter__(self):
        assert not self.held
        self.held, self.times = True, self.times + 1

    def __exit__(self, *a):
        self.held = False


def look_at(c, lock=None, **kw):
    return VB.Look(c.lane, lock or Lock(), **kw)


def spoil(c, l, e, field="w2", byte=5):
    """One byte of his row is another one. -> his row"""
    r = c.ing.local_of(l, e)
    c.x.view(l)[field][r * NSH:(r + 1) * NSH].reshape(-1).view(torch.uint8)[byte] ^= 0x41
    return r


def errors(caplog):
    return [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]


def test_every_home_once_round_the_card_and_all_are_their_own(filed, caplog):  # noqa: F811
    c, seen = filed, []
    lk = look_at(c)
    find = lk.next_home
    lk.next_home = lambda: seen.append(find()) or seen[-1]
    assert all(lk.look() is True for _ in range(16)) and not errors(caplog)
    assert sorted(seen) == [(l, e, e) for l in range(2) for e in range(8)] and lk.rounds == 0
    assert lk.look() is True and lk.rounds == 1 and seen[-1] == seen[0]
    assert "the bytes of 17 homes held against their records, 0 differ" in lk.told() and lk.looked == 0


@pytest.mark.parametrize("field, byte, n", [("w13", 0, 1), ("g2", 15, 1), ("c13", 2, 1)])
def test_one_wrong_byte_is_named_and_the_expert_read_again(filed, caplog, field, byte, n):  # noqa: F811
    c = filed
    was = {k: c.x.view(1)[k].clone() for k, _dt, _n in LC.FIELDS}
    r = spoil(c, 1, 5, field, byte)
    lk = look_at(c)
    got = [lk.look() for _ in range(16)]
    assert got.count(False) == 1 and got.count(True) == 15
    said = errors(caplog)
    assert len(said) == 1 and f"WRONG BYTES seat={LC.SEAT}: layer 1 expert 5 in row {r} differs from its record: {field}: {n} bytes from byte {byte} on" in said[0]
    assert "16 homes held against their records, 1 differ" in lk.told()
    BP.peer_tick(c.data)                                                                    # the card's next round boundary
    assert all(torch.equal(was[k], c.x.view(1)[k]) for k in was) and c.promised() == set() and c.whole(1, [5]) == {}
    assert "MENDED (wrong bytes): 1 expert(s)" in caplog.text and [lk.look() for _ in range(16)] == [True] * 16
    n = len(caplog.records)
    BP.peer_tick(c.data)
    assert len(caplog.records) == n                                                         # once


def test_a_sum_that_was_wrong_is_right_behind_the_look(filed):  # noqa: F811
    """What such a byte does: the expert counts with another number, no table shows it, the minute's look calls the card in order."""
    c = filed
    r = c.ing.local_of(0, 3)
    c.x.view(0)["w2"][r * NSH, 0] *= 2
    got, want, _terms, _ids = c.window(0, [3])
    assert np.linalg.norm(got - want) > 0.03 * np.linalg.norm(want) and c.promised() == set()
    lk = look_at(c)
    assert False in [lk.look() for _ in range(16)]
    BP.peer_tick(c.data)
    got, want, _terms, _ids = c.window(0, [3])
    assert np.linalg.norm(got - want) < 0.01 * np.linalg.norm(want)


def test_who_came_last_is_looked_at_first_every_other_time(filed):  # noqa: F811
    c = filed
    lk = look_at(c)
    c.data._bytes = lk
    assert c.load((0, 200, 9), (0, 201, 10), (1, 300, 9)) == [DONE] * 3
    assert c.record((0, 200, VB_, 9, -1), (0, 201, VB_, 10, -1), (1, 300, VB_, 9, -1), (0, 2, CPU, -1, 2)) is None
    assert c.record((1, 300, VA, 0, -1)) is None                                            # .. and one of them has gone on already
    homes = [lk.next_home() for _ in range(5)]
    assert [homes[0][:2], homes[2][:2]] == [(0, 201), (0, 200)] and [h[:2] for h in (homes[1], homes[3], homes[4])] == [(0, 0), (0, 1), (0, 3)]     # (2 lives elsewhere now)


def test_a_copy_that_waits_for_its_switch_is_no_home(filed):  # noqa: F811
    c = filed
    assert c.load((0, 210, 9)) == [DONE]
    c.x.view(0)["w13"][9 * NSH] = 7.0
    lk = look_at(c)
    assert all(lk.look() is True for _ in range(16)) and lk.homes() == 16


def test_the_row_is_read_while_records_and_loads_are_held_off_and_compared_behind_it(filed, monkeypatch):  # noqa: F811
    c, lock, when = filed, Lock(), []
    lk = look_at(c, lock)
    fetch, rec = lk.fetch, VB.record
    lk.fetch = lambda parts: when.append(("read", lock.held)) or fetch(parts)
    monkeypatch.setattr(VB, "record", lambda *a: when.append(("record", lock.held)) or rec(*a))
    assert lk.look() is True and when == [("read", True), ("record", False)] and lock.times == 1


def test_a_record_that_does_not_fit_its_check_sum_is_no_witness(filed, caplog):  # noqa: F811
    """The file has gone bad, not the card: nobody gives his row up for it."""
    c = filed
    f = c.data.io.form
    at = f.data_off + (0 * f.E + 0) * f.stride + 3
    with open(f.path, "r+b") as fh:
        fh.seek(at)
        b = fh.read(1)[0]
        fh.seek(at)
        fh.write(bytes([b ^ 0xFF]))
    assert look_at(c).look() is None
    said = errors(caplog)
    assert len(said) == 1 and "has check sum" in said[0] and "no word about the card" in said[0] and not c.data.__dict__.get("_wrong")
    BP.peer_tick(c.data)
    assert c.promised() == set() and c.whole(0, [0]) == {}


def test_a_card_that_does_not_read_again_keeps_him_and_names_him(filed, monkeypatch, caplog):  # noqa: F811
    c = filed
    monkeypatch.setenv(VC.MEND_ENV, "0")
    r = spoil(c, 0, 0)
    lk = look_at(c)
    assert lk.look() is False
    BP.peer_tick(c.data)
    assert c.ing.local_of(0, 0) == r and c.promised() == set() and len([s for s in errors(caplog) if "WRONG BYTES" in s]) == 1


def test_somebody_who_moved_on_before_the_boundary_is_let_go(filed):  # noqa: F811
    c = filed
    spoil(c, 0, 0)
    assert look_at(c).look() is False
    assert c.record((0, 0, CPU, -1, 0)) is None and c.load((0, 220, 0)) == [DONE] and c.record((0, 220, VB_, 0, -1)) is None
    BP.peer_tick(c.data)
    assert c.ing.local_of(0, 220) == 0 and c.promised() == set() and c.whole(0, [220]) == {}


def test_the_pace_and_the_switch(filed, monkeypatch):  # noqa: F811
    c, now = filed, [100.0]
    lk = look_at(c, clock=lambda: now[0])
    monkeypatch.setenv(VB.ENV, "160")                                                       # 16 homes: one every ten seconds
    assert lk.step() == VB.NAP_S and lk.looked == 1
    for _ in range(9):
        now[0] += 1.0
        lk.step()
    assert lk.looked == 1
    now[0] += 1.0
    lk.step()
    assert lk.looked == 2
    monkeypatch.setenv(VB.ENV, "0")
    now[0] += 100
    assert lk.step() == VB.NAP_S and lk.looked == 2 and "2 homes" in lk.told() and lk.told() == ""
    monkeypatch.setenv(VB.ENV, "0.016")                                                     # (a search: as fast as it goes)
    assert lk.step() < 0.01 and lk.looked == 1
    monkeypatch.delenv(VB.ENV)
    assert VB.every() == 7200.0 and VB.ENV in SW.NAMES
    assert {f: d[VB.ENV] for f, d in MS.DEFAULTS.items() if d.get(VB.ENV, "0") != "0"} == {MS.QWEN: "60"}      # (its experts change their form on the way to a V100: all of them once a minute)


def test_the_minutes_line_says_what_was_looked_at(filed, monkeypatch, caplog):  # noqa: F811
    c, now = filed, [5.0]
    monkeypatch.setattr(VC.time, "monotonic", lambda: now[0])
    c.look()
    lk = look_at(c)
    assert lk.look() is True
    now[0] += 61
    with caplog.at_level("INFO"):
        c.look()
    assert "; the bytes of 1 homes held against their records, 0 differ" in caplog.text and lk.looked == 0


def test_a_record_that_names_a_copy_on_its_way_makes_the_rounds_wait_for_it(filed, monkeypatch, caplog):  # noqa: F811
    """The host names a copy only behind the card's answer that it is whole. Should it ever not: the order on the card is right, the log says so, and the copy's late answer books no word about a home."""
    c, waits = filed, []
    monkeypatch.setattr(VC, "_stream", lambda ing: NS(wait_stream=waits.append))
    c.data.io.stream = "the loader's"
    q = c.post((0, 230, 9), (0, 231, 10))
    c.look()                                                                                # begun, not answered
    assert set(VC.coming(c.data)) == {(0, 230), (0, 231)}
    assert c.record((0, 230, VB_, 9, -1)) is None and waits == ["the loader's"]
    said = errors(caplog)
    assert len(said) == 1 and "makes 1 expert(s) at home here whose bytes are still on their way ((0, 230))" in said[0] and c.hooks.stats["early"] == 1
    c.look()
    assert c.done(q) == [DONE, DONE] and VC.coming(c.data) == {} and set(c.data._shadow) == {(0, 231)} and c.whole(0, [230]) == {}
    assert c.record((0, 231, VB_, 10, -1)) is None and len(errors(caplog)) == 1 and c.whole(0, [230, 231]) == {}


def test_a_refused_record_makes_nobody_wait(filed, monkeypatch, caplog):  # noqa: F811
    c = filed
    c.post((0, 230, 9))
    c.look()
    c.data.io.form.bad = frozenset({(0, 61)})
    assert c.record((0, 230, VB_, 9, -1), (0, 61, VB_, 10, -1)) is not None                 # (61 has no bytes anywhere: the whole record is refused)
    assert not c.data.__dict__.get("_early") and c.hooks.stats.get("early", 0) == 0
    c.look()
    assert (0, 230) in c.data._shadow                                                       # the copy is whole and waits for its switch


# ---- the 422B's cards: the row is the checkpoint's bytes ------------------------------------------------------------------------------------------------------------
def _exl3(rig):  # noqa: F811
    ing = RAW.V100RawIngest(rig["lib"], log=lambda s: None)
    return NS(ing=ing, data=NS(seat=2, io=NS(form=None)), loader=None)


def test_an_exl3_row_against_the_checkpoint(rig, caplog):  # noqa: F811
    ld = _exl3(rig)
    assert VB.witness(ld) and ld.ing.rows_are_records
    lk = VB.Look(ld, Lock())
    assert [lk.look() for _ in range(5)] == [True] * 5 and lk.homes() == 5 and not errors(caplog)      # five experts on two layers of different bit rates
    row = ld.ing.x.read_slot(1, 1)                                                          # expert 5 of layer 1
    k = sorted(row)[0]
    was = row[k].clone()
    row[k].reshape(-1).view(torch.uint8)[7] ^= 1
    got = [lk.look() for _ in range(5)]
    row[k].copy_(was)
    assert got.count(False) == 1 and f"layer 1 expert 5 in row 1 differs from its record: {k}: 1 bytes from byte 7 on" in errors(caplog)[0]
    assert all(torch.equal(E3._bytes(a), E3._bytes(b)) for a, b in zip(ld.ing.x.read_slot(1, 1).values(), ld.ing.checkpoint_row(1, 5).values()))


def test_a_form_without_a_record_says_so_and_is_not_looked_at(rig, caplog, monkeypatch):  # noqa: F811
    ld = _exl3(rig)
    monkeypatch.setattr(ld.ing.x, "fmt", "mxfp4", raising=False)
    monkeypatch.setattr(ld.ing, "dev", "cuda")
    monkeypatch.setattr(threading, "Thread", lambda **k: pytest.fail("a thread for nothing"))
    with caplog.at_level("INFO"):
        assert VB.start(ld, Lock()) is None
    assert "has no record to hold its rows against" in caplog.text and ld.ing.checkpoint_row(0, 1) is None


def test_the_loader_of_a_card_starts_the_look_and_a_card_without_cuda_does_not(filed, monkeypatch, caplog):  # noqa: F811
    c, made = filed, []
    monkeypatch.setattr(VB.threading, "Thread", lambda **k: made.append(k) or NS(start=lambda: made.append("started")))
    assert VB.start(c.lane, Lock()) is None and made == []
    monkeypatch.setattr(c.ing, "dev", "cuda")
    with caplog.at_level("INFO"):
        lk = VB.start(c.lane, Lock())
    assert isinstance(lk, VB.Look) and made[1] == "started" and made[0]["daemon"] and made[0]["target"] == lk.run and c.data._bytes is lk and "ON: every home of this card" in caplog.text


def test_the_thread_looks_until_the_loader_stops_and_an_error_ends_nothing(filed, monkeypatch, caplog):  # noqa: F811
    c, naps = filed, []
    lk = look_at(c)
    monkeypatch.setenv(VB.ENV, "0.001")
    monkeypatch.setattr(VB.time, "sleep", lambda s: naps.append(s) or (setattr(c.lane, "_stop", True) if len(naps) >= 4 else None))
    real, n = lk.look, [0]

    def look():
        n[0] += 1
        if n[0] in (2, 3):
            raise OSError("the file is gone")
        return real()

    lk.look = look
    lk.run()
    assert n[0] == 4 and lk.looked == 2 and [r.getMessage() for r in caplog.records if "a look failed" in r.getMessage()] == ["FORMHP-V100-BYTES a look failed: OSError: the file is gone"]
