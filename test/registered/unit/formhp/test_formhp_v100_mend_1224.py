# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (pd-v100): an expert the tables give a V100 and whose bytes are not in his row is read again from the card's own form file -- for a record that names him (the refusal ended
start 15), and behind the minute's look (start 14 went on without him). The card of test_formhp_v100_lost_copy_1224, every class its own, with a real form file beside it."""
from __future__ import annotations

import os
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_v100_lost_copy_1224 as LC  # noqa: E402
from test_formhp_v100_lost_copy_1224 import card, sim  # noqa: E402, F401 -- the fixtures
from flliper.srt.layers.moe import formhp_bufswap_peer as BP  # noqa: E402
from flliper.srt.layers.moe import formhp_formstore as FS  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_copies as VC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")
VB, CPU, HOST, DONE = LC.VB, LC.CPU, LC.HOST, LC.LN.DONE


def _file(path, wrong=()):
    """The form file as formhp_formstore_build writes one: every expert's record; ``wrong`` experts carry somebody else's bytes (and their own check sums: the file cannot tell)."""
    table, rb, stride = FS.record_layout({k: ((LC.NSH, 1), getattr(torch, dt)) for k, dt, _n in LC.FIELDS})
    hdr = FS.make_header(FS.FORM_ONECAT, {"interleaved": False}, table, rb, stride, LC.LAYERS, LC.EXPERTS, "fp")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    os.ftruncate(fd, int(hdr["data_off"]) + LC.LAYERS * LC.EXPERTS * stride)
    crc = np.zeros(LC.LAYERS * LC.EXPERTS, np.uint32)
    for l in range(LC.LAYERS):
        for e in range(LC.EXPERTS):
            rec = np.zeros(stride, np.uint8)
            for f, v in zip(table[:2], LC.numbers(l, e + 1 if (l, e) in wrong else e)):
                rec[f["offset"]:f["offset"] + f["nbytes"]] = v.view(np.uint8)
            crc[l * LC.EXPERTS + e] = zlib.crc32(rec[:rb].tobytes())
            os.pwrite(fd, rec.tobytes(), int(hdr["data_off"]) + (l * LC.EXPERTS + e) * stride)
    os.pwrite(fd, crc.tobytes(), int(hdr["crc_off"]))
    hdr["complete"] = True
    FS.write_header(fd, hdr)
    os.close(fd)
    return FS.FormStore(str(path), 1, form=FS.FORM_ONECAT, geometry={"interleaved": False}, fields=table, fingerprint="fp", readers=2, log=lambda s: None)


@pytest.fixture
def filed(card, tmp_path):  # noqa: F811
    card.data.io.form = _file(tmp_path / "f.bin")
    return card


def _lose(c, l, e):
    """His bytes are gone, the tables do not know (what start 14 did 79 times over)."""
    r = c.ing.local_of(l, e)
    c.ing.release(l, e)
    c.pass_.refresh_ids([l], c.ing.owner)
    return r


@pytest.mark.parametrize("file", [True, False], ids=["with his record", "without"])
def test_a_copy_that_breaks_while_a_record_makes_a_home_of_it(card, tmp_path, file):  # noqa: F811
    """The host names a copy the card has not answered for, and the copy comes to nothing (the engine's lane out of the RAM, formhp_peer_ram: known at its end alone). Half an expert is never at home: he is read from
    the card's own file into that row, or the record is refused before it has changed anything."""
    c = card
    if file:
        c.data.io.form = _file(tmp_path / "f.bin")
    q = c.post((0, 70, 9))
    c.look()
    assert c.ing.local_of(0, 70) == 9 and (0, 70) in VC.coming(c.data)                  # the arena has had him since the load began
    c.x.view(0)["w2"][9 * LC.NSH:10 * LC.NSH] = 0.0                                     # .. and this is what came of him
    c.data._ram = LC.NS(coming={(0, 70): LC.NS(through=lambda: False)})
    got = c.record((0, 70, VB, 9, -1))
    if file:
        assert got is None and c.hooks.stats["read_again"] == 1
    else:
        assert got is not None and "no DOWN slot carries its bytes" in got[0] and c.ing.local_of(0, 70) is None and c.promised() == set()
    assert c.whole(0, [70] if file else [0, 1]) == {}
    c.data._ram = None
    c.look()                                                                            # the loader hears of the end now: it answers FAIL, and the row is as it was
    assert c.done(q) == [LC.LN.FAIL] and c.whole(0, [70] if file else [0, 1]) == {} and c.ing.local_of(0, 70) == (9 if file else None)
    assert c.load((0, 71, 10)) == [DONE] and c.record((0, 71, VB, 10, -1)) is None and c.whole(0, [71]) == {}


def test_the_card_proves_it_once_and_nothing_is_changed(filed, caplog):
    c = filed
    was = {k: c.x.view(0)[k].clone() for k, _dt, _n in LC.FIELDS}
    with caplog.at_level("INFO"):
        assert VC.prove(c.hooks) is True
    assert "proof passed: expert (0, 7) taken out of row 7, found missing, read back from the card's form file bit for bit" in caplog.text and not [r for r in caplog.records if r.levelname == "ERROR"]
    assert all(torch.equal(was[k], c.x.view(0)[k]) for k in was) and c.promised() == set() and c.hooks.stats["read_again"] == 0
    assert c.whole(0, list(range(8))) == {} and c.data.shadow_slots() == {}


@pytest.mark.parametrize("why", ["another expert's bytes", "no record of him"])
def test_a_card_that_cannot_says_so_and_holds_what_it_held(card, tmp_path, why, caplog):  # noqa: F811
    c = card
    c.data.io.form = _file(tmp_path / "f.bin", wrong={(0, 7)} if why.startswith("another") else ())
    if why.startswith("no"):
        c.data.io.form.bad = frozenset({(0, 7)})
    assert VC.prove(c.hooks) is False and "proof FAILED on this card" in caplog.text
    assert c.promised() == set() and c.whole(0, list(range(8))) == {}                   # expert 7 is back, from what the card had kept of him
    c.data.io.form = _file(tmp_path / "g.bin")
    _lose(c, 0, 3)
    c.data._to_mend = True
    assert BP.peer_tick(c.data) == 0 and c.promised() == {(0, 3)}                       # .. and from now on it only names


def test_a_record_whose_bytes_never_came_is_served_from_the_file(filed, caplog):
    """Start 15's end: the switch names an expert whose copy is gone (his row, and a row he lies next to)."""
    c = filed
    assert c.load((0, 50, 9), (0, 51, 10), (0, 52, 12)) == [DONE] * 3
    c.ing.release(0, 50)                                                                # the copy was given back, whoever did it; the book still has it
    got = c.record((0, 50, VB, 9, -1), (0, 51, VB, 10, -1), (0, 52, VB, 11, -1))        # (52 lies in 12, the record says 11)
    assert got is None and c.promised() == set() and c.whole(0, [50, 51, 52]) == {}
    assert "DEFECT survived: 2 expert(s) entered this card without their bytes" in caplog.text and c.hooks.stats["read_again"] == 2 and c.hooks.stats["refused"] == 0
    assert c.ing.local_of(0, 52) == 11 and int(c.ing.state[0][12]) == 0 and c.data.shadow_slots() == {} and c.data._shadow_at == {}


def test_all_of_a_record_or_none(filed):
    c = filed
    c.data.io.form.bad = frozenset({(0, 61)})
    got = c.record((0, 60, VB, 9, -1), (0, 61, VB, 10, -1))                             # nobody brought either, one has no record
    assert got is not None and "no DOWN slot carries its bytes" in got[0] and c.ing.local_of(0, 60) is None and c.hooks.stats["refused"] == 1
    got = c.record((0, 62, VB, 2, -1))                                                  # row 2 is somebody's home
    assert got is not None and c.promised() == set() and c.whole(0, [2]) == {}
    c.data.io.form = None
    assert c.record((0, 63, VB, 9, -1)) is not None                                     # a form without a file: refused by name, as start 15


def test_who_is_missing_at_the_minutes_look_is_there_at_the_next_boundary(filed, monkeypatch, caplog):
    c = filed
    now = [5.0]
    monkeypatch.setattr(VC.time, "monotonic", lambda: now[0])
    assert c.load((0, 70, 9)) == [DONE] and c.record((0, 70, VB, 9, -1)) is None
    rows = [_lose(c, 0, 70), _lose(c, 1, 4)]
    assert rows == [9, 4] and set(c.whole(0, [70])) == {70}                             # start 14: the sum lacks him and nobody says so
    assert c.load((0, 71, 9)) == [DONE]                                                 # (.. and a copy of somebody else has come into his row)
    now[0] += 61
    c.look()
    assert "MISSING, their share is in no sum: (0, 70) -> row 9, lies in none, (1, 4) -> row 4, lies in none" in caplog.text
    BP.peer_tick(c.data)                                                                # the card's next round boundary
    assert c.promised() == set() and c.whole(0, [70]) == {} and c.whole(1, [4]) == {}
    assert "MENDED (the last look): 2 expert(s)" in caplog.text and "2 read again from the form file" in caplog.text and c.data.shadow_slots() == {}
    n = len(caplog.records)
    BP.peer_tick(c.data)
    assert len(caplog.records) == n                                                     # once


@pytest.mark.parametrize("whose", ["somebody's copy in his row", "his own copy in another row"])
@pytest.mark.parametrize("bytes_", ["there", "on their way"])
@pytest.mark.parametrize("by", ["the look", "a record"])
def test_a_copy_makes_way_on_the_stream_it_was_written_on(filed, monkeypatch, whose, bytes_, by):
    """The copy's bytes run on the loader's stream. Freed on the round's, its event stood IN FRONT of them: the old copy could land over the expert just read again. Behind the loader's stream the
    row's event waits for them, and what is read into the row next waits for that event."""
    c, loader, went = filed, object(), []
    x, at = (71, 9) if whose.startswith("somebody") else (70, 11)
    if by == "the look":
        assert c.load((0, 70, 9)) == [DONE] and c.record((0, 70, VB, 9, -1)) is None
        _lose(c, 0, 70)
    elif whose.startswith("somebody"):
        pytest.skip("a record whose row a copy holds is refused before (bring: only free rows)")
    assert c.load((0, x, at)) == [DONE]
    if bytes_ == "on their way":                                                        # the lane has not booked it yet
        VC.strike(c.data, 0, x)
        VC.coming(c.data)[(0, x)] = at
    monkeypatch.setattr(c.data.io, "stream", loader, raising=False)
    real = c.ing.release
    monkeypatch.setattr(c.ing, "release", lambda l, e, stream=None: (went.append((l, e, stream)), real(l, e))[1])
    ingest = c.ing.ingest_form
    monkeypatch.setattr(c.ing, "ingest_form", lambda *a, **k: (went.append(("read", a[1], None)), ingest(*a, **k))[1])
    if by == "the look":
        VC.mend(c.hooks, "test")
    else:
        assert VC.bring(c.hooks, np.array([[0, 70, VB, 9, -1]]), "test")
    assert went[:2] == [(0, x, loader), ("read", 70, None)], went                        # freed there, and before the missing one is read
    assert c.ing.local_of(0, 70) == 9 and (0, x) not in VC.coming(c.data) and c.data.shadow_slots() == {}


def test_a_former_resident_makes_way_on_the_rounds_stream(filed, monkeypatch):
    """Somebody whom the tables have sent away and who still lies there was READ by rounds: his row's event stands behind them."""
    c, went = filed, []
    assert c.load((0, 70, 9)) == [DONE] and c.record((0, 70, VB, 9, -1)) is None
    _lose(c, 0, 70)
    assert c.load((0, 71, 9)) == [DONE]
    VC.strike(c.data, 0, 71)                                                             # no copy of the loader's: nobody's book names him
    monkeypatch.setattr(c.data.io, "stream", object(), raising=False)
    real = c.ing.release
    monkeypatch.setattr(c.ing, "release", lambda l, e, stream=None: (went.append((l, e, stream)), real(l, e))[1])
    VC.mend(c.hooks, "test")
    assert went == [(0, 71, None)] and c.ing.local_of(0, 70) == 9                        # (None: this rig's round has no stream)


def test_the_loaders_stream_is_found_where_the_card_has_none_of_its_own(filed, monkeypatch):
    c, st = filed, object()
    monkeypatch.setattr(c.data.io, "stream", None, raising=False)
    monkeypatch.setitem(BP._PEER, id(c.data), __import__("types").SimpleNamespace(stream=st))
    assert VC._writes_on(c.data) is st


def test_a_loss_found_behind_a_record_is_mended_with_it(filed, caplog):
    c = filed
    _lose(c, 0, 5)
    assert c.load((0, 80, 9)) == [DONE] and c.record((0, 80, VB, 9, -1)) is None        # another expert's switch in that layer
    assert c.promised() == set() and c.whole(0, [5, 80]) == {} and "MENDED (record 1): 1 expert(s)" in caplog.text


def test_switched_off_it_only_names(filed, monkeypatch):
    c = filed
    monkeypatch.setenv(VC.MEND_ENV, "0")
    assert VC.prove(c.hooks) is None
    _lose(c, 0, 5)
    VC.mend(c.hooks, "test")
    assert c.promised() == {(0, 5)} and c.record((0, 90, VB, 9, -1)) is not None


def test_tables_that_give_one_row_to_two_are_left_as_they_are(filed, caplog):
    c = filed
    c.tm.slot_of[0, 3] = c.tm._host_tabs[1][0, 3] = 4                                   # both 3 and 4 in row 4: no loss of bytes, a defect of the tables
    got = VC.mend(c.hooks, "test")
    assert (got["missing"], got["read"], got["left"]) == (1, 0, 1) and c.ing.local_of(0, 4) == 4 and "(0, 3) -> row 4, lies in 3" in caplog.text


def _cascade(c):
    """The old way into the card's rows: the arena hook's own choice of the row for a LAND."""
    from flliper.srt.layers.moe import formhp_arena_1cat as A1

    io = c.data.io
    io.stats, io._reused, io.errors, io.mb_mode, io._refused = {"reused": 0, "pair_rows": 0, "refused": 0}, set(), (A1.V100IngestError,), "ckpt", None
    for name in ("_row_for", "_refuse", "detail", "_stage_wanted"):
        setattr(io, name, getattr(A1.OneCatArenaIO, name).__get__(io))
    return lambda l, e, r: io._row_for(c.data, l, e, r), A1


def test_the_cascades_landing_on_a_rank_goes_into_the_named_row_or_nowhere(filed):
    """Six experts of a layer onto rows with copies, one with his own copy elsewhere. Before: "no spare row", or another row than the host names -- and the windows ask by row."""
    c = filed
    row_for, A1 = _cascade(c)
    assert c.load(*[(0, 300 + r, r) for r in range(8, 16)]) == [DONE] * 8                # every free row of the layer carries a copy
    for i, (e, r) in enumerate(((400, 8), (401, 9), (402, 10), (403, 11), (404, 12))):
        assert row_for(0, e, r) == r and c.ing.local_of(0, 300 + r) is None and (0, 300 + r) not in c.data.shadow_slots(), i
    assert row_for(0, 314, 13) == 13 and c.ing.local_of(0, 314) is None and c.ing.local_of(0, 313) is None                # his own copy lay in 14, somebody's in 13
    assert row_for(0, 315, 15) is None and (0, 315) in c.data.io._reused and c.data.shadow_slots() == {(0, 315): 15}      # .. and one who lies where the host wants him stays
    with pytest.raises(A1.ArenaRefused, match="no spare row"):                          # a home in the named row, free rows beside it: refused, not put next door
        row_for(0, 405, 2)
    assert c.ing.local_of(0, 2) == 2 and c.promised() == set()
    c.data._hooks = None                                                                # the old external peer (its lookups come by expert) goes on as it was
    assert row_for(0, 405, 2) in c.ing.free_slots(0)


def test_lent_rows_are_nobodys_loss(filed, monkeypatch, caplog):
    """An image phase: the card's rows are lent, no round asks it; the minute's look stays quiet and nothing is read into them."""
    c = filed
    now = [5.0]
    monkeypatch.setattr(VC.time, "monotonic", lambda: now[0])
    own, state = c.ing.owner[0].copy(), c.ing.state[0].copy()
    c.ing.owner[0][:], c.ing.state[0][:] = -1, VC.LENT
    with caplog.at_level("INFO"):
        c.look()
    assert "16 lie in the row they name, 0 do not" in caplog.text and "; 16 rows lent (look 1" in caplog.text and not c.data.__dict__.get("_to_mend")
    c.ing.owner[0][:], c.ing.state[0][:] = own, state
    assert c.promised() == set() and VC.mend(c.hooks, "test") is None
