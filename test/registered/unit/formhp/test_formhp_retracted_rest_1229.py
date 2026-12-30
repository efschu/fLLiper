# SPDX-License-Identifier: Apache-2.0
"""A request that was retracted in its answer is read again with what it has said. Whoever asks how much of it is left, while it waits or half read, hears of all of it (formhp_chunk_fit.fill_rows, rest_rows, uncached_rows):
counted by the question alone the piece in which that ends and the answer begins was booked as its last few rows, and ran as wide as any other."""
import pathlib
import re
import types

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_same_again as again
from flliper.srt import formhp_scheduler_hooks as H
from flliper.srt.pdflip import d_twin_pass

ASKED, SAID, READ = 8_200, 40_000, 8_192


def req(rid="r", asked=ASKED, said=SAID, read=READ, **kw):
    return types.SimpleNamespace(rid=rid, origin_input_ids=[1] * asked, output_ids=[2] * said, prefix_indices=[0] * read, last_node="a node", **kw)


def sched(chunked=None, *waiting):
    return types.SimpleNamespace(chunked_req=chunked, waiting_queue=list(waiting), running_batch=None, page_size=1, get_num_allocatable_reqs=lambda bs: 8, forward_ct=5)


def test_the_piece_in_which_the_question_ends_and_the_answer_begins_is_booked_at_its_width():
    """8 rows of the question are left, and 40 000 of the answer: the pass runs as wide as it may, and is booked so."""
    first, more = H.pass_shape_forecast(sched(req()))
    assert (first, more) == (ASKED + SAID - READ, False)
    fit = types.SimpleNamespace(even_on=False, page=1)
    assert cf.ChunkFit._carried_rows(fit, 8192, first, more) == 8192
    assert H.pass_shape_forecast(sched(req(said=0)))[0] == ASKED - READ         # (a prompt nobody has retracted: as ever)


def test_what_waits_and_what_is_half_read_is_counted_alike():
    r = req()
    assert cf.fill_rows(r) == ASKED + SAID and cf.rest_rows(r) == cf.uncached_rows(r) == ASKED + SAID - READ
    assert H.pass_prefix_forecast(sched(None, r)) == READ
    assert cf.uncached_rows(types.SimpleNamespace(origin_input_ids=None)) == 0


def test_who_stands_in_front_of_a_twin_stands_there_with_all_he_has(monkeypatch):
    seen = []
    monkeypatch.setattr(d_twin_pass, "enabled", lambda: True)
    monkeypatch.setattr(d_twin_pass, "put_back_for_sure", lambda r, start, ahead, page: seen.append((r.rid, start, [(o.rid, a, n) for o, a, n in ahead])))
    H.twins_behind(sched(req("half"), req("waits", read=3_000), req("new", said=0, read=0)))
    rest = ASKED + SAID
    assert seen == [("waits", 3_000, [("half", READ, rest - READ)]), ("new", 0, [("half", READ, rest - READ), ("waits", 3_000, rest - 3_000)])]


def test_the_next_chunk_of_a_half_read_answer_is_a_whole_one():
    assert ke.demand_air(sched(req()), 4096, 1) == 4096 and ke.demand_air(sched(req(said=0)), 4096, 1) == ASKED - READ


@pytest.mark.parametrize("said,why", [(SAID, "others or the room"), (0, "the last")], ids=["his answer comes behind it", "nothing does"])
def test_a_pass_is_the_last_one_when_nothing_is_left(monkeypatch, said, why):
    r = req(said=said)
    monkeypatch.setattr(again, "facts", lambda s, f: "as they are now")
    rec = {"req": r, "width": 4096, "done": READ - 4096, "ct": 4, "facts": "as they were"}
    assert again._changed(sched(r), types.SimpleNamespace(_ran=(5, 4096)), 4096, rec) == why


def test_nobody_counts_by_the_question_alone():
    """Of the modules that decide what a pass takes."""
    here = pathlib.Path(cf.__file__).parent
    alone = re.compile(r"len\([\w.\[\]]*origin_input_ids\)\)?\s*-\s*(?:int\()?(?:len\(|rows|done|_?uncached_rows)")
    found = [f"{p.name}: {line.strip()[:120]}" for p in sorted(here.glob("formhp_*.py")) for line in p.read_text().splitlines() if alone.search(line)]
    assert not found, found
