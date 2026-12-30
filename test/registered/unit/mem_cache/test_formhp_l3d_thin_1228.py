# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3D: when the store needs room, every second state goes out of the middle of a conversation that rests, before anybody loses a section. Its pages stay; whoever goes on at the end finds everything, and
whoever goes back into the middle computes from the state in front of it.

The tree, the jobs of the write thread and the read are the real ones, as in test_formhp_l3d_sections_1228. CPU only."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import logging
import os
import random
from array import array

import numpy as np
import pytest
import torch

from flliper.srt import formhp_l3d as L3
from flliper.srt.mem_cache.storage.file import l3d_native as nat
from test_formhp_l3d_1221 import ROW_IDX, ROW_KV, _no_tier_left_behind, _pattern  # noqa: F401 -- (the fixture)
from test_formhp_l3d_sections_1228 import DAY, HOUR, anchors_on_disk, boot, clock, comes_back, evict_one, nothing_is_broken, on_disk, path_of, root, tokens_of  # noqa: F401 -- (the fixtures)

ENDS = [40, 90, 130, 170, 230, 260, 310, 350, 400]


@pytest.fixture(autouse=True)
def _attributes(tmp_path):
    try:
        os.setxattr(tmp_path, L3.LINK, b"0 - 1")
    except OSError as exc:
        pytest.skip(f"this file system keeps no attributes: {exc}")


def write(server, tokens, ends):
    """The end of a turn over ``tokens`` with states at ``ends``, by the write thread's own way; token i lies in row i."""
    for layer, kv in enumerate(server.kv.full_kv_pool.layer_streams):
        for rows, kind, n in ((kv.host_k, 0, ROW_KV), (kv.host_v, 1, ROW_KV), (server.kv.index_k_buffer_pool[layer], 2, ROW_IDX)):
            rows[: len(tokens)] = torch.from_numpy(np.stack([_pattern(layer, i, t, kind, n) for i, t in enumerate(tokens)]))
    server.l3._persist(L3.PersistJob("r", array("q", tokens), None, [torch.arange(len(tokens))], max(ends), [(d, torch.tensor([1])) for d in ends], [], []))


def room(server, states=1):
    """The store needs room for so many states, and nothing beside it: what an eviction does first (:meth:`L3D._evict`). -> how many it found"""
    st = server.l3.store
    size = max(nb for ent in st.states.values() for nb, _w in ent.values())
    with st.lock:
        paths, nbytes = st._thin(int((states - 0.5) * size))
    st.write_links()
    assert nat.unlink(paths) == len(paths) and nbytes in (0, *(k * size for k in range(1, len(paths) + 1)))
    return len(paths)


def test_every_second_state_goes_and_the_first_and_the_last_ones_stay(monkeypatch, clock, root, caplog):
    s = boot(monkeypatch, root)
    t = tokens_of(1, 400)
    write(s, t, ENDS)
    clock.now += DAY
    pages = set(on_disk(root)[0])
    with caplog.at_level(logging.INFO):
        evict_one(s)
    gone = [d for d in reversed(ENDS) if d not in anchors_on_disk(root, t)]
    assert gone and gone == [260, 170, 90][: len(gone)] and f"THIN {len(gone)} state(s)" in caplog.text, "from the end on, and the last three stay"
    assert room(s, 9) == 3 - len(gone) and room(s, 9) == 0, "each one in the middle stands for two now"
    assert anchors_on_disk(root, t) == [40, 130, 230, 310, 350, 400] and set(on_disk(root)[0]) == pages and not nothing_is_broken(root, [t])
    assert comes_back(monkeypatch, root, t) == 400
    L3._L3D = s.l3
    evict_one(s)
    assert anchors_on_disk(root, t)[:5] == [40, 130, 230, 310, 350][: len(anchors_on_disk(root, t))] and not nothing_is_broken(root, [t]), "what goes next are sections"


@pytest.mark.parametrize("most, left", (("1", ENDS), ("2", [40, 130, 230, 310, 350, 400]), ("4", [40, 130, 310, 350, 400]), ("9", [40, 310, 350, 400])))
def test_how_many_stay_is_a_switch(monkeypatch, clock, root, most, left):
    """"1" = as before: the last section goes instead."""
    monkeypatch.setenv(L3.ENV_THIN, most)
    s = boot(monkeypatch, root)
    t = tokens_of(1, 400)
    write(s, t, ENDS)
    clock.now += DAY
    assert room(s, 9) == len(ENDS) - len(left) and anchors_on_disk(root, t) == left
    evict_one(s)
    assert anchors_on_disk(root, t) == left[: len(anchors_on_disk(root, t))] != left and not nothing_is_broken(root, [t])


def test_nobody_who_has_been_here_lately_loses_one(monkeypatch, clock, root):
    s = boot(monkeypatch, root)
    old, new = tokens_of(1, 400), tokens_of(2, 400)
    write(s, old, ENDS)
    clock.now += 5 * HOUR
    write(s, new, ENDS)
    assert room(s, 9) == 0, "nobody has rested for six hours yet"
    evict_one(s)                                              # (the older one loses its end)
    left = anchors_on_disk(root, old)
    assert left == ENDS[: len(left)] != ENDS and anchors_on_disk(root, new) == ENDS
    clock.now += 2 * HOUR
    assert room(s, 9) > 0 and anchors_on_disk(root, new) == ENDS and anchors_on_disk(root, old)[-1] == left[-1]
    assert not nothing_is_broken(root, [old, new])


@pytest.mark.parametrize("restart", (False, True))
def test_somebody_goes_back_to_the_very_place_of_a_state_that_has_gone(monkeypatch, clock, root, restart):
    """The place where the answer he does not like began. He computes from the state in front of it, what he writes stands on the pages that are there, and when either of the two goes the other one is whole."""
    s = boot(monkeypatch, root)
    a = tokens_of(1, 400)
    write(s, a, ENDS)
    clock.now += DAY
    assert room(s, 9) == 3 and 90 not in anchors_on_disk(root, a) and 260 not in anchors_on_disk(root, a)
    if restart:
        s = boot(monkeypatch, root)
    b = a[:260] + tokens_of(7, 160)
    _req, _lk, rj = s.arrive_and_restore("back", b + [1])
    assert rj.ok and rj.d == 230
    clock.now += 60
    write(s, b, [40, 130, 230, 260, 330, 420])                # (its own state at that place again: it is somebody's now)
    assert anchors_on_disk(root, b) == [40, 130, 230, 260, 330, 420] and not nothing_is_broken(root, [a, b])
    clock.now += 2 * DAY
    while anchors_on_disk(root, a)[-1] > 260:
        evict_one(s)
        assert not nothing_is_broken(root, [a, b])
    assert anchors_on_disk(root, b)[-1] == 420 and comes_back(monkeypatch, root, b) == 420


def test_a_place_where_two_paths_part_keeps_its_state(monkeypatch, clock, root):
    s = boot(monkeypatch, root)
    start = tokens_of(1, 170)
    a, b = start + tokens_of(3, 230), start + tokens_of(4, 230)
    write(s, a, ENDS)
    write(s, b, ENDS)
    clock.now += DAY
    while room(s):
        assert not nothing_is_broken(root, [a, b])
    for t in (a, b):
        assert anchors_on_disk(root, t)[-3:] == [310, 350, 400] and {40, 170} <= set(anchors_on_disk(root, t)), "both ends are whole, and so is the place they part at"
    assert comes_back(monkeypatch, root, a) == comes_back(monkeypatch, root, b) == 400


def test_the_last_three_are_those_of_every_conversation(monkeypatch, clock, root):
    """Two part behind 170; one of them ends soon after. MUTANT (counted to the farthest end): 130 goes, the third one from the end for the short one."""
    s = boot(monkeypatch, root)
    start = tokens_of(1, 180)
    far, near = start + tokens_of(3, 220), start + tokens_of(4, 40)
    write(s, far, ENDS)
    write(s, near, [40, 90, 130, 170, 220])
    clock.now += DAY
    while room(s):
        pass
    assert anchors_on_disk(root, near)[-3:] == [130, 170, 220] and anchors_on_disk(root, far)[-3:] == [310, 350, 400]
    assert 260 not in anchors_on_disk(root, far) and not nothing_is_broken(root, [far, near])


def test_a_state_that_comes_back_can_go_again(monkeypatch, clock, root):
    """The conversation was in the card's memory with all its states: the end of the next answer writes those that had gone. RED before: the ones behind them went on standing for two, and nothing could go any more."""
    s = boot(monkeypatch, root)
    t = tokens_of(1, 400)
    write(s, t, ENDS)
    for _ in range(3):
        clock.now += DAY
        assert room(s, 9) == 3 and anchors_on_disk(root, t) == [40, 130, 230, 310, 350, 400]
        write(s, t, ENDS)
        assert anchors_on_disk(root, t) == ENDS and {n for _d, _b, n in s.l3.store.links.values()} == {1}


def test_an_attribute_that_makes_no_sense_ends_nothing(monkeypatch, clock, root):
    s = boot(monkeypatch, root)
    t = tokens_of(1, 400)
    write(s, t, ENDS)
    names, states = path_of(t)[1], on_disk(root)[1]
    itself, wrong = states[names[170]], states[names[230]]
    os.setxattr(itself, L3.LINK, f"170 {itself.name[: -len(L3.STATE_EXT)]} 1".encode())
    os.setxattr(wrong, L3.LINK, f"5 {states[names[350]].name[: -len(L3.STATE_EXT)]} 1".encode())
    os.setxattr(states[names[310]], L3.LINK, b"no numbers")
    clock.now += DAY
    s = boot(monkeypatch, root)
    room(s, 9)
    while on_disk(root)[1]:
        assert evict_one(s) > 0
        assert not nothing_is_broken(root, [t])


def test_the_next_server_knows_what_lies_behind_what(monkeypatch, clock, root):
    """And takes no more than this one would have: a state that stands for two stands for two there."""
    s = boot(monkeypatch, root)
    t = tokens_of(1, 400)
    write(s, t, ENDS)
    clock.now += DAY
    for k in range(4):
        s = boot(monkeypatch, root)
        assert len(s.l3.store.links) == len(anchors_on_disk(root, t)) and room(s) == (k < 3)
    assert anchors_on_disk(root, t) == [40, 130, 230, 310, 350, 400]


def test_what_nobody_has_used_since_the_builds_before_is_left_alone(monkeypatch, clock, root):
    """Nothing says which of its states lie behind each other: it goes by its age, as it did."""
    s = boot(monkeypatch, root)
    t = tokens_of(1, 400)
    write(s, t, ENDS)
    for e in on_disk(root)[1].values():
        os.removexattr(e, L3.LINK)
    clock.now += DAY
    s = boot(monkeypatch, root)
    assert not s.l3.store.links and room(s, 9) == 0 and anchors_on_disk(root, t) == ENDS
    write(s, t + tokens_of(2, 30), [430])                     # used again: from here on it is known
    clock.now += DAY
    assert room(s, 9) == 3 and anchors_on_disk(root, t + tokens_of(2, 30)) == [40, 90, 170, 260, 350, 400, 430]


def test_a_disk_without_attributes_is_said_once(monkeypatch, clock, root, caplog):
    def no(*_a):
        raise OSError(95, "Operation not supported")

    s = boot(monkeypatch, root)
    monkeypatch.setattr(L3.os, "setxattr", no)
    t = tokens_of(1, 400)
    with caplog.at_level(logging.WARNING):
        write(s, t, ENDS)
        write(s, t + tokens_of(2, 50), [450])
    assert caplog.text.count("keeps no attributes") == 1
    clock.now += DAY
    assert room(s, 9) == 3 and not nothing_is_broken(root, [t + tokens_of(2, 50)]), "this server knows it by itself"


@pytest.mark.parametrize("seed", range(8))
def test_whatever_goes_out_of_the_middle_no_state_loses_a_page_and_no_conversation_its_end(monkeypatch, clock, root, seed):
    """Conversations that part anywhere, uses, rests and evictions at random, on this server and on the next."""
    dice = random.Random(seed)
    monkeypatch.setenv(L3.ENV_THIN, dice.choice("2234"))
    s = boot(monkeypatch, root)
    talks, thinned = [tokens_of(0, 60)], 0
    for _step in range(60):
        clock.now += dice.choice((1, 30, HOUR, 7 * HOUR))
        if dice.random() < 0.55:
            t = dice.choice(talks)
            if len(talks) < 7 and dice.random() < 0.4:
                t = t[: dice.randrange(20, len(t) + 1)]
            t = t + tokens_of(len(talks) + 10, dice.randrange(20, 120)) if len(t) < 700 else t
            talks.append(t)
            write(s, t, sorted({len(t), *(dice.randrange(1, len(t) + 1) for _ in range(dice.randrange(1, 5)))}))
        elif on_disk(root)[1]:
            whole = [t for t in talks if len(t) in anchors_on_disk(root, t) and not any(len(o) > len(t) and o[: len(t)] == t for o in talks)]
            pages = set(on_disk(root)[0])
            thinned += room(s, dice.choice((1, 2, 9)))
            assert all(anchors_on_disk(root, t)[-1] == len(t) for t in whole) and set(on_disk(root)[0]) == pages
            if dice.random() < 0.5:
                evict_one(s)
        if dice.random() < 0.15:
            s = boot(monkeypatch, root)
        nothing_is_broken(root, talks)
        st = s.l3.store
        with st.lock:
            assert set(st.links) <= {(fh, *k) for fh, ent in st.states.items() for k in ent}
    assert thinned > 0
