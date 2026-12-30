# SPDX-License-Identifier: Apache-2.0
"""How many GGUF experts stand side by side in a recorded round's grid (expfmt/kernel_impl/gguf_side.py), on the host simulation: the bits do not change with it, the start draws the rounds this card gets and takes what its clock
says, and whatever goes wrong leaves eight."""
import contextlib
import inspect
import logging
import os
import shutil
import types

import pytest
import test_deepseek_v41_small_1229 as small
import torch

from flliper.srt import formhp_vram_ledger as ledger
from flliper.srt.expfmt.kernel_impl import gguf_routed as gr
from flliper.srt.expfmt.kernel_impl import gguf_side as gs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
H, I, E = 1024, 256, 12


@pytest.fixture(scope="module", autouse=True)
def lib(tmp_path_factory):
    if shutil.which("g++") is None or shutil.which("make") is None:
        pytest.skip("needs make and g++")
    os.environ["FLLIPER_FORMHP_GRAPH_LIB_DIR"] = str(tmp_path_factory.mktemp("lib"))
    yield gr.load("sim")
    del os.environ["FLLIPER_FORMHP_GRAPH_LIB_DIR"]


@pytest.fixture(autouse=True)
def card(monkeypatch):
    """A card that has shown gguf_routed right for two pairs of types, and nothing chosen."""
    monkeypatch.setattr(gr, "_CHECKED", {(0, 19, 19): True, (0, 19, 16): True})
    monkeypatch.setattr(gr, "SIDE", {})
    monkeypatch.setattr(gs, "CALLS", 4)
    monkeypatch.delenv(gs.ENV, raising=False)


def _fields(t2, places, g):
    return gr.made(19, places, 2 * I, H, 0.03, g), gr.made(t2, places, H, I, 0.02 if t2 == 19 else 0.006, g)


def _blocks(n=4, here=3):
    """Layers of which this card holds the ``here`` experts asked for least, in places that are not their numbers."""
    g, out = torch.Generator().manual_seed(5), []
    for l in range(n):
        t2 = 19 if l % 2 else 16
        at = torch.full((E,), -1, dtype=torch.int32)
        at[E - here:] = torch.arange(here, dtype=torch.int32).flip(0)
        out.append((*_fields(t2, here, g), 19, t2, at, torch.arange(E, 0, -1).double() ** 2 * 10))
    return out


def _clock(us):
    """The ways run, and take what ``us(rows, experts side by side)`` says."""
    ran = []

    def times(ways, device):
        got = []
        for way in ways:
            seen, real = [], gr.run
            gr.run = lambda x, gu, down, t1, t2, *a, **k: seen.append((len(x), gr.side_by_side(0, t1, t2, len(x)))) or real(x, gu, down, t1, t2, *a, **k)
            try:
                way()
            finally:
                gr.run = real
            assert len(set(seen)) == 1
            ran.append((*seen[0], len(seen)))
            got.append(us(*seen[0]) * len(seen))
        return got
    times.ran = ran
    return times


@pytest.mark.parametrize("experts", [1, 3, 11])
def test_the_bits_are_the_same_however_many_stand_side_by_side(experts):
    """Fewer experts than places, and more: a block then has several, one behind the other."""
    g = torch.Generator().manual_seed(experts)
    gu, down = _fields(19, 12, g)
    ids = torch.full((4, 3), -1, dtype=torch.int32)
    ids.view(-1)[: experts] = torch.arange(experts, dtype=torch.int32)
    x, w = torch.randn((4, H), generator=g).to(torch.bfloat16), torch.rand((4, 3), generator=g) + 0.1
    want = gr.exact(x, gu, down, 19, 19, ids, w, 10.0)
    got = []
    for n in gs.WAYS:
        with gs._with(0, (19, 19), 4, n):
            assert gr.side_by_side(0, 19, 19, 4) == n
            got.append(gr.run(x, gu, down, 19, 19, ids, w, 10.0))
    assert gr.SIDE == {} and all(torch.equal(got[0], y) for y in got[1:]) and float((got[0].double() - want).norm() / want.norm()) < 3e-2


@pytest.mark.parametrize("experts, side", [(0, 8), (1, 8), (1, 2), (3, 8), (3, 2), (11, 8)])
def test_a_block_without_an_expert_unpacks_nothing(experts, side):
    """32 blocks of the first matrix and 32 of the second for every place in the grid that has somebody, none for the others; the answer is the one of blocks that all unpack theirs."""
    g = torch.Generator().manual_seed(experts)
    gu, down = _fields(19, 12, g)
    ids = torch.full((4, 3), -1, dtype=torch.int32)
    ids.view(-1)[: experts] = torch.arange(experts, dtype=torch.int32)
    x, w = torch.randn((4, H), generator=g).to(torch.bfloat16), torch.rand((4, 3), generator=g) + 0.1
    lib = gr.load("sim")
    lib.formhp_gguf_routed_sim_staged()
    with gs._with(0, (19, 19), 4, side):
        got = gr.run(x, gu, down, 19, 19, ids, w, 10.0)
    assert lib.formhp_gguf_routed_sim_staged() == min(experts, side) * (2 * I // 16 + H // 32)
    want = gr.exact(x, gu, down, 19, 19, ids, w, 10.0)
    assert not got.any() if not experts else float((got.double() - want).norm() / want.norm()) < 3e-2


def test_the_rounds_are_those_this_card_gets():
    """Drawn by how often everybody is asked for: a card with the rare ones has few of them, and a round without any is not among them."""
    got = gs.rounds_of(_blocks(), 3, 3)
    assert len(got) == 4 and all(tuple(ids.shape) == (3, 3) and ids.dtype == torch.int32 and bool((ids >= 0).any()) for _b, ids in got)
    many = lambda here: sum(int(ids[ids >= 0].unique().numel()) for _b, ids in gs.rounds_of(_blocks(here=here), 3, 3))  # noqa: E731
    assert many(3) < many(E) and many(3) <= 8
    assert gs.rounds_of([(*b[:4], torch.full((E,), -1, dtype=torch.int32), b[5]) for b in _blocks()], 3, 3) == []


def test_the_start_takes_what_the_clock_says(caplog):
    """Two at two and three rows, eight at ten: for each pair of types; a round's launches then have them, and no other round's."""
    times = _clock(lambda rows, n: {8: 50.0, 4: 40.0, 2: 30.0, 1: 35.0}[n] if rows <= 3 else {8: 50.0}.get(n, 50.0 + n))
    with caplog.at_level(logging.INFO, logger=gs.logger.name):
        got = gs.settle(_blocks(), (3, 2, 10), 3, 10.0, times=times, sizes=(H, I))
    assert got == {(19, t2, T): (2 if T <= 3 else 8) for t2 in (19, 16) for T in (2, 3, 10)}
    assert gr.SIDE == {(0, 19, t2, T): 2 for t2 in (19, 16) for T in (2, 3)} and gr.side_by_side(0, 19, 19, 10) == gr.side_by_side(0, 19, 19, 7) == gr.GROUPS == 8
    assert {n for _T, n, _c in times.ran} == {8, 4, 2, 1} and {c for *_x, c in times.ran} == {4}
    assert "with 8 / 4 / 2 / 1 experts side by side" in caplog.text and "2: 50 / 40 / 30 / 35 -> 2 (" in caplog.text and "10: 50 / 54 / 52 / 51 -> 8 (" in caplog.text and "4 of 6 rounds have fewer than 8" in caplog.text


@pytest.mark.parametrize("held", [True, False])
def test_a_card_that_is_faster_than_the_host_has_its_times(monkeypatch, caplog, held):
    """The start of 29.12., on all five cards: a layer's launches took the host longer than the card, so 512 of them in front of the clock put it no further behind than one. Something has to hold it that costs the host one launch;
    with these launches again in its place there is no time, and eight stay."""
    c, real = small.Clock(monkeypatch, 5.0), gr.run

    def run(x, gu, down, t1, t2, *a, **k):
        c.host += 60.0
        c.card = max(c.card, c.host) + 5.0 * gr.side_by_side(0, t1, t2, len(x))
        return real(x, gu, down, t1, t2, *a, **k)

    monkeypatch.setattr(gr, "run", run)
    if not held:
        monkeypatch.setattr(small.M, "held", lambda device: lambda: setattr(c, "host", c.host + 60.0) or setattr(c, "card", max(c.card, c.host) + 40.0))
    with caplog.at_level(logging.INFO, logger=gs.logger.name):
        got = gs.settle(_blocks(), (2, 3), 3, 10.0, sizes=(H, I))
    if held:
        assert set(got.values()) == {1} and len(got) == 4 and "2: 40 / 20 / 10 / 5 -> 1 (" in caplog.text and "NOT IN USE" not in caplog.text
    else:
        assert got == {} == gr.SIDE and "no time can be read; 8 experts side by side, as before" in caplog.text


def test_a_long_round_is_asked_in_its_pieces():
    most = min(gr.ROWS, gr.LANES // 3)
    got = gs.settle(_blocks(2), (most + 5, 2 * most), 3, 10.0, times=lambda ways, device: [4.0, 3.0, 2.0, 1.0], sizes=(H, I))
    assert {T for *_p, T in got} == {5, most} and set(got.values()) == {1}


@pytest.mark.parametrize("what", ["another answer", "no numbers", "the clock", "no room", "a word", "nobody checked", "no experts here"])
def test_whatever_goes_wrong_leaves_eight(monkeypatch, caplog, what):
    blocks, times, real = _blocks(), lambda ways, device: [4.0, 3.0, 2.0, 1.0], gr.run
    gr.SIDE[0, 19, 19, 3] = 4                                    # (of an earlier start of this process)
    if what in ("another answer", "no numbers"):
        by = 1 + 1e-3 if what == "another answer" else float("nan")
        monkeypatch.setattr(gr, "run", lambda x, gu, down, t1, t2, *a, **k: real(x, gu, down, t1, t2, *a, **k) * (by if gr.side_by_side(0, t1, t2, len(x)) == 1 else 1.0))
    if what == "the clock":
        times = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no time can be read"))  # noqa: E731
    if what == "no room":
        monkeypatch.setattr(ledger, "scope", lambda *a, **k: (_ for _ in ()).throw(ledger.ScopeOverFreeError("planted")))
    if what == "a word":
        monkeypatch.setenv(gs.ENV, "many")
    if what == "nobody checked":
        monkeypatch.setattr(gr, "_CHECKED", {})
    if what == "no experts here":
        blocks = [(*b[:4], torch.full((E,), -1, dtype=torch.int32), b[5]) for b in blocks]
    with caplog.at_level(logging.INFO, logger=gs.logger.name):
        assert gs.settle(blocks, (3,), 3, 10.0, times=times, sizes=(H, I)) == {}
    assert gr.side_by_side(0, 19, 16, 3) == 8 and (what == "no experts here" or gr.side_by_side(0, 19, 19, 3) == 8)
    assert {"nobody checked": "do not serve here", "no experts here": ""}.get(what, "NOT IN USE") in caplog.text


def test_what_it_takes_is_booked(monkeypatch):
    booked = []

    @contextlib.contextmanager
    def scope(name, mib, lent=False):
        booked.append((name, mib))
        yield
        booked.append("gone")

    monkeypatch.setattr(ledger, "scope", scope)
    gs.settle(_blocks(), (3, 12), 3, 10.0, times=lambda ways, device: [1.0] * 4, sizes=(H, I))
    assert booked == [(gs.POST, gs._need_mib(12, 3, H, I)), "gone"] and 2 <= gs._need_mib(32, 6, gr.HIDDEN, gr.INTER) <= 64


def test_the_switch_names_a_number(monkeypatch):
    monkeypatch.setenv(gs.ENV, "2")
    fail = lambda *a, **k: pytest.fail("not timed")  # noqa: E731
    assert set(gs.settle(_blocks(), (3,), 3, 10.0, times=fail, sizes=(H, I)).values()) == {2} and gr.SIDE == {(0, 19, 19, 3): 2, (0, 19, 16, 3): 2}
    monkeypatch.setenv(gs.ENV, "8")
    assert set(gs.settle(_blocks(), (3,), 3, 10.0, times=fail, sizes=(H, I)).values()) == {8} and gr.SIDE == {}


def test_a_second_recording_has_eight(monkeypatch):
    """formhp_peer_graph records rounds twice inside this, and the switch file takes one or the other."""
    from flliper.srt import formhp_peer_graph as pg

    gr.SIDE[0, 19, 19, 3] = 2
    with pg._todays_chain():
        assert gr.side_by_side(0, 19, 19, 3) == 8
    assert gr.side_by_side(0, 19, 19, 3) == 2


def test_a_v100_says_himself_what_he_has(monkeypatch):
    b = _blocks(2)
    x = types.SimpleNamespace(one=True, act="q8", layers=[0, 1], li={0: 0, 1: 1}, f={"w13": {0: b[0][0], 1: b[1][0]}}, w2={0: b[0][1], 1: b[1][1]}, types={0: (19, 19, 16), 1: (19, 19, 19)}, g2l=torch.stack([b[0][4], b[1][4]]))
    seen = []
    monkeypatch.setattr(gs, "settle", lambda blocks, rows, k, limit: seen.append((blocks, rows, k)) or {})
    heat = torch.stack([b[0][5], b[1][5]]).numpy()
    gs.at_construction(None, types.SimpleNamespace(lib=x), lambda l: pytest.fail("he is not asked by the table"), heat, (2, 3), 3)
    (blocks, rows, k), = seen
    assert rows == [2, 3] and k == 3 and all(one[0] is two[0] and one[1] is two[1] and one[2:4] == two[2:4] and torch.equal(one[4], two[4]) and torch.equal(one[5], two[5]) for one, two in zip(blocks, b))
    gs.at_construction(None, types.SimpleNamespace(lib=types.SimpleNamespace(one=False)), None, heat, (2,), 3)
    gs.at_construction({0: types.SimpleNamespace()}, None, None, heat, (2,), 3)
    assert len(seen) == 1, "another format has no such launches"


def test_every_card_is_asked_in_front_of_its_recordings():
    from flliper.srt import formhp_construct as fc

    src = inspect.getsource(fc.construct_rank)
    side, tiles = src.index("_gs.at_construction("), src.index("_gt.at_construction(")
    assert side < tiles < src.index("ex = FormhpExchangeV2(") and src.rindex("    if use_cuda:\n", 0, side) > src.rindex("arenas is not None", 0, side)
