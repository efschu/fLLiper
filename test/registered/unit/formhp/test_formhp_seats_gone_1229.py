# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SEATS-GONE: a partner card leaves the recorded rounds while the server runs, and comes back.

CPU only, on the REAL kernel bodies (formhp_xchg_kernels.cu over the host simulation) and the 5090's own backend:
  * the boot self-test on the simulated kernels, for every tail, block size and number of partners, and that it sees each planted fault;
  * whole rounds of one 5090 and four partners: with every seat, without one, without two, with all again; the sum is the one of the seats that are there, the window of the others keeps every byte;
  * the kernels that know no counts; a tail that runs while the word has changed; a map that still gives a missing card an expert;
  * the word's owner: what it refuses, what it says, an older library."""
from __future__ import annotations

import logging
import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_card_on_host_1223 as coh  # noqa: E402
import formhp_npeer_golden_1106 as golden  # noqa: E402
import test_formhp_qwen_seat_rows_1223 as T  # noqa: E402
import test_formhp_qwen_seat_rows_real_1223 as R  # noqa: E402
import test_formhp_xchg_npeer_1106 as N4  # noqa: E402
from flliper.srt import formhp_peer_graph as pg  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt.formhp_placement import peer_tier  # noqa: E402
from flliper.srt.layers.formhp_tolerance import tol_pair  # noqa: E402
from flliper.srt.layers.moe import formhp_door as D  # noqa: E402
from flliper.srt.layers.moe import formhp_graph_ops as ops  # noqa: E402
from flliper.srt.layers.moe import formhp_seat_rows as SR  # noqa: E402
from flliper.srt.layers.moe import formhp_seats_gone as G  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

LAYERS, E, ROWS = T.LAYERS, T.E, T.ROWS
KERNELS = pathlib.Path(ops.CSRC_DIR) / "formhp_xchg_kernels.cu"


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    lib = T._build(str(tmp_path_factory.mktemp("gone")))
    assert G.bind(lib)
    return lib


@pytest.fixture(autouse=True)
def _env(request, monkeypatch):
    monkeypatch.setenv(topo.PEER_CARDS_ENV, T.CARDS)
    monkeypatch.delenv(SR.ENV, raising=False)
    monkeypatch.setattr(ops, "_RAM_SEATS", 0)
    yield
    if "sim" in request.fixturenames:
        lib = request.getfixturevalue("sim")
        assert lib.formhp_xchg_gone(0, None) == 0 and lib.formhp_xchg_seatrows_config(0, None) == 0 and lib.formhp_xchg_ram_seats(0, None) == 0


def _word(lib):
    def config(seats):
        assert lib.formhp_xchg_gone(int(seats), None) == 0
    return config


def _tails(lib, *, threads=64, order=0, blocks=3):
    X, Dp, vp, i32 = ops.XchgEndpointNC, ops.DoorEndpointC, T.vp, T.i32
    lib.formhp_simn_tailx.argtypes = [X, Dp, vp, vp, vp, i32, vp, i32, i32, i32, i32, vp, vp, vp, vp, i32, i32, i32]

    def quick(x, d, total, out, slots, rows, layer, seat, cold, dctl, gctl):
        assert lib.formhp_simn_tailx(x, d, total.data_ptr(), out.data_ptr(), None, ops.TAIL_HOW_QUICK, slots.data_ptr(), T.TOPK, rows, layer, 2, seat.data_ptr(), cold.data_ptr(),
                                     dctl.data_ptr(), gctl.data_ptr(), blocks, threads, order) == 0
    return {"the tail": N4._tail_grid_n(lib, blocks, order, threads), "the quick tail": quick}


def _selftest(lib, *, part_bytes=2, threads=64, order=0, n_peers=4, tails=None):
    x, d = golden.sim_endpoints(part_bytes, n_peers=n_peers)
    assert G.bind(lib)
    return G.selftest(N4._put_grid_n(lib, order, threads), tails or _tails(lib, threads=threads, order=order), _word(lib), xep=x, dep=d, experts=E, max_rows=ROWS, device="cpu")


# -- the boot self-test ------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("part_bytes,threads,order,n_peers,rows,ram", [(2, 64, 0, 4, (), 0), (2, 160, 1, 4, (2, 3), 0), (4, 7, 1, 4, (), 0), (2, 1, 0, 3, (), 0), (2, 64, 1, 6, (0, 5), 0), (2, 64, 0, 4, (0, 1, 2, 3), 0),
                                                                       (2, 64, 1, 4, (2, 3), 0b1000), (2, 64, 0, 4, (2, 3), 0b1100), (2, 64, 1, 6, (1, 3, 5), 0b101010), (2, 64, 0, 4, (3,), 0b0111)])
def test_the_self_test_passes_whoever_gets_only_its_rows(sim, part_bytes, threads, order, n_peers, rows, ram):
    """``ram``: seats that may own experts in host RAM. In the word the leader of the put gives its blocks such a bit stands for that beside a seat that gets only its rows, and for a missing seat beside one that does not."""
    assert sim.formhp_xchg_seatrows_config(SR.mask_of(rows), None) == 0 and sim.formhp_xchg_ram_seats(ram, None) == 0
    ok, why = _selftest(sim, part_bytes=part_bytes, threads=threads, order=order, n_peers=n_peers)
    assert ok, why
    assert why.startswith(f"{4 * n_peers} cases")


GRID, TAIL, QUICK = "formhp_putgrid_body(", "formhp_tail_body(", "formhp_tail_quick("
FAULTS = {
    "a header goes to the missing card": (GRID, "if (((gone >> p) & 1u) != 0u) continue;\n                formhp_st_wt_v4(xep", "formhp_st_wt_v4(xep"),
    "ids and weights go there": (GRID, "if (((gone >> p) & 1u) != 0u) continue;\n            uint8_t* ids_dst", "uint8_t* ids_dst"),
    "the flag goes there": (GRID, "if (((gone >> p) & 1u) != 0u) continue;\n                if (formhp_readback_seat", "if (formhp_readback_seat"),
    "h goes there in the last layer": (GRID, "&& ((s_gone >> s) & 1u) == 0u) status |=", ") status |="),
    "the tail is not told": ("formhp_xchg_settle_and_count(", "((gone >> p) & 1u) != 0u ? FORMHP_XCHG_SEAT_GONE : (formhp_u64) cnt[p]", "(formhp_u64) cnt[p]"),
    "a lookup of the missing card's is passed over": ("formhp_xchg_settle_and_count(", "if (gone == 0u) return;", "return;"),
    "another seat is named": ("formhp_xchg_settle_and_count(", "FORMHP_PARTICIPANT_PEER0 + p, (formhp_u64) seq, (formhp_u64) cnt[p], 0ull", "FORMHP_PARTICIPANT_PEER0, (formhp_u64) seq, (formhp_u64) cnt[p], 0ull"),
    "the last layer waits for it": (TAIL, "c != FORMHP_XCHG_SEAT_GONE && (last || c != 0ull)", "(last || c != 0ull)"),
    "the tail puts off its answer": (TAIL, "if (!s_want[seat] && ((gone >> seat) & 1u) == 0u)", "if (!s_want[seat])"),
    "the quick tail waits for it": (QUICK, "if (sq_w[COUNT + s] == FORMHP_XCHG_SEAT_GONE) {\n            gone |= 1u << s;\n        } else if", "if"),
    "the quick tail puts off its answer": (QUICK, "((want | gone) >> s)", "(want >> s)"),
    "another seat's RAM bit is lost beside a missing one": (GRID, "((s_ram_here & rs) | (s_gone", "((s_gone != 0u ? 0u : s_ram_here & rs) | (s_gone"),
    "another seat's RAM bit is read as missing": (GRID, "FORMHP_PUTGRID_RAM_SHIFT)) & ~rseats;", "FORMHP_PUTGRID_RAM_SHIFT));"),
}


def test_the_self_test_sees_every_planted_fault(tmp_path):
    src = KERNELS.read_text(encoding="utf-8")
    for i, (name, (body, old, new)) in enumerate(FAULTS.items()):
        at = src.index(" " + body)
        end = src.index("\n}\n", at)
        assert src[at:end].count(old) == 1, (name, src[at:end].count(old))
        d = tmp_path / str(i)
        d.mkdir()
        lib = T._build(str(d), src=src[:at] + src[at:end].replace(old, new) + src[end:])
        if "RAM bit" in name:
            assert lib.formhp_xchg_seatrows_config(0b1100, None) == 0 and lib.formhp_xchg_ram_seats(0b1000, None) == 0
        ok, why = _selftest(lib)
        assert not ok, f"{name}: {why}"


# -- whole rounds ------------------------------------------------------------------------------------------------------------------------------------------------------
class World(T.World):
    """T.World in which the cards of ``out`` do nothing at all."""

    out = ()

    def partner(self, s, layer, knows):
        if s not in self.out:
            super().partner(s, layer, knows)

    def empty(self, *seats):
        """Their experts are somebody else's now (here: in nobody's sum)."""
        for s in seats:
            self.tier[self.tier == peer_tier(s)] = 0

    def leave(self, *seats):
        self.empty(*seats)
        self.out = seats
        _word(self.lib)(SR.mask_of(seats))

    def words(self, s, no):
        """A seat's arrival and credit words as they stood had it been there up to round ``no`` - 1 (the exchange does this before a card comes back)."""
        x = self.x
        use = (int(x.counter_base) + (no * LAYERS - 1) * int(x.max_uses_per_window) + 1) & 0xFFFFFFFF
        for win, off in ((self.peer[s], int(x.peer_req_flag_off)), (self.peer[s], int(x.peer_consumed_flag_off)), (self.host, int(x.host_part_flag_off[s]))):
            win[off: off + 4].view(torch.int32)[0] = ops._i32(use)


@pytest.mark.parametrize("grid", [True, False])
@pytest.mark.parametrize("part_bytes,rows", [(2, (2, 3)), (4, ()), (2, ())])
def test_cards_leave_and_come_back(sim, part_bytes, rows, grid):
    T._reset(sim)()
    w = World(sim, 24, part_bytes, masked=(5,))
    kw = dict(seats=rows, grid=grid) if grid else dict(grid=False)
    full = w.tier.clone()
    assert tol_pair(w.round(3, **kw), T._want(w).float())[0]
    for no, out in ((4, (3,)), (5, (3,)), (6, (2, 3)), (7, (0,)), (8, (0, 1, 2, 3)), (9, ())):
        back = [s for s in w.out if s not in out]
        for s in back:
            w.words(s, no)
        w.tier.copy_(full)
        w.leave(*out)
        before = [p.clone() for p in w.peer]
        answers = [w.host[int(w.x.host_part_slot_off[s]): int(w.x.host_part_slot_off[s]) + 16 + w.rows * T.HID * part_bytes] for s in range(4)]
        for s in out:
            answers[s][:] = 0xFF                                                                 # NaN: nobody may read it
        got = w.round(no, **kw)
        assert not bool(got.isnan().any()) and tol_pair(got, T._want(w).float())[0], (no, out)
        assert [torch.equal(a, b) for a, b in zip(before, w.peer)] == [s in out for s in range(4)], (no, out)
        assert [int(w.seat_ctl[s]) == G.SEAT_GONE for s in range(4)] == [s in out for s in range(4)] and not bool(w.seat_ctl[4:8].any())


def test_a_card_that_comes_back_after_hours_needs_fresh_words(sim):
    """64 uses a layer: 838 861 rounds of 40 layers on, a word of before counts as newer. With the words the exchange sets the round is whole."""
    w = World(sim, 8)
    w.x.max_uses_per_window = 64
    far = (1 << 31) // (64 * LAYERS) + 5
    e = T._peer_ep(2, 1)
    assert e.counter_base == w.x.counter_base
    real = T._peer_ep
    try:
        def ep(*a, **kw):
            p = real(*a, **kw)
            p.max_uses_per_window = 64
            return p

        T._peer_ep = ep
        full = w.tier.clone()
        w.round(3)
        w.leave(3)
        w.round(4)
        old = int(w.host[int(w.x.host_part_flag_off[3]):][:4].view(torch.int32)[0]) & 0xFFFFFFFF
        use = (int(w.x.counter_base) + far * LAYERS * 64 + 1) & 0xFFFFFFFF
        assert (old - use) & 0xFFFFFFFF < 1 << 31, "the word of before would be taken for this round's"
        for s in range(4):
            w.words(s, far)
        w.tier.copy_(full)
        w.leave()
        assert tol_pair(w.round(far), T._want(w).float())[0]
    finally:
        T._peer_ep = real


def test_the_tail_goes_by_its_put_even_if_the_word_has_changed(sim):
    """The word belongs between two rounds. Should it come between a put and its tail, that layer is still whole: every seat was asked, every seat is waited for."""
    T._reset(sim)()
    w = World(sim, 16)
    w.empty(3)
    real, turned = w._tail, []
    w._tail = lambda *a: (_word(sim)(0b1000), turned.append(1), real(*a), _word(sim)(0))
    assert tol_pair(w.round(5, seats=(3,)), T._want(w).float())[0] and len(turned) == LAYERS


PLACES = range(1, 6)                                                                    # in front of round 1, .. in front of round 4, behind it


@pytest.mark.parametrize("back", [False, True], ids=["leaves", "comes back"])
def test_the_word_at_every_place_of_rounds_that_were_sent_ahead(sim, back):
    """Four rounds stand in the stream. The map in which seat 3 has no expert comes into force at every place among them, the word at every place, the card stops (or starts) at every place. A round is whole or
    it ends by name -- never a sum without somebody's share. And with the order the switch keeps (the map first, then word and card at one place; the other way round coming back) every round is whole."""
    T._reset(sim)()
    none_wrong = whole = named = 0
    for table in PLACES:
        for word in PLACES:
            for card in {word, table, 1, 5}:
                w = World(sim, 6, seed=table)
                w.x.deadline_ns = 3_000_000
                full = w.tier.clone()
                w.empty(3)
                bare = w.tier.clone()
                w.tier.copy_(bare if back else full)
                w.out = (3,) if back else ()
                _word(sim)(0b1000 if back else 0)
                ended = None
                for no in range(1, 5):                                                  # the stream: what stands in front of a round is in force in it
                    if table == no:
                        w.tier.copy_(full if back else bare)
                    if word == no:
                        _word(sim)(0 if back else 0b1000)
                    if card == no:
                        w.out = () if back else (3,)
                        if back:
                            w.words(3, no)
                    asked, sending = w.partner, not (int(back) ^ int(word <= no))           # does the 5090 ask seat 3 in this round?
                    w.partner = lambda s, l, k, asked=asked, sending=sending: asked(s, l, k) if s != 3 or sending else None
                    w.state[pg.ST_ROUND] = no
                    want = T._want(w).float()
                    for l in range(LAYERS):
                        got = _layer(w, l)
                        if int(w.state[pg.ST_ABORT]):
                            ended = no, l
                            break
                        assert tol_pair(got, want[l])[0], f"map {table} word {word} card {card}: round {no} layer {l} is a wrong sum and nobody says so"
                        none_wrong += 1
                    del w.partner
                    if ended:
                        break
                in_order = word == card and (table >= word if back else table <= word)
                assert ended is None or not in_order, (table, word, card, ended)
                if in_order:
                    whole += 1
                named += ended is not None
    assert whole == 15 and named > 20 and none_wrong > 500


def _layer(w, layer):
    """T.World.layer up to the abort word, which the caller reads."""
    lib, rows, t = w.lib, w.rows, w.tier[layer]
    h, ids, wt = w.h[layer].contiguous(), w.ids[layer].contiguous(), w.w[layer].contiguous()
    total, out = w.own[layer].clone(), torch.zeros(rows, T.HID, dtype=torch.bfloat16)
    assert lib.formhp_simn_putgrid(w.x, w.d, h.data_ptr(), ids.data_ptr(), wt.data_ptr(), rows, layer, t.data_ptr(), E, w.seat_ctl.data_ptr(), w.none.data_ptr(), w.zero.data_ptr(),
                                   w.door_ctl.data_ptr(), w.gctl.data_ptr(), 3, -1, 3, 64, layer % 2) == 0
    if int(w.state[pg.ST_ABORT]):
        return None
    for s in range(4):
        w.partner(s, layer, True)
    try:
        w._tail(total, out, layer)
    except AssertionError:
        return None
    return total


def test_the_kernels_without_counts_leave_a_seat_out_too(sim):
    """The put and the adder of a server without FORMHP-TIERSKIP: every seat in every layer, but the ones that are gone."""
    sim.formhp_simn_put.argtypes = [ops.XchgEndpointNC, T.vp, T.vp, T.vp, T.i32, T.i32, T.i32]
    w = World(sim, 16)
    w.leave(1)
    w.state[pg.ST_ROUND] = 6
    before, want = w.peer[1].clone(), T._want(w).float()
    for l in range(LAYERS):
        h, ids, wt = w.h[l].contiguous(), w.ids[l].contiguous(), w.w[l].contiguous()
        total = w.own[l].clone()
        assert sim.formhp_simn_put(w.x, h.data_ptr(), ids.data_ptr(), wt.data_ptr(), w.rows, l, 64) == 0
        for s in range(4):
            w.partner(s, l, True)
        assert sim.formhp_simn_wait_add(w.x, total.data_ptr(), w.rows, l, 3, 64) == 0
        assert int(w.state[pg.ST_ABORT]) == 0 and tol_pair(total, want[l])[0]
    assert torch.equal(before, w.peer[1])


def test_the_library_knows_six_seats(sim):
    assert sim.formhp_xchg_gone(0b111111, None) == 0 and sim.formhp_xchg_gone(1 << 6, None) == 1
    assert sim.formhp_xchg_gone(0, None) == 0


# -- the word's owner, on the 5090's own backend ---------------------------------------------------------------------------------------------------------------------------
def _round(rig, no, out):
    """rig.round with the cards of ``out`` standing still: their windows keep every byte."""
    before = {s: rig.win[R.PEERS[s]].clone() for s in out}
    kept, rig.partners = rig.partners, list(rig.partners)

    class Still:
        def __init__(self, ep):
            self.ep = ep

        def wait(self, *a):
            pass

        put = wait

    for s in out:
        rig.partners[s] = Still(kept[s].ep)
    try:
        got = rig.round(no)[0]
    finally:
        rig.partners = kept
    base, size = int(kept[3].ep.req_slot_off) + 16, rig.rows * R.HID * 2
    for s in out:
        now = rig.win[R.PEERS[s]].clone()
        if s == 3:
            now[base: base + size] = before[s][base: base + size]                              # (the rig clears its own picture of that one)
        assert torch.equal(before[s], now), f"seat {s}"
    return got


def test_the_backend_takes_cards_out_and_lets_them_back(sim, monkeypatch, caplog):
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        rig = R.Rig(coh.CardLib(sim))
        assert rig.bind() and rig.be.tail_quick and isinstance(rig.be.gone, G.Gone), caplog.text
        assert any(r.getMessage().startswith(f"{G.MARK} SELFTEST OK: 16 cases") for r in caplog.records)
        gone, full = rig.be.gone, rig.tier.clone()
        asked, real = [], rig.be.lib.formhp_xchg_gone
        gone.backend = types.SimpleNamespace(n_peers=4, stream_fn=lambda: 4711,
                                             lib=types.SimpleNamespace(formhp_xchg_gone=lambda m, st: asked.append((m, st)) or real(m, None)))
        assert tol_pair(rig.want(), rig.round(1)[0])[0]
        rig.tier[rig.tier == peer_tier(3)] = 0
        assert gone.set(0b1000) is True and gone.set(0b1000) is False and gone.mask == 8
        assert tol_pair(rig.want(), _round(rig, 3, (3,)))[0]
        with pytest.raises(G.SeatsGoneError, match=r"seats 3 are out, as before: there are 4 seats, asked for 4"):
            gone.set(0b11000)
        assert tol_pair(rig.want(), _round(rig, 4, (3,)))[0]
        assert gone.set(0) is True and tol_pair(rig.want(), rig.round(5)[0])[0]                  # back, first without an expert
        rig.tier.copy_(full)
        assert tol_pair(rig.want(), rig.round(6)[0])[0]
        said = [r.getMessage() for r in caplog.records if "from the next round on" in r.getMessage() and r.getMessage().startswith(G.MARK)]
        assert {st for _w, st in asked} == {4711}, "the word goes into the rounds' own stream"
        assert said == [f"{G.MARK} from the next round on out of the rounds: seats 3", f"{G.MARK} from the next round on out of the rounds: seats none"]


def test_the_word_is_set_while_a_round_in_the_stream_waits_for_this_thread(sim, monkeypatch):
    """Rounds sent ahead wait on the card for rows this very thread lays (the Engram's, the drafter's). Whoever waited for the stream here would stand until a round gives up. So: no look at the card, no wait."""
    from flliper.srt import formhp_blocking_sync as BS

    def never(*a, **kw):
        raise AssertionError("waited for the card")

    class OnTheCard:
        def __getattr__(self, name):
            raise AssertionError(f"read the card's map ({name})")

        __eq__ = never
        __hash__ = None

    with coh.card(monkeypatch):
        rig = R.Rig(coh.CardLib(sim))
        assert rig.bind()
        for owner, name in ((torch.cuda, "synchronize"), (coh._Stream, "synchronize"), (coh._Event, "synchronize"), (coh._Event, "query"), (BS, "wait_stream"), (BS, "wait_event")):
            monkeypatch.setattr(owner, name, never)
        rig.be._tier_of, launched = OnTheCard(), len(rig.lib.log)
        assert rig.be.gone.set(0b1000) is True and rig.be.gone.set(0) is True and rig.be.gone.set(0) is False
        assert len(rig.lib.log) == launched, "a kernel that has not run before waits until the card is empty"


def test_an_expert_left_behind_ends_the_round_by_name(sim, monkeypatch):
    with coh.card(monkeypatch):
        rig = R.Rig(coh.CardLib(sim))
        assert rig.bind()
        assert sim.formhp_xchg_gone(0b1000, None) == 0                                              # past the owner of the word, who would have refused
        rig.state[pg.ST_ROUND] = 1
        none, zero = torch.full((rig.rows, R.TOPK), -1, dtype=torch.int32), torch.zeros(rig.rows, R.TOPK)
        rig.be.put_door_submit(0, rig.h[0].contiguous(), rig.ids[0].contiguous(), rig.w[0].contiguous(), none, zero)
        got = int(rig.state[pg.ST_ABORT])
        assert ((got >> 56) & 0xFF, (got >> 48) & 0xFF) == (int(D.ABORT_PEER_GONE), int(D.C["FORMHP_PARTICIPANT_PEER0"]) + 3)
        assert int(rig.state[int(D.C["FORMHP_DSTATE_LAST_VALUE"])]) == int((rig.tier[0][rig.ids[0].long()] == peer_tier(3)).sum()) > 0


def test_what_it_refuses_besides(monkeypatch):
    be = types.SimpleNamespace(n_peers=4, stream_fn=lambda: 0, lib=types.SimpleNamespace(formhp_xchg_gone=lambda w, st: 46))
    g = G.Gone(be)
    with pytest.raises(G.SeatsGoneError, match="there are 4 seats, asked for 4"):
        g.set(1 << 4)
    with pytest.raises(G.SeatsGoneError, match="the library said 46"):
        g.set(1)
    monkeypatch.setattr(ops, "_RAM_SEATS", 0b0010)
    with pytest.raises(G.SeatsGoneError, match="seats 1 may own experts in host RAM"):
        g.set(0b0011)
    assert g.mask == 0


@pytest.mark.parametrize("why", ["an older library", "a tail that is not armed", "the self-test says no", "the self-test raises"])
def test_a_server_that_cannot_says_so_and_runs_as_before(sim, monkeypatch, caplog, why):
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        rig = R.Rig(coh.CardLib(sim))
        if why == "an older library":
            monkeypatch.setattr(G, "bind", lambda lib: False)
        elif why == "a tail that is not armed":
            monkeypatch.setenv("FLLIPER_FORMHP_TAIL_GRID", "0")
        elif why == "the self-test says no":
            monkeypatch.setattr(G, "selftest", lambda *a, **kw: (False, "planted"))
        else:
            monkeypatch.setattr(G, "selftest", lambda *a, **kw: (_ for _ in ()).throw(OSError("planted")))
        assert rig.bind() and rig.be.gone is None
        line = [r.getMessage() for r in caplog.records if r.getMessage().startswith(G.MARK)]
        assert len(line) == 1 and "no card can be taken out" in line[0], line
        if why != "a tail that is not armed":
            assert tol_pair(rig.want(), rig.round(1)[0])[0]
