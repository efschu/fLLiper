"""FORMHP-RAM-SHARE: two partner cards take experts in host RAM off the processor, layer by layer, by an order in the request.

CPU only (Triton interpreter). The kernels against their twins in plain steps; the check of both sides' words; the table from measured times; the partner's side built by its own constructor over a real board; and a
server of one first card and two partners (the real protocol modules, integer weights) in which experts move between the tiers from round to round while every layer is dealt at random: every sum has to be the
right one, bit for bit, and both sides' words have to agree."""
from __future__ import annotations

import logging
import os
import random
import subprocess
import sys
import textwrap
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import formhp_wp11_kit as kit  # noqa: E402
import test_formhp_construct_wp11b as cw  # noqa: E402
import test_formhp_peerpipe_1026 as pp  # noqa: E402
from flliper.srt import formhp_graph_window as gw  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.srt.layers.moe import formhp_ram_share as RS  # noqa: E402
from flliper.srt.layers.moe import formhp_zc as Z  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_peerpipe_1026 import fabric_window_pointers, psim, world  # noqa: E402, F401

register_cpu_ci(est_time=120, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (RS.ENV, RS.ENV_MAX, "FLLIPER_FORMHP_ZC"):
        monkeypatch.delenv(k, raising=False)
    RS.install(None)
    yield
    RS.install(None)


# ---------------------------------------------------------------------------------------------------------------- the two kernels
def _board(L=3, R=20):
    """A board without a store: what both sides write into."""
    return types.SimpleNamespace(L=L, R=R, n_cards=5, active=True, ram_taken=np.zeros((RS.SEATS, RS.RING, L), dtype=np.int64), ram_ctl=np.zeros((RS.SEATS, RS.CTL), dtype=np.int64),
                                 offs=np.zeros((L, R, 2), dtype=np.int64), rows_here=lambda: np.ones((L, R), dtype=bool))


def _host(sh, K=6, rows=8, E=32, tier=None, round_word=None, cursor=lambda: 0):
    return RS.HostShare(sh, device="cpu", layers=sh.L, top_k=K, max_rows=rows, experts=E, tier_of=tier if tier is not None else torch.zeros((sh.L, E), dtype=torch.uint8),
                        round_word=round_word if round_word is not None else torch.zeros(1, dtype=torch.int64), cursor=cursor, cpu_ok=True)


class _Rows:
    """A partner's rows in host RAM, as far as the share asks for them."""

    def __init__(self, sh, fn=None):
        self.ok_h, self.fn, self.H = np.ones((sh.L, sh.R), dtype=bool), fn, 8

    def _fmt_compute(self, layer, h, mine, w):
        return self.fn(layer, h, mine, w)


def test_the_kernels_are_their_twins():
    g, rng = torch.Generator().manual_seed(5), random.Random(5)
    L, R, K, E = 3, 20, 6, 32
    sh = _board(L, R)
    rw = torch.zeros(1, dtype=torch.int64)
    tier = torch.randint(0, 4, (L, E), generator=g, dtype=torch.uint8)
    h = _host(sh, K, 8, E, tier, rw)
    dealt = 0
    for n in range(60):
        T, l, seat, rnd = rng.randrange(1, 9), rng.randrange(L), rng.choice([-1, 0, 1]), rng.choice([n, 70000 + n, 0xFFFF])
        ids = torch.randint(-1, E, (T, K), generator=g, dtype=torch.int32)
        slots = torch.where((ids >= 0) & (torch.rand((T, K), generator=g) < 0.6), torch.randint(0, R, (T, K), generator=g, dtype=torch.int32), -1)
        w = torch.rand((T, K), generator=g) * torch.tensor([0.0, 1.0, 1e-3])[torch.randint(0, 3, (T, K), generator=g)]
        ok = torch.rand(R, generator=g) < 0.8
        take = torch.tensor([min(q, rng.randrange(0, 6)) for q in range(RS.MOST + 1)], dtype=torch.int32)
        h.ok[l], h.seat[l] = ok.to(torch.int8), seat
        h._take_of(l).copy_(take)
        rw.fill_(rnd)
        door, sent = h.deal(l, ids, w, slots)
        d, s, word = RS.deal_reference(slots, w, ids, tier[l], ok, take, seat, h.z, rnd)
        assert np.array_equal(door.numpy(), d) and np.array_equal(sent.numpy().view(np.int32), s.view(np.int32)) and int(h.given[rnd % RS.RING, l]) == word
        k = int(RS.unpack(np.array([word]))["k"][0])
        dealt += k
        for me in (0, 1):
            p = RS.PeerShare(sh, device="cpu", seat=me, hidden=8, top_k=K, max_rows=8, z=h.z, base=_Rows(sh))
            mine, back = p._mine(l, slots, sent, rw)
            m, b, there = RS.take_reference(slots, sent, me, h.z, rnd)
            assert np.array_equal(mine.numpy(), m) and np.array_equal(back.numpy(), b) and int(sh.ram_taken[me, rnd % RS.RING, l]) == there
            if k and me == seat:                                             # exactly what left the processor's request, with the weights it had there
                assert np.array_equal(m >= 0, (slots.numpy() >= 0) & (d < 0)) and there == word & ~(0xFF << 40)
                assert np.allclose(b, w.numpy(), rtol=5e-7, atol=1e-44)
            else:
                assert not (m >= 0).any()
    assert dealt > 60


def test_the_count_of_a_round_finds_every_lookup_once():
    """FORMHP-ROUND-TALLY: the tables the counting kernels are handed -- the processor's rows behind the deal, each partner's by ``counted`` -- hold every lookup in host RAM once, and the weights sent add up."""
    g, rng = torch.Generator().manual_seed(7), random.Random(7)
    L, R, K, E = 3, 20, 6, 32
    sh, rw = _board(L, R), torch.zeros(1, dtype=torch.int64)
    h = _host(sh, K, 8, E, torch.randint(1, 3, (L, E), generator=g, dtype=torch.uint8), rw)
    partners = [RS.PeerShare(sh, device="cpu", seat=s, hidden=8, top_k=K, max_rows=8, z=h.z, base=_Rows(sh, lambda l, x, m, w: torch.zeros(1))) for s in (0, 1)]
    taken = 0
    for n in range(40):
        T, l = rng.randrange(1, 9), rng.randrange(L)
        ids = torch.randint(0, E, (T, K), generator=g, dtype=torch.int32)
        slots = torch.where(torch.rand((T, K), generator=g) < 0.6, torch.randint(0, R, (T, K), generator=g, dtype=torch.int32), -1)
        h.ok[l], h.seat[l] = 1, rng.choice([-1, 0, 1])
        h._take_of(l).copy_(torch.tensor([min(q, rng.randrange(0, 5)) for q in range(RS.MOST + 1)], dtype=torch.int32))
        rw.fill_(n)
        w = torch.rand((T, K), generator=g)
        door, sent = h.deal(l, ids, w, slots)
        times, total = (door >= 0).int(), torch.where(door >= 0, sent, 0.0).double().sum()
        for p in partners:
            p.layer(l, None, slots, sent, torch.zeros(1), rw)
            (places,) = p.counted(l, T)
            assert places.shape == (T, K) and torch.equal(places[places >= 0], slots[places >= 0])
            times, total = times + (places >= 0).int(), total + torch.where(places >= 0, sent, 0.0).double().sum()
            taken += int((places >= 0).sum())
        assert torch.equal(times, (slots >= 0).int())
        assert abs(float(total - torch.where(slots >= 0, sent, 0.0).double().sum())) < 1e-6
    assert taken > 40


def test_a_first_card_that_deals_wrong_builds_no_share(monkeypatch, caplog):
    h = _host(_board(3, 20))
    assert h.selftest().startswith("passed (32 windows, ") and not h.given.any()
    good = RS.deal_reference
    for at in range(3):                                                      # the processor's rows, the weights, the word
        def bad(*a, at=at):
            got = list(good(*a))
            if at == 2:
                got[2] ^= 1
            else:
                got[at] = got[at].copy()
                got[at].reshape(-1)[0] += 1
            return tuple(got)

        monkeypatch.setattr(RS, "deal_reference", bad)
        with pytest.raises(RuntimeError, match="twin"):
            h.selftest()
    sh = _board(3, 20)
    graph = types.SimpleNamespace(rt=types.SimpleNamespace(round_no=0), max_rows=4, state=gw.GraphState("cpu"))
    monkeypatch.setattr(RS, "wanted", lambda: True)
    monkeypatch.setattr(Z, "_SHARE", sh)
    on = lambda: RS.attach_host(graph, device="cpu", geometry=types.SimpleNamespace(layers_per_round=3, top_k=6), experts=32, tier_of=torch.zeros((3, 32), dtype=torch.uint8))  # noqa: E731
    with caplog.at_level(logging.INFO):
        assert on() is None and RS.installed() is None and "the processor computes every expert" in caplog.text
        monkeypatch.setattr(RS, "deal_reference", good)
        assert on() is RS.installed() is not None and "self-test passed" in caplog.text
    RS.install(None)


def test_a_partner_without_an_expert_of_its_own_is_not_asked():
    sh = _board(1, 8)
    tier = torch.zeros((1, 32), dtype=torch.uint8)
    tier[0, 5] = 1
    h = _host(sh, 4, 2, 32, tier)
    h.ok.fill_(1), h.seat.fill_(0), h.take.fill_(2)
    slots = torch.tensor([[-1, 3, 4, 5]], dtype=torch.int32)
    door, _ = h.deal(0, torch.tensor([[5, 10, 11, 12]], dtype=torch.int32), torch.ones(1, 4), slots)
    assert (door >= 0).sum() == 1                                            # expert 5 is the partner's: it is asked anyway
    door, w = h.deal(0, torch.tensor([[6, 10, 11, 12]], dtype=torch.int32), torch.ones(1, 4), slots)
    assert torch.equal(door, slots) and torch.equal(w, torch.ones(1, 4))


def test_the_kernels_compile_for_both_cards():
    code = textwrap.dedent("""
        import os
        os.environ.pop("TRITON_INTERPRET", None)
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        import flliper.srt.layers.moe.formhp_ram_share as R
        i, p, c = "i32", "*i32", "constexpr"
        deal = {"SLOT": p, "WB": p, "IDS": p, "N": i, "NT": i, "TIERS": "*u8", "OK": "*i8", "TAKE": p, "SEAT": p, "FLAG": p, "DOOR": p, "WOUT": p, "ROUND": "*i64", "GIVEN": "*i64", "LAYER": i, "LAYERS": i, "NP": c, "NTP": c,
                "MOST": c, "Z": c, "RING": c}
        take = {"SLOT": p, "WB": p, "N": i, "NT": i, "ME": i, "FLAG": p, "MINE": p, "WOUT": p, "ROUND": "*i64", "TAKEN": "*i64", "LAYER": i, "LAYERS": i, "NP": c, "NTP": c, "Z": c, "RING": c}
        for fn, sig, cx, cc in ((R._deal_kernel, deal, {"NP": 128, "NTP": 512, "MOST": 63, "Z": 4, "RING": 64}, 120), (R._take_kernel, take, {"NP": 128, "NTP": 512, "Z": 4, "RING": 64}, 86)):
            k = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=cx), target=GPUTarget("cuda", cc, 32))
            assert len(k.asm["cubin"]) > 1000, (fn, cc)
        print("COMPILED-OK")
        """)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    env.pop("TRITON_INTERPRET", None)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=400)
    assert "COMPILED-OK" in r.stdout, r.stdout[-2000:] + r.stderr[-3000:]


# ---------------------------------------------------------------------------------------------------------------- the check
def _words(h, sh, r, layers):
    """A round's words of both sides: layers = (n, k) a layer, all to seat l % 2."""
    for l, (n, k) in enumerate(layers):
        at, rows = list(range(k)), list(range(3, 3 + k))
        h.given[r % RS.RING, l] = RS.word(r, n, l % 2 if k else -1, k, k, RS.mix_of(at, rows))
        for s in (0, 1):
            sh.ram_taken[s, r % RS.RING, l] = RS.word(r, 0, s, k, k, RS.mix_of(at, rows)) if k and s == l % 2 else RS.word(r, 0, -1, 0, 0, 0)


def test_every_round_is_checked_once_and_a_wrong_word_is_named(caplog):
    sh, now = _board(3), [10]
    h = _host(sh, cursor=lambda: now[0])
    h.check()
    for r in range(9, 40):
        _words(h, sh, r, [(5, 2), (0, 0), (3, 1)])
        now[0] = r + 1
        h.check()
    c = h.count                                                              # (rounds 10 .. 39: the last one too, though no other follows)
    assert c["rounds"] == 30 and c["wrong"] == 0 and c["ram"] == 30 * 8 and c["cpu"] == 30 * 5 and c["seat0"] == 30 * 3 and c["seat1"] == 0 and c["words"] == 60
    with caplog.at_level(logging.ERROR):
        _words(h, sh, 40, [(5, 2), (4, 2), (3, 1)])
        sh.ram_taken[1, 40, 1] ^= 1                                          # another expert, or in another place
        now[0] = 41
        h.check()
        assert h.count["wrong"] == 0 and h._checked == 39                    # it may be under way
        now[0] = 42
        h.check()
    assert h.count["wrong"] == 1 and "round=40 layer=1" in caplog.text and "seat 1 was given 2" in caplog.text
    now[0] = 45                                                              # a prompt's pass: no words of these rounds
    h.check()
    assert h._checked == 43 and h.count["rounds"] == 31


def test_a_word_that_never_comes_is_waited_for_and_then_named(caplog):
    sh, now = _board(1), [5]
    h = _host(sh, cursor=lambda: now[0])
    h.check()
    _words(h, sh, 5, [(4, 2)])
    sh.ram_taken[0, 5, 0] = 0
    now[0] = 7
    with caplog.at_level(logging.ERROR):
        for _ in range(3):
            h.check()
            assert h.count["wrong"] == 0 and h.count["rounds"] == 0 and h._checked == 4
        h.check()
    assert h.count["wrong"] == 1 and "computed none" in caplog.text and h._checked == 5 and h.count["missed"] == 0
    now[0] = 5 + RS.RING + 20                                                # nobody came by for a while: said, not passed over in silence
    h.check()
    assert h.count["missed"] == 5 + RS.RING + 19 - (RS.RING - 4) - 5 and "rounds_not_looked_at=23" in h.line()


def test_the_numbers_in_a_word_survive_the_packing():
    v = RS.word(0x1FFFE, 200, 1, 4, 99, 0xABCDEF)
    x = {k: int(a[0]) for k, a in RS.unpack(np.array([v], dtype=np.int64)).items()}
    assert x == {"round": 0xFFFE, "n": 200, "seat": 1, "k": 4, "lanes": 99, "mix": 0xABCDEF}


# ---------------------------------------------------------------------------------------------------------------- how many
def _seg(L, n, k, seat, cards=360.0, a=240.0, b=330.0, own=190.0, each=380.0):
    """The clock's sample of a round with those layers, in a world with these times."""
    cpu = [a + b * (x - y) if x > y else 0.0 for x, y in zip(n, k)]
    part = [own + each * y if y else 0.0 for y in k]
    ready = [max(cards, p) for p in part]
    legs = {"seat_n_layers": list(range(L)), "seat_n": [[p if s == q and y else 150.0 for q in range(4)] for s, p, y in zip(seat, part, k)], "seat_c": [330.0] * L}
    return {"cpu_rtt_l": [max(c, r) * 1e3 for c, r in zip(cpu, ready)], "door_wait_l": [max(0.0, c - r) * 1e3 for c, r in zip(cpu, ready)], "legs": legs}


def _learn(h, sh, rounds, plan, L=36, **world):
    rng = np.random.default_rng(3)
    for r in range(rounds):
        n = rng.integers(0, 9, L)
        k = np.array([min(plan(int(x)), int(x)) for x in n])
        seat = np.arange(L) % 2
        for l in range(L):
            h.given[r % RS.RING, l] = RS.word(r, int(n[l]), int(seat[l]) if k[l] else -1, int(k[l]), int(k[l]), 0)
        h.observe(_seg(L, n.tolist(), k.tolist(), seat.tolist(), **world), r)


def test_the_table_ends_every_layer_first_by_the_times_measured():
    sh = _board(36, 20)
    h = _host(sh)
    assert h.costs.table(0, 4) is None                                       # nothing is known yet: nothing is dealt
    h.costs.each[0] = h.costs.each[1] = 380.0
    _learn(h, sh, 4, lambda n: 0)
    line = h.costs.cpu.line()
    assert abs(line[0] - 240) < 5 and abs(line[1] - 330) < 2 and abs(h.costs.floor.value() - 360) < 1
    assert h.costs.table(0, 4) is None                                       # what a partner needs for its own is not known yet
    h.costs.own[0] = h.costs.own[1] = 190.0
    want = []
    for n in range(RS.MOST + 1):
        t = [(max(360.0, 240 + 330 * (n - k) if n > k else 0, 190 + 380 * k if k else 0), k) for k in range(min(n, 4) + 1)]
        want.append(min(t)[1])
    got, worth = h.costs.table(0, 4)
    assert got == want and want[1:9] == [0, 1, 1, 2, 2, 3, 3, 4]
    assert abs(worth[2, 1] - 330) < 8 and abs(worth[6, 3] - (240 + 6 * 330 - 1330)) < 20 and worth[5, 0] == 0
    # a card on a slower way: its measured times take the place of what was assumed
    _learn(h, sh, 12, lambda n: min(n // 2, 4), own=190.0, each=700.0)
    slow, _ = h.costs.table(0, 4)
    assert sum(slow[1:9]) < sum(want[1:9]) and abs(h.costs.partner_us(0, 2) - (190 + 1400)) < 5
    t = h.costs.layers_us(0, 4)
    assert t[5, slow[5]] == t[5].min() and np.isinf(t[2, 3])


def test_a_stall_of_the_processor_is_no_price():
    sh = _board(36, 20)
    h = _host(sh)
    _learn(h, sh, 4, lambda n: 0)
    before = h.costs.cpu.line()
    s = _seg(36, [2] * 36, [0] * 36, [0] * 36)
    s["cpu_rtt_l"] = [40e6] * 36
    s["door_wait_l"] = [39e6] * 36
    for l in range(36):
        h.given[5, l] = RS.word(5, 2, -1, 0, 0, 0)
    h.observe(s, 5)
    assert h.costs.cpu.line() == before


def test_the_tick_sends_a_table_when_a_partner_is_ready_and_takes_it_back_when_switched_off(monkeypatch):
    sh, now = _board(4, 20), [10]
    h = _host(sh, cursor=lambda: now[0])
    h.tick()
    assert not h.seat.ge(0).any() and int(h.take.sum()) == 0
    sh.ram_ctl[1, RS.C_MAX], sh.ram_ctl[1, RS.C_EACH_NS], sh.ram_ctl[1, RS.C_OWN_NS], sh.ram_ctl[1, RS.C_READY] = 3, 380000, 190000, RS.READY
    sh.offs[2, 7] = -1                                                       # a row outside the shared store
    _learn(h, sh, 10, lambda n: 0, L=4)
    h.tick()
    assert h.ready == (False, True) and h.z == 3 and h.seat.tolist() == [1, 1, 1, 1] and h.take[0, 1:7].tolist() == [0, 1, 1, 2, 2, 3] == h.take[1, 1:7].tolist()
    assert int(h.ok.sum()) == 4 * 20 - 1 and int(h.ok[2, 7]) == 0
    sh.ram_ctl[0, RS.C_MAX], sh.ram_ctl[0, RS.C_EACH_NS], sh.ram_ctl[0, RS.C_OWN_NS], sh.ram_ctl[0, RS.C_READY] = 4, 380000, 190000, RS.READY
    h.samples += 1
    h.tick()
    assert h.seat.tolist() == [0, 1, 0, 1]
    monkeypatch.setenv(RS.ENV, "0")
    h.tick()
    assert h.seat.tolist() == [-1] * 4 and int(h.take.sum()) == 0
    monkeypatch.setenv(RS.ENV, "1")
    h.tick()
    assert h.seat.tolist() == [0, 1, 0, 1] and int(h.take.sum()) > 0
    assert "take(n=1..8)=" in h.line() and "wrong=0" in h.line()


@pytest.mark.parametrize("what", [np.array([[1, 0], [0, 1]], dtype=np.int8), np.arange(6, dtype=np.int64)[::2], [3, -1, 2], [[0, 1], [2, 3]]])
def test_a_table_goes_to_a_card_through_pinned_memory_whatever_it_is_made_of(monkeypatch, what):
    """The branch a processor's test never takes: torch refuses to pin a tensor made from a numpy array ("Can't pin tensor constructed from numpy"), and the tick died of it at every pass."""
    from flliper.srt import formhp_capture_gate as gate

    asked, got = [], []

    def pin(ctor, *args, what="", **kw):
        if ctor is torch.tensor and any(isinstance(a, np.ndarray) for a in args):
            raise RuntimeError("Can't pin tensor constructed from numpy")
        asked.append(what)
        return ctor(*args, **kw)

    monkeypatch.setattr(gate, "gated_pin", pin)
    card = types.SimpleNamespace(device=types.SimpleNamespace(type="cuda"), dtype=torch.int8, copy_=lambda src, non_blocking=False: got.append((src.clone(), non_blocking)))
    RS._push(card, what)
    assert asked == ["formhp_ram_share.table"] and len(got) == 1 and got[0][1] is True
    assert got[0][0].dtype == torch.int8 and got[0][0].tolist() == np.asarray(what).tolist()


def test_the_prices_of_the_cards_keep_out_what_a_partner_did_for_the_processor():
    from flliper.srt import formhp_window_fork as F

    sh = _board(3)
    h = _host(sh)
    RS.install(h)
    _words(h, sh, 7, [(5, 2), (4, 0), (3, 1)])
    seg = {"rno": 7, "legs": {"seat_n_layers": [0, 1, 2], "seat_n": [[900.0, 200.0], [210.0, 220.0], [500.0, 230.0]]}}
    RS.leave_out(seg)
    assert seg["dealt"] == [0, -1, 0] and seg["legs"]["seat_n"] == [[None, 200.0], [210.0, 220.0], [None, 230.0]]
    r = {"arm": None, "peer_rtt_l": [9e5, 2.2e5, 5e5], "host_tier": 1.0, "dealt": seg["dealt"]}
    p = F.prices([r], None, 3)["peer"][0]
    assert np.isnan(p[0]) and p[1] == 2.2e5 and np.isnan(p[2])
    c = F.undealt({"dealt": seg["dealt"], "cpu_rtt_l": [1.0, 2.0, 3.0]}, "cpu_rtt_l")
    assert np.isnan(c[0]) and c[1] == 2.0 and F.undealt({"cpu_rtt_l": [1.0]}, "cpu_rtt_l") == [1.0]
    turns = types.SimpleNamespace(get=lambda r: {0: [9e5, 2.1e5, 5e5], 1: [2e5, 2.2e5, 2.3e5]}, note_line=lambda v: None, line_ns=lambda: 1e4)
    p = F.prices([{**r, "arm": 1, "rno": 7, "fork": True}], turns, 3)["peer"][0]
    assert p == [2.1e5, 2.3e5, 2.4e5]                                        # the other partner's, where one was dealt a share


# ---------------------------------------------------------------------------------------------------------------- a partner's side over a real board
EH, EI, EB, EK, ER, EL = 128, 256, 2, 4, 6, 2


@pytest.fixture
def exl3(monkeypatch):
    """The processor's EXL3 rows in the shared store, laid out and published as a start does it."""
    from flliper.srt import formhp_expert_format as EF
    from flliper.srt.expfmt import entry as E
    from flliper.srt.expfmt.kernel_impl import exl3_arena as XA
    from flliper.srt.expfmt.kernel_impl import exl3_rows as XR
    from flliper.srt.expfmt.kernel_impl import exl3_zc as XZ

    fmt = E.entry_named("exl3")
    ops = types.SimpleNamespace(zc_stage=True, zc_row_whole=fmt.ops.zc_row_whole, zc_stage_item=fmt.ops.zc_stage_item,
                                zc_row_moe=lambda l, gv, dv, h, s, w, sg=None, su=None, sd=None, stage=None: XZ.row_moe((EH, EI, EB, EB, "mul1"), gv, dv, h, s, w, stage))
    monkeypatch.setattr(EF, "current", lambda: types.SimpleNamespace(name="exl3", ops=ops, zc_wfmt=-1, stage_kernel=fmt.stage_kernel, arena_kind=fmt.arena_kind))
    monkeypatch.setattr(Z, "zc_wfmt", lambda: -1)
    monkeypatch.setattr(Z, "zc_mode", lambda dev: 1)
    monkeypatch.setenv("FLLIPER_FORMHP_ZC", "0")
    g = torch.Generator().manual_seed(1)
    r16 = lambda *s: torch.randint(-32768, 32768, s, generator=g, dtype=torch.int32).to(torch.int16)  # noqa: E731
    f16 = lambda *s: (torch.randn(s, generator=g) * 0.25).to(torch.float16)  # noqa: E731
    arenas = {}
    for l in range(EL):
        blk = XA.Exl3ArenaBlock(r16(ER, 2, EH // 16, EI // 16, 16 * EB), r16(ER, EI // 16, EH // 16, 16 * EB), f16(ER, 2, EH), f16(ER, 2, EI), f16(ER, EI), f16(ER, EH), codebook="mul1")
        gu, dn = XR.rows_from_block(blk)
        arenas[l] = XR.row_objects(gu, dn, EH, EI, EB, EB, "mul1")
    assert RS.wanted()
    sh = PC.create_local(PC.ColdShare.layout_for(arenas, n_cards=5, ram_share=RS.wanted()))
    monkeypatch.setattr(Z, "mapped_view", lambda ptr, shape, strides, device: sh.flat.as_strided(shape, strides, int(ptr) - sh.base_ptr()))
    XZ._BLOCKS.clear()
    yield types.SimpleNamespace(arenas=arenas, sh=sh)
    XZ._BLOCKS.clear()


def _publish(w):
    PC.relocate_into_share(w.sh, w.arenas, threads=1)
    Z.publish_zc_arith(w.sh, host_a16=True)
    assert w.sh.publish(w.arenas)[0] == ER * EL


def test_the_board_carries_the_words_only_where_the_share_is_built(exl3):
    sh = exl3.sh
    assert sh.ram_taken.shape == (2, RS.RING, EL) and sh.ram_ctl.shape == (2, RS.CTL)
    end = sh.ram_ctl.ctypes.data + sh.ram_ctl.nbytes - sh.base_ptr()
    assert sh.zc_ctl.ctypes.data < sh.ram_taken.ctypes.data and end <= sh.data_off
    plain = PC.create_local(PC.ColdShare.layout_for(exl3.arenas, n_cards=5))
    assert not hasattr(plain, "ram_ctl") and "ram_share" not in plain.layout


@pytest.mark.parametrize("seat", [0, 1])
def test_a_partner_warms_up_waits_for_the_store_and_says_ready(exl3, seat, caplog):
    w = exl3
    base = Z.PeerZc(w.sh, device="cpu", seat=seat, hidden=EH, top_k=EK, max_rows=4, z_max=3, ptr_fn=lambda p: int(p))
    p = RS.PeerShare(w.sh, device="cpu", seat=seat, hidden=EH, top_k=EK, max_rows=4, z=3, base=base)
    assert "warm" in p.warm()
    assert not p.activate() and int(w.sh.ram_ctl[seat, RS.C_READY]) == 0     # the store is not laid out yet
    _publish(w)
    with caplog.at_level(logging.INFO):
        assert p.activate() and p.failed is None
    assert int(w.sh.ram_ctl[seat, RS.C_READY]) == RS.READY and int(w.sh.ram_ctl[seat, RS.C_MAX]) == 3 and int(w.sh.ram_ctl[1 - seat, RS.C_READY]) == 0
    assert f"{RS.MARK} ON seat {seat}" in caplog.text and "self-test passed" in caplog.text
    assert not w.sh.ram_taken.any()                                          # the self-test leaves no word behind


def test_a_partner_that_computes_wrong_never_says_ready(exl3, monkeypatch, caplog):
    w = exl3
    _publish(w)
    base = Z.PeerZc(w.sh, device="cpu", seat=0, hidden=EH, top_k=EK, max_rows=4, z_max=3, ptr_fn=lambda p: int(p))
    p = RS.PeerShare(w.sh, device="cpu", seat=0, hidden=EH, top_k=EK, max_rows=4, z=3, base=base)
    good = base._fmt_compute
    monkeypatch.setattr(base, "_fmt_compute", lambda l, h, s, x: good(l, h, s, x) * 1.01)
    monkeypatch.setattr(base, "activate", lambda: setattr(base, "ok_h", np.ones((EL, ER), dtype=bool)) or True)
    with caplog.at_level(logging.ERROR):
        assert not p.activate()
    assert "off" in p.failed and int(w.sh.ram_ctl[0, RS.C_READY]) == 0 and "OFF seat 0" in caplog.text


def test_the_share_is_built_where_a_row_in_ram_is_all_there_is_to_an_expert(monkeypatch, caplog):
    from flliper.srt import formhp_expert_format as EF
    from flliper.srt.expfmt.formats import exl3, grouped
    from flliper.srt.formhp_pf2b_switches import NAMES

    ops = [exl3._Exl3Ops]
    monkeypatch.setattr(EF, "current", lambda: types.SimpleNamespace(ops=ops[0]))
    monkeypatch.setattr(Z, "zc_wfmt", lambda: -1)
    assert "old assist" in RS.why_not()                                      # on by default: it goes first
    monkeypatch.setenv("FLLIPER_FORMHP_ZC", "0")
    assert RS.wanted()
    ops[0] = grouped._GroupedOps
    assert "factors beside its rows" in RS.why_not()                         # a row gets another expert, and the partner would compute it with the old one's
    ops[0] = exl3._Exl3Ops
    monkeypatch.setattr(Z, "zc_wfmt", lambda: 0)
    assert "own kernel" in RS.why_not()
    monkeypatch.setattr(Z, "zc_wfmt", lambda: -1)
    monkeypatch.setenv(RS.ENV_MAX, "0")
    with caplog.at_level(logging.INFO):
        assert RS.attach_host(None, device="cpu", geometry=None, experts=0, tier_of=None) is None
    assert f"not built in this start: {RS.ENV_MAX}=0" in caplog.text
    assert RS.ENV in NAMES


@pytest.mark.parametrize("start", ["0", "1"])
def test_only_a_start_with_it_on_is_switched_while_it_runs(monkeypatch, caplog, start):
    """One with 0 is built the same and never deals: its partner cards get only the rows of their own experts (test_formhp_ram_share_rows_1230)."""
    sh = _board(3, 20)
    monkeypatch.setattr(RS, "why_not", lambda: "")
    monkeypatch.setattr(Z, "_SHARE", sh)
    monkeypatch.setenv(RS.ENV, start)
    graph = types.SimpleNamespace(rt=types.SimpleNamespace(round_no=10), max_rows=4, state=gw.GraphState("cpu"))
    with caplog.at_level(logging.INFO):
        h = RS.attach_host(graph, device="cpu", geometry=types.SimpleNamespace(layers_per_round=3, top_k=6), experts=32, tier_of=torch.zeros((3, 32), dtype=torch.uint8))
        assert h is not None and ("switched off for this start" in caplog.text) is (start == "0") and ("ON (first card)" in caplog.text) is (start == "1")
        monkeypatch.setenv(RS.ENV, "0")
        for s in (0, 1):
            sh.ram_ctl[s, RS.C_MAX], sh.ram_ctl[s, RS.C_EACH_NS], sh.ram_ctl[s, RS.C_OWN_NS], sh.ram_ctl[s, RS.C_READY] = 4, 380000, 190000, RS.READY
        _learn(h, sh, 10, lambda n: 0, L=3)
        RS.tick()
        assert h.seat.tolist() == [-1] * 3 and "deals from now on" not in caplog.text
        monkeypatch.setenv(RS.ENV, "1")
        RS.tick(), RS.tick()
    if start == "1":
        assert h.seat.tolist() == [0, 1, 0] and int(h.take.sum()) > 0 and "deals from now on" in caplog.text and "stays off" not in caplog.text
    else:
        assert h.seat.tolist() == [-1] * 3 and int(h.take.sum()) == 0 and "deals from now on" not in caplog.text and caplog.text.count("stays off: this start began with") == 1 and "(switched off)" in h.line()


def test_the_partners_buffer_is_booked_and_the_first_cards_is_not(monkeypatch):
    from flliper.srt import formhp_expert_format as EF
    from flliper.srt import formhp_plan as FP
    from flliper.srt import formhp_vram_ledger as VL

    monkeypatch.setattr(EF, "current", lambda: types.SimpleNamespace(name="exl3", ops=types.SimpleNamespace(zc_row_whole=True)))
    monkeypatch.setattr(FP, "expert_layer_bytes", lambda: 8 << 20)
    monkeypatch.setattr(Z, "zc_wfmt", lambda: -1)
    monkeypatch.setenv("FLLIPER_FORMHP_ZC", "0")
    monkeypatch.setattr(VL, "_foreign_cards", lambda: {3})

    def posts():
        pl = VL.plan_ledger(key="t", totals_mib=(32607, 20480, 20480, 16144), user_reserve_mib=(0,) * 4, roles=("host", "peer", "peer", "peer"), path="/nowhere/x.json", names=("host", "a", "b", "v100"),
                            peer_ladder_rungs=8)
        return [dict(c.side_mib) for c in pl.cards]

    for measured in (None, "peer:330,v100:338"):                             # beside the single posts, and beside one measured figure for them
        if measured:
            monkeypatch.setenv(FP.PEER_SIDE_ENV, measured)
        monkeypatch.setenv(RS.ENV_MAX, "4")
        got = posts()
        assert [c.get(VL.EXL3_ZC_ITEM) for c in got] == [None, 4 * 8, 4 * 8, None]
        assert (got[1].get(FP.PEER_SIDE_MEASURED_ITEM) == 330) == bool(measured)
        monkeypatch.setenv(RS.ENV, "0")                                      # switched off it is there all the same: it can be switched on
        assert posts() == got
        monkeypatch.setenv(RS.ENV_MAX, "0")
        assert all(VL.EXL3_ZC_ITEM not in c for c in posts())
    monkeypatch.setenv(RS.ENV_MAX, "4")
    assert VL.ram_share_post_mib(1) and not VL.ram_share_post_mib(2) and not VL.ram_share_post_mib(-1)
    monkeypatch.setenv("FLLIPER_FORMHP_ZC", "1")                             # the old assist books its own
    assert not VL.ram_share_post_mib(0)


# ---------------------------------------------------------------------------------------------------------------- one first card, two partners, experts on the move
_ONE = threading.Lock()


class _InTurn:
    """The interpreter that stands in for the card swaps the language's module while a kernel runs: one kernel at a time, or two ranks' threads take it from each other. (A card has no such thing.)"""

    def __init__(self, kernel):
        self.kernel = kernel

    def __getitem__(self, grid):
        def launch(*a, **kw):
            with _ONE:
                return self.kernel[grid](*a, **kw)

        return launch


@pytest.fixture
def in_turn(monkeypatch):
    from flliper.srt.layers.moe import formhp_classify_kernel as C

    for m, names in ((RS, ("_deal_kernel", "_take_kernel")), (C, ("_classify_lookups_kernel", "_unique_per_tier_kernel", "_compact_ids_kernel"))):
        for n in names:
            if hasattr(m, n):
                monkeypatch.setattr(m, n, _InTurn(getattr(m, n)))


def _share_of(w, sh, seat):
    cpu = w.arenas[fw.TIER_CPU].apply
    p = RS.PeerShare(sh, device="cpu", seat=seat, hidden=kit.H, top_k=kit.K, max_rows=8, z=3, base=_Rows(sh, lambda l, h, s, x: fw.reference_masked_partial(cpu, l, h, s, x)))
    p.ready = True
    sh.ram_ctl[seat, RS.C_MAX], sh.ram_ctl[seat, RS.C_READY] = 3, RS.READY
    return p


def _maps(w):
    return [w.host.tier_map] + [p.tier_map for _r, p in sorted(w.world.peers.items())]


def _move(w, layer, e, to):
    """An expert to a free place of another tier, in every rank's table, between two rounds (as an exchange, a loan or its return ends)."""
    m = w.host.tier_map
    a = int(m.tier_of[layer, e])
    if a == to:
        return 0
    key = lambda x, t: int(m.cpu_row[layer, x]) if t == fw.TIER_CPU else int(m.slot_of[layer, x])  # noqa: E731
    used = {key(x, to) for x in range(kit.E) if int(m.tier_of[layer, x]) == to}
    k = next(i for i in range(64) if i not in used)
    w.arenas[to].rows[(layer, k)] = w.arenas[a].rows.pop((layer, key(e, a)))
    cell = (layer, e, to, -1 if to == fw.TIER_CPU else k, k if to == fw.TIER_CPU else -1)
    for t in _maps(w):
        t.tier_of[layer, e], t.slot_of[layer, e], t.cpu_row[layer, e] = cell[2], cell[3], cell[4]
        if callable(getattr(t, "note_cells", None)):
            t.note_cells(np.asarray([cell]))
    return 1


def _attach(w, monkeypatch, rows=8):
    sh = _board(kit.L, 64)
    rt, state = w.host, gw.GraphState("cpu")
    be = gw.ReferenceGraphBackend(rt.exchange, rt.cpu_tier, state, deadline_s=60.0)      # (the kernels run in an interpreter)
    rt.host_experts = pp.as_device_kernel(rt.host_experts)
    graph = gw.FormhpGraphRuntime(rt, be, state=state, heat=False, capture_mode=lambda: False, capturing=lambda: False)
    monkeypatch.setattr(RS, "wanted", lambda: True)
    monkeypatch.setattr(Z, "_SHARE", sh)
    g = w.host.exchange.geometry
    hs = RS.attach_host(graph, device="cpu", geometry=g, experts=kit.E, tier_of=w.host.tier_map.tier_of)
    assert isinstance(hs, RS.HostShare) and RS.installed() is hs
    hs.cpu_ok, hs.z = True, 3
    graph.window.zc = hs
    return sh, graph, hs


def _run(w, graph, hs, rng, rounds, forward, moves=True, rows=4):
    """Rounds with a table drawn anew before each: whatever is dealt, the sum is the right one. Before a round experts change their place, some there and back again."""
    moved = 0
    for _ in range(rounds):
        if moves:
            for _m in range(rng.randrange(0, 5)):
                l, e = rng.randrange(kit.L), rng.randrange(kit.E)
                home = int(w.host.tier_map.tier_of[l, e])
                moved += _move(w, l, e, rng.choice([fw.TIER_HOST, fw.TIER_PEER1, fw.TIER_PEER2, fw.TIER_CPU, fw.TIER_CPU]))
                if rng.random() < 0.25:
                    _move(w, l, e, home)
        hs.ready = (True, True)
        hs.ok.fill_(1)
        hs.tables = [[0] + [rng.randrange(0, 4) for _n in range(RS.MOST)] for _s in (0, 1)]
        hs._send()
        try:
            forward(rng.randrange(1, rows + 1))
        except AssertionError:
            raise
        except Exception as exc:                                             # noqa: BLE001 -- a partner's own fault first
            raise AssertionError(f"{type(exc).__name__}: {exc} | partners: {w.world.errors}") from exc
        hs.check()
        assert hs._checked == w.host.round_no - 1 and not hs.count["wrong"]  # at once, the last round of an answer too
    return moved


@pytest.mark.parametrize("seed", range(int(os.environ.get("SHARE_FIRST", "0")), int(os.environ.get("SHARE_FIRST", "0")) + int(os.environ.get("SHARE_SEEDS", "6"))))
def test_every_expert_once_whoever_computes_it_while_experts_move(world, in_turn, monkeypatch, seed):  # noqa: F811
    rng = random.Random(seed)
    rows = 8 if seed % 2 else 4                                              # two answers at a time, or one
    w = world(kind="exact", door_rows=rows, max_decode_rows=rows)
    sh, graph, hs = _attach(w, monkeypatch)
    for s, (_r, p) in enumerate(sorted(w.world.peers.items())):
        p.zc = _share_of(w, sh, s)

    def forward(T):
        rnd = w.host.round_no
        for layer in range(kit.L):
            h = kit.make_h(rnd, layer, T)
            ids, wt = kit.make_route(rnd, layer, T)
            out = graph.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h))
            ref = kit.dense_reference(w.W, layer, h, ids, wt)
            assert torch.equal(out.float(), ref.to(kit.DT).float()), (seed, rnd, layer)

    moved = _run(w, graph, hs, rng, 25, forward, rows=rows)
    assert not w.world.errors, w.world.errors
    c = hs.count
    assert c["wrong"] == 0 and c["rounds"] >= 20 and c["seat0"] > 0 and c["seat1"] > 0 and moved > 10
    assert c["cpu"] + c["seat0"] + c["seat1"] == c["ram"]


def test_a_recorded_round_of_the_partners_takes_the_orders(psim, world, in_turn, fabric_window_pointers, monkeypatch):  # noqa: F811
    """The partners' own program of a round (what a graph records), the first card's window live."""
    rng = random.Random(11)
    w = world(kind="exact")
    sh, graph, hs = _attach(w, monkeypatch)
    for s, (_r, p) in enumerate(sorted(w.world.peers.items())):
        p.zc = _share_of(w, sh, s)
    grs = pp.attach_prearmed(psim, w)
    assert all(gr.zc is p.zc for gr, p in ((grs[r], w.world.peers[r]) for r in grs))

    def forward(T):
        rnd = w.host.round_no
        for layer in range(kit.L):
            h = kit.make_h(rnd, layer, T)
            ids, wt = kit.make_route(rnd, layer, T)
            out = graph.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h))
            assert torch.equal(out.float(), kit.dense_reference(w.W, layer, h, ids, wt).to(kit.DT).float()), (rnd, layer)

    _run(w, graph, hs, rng, 16, forward, moves=False)
    assert not w.world.errors, w.world.errors
    assert hs.count["wrong"] == 0 and hs.count["seat0"] > 0 and hs.count["seat1"] > 0
    assert all(gr.prearmed > 0 for gr in grs.values())                       # they were served by the program, not by the plain loop
