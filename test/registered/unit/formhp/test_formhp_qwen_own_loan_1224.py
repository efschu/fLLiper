"""FORMHP-PF-OWN: in a wide prompt pass the partner cards compute some of the host card's own experts, for the window only.

The REAL host runtime and partner threads over the fake fabric, the rig of the relief's wavefront tests (integer data: every sum is exact, whoever computes a term).

  * the sum of a pass is the one of a pass that lends nothing, bit for bit; the host looks a lent expert up nowhere, the partner computes it from the shared ring; the tier map does not move;
  * a record that is not there, a record that leaves the ring, a partner that takes no part, a narrow pass, nobody who counted: the host computes its experts as before;
  * how many: the number whose passes were the quickest, apart for every set of seats that sit out;
  * counter-checks: a host that does not take the lent lookups out counts them twice, a partner that is not told leaves them out.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_pf_relief_1121 as rt
import test_formhp_pfovl_1026 as ovl
import test_formhp_qwen_relief_wavefront_1223 as wv
import test_formhp_qwen_sit_out_part_1223 as q19
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_pf_own as own
from flliper.srt.layers.moe import formhp_pf_relief as pr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

L, E = kit.L, kit.E
N_HOST = kit.COUNTS[fw.TIER_HOST]
rigs = wv.rigs
rigs3 = q19.rigs


@pytest.fixture
def lend(rigs, monkeypatch):
    """A rig whose host may lend; ``n`` = the switch."""

    def make(n="2", **kw):
        monkeypatch.setenv(own.ENV, n)
        r = rigs(**kw)
        r.heat = np.random.default_rng(5).integers(1, 1000, (L, E)).astype(np.float64)
        r.rl.heat_fn, r.rl.owner_ranks = (lambda: r.heat), {1: wv.OWNER}
        r.own_slots = {l: set() for l in range(L)}
        inner = r.host.host_experts

        def seen(layer, h, slots, w):
            r.own_slots[layer] |= set(int(x) for x in slots[slots >= 0].tolist())
            assert not bool((w[slots < 0] != 0).any())
            return inner(layer, h, slots, w)

        r.host.host_experts = seen
        return r

    return make


def _mine(r, layer):
    tiers, slots, _ = r.tmap.host_tables()
    return {int(e): int(slots[layer][e]) for e in np.flatnonzero(tiers[layer].numpy() == fw.TIER_HOST)}


def _asked(lend, monkeypatch, toy, x, cuts, back):
    """Per layer the host's places that ``x`` asks at all: what a host that lends nothing looks up. ``back``: the switch afterwards."""
    r = lend("0")
    wv._wave(r, toy, x, cuts)
    monkeypatch.setenv(own.ENV, back)
    return r.own_slots


def _lent(r, layer):
    return r.rl._own_sets.get(layer, ())


@pytest.mark.parametrize("T, cuts", [(40, [16]), (40, [8, 24]), (61, [16, 32]), (56, [32])])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_a_pass_with_lent_experts_gives_the_same_sum(rigs, lend, T, cuts, n):
    toy, x, want = wv._reference(rigs, T)
    r = lend(str(n))
    before = [t.clone() for t in r.tmap.host_tables()]
    assert torch.equal(wv._wave(r, toy, x, cuts), want)
    for l in range(L):
        mine, lent = _mine(r, l), _lent(r, l)
        assert len(lent) == n and set(lent) < set(mine)                               # of the host's own
        redirect = r.rl._plan(l, True).redirect
        by_heat = sorted((e for e in mine if e != redirect), key=lambda e: -r.heat[l, e])
        assert set(lent) == set(by_heat[:n]) and redirect not in lent                  # ... the most wanted ones, but the one whose id the masked lookups carry
        assert not {mine[e] for e in lent} & r.own_slots[l]                           # the host looked none of them up
    s = r.rl.stats
    assert (s["own_windows"], s["own_experts"], s["own_lost"]) == (L, n * L, 0)
    assert r.rp.stats["experts"] == (wv.N_SLOW + wv.N_CPU + n) * L                    # the partner had them behind the slow card's and the CPU tier's
    assert r.rl._leases == {} and r.rl.store.busy == 0 and r.rl.cpu_store.busy == 0
    assert all(torch.equal(a, b) for a, b in zip(before, r.tmap.host_tables()))       # nothing moved
    assert f"own_windows={L} own_experts={n * L} " in r.rl.line()


def test_a_sequential_pass_lends_as_well_and_the_next_one_that_may_not_lends_nothing(rigs, lend, monkeypatch):
    T = 40
    toy, x, want = wv._reference(rigs, T)
    asked = _asked(lend, monkeypatch, toy, x, [16], "2")
    r = lend("2")
    y, _ = ovl.sequential(r, toy, x, [0])
    assert torch.equal(y, want) and r.rl.stats["own_experts"] == 2 * L
    monkeypatch.setenv(own.ENV, "0")
    for l in range(L):
        r.own_slots[l].clear()
    assert torch.equal(wv._wave(r, toy, x, [16]), want) and r.rl.stats["own_experts"] == 2 * L
    assert r.own_slots == asked
    monkeypatch.setenv(own.ENV, "3")
    assert torch.equal(wv._wave(r, toy, x, [16]), want) and r.rl.stats["own_experts"] == 5 * L


def test_the_set_follows_what_the_prompts_ask(rigs, lend):
    T = 40
    toy, x, want = wv._reference(rigs, T)
    r = lend("2")
    assert torch.equal(wv._wave(r, toy, x, [16]), want)
    first = {l: set(_lent(r, l)) for l in range(L)}
    for l in range(L):                                                                # the least wanted ones are asked most now
        mine = list(_mine(r, l))
        r.heat[l, mine] = 1000.0 - r.heat[l, mine]
    r.heat += 1.0
    assert torch.equal(wv._wave(r, toy, x, [16]), want)
    assert any(set(_lent(r, l)) != first[l] for l in range(L))
    assert all(len(_lent(r, l)) == 2 for l in range(L))


def test_an_expert_without_a_record_stays_and_its_record_is_asked_for(rigs, lend, monkeypatch):
    T = 40
    toy, x, want = wv._reference(rigs, T)
    asked = _asked(lend, monkeypatch, toy, x, [16], "2")

    class Wants(rt._Store):
        wanted = ()

        def want(self, keys):
            self.wanted = [tuple(k) for k in keys]
            return sum(not self._has(k) for k in keys)

    store = Wants()
    r = lend("2", store=store, main=store)
    hot = next(e for e, at in _mine(r, 1).items() if e != r.rl._plan(1, True).redirect and at in asked[1])      # (one the tokens do ask)
    r.heat[1, hot] = 5000.0
    store.have = {(l, e) for l in range(L) for e in range(E)} - {(1, hot)}
    assert torch.equal(wv._wave(r, toy, x, [16]), want)
    assert hot not in _lent(r, 1) and len(_lent(r, 1)) == 2 and _mine(r, 1)[hot] in r.own_slots[1]          # the next one goes instead
    assert (1, hot) in store.wanted and set(r.rl.wanted_keys()) <= set(store.wanted) and r.rl.stats["own_reads"] >= 1      # in one wish with the slow card's


def test_a_record_that_leaves_the_ring_costs_the_window_the_loan_alone(rigs, lend, monkeypatch):
    T = 40
    toy, x, want = wv._reference(rigs, T)
    asked = _asked(lend, monkeypatch, toy, x, [16], "2")
    r = lend("2")
    real = r.rl._with_own

    def and_then_it_leaves(rnd, layer, plan):
        q = real(rnd, layer, plan)
        if layer == 2 and q.own_experts:
            r.rl.cpu_store.have = {(l, e) for l in range(L) for e in range(E)} - {(2, q.own_experts[0])}
        return q

    monkeypatch.setattr(r.rl, "_with_own", and_then_it_leaves)
    assert torch.equal(wv._wave(r, toy, x, [16]), want)
    s = r.rl.stats
    assert s["own_lost"] >= 1 and s["own_experts"] == 2 * (L - 1) and s["remote_windows"] == L and not r.rl.not_open
    assert r.own_slots[2] == asked[2] and r.rl._leases == {} and r.rl.cpu_store.busy == 0
    # ... and one that leaves between the look and the lease
    r2 = lend("2")
    lease = r2.rl.cpu_store.lease

    def late(keys):
        if any(k[0] == 3 and k[1] in _mine(r2, 3) for k in keys):
            r2.rl.cpu_store.have = {(l, e) for l in range(L) for e in range(E)} - {tuple(int(v) for v in keys[-1])}
        got = lease(keys)
        r2.rl.cpu_store.have = None
        return got

    monkeypatch.setattr(r2.rl.cpu_store, "lease", late)
    assert torch.equal(wv._wave(r2, toy, x, [16]), want)
    assert r2.rl.stats["own_experts"] == 2 * (L - 1) and r2.rl.stats["own_lost"] == 1 and r2.rl._leases == {} and r2.rl.cpu_store.busy == 0 and r2.rl.store.busy == 0


@pytest.mark.parametrize("why", ["a partner that takes no part", "no rank known", "nobody counted", "a narrow pass"])
def test_nothing_is_lent_where_nobody_would_compute_it(rigs, lend, monkeypatch, why):
    T = 24 if why == "a narrow pass" else 40
    toy, x, want = wv._reference(rigs, T)
    asked = _asked(lend, monkeypatch, toy, x, [8], "2")
    r = lend("2")
    if why == "a partner that takes no part":
        r.rl.owner_ranks = {1: 77}
    elif why == "no rank known":
        r.rl.owner_ranks = {}
    elif why == "nobody counted":
        r.rl.heat_fn = lambda: None
    assert torch.equal(wv._wave(r, toy, x, [8]), want)
    assert r.rl.stats["own_experts"] == 0 and r.rl.stats["remote_windows"] == L and r.own_slots == asked


def test_no_more_than_the_partner_cards_have_slots_for(rigs, lend):
    T = 40
    toy, x, want = wv._reference(rigs, T)
    r = lend("50")
    assert torch.equal(wv._wave(r, toy, x, [16]), want)
    room = 8 - wv.N_SLOW - wv.N_CPU
    assert all(len(_lent(r, l)) == min(room, N_HOST - 1) for l in range(L)) and r.rp.stats["experts"] <= 8 * L


def test_with_both_relieved_cards_out_of_the_pass(rigs3, monkeypatch):
    """Three partner cards, two of them sit the pass out: their experts, the CPU tier's and one of the host's own go to the one that is left."""
    T, cuts = 40, [16]
    toy, x, want = q19._reference(rigs3, T)
    monkeypatch.setenv(own.ENV, "1")
    r = rigs3(slots=8)
    r.heat = np.random.default_rng(7).integers(1, 1000, (L, E)).astype(np.float64)
    r.rl.heat_fn, r.rl.owner_ranks = (lambda: r.heat), {1: q19.OWNER}
    for v in r.looked.values():
        v.clear()
    assert torch.equal(wv._wave(r, toy, x, cuts), want) and not r.errors
    assert r.rl.stats["sat_out"] == 1 and r.rl.stats["own_experts"] == L and not r.looked[q19.FAST] and not r.looked[q19.SLOW]
    assert r.rl._own_pass[1:] == (1, ((q19.FAST, q19.SLOW), 5))                         # this kind of pass has its own times
    r.rl.owner_ranks = {1: q19.FAST}                                                    # a card that sits out computes nothing for us
    assert torch.equal(wv._wave(r, toy, x, cuts), want) and r.rl.stats["own_experts"] == L


def test_the_start_hands_the_relief_the_counts_and_the_ranks_of_the_owner_cards(tmp_path, monkeypatch):
    """The start's own function: the executor's prefill heat as it is at the moment of the question, the rank behind every owner card."""
    import types

    from flliper.srt import formhp_construct as fc

    monkeypatch.setenv("FLLIPER_FORMHP_PEER_CARDS", q19.CARDS)
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    main, path = rt._Store(), str(tmp_path / "mailbox")
    main.ring_path, main.stride, main.rec_bytes, main.n_slots = pr.relief_paths(path)["main"], 2, 2, int(main.ring.t.numel()) // 2
    a, b, fast, slow = rt.PEERS
    lane = types.SimpleNamespace(geometry=types.SimpleNamespace(peers=rt.PEERS, prefill_sub_chunk_rows=3, layers_per_round=L), compact_tiers=lambda: {fast: rt.CODE[fast], slow: rt.CODE[slow]},
                                 prefill_peers=rt.PEERS)
    driver, runtime = types.SimpleNamespace(form_marlin=main, form_marlin_args={"path": "-"}), types.SimpleNamespace(exchange=lane)
    rl = fc._attach_pf_relief(driver, runtime, None, rt._tier_map4(), types.SimpleNamespace(path=path, codec=lambda layer: None), "cpu")
    assert rl.owner_cards == (1, 2) and rl.owner_ranks == {1: a, 2: b} and rl.heat_fn() is None      # no executor yet: nothing is lent
    from flliper.srt.layers.moe.formhp_swap_cascade import CascadeExecutor

    assert "self.heat_prefill" in __import__("inspect").getsource(CascadeExecutor.observe_prefill_row)
    driver.executor = types.SimpleNamespace(heat_prefill=np.ones((L, E)))
    assert rl.heat_fn() is driver.executor.heat_prefill


# ---- how many ----------------------------------------------------------------------------------------------------------------------------------------------------
def _run(curve, passes, seed, scatter=0.03, share=None, key="k", room=99):
    """``passes`` passes of a card whose rows take ``curve[n]`` us with n lent experts, scattered. -> (the share, what every pass ran with)"""
    rng, s, ran = np.random.default_rng(seed), share or own.Share(), []
    for _ in range(passes):
        n = s.choose(key, room)
        ran.append(n)
        s.observe(key, n, 14000, 14.0 * curve[n] * float(rng.normal(1.0, scatter)))
    return s, ran


NOTHING_WINS = {0: 100.0, 6: 101.0, 12: 103.0, 18: 105.0, 24: 108.0}
TWELVE = {0: 100.0, 6: 96.0, 12: 92.0, 18: 95.0, 24: 99.0}


def test_none_is_the_answer_in_doubt_and_looking_costs_less_than_one_per_cent():
    ends, mean, late = [], [], []
    for seed in range(60):
        s, ran = _run(NOTHING_WINS, 400, seed)
        ends.append(s.in_use("k"))
        mean.append(np.mean([NOTHING_WINS[n] for n in ran[:40]]) - 100.0)                 # beside a server that lends nothing, in per cent
        late.append(np.mean([NOTHING_WINS[n] for n in ran[40:]]) - 100.0)
        assert ran[0] == 0 and s.kinds["k"].settled
    assert ends.count(0) >= 54 and np.mean(mean) < 1.0 and np.mean(late) < 1.0
    flat = [_run(dict.fromkeys(own.LEVELS, 100.0), 60, seed)[0].in_use("k") for seed in range(60)]
    assert flat.count(0) >= 42                                                            # the passes' scatter alone moves it seldom


def test_a_number_that_pays_is_found_within_a_few_prompts_and_stays():
    found = []
    for seed in range(40):
        s, ran = _run(TWELVE, 24, seed)                                                   # five prompts of 72 000 tokens
        found.append(s.in_use("k"))
        assert ran[:8] == [0, 12] * 4 and len(set(ran)) <= 4
    assert found.count(12) >= 34 and found.count(0) <= 2
    s, ran = _run(TWELVE, 24, 1)
    _, ran = _run(TWELVE, 240, 2, share=s)
    assert s.in_use("k") == 12 and ran.count(12) >= 225 and set(ran) <= {6, 12, 18}       # one pass in 24 looks beside it


@pytest.mark.parametrize("curve, narrow, end", [(TWELVE, 12, 12), (TWELVE, 0, 12), (NOTHING_WINS, 0, 0), (NOTHING_WINS, 12, 0)])
def test_the_width_and_the_depth_of_a_pass_are_no_reason(curve, narrow, end):
    """The passes with one of the two numbers are the narrow, shallow ones: by the row they take 14 % more, by their work what the number of experts makes of it."""
    from flliper.srt.layers.moe.formhp_relief_price import work

    ends = []
    for seed in range(20):
        rng, s = np.random.default_rng(seed), own.Share()
        for _ in range(24):
            n = s.choose("k", 99)
            rows, depth = (10000, 0) if (n == narrow if narrow == 0 else n != 0) else (16000, 90000)
            s.observe("k", n, rows, 1e-3 * work(rows, depth) * curve[n] * float(rng.normal(1.0, 0.01)), depth)
        ends.append(s.in_use("k"))
    assert ends.count(end) >= 18, ends


def test_it_does_not_jump_to_and_fro():
    for seed in range(20):
        s, _ = _run(TWELVE, 24, seed)
        uses = []
        for i in range(200):
            _run(TWELVE, 1, 1000 * seed + i, share=s)
            uses.append(s.in_use("k"))
        assert sum(a != b for a, b in zip(uses, uses[1:])) <= 1, seed


def test_the_line_says_what_the_looking_has_cost():
    """The half per cent is reckoned, the server counts it. The passes with another number than the one in use, beside what they would have taken with it."""
    for seed in range(4):
        s, ran = _run(NOTHING_WINS, 100, seed, scatter=0.0)
        k = s.kinds["k"]
        assert k.use == 0 and k.looks == sum(n != 0 for n in ran) > 4
        assert k.look_ms == pytest.approx(sum(14.0 * (NOTHING_WINS[n] - 100.0) for n in ran), rel=1e-6) and k.ms == pytest.approx(sum(14.0 * NOTHING_WINS[n] for n in ran), rel=1e-6)
        assert f"looks={k.looks},looks_cost_ms=+{k.look_ms:.0f}(+{100 * k.look_ms / k.ms:.2f}%)" in s.words("k") and k.look_ms < 0.01 * k.ms
    s, ran = _run(TWELVE, 8, 0, scatter=0.0)
    assert s.kinds["k"].look_ms == pytest.approx(-14.0 * 8.0 * 4, rel=1e-6) and "looks_cost_ms=-448(" in s.words("k")      # four passes with 12 were eight per cent quicker: it brought time
    s, ran = _run(dict.fromkeys(own.LEVELS, 100.0), 400, 5)
    assert abs(s.kinds["k"].look_ms) < 0.005 * s.kinds["k"].ms                                                                # the scatter of single passes is no cost


def test_what_clearly_quicker_means():
    old = [100.0, 102.0, 98.0, 101.0]
    assert own.clearly([95.0, 96.0, 97.0, 94.0], old) and not own.clearly([99.5, 101.0, 99.0, 100.5], old)      # beyond the scatter, or within it
    assert not own.clearly([90.0, 110.0, 91.0, 112.0], old) and not own.clearly([], old) and not own.clearly([90.0], [])


def test_every_kind_of_pass_has_its_own_answer():
    s = own.Share()
    for seed in range(3):
        _run(TWELVE, 24, seed, share=s, key="the slow card sits out", scatter=0.01)
        _run(NOTHING_WINS, 24, seed, share=s, key="both sit out", scatter=0.01)
    assert (s.in_use("the slow card sits out"), s.in_use("both sit out")) == (12, 0)


def test_a_number_the_partners_have_no_slots_for_is_not_tried_and_a_strange_one_not_counted():
    s, ran = _run(NOTHING_WINS, 40, 0, room=8)
    assert set(ran) == {0} or set(ran) <= {0, 6}
    s, _ = _run(TWELVE, 24, 1, scatter=0.01)
    assert s.in_use("k") == 12 and s.choose("k", 7) == 6 and s.choose("k", 3) == 0 and s.choose("k", 99) in (6, 12, 18)
    n = s.kinds["k"].passes
    s.observe("k", 7, 1000, 0.001)
    s.observe("k", 12, 0, 1.0)
    assert s.kinds["k"].passes == n


def test_the_passes_of_the_rig_are_told_to_it(rigs, lend, monkeypatch):
    T = 40
    toy, x, want = wv._reference(rigs, T)
    r = lend("auto")
    r.rl.own_share = own.Share(levels=(0, 1, 2), samples=2)
    told = []
    real = r.rl.own_share.observe
    monkeypatch.setattr(r.rl.own_share, "observe", lambda key, n, rows, ms, depth: (told.append((key, n, rows)), real(key, n, rows, 100.0 * (3 - n) if n else 400.0, depth)))
    for i in range(10):
        assert torch.equal(wv._wave(r, toy, x, [16]), want), i
    key = ((), 5)
    assert told[:8] == [(key, n, T) for n in (0, 1, 0, 1, 1, 2, 1, 2)]                    # one against none, two against one: each pays here
    assert r.rl.own_share.in_use(key) == 2 and [n for _k, n, _t in told[8:]] == [2, 2]
    assert r.rl.stats["own_experts"] == L * sum(n for _k, n, _t in told) and "own_us_a_row=[use=2,settled," in r.rl.line()


def test_a_pass_with_a_window_of_the_hosts_own_tells_nothing(rigs, monkeypatch):
    """One window of the pass was not relieved, the host computed all of its own experts there: the time says nothing about the number, and none is told."""
    r, told = rigs(), []
    monkeypatch.setattr(r.rl.own_share, "observe", lambda *a: told.append(a))
    key, L = ("a kind",), r.rl.n_layers
    for rnd, relieved, begun, want in ((7, L, 7, 1), (8, L - 1, 8, 0), (9, 0, 9, 0), (10, L, 9, 0)):          # (the last: the count is still the pass's before it)
        r.rl._own_pass, r.rl._pass = (rnd, 6, key), (begun, L, relieved, r.rl._pass[3])
        r.rl.pass_over(rnd, 9000, 700.0)
        assert len(told) == want, (rnd, told)
        told.clear()
    r.rl._own_pass, r.rl._pass = (11, 6, None), (11, L, L, r.rl._pass[3])
    r.rl.pass_over(11, 9000, 700.0)
    assert not told, "a pass nobody asked the question of has no kind"


def test_the_choice_of_a_layer():
    heat = np.array([5.0, 0.0, 9.0, 7.0, np.nan, 1.0])
    assert own.pick(heat, [0, 1, 2, 3, 4, 5], 3) == (2, 3, 0) and own.pick(heat, [1, 4], 2) == () and own.pick(heat, [], 2) == () and own.pick(heat, [0], 0) == ()
    assert own.pick(heat, range(6), 2, before=(3, 0)) == (2, 3)                         # 12 of 16: too little left of what the best two would hold
    assert own.pick(heat + 100.0, [0, 2, 3, 5], 2, before=(3, 0)) == (3, 0)             # nearly as good: the masks on the card stay
    got = own.deal((2, 3, 0, 5), heat, {1: 0, 2: 3}, (1, 2), slots=4)
    assert got == ((2, 1), (3, 2), (0, 1), (5, 1))                                      # the card with fewer lookups next, as long as it has a slot
    assert own.deal((2, 3), heat, {1: 4, 2: 4}, (1, 2), slots=4) == ()


@pytest.mark.parametrize("text, want", [("auto", None), ("", None), ("0", 0), ("12", 12), ("-3", 0), ("viele", 0)])
def test_the_switch(text, want):
    from flliper.srt import formhp_pf2b_switches as sw

    assert own.setting({own.ENV: text}) == want and own.setting({}) is None and own.ENV in sw.NAMES


# ---- do the borrowed copies come later -------------------------------------------------------------------------------------------------------------------------------
class _Clocked:
    """An event of a card whose streams run on one clock: a stream's own time moves by what it does, and up to an event it waits for."""

    def __init__(self, world, timed):
        self.world, self.timed, self.t = world, timed, None

    def record(self, stream=None):
        name = "compute" if stream is None else stream.name
        if name == "copy":                                                             # (an idle stream's event is due at once: not before the thread that queues it)
            self.world[name] = max(self.world[name], self.world["compute"])
        self.t = self.world[name]
        self.world["log"].append((name, "record", self.timed))

    def elapsed_time(self, other):
        assert self.timed and other.timed, "an event that was not made to be read"
        return (other.t - self.t) * 1e3

    def synchronize(self):
        pass


class _Lane:
    def __init__(self, name, world):
        self.name, self.world = name, world

    def wait_event(self, ev):
        self.world[self.name] = max(self.world[self.name], ev.t)


@pytest.mark.parametrize("copy_s, late", [(0.002, 0), (0.050, 3)])
def test_a_partner_says_how_long_its_borrowed_copies_take_and_whether_it_stands_for_them(monkeypatch, copy_s, late):
    import re

    import test_formhp_qwen_relief_two_1223 as two
    from flliper.srt.layers.moe import formhp_peer_cardclock as cc

    p, row = two._peer(6)
    world = {"compute": 1.0, "copy": 0.0, "log": []}
    compute, copy = _Lane("compute", world), _Lane("copy", world)
    p.cuda, p._copy_stream, p.lander.block, p._small = True, copy, [], (lambda t, dev: t)
    monkeypatch.setattr(torch.cuda, "Event", lambda enable_timing=False: _Clocked(world, enable_timing))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: compute)

    class _Ctx:
        def __init__(self, _s):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(torch.cuda, "stream", _Ctx)
    land = p.lander.land

    def takes_a_while(*a, **k):
        world["copy"] = max(world["copy"], world["compute"]) + copy_s                 # (a copy is queued now and takes its time)
        return 1_000_000 * (land(*a, **k) // 2)

    monkeypatch.setattr(p.lander, "land", takes_a_while)
    clock = cc.CardClock(1, 0, True, emit=lambda line: None)
    clock.loads = p
    clock.open(1, 2048, 2)
    for layer, ex in enumerate(([1, 2, 3], [4, 5, 6], [7, 8, 9])):
        row(layer, ex)
    for layer in range(3):
        st = p.begin(1, layer)
        for _ in range(2):
            two._apply(p, st)
            world["compute"] += 0.010                                                  # a sub-chunk
        p.end_window(1, layer)
        clock.mark("relief")
    said = clock.close()
    f = lambda k: float(re.search(rf"\b{k}=(-?[\d.]+)", said)[1])  # noqa: E731
    assert f("load_ms") == pytest.approx(3e3 * copy_s) and f("load_mb") == 9 and re.search(rf"load_late=(\d)/3 ", said)[1] == str(max(late, 1))
    assert (f("load_wait_ms") > 60.0) == bool(late)                                    # layer 0 has nobody ahead of it, the others only wait when the copies are slow
    assert p.spans is None                                                             # nobody asks any more: no timed events
    n = len(world["log"])
    row(3, [1, 2])
    two._apply(p, p.begin(1, 3))
    assert not any(timed for _s, _r, timed in world["log"][n:])


# ---- counter-checks ------------------------------------------------------------------------------------------------------------------------------------------------
def test_counter_check_a_host_that_keeps_the_lent_lookups_counts_them_twice(rigs, lend, monkeypatch):
    T = 40
    toy, x, want = wv._reference(rigs, T)
    r = lend("2")
    monkeypatch.setattr(pr.ReliefWindow, "host_own_inputs", lambda self, s, w: (s, w))
    assert not torch.equal(wv._wave(r, toy, x, [16]), want)


def test_counter_check_a_partner_that_is_not_told_leaves_them_out(rigs, lend, monkeypatch):
    T = 40
    toy, x, want = wv._reference(rigs, T)
    r = lend("2")
    real = r.rl.table.write_row
    monkeypatch.setattr(r.rl.table, "write_row", lambda layer, seq, rnd, entries: real(layer, seq, rnd, [e for e in entries if e[0] not in _mine(r, layer)]))
    assert not torch.equal(wv._wave(r, toy, x, [16]), want)


def test_counter_check_a_masked_lookup_that_carries_a_lent_id_is_computed_by_nobody_twice(rigs, lend):
    """The redirect's id stands in the slow card's masked lookups with weight 0: were it lent, the partner would compute those lookups for nothing. It never is."""
    T = 40
    toy, x, want = wv._reference(rigs, T)
    r = lend("3")
    assert torch.equal(wv._wave(r, toy, x, [16]), want)
    assert all(r.rl._plan(l, True).redirect not in _lent(r, l) for l in range(L))
