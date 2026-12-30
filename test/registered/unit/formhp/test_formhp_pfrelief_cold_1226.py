"""FORMHP-PFRELIEF-COLD: a prompt pass nobody is relieved in hands its experts of host RAM to the partner cards.

The REAL host runtime, partner threads, relief, table and exchange over the fake fabric (integer data: every sum is exact, whoever computes a term). A partner card runs a pass of ONE sub-chunk from its recorded
pieces, which know nothing of the relief, unless the relief says at the pass's first request that it may have a share in it; the stand-in for that (:func:`recorded`) asks the real ``PfReliefPeer.may_share``.

  * the sum is the one of a rig without a relief; the host card loads nothing and reads no routes back; every seat computes what it holds, the slow one too;
  * layers without an expert in host RAM, the first and the last included; records that are missing, or leave the ring; more experts than slots: the host card computes what is left, once;
  * when: from so many on, never with 0, any number in a pass of several sub-chunks, not at a decode round's width, not in a relieved pass; the seats are relieved again behind it;
  * such a pass is no price of a mode of the cold stream;
  * counter-checks: a partner card that is not told, a host that keeps what it gave away."""

from __future__ import annotations

import random

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_pf_relief_1121 as rt
import test_formhp_pfovl_1026 as ovl
import test_formhp_pfpipe_1027 as pipe
import test_formhp_qwen_relief_wavefront_1223 as wv
import test_formhp_wide_after_exchange_1225 as wide
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_cold_stream as cs_mod
from flliper.srt.layers.moe import formhp_pf_relief as pr
from flliper.srt.layers.moe.formhp_prefill_cpu_split import PrefillCpuSplit
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="stage-a-test-cpu")

L, E = kit.L, kit.E
N_CPU = kit.COUNTS[fw.TIER_CPU]                   # of a layer, in host RAM
ROUTED = 1 << 20
rigs = wv.rigs


def recorded(r):
    """The partner card's way into a pass (formhp_peer_pfgraph.serve_window): one sub-chunk and no word of a share = the recorded pieces, for the whole pass."""
    rp, seen, chunks = r.rp, {"eager": 0, "recorded": 0}, {}
    state = {"on": True}
    begin, end, sit_out = rp.begin, rp.end_window, r.host._pf_sit_out

    def ask(round_no, layer, T, n_chunks, *a, **k):
        if layer == 0:
            chunks[round_no] = n_chunks
        return sit_out(round_no, layer, T, n_chunks, *a, **k)

    def begin_(round_no, layer):
        if layer == 0:
            state["on"] = rp.may_share(round_no, chunks[round_no])
            seen["eager" if state["on"] else "recorded"] += 1
        return begin(round_no, layer) if state["on"] else None

    def end_(round_no, layer):
        if state["on"]:
            end(round_no, layer)

    r.host._pf_sit_out, rp.begin, rp.end_window, r.seen = ask, begin_, end_, seen


class Loads(wide.Stream):
    """The host card's stream: which rows each of its calls computed."""

    def __init__(self, r, rng):
        super().__init__(r, rng)
        self.calls = []

    def __call__(self, layer, h, slots, w, rows=None, as_block=False):
        self.calls.append((int(layer), None if rows is None else sorted(int(x) for x in rows)))
        return super().__call__(layer, h, slots, w, rows=rows, as_block=as_block)


@pytest.fixture
def make(rigs, monkeypatch):
    def build(from_=1, routed=True, store=None, real=False, seed=0):
        monkeypatch.setenv(pr.ENV_COLD_FROM, str(from_))
        monkeypatch.setattr(pr, "ACK_WAIT_S", 1.0)
        r = rigs(main=store)
        r.rl.owner_ranks = {1: wv.OWNER}
        r.host.host_experts, r.rows = wide.Tier(r.arenas[fw.TIER_HOST].apply), None
        r.host.cold_stream = wide.real_stream(r) if real else Loads(r, random.Random(seed))
        r.host.cold_stream.stream_all_min = ROUTED if routed else 0
        apply_cpu, r.cpu = r.arenas[fw.TIER_CPU].apply, []

        def engine(layer, h, slots, w):
            r.cpu.append(int((slots >= 0).sum()))
            return fw.reference_masked_partial(apply_cpu, layer, h.to(torch.float32), slots, w)

        r.host.cpu_split = PrefillCpuSplit(engine, cpu_per_expert_us=1.0, cpu_per_row_us=0.1, rates=lambda: (0.1, 0.01, 0.0))
        r.back = []
        split = r.host._cpu_split_window
        r.host._cpu_split_window = lambda layer, *a: (r.back.append(layer), split(layer, *a))[1]
        recorded(r)
        return r

    return build


def run(r, monkeypatch, T, cuts=None, rest=None):
    toy, x, y0 = wide.want(monkeypatch, T)
    y = pipe.wavefront_k(r, toy, x, cuts)[0] if cuts else ovl.sequential(r, toy, x, [0] + ([rest] if rest else []))[0]
    if hasattr(r.host.cold_stream, "end_round"):
        r.host.cold_stream.end_round()
    assert not r.errors, r.errors
    assert torch.equal(y, y0), f"{T} rows: a wrong sum in rows {(y.float() != y0.float()).any(1).nonzero().reshape(-1).tolist()}"


def clean(r):
    """What the relief holds of the rings between two passes: nothing."""
    left = (dict(r.rl._leases), list(r.rl._closed), r.rl.store.busy, getattr(r.rl.cpu_store, "busy", 0))
    assert left == ({}, [], 0, 0), left
    return True


def alone(r):
    s = r.rl.stats
    return s["alone_passes"], s["alone_windows"], s["alone_experts"], s["experts"]


@pytest.mark.parametrize("T", [5, 7, 8])
@pytest.mark.parametrize("routed", [True, False], ids=["routed", "every row"])
def test_a_narrow_pass_gives_its_cold_experts_away(make, monkeypatch, T, routed):
    r = make(routed=routed)
    run(r, monkeypatch, T)
    assert alone(r) == (1, L, N_CPU * L, 0) and r.rl.stats["cpu_host"] == 0
    assert r.host.cold_stream.calls == [] and r.back == [] and r.cpu == []            # nothing loaded, no routes read back, nothing on the processor
    assert r.rp.stats["experts"] == N_CPU * L and r.seen == {"eager": 1, "recorded": 0}
    assert sum(r.slow_lookups) > 0 and clean(r)                                       # the slow card computes what it holds
    assert f" cold_given={N_CPU * L}(alone)" in r.lines[-1] and f"cold_alone=1/{L}/{N_CPU * L} " in r.rl.line()


@pytest.mark.parametrize("from_", [0, N_CPU * L + 1], ids=["never", "fewer than asked for"])
def test_otherwise_the_pass_is_the_one_of_before(make, monkeypatch, from_):
    r = make(from_=from_)
    run(r, monkeypatch, 8)
    assert alone(r) == (0, 0, 0, 0) and r.back == list(range(L)) and r.seen == {"eager": 0, "recorded": 1}
    assert r.host.cold_stream.calls or r.cpu
    assert "cold_given" not in r.lines[-1]
    monkeypatch.setenv(pr.ENV_COLD_FROM, str(N_CPU * L))                              # in the running server
    run(r, monkeypatch, 8)
    assert alone(r) == (1, L, N_CPU * L, 0) and r.seen == {"eager": 1, "recorded": 1}


@pytest.mark.parametrize("none", [(0,), (0, 1), (2,), (L - 1,), (0, 1, L - 1), (0, 2, L - 1), (1, 2, 3)])
@pytest.mark.parametrize("routed", [True, False], ids=["routed", "every row"])
def test_layers_without_an_expert_in_host_ram(make, monkeypatch, none, routed):
    r = make(routed=routed)
    for la in none:
        for e in [e for e in range(E) if int(r.tmap.tier_of[la, e]) == fw.TIER_CPU]:
            assert wide.move(r, la, e, fw.TIER_HOST)
    at, early = [-1], []
    opens, writes = r.rl.open_window, r.rl.table.write_row
    monkeypatch.setattr(r.rl, "open_window", lambda rnd, la, *a, **k: (at.__setitem__(0, la), opens(rnd, la, *a, **k))[1])
    monkeypatch.setattr(r.rl.table, "write_row", lambda la, seq, rnd, entries: (early.append((la, len(entries), at[0])), writes(la, seq, rnd, entries))[1])
    for i in range(1, 3):
        run(r, monkeypatch, 8)
        n = L - len(none)
        assert alone(r) == (i, i * n, i * n * N_CPU, 0) and r.host.cold_stream.calls == [] and r.back == []
        assert r.seen == {"eager": i, "recorded": 0} and clean(r)                     # told in the first layer whatever lies there; settled whatever lies in the last
        assert not r.rl.not_open
        # every share but the first layer's is written, and can be loaded, a window early: also behind a layer without one
        assert early == ([(0, 0, 0)] if 0 in none and 1 in none else [(1, N_CPU, 0), (0, 0, 0)] if 0 in none else [(0, N_CPU, 0)]) + [
            (la, N_CPU, la - 1) for la in range(2 if 0 in none else 1, L) if la not in none]
        early.clear()
        if none == (0, 1, L - 1):                                                     # (the partner card's side: the row was there before its request; behind a window with a share it may still be on its way)
            assert r.rp.stats["ahead_hits"] == i


def test_the_host_card_loads_what_has_no_record(make, monkeypatch):
    r = make()
    gone = {(la, max(e for e in range(E) if int(r.tmap.tier_of[la, e]) == fw.TIER_CPU)) for la in range(L)}
    r.rl.cpu_store.have = {(la, e) for la in range(L) for e in range(E)} - gone
    run(r, monkeypatch, 8)
    assert alone(r) == (1, L, (N_CPU - 1) * L, 0) and r.rl.stats["cpu_host"] == L
    assert r.host.cold_stream.calls == [(la, [int(r.tmap.cpu_row[la, e])]) for la, e in sorted(gone)] and r.back == [] and clean(r)      # by name: no look into the routes


def test_a_layer_whose_record_leaves_the_ring_is_the_host_cards(make, monkeypatch):
    r = make()
    gives, every = r.rl.gives_cold, {(la, e) for la in range(L) for e in range(E)}

    def then_it_leaves(*a, **k):
        got = gives(*a, **k)
        [r.rl._plan(la, True) for la in range(L)]                                     # the plans know it still
        r.rl.cpu_store.have = every - {(2, e) for e in range(E)}
        return got

    monkeypatch.setattr(r.rl, "gives_cold", then_it_leaves)
    run(r, monkeypatch, 8)
    assert alone(r) == (1, L - 1, N_CPU * (L - 1), 0) and [c[0] for c in r.host.cold_stream.calls] == [2] and clean(r)
    assert dict(r.rl.not_open) == {"no_record_in_ring": 1} and f" relief={L - 1}/{L} relief_not=no_record_in_ring:1 " in r.lines[-1]      # (looked at again at its own window)


@pytest.mark.parametrize("over", [False, True], ids=["as many as are asked for", "one too few"])
def test_more_experts_than_slots(make, monkeypatch, over):
    r = make()
    for e in [e for e in range(E) if int(r.tmap.tier_of[1, e]) in (fw.TIER_HOST, fw.TIER_PEER1)][:-1]:
        wide.move(r, 1, e, fw.TIER_CPU)
    n = int((r.tmap.tier_of[1] == fw.TIER_CPU).sum())
    cap = r.rl._each()
    assert n > cap
    monkeypatch.setenv(pr.ENV_COLD_FROM, str(N_CPU * (L - 1) + cap + over))           # what the slots hold counts, not what lies there
    run(r, monkeypatch, 8)
    if over:
        assert alone(r) == (0, 0, 0, 0) and len(r.back) == L
        return
    assert alone(r) == (1, L, N_CPU * (L - 1) + cap, 0) and r.rl.stats["cpu_host"] == n - cap and clean(r)
    assert [(la, len(rows)) for la, rows in r.host.cold_stream.calls] == [(1, n - cap)]


def test_passes_of_every_width_in_turn(make, monkeypatch):
    r = make()
    for i, T in enumerate((8, 40, 6, 40, 40, 8)):
        r.slow_lookups.clear()
        run(r, monkeypatch, T)
        assert (sum(r.slow_lookups) == 0) == (T == 40), (i, T)                        # relieved in the wide ones alone, and there of everything
        assert clean(r)
    assert alone(r)[:3] == (3, 3 * L, 3 * N_CPU * L) and r.rl.stats["experts"] == 3 * wv.N_SLOW * L
    assert r.seen == {"eager": 6, "recorded": 0}


@pytest.mark.parametrize("cuts", [None, [16], [8, 24]], ids=["one part", "two ranges", "three ranges"])
def test_a_wide_pass_nobody_is_relieved_in_gives_any_number(make, monkeypatch, cuts):
    r = make(from_=1000, routed=False)                                                # (several sub-chunks: the partner cards run them from Python anyway)
    monkeypatch.setenv(pr.ENV_FROM_ROWS, "1000")
    run(r, monkeypatch, 40, cuts=cuts)
    assert alone(r) == (1, L, N_CPU * L, 0) and sum(r.slow_lookups) > 0 and clean(r)
    assert r.host.cold_stream.calls == [] and r.rl.sit_not["narrow"] == 1
    monkeypatch.setenv(pr.ENV_COLD_FROM, "0")
    run(r, monkeypatch, 40, cuts=cuts)
    assert alone(r) == (1, L, N_CPU * L, 0) and len(r.host.cold_stream.calls) == L


def test_a_decode_rounds_width_is_none(make, monkeypatch):
    real = type(kit.geometry()).is_prefill_window
    monkeypatch.setattr(type(kit.geometry()), "is_prefill_window", lambda self, rows, n: False if int(rows) == 6 and int(n) == 1 else real(self, rows, n))
    r = make()
    run(r, monkeypatch, 6)
    assert alone(r) == (0, 0, 0, 0)
    run(r, monkeypatch, 7)
    assert alone(r)[0] == 1


@pytest.mark.parametrize("why", ["no card is ready", "a card that is not asked", "switched off", "the host card's alone", "no ring"])
def test_nobody_to_give_them_to(make, monkeypatch, why):
    r = make()
    if why == "no card is ready":
        r.rl.table.set_ready(1, 0)
    elif why == "a card that is not asked":
        r.rl.owner_ranks = {1: 7}
    elif why == "switched off":
        monkeypatch.setenv(pr.ENV, "off")
    elif why == "the host card's alone":
        monkeypatch.setenv(pr.ENV_CPU, "0")
    else:
        r.rl.cpu_store = None
    run(r, monkeypatch, 8)
    assert alone(r) == (0, 0, 0, 0) and len(r.back) == L and clean(r)


def test_a_first_window_that_fails_costs_the_pass_the_help_never_its_sum(make, monkeypatch):
    r = make()
    fill, n = r.rl.fill, []

    def failing(win, *a):
        n.append(win.key[1])
        raise RuntimeError("no memory for the rows")

    monkeypatch.setattr(r.rl, "fill", failing)
    run(r, monkeypatch, 8)
    assert n == [0] and alone(r)[1:3] == (0, 0) and r.seen == {"eager": 0, "recorded": 1}      # its row was never armed: the partner card runs recorded, no later window gives anything
    monkeypatch.setattr(r.rl, "fill", fill)
    run(r, monkeypatch, 8)
    assert alone(r)[1:3] == (L, N_CPU * L) and clean(r)


def test_too_few_records_are_asked_for_behind_the_pass(make, monkeypatch):
    class Wants(rt._Store):
        wanted = ()

        def want(self, keys):
            self.wanted = [tuple(k) for k in keys]
            return sum(not self._has(k) for k in keys)

    store = Wants(in_ring=())
    r = make(store=store)
    r.rl.store = store
    run(r, monkeypatch, 8)
    cold = {(la, e) for la in range(L) for e in range(E) if int(r.tmap.tier_of[la, e]) == fw.TIER_CPU}
    assert alone(r) == (0, 0, 0, 0) and cold <= set(store.wanted)
    store.have = set(store.wanted)
    run(r, monkeypatch, 8)
    assert alone(r)[:3] == (1, L, N_CPU * L)


# ---------------------------------------------------------------------------------------------------------------------
# the price of the cold stream's modes
# ---------------------------------------------------------------------------------------------------------------------
class _Target:
    stream_all_min = 0


def _policy(monkeypatch):
    pol = cs_mod.StreamAllPolicy(6144, frac=0.5, q_seed=0.0004, priced=True, explore=True, emit=lambda line: None)
    t = _Target()
    pol.targets.append(t)
    pol._restore_targets()
    return pol, t


def test_such_a_pass_is_no_price_of_a_mode(monkeypatch):
    pol, t = _policy(monkeypatch)
    thr = pol.threshold
    for _ in range(4):
        pol.begin_round(200, 0)
        pol.leave_out(200)
        pol.note_pass(200, 90.0, plain=True, prefix=0)
    assert not any(pol.price.values()) and pol.passes_seen == 4 and (pol.threshold, t.stream_all_min) == (thr, thr)
    pol.begin_round(200, 0)
    pol.leave_out(201)                                                                # another pass's rows
    pol.note_pass(200, 90.0, plain=True, prefix=0)
    assert sum(len(v) for v in pol.price.values()) == 1
    pol.begin_round(200, 0)
    pol.note_pass(200, 90.0, plain=True, prefix=0)                                    # (the mark goes with its pass)
    assert sum(len(v) for v in pol.price.values()) == 2


def test_an_exploration_gives_its_budget_back(monkeypatch):
    import flliper.srt.formhp_pdconc  # noqa: F401 -- (a round's state is known: the policy explores)

    pol, t = _policy(monkeypatch)
    lo = max(pol.EXPLORE_MIN_ROWS, cs_mod._graph_max_rows() + 1)
    pol.begin_round(lo, 0)
    assert pol._cur["explore"] and pol.explore_passes == 1
    pol.leave_out(lo)
    pol.note_pass(lo, 90.0, plain=True, prefix=0)
    assert pol.explore_passes == 0 and pol.explore_refunded == 1 and not any(pol.price.values()) and t.stream_all_min == pol.threshold


def test_the_pass_tells_the_policy_and_asks_it_what_it_would_load(make, monkeypatch):
    r = make(from_=N_CPU * L // 2 + 1)

    class Pol:
        share, left = 0.5, []

        def f_of(self, T):
            return self.share

        def leave_out(self, T):
            self.left.append(T)

        def observe(self, *a, **k):
            pass

        def end_round(self):
            pass

    r.host.cold_stream.policy = pol = Pol()
    r.host.cold_stream.all_rows = lambda layer, n, count=True: list(range(n))
    run(r, monkeypatch, 8)
    assert alone(r)[0] == 0 and pol.left == []                                        # half of them would be loaded: one too few
    pol.share = 0.75                                                                  # nine would be loaded, seven are asked for
    r.rl.cpu_store.have = {(la, e) for la in range(L) for e in range(E) if int(r.tmap.tier_of[la, e]) != fw.TIER_CPU or la > 0}
    run(r, monkeypatch, 8)
    assert alone(r)[0] == 0 and pol.left == []                                        # three of them would have to be all the same: six
    r.rl.cpu_store.have = None
    run(r, monkeypatch, 8)
    assert alone(r)[0] == 1 and pol.left == [8]
    pol.share, r.host.cold_stream.stream_all_min = 0.0, 0                             # the pass streams every row: all of them
    run(r, monkeypatch, 8)
    assert alone(r)[0] == 2 and pol.left == [8, 8]


# ---------------------------------------------------------------------------------------------------------------------
# everything at once
# ---------------------------------------------------------------------------------------------------------------------
SEEN = {}


@pytest.mark.parametrize("seed", range(10))
def test_every_expert_once_whatever_was_moved_and_whoever_takes_it(make, monkeypatch, seed):
    rng = random.Random(1000 + seed)
    r = make(real=seed % 2 == 0, seed=seed)
    told = []
    for _step in range(14):
        n = wide.exchange(r, rng)
        if rng.random() < 0.4:
            for st in (r.rl.store, r.rl.cpu_store):
                st.have = {(la, e) for la in range(L) for e in range(E) if rng.random() < 0.85}
        monkeypatch.setenv(pr.ENV_COLD_FROM, str(rng.choice([0, 1, 1, 4, 9])))
        monkeypatch.setenv(pr.ENV_AHEAD, str(rng.choice([0, 1, 1])))
        monkeypatch.setenv(pr.ENV_FROM_ROWS, str(rng.choice([0, 0, 30, 1000])))
        r.host.cold_stream.stream_all_min = rng.choice([0, 7, ROUTED])
        kind = rng.choice(["decode", "short", "short", "short", "wide", "short+wide", "wave"])
        told.append((n, kind))
        if kind == "decode":
            r.forward(rng.randrange(1, 5))
            continue
        T = rng.randrange(5, 9) if kind == "short" else rng.randrange(17, 62)
        if kind == "wave":
            r.host.cold_stream.stream_all_min = 0
        try:
            run(r, monkeypatch, T, cuts=[8 * rng.randrange(1, max(2, T // 8))] if kind == "wave" else None, rest=rng.randrange(5, 9) if kind == "short+wide" else None)
        except AssertionError as exc:
            raise AssertionError(f"seed {seed} {told}: {exc}; not_open={dict(r.rl.not_open)}") from exc
    s, rp = r.rl.stats, r.rp.stats
    for k, v in dict(passes=s["alone_passes"], windows=s["alone_windows"], experts=s["alone_experts"], relieved=s["experts"], left=s["cpu_host"], ahead=rp["ahead_hits"], routes_read=len(r.back), processor=sum(r.cpu),
                     recorded=r.seen["recorded"], eager=r.seen["eager"], **{f"{'real' if seed % 2 == 0 else 'stand_in'}": 1}).items():
        SEEN[k] = SEEN.get(k, 0) + int(v)


def test_every_way_was_gone():
    """The passes above went every way, or they prove nothing."""
    print("WEGE", SEEN)
    if SEEN:
        assert all(v > 0 for v in SEEN.values()), SEEN


# ---------------------------------------------------------------------------------------------------------------------
# counter-checks
# ---------------------------------------------------------------------------------------------------------------------
def test_counter_check_a_partner_card_that_is_not_told_leaves_them_out(make, monkeypatch):
    r = make()
    for e in [e for e in range(E) if int(r.tmap.tier_of[0, e]) == fw.TIER_CPU]:
        wide.move(r, 0, e, fw.TIER_HOST)
    real = pr.ReliefTable.arm_row
    monkeypatch.setattr(pr.ReliefTable, "arm_row", lambda self, layer, seq: None if int(self.w[self._row0(layer) + 1]) == 0 else real(self, layer, seq))      # the empty row of the first layer stays unarmed
    with pytest.raises(Exception, match="did not take their share"):
        run(r, monkeypatch, 8)
    assert r.seen == {"eager": 0, "recorded": 1}


def test_counter_check_a_host_that_keeps_what_it_gave_away_counts_it_twice(make, monkeypatch):
    r = make()
    r.rl.cpu_store.have = {(la, e) for la in range(L) for e in range(E)} - {(la, max(e for e in range(E) if int(r.tmap.tier_of[la, e]) == fw.TIER_CPU)) for la in range(L)}
    monkeypatch.setattr(pr.ReliefWindow, "host_cold_inputs", lambda self, slots, w: (slots, w))
    monkeypatch.setattr(Loads, "__call__", lambda self, layer, h, slots, w, rows=None, as_block=False: wide.Stream.__call__(self, layer, h, slots, w, rows=None, as_block=as_block))
    with pytest.raises(AssertionError, match="a wrong sum"):
        run(r, monkeypatch, 8)
