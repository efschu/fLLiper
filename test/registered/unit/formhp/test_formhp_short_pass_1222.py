# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100, the fixed cost of a short prefill pass): what a pass of a few hundred rows no longer does.

  * the wait for the card in every window that only serves to split the lookups of experts in host RAM: left out for a layer whose experts all lie on cards --
    asked of the table THIS pass classifies with, layer by layer; one expert in host RAM and the pass is computed as before (the rig compares every output
    with the dense reference: without its share the sum is wrong);
  * the instruments that only watch (card stamps, tier line, thread census): every 8th short pass; whatever a decision is made from runs in every pass."""
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_wp11_kit as kit  # noqa: E402
import test_formhp_prefill_stream_1026 as PS  # noqa: E402
import test_formhp_worker_forward_wp11 as wp11  # noqa: E402
from flliper.srt import formhp_pfpy as PF  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST  # noqa: E402
from flliper.srt.layers.moe.formhp_control import apply_cells  # noqa: E402
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

REAL_MAP = kit.make_tier_map


def tier_map(ram_layers):
    """The kit's placement; the three experts it leaves in host RAM lie on the host's card in every layer but ``ram_layers``."""
    m = REAL_MAP(0)
    tier, slot, row = (t.detach().cpu().numpy().copy() for t in (m.tier_of, m.slot_of, m.cpu_row))
    for l in range(kit.L):
        if l not in ram_layers:
            cold = np.flatnonzero(tier[l] == TIER_CPU)
            tier[l, cold], slot[l, cold], row[l, cold] = TIER_HOST, np.arange(4, 4 + len(cold)), -1
    return ExpertTierMap(torch.from_numpy(tier), torch.from_numpy(slot), torch.from_numpy(row), device="cpu")


class Stream(PS.FakeStream):
    stream_all_min = 1 << 30

    def __init__(self, rig, arenas):
        super().__init__(rig)
        self.arenas = arenas


class Heat:
    """The placer's counter: called with a decode window's ids, its ``counts`` with a prefill round's."""

    def __call__(self, layer, ids):
        pass

    def counts(self, *a, **k):
        pass


@pytest.fixture
def make(monkeypatch):
    rigs = []

    def rig(ram_layers, arenas=None):
        monkeypatch.setattr(kit, "make_tier_map", lambda seed=0: tier_map(ram_layers))
        r = wp11.Rig()
        rigs.append(r)
        r.host.cold_stream = Stream(r, {l: [None] * (3 if l in ram_layers else 0) for l in range(kit.L)} if arenas is None else arenas)
        r.host.cpu_split = types.SimpleNamespace(take_round=lambda: {"windows": 0}, note_round_stream=lambda *a: None)
        r.waits = []

        def split(layer, T, h, slots, w):                      # the split's one read of the card, counted
            r.waits.append(layer)
            return slots, w, None

        r.host._cpu_split_window = split
        r.host.prefillclock.emit = r.host.pfpy.emit = lambda line: None
        return r

    yield rig
    for r in rigs:
        r.stop.set()
        for t in r.threads:
            t.join(10.0)


def test_no_window_waits_when_every_expert_lies_on_a_card(make):
    r = make(ram_layers=())
    r.forward(12), r.forward(3), r.forward(40)                 # each output against the dense reference
    r.close()
    assert r.waits == [] and r.host.cold_stream.calls == []


def test_only_the_layer_with_an_expert_in_host_ram_waits_and_streams(make):
    r = make(ram_layers=(1, 3))
    r.forward(12)
    r.close()
    assert r.waits == [1, 3] and [c[0] for c in r.host.cold_stream.calls] == [1, 3]


@pytest.mark.parametrize("copies", [0, 110])
def test_mutant_leaving_it_out_with_an_expert_in_host_ram_makes_the_sum_wrong(make, monkeypatch, copies):
    """qwen-1224 (main): experts that do lie in host RAM, alone and among the rows of copies. Right with the question as it stands; a "no" for that layer and their share is in no sum -- nobody computes it from half a
    copy either: without the wait there is no CPU part at all -- and the round's end says so (NO-ARENA, the test below)."""
    arenas = {l: [None] * (copies + (3 if l == 1 else 0)) for l in range(kit.L)}
    r = make(ram_layers=(1,), arenas=arenas)
    r.forward(12), r.forward(40)                                # each output against the dense reference
    r.close()
    assert r.waits == [1, 1] and [c[0] for c in r.host.cold_stream.calls] == [1, 1]
    monkeypatch.setattr(fw.FormhpHostRuntime, "_host_ram_share", lambda self, layer: False)
    r = make(ram_layers=(1,), arenas=arenas)
    with pytest.raises(AssertionError):
        r.forward(12)
    assert r.waits == [] and r.host.cold_stream.calls == []


def test_an_expert_that_moves_to_host_ram_between_two_passes_is_seen_by_the_next(make):
    r = make(ram_layers=())
    r.forward(12)
    assert r.waits == []
    tm, layer = r.tmap, 2
    e = int(np.flatnonzero(tm.tier_of[layer].numpy() == TIER_HOST)[-1])
    weights = r.arenas[TIER_HOST].rows[(layer, int(tm.slot_of[layer, e]))]
    r.arenas[TIER_CPU].rows[(layer, 0)] = weights              # its bytes in host RAM, the table's cell, the stream's row: what a lease does
    apply_cells(tm, np.array([[layer, e, TIER_CPU, -1, 0]]))
    r.host.cold_stream.arenas[layer] = [None]
    r.forward(12)
    r.close()
    assert r.waits == [layer] and [c[0] for c in r.host.cold_stream.calls] == [layer]


def test_rows_that_hold_copies_and_no_expert_are_no_reason_to_wait(make, monkeypatch):
    """qwen-1224: the Qwen's 110 rows a layer for the copies of experts a prompt may borrow the rows of. Every output against the dense reference; one expert that does lie there, and its layer waits."""
    r = make(ram_layers=(), arenas={l: [None] * 110 for l in range(kit.L)})
    r.forward(12), r.forward(3), r.forward(40)
    assert r.waits == [] and r.host.cold_stream.calls == []
    monkeypatch.setenv("FLLIPER_FORMHP_PF_RAM_ASK", "2")                      # .. as it was
    r.forward(12)
    r.close()
    assert r.waits == list(range(kit.L))
    monkeypatch.delenv("FLLIPER_FORMHP_PF_RAM_ASK")
    r = make(ram_layers=(1,), arenas={l: [None] * 110 for l in range(kit.L)})
    r.forward(12)
    r.close()
    assert r.waits == [1] and [c[0] for c in r.host.cold_stream.calls] == [1]


@pytest.mark.parametrize("what", ["the table alone names it", "the table does not say"])
def test_one_that_names_an_expert_or_cannot_say_is_enough_to_wait(make, what):
    r = make(ram_layers=(0,) if "table alone" in what else (), arenas={})
    if "table does not say" in what:
        r.host.tier_map = types.SimpleNamespace(num_experts=kit.E)
    assert r.host._host_ram_share(0) is True
    r2 = make(ram_layers=(), arenas={})
    assert r2.host._host_ram_share(0) is False


def test_the_look_ahead_estimates_for_a_layer_with_experts_in_host_ram_and_ends_every_round(make):
    """What it estimates at layer l is layer l + 1's: it runs at the layer before one with experts in host RAM and at that layer (the comparison), nowhere else --
    and its round is closed at every pass's end, also when the last layers have none."""
    seen = []

    class Ahead:
        last_py_us, stride = 0.0, 1

        def begin_window(self, layer, *a, **k):
            seen.append(layer)
            return False

        def end_window(self, *a):
            raise AssertionError("nothing was begun")

        def release(self):
            seen.append("release")

        def take_round(self, *a, **k):
            seen.append("round")
            return ""

    for ram_layers, want in (((), []), ((2,), [1, 2]), ((0,), [0])):
        r = make(ram_layers=ram_layers)
        r.host.copy_ahead = Ahead()
        seen.clear()
        r.forward(12)
        r.close()
        assert seen == want + ["release", "round"], (ram_layers, seen)


def test_the_switch_lets_every_window_wait_as_before(make, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_RAM_ASK", "0")
    r = make(ram_layers=())
    r.forward(12)
    r.close()
    assert r.waits == list(range(kit.L)) and [c[0] for c in r.host.cold_stream.calls] == list(range(kit.L))


def test_the_running_server_can_turn_each_of_them():
    from flliper.srt import formhp_pf2b_switches as S

    assert {"FLLIPER_FORMHP_PF_RAM_ASK", "FLLIPER_FORMHP_PF_SMALL_EVERY", "FLLIPER_FORMHP_ALLOC_STAMP", "FLLIPER_ML5_GDP_CUT_ONCE"} <= set(S.NAMES)


def test_a_lookup_the_card_sent_where_no_expert_is_is_named(make, caplog):
    r = make(ram_layers=(2,))
    r.forward(12)
    r.host._host_ram_share = lambda layer: False
    with pytest.raises(AssertionError):
        r.forward(12)
    r.host._cursor.broken = None
    rows = [(2, torch.tensor(2), torch.tensor(0), None, None, 0.0)]
    r.host._prefill_deferred = rows
    r.host.observe = None
    r.host._flush_prefill_round(7)
    assert any("NO-ARENA round=7 layer=2: 2 expert(s) routed to host RAM" in m.getMessage() for m in caplog.records)


def test_the_window_asks_and_the_split_itself_is_as_it_was():
    src = open(fw.__file__, encoding="utf-8").read()
    assert "if (ram and self.cpu_split is not None and T > self.cpu_tier.max_rows and self.cold_stream is not None" in src
    assert src.count("self._host_ram_share(") == 3              # this layer, the next one (the look-ahead), the round's end


# ------------------------------------------------------------------------------------------------- the watching instruments
def test_short_passes_run_quiet_but_for_every_eighth_and_every_decision_keeps_its_figures(make, monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_SMALL_EVERY", raising=False)
    heat, tier, listened, clock, lines = [], [], [], [], []
    monkeypatch.setattr(fw.FormhpHostRuntime, "_note_pftier", lambda self, rnd, *a: tier.append(rnd))
    monkeypatch.setattr(fw, "_observe_prefill", lambda obs, layer, **k: heat.append((layer, int(k["counts"].sum()))))
    monkeypatch.setattr(PF, "ROUND_LISTENERS", [lambda info: listened.append((info["tokens"], bool(info["seat_ms"])))])
    r = make(ram_layers=())
    r.host.observe = Heat()
    r.host.pfpy.emit, r.host.prefillclock.emit = lines.append, clock.append
    for i in range(10):
        r.forward(12)
        if i % 3 == 0:
            r.forward(3)                                       # decode rounds in between do not count
    r.close()
    assert len(tier) == 2                                      # only watched: the first short pass and the ninth
    assert len(clock) == len(lines) == len(listened) == 10 and set(listened) == {(12, True)}
    assert heat == [(l, 12 * kit.K) for _ in range(10) for l in range(kit.L)]
    if any("run_ms=" in l for l in lines):                     # the thread census: the same two
        assert [i for i, l in enumerate(lines) if "run_ms=-" not in l] in ([0, 8], [])


def test_a_wider_pass_or_the_switch_watches_every_time(make, monkeypatch):
    tier = []
    monkeypatch.setattr(fw.FormhpHostRuntime, "_note_pftier", lambda self, rnd, *a: tier.append(rnd))
    for how in ("wide", "switch"):
        with monkeypatch.context() as m:
            if how == "wide":
                m.setattr(fw, "SMALL_PASS_ROWS", 8)
            else:
                m.setenv("FLLIPER_FORMHP_PF_SMALL_EVERY", "1")
            r = make(ram_layers=())
            r.host.observe = Heat()
            monkeypatch.setattr(fw, "_observe_prefill", lambda *a, **k: None)
            tier.clear()
            for _ in range(3):
                r.forward(12)
            r.close()
        assert len(tier) == 3, how


def test_the_thread_census_is_left_out_and_the_switch_interval_is_judged_all_the_same():
    from flliper.srt.formhp_gilclock import PrefillSwitch, RoundGil

    reads, judged = [], []
    sw = PrefillSwitch(engage_ms=1e9, interval_s=1e-4)
    real = sw.leave
    sw.leave = lambda ms, judge=True: (judged.append(judge), real(ms, judge))[1]
    g = RoundGil(switch=sw, read=lambda path: (reads.append(path), (1e6, 0.0))[1], threads=lambda: [("a", 1), ("b", 2)])
    g.begin(census=False)
    assert "run_ms=- rq_ms=- sleep_ms=- thr=-" in g.end(5.0) and reads == [] and judged == [True]
    g.begin()
    g.end(5.0)
    assert len(reads) == 4 and judged == [True, True]
