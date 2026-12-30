# SPDX-License-Identifier: Apache-2.0
"""v100-1225 (FORMHP-SEEN-THERE): the stamp of a partner's answer says itself whether the answer lay there when the 5090 looked or came while it waited; the clock and the cost table no longer guess it from 2 us.

The kernels are the real bodies in the host simulation (formhp_card_on_host_1223), the clock, the recorder and the wiring the classes the server runs. CPU only."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_barput_1029 as B  # noqa: E402
import test_formhp_graphclock_1026 as tg  # noqa: E402
import test_v100_tail_quick_1224 as Q  # noqa: E402
from flliper.srt import formhp_graphclock as gc  # noqa: E402
from flliper.srt import formhp_tier_cost as tc  # noqa: E402
from flliper.srt import formhp_window_fork as fork  # noqa: E402
from flliper.srt.layers.moe import formhp_graph_ops as ops  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_classcost_lookup_1107 import CARDS, M, X4, X16  # noqa: E402

world, sim = tg.world, Q.sim

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

ENV = "FLLIPER_FORMHP_SEEN_THERE"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv(Q.topo.PEER_CARDS_ENV, Q.T.CARDS)
    monkeypatch.setattr(tc, "LK_STRIDE", 1)      # a line of the test holds one round
    for name in (ENV, Q.SR.ENV, Q.ENV, Q.S.ENV, "FLLIPER_FORMHP_CLASS_COST_STARTS", "FLLIPER_REV", "REV_NF"):
        monkeypatch.delenv(name, raising=False)


# -- the kernels -----------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("how", [0, Q.Q])
@pytest.mark.parametrize("partners, late", [(2, (1,)), (2, (0,)), (2, ()), (4, (2,)), (4, (0, 3)), (4, ()), (4, (0, 1, 2, 3))])
def test_a_stamp_says_whether_the_answer_lay_there(sim, how, partners, late):
    want = [0 if i in late else 1 for i in range(partners)]
    for pause in (0.05, 0.4, 2.0):               # (a busy machine may take the simulated card off its core between the start of the wait and the first look: then the answer has to come later still)
        s = Q.scratch(partners, deadline_ns=30_000_000_000)
        table = torch.zeros((B.LAYERS, gc.SEAT_TRACE_STRIDE), dtype=torch.int64)
        if partners > 2:
            s.xep.seat_trace = table.data_ptr()
        back = [Q.taken_back(s, i) for i in late]

        def partner():
            until = time.monotonic() + 20.0
            while int(s.clock[0][s.layer, gc.WAIT_ENTER]) == 0 and time.monotonic() < until:
                time.sleep(0.001)
            for fn in back:
                time.sleep(pause)
                fn()
        t = threading.Thread(target=partner)
        t.start()
        Q.tail_of(sim, partners, how=how)(s)
        t.join()
        assert Q.word(s, "ABORT") == 0 and Q.was_quick(s) == (how == Q.Q)
        x = s.clock[0][s.layer].tolist()
        seen = table[s.layer, :partners].tolist() if partners > 2 else [x[i] for i in gc.SEAT_SEEN]
        assert all(x[gc.WAIT_ENTER] <= v <= x[gc.WAIT_OK] + 1 for v in seen)
        assert x[gc.SEAT_SEEN[1]] == max(seen[1:]), "the word for the partners behind the first one keeps the bit of the last of them"
        if [v & 1 for v in seen] == want:
            break
    assert [v & 1 for v in seen] == want, "1 = it lay there at the first look"
    for i in late:
        assert seen[i] - x[gc.WAIT_ENTER] > 0.9e9 * pause * (1 + late.index(i)), "the stamp of one that came later is its arrival"


def test_a_partner_not_asked_leaves_no_stamp_and_the_library_says_how_it_stamps(sim):
    s = Q.scratch(4, want=(1, 0, 1, 0))
    table = torch.zeros((B.LAYERS, gc.SEAT_TRACE_STRIDE), dtype=torch.int64)
    s.xep.seat_trace = table.data_ptr()
    Q.tail_of(sim, 4)(s)
    assert [bool(v) for v in table[s.layer, :4].tolist()] == [True, False, True, False]
    assert sim.formhp_xchg_seen_there() == 1

    class Bare:
        pass

    b = object.__new__(ops.CudaGraphBackend)
    b.lib = sim
    assert b.seat_there() is True
    b.lib = Bare()
    assert b.seat_there() is False, "an older library: only the time can tell"


FAULTS = {
    "the quick tail says it of every answer": ("seen = formhp_xchg_seen(formhp_now_ns(), there);", "seen = formhp_xchg_seen(formhp_now_ns(), true);"),
    "the quick tail says it of none": ("seen = formhp_xchg_seen(formhp_now_ns(), there);", "seen = formhp_now_ns() & ~1ull;"),
    "the tail before says it of none": ("    *there = ok;\n    if (!ok) {", "    *there = false;\n    if (!ok) {"),
    "a spin that ends counts as there": ("            if (formhp_flag_reached(flag, use, &v)) {\n                ok = true;\n                break;", "            if (formhp_flag_reached(flag, use, &v)) {\n                ok = *there = true;\n                break;"),
}


@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_planted_faults_in_the_kernels_show(tmp_path, fault):
    text, (a, b) = open(Q.KERNELS).read(), FAULTS[fault]
    assert text.count(a) == 1, fault
    lib = Q.T._build(str(tmp_path), src=text.replace(a, b))
    how = Q.Q if "quick" in fault else 0
    with pytest.raises(AssertionError, match="lay there at the first look"):
        test_a_stamp_says_whether_the_answer_lay_there(lib, how, 4, (2,))


# -- the clock -------------------------------------------------------------------------------------------------------------------------------------------------------------
def _traces(L, there, look_us=4.0, wait_us=70.0, late_us=30.0):
    """One sampled round's tables: seat s's answer lay there (True) or came ``late_us`` behind the start of the wait; an answer that lay there is stamped ``look_us`` behind it."""
    us = 1000
    X, S = [], []
    for l in range(L):
        t0 = 1_000_000 + l * 400 * us
        wait = t0 + int(wait_us * us)
        seen = [((wait + int((look_us if h else late_us) * us)) & ~1) | int(h) for h in there]
        x = [0] * gc.TRACE_STRIDE
        x[gc.STORE_ENTER], x[gc.REQ_STORED], x[gc.WAIT_ENTER], x[gc.WAIT_OK], x[gc.COPY_END] = t0, t0 + 10 * us, wait, max(seen) + 2, max(seen) + 2 * us
        x[gc.SEAT_SEEN[0]], x[gc.SEAT_SEEN[1]], x[gc.SEATS_STAMPED] = seen[0], max(seen[1:]), 1
        X.append(x)
        S.append(seen + [0] * (gc.SEAT_TRACE_STRIDE - len(seen)))
    return X, S


def test_the_legs_follow_the_stamps_word_however_late_the_first_look_is():
    for look in (0.5, 4.0, 25.0):
        X, S = _traces(3, (True, False, True, True), look_us=look)
        legs = gc.seat_legs_from_trace(X, S, 3, 4, there=True)
        assert legs["seat_there"] == [[True, False, True, True]] * 3 and legs["seat_c"] == [None] * 3
        assert len(gc.legs_from_trace(X, 3, there=True)["rtt_waited"]) == 3, "the last one came while the card waited"
        X, S = _traces(3, (True, True, True, True), look_us=look)
        got = gc.legs_from_trace(X, 3, there=True)
        assert got["rtt_waited"] == [] and len(got["rtt_stamped"]) == 3
        assert fork.waited_legs(X, 3, gc.SEAT_SEEN, gc.SEATS_STAMPED, (gc.REQ_STORED, gc.WAIT_ENTER, gc.WAIT_OK), gc.WAITED_NS, True) == []
    X, S = _traces(3, (True, True, True, True), look_us=4.0)
    assert len(gc.legs_from_trace(X, 3)["rtt_waited"]) == 3, "by the 2 us every one of them was waited for"
    assert len(fork.waited_legs(X, 3, gc.SEAT_SEEN, gc.SEATS_STAMPED, (gc.REQ_STORED, gc.WAIT_ENTER, gc.WAIT_OK), gc.WAITED_NS)) == 3
    X, S = _traces(3, (True, False, True, True))
    assert [(l, seat) for l, seat, _ns in fork.waited_legs(X, 3, gc.SEAT_SEEN, gc.SEATS_STAMPED, (gc.REQ_STORED, gc.WAIT_ENTER, gc.WAIT_OK), gc.WAITED_NS, True)] == [(0, 1), (1, 1), (2, 1)]
    assert "seat_there" not in gc.seat_legs_from_trace(X, S, 3, 4)


def _sample(monkeypatch, there, stamps_say=True, quick=False, turns=None):
    """(the legs one replay hands on, the clock's line) of the real clock."""
    monkeypatch.delenv("FLLIPER_FORMHP_SEAT_TRACE", raising=False)
    L, said = 3, []
    c = gc.FormhpGraphClock(L, "cpu", every=1, per_line=1, seats=4, emit=said.append)
    c.seat_there, c.tail_quick_fn, c.peer_turns = stamps_say, lambda: quick, turns
    X, S = _traces(L, there)
    for l in range(L):
        c.xchg_trace[l].copy_(torch.tensor(X[l]))
        d = [0] * gc.TRACE_STRIDE
        end = X[l][gc.COPY_END]
        d[gc.STORE_ENTER], d[gc.REQ_STORED], d[gc.WAIT_ENTER], d[gc.WAIT_OK], d[gc.COPY_END] = X[l][gc.REQ_STORED] + 1000, X[l][gc.REQ_STORED] + 2000, end, end, end
        c.door_trace[l].copy_(torch.tensor(d))
        c.seat_trace[l].copy_(torch.tensor(S[l]))
    got, real = [], gc.seat_legs_from_trace
    monkeypatch.setattr(gc, "seat_legs_from_trace", lambda *a, **kw: got.append(real(*a, **kw)) or got[-1])
    c.before_replay()
    c.after_replay()
    monkeypatch.setattr(gc, "seat_legs_from_trace", real)
    return got[0], next(x for x in said if "FORMHP-GRAPHCLOCK rank=" in x)


def test_the_clock_asks_the_stamps_when_the_library_writes_them(monkeypatch):
    there = (True, True, True, True)
    for quick in (False, True):
        legs, line = _sample(monkeypatch, there, quick=quick)
        assert legs["seat_there"] == [list(there)] * 3 and "rtt_waited_n=0 rtt_stamped_n=3" in line and "rtt_waited_by=look" in line
    legs, line = _sample(monkeypatch, there, stamps_say=False)
    assert "seat_there" not in legs and "rtt_waited_n=3 rtt_stamped_n=3" in line and "rtt_waited_by=time" in line, "an older library"
    monkeypatch.setenv(ENV, "0")
    legs, line = _sample(monkeypatch, there)
    assert "seat_there" not in legs and "rtt_waited_n=3 rtt_stamped_n=3" in line and "rtt_waited_by=time" in line, "switched off"


def test_a_model_whose_mixer_runs_beside_the_experts_hears_the_stamps_word_too(monkeypatch):
    """Its line share is made of the partners it waited for (formhp_window_fork): with every answer there, of none."""
    got, real = [], fork.waited_legs
    monkeypatch.setattr(fork, "waited_legs", lambda *a, **kw: got.append(real(*a, **kw)) or got[-1])
    for say, n in ((True, 0), (False, 3)):
        _sample(monkeypatch, (True, True, True, True), stamps_say=say, turns=types.SimpleNamespace())
        assert len(got.pop()) == n and not got, say


def _skew(samples, seats=4, look=True, split=-1):
    """The skew's line over ``samples`` = one list of ``there`` per layer and sample, out of the clock's own tables; ``split`` = the sample a new window begins with."""
    from flliper.srt.formhp_peerskew import LayerSkew

    said = []
    sk = LayerSkew(len(samples[0]), every_lines=1, emit=said.append)
    for n, layers in enumerate(samples):
        if n == split:
            assert sk.line()
        X, S = [], []
        for l, there in enumerate(layers):
            x, s = _traces(1, there)
            X, S = X + x, S + s
        legs = gc.legs_from_trace(X, len(X), there=look)
        if seats > 2:
            legs.update(gc.seat_legs_from_trace(X, S, len(X), seats, there=look))
        sk.feed([{"legs": legs}], None)
    return sk.line()


def test_the_skew_says_how_often_the_5090_waited_and_counts_no_last_partner_where_it_did_not():
    all_there, third_late = (True, True, True, True), (True, True, False, True)
    line = _skew([[all_there, third_late], [all_there, third_late], [third_late, all_there], [all_there, third_late]])
    assert "waited_share=0.25,0.75 waited_mean=0.50 " in line and "last_share=0.000,0.000,1.000,0.000 last_n=4 " in line
    assert "waited_share=0.00,1.00 waited_mean=0.50 " in _skew([[third_late, third_late], [third_late, third_late], [all_there, third_late]], split=2), "a window counts its own samples"
    never = _skew([[all_there, all_there]])
    assert "waited_share=0.00,0.00 waited_mean=0.00 " in never and "last_share=-,-,-,- last_n=0 " in never, "their stamps are one look of the 5090's: nobody was last"
    old = _skew([[all_there, all_there]], look=False)
    assert "waited" not in old.split(" (per layer")[0] and "last_n=2 " in old


def test_the_skew_of_two_partners_says_it_too():
    line = _skew([[(True, True), (True, False)], [(True, True), (False, True)], [(False, False), (True, True)]], seats=2)
    assert "seat2" not in line and "waited_share=0.33,0.67 waited_mean=0.50 absgap_med_us=" in line
    assert "waited" not in _skew([[(True, True), (True, False)]], seats=2, look=False).split(" (per layer")[0]


def test_the_real_wiring_tells_the_clock_what_the_library_writes(world, monkeypatch):
    class Backend:
        max_rows, says = 4, True

        def __init__(self, exchange, spec, state_ptr, **kw):
            pass

        def seat_there(self):
            return self.says

    monkeypatch.delenv("FLLIPER_FORMHP_PEER_CARDS", raising=False)                                       # (that server has two partners)
    monkeypatch.setattr(ops, "CudaGraphBackend", Backend)
    assert tg.wiring.attach_graph_runtime(world().host, tg._Svc, device="cpu", deadline_ns=7).clock.seat_there is True
    Backend.says = False
    assert tg.wiring.attach_graph_runtime(world().host, tg._Svc, device="cpu", deadline_ns=7).clock.seat_there is False


# -- what the partners are priced by ---------------------------------------------------------------------------------------------------------------------------------------
TRUE = {M: (45.0, 4.0), X16: (45.0, 5.0), X4: (60.0, 5.0)}


def _start(seed, look=True, previous=None, boot="", lines=16, Lyr=6, both=False, rec=None):
    """A start of a server whose own experts are through at 60 to 90 us of a layer, while a partner answers after its fixed part and so much a lookup. An answer that lay there is stamped 3 to 5 us behind the
    start of the wait. ``look`` = the stamps say so."""
    rec = rec or tc.TierCostRecorder("k", layers=Lyr, top_k=1, max_decode_rows=200, every=1, previous=previous, path="/nonexistent/tc.json", boot=boot or f"start{seed}", peer_classes=tc.peer_classes_of(CARDS))
    rng = np.random.default_rng(seed)
    hidden = []
    for _ in range(lines):
        legs = {"seat_n_layers": list(range(Lyr)), "seat_n": [], "seat_c": [], **({"seat_there": []} if look else {})}
        for l in range(Lyr):
            row, tier, idx, lk = np.zeros(128), np.full(128, tc_cpu(), np.int64), 0, {}
            for t in (1, 2, 4, 5, 0):
                n = int(rng.integers(2, 12))
                row[idx: idx + n], tier[idx: idx + n] = 1.0, t
                idx, lk[t] = idx + n, n
            rec.on_row(l, row, tier)
            wait = 60.0 + 2.5 * lk[0] + float(rng.normal(0, 4.0))
            first = wait + float(rng.uniform(3.0, 5.0))
            seen, there = [], []
            for t, cls in ((1, M), (2, M), (4, X16), (5, X4)):
                at = TRUE[cls][0] + TRUE[cls][1] * lk[t] + float(rng.normal(0, 4.0))
                there.append(at <= first)
                seen.append(max(at, first))
            hidden += there
            legs["seat_n"].append(seen)
            legs["seat_c"].append(None if look else wait)
            if look:
                legs["seat_there"].append(there)
        rec.on_clock([[1e5] * Lyr], [[500e3] * Lyr], [4e6] * Lyr, seat_legs=[legs])
    return rec, float(np.mean(hidden))


def tc_cpu():
    from flliper.srt.formhp_placement import TIER_CPU

    return TIER_CPU


def _stored(rec):
    return json.loads(json.dumps(rec.entry()))


def test_with_the_stamps_word_the_cost_a_lookup_is_the_cards_own():
    by_look, by_time = {c: [] for c in TRUE}, {c: [] for c in TRUE}
    for seed in range(6):
        rec, hidden = _start(seed)
        assert 0.4 < hidden < 0.9, "most answers lie there, as on the card"
        old, _ = _start(seed, look=False)
        for c in TRUE:
            by_look[c].append(rec._lk_cache[c]["per_lookup_us"])
            by_time[c].append(old._lk_cache[c]["per_lookup_us"])
            assert old._lk_cache[c]["cens_share"] < 0.02 < rec._lk_cache[c]["cens_share"], "by the 2 us hardly any of them is a bound"
    for c, (_a, b) in TRUE.items():
        assert abs(np.mean(by_look[c]) - b) < 0.2 * b, (c, by_look[c])
        assert np.mean(by_time[c]) < (0.9 if c == X4 else 0.6) * b, ("the 5090's own time knows nothing of the partner's lookups; the slowest one's answers lie there least often", c, by_time[c])


def test_a_partner_whose_answers_nearly_always_lie_there_is_known_from_above_only(monkeypatch):
    monkeypatch.setitem(TRUE, M, (30.0, 2.0))    # through long before the 5090 is: 34 to 52 us
    rec, _ = _start(3)
    f = rec._lk_cache[M]
    assert f["state"] == "upper" and f["per_lookup_us"] > 2.0, "a bound, no price made of the 5090's own time"
    old, _ = _start(3, look=False)
    assert old._lk_cache[M]["state"] == "fit" and old._lk_cache[M]["fixed_us"] > 60.0, "which is what it was"


def test_the_fits_of_the_two_judgements_are_not_averaged_and_the_store_names_the_new_one():
    old = _stored(_start(1, look=False)[0])
    assert "judged" not in old["lookup_classes"][X16] and "judged" not in old["lookup_seen"][X16][0]
    rec, _ = _start(2, previous=old)
    e = _stored(rec)
    assert "starts" not in e["lookup_classes"][X16] and e["lookup_classes"][X16]["judged"] == "look", "the only one of its kind: its own fit"
    assert [(f["boot"], f.get("judged", "")) for f in e["lookup_seen"][X16]] == [("start1", ""), ("start2", "look")]
    third = _stored(_start(3, previous=e)[0])
    assert third["lookup_classes"][X16]["starts"] == 2 and len(third["lookup_seen"][X16]) == 3
    back = _stored(_start(4, look=False, previous=third)[0])
    assert back["lookup_classes"][X16]["starts"] == 2 and "judged" not in back["lookup_classes"][X16], "and the way back finds its own"


def test_a_switch_turned_in_the_run_leaves_no_window_with_points_of_both():
    rec, _ = _start(1, look=False, lines=10)
    assert rec.lk[X16].lines == 10
    _start(2, rec=rec, lines=9)
    assert rec.lk[X16].lines == 9 and rec._lk_cache[X16]["judged"] == "look"
    y, c = (np.concatenate([k[i] for k in rec.lk[X16].chunks]) for i in (2, 3))
    assert np.array_equal(np.isfinite(c), c == y), "an answer that lay there is its own bound, one that was waited for has none"


def test_the_plan_goes_on_with_the_old_prices_until_the_new_ones_are_measured():
    old = _stored(_start(1, look=False)[0])
    e = _stored(_start(2, previous=old, lines=3)[0])
    assert e["lookup_classes"][X16]["status"] == "kept" and e["lookup_classes"][X16]["per_lookup_us"] == old["lookup_classes"][X16]["per_lookup_us"]


def test_the_switch_is_on_and_live():
    from flliper.srt import environ
    from flliper.srt.formhp_pf2b_switches import NAMES

    assert gc.seen_there_on() and environ.envs.FLLIPER_FORMHP_SEEN_THERE.default is True and ENV in NAMES


if __name__ == "__main__":
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", __file__]))
