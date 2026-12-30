"""(SCHEDULER_RULES R2 as the spirit, F1's principle): F2 diverts a prompt only when P is
the faster place by measured times -- t_P(u) < t_D_wait + t_D(u) + n_decoding x t_D(u) -- and names the three times in one line.

Pinned: a real agent's rest (1.5k on a cached prefix, two seats decoding) stays on D; a 58k prompt goes to P when enough seats decode and
stays on D with one; a long D queue (a chunked prefill's rest) sends a small rest to P; no published price -> the start value; stage 1
publishes its planner's grid scaled by the measured ratio of finished jobs. Mutant (P's price ignored): the small rest is diverted -- caught."""

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_formhp_pdv100_adopt_1221 import FakeBatch, _fx, _req, _sched, group  # noqa: E402,F401  (the fixture)

from flliper.srt import formhp_pdv100_adopt as AD  # noqa: E402
from flliper.srt import formhp_pdv100_proc as PR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

D_RATE = 8439.0                                            # D prefills ~8439 tok/s


def _price(root, grid):
    with open(os.path.join(root, AD.P_PRICE_NAME), "w") as f:
        json.dump({"grid": grid}, f)


def _f2(said):
    return [x for x in said if x.startswith(AD.F2_MARK)][-1]


def _gate(monkeypatch, said):
    monkeypatch.setattr(AD, "F2_GATE", True)
    monkeypatch.setattr(AD, "D_PRICE", lambda n, d: n / D_RATE)
    monkeypatch.setattr(AD, "_PPRICE", {"mtime": None, "grid": None})
    monkeypatch.setattr(AD, "_F2_SAID", {})
    monkeypatch.setattr(AD, "_say", lambda t: said.append(t))


class Batch:
    def __init__(self, n):
        self.reqs = [object()] * n

    def is_empty(self):
        return not self.reqs


def _s(fx, n_dec, chunked=None):
    s = _sched(fx)
    s.running_batch = Batch(n_dec)
    s.chunked_req = chunked
    return s


def test_a_small_agent_rest_stays_on_d(group, monkeypatch):
    said = []
    _gate(monkeypatch, said)
    _price(group, [[1024, 3.4], [2048, 3.6]])                                  # the passes: 773-1546 rows 2.9-3.6 s
    m, fx = _fx(True)
    assert not AD.maybe_divert(_s(fx, 2), _req(range(5000, 6500), "rest"))    # 1500 positions, two seats decode
    ln = _f2(said)
    assert ln.startswith(f"{AD.F2_MARK} rid=rest u=1498") and ln.endswith("-> D"), ln
    assert "t_p=4.09 s (stage 1 + 0.6 fixed)" in ln and "n_dec=2" in ln and "t_d=0.18" in ln, ln
    assert "rest" not in AD._PARKED and AD._STATS["f2_to_d"] >= 1


def test_a_big_prompt_goes_to_p_when_enough_seats_decode(group, monkeypatch):
    # the fixture's pool is small: a "big" prompt by its D time -- D at 100 tok/s makes 300 positions 3 s, P's plan 6.5 s (+ 0.6 fixed)
    said = []
    _gate(monkeypatch, said)
    monkeypatch.setattr(AD, "D_PRICE", lambda n, d: n / 100.0)
    _price(group, [[64, 6.5], [512, 6.5]])
    m, fx = _fx(True)
    assert AD.maybe_divert(_s(fx, 3), _req(range(10000, 10300), "big3"))     # 2.98 + 3 x 2.98 = 11.9 s > 7.1 s -> P
    assert _f2(said).endswith("-> P") and "big3" in AD._PARKED
    assert not AD.maybe_divert(_s(fx, 1), _req(range(20000, 20300), "big1"))  # one seat: 5.96 s < 7.1 s -> D
    assert _f2(said).endswith("-> D")


def test_a_long_d_queue_sends_a_small_rest_to_p(group, monkeypatch):
    said = []
    _gate(monkeypatch, said)
    monkeypatch.setattr(AD, "D_PRICE", lambda n, d: n / 100.0)
    _price(group, [[64, 6.5], [512, 6.5]])
    m, fx = _fx(True)
    long = SimpleNamespace(rid="long", origin_input_ids=list(range(2000)), prefix_indices=None)
    assert not AD.maybe_divert(_s(fx, 1), _req(range(7000, 7200), "q0"))            # no queue: 1.98 + 1.98 < 7.1 -> D
    assert AD.maybe_divert(_s(fx, 1, chunked=long), _req(range(7300, 7500), "q"))   # D's chunked rest of 2000 ahead: 20 s wait -> P
    assert _f2(said).endswith("-> P") and "t_d_wait=20.00" in _f2(said), _f2(said)


def test_without_a_published_price_the_start_value(group, monkeypatch):
    said = []
    _gate(monkeypatch, said)
    m, fx = _fx(True)
    assert not AD.maybe_divert(_s(fx, 2), _req(range(5000, 6500), "rest"))
    assert "(start value + 0.6 fixed)" in _f2(said) and _f2(said).endswith("-> D")


def test_mutant_p_price_ignored_diverts_the_small_rest(group, monkeypatch):
    said = []
    _gate(monkeypatch, said)
    monkeypatch.setattr(AD, "D_PRICE", lambda n, d: n / 100.0)
    _price(group, [[64, 6.5], [512, 6.5]])
    m, fx = _fx(True)
    assert not AD.maybe_divert(_s(fx, 2), _req(range(5000, 5200), "rest"))  # 1.98 + 2 x 1.98 = 5.9 s < 7.1 s: D
    monkeypatch.setattr(AD, "p_price", lambda root, u: (0.0, "mutant"))
    monkeypatch.setattr(AD, "F2_FIXED_S", 0.0)
    assert AD.maybe_divert(_s(fx, 2), _req(range(6000, 6200), "rest2"))     # the comparison without P's price: diverted


class _Planner:
    def __init__(self):
        self.last_s = None

    def plan(self, n, prefix=0):
        if n > 70000:
            raise RuntimeError("no split holds it")
        return 35, n, 1, 3.8 + n / 2500.0


def test_stage1_publishes_its_planner_scaled_by_measured_jobs(tmp_path):
    root = str(tmp_path / "g")
    os.makedirs(root)
    st = SimpleNamespace(routed_rows=2048)
    pr = PR.Proc(root, "s1", st, lambda *a: None, 8, log=lambda s: None)
    pr.chunk_for = _Planner()
    pr.publish_price()
    with open(os.path.join(root, "p_price.json")) as f:
        body = json.load(f)
    assert [u for u, _ in body["grid"]] == [64, 256, 1024, 2048, 4096, 8192, 16384, 32768, 65536]   # 131072: no plan, the grid ends
    assert body["grid"][2] == [1024, round(3.8 + 1024 / 2500.0, 3)]
    pr._plan_s["a"] = 4.0
    pr.note_job_time("a", 1500, 3.0)                                        # a routed-only job: 0.75 of its plan
    pr._plan_s["b"] = 10.0
    pr.note_job_time("b", 30000, 12.0)                                      # a whole-stream job: 1.2
    with open(os.path.join(root, "p_price.json")) as f:
        body = json.load(f)
    g = dict((u, s) for u, s in body["grid"])
    assert body["corr"] == {"routed": 0.75, "full": 1.2}
    assert g[1024] == round((3.8 + 1024 / 2500.0) * 0.75, 3) and g[8192] == round((3.8 + 8192 / 2500.0) * 1.2, 3)
    pr._plan_s["c"] = 4.0
    pr.note_job_time("c", 1000, 4.0)                                        # EMA 0.3: 0.75 -> 0.825
    assert pr._corr["routed"] == 0.825
