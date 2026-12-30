"""A probe names its side in its OWN cache salt (formhp_pdv100_adopt.forced_side), and an adopted prefix is filed under the
request's namespace.

 Before (29e490000e) the probes published a 10 ms price for the
whole group: a foreign 398-token and a foreign 4298-token request went to the V100s with them (first tokens after 6.5 and 8.0 s), and the cache of
the operation was flushed twice.

Mutants: the price published for everyone (the old way) takes the foreign request along; the adopt without the salt files the rows where the
request does not find them -- and where another one does."""

from __future__ import annotations

import json
import os
import sys
import time

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_formhp_pdv100_adopt_1221 import FakeBatch, Pools, _fx, _req, _sched, _views, group  # noqa: E402,F401  (the fixture)
from test_formhp_pdv100_f2gate_1221 import Batch, _f2, _gate, _price  # noqa: E402

from flliper.srt import formhp_pdv100_adopt as AD  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import MatchPrefixParams  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _probe(side, ids, rid, **kw):
    r = _req(ids, rid)
    r.extra_key = f"{AD.PROBE_SALT}{side}-{rid}"
    for k, v in kw.items():
        setattr(r, k, v)
    return r


def _idle(fx):
    return _sched(fx, decoding=False)


def test_the_salt_names_the_side_and_nothing_else_does():
    assert [AD.forced_side(_probe(s, [1, 2], "x")) for s in "PDFR"] == ["P", "D", "F", "R"]
    for ek in (None, "", "tenant-a", "pdv100-probe-", "pdv100-probe-P", "pdv100-probe-X-1", ["pdv100-probe-P-1"]):
        r = _req([1, 2], "y")
        r.extra_key = ek
        assert AD.forced_side(r) is None, ek


def test_a_probe_goes_to_p_with_d_idle_and_a_foreign_request_beside_it_does_not(group, monkeypatch):
    said = []
    _gate(monkeypatch, said)
    _price(group, [[64, 6.5], [512, 6.5]])                                     # the group's REAL price: nobody rewrites it
    m, fx = _fx(True)
    s = _idle(fx)
    assert not AD.maybe_divert(s, _req(range(5000, 5200), "f0"))               # D idle: a foreign request stays on D
    assert AD.maybe_divert(s, _probe("P", range(6000, 6200), "a"))
    assert "a" in AD._PARKED and "no price compared -> P" in _f2(said), said[-2:]
    s.running_batch = Batch(2)                                                 # D decodes: the foreign request is compared by the real price
    assert not AD.maybe_divert(s, _req(range(7000, 7200), "f1"))
    assert "rid=f1" in _f2(said) and "t_p=7.10 s (stage 1 + 0.6 fixed)" in _f2(said) and _f2(said).endswith("-> D")
    # MUTANT: the old way -- the price published for everyone, the foreign request goes along
    _price(group, [[1, 0.01], [262144, 0.01]])
    monkeypatch.setattr(AD, "_PPRICE", {"mtime": None, "grid": None})
    monkeypatch.setattr(AD, "D_PRICE", lambda n, d: n / 100.0)
    assert AD.maybe_divert(s, _req(range(8000, 8200), "f2")) and "f2" in AD._PARKED


def test_a_d_probe_is_never_the_groups(group, monkeypatch):
    said = []
    _gate(monkeypatch, said)
    monkeypatch.setattr(AD, "D_PRICE", lambda n, d: n / 100.0)
    _price(group, [[1, 0.01], [262144, 0.01]])                                 # P far the cheaper one
    m, fx = _fx(True)
    s = _sched(fx)
    s.running_batch = Batch(8)
    assert not AD.maybe_divert(s, _probe("D", range(5000, 5200), "b"))
    s.waiting_queue = [_probe("D", range(5000, 5200), "b2")]
    assert AD.redivert_waiting(s) == 0 and len(s.waiting_queue) == 1
    assert AD.maybe_divert(s, _req(range(6000, 6200), "f"))                    # the same place and time without the salt: P


def test_a_probes_job_is_not_taken_back_nor_handed_over_while_d_is_free(group, monkeypatch):
    m, fx = _fx(True)
    s = _sched(fx)
    assert AD.maybe_divert(s, _req(range(5000, 5100), "f")) and AD.maybe_divert(s, _probe("P", range(6000, 6100), "a"))
    s.running_batch = FakeBatch(0)
    assert AD.take_back_unclaimed(s) == 1                                      # the foreign job comes home, the probe's stays
    assert list(AD._PARKED) == ["a"] and [r.rid for r in s.waiting_queue] == ["f"]
    os.makedirs(os.path.join(group, "running"), exist_ok=True)
    with open(os.path.join(group, "running", os.path.basename(AD._PARKED["a"].job)), "w") as f:
        json.dump({"chunk": 50, "plan_s": 900.0, "t_claim": time.time() - 1.0}, f)
    monkeypatch.setattr(AD, "_F1_SEEN", {})
    monkeypatch.setattr(AD, "D_PRICE", lambda n, d: 0.001)
    assert AD.f1_check(s) == 0 and not os.path.exists(AD.stop_path(group, "a"))
    AD._PARKED["a"].req.extra_key = None                                       # MUTANT: the same job without its salt is handed to D
    assert AD.f1_check(s) == 1 and os.path.exists(AD.stop_path(group, "a"))


def test_a_hold_for_everyone_and_a_hold_that_lets_probes_through(group, monkeypatch):
    """After both V100s fell off the bus the group's first runs are one's own prompts; a user's prompt must not meet them."""
    monkeypatch.setattr(AD, "F2_GATE", False)                                  # every eligible prompt goes to the group unless held
    m, fx = _fx(True)
    s = _sched(fx)
    hold = AD.hold_path(group)
    open(hold, "w").close()                                                    # the plain hold, as before: nobody passes
    assert AD.held(group) and AD.held(group, "P")
    assert not AD.maybe_divert(s, _req(range(5000, 5100), "u0")) and not AD.maybe_divert(s, _probe("P", range(6000, 6100), "a0"))
    with open(hold, "w") as f:
        f.write("probes\n")
    assert AD.held(group) and AD.held(group, "D") and not AD.held(group, "P")
    assert not AD.maybe_divert(s, _req(range(5000, 5100), "u1")) and AD.maybe_divert(s, _probe("P", range(6000, 6100), "a1"))
    s.waiting_queue = [_req(range(7000, 7100), "u2"), _probe("F", range(8000, 8100), "a2")]
    assert AD.redivert_waiting(s) == 1 and [r.rid for r in s.waiting_queue] == ["u2"] and set(AD._PARKED) == {"a1", "a2"}
    os.unlink(hold)
    assert not AD.held(group) and AD.maybe_divert(s, _req(range(9000, 9100), "u3"))   # no hold: the ordinary way again


def test_a_probe_the_group_gave_back_is_ds(group):
    m, fx = _fx(True)
    s = _idle(fx)
    r = _probe("P", range(6000, 6100), "a")
    assert AD.maybe_divert(s, r)
    AD._fallback(s, "a", AD._PARKED["a"], "a stage failed", free_rows=False, unstarted=True)
    assert s.waiting_queue == [r] and AD.forced_side(r) is None
    assert AD.redivert_waiting(s) == 0 and s.waiting_queue == [r], "sent round in circles"


# ------------------------------------------------------------------------------------------------------------- the namespace of the adopt
def _hit(fx, ids, extra_key):
    r = fx.cache.match_prefix(MatchPrefixParams(key=RadixKey(token_ids=__import__("array").array("q", ids), extra_key=extra_key,
                                                             is_bigram=bool(getattr(fx.cache, "is_eagle", False)))))
    return len(r.device_indices)


def _adopted(extra_key, hand_on=True):
    m, fx = _fx(True)
    pools = Pools(fx)
    ids = list(range(700, 741))
    n = len(ids)
    rows = fx.allocator.alloc(n).to(torch.int64)
    kw = dict(extra_key=extra_key) if hand_on else {}
    AD.import_state(pools.targets, _views(n - 1), rows, n - 1, ids, True, **kw)
    return fx, ids, n


@pytest.mark.parametrize("extra_key", ["tenant-a", AD.PROBE_SALT + "P-1"])
def test_a_salted_requests_rows_are_filed_under_its_salt(extra_key):
    fx, ids, n = _adopted(extra_key)
    assert _hit(fx, ids, extra_key) == n - 1                                   # the request finds what the group computed for it
    assert _hit(fx, ids, None) == 0 and _hit(fx, ids, "tenant-b") == 0         # nobody else does


def test_mutant_the_adopt_without_the_salt_serves_the_wrong_namespace():
    fx, ids, n = _adopted("tenant-a", hand_on=False)
    assert _hit(fx, ids, "tenant-a") == 0 and _hit(fx, ids, None) == n - 1     # not found by its owner, open to everyone


def test_poll_hands_the_requests_salt_to_the_import(group, monkeypatch):
    from flliper.srt import formhp_pdv100_handoff as HO

    m, fx = _fx(True)
    s = _idle(fx)
    seen = {}
    pools = Pools(fx)
    monkeypatch.setattr(AD.Targets, "of_scheduler", classmethod(lambda cls, sched: pools.targets))
    real = AD.import_state
    monkeypatch.setattr(AD, "import_state", lambda *a, **kw: (seen.update(kw), real(*a, **kw))[1])
    r = _probe("P", range(500, 521), "a")
    assert AD.maybe_divert(s, r)
    n_kv = AD._PARKED["a"].computed()
    v = _views(n_kv)
    keep = [HO.write_package(AD.package_path(group, "a", "s1"), {"index.3": v["index.3"]}, {"rid": "a"}),      # the writer keeps the block until
            HO.write_package(AD.package_path(group, "a", "s2"), {k: t for k, t in v.items() if k != "index.3"}, {"rid": "a"})]   # it is taken
    assert AD.poll(s) == 1 and s.waiting_queue == [r], "not adopted"
    assert seen["extra_key"] == r.extra_key and _hit(fx, list(range(500, 521)), r.extra_key) == n_kv
    assert _hit(fx, list(range(500, 521)), None) == 0
    del keep


def test_r_leaves_the_fresh_prompt_to_d_and_f_only_takes_the_fresh_one(group, monkeypatch):
    m, fx = _fx(True)
    s = _idle(fx)
    monkeypatch.setattr(AD, "_eligible", lambda sched, req: (None, None))      # a fresh prompt
    assert not AD.maybe_divert(s, _probe("R", range(5000, 5100), "r1"))
    assert AD.maybe_divert(s, _probe("F", range(5000, 5100), "f1"))
    hit = type("M", (), {"device_indices": torch.arange(300), "last_device_node": None})()
    monkeypatch.setattr(AD, "_eligible", lambda sched, req: (None, hit))       # a cached prefix in front
    assert not AD.maybe_divert(s, _probe("F", range(5000, 5400), "f2"))        # D idle: F2's rule for it, as for any request
