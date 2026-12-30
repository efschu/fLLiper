# SPDX-License-Identifier: Apache-2.0
"""Reviewer repros for the v5 stack (nanfix v5 + nanpurge v2 + absorbqueued v2), Nachtrag v5.
CPU only, plain pytest (never -n).

h1 (MUSS, red on v5): the s1 change ("absorb only when ALL rids are purged / queued") turns the propagation hit of a purged request
   that shares its NEXT, already launched pass with a request D outside the incident into a new incident -- the layer holds no corrupt
   expert (the NaN comes from the purged request's own GDN / KV state), confirmed=0, HALT. That is the 230bu class this stack removes.
s2a / s3a: the soft lock and the suspect state expire (no healthy slot / request is held past its TTL).
"""

from __future__ import annotations

import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_nan_purge as P  # noqa: E402
from flliper.srt.layers.moe import formhp_nan_response as NR  # noqa: E402

R = "f2e8044d0960404f"   # the poisoned request (purged)
D = "d00d0000fresh000"   # a request admitted into R's next pass, not in the incident


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_NAN_PURGE", raising=False)
    NR._reset_for_tests()
    P._reset_for_tests()
    yield
    NR._reset_for_tests()
    P._reset_for_tests()


def test_rv5_h1_the_purged_requests_next_shared_pass_does_not_halt(monkeypatch):
    halted = []
    monkeypatch.setattr(NR, "_halt", lambda why: halted.append(why))
    drv = SimpleNamespace()
    NR.arm(drv)
    P._ST["purged"][R] = 100.0                    # incident 1 RESOLVED, R's purge applied; its abort lands at the next round
    # the pass launched before the abort landed: R (poisoned GDN / KV state) + D; the first non-finite tensor is R's MoE INPUT
    NR.note_hit(44, "mlp_in", rids=(R, D), starts=(300480, 0))
    for t in (100.5, 101.0, 103.0, 106.0):
        NR.tick(drv, now=t)
    assert halted == [], f"a propagation hit of a purged request halts the server: {halted[:1]}"
    named = {r for rec in P._ST["records"] for r in rec["rids"]} | set(P._ST["purged"])
    assert D in named or P.is_suspect(D), "D is neither purged nor kept out of the cache"


def test_rv5_s2a_an_expired_soft_lock_frees_the_slot():
    from flliper.srt import formhp_kv_elastic as ke

    ke._reset_fill_gate_for_tests()
    now = time.monotonic()
    ke._FILL_GATE["soft"][(0, 3)] = now + 60.0
    ke._FILL_GATE["soft"][(0, 4)] = now - 0.1
    assert ke.fill_exclusions(0)[1] == frozenset({3})
    assert (0, 4) not in ke._FILL_GATE["soft"] and ke.fill_locked_total() == 0   # outside the cap
    ke._reset_fill_gate_for_tests()


def test_rv5_s3a_a_suspect_expires_after_max_s():
    P.note_suspect([D], now=10.0)
    assert P.is_suspect(D, now=10.0 + P.max_s() - 1)
    assert not P.is_suspect(D, now=10.0 + P.max_s() + 1)
