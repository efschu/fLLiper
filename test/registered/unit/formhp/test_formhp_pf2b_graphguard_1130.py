"""formhp-pf2b-graphguard-1130 (408): no RECORDED prefill graph while a PF2b episode holds weights or rows of the 5090.

Server crash 30.11. (boot Z1E37): episode 4 stood READY, the dense weights of layers 28-47 were physically released, five small
requests waited. Their join reserve cut the rest of the long request to 256 rows -- a recorded bucket -- and the pass replayed the graph
over all 48 layers: a dense product on unmapped addresses (gpucore.894, "Device Unknown Exception" in a cutlass bf16 gemm). The guards of
today's path sit behind ``formhp_pf2b_exec.host_forward``, which only the eager branch calls. ``_pf_eager_reason`` now sends such a pass
the eager way, by name."""
from __future__ import annotations

import ast
import os
import sys
import types

import pytest

from flliper.srt import formhp_pf2b_densefree as DF
from flliper.srt import formhp_pf2b_exec as EX
from flliper.srt import formhp_pf2b_lbswap as LB
from flliper.srt import formhp_pfgraph as PG
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _ns(**kw):
    return types.SimpleNamespace(**kw)


@pytest.fixture
def quiet(monkeypatch):
    """No executor, no rows out, dense weights resident: the state between episodes."""
    monkeypatch.setitem(EX._EX, "ex", None)
    monkeypatch.setattr(LB, "OUT", [])
    monkeypatch.setattr(LB, "RETURNING", [])
    monkeypatch.setattr(DF, "get", lambda: None)


def test_408_between_episodes_the_graph_may_run(quiet, monkeypatch):
    assert PG._pf2b_block() is None
    monkeypatch.setitem(EX._EX, "ex", _ns(run=None, closing=[]))
    monkeypatch.setattr(DF, "get", lambda: _ns(resident=True))
    assert PG._pf2b_block() is None, "an executor without an episode, dense weights on the card"


def test_408_an_open_or_closing_episode_sends_the_pass_the_eager_way(quiet, monkeypatch):
    monkeypatch.setitem(EX._EX, "ex", _ns(run=_ns(episode=4), closing=[]))
    assert PG._pf2b_block() == "pf2b episode 4 open"
    monkeypatch.setitem(EX._EX, "ex", _ns(run=None, closing=[_ns(episode=4)]))
    assert PG._pf2b_block() == "pf2b episode closing"


def test_408_rows_out_or_dense_released_send_the_pass_the_eager_way(quiet, monkeypatch):
    monkeypatch.setattr(LB, "OUT", [object()])
    assert PG._pf2b_block() == "pf2b rows out / returning"
    monkeypatch.setattr(LB, "OUT", [])
    monkeypatch.setattr(LB, "RETURNING", [object()])
    assert PG._pf2b_block() == "pf2b rows out / returning"
    monkeypatch.setattr(LB, "RETURNING", [])
    monkeypatch.setattr(DF, "get", lambda: _ns(resident=False))
    assert PG._pf2b_block() == "pf2b dense weights released", "the state of the crash: the weights of layers 28-47 unmapped"


def test_408_a_state_that_cannot_be_read_is_blocked_too(quiet, monkeypatch):
    def boom():
        raise RuntimeError("x")

    monkeypatch.setattr(DF, "get", boom)
    why = PG._pf2b_block()
    assert why and "not readable (RuntimeError)" in why, "in doubt the eager branch: it has the guards"


def test_408_the_graph_decision_asks_before_it_picks_a_bucket():
    src = open(PG.__file__, encoding="utf-8").read()
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "_pf_eager_reason")
    body = ast.get_source_segment(src, fn)
    assert "_pf2b_block()" in body and body.index("_pf2b_block()") < body.index("_pad_to_bucket"), "asked for every pass that would be a graph candidate"
    assert body.index('"tokens>bucket"') < body.index("_pf2b_block()"), "the reasons of before keep their names and their order"
    # the guards this pass must reach are where the eager branch goes
    ex = open(EX.__file__, encoding="utf-8").read()
    assert "_lb_guard(\"a pass of today's path\")" in ex and "self._dense_guard()" in ex


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
