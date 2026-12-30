"""nemochonk-1222: the server WITHOUT a V100 group: no FLLIPER_PDV100_GROUP in its environment.

Nothing is offered to a group, nothing waits for one, nothing is written by the clock -- and what the module holds of the SERVER's own (its measured prefill
price, the K/V host copy's form) goes on. The scheduler's four calls are read from its source: each stands behind ``on()`` or answers from an empty table."""

from __future__ import annotations

import ast
import os

import pytest

from flliper.srt import formhp_pdv100_adopt as AD
from flliper.srt import formhp_pdv100_kvshm as KS
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _no_group(monkeypatch):
    monkeypatch.delenv("FLLIPER_PDV100_GROUP", raising=False)
    monkeypatch.delenv("FLLIPER_PDV100_DCURVE", raising=False)
    monkeypatch.setitem(AD._DLIVE, "passes", None)
    monkeypatch.setitem(AD._DLIVE, "key", None)
    monkeypatch.setitem(AD._DLIVE, "built", None)


def test_everything_the_loop_asks_is_empty():
    assert not AD.on() and AD.group_dir() == ""
    assert AD.pgroup_snapshot() is None                              # /v1/loads leaves the section out
    assert not AD.round_needed() and AD.rows_out() == 0              # the idle server goes quiet, the pool's ledger names nothing


def test_the_schedulers_calls_stand_behind_on():
    import flliper.srt.managers.scheduler as S

    src = open(S.__file__).read()
    tree = ast.parse(src)
    parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
    asked = 0
    for n in ast.walk(tree):
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id == "_pdv100_adopt"):
            continue
        asked += 1
        if n.func.attr in ("on", "round_needed", "note_probe", "probes_tick"):      # (round_needed: two empty tables; the other two: D's own test prompts)
            continue
        p, guarded = n, False
        while p in parents and not guarded:
            p = parents[p]
            guarded = isinstance(p, ast.If) and "_pdv100_adopt.on()" in ast.unparse(p.test)
        assert guarded, f"line {n.lineno}: _pdv100_adopt.{n.func.attr} without on()"
    assert asked >= 4, asked


def test_the_servers_own_price_needs_no_group():
    """The short-request rule asks for it (formhp_short_first._start_ms_per_row); it is measured from the server's passes."""
    assert AD.d_live_price() is None
    for t in (1.0, 2.0):
        AD.note_d_pass(8192, 700.0, 0, now=t)
    fn, _src, _deepest = AD.d_live_price(now=3.0)
    assert fn(8192, 0) == pytest.approx(0.7)


def test_the_host_copys_form_names_no_group(monkeypatch, tmp_path):
    monkeypatch.setenv(KS.ENV, str(tmp_path / "kvhost"))
    assert KS.on() and KS._write_group_marker(str(tmp_path / "x.json"), 16) is None
    assert os.listdir(tmp_path) == []
