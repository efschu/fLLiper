# SPDX-License-Identifier: Apache-2.0
"""The cards' tables disagree (a COMMIT broke off in the middle, a card refused its stamp): no round follows, whoever caught the error on its way. CPU only."""

import ast
import types
from pathlib import Path

import pytest

import flliper
from flliper.srt import formhp_scheduler_hooks as H
from flliper.srt.layers.moe import formhp_control as C
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

ERRORS = {"FormhpCommitTorn", "FormhpStampRefused", "FormhpTierMapDivergence"}


@pytest.fixture(autouse=True)
def _none(monkeypatch):
    monkeypatch.setattr(C, "TORN", [])


@pytest.mark.parametrize("error", sorted(ERRORS))
def test_no_round_follows_whoever_caught_it(monkeypatch, error):
    did = []
    monkeypatch.setattr(H, "_pool_rebuild_step", lambda sched: did.append("tick"))
    monkeypatch.setattr(H, "_bind_tick_mods", lambda: did.append("mods") or None, raising=False)
    try:
        raise getattr(C, error)(C.torn_here("job 7: half of the cards have switched"))
    except Exception:  # noqa: BLE001 -- a tier, an instrument, a hook that names what it catches
        pass
    with pytest.raises(C.FormhpCommitTorn, match="job 7: half of the cards") as got:
        H.round_tick(types.SimpleNamespace())
    assert did == [] and H.tables_torn(got.value)
    with pytest.raises(C.FormhpCommitTorn):                 # .. and not the next one either
        H.round_tick(types.SimpleNamespace())


def test_no_result_is_taken_over_either(monkeypatch):
    """Several rounds are taken over between two ticks. The gate itself asks for a record that is out, and there is none: it was open."""
    from flliper.srt import formhp_table_gate as G

    G.reset_for_tests()
    G.accept(types.SimpleNamespace())
    C.torn_here("a card holds another table")
    with pytest.raises(C.FormhpCommitTorn, match="another table"):
        G.accept(types.SimpleNamespace())


def test_nothing_torn_is_one_look_at_a_list():
    C.end_if_torn()


def test_whoever_makes_one_of_the_two_errors_leaves_the_mark():
    """MUTANT (a raise without :func:`formhp_control.torn_here`): somebody catches it, and the server goes on."""
    root, bare, n = Path(flliper.__file__).resolve().parent, [], 0
    for p in sorted(root.rglob("*.py")):
        text = p.read_text(encoding="utf-8")
        if not any(e + "(" in text for e in ERRORS):
            continue
        tree = ast.parse(text)
        theirs = {fn for c in ast.walk(tree) if isinstance(c, ast.ClassDef) and c.name == "PeerControl" for fn in ast.walk(c)}      # (a card's own process: it ends, and its host hears of it)
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or fn.name == "end_if_torn" or fn in theirs:
                continue
            for node in ast.walk(fn):
                if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and getattr(node.exc.func, "id", getattr(node.exc.func, "attr", "")) in ERRORS:
                    n += 1
                    if not any(isinstance(x, ast.Call) and getattr(x.func, "id", getattr(x.func, "attr", "")) == "torn_here" for x in ast.walk(node.exc)):
                        bare.append(f"{p.relative_to(root)}:{node.lineno}")
    assert n == 5 and not bare, (n, bare)
