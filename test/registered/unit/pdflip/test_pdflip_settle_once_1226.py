"""After a wake, a parked request that waits for room in the host's cache stands in the list once (26.12.2026, SCHEDULER_RULES R11).

The settle tick kept it with the others, because it is voted with them, and then added the waiting ones a second time: the
list doubled with every tick, on every rank in the same way, until the room came or the server stood. Two other files show
the single step (test_pdflip_wake_read_arena_gate_248f_0930, test_pdflip_rank_equality_1537b), this one many of them.

Only a group that has slept gets here. A server of one group (Form B: no second group, no change between them) never
sleeps, so it never has such a list; the last tests hold that.

No GPU, no model: run with CUDA_VISIBLE_DEVICES=99.
"""

import ast
import importlib.util
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.managers import scheduler as sched_mod  # noqa: E402
from flliper.srt.pdflip import park_l3  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=15, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

_spec = importlib.util.spec_from_file_location("_settle_gate", Path(__file__).with_name("test_pdflip_wake_read_arena_gate_248f_0930.py"))
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)
_group_d = G._group_d  # the switches of a group D, for every test here
SRT = Path(sched_mod.__file__).parents[1]


def _rids(h):
    return [r.rid for r in h.pdflip_post_wake_settle]


def test_a_waiter_stands_in_the_list_once_however_long_it_waits():
    states = {"a": "reading", "w": "reading"}
    h = G._sched(states)
    a, w = G._req("a", 5000), G._req("w", 3000)  # together more than the arena: "w" waits until "a" has left it
    h.pdflip_dormant_hold = [a, w]
    assert h._pdflip_release_dormant_hold() == 0 and _rids(h) == ["a", "w"]
    for _ in range(12):
        assert h._pdflip_post_wake_settle_tick() == 0
        assert _rids(h) == ["a", "w"]  # before: 2, 3, 5, 9 .. 4 097
    states["a"] = "complete"
    assert h._pdflip_post_wake_settle_tick() == 1
    h.waiting_queue.clear()  # "a" is admitted, its room is free
    h._pdflip_post_wake_settle_tick()
    assert h.issued == ["a", "w"] and _rids(h) == ["w"] and not park_l3.capacity_waiting(w)
    states["w"] = "complete"
    assert h._pdflip_post_wake_settle_tick() == 1
    assert _rids(h) == [] and [r.rid for r in h.waiting_queue] == ["w"]


def test_a_server_that_never_slept_has_no_such_list():
    h = G._sched()

    def never(*a, **k):
        raise AssertionError("a server that never slept re-reads nothing here")

    h._pdflip_refetch_one = h._prefetch_kvcache = never
    assert h._pdflip_release_dormant_hold() == 0
    assert h._pdflip_post_wake_settle_tick() == 0
    assert getattr(h, "pdflip_post_wake_settle", None) is None and h.waiting_queue == []


def _functions_that(found):
    """The functions of the server with a statement ``found`` says yes to, as file:function."""
    out = set()
    for path in sorted(SRT.rglob("*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        if "pdflip_dormant" not in text and "pdflip_post_wake_settle" not in text:
            continue
        for fn in ast.walk(ast.parse(text)):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(found(n) for n in ast.walk(fn)):
                out.add(f"{path.name}:{fn.name}")
    return out


def _sets(name, value=None):
    def found(n):
        return isinstance(n, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == name for t in n.targets) and (
            value is None or (isinstance(n.value, ast.Constant) and n.value.value is value))

    return found


@pytest.mark.parametrize("found, where", [
    # a group sleeps when its memory is asked back for the other one, or when it steps back from a wake that failed on a rank
    (_sets("pdflip_dormant", True), {"weight_updater.py:release_memory_occupation", "weight_updater.py:_pdflip_kv_group_verdict"}),
    # requests are held while it sleeps, and parked behind the wake
    (_sets("pdflip_dormant_hold"), {"scheduler.py:_add_request_to_queue"}),
    (_sets("pdflip_post_wake_settle"), {"scheduler.py:_pdflip_release_dormant_hold", "scheduler.py:_pdflip_post_wake_settle_tick",
                                        "d_park_runtime.py:park_running", "d_park_runtime.py:park_tick"}),
])
def test_only_the_sleep_of_a_group_leads_here(found, where):
    assert _functions_that(found) == where


def test_a_request_is_held_only_while_its_group_sleeps():
    fn = next(n for n in ast.walk(ast.parse((SRT / "managers" / "scheduler.py").read_text(encoding="utf-8")))
              if isinstance(n, ast.FunctionDef) and n.name == "_add_request_to_queue")
    guards = [n for n in ast.walk(fn) if isinstance(n, ast.If) and any(_sets("pdflip_dormant_hold")(m) for m in ast.walk(n))]
    assert any("'pdflip_dormant', False)" in ast.unparse(g.test) for g in guards), [ast.unparse(g.test) for g in guards]
