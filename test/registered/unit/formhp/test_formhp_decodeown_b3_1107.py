"""S-E1 B3: the KV release (+ radix insert + draft sign-off) of a request that finishes while the RUN goes on waits in the release list until the card
completed the row's last round; GL-5: a waiting request that may hit a deferred prefix is not admitted before the insert."""

from __future__ import annotations

import types

import pytest

from flliper.srt.speculative import formhp_decodeown as fdo

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


@pytest.fixture(autouse=True)
def _clean():
    fdo.reset_for_tests()
    fdo.DEFER["list"] = None
    yield
    fdo.DEFER["list"] = None
    fdo.reset_for_tests()


class R:
    def __init__(self, rid, ids):
        self.rid, self.origin_input_ids = rid, list(ids)


def test_release_runs_only_when_sealed_and_the_card_completed_the_last_round():
    ran = []
    rl = fdo.ReleaseList()
    a, b = R("a", range(100)), R("b", range(200, 300))
    rl.add(a, lambda: ran.append("a"))
    rl.add(b, lambda: ran.append("b"))
    assert rl.due(10 ** 9) == 0 and ran == []              # not sealed: its last round is not known yet -- never released
    assert rl.seal(40) == 2
    assert rl.due(39) == 0 and ran == []                   # the card has not completed round 40
    assert rl.due(40) == 2 and ran == ["a", "b"] and len(rl) == 0   # in add order
    rl.add(a, lambda: ran.append("a2"))
    assert rl.flush_all() == 1 and ran[-1] == "a2"         # a RUN end drained everything
    snap = fdo.snapshot()["counts"]
    assert snap["defer_release"] == 3 and snap["defer_flush"] == 3


def test_a_seal_only_takes_unsealed_entries():
    rl = fdo.ReleaseList()
    rl.add(R("a", [1, 2, 3]), lambda: None)
    rl.seal(5)
    rl.add(R("b", [1, 2, 3]), lambda: None)
    assert rl.seal(9) == 1
    assert [it[2] for it in rl.items] == [5, 9]


def test_gl5_a_waiting_request_with_the_prefix_of_a_deferred_one_is_matched():
    rl = fdo.ReleaseList()
    sysprompt = list(range(500, 700))
    rl.add(R("fin", sysprompt + [1, 2, 3]), lambda: None)
    assert rl.matches([R("other", list(range(10)))]) is False
    assert rl.matches([R("same-system-prompt", sysprompt + [9, 9, 9, 9])]) is False     # review N1: the shared system prompt alone is no hit on the deferred conversation
    assert rl.matches([R("turn2", sysprompt + [1, 2, 3, 9, 9, 9, 9])]) is True          # the deferred prompt IS the prefix of the follow-up turn
    assert rl.matches([]) is False
    rl.flush_all()
    assert rl.matches([R("turn2", sysprompt + [1, 2, 3, 9])]) is False      # released: the tree has the prefix, the admission goes on
    short = fdo.ReleaseList()
    short.add(R("s", [4, 5, 6]), lambda: None)
    assert short.matches([R("w", [4, 5, 6, 7, 8])]) is True        # a prompt shorter than the key


def _processor(monkeypatch):
    from flliper.srt.managers.scheduler_components import batch_result_processor as brp

    calls = []
    monkeypatch.setattr(brp, "release_kv_cache", lambda req, tc, is_insert=True: calls.append(("release", req.rid, is_insert)))
    monkeypatch.setattr(brp, "get_server_args", lambda: types.SimpleNamespace(enable_mamba_extra_buffer_lazy=lambda: False))
    proc = types.SimpleNamespace()
    proc._mamba_prefix_cache_update = lambda *a, **k: None
    proc.server_args = types.SimpleNamespace(disaggregation_decode_enable_offload_kvcache=False, enable_hisparse=False)
    proc.draft_worker = None
    proc.model_worker = types.SimpleNamespace(prepare_for_kv_cache_release=lambda req: calls.append(("prepare", req.rid)))
    proc.kv_session_offload = None
    proc.tree_cache = object()
    proc._maybe_collect_routed_experts = lambda req: None
    proc._maybe_collect_indexer_topk = lambda req: None
    proc._maybe_collect_customized_info = lambda i, req, lo: None
    return brp, proc, calls


def _finished_req(rid):
    r = types.SimpleNamespace(rid=rid, finished=lambda: True, spec_verify_ct=0, multimodal_inputs=None, session=None, kv_spill_state=None,
                              mamba_lazy_is_insert=True, origin_input_ids=[1, 2, 3], time_stats=types.SimpleNamespace(set_completion_time=lambda: None),
                              finished_reason=None)
    return r


def test_the_real_finish_handler_defers_inside_the_scope_and_releases_outside_it(monkeypatch):
    brp, proc, calls = _processor(monkeypatch)
    f = brp.SchedulerBatchResultProcessor._handle_finish_state_updated_req
    # outside a RUN with leave: today's inline release, prepare first
    f(proc, _finished_req("x"), None, None, 0, None)
    assert calls == [("prepare", "x"), ("release", "x", True)]
    calls.clear()
    # inside: nothing released, the closure waits in the list
    lst = fdo.ReleaseList(covers=lambda req: req.rid != "outside")
    fdo.DEFER["list"] = lst
    f(proc, _finished_req("y"), None, None, 0, None)
    assert calls == [] and len(lst) == 1
    f(proc, _finished_req("outside"), None, None, 0, None)           # not a row of the running program: released at once
    assert calls == [("prepare", "outside"), ("release", "outside", True)]
    calls.clear()
    lst.seal(7)
    lst.due(7)
    assert calls == [("prepare", "y"), ("release", "y", True)]       # the same two calls in the same order, later


def test_mutant_release_before_the_last_round_would_be_caught(monkeypatch):
    # the list never runs an entry whose last round the card has not completed: a due() with a smaller round releases nothing
    lst = fdo.ReleaseList()
    hit = []
    lst.add(R("z", [1]), lambda: hit.append(1))
    lst.seal(12)
    for d in range(0, 12):
        assert lst.due(d) == 0
    assert not hit
