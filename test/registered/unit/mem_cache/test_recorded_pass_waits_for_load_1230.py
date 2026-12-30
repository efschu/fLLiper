# SPDX-License-Identifier: Apache-2.0
"""A recorded prompt pass whose beginning is still on its way out of host RAM.

In a pass from Python every layer waits for its own step of that load where it asks a pool for its K/V rows or its state. A recording (``--p-prefill-graph``) asks nobody, its kernels read the addresses they were recorded
with: such a pass began on whatever the rows and the state's slot had held before, wherever the load had not come so far, and its answer looked like any other.

Real here: the tree, both pools, the host cache with its controller and its load (``test_state_copy_waits_for_load_1229``), and the runner's way around a replay (``test_p_prefill_graph_0924``). The card is the processor,
and what is queued on its load stream happens when somebody waits for it: the slowest load there can be."""

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "model_executor")]

import pytest  # noqa: E402
import torch  # noqa: E402

import test_p_prefill_graph_0924 as P  # noqa: E402
import test_state_copy_waits_for_load_1229 as S  # noqa: E402
from flliper.srt.managers import tp_worker  # noqa: E402
from flliper.srt.model_executor.forward_batch_info import ForwardMode, PPProxyTensors  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

BEGINNING, NEW = S.BEGINNING, [50, 51, 52, 53, 54]


class World(S.World):
    """The beginning has K/V rows of its own, too: 20 and more in K, 30 and more in V."""

    def _put_away(self, tokens=BEGINNING):
        self.kv = self.alloc.get_kvcache()
        tables = [*self.kv.full_kv_pool.k_buffer, *self.kv.full_kv_pool.v_buffer]
        for i, t in enumerate(tables):
            t.fill_(20 + i if i < len(S.ATTENTION) else 30 + i - len(S.ATTENTION))
        super()._put_away(tokens)
        for t in tables:
            t.fill_(-3)                                                           # (the rows of the card have other owners meanwhile, too)

    @property
    def loads(self):
        return self.tree.cache_controller.load_stream

    @property
    def counter(self):
        return self.tree.cache_controller.layer_done_counter


class Recording(P._FakeFullBackend):
    """Its kernels read the tables themselves, no pool is asked for them."""

    def __init__(self, runner, w, r):
        rows = torch.ones(P.MAX_TOKENS, P.H)
        super().__init__(runner, PPProxyTensors({"hidden_states": rows, "residual": rows}))
        self.w, self.r = w, r

    def replay(self, *a, **kw):
        w, r = self.w, self.r
        at, full = r.prefix_indices.long(), w.kv.full_kv_pool
        self.rows = [[float(x) for x in t[at].float().aminmax()] for t in (*full.k_buffer, *full.v_buffer)] if len(at) else []
        self.state = [[float(t[l, r.mamba_pool_idx].float().mean()) for t in (w.cache.temporal, *w.cache.conv)] for l in range(len(S.STATES))]
        return super().replay(*a, **kw)


ROWS = [[20.0, 20.0], [21.0, 21.0], [30.0, 30.0], [31.0, 31.0]]


def replayed(w, r, first=True):
    keys = None if first else P.KEYS
    runner = P._exec_runner(first=first, last=False, static_keys=keys)
    runner.model_runner.token_to_kv_pool = w.kv
    runner.backend = Recording(runner, w, r)
    fb = P._extend_batch(len(NEW))
    fb.mrope_positions = torch.arange(3 * len(NEW), dtype=torch.int64).reshape(3, -1)
    out = runner.execute(fb, **({} if first else {"pp_proxy_tensors": P._live_proxy(len(NEW))}))
    assert tuple(out["hidden_states"].shape) == (len(NEW), P.H)
    return runner.backend


@pytest.fixture
def w(monkeypatch):
    return World(monkeypatch)


@pytest.mark.parametrize("first", [True, False], ids=["the first stage", "a later stage"])
def test_a_recorded_pass_stands_behind_the_load_of_its_beginning(w, caplog, first):
    """MUTANTS: it does not wait; it waits for the first step, as the first layer would."""
    r = w.request("follow", BEGINNING + NEW)
    assert w.a_pass(r) >= 0 and len(r.prefix_indices) == len(BEGINNING)
    assert w.loads.done == 0 and len(w.loads.work) > 0                            # all of it is still on its way
    with caplog.at_level(logging.INFO):
        got = replayed(w, r, first)
    assert got.rows == ROWS, "the recording read K/V rows that had not come yet"
    assert got.state == S.RIGHT, "the recording went on from a state that had not come yet"
    assert "PREFILL-GRAPH LOAD-WAIT n=1 open=1" in caplog.text
    assert w.counter.look_back([r.rid]) is True and "HICACHE-LOAD-NOT-WAITED" not in caplog.text


def test_a_load_that_is_through_holds_nobody_up(w, caplog):
    r = w.request("follow", BEGINNING + NEW)
    w.a_pass(r)
    w.loads.run()
    with caplog.at_level(logging.INFO):
        got = replayed(w, r)
    assert got.rows == ROWS and got.state == S.RIGHT and "PREFILL-GRAPH LOAD-WAIT n=1 open=0" in caplog.text


def test_a_pass_without_a_load_does_not_wait_for_somebody_elses(w, caplog):
    """A new text beside a load that was begun for another pass. MUTANT: whoever is recorded waits for whatever is on its way."""
    w.a_pass(w.request("follow", BEGINNING + NEW))
    fresh = w.request("fresh", [90, 91, 92])
    assert w.a_pass(fresh) == -1
    with caplog.at_level(logging.INFO):
        replayed(w, fresh)
    assert w.loads.done == 0 and "LOAD-WAIT" not in caplog.text and w.counter.look_back(["fresh"]) is True


# -- the net below: a pass that waited for nothing is said, whatever way it was launched ---------------------------------------------------------
def _worker(w, monkeypatch, forward, last, **runner):
    fb = types.SimpleNamespace(apply_deprecated_skip_attn_backend_init=lambda x: None)
    monkeypatch.setattr(tp_worker.ForwardBatch, "init_new", lambda batch, model_runner: fb)
    out = types.SimpleNamespace(logits_output=None, can_run_graph=True, expert_distribution_metrics=None, routed_experts_output=None, indexer_topk_output=None)
    me = object.__new__(tp_worker.TpModelWorker)
    me.hicache_layer_transfer_counter = w.counter
    me._model_runner = types.SimpleNamespace(forward=lambda *a, **kw: (forward(), out)[1], **runner)
    me.pp_group = types.SimpleNamespace(is_last_rank=last)
    me.is_dllm = lambda: False
    return me


def _a_pass(w, monkeypatch, forward, last=False, load=True, batch=None, **runner):
    if batch is None:
        r = w.request("follow", BEGINNING + NEW) if load else w.request("fresh", [90, 91, 92])
        batch = types.SimpleNamespace(reqs=[r], hicache_consumer_index=w.a_pass(r), forward_mode=ForwardMode.EXTEND)
        assert (batch.hicache_consumer_index >= 0) is load
    _worker(w, monkeypatch, forward, last, **runner).forward_batch_generation(batch, is_verify=True)
    return batch


@pytest.mark.parametrize("last", [False, True], ids=["an earlier stage", "the last stage"])
def test_a_pass_that_waited_for_nothing_is_said_aloud(w, caplog, monkeypatch, last):
    """MUTANT: what the pass before it has waited for counts for this one, too."""
    with caplog.at_level(logging.INFO):
        batch = _a_pass(w, monkeypatch, lambda: w.kv.get_key_buffer(S.ATTENTION[0]), last)          # a layer has asked for its rows
        assert "NOT-WAITED" not in caplog.text
        _a_pass(w, monkeypatch, lambda: None, last, batch=batch)
    said = [x for x in caplog.records if "HICACHE-LOAD-NOT-WAITED n=1 rids=follow" in x.getMessage()]
    assert len(said) == 1 and said[0].levelno == logging.ERROR


def test_nothing_is_said_of_the_others(w, caplog, monkeypatch):
    with caplog.at_level(logging.INFO):
        batch = _a_pass(w, monkeypatch, lambda: w.kv.get_value_buffer(S.ATTENTION[0]))
        _a_pass(w, monkeypatch, lambda: w.pool.mamba2_layer_cache(S.STATES[0]), batch=batch)        # a stage may have no layer with K/V rows at all
        w.loads.run()
        w.tree.loading_check()
        _a_pass(w, monkeypatch, lambda: None, load=False)                                           # there was nothing to wait for
    assert "NOT-WAITED" not in caplog.text and w.counter.unasked == 0


@pytest.mark.parametrize("mode", [ForwardMode.DECODE, ForwardMode.TARGET_VERIFY], ids=["one token", "a drafted run"])
def test_a_round_of_the_same_batch_is_not_asked(w, caplog, monkeypatch, mode):
    """The batch of a prompt goes on as the running batch, with the number of its load, and a recorded round asks no pool. MUTANT: whatever pass it is, it is asked."""
    with caplog.at_level(logging.INFO):
        batch = _a_pass(w, monkeypatch, lambda: w.kv.get_key_buffer(S.ATTENTION[0]))
        batch.forward_mode = mode
        _a_pass(w, monkeypatch, lambda: None, batch=batch)
    assert "NOT-WAITED" not in caplog.text


def test_a_rank_that_computes_no_rows_is_not_asked(w, caplog, monkeypatch):
    with caplog.at_level(logging.INFO):
        _a_pass(w, monkeypatch, lambda: None, is_form_a_worker=True)
    assert "NOT-WAITED" not in caplog.text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
