# SPDX-License-Identifier: Apache-2.0
"""formhp-pfgraph-1026: breakable prefill graphs of the Form B host. CPU only (no capture: the break bodies, the seams, the runner's
eligibility / config pinning / hc-stream plumbing / fallback, and the pure self-test decisions).

Pinned:
  * the MoE break runs the LIVE eager window on the live rows at a replay and the DRY window at capture / self-test, never both; the
    padded tail of its output is zero; it runs with eager semantics (capture-mode flags off) and the prefill phase published;
  * the QSA / PLE / GDN breaks cut the bucket padding, narrow the batch's token views and restore them, fill the tail neutrally; the PLE
    batch is built ONCE per forward from the live batch and committed by the commit break;
  * ``formhp_host_mlp`` routes through the break only inside the prefill graph scope;
  * the runner pins the breakable backend + buckets for its own construction only (restored on success and on failure), returns the hc
    stream with the hidden states from the captured body and puts it back on the module at a replay, refuses by name (bs, mode, size,
    a bucket the self-test turned off) and logs one line per prefill round;
  * the self-test decision needs matching numbers AND the measured gain; a capture that raises is a FALLBACK to the eager runner;
  * a round left open is completed with dummy windows (never when the protocol broke).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import logging
import types

import pytest
import torch

from flliper.srt import formhp_pfgraph as pf
from flliper.srt import formhp_worker_forward as fw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


# ---------------------------------------------------------------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------------------------------------------------------------
class _State:
    def __init__(self):
        self.armed = 0

    def arm_dry(self):
        self.armed += 1

    def clear_dry(self):
        self.armed = 0


class _Graph:
    """Stands in for FormhpGraphRuntime: records the calls and what the flags read inside them."""

    def __init__(self):
        self.calls = []
        self.dry_depth = 0
        self.state = _State()

    def moe_forward(self, layer, h, ids, w, *, shared_out=None, shared_fn=None):
        from flliper.srt.layers.moe.formhp_phase import current_phase
        from flliper.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

        self.calls.append(dict(layer=layer, rows=int(h.shape[0]), ids=int(ids.shape[0]), w=int(w.shape[0]),
                               shared=None if shared_out is None else int(shared_out.shape[0]), dry=self.dry_depth > 0,
                               capture_mode=get_is_capture_mode(), phase=current_phase()))
        return (h.float() * 2 + (0 if shared_out is None else shared_out.float())).to(h.dtype)


class _Cursor:
    def __init__(self, layers=4):
        self.layers = layers
        self.round = 7
        self.next_layer = 0
        self.broken = None


class _Rt:
    def __init__(self, layers=4, hidden=8):
        self.graph = _Graph()
        self._cursor = _Cursor(layers)
        self.exchange = types.SimpleNamespace(geometry=types.SimpleNamespace(layers_per_round=layers, hidden_size=hidden))
        self.routes = 0

    def layer_ordinal(self, layer_id):
        return int(layer_id)

    def route_fn(self, mlp, h, fb):
        self.routes += 1
        T = int(h.shape[0])
        return torch.zeros((T, 2), dtype=torch.int32), torch.ones((T, 2))

    def shared_fn(self, mlp, h):
        return torch.ones_like(h)

    def moe_forward(self, *a, **k):  # the pure-Python window (graph runtime off)
        raise AssertionError("the graph runtime is installed: the eager runtime must not be called directly")


@pytest.fixture
def host_rt():
    rt = _Rt()
    fw.install_formhp_host_runtime(rt)
    try:
        yield rt
    finally:
        fw.clear_formhp_runtimes()
        pf.reset_live_ple()


class _Ctx:
    def __init__(self, fb, num_tokens=None, raw=None):
        self.forward_batch = fb
        self.num_tokens = num_tokens
        self.raw_num_tokens = raw


@pytest.fixture
def ctx(monkeypatch):
    """Install a piecewise forward context (what the runner sets around capture / replay)."""
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    holder = {}

    def install(bucket, rows):
        fb = types.SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            num_token_non_padded_cpu=rows,
            out_cache_loc=torch.arange(bucket),
            positions=torch.arange(bucket),
            input_ids=torch.arange(100, 100 + bucket),
        )
        c = _Ctx(fb, bucket, rows)
        holder["c"] = c
        monkeypatch.setattr(pf, "_context", lambda: holder["c"])
        return c

    return install


# ---------------------------------------------------------------------------------------------------------------------------------
# switches and pure helpers
# ---------------------------------------------------------------------------------------------------------------------------------
def test_buckets_parse_sorted_unique_positive_and_fall_back(monkeypatch):
    assert pf.parse_buckets("256,64,64, 128") == (64, 128, 256)
    assert pf.parse_buckets("") == pf.DEFAULT_BUCKETS
    assert pf.parse_buckets("64,x") == pf.DEFAULT_BUCKETS
    assert pf.parse_buckets([96, 32]) == (32, 96)
    monkeypatch.setenv("FLLIPER_FORMHP_PFGRAPH_BUCKETS", "80,64")
    assert pf.configured_buckets() == (64, 80)


def test_switch_is_on_by_default_and_needs_the_window_graph(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFGRAPH", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_GRAPH", raising=False)
    assert pf.pfgraph_enabled()
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH", "0")
    assert not pf.pfgraph_enabled()
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_PFGRAPH", "0")
    assert not pf.pfgraph_enabled()


def test_selftest_rows_pad_into_the_bucket_and_are_not_the_bucket():
    assert pf.selftest_rows(64, 0) == 56
    assert pf.selftest_rows(96, 64) == 84
    assert pf.selftest_rows(512, 384) == 448
    assert pf.selftest_rows(65, 64) == 65  # adjacent buckets: the only row count that pads to 65
    for prev, b in zip((0,) + pf.DEFAULT_BUCKETS[:-1], pf.DEFAULT_BUCKETS):
        r = pf.selftest_rows(b, prev)
        assert prev < r < b


def test_compare_outputs():
    a = torch.randn(32, 16)
    assert pf.compare_outputs(a, a.clone())[0]
    ok, _, rel = pf.compare_outputs(a, a + 1e-3 * torch.randn_like(a))
    assert ok and rel < 0.01
    ok, why, _ = pf.compare_outputs(a, torch.randn_like(a))  # baked capture data: an unrelated vector
    assert not ok and "rel_l2" in why
    b = a.clone()
    b[3, 3] = float("nan")
    assert not pf.compare_outputs(a, b)[0]
    assert "non-finite" in pf.compare_outputs(b, a)[1]
    assert "shape" in pf.compare_outputs(a, a[:5])[1]


def test_decide_bucket_needs_numbers_and_the_gain():
    assert pf.decide_bucket(True, "ok", 100.0, 60.0, 0.10) == (True, "gain +40%")
    on, why = pf.decide_bucket(True, "ok", 100.0, 95.0, 0.10)
    assert not on and "no gain" in why
    on, why = pf.decide_bucket(False, "rel_l2 0.9 > 0.05", 100.0, 10.0, 0.10)
    assert not on and why.startswith("numerics")
    assert not pf.decide_bucket(True, "ok", float("nan"), 10.0, 0.1)[0]
    assert not pf.decide_bucket(True, "ok", 0.0, 10.0, 0.1)[0]
    # qwen-uebertrag-1223 (any measured gain counts): 0 = the default, and what the clock's scatter hides is no gain
    assert pf.min_gain() == 0.0
    assert pf.decide_bucket(True, "ok", 100.0, 99.0, 0.0) == (True, "gain +1%")
    assert not pf.decide_bucket(True, "ok", 100.0, 100.0, 0.0)[0] and not pf.decide_bucket(True, "ok", 100.0, 101.0, 0.0)[0]
    on, why = pf.decide_bucket(True, "ok", 100.0, 99.0, 0.0, settled=False)
    assert not on and "within the scatter" in why


def test_pairs_of_runs_settle_a_difference_or_name_it_scatter():
    import random

    rnd = random.Random(7)
    base = [100.0 + rnd.gauss(0, 6.0) for _ in range(pf.MAX_PAIRS)]                 # the machine drifts by more than the gain: a pair stands next to itself
    e, g, ok = pf.paired(base[:5], [b - 3.0 + rnd.gauss(0, 0.5) for b in base[:5]])
    assert ok and 2.0 < e - g < 4.0
    assert not pf.paired(base[:4], [b - 3.0 for b in base[:4]])[2]                  # fewer than PAIRS: not yet
    assert not pf.paired([1.0] * 7, [0.5] * 6 + [1.5])[2] and pf.paired([1.0] * 8, [0.5] * 7 + [1.5])[2]
    assert not pf.paired([1.0] * 11, [0.5] * 8 + [1.5] * 3)[2] and pf.paired([1.0] * 11, [1.5] * 9 + [0.5] * 2)[2]

    def series(gain, seed):
        """What the boot does: pairs until they agree."""
        rnd, es, gs, ok = random.Random(seed), [], [], False
        while len(es) < pf.PAIRS or (not ok and len(es) < pf.MAX_PAIRS):
            es.append(100.0 + rnd.gauss(0, 5.0))
            gs.append(100.0 - gain + rnd.gauss(0, 5.0))
            e, g, ok = pf.paired(es, gs)
        return ok and g < e

    assert sum(series(0.0, i) for i in range(400)) <= 48                              # nothing gained: called a gain in at most 12 of 100 boots (its memory still has to pay)
    assert sum(series(15.0, i) for i in range(400)) >= 380                            # 15 % at 5 % scatter of either run: seen


@pytest.mark.parametrize("case,on,pairs", [("faster", True, 5), ("slower", False, 5), ("scatter", False, pf.MAX_PAIRS), ("numbers only", True, 1), ("wrong", False, 5)])
def test_the_boots_self_test_runs_as_many_pairs_as_the_clock_asks_for(monkeypatch, case, on, pairs):
    """The REAL _pf_selftest_case of the runner the boot builds, its forwards and its clock stood in for: what it times, when it stops, what it gives back."""
    import contextlib
    import random
    import types

    from flliper.srt.model_executor import forward_context as fc

    runner = object.__new__(pf._make_runner_class())
    now, rnd, runs, freed = [0.0], random.Random(5), {"eager": 0, "graph": 0}, []
    out = torch.randn(128, 8, generator=torch.Generator().manual_seed(1))

    def body(kind, ms):
        runs[kind] += 1
        now[0] += ms / 1e3
        return [out + (5.0 if case == "wrong" and kind == "graph" else 0.0)]

    noise = (lambda: rnd.gauss(0.0, 12.0)) if case == "scatter" else (lambda: rnd.gauss(0.0, 0.05))
    graph_ms = {"slower": 104.0, "scatter": 99.9}.get(case, 97.0)
    pool = types.SimpleNamespace(req_to_token=torch.zeros((2, 512), dtype=torch.int32))
    monkeypatch.setattr(fc, "get_req_to_token_pool", lambda: pool)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(pf.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(pf, "reset_live_ple", lambda: None)
    monkeypatch.setattr(pf, "_SlotState", lambda *a: types.SimpleNamespace(**{n: (lambda: None) for n in ("start_fresh", "save", "load", "restore_original")}))
    runner.device, runner.layer_model = torch.device("cpu"), None
    runner.model_runner = types.SimpleNamespace(token_to_kv_pool_allocator=types.SimpleNamespace(page_size=64, alloc=lambda n: torch.arange(1, n + 1), free=lambda t: freed.append(int(t.numel()))),
                                                model_config=types.SimpleNamespace(vocab_size=1000))
    runner.capture_prepare = lambda n: (types.SimpleNamespace(rows=n), types.SimpleNamespace(init_forward_metadata=lambda fb: None))
    runner._pf_fill = lambda fb, ids, locs, start: None
    runner._pf_eager_body = lambda fb, pos: body("eager", 100.0 + noise())
    runner._pf_replay_body = lambda fb, bucket, rows: body("graph", graph_ms + noise())
    runner.backend = types.SimpleNamespace(replay_session=contextlib.nullcontext)
    rep = runner._pf_selftest_case(96, 84, 0, None if case == "numbers only" else 0.0)
    assert rep["on"] is on, rep
    assert runs == {"eager": 2 + pairs, "graph": 1 + pairs}, rep                     # (the reference at the bucket's own row count and a warm-up beside the pairs)
    assert freed == [128] and int(pool.req_to_token.abs().sum()) == 0                # its pages and its row of the table are back
    said = {"faster": ("gain +3%",), "slower": ("no gain",), "scatter": ("within the scatter", "no gain"), "numbers only": ("numbers match",), "wrong": ("numerics",)}[case]
    assert any(x in rep["why"] for x in said), rep


def test_a_bucket_that_costs_more_than_it_saves_goes():
    four = {96: 35.8, 128: 34.2, 192: 31.5, 256: 28.1}                               # Qwen, start 10: ms a replay saved
    assert pf.worth_their_memory(four, 196.0, 256) == ((96, 128, 192, 256), "")
    keep, why = pf.worth_their_memory({**four, 512: 4.0}, 656.0, 512)                # 328 MiB more than the 256 rows' pool, 46 ms a wide pass
    assert keep == (96, 128, 192, 256) and "328 MiB would hold experts that save a wide pass 45.9 ms" in why
    assert pf.worth_their_memory({**four, 512: 60.0}, 656.0, 512)[0] == (96, 128, 192, 256, 512)
    assert pf.worth_their_memory({**four, 384: 2.0, 512: 60.0}, 656.0, 512)[0][-1] == 512    # the middle one rides along: the pool is the largest one's
    assert pf.worth_their_memory({}, 656.0, 512) == ((), "") and pf.worth_their_memory(four, 0.0, 256)[0] == (96, 128, 192, 256)


def test_round_lines():
    assert pf.round_line(12, True, 57, bucket=64) == "FORMHP-PFGRAPH round=12 graph tokens=57 bucket=64"
    assert pf.round_line(None, False, 9000, reason="tokens>bucket") == "FORMHP-PFGRAPH round=- eager tokens=9000 reason=tokens>bucket"


def test_live_rows(monkeypatch):
    t = torch.zeros(64, 4)
    assert pf.live_rows(t, _Ctx(None, 64, 57)) == 57
    assert pf.live_rows(t, _Ctx(types.SimpleNamespace(num_token_non_padded_cpu=64), 64, None)) == 64  # capture: the bucket
    assert pf.live_rows(t, _Ctx(types.SimpleNamespace(num_token_non_padded_cpu=None), None, None)) == 64
    assert pf.live_rows(t, _Ctx(None, 64, 900)) == 64  # never more than the tensor
    monkeypatch.setattr(pf, "_context", lambda: None)
    assert pf.live_rows(t) == 64


def test_eager_semantics_turns_the_capture_flags_off_and_restores_them():
    from flliper.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        enable_breakable_cuda_graph,
        is_in_breakable_cuda_graph,
    )
    from flliper.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

    with enable_breakable_cuda_graph():
        assert get_is_capture_mode()
        with pf.eager_semantics():
            assert not is_in_breakable_cuda_graph() and not get_is_capture_mode()
        assert is_in_breakable_cuda_graph() and get_is_capture_mode()
    assert not get_is_capture_mode()


def test_pf_scope_is_context_local_and_nests(monkeypatch):
    assert not pf.active()
    with pf.pf_scope(moe_live=False):
        assert not pf.active()  # no piecewise forward context: a warm-up / autotune forward of the base runner stays eager
        monkeypatch.setattr(pf, "_context", lambda: object())
        assert pf.active() and not pf.moe_live()
        with pf.pf_scope(moe_live=True):
            assert pf.moe_live()
        assert not pf.moe_live()
    assert not pf.active()


# ---------------------------------------------------------------------------------------------------------------------------------
# the MoE break
# ---------------------------------------------------------------------------------------------------------------------------------
def _moe_inputs(bucket=8, hidden=8):
    h = torch.arange(bucket * hidden, dtype=torch.float32).reshape(bucket, hidden).to(torch.bfloat16)
    ids = torch.zeros((bucket, 2), dtype=torch.int32)
    w = torch.ones((bucket, 2))
    shared = torch.ones_like(h)
    return h, ids, w, shared


def test_moe_break_live_runs_the_eager_window_on_the_live_rows(host_rt, ctx):
    ctx(8, 5)
    h, ids, w, shared = _moe_inputs()
    from flliper.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import enable_breakable_cuda_graph

    with pf.pf_scope(moe_live=True), enable_breakable_cuda_graph():  # a replay: capture mode reads True outside the break
        out = pf.moe_window_break(h, ids, w, shared, 3)
    (call,) = host_rt.graph.calls
    assert call == dict(layer=3, rows=5, ids=5, w=5, shared=5, dry=False, capture_mode=False, phase=call["phase"])
    assert call["phase"] != "decode"  # the prefill phase is published for the host-tier experts
    assert torch.equal(out[:5], (h[:5].float() * 2 + 1).to(h.dtype))
    assert torch.count_nonzero(out[5:]) == 0
    assert host_rt.graph.state.armed == 0


def test_moe_break_dry_at_capture_never_runs_live(host_rt, ctx):
    """formhp-prefill2-1027 (formb76): a capture-time window is the stand-in -- the decode graph window is NOT run (its cumulative
    err / cold / heat counters took the capture dummies' router ids and the next decode drain raised TierMapError)."""
    ctx(8, 8)
    h, ids, w, shared = _moe_inputs()
    with pf.pf_scope(moe_live=False):
        out = pf.moe_window_break(h, ids, w, None, 0)
    assert host_rt.graph.calls == []  # the decode window was not touched
    assert torch.equal(out[:8], pf.moe_standin(0, h[:8], ids[:8], w[:8]))
    assert host_rt.graph.dry_depth == 0 and host_rt.graph.state.armed == 0  # the dry scope closed
    host_rt.graph = None
    with pf.pf_scope(moe_live=False), pytest.raises(pf.PfGraphRefused, match="talk to the peers"):
        pf.moe_window_break(h, ids, w, None, 0)


def test_formhp_host_mlp_routes_through_the_break_only_in_the_scope(host_rt, ctx, monkeypatch):
    ctx(8, 6)
    seen = []
    monkeypatch.setattr(pf, "moe_window_break", lambda h, ids, w, shared, layer: seen.append((int(h.shape[0]), layer)) or h)
    monkeypatch.setattr(fw, "mark_host_tier", lambda mlp: False)
    h = torch.zeros(8, 8, dtype=torch.bfloat16)
    with pf.pf_scope(moe_live=True):
        fw.formhp_host_mlp(object(), h, types.SimpleNamespace(), 5)
    assert seen == [(8, 5)] and host_rt.routes == 1  # router on the bucket rows (graph node), window in the break
    monkeypatch.setattr(fw, "_shared_late", lambda: False)
    fw.formhp_host_mlp(object(), h, types.SimpleNamespace(), 5)  # outside the scope: the graph runtime's own entry
    assert seen == [(8, 5)] and host_rt.graph.calls[-1]["rows"] == 8


# ---------------------------------------------------------------------------------------------------------------------------------
# QSA / PLE / GDN breaks
# ---------------------------------------------------------------------------------------------------------------------------------
class _QsaLayer:
    def __init__(self, width_extra=0):
        self.indexer = types.SimpleNamespace(token_topk=6, compress_ratio=3)
        self.seen = None
        self.width_extra = width_extra

    def _compute_qsa_topk_indices(self, h, positions, fb):
        self.seen = (int(h.shape[0]), int(positions.shape[0]), int(fb.out_cache_loc.shape[0]), int(fb.positions.shape[0]))
        return torch.full((h.shape[0], 8 + self.width_extra), 4, dtype=torch.int32)


def test_qsa_break_live_rows_narrowed_views_and_a_neutral_tail(ctx):
    c = ctx(10, 7)
    layer = _QsaLayer()
    out = pf.qsa_topk_break(layer, torch.zeros(10, 4), torch.arange(10))
    assert out.shape == (10, 6 + 3 - 1) and out.dtype == torch.int32
    assert layer.seen == (7, 7, 7, 7)
    assert c.forward_batch.out_cache_loc.shape[0] == 10 and c.forward_batch.positions.shape[0] == 10  # restored
    assert bool((out[:7] == 4).all()) and bool((out[7:] == -1).all())
    with pytest.raises(pf.PfGraphRefused, match="indexer returned"):
        pf.qsa_topk_break(_QsaLayer(width_extra=1), torch.zeros(10, 4), torch.arange(10))
    with pytest.raises(pf.PfGraphRefused, match="output width"):
        pf.qsa_topk_break(types.SimpleNamespace(indexer=object()), torch.zeros(10, 4), torch.arange(10))


def test_ple_break_builds_the_live_batch_once_and_the_commit_break_commits_it(ctx, monkeypatch):
    from flliper.srt.models import qwen4_exp as q

    c = ctx(12, 9)
    built, committed = [], []
    monkeypatch.setattr(q, "_prepare_ple_batch",
                        lambda ids, fb, ngram_size, ngram_eos_token_id: built.append((int(ids.shape[0]), ngram_size)) or "LIVE")
    monkeypatch.setattr(q, "_commit_ple_batch", lambda b, fb: committed.append((b, fb)))

    def ple_layer(query, fb, batch):
        assert batch == "LIVE" and query.shape[0] == 9
        return torch.full_like(query, 3.0)

    ref = pf.PfPleRef(None, None)
    pf.reset_live_ple()
    out1 = pf.ple_break(ple_layer, ref, torch.zeros(12, 4))
    out2 = pf.ple_break(ple_layer, ref, torch.zeros(12, 4))  # a second PLE layer of the same forward
    pf.ple_commit_break(ref)
    assert built == [(9, None)]
    assert committed == [("LIVE", c.forward_batch)]
    for out in (out1, out2):
        assert bool((out[:9] == 3).all()) and torch.count_nonzero(out[9:]) == 0
    pf.ple_commit_break(ref)  # nothing left: no second commit
    assert len(committed) == 1


def test_linear_attention_break_zeroes_the_padded_tail(ctx, monkeypatch):
    from flliper.srt.layers import radix_linear_attention as rla

    ctx(6, 4)

    def fake(mixed_qkv, a, b, output, layer_id):
        output[:, :4].fill_(1.0)

    monkeypatch.setattr(rla, "unified_linear_attention_with_output", fake)
    output = torch.full((1, 6, 2, 3), float("nan"))
    pf.linear_attention_break(torch.zeros(6, 5), torch.zeros(6, 2), torch.zeros(6, 2), output, 0)
    assert bool((output[:, :4] == 1).all()) and torch.count_nonzero(output[:, 4:]) == 0


def test_attention_break_runs_the_unified_op_with_eager_semantics(monkeypatch):
    from flliper.srt.layers import radix_attention as ra
    from flliper.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import enable_breakable_cuda_graph
    from flliper.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

    seen = []
    monkeypatch.setattr(ra, "unified_attention_with_output",
                        lambda q, k, v, out, save, lid, **kw: seen.append((lid, save, sorted(kw), get_is_capture_mode())))
    with enable_breakable_cuda_graph():
        pf.attention_break(None, None, None, None, True, 11, topk_indices=torch.zeros(1))
    assert seen == [(11, True, ["topk_indices"], False)]


def test_ple_seam_in_the_layer_prepare(monkeypatch):
    from flliper.srt.models import qwen4_exp as q

    calls = []
    monkeypatch.setattr(q._pfgraph, "ple_break", lambda ple, ref, query: calls.append((ple, ref, query.shape)) or torch.ones_like(query))

    class _Mix:
        def mix(self, h):
            return h, "res"

        def read(self, h, pending):  # formhp-hcread-1026 (40869e5d6): the layer prepare calls the persistent READ kernel's entry
            return h, "res"

    me = types.SimpleNamespace(hc_count=2, hidden_size=3, ple="PLE", attn_hyper_connection=_Mix(), layer_id=1, DENSE_KIND="gdn")
    ref = q._pfgraph.PfPleRef(None, None)
    h = torch.zeros(4, 6)
    out, res = q.Qwen4ExpLayerExtensionMixin._prepare_qwen4_exp_attn(me, h, None, types.SimpleNamespace(), ple_batch=ref)
    assert calls == [("PLE", ref, torch.Size([4, 6]))] and bool((out == 1).all())


# ---------------------------------------------------------------------------------------------------------------------------------
# round completion
# ---------------------------------------------------------------------------------------------------------------------------------
def test_an_open_round_is_completed_with_dummy_windows(host_rt):
    assert pf.finish_open_round(5, "cpu", "x") == "no open round"
    host_rt._cursor.next_layer = 2
    line = pf.finish_open_round(5, "cpu", "replay raised")
    assert [c["layer"] for c in host_rt.graph.calls] == [2, 3]
    assert all(c["rows"] == 5 and not c["dry"] and not c["capture_mode"] for c in host_rt.graph.calls)
    assert "round-complete round=7 dummy windows 2..3" in line
    host_rt.graph.calls.clear()
    host_rt._cursor.broken = RuntimeError("door")
    assert "protocol broke" in pf.finish_open_round(5, "cpu", "x") and host_rt.graph.calls == []


def test_cursor_check_completes_a_round_a_capture_left_open(host_rt, monkeypatch):
    done = []
    monkeypatch.setattr(pf, "finish_open_round", lambda rows, dev, why: done.append(why))
    snap = pf.cursor_snapshot()
    pf._check_cursor(snap, "capture")
    assert done == []
    host_rt._cursor.next_layer = 1
    pf._check_cursor(snap, "capture")
    assert done == ["capture"]


# ---------------------------------------------------------------------------------------------------------------------------------
# the runner (no capture: the base constructor is replaced)
# ---------------------------------------------------------------------------------------------------------------------------------
class _Args(types.SimpleNamespace):
    """Resolved server args: a field changes through ``override`` alone (ServerArgs.override)."""

    def override(self, source, **fields):
        self.__dict__.update(fields)


@pytest.fixture
def runner_cls(monkeypatch):
    from flliper.srt.model_executor.runner import prefill_cuda_graph_runner as pcr

    cls = pf._make_runner_class()
    rec = {}

    def fake_init(self, model_runner):
        cfg = model_runner.server_args.cuda_graph_config
        rec["backend"], rec["bs"], rec["active"], rec["live"] = cfg.prefill.backend, list(cfg.prefill.bs), pf._ACTIVE.get(), pf.moe_live()
        if getattr(model_runner.server_args, "enable_memory_saver", None) is not None:
            rec["saver"] = model_runner.server_args.enable_memory_saver
        if rec.get("raise"):
            raise RuntimeError("capture blew up")
        self.model_runner = model_runner
        self.layer_model = types.SimpleNamespace(last_hc_hidden_states=None)
        self.backend = types.SimpleNamespace(replay=lambda key, fb, **kw: (torch.zeros(4, 2), torch.ones(4, 6)))
        self.capture_num_tokens = list(cfg.prefill.bs)
        self.max_num_tokens = max(self.capture_num_tokens)
        self.capture_hidden_mode = "FULL"

    monkeypatch.setattr(pcr.PrefillCudaGraphRunner, "__init__", fake_init)
    # the base eligibility, with its hidden-mode equality (the Form B runner presents the live mode: the body is mode-independent)
    monkeypatch.setattr(pcr.PrefillCudaGraphRunner, "can_run_graph",
                        lambda self, fb: getattr(fb, "capture_hidden_mode", self.capture_hidden_mode) == self.capture_hidden_mode)
    return cls, rec


def _model_runner():
    from flliper.srt.model_executor.cuda_graph_config import Backend, PhaseConfig

    cfg = types.SimpleNamespace(prefill=PhaseConfig(backend=Backend.DISABLED, bs=None))
    return types.SimpleNamespace(server_args=_Args(cuda_graph_config=cfg), eager_runner="EAGER")


def test_repro_formb74_the_memory_saver_does_not_refuse_the_form_b_prefill_graphs(runner_cls):
    """formhp-prefill2-1027, formb69/formb74: 'FORMHP-PFGRAPH FALLBACK eager: ... Breakable CUDA graph is not compatible with
    memory saver mode' -- every prefill ran eager. THIS runner's construction sees the saver off; the server keeps it on."""
    cls, rec = runner_cls
    mr = _model_runner()
    mr.server_args.enable_memory_saver = True
    cls(mr, (64, 128))
    assert rec["saver"] is False and mr.server_args.enable_memory_saver is True
    rec.clear()
    rec["raise"] = True
    with pytest.raises(RuntimeError, match="blew up"):
        cls(mr, (64,))
    assert mr.server_args.enable_memory_saver is True  # restored on a failed capture too


def test_runner_pins_the_breakable_backend_for_its_construction_only(runner_cls):
    from flliper.srt.model_executor.cuda_graph_config import Backend

    cls, rec = runner_cls
    mr = _model_runner()
    r = cls(mr, (64, 128))
    assert rec == dict(backend=Backend.BREAKABLE, bs=[64, 128], active=True, live=False)
    assert mr.server_args.cuda_graph_config.prefill.backend == Backend.DISABLED  # every other runner keeps the profile's
    assert mr.server_args.cuda_graph_config.prefill.bs is None
    assert not pf.active()
    # a body that returned its own pair (DFlash: hidden + aux list) passes through untouched
    out = r.backend.replay("key", None)
    assert isinstance(out, tuple) and r.layer_model.last_hc_hidden_states is None
    # replay of a body _run_forward paired with the hc stream: the hidden states go out, the hc stream goes back on the module
    r._pf_wraps_hc = True
    hs = r.backend.replay("key", None)
    assert hs.shape == (4, 2) and r.layer_model.last_hc_hidden_states.shape == (4, 6)
    rec["raise"] = True
    with pytest.raises(RuntimeError, match="blew up"):
        cls(mr, (64,))
    assert mr.server_args.cuda_graph_config.prefill.backend == Backend.DISABLED and not pf.active()


def test_runner_capture_body_returns_the_hc_stream(runner_cls, monkeypatch):
    from flliper.srt.model_executor.runner import prefill_cuda_graph_runner as pcr

    cls, _ = runner_cls
    r = cls(_model_runner(), (64,))
    hc = torch.ones(3, 6)

    def body(self, fb, n):
        self.layer_model.last_hc_hidden_states = hc
        return torch.zeros(3, 2)

    monkeypatch.setattr(pcr.PrefillCudaGraphRunner, "_run_forward", body)
    out = r._run_forward(None, 3)
    assert isinstance(out, tuple) and out[1] is hc and r._pf_wraps_hc

    r2 = cls(_model_runner(), (64,))
    aux = [torch.zeros(3, 2)]

    def dflash_body(self, fb, n):
        self.layer_model.last_hc_hidden_states = None
        return (torch.zeros(3, 2), aux)

    monkeypatch.setattr(pcr.PrefillCudaGraphRunner, "_run_forward", dflash_body)
    out = r2._run_forward(None, 3)
    assert out[1] is aux and not r2._pf_wraps_hc


def test_runner_eligibility_names_every_eager_reason(runner_cls, caplog):
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    cls, _ = runner_cls
    r = cls(_model_runner(), (64, 128))
    r._pf_ok = {64: "gain +40%"}

    def fb(n, bs=1, mode=ForwardMode.EXTEND):
        return types.SimpleNamespace(input_ids=torch.zeros(n), batch_size=bs, forward_mode=mode)

    assert r._pf_eager_reason(fb(57)) is None
    live_null = fb(57)
    live_null.capture_hidden_mode = "NULL"  # captured FULL, the live prefill asks NULL: still the same body
    assert r._pf_eager_reason(live_null) is None and r.capture_hidden_mode == "FULL"
    assert r._pf_eager_reason(fb(57, bs=2)) == "bs=2"
    assert r._pf_eager_reason(fb(57, mode=ForwardMode.MIXED)).startswith("mode=")
    assert r._pf_eager_reason(fb(129)) == "tokens>bucket"
    assert r._pf_eager_reason(fb(100)) == "bucket 128 off (self-test)"
    r._pf_disabled = "replay raised X"
    assert r._pf_eager_reason(fb(57)).startswith("disabled")
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        assert not r.can_run_graph(fb(57))
    assert "FORMHP-PFGRAPH round=- eager tokens=57 reason=disabled" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        r.can_run_graph(fb(4, mode=ForwardMode.TARGET_VERIFY))  # decode rounds that miss the decode graph: no prefill line
    assert "FORMHP-PFGRAPH" not in caplog.text


def test_build_falls_back_to_eager_by_name(monkeypatch, caplog, host_rt):
    mr = _model_runner()
    monkeypatch.setattr(pf, "pfgraph_blocker", lambda m: None)
    monkeypatch.setattr(pf, "_free_mib", lambda m: 1000.0)

    class Boom:
        def __init__(self, mr, buckets):
            raise RuntimeError("capture refused: whatever")

    monkeypatch.setattr(pf, "_make_runner_class", lambda: Boom)
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        assert pf.build_host_prefill_graph(mr) == "EAGER"
    assert "FORMHP-PFGRAPH FALLBACK eager: the prefill graph capture failed (RuntimeError: capture refused" in caplog.text

    dropped = []

    class AllOff:
        def __init__(self, mr, buckets):
            self._pf_ok = {}
            self._pf_report = [{"bucket": 64, "on": False, "why": "no gain"}]
            self.backend = types.SimpleNamespace(cleanup=lambda: dropped.append(1))

        def selftest(self, gain):
            pass

    monkeypatch.setattr(pf, "_make_runner_class", lambda: AllOff)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        assert pf.build_host_prefill_graph(mr) == "EAGER"
    assert "selftest=FAILED(64: no gain)" in caplog.text and "no bucket passed the self-test" in caplog.text
    assert dropped == [1]

    class SomeOn(AllOff):
        def __init__(self, mr, buckets):
            super().__init__(mr, buckets)
            self._pf_ok = {96: "gain +35%"}

    monkeypatch.setattr(pf, "_make_runner_class", lambda: SomeOn)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        r = pf.build_host_prefill_graph(mr)
    assert isinstance(r, SomeOn)
    # nemochonk-1219 (p3): the buckets the self-test turned off are given back (captured again without them); the plan's post stays
    # the configured set's -- 462: formhp-placeregress-1027 (512 rows x 43 x 20 KiB + 32), was 192
    assert "FORMHP-PFGRAPH TRIM buckets [64, 96, 128, 192, 256, 384, 512] -> [96]" in caplog.text
    assert "FORMHP-PFGRAPH captured buckets=[96] on=[96] pool_mib=0.0 booked_mib=462" in caplog.text
    assert "selftest=PARTIAL(64: no gain)" in caplog.text


def test_blocker_names_why(host_rt, monkeypatch):
    mr = types.SimpleNamespace(is_draft_worker=False, pp_size=1, model=object())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert "no Form B prefill-graph seams" in pf.pfgraph_blocker(mr)   # nemochonk-1219 (p2): a model declares them (formhp_pfgraph_seams)
    assert pf.pfgraph_blocker(types.SimpleNamespace(is_draft_worker=True)) == "draft runner"
    monkeypatch.setenv("FLLIPER_FORMHP_PFGRAPH", "0")
    assert "FLLIPER_FORMHP_PFGRAPH=0" in pf.pfgraph_blocker(mr)
    monkeypatch.setenv("FLLIPER_FORMHP_PFGRAPH", "1")
    host_rt.graph = None
    assert "no Form B host graph runtime" in pf.pfgraph_blocker(mr)


# ---------------------------------------------------------------------------------------------------------------------------------
# review follow-ups: live fields on the static batch, the self-test's window and outputs, bucket floor, slot state
# ---------------------------------------------------------------------------------------------------------------------------------
def test_static_batch_takes_the_live_fields_it_dropped():
    import dataclasses

    @dataclasses.dataclass
    class FB:
        input_ids: object = None
        positions: object = None
        pdflip_turn_tracks: object = None
        _original_forward_mode: object = None
        seq_lens: object = None

    live = FB(input_ids="LIVE_IDS", positions="LIVE_POS", pdflip_turn_tracks="TURN", _original_forward_mode="MODE", seq_lens="L")
    static = FB(input_ids="SLOT", positions=None, seq_lens="S")
    assert pf.carry_live_fields(live, static) == 2
    assert (static.pdflip_turn_tracks, static._original_forward_mode) == ("TURN", "MODE")
    assert static.input_ids == "SLOT" and static.positions is None and static.seq_lens == "S"  # graph slots / set fields stay


def test_selftest_window_sees_rows_ids_weights_and_the_shared_expert():
    h = torch.randn(5, 4)
    ids = torch.tensor([[1, 2]] * 5, dtype=torch.int32)
    w = torch.full((5, 2), 0.5)
    sh = torch.ones(5, 4)
    a = pf.moe_standin(0, h, ids, w, shared_out=sh)
    b = pf.moe_standin(0, h, ids, w, shared_fn=lambda: sh)  # the eager window's late-shared thunk: same result
    assert torch.equal(a, b)
    assert not torch.equal(a, pf.moe_standin(0, h, ids, w))
    assert not torch.equal(a, pf.moe_standin(0, h, ids, w * 2, shared_out=sh))
    assert not torch.equal(a, pf.moe_standin(0, h, ids + 1, w, shared_out=sh))


def test_body_outputs_hidden_hc_or_dflash_aux():
    h, hc, aux = torch.zeros(3, 2), torch.ones(3, 8), [torch.ones(3, 2), torch.ones(3, 2)]
    assert [t.shape[1] for t in pf.body_tensors(h, hc)] == [2, 8]
    assert len(pf.body_tensors(h, None)) == 1
    assert len(pf.body_tensors((h, aux), None)) == 3
    ok, why, rels = pf.compare_lists(pf.body_tensors(h, hc), pf.body_tensors(h.clone(), hc + 5))
    assert not ok and why.startswith("output 1") and rels[0] == 0.0
    assert not pf.compare_lists([h], [h, hc])[0]


def test_buckets_not_above_the_door_window_are_dropped(monkeypatch, caplog, host_rt):
    monkeypatch.setattr(pf, "pfgraph_blocker", lambda m: None)
    monkeypatch.setattr(pf, "_free_mib", lambda m: 0.0)
    monkeypatch.setenv("FLLIPER_FORMHP_PFGRAPH_BUCKETS", "32,48,64")
    host_rt.graph.max_rows = 48
    seen = {}

    class R:
        def __init__(self, mr, buckets):
            seen["buckets"] = tuple(buckets)
            self._pf_ok = {64: "gain"}
            self._pf_report = [{"bucket": 64, "on": True}]

        def selftest(self, gain):
            pass

    monkeypatch.setattr(pf, "_make_runner_class", lambda: R)
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        pf.build_host_prefill_graph(_model_runner())
    assert seen["buckets"] == (64,)
    assert "buckets [32, 48] dropped: not above the 48-row door window" in caplog.text
    assert "--cuda-graph-backend-prefill=disabled stays in force for every other runner" in caplog.text
    host_rt.graph.max_rows = 64
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        assert pf.build_host_prefill_graph(_model_runner()) == "EAGER"
    assert "no bucket above the 64-row door window" in caplog.text


def test_selftest_installs_the_window_on_both_sides_and_a_failed_prefix_case_turns_all_off(runner_cls, host_rt, monkeypatch):
    cls, _ = runner_cls
    r = cls(_model_runner(), (64, 96))
    cases = []

    def case(self, bucket, rows, prefix, gain_min):
        assert host_rt.graph.moe_forward is pf.moe_standin  # the self-test window, never the live one
        cases.append((bucket, rows, prefix, gain_min is not None))
        if prefix:
            return {"bucket": bucket, "rows": rows, "prefix": prefix, "on": False, "why": "numerics: output 0: rel_l2 0.9 > 0.05"}
        return {"bucket": bucket, "rows": rows, "prefix": 0, "on": True, "why": "gain +40%"}

    monkeypatch.setattr(cls, "_pf_selftest_case", case)
    r.selftest(0.1, prefix_len=128)
    # nemochonk-1220 (k27): the prefix run goes through the runner's static buffers -- at most its largest bucket (96 here)
    assert cases == [(64, 56, 0, True), (96, 84, 0, True), (64, 56, 96, False)]
    assert r._pf_ok == {} and all(not rep["on"] for rep in r._pf_report)
    assert "prefix case failed" in r._pf_report[0]["why"]
    assert host_rt.graph.moe_forward.__func__ is _Graph.moe_forward  # removed again

    r2 = cls(_model_runner(), (64,))
    monkeypatch.setattr(cls, "_pf_selftest_case",
                        lambda self, b, rows, prefix, g: {"bucket": b, "rows": rows, "prefix": prefix, "on": True, "why": "ok"})
    r2.selftest(0.1)
    assert r2._pf_ok == {64: "ok"}

    def boom(self, b, rows, prefix, g):
        raise RuntimeError("cuda says no")

    r3 = cls(_model_runner(), (64,))
    monkeypatch.setattr(cls, "_pf_selftest_case", boom)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    r3.selftest(0.1)
    assert r3._pf_ok == {} and "self-test raised RuntimeError" in r3._pf_report[0]["why"]


def test_slot_state_snapshots_through_the_pool_copy_and_restores_the_original():
    class MP:
        def __init__(self):
            self.state = torch.tensor([1.0])

        def get_cpu_copy(self, idx):
            return self.state.clone()

        def load_cpu_copy(self, copy, idx):
            self.state = copy.clone()

    mp = MP()
    pool = types.SimpleNamespace(req_index_to_mamba_index_mapping=torch.zeros(4, dtype=torch.int64), mamba_pool=mp,
                                 get_mamba_indices=lambda i: i, translate_mamba_indices=lambda i: i)
    st = pf._SlotState(pool, 0, "cpu", None)
    mp.state = torch.tensor([2.0])  # the prefix forward wrote the slot
    st.save()
    mp.state = torch.tensor([3.0])  # a run changed it
    st.load()
    assert float(mp.state) == 2.0
    st.restore_original()
    assert float(mp.state) == 1.0


# ---------------------------------------------------------------------------------------------------------------------------------
# formhp-prefill2-1027: formb76 -- self-test failure -> the decode replay's drain must see the window state from before the build
# ---------------------------------------------------------------------------------------------------------------------------------
def _real_window_state(g):
    from flliper.srt.formhp_graph_window import GraphState, GraphStats

    g.state = GraphState("cpu")
    g.stats = GraphStats(4, 16, g.state)
    return g


def test_repro_formb76_a_failed_build_leaves_no_window_state_for_the_decode_drain(monkeypatch, caplog, host_rt):
    """formb76: the prefill build captured, every self-test bucket failed, FALLBACK eager -- and the first decode replay
    drained "158400 router id(s) outside 0..511". Here the build's capture pollutes the decode window's counters and fails; after the
    fall-back the counters, the device words and the pending snapshot are as before, so the decode drain reads err=0."""
    g = _real_window_state(host_rt.graph)
    g.stats.err.fill_(0)
    g.state.set_round(42)
    monkeypatch.setattr(pf, "pfgraph_blocker", lambda m: None)
    monkeypatch.setattr(pf, "_free_mib", lambda m: 1000.0)
    dropped = []

    class Polluting:
        def __init__(self, mr, buckets):
            g.stats.err.add_(158400)          # what the capture-time dry windows did
            g.stats.cold.fill_(7)
            g.stats.heat.fill_(3)
            g.state.arm_dry()
            g.stats.snapshot_async()          # a snapshot taken inside the build
            self._pf_ok, self._pf_report = {}, []
            self.backend = types.SimpleNamespace(cleanup=lambda: dropped.append(1))

        def selftest(self, gain):
            raise AssertionError("no forward context active")

    monkeypatch.setattr(pf, "_make_runner_class", lambda: Polluting)
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        assert pf.build_host_prefill_graph(_model_runner()) == "EAGER"
    assert dropped == [1] and "FALLBACK eager" in caplog.text and "restored" in caplog.text
    assert int(g.stats.err[0]) == 0 and int(g.stats.cold.sum()) == 0 and int(g.stats.heat.sum()) == 0
    assert g.state.round_value() == 42 and not g.state.dry
    assert g.stats.read(force=True) is None  # the build's snapshot is never drained
    # the decode replay: its own snapshot, then the drain's read
    g.stats.snapshot_async()
    assert g.stats.read(force=True)["err"] == 0


def test_a_successful_build_also_restores_the_window_state(monkeypatch, host_rt):
    g = _real_window_state(host_rt.graph)
    monkeypatch.setattr(pf, "pfgraph_blocker", lambda m: None)
    monkeypatch.setattr(pf, "_free_mib", lambda m: 0.0)

    class Ok:
        def __init__(self, mr, buckets):
            g.stats.err.add_(5)
            self._pf_ok, self._pf_report = {64: "gain"}, [{"bucket": 64, "on": True}]

        def selftest(self, gain):
            g.stats.heat.add_(1)

    monkeypatch.setattr(pf, "_make_runner_class", lambda: Ok)
    assert isinstance(pf.build_host_prefill_graph(_model_runner()), Ok)
    assert int(g.stats.err[0]) == 0 and int(g.stats.heat.sum()) == 0


def test_selftest_case_runs_inside_a_forward_context(runner_cls, monkeypatch):
    """formb76: every bucket 'self-test raised AssertionError: no forward context active'."""
    from flliper.srt.model_executor import forward_context as fc

    cls, _ = runner_cls
    mr = _model_runner()
    mr.attn_backend = "ATTN"
    r = cls(mr, (64,))
    seen = []

    def case(self, bucket, rows, prefix, gain_min):
        seen.append(fc.get_forward_context().attn_backend)
        return {"bucket": bucket, "on": True, "why": "ok"}

    monkeypatch.setattr(type(r), "_pf_selftest_case", case)
    assert r._pf_guarded_case(64, 56, 0, 0.1)["on"] and seen == ["ATTN"]
    assert not fc.has_forward_context()  # closed again


def test_the_prefill_graphs_capture_into_their_own_pool(monkeypatch):
    from flliper.srt.runtime_context import current_lane_id, get_resources

    pools = get_resources().graph_memory_pool
    key = current_lane_id()
    old = pools.get(key)
    pools[key] = "DECODE_POOL"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: "PREFILL_POOL")
    try:
        with pf._own_graph_pool() as gp:
            assert gp.active and pools[key] == "PREFILL_POOL"
        assert pools[key] == "DECODE_POOL"
        with pytest.raises(RuntimeError):  # restored on a failed capture too
            with pf._own_graph_pool():
                raise RuntimeError("capture failed")
        assert pools[key] == "DECODE_POOL"
    finally:
        if old is None:
            pools.pop(key, None)
        else:
            pools[key] = old


class _MambaPool:
    def __init__(self):
        self.state = torch.arange(6.0)

    def get_cpu_copy(self, idx):
        return self.state.clone()

    def load_cpu_copy(self, copy, idx):
        self.state.copy_(copy)


class _ReqPool:
    def __init__(self):
        self.req_index_to_mamba_index_mapping = torch.zeros(4, dtype=torch.int64)
        self.mamba_pool = _MambaPool()

    def get_mamba_indices(self, idx):
        return idx

    def translate_mamba_indices(self, slot):
        return slot


def test_repro_formb77_selftest_replay_writes_slot0_and_kv_page0_and_the_decode_drain_sees_none_of_it(monkeypatch, caplog, host_rt):
    """formb77: the self-test REPLAYS ran (non-finite), FALLBACK eager, and the decode drain raised 158400 again. The
    capture / warm-up / self-test forwards write what their dummy request uses -- request slot 0's recurrent state and KV page 0 --
    and the decode capture's dummies and padded decode rows read exactly that. A build that writes non-finite values there (and
    into the window counters) and fails leaves all of it as before the build."""
    g = _real_window_state(host_rt.graph)
    rp = _ReqPool()
    k0 = torch.arange(40.0).view(10, 4)  # a KV buffer: size 8 + page 2 rows
    v0 = torch.arange(40.0, 80.0).view(10, 4)
    kv = types.SimpleNamespace(page_size=2, size=8, k_buffer=[k0], v_buffer=[v0], small=torch.zeros(3))
    mr = _model_runner()
    mr.req_to_token_pool, mr.token_to_kv_pool, mr.device = rp, kv, "cpu"
    mr.model = types.SimpleNamespace(model=types.SimpleNamespace(layers=[]))
    k_before, v_before, s_before = k0.clone(), v0.clone(), rp.mamba_pool.state.clone()
    monkeypatch.setattr(pf, "pfgraph_blocker", lambda m: None)
    monkeypatch.setattr(pf, "_free_mib", lambda m: 1000.0)

    class ReplayInf:
        def __init__(self, mr_, buckets):
            k0[0:2].fill_(float("inf"))           # capture warm-ups write KV page 0
            rp.mamba_pool.state.fill_(float("nan"))  # and slot 0's recurrent state
            self._pf_ok, self._pf_report = {}, []
            self.backend = types.SimpleNamespace(cleanup=lambda: None)

        def selftest(self, gain):
            v0[1].fill_(float("inf"))             # the replay writes non-finite K/V
            k0[5].fill_(-1.0)                     # a self-test page (freed later: not page 0, not restored)
            g.stats.err.add_(158400)
            self._pf_report = [{"bucket": 64, "on": False, "why": "numerics: output 0: non-finite rows in the replay"}]

    monkeypatch.setattr(pf, "_make_runner_class", lambda: ReplayInf)
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        assert pf.build_host_prefill_graph(mr) == "EAGER"
    assert torch.equal(k0[:2], k_before[:2]) and torch.equal(v0[:2], v_before[:2])
    assert torch.equal(rp.mamba_pool.state, s_before)
    assert float(k0[5, 0]) == -1.0  # only page 0 is the dummies' page
    assert int(g.stats.err[0]) == 0
    g.stats.snapshot_async()
    assert g.stats.read(force=True)["err"] == 0  # the decode replay's drain
    assert "request slot 0 state + 2 KV page-0 tensor(s) written back" in caplog.text


def test_the_form_b_prefill_graph_build_is_deferred_after_the_decode_capture(monkeypatch):
    from flliper.srt.model_executor.model_runner import ModelRunner

    calls = []
    fake = types.SimpleNamespace(_formhp_pf_deferred=True, init_prefill_cuda_graph=lambda: calls.append(fake._formhp_pf_after_decode))
    ModelRunner._formhp_build_deferred_prefill_graph(fake)
    assert calls == [True] and fake._formhp_pf_deferred is False
    ModelRunner._formhp_build_deferred_prefill_graph(fake)  # nothing deferred any more: no second build
    assert calls == [True]


def test_repro_formb78_the_guard_never_leaves_the_decode_window_dry(monkeypatch, caplog, host_rt):
    """formb78: 'decode window words restored (1 changed)', then 146 decode rounds ran on the host alone (the restored
    ABORT word held the DRY sentinel, GraphState.dry said clear -> clear_dry() never wrote, every replay drained DRY); the next eager
    prefill sent round 147's header (seq 7056) to 3080s that expected 48: FormhpHeaderMismatch on both."""
    from flliper.srt.formhp_graph_window import DRY_WORD, ST_ABORT, ST_ROUND

    g = _real_window_state(host_rt.graph)
    g.state.set_round(146)
    g.state.arm_dry()  # the decode capture left the sentinel armed (cleared by the next before_replay)
    assert g.state.dry and int(g.state.d_state[ST_ABORT]) == DRY_WORD
    monkeypatch.setattr(pf, "pfgraph_blocker", lambda m: None)
    monkeypatch.setattr(pf, "_free_mib", lambda m: 1000.0)

    class DryScope:
        def __init__(self, mr, buckets):
            g.state.clear_dry()  # what the build's dry scopes do on their way out
            g.state.arm_dry()
            g.state.clear_dry()
            self._pf_ok, self._pf_report = {}, [{"bucket": 64, "on": False, "why": "numerics"}]
            self.backend = types.SimpleNamespace(cleanup=lambda: None)

        def selftest(self, gain):
            pass

    monkeypatch.setattr(pf, "_make_runner_class", lambda: DryScope)
    assert pf.build_host_prefill_graph(_model_runner()) == "EAGER"
    assert int(g.state.d_state[ST_ABORT]) == 0 and g.state.dry is False  # device word and flag agree: not dry
    assert int(g.state.d_state[ST_ROUND]) == 146


def test_the_guard_keeps_a_real_abort_word(monkeypatch, host_rt):
    from flliper.srt.formhp_graph_window import ST_ABORT

    g = _real_window_state(host_rt.graph)
    real = (0x03 << 56) | 5
    g.state.d_state[ST_ABORT].fill_(real)
    monkeypatch.setattr(pf, "pfgraph_blocker", lambda m: None)
    monkeypatch.setattr(pf, "_free_mib", lambda m: 1000.0)

    class Noop:
        def __init__(self, mr, buckets):
            g.state.d_state[ST_ABORT].fill_(0)
            self._pf_ok, self._pf_report = {}, []
            self.backend = types.SimpleNamespace(cleanup=lambda: None)

        def selftest(self, gain):
            pass

    monkeypatch.setattr(pf, "_make_runner_class", lambda: Noop)
    pf.build_host_prefill_graph(_model_runner())
    assert int(g.state.d_state[ST_ABORT]) == real  # sticky by design


def test_selftest_replay_diagnostic_names_the_first_non_finite_break():
    with pf._diag_scope() as dg:
        pf._diag("attn", 3, "input", torch.ones(2, 2))
        pf._diag("moe", 3, "output", torch.tensor([[1.0, float("inf")]]))
        pf._diag("gdn", 4, "input", torch.tensor([float("nan")]))  # only the first is kept
    assert dg["first"] == "moe@3:output" and not pf._DIAG["on"]
    pf._diag("moe", 9, "input", torch.tensor([float("nan")]))  # off outside the self-test
    assert pf._DIAG["first"] == "moe@3:output"


def test_the_build_never_moves_the_peer_exchange_counters(monkeypatch, caplog, host_rt):
    """formb78: a build must never send a header / flag to the 3080s. The exchange's counters (puts, waits, pulls) and the host's
    round cursor are equal before and after a build that captures, self-tests through the dry break and falls back."""
    host_rt.exchange.stats = {"waits": 7, "pulls": 3, "puts": 11}
    g = _real_window_state(host_rt.graph)
    monkeypatch.setattr(pf, "pfgraph_blocker", lambda m: None)
    monkeypatch.setattr(pf, "_free_mib", lambda m: 1000.0)
    calls = []
    monkeypatch.setattr(host_rt, "moe_forward", lambda *a, **k: calls.append("eager-runtime"), raising=False)

    class DryRun:
        def __init__(self, mr, buckets):
            h = torch.ones(8, 8)
            ids = torch.zeros(8, 2, dtype=torch.int32)
            w = torch.ones(8, 2)
            with pf.pf_scope(moe_live=False):  # a capture-time MoE break
                out = torch.empty_like(h)
                pf._pf_moe_window(h, ids, w, None, out, 0)
            self._pf_ok, self._pf_report = {}, [{"bucket": 64, "on": False, "why": "numerics"}]
            self.backend = types.SimpleNamespace(cleanup=lambda: None)

        def selftest(self, gain):
            pass

    monkeypatch.setattr(pf, "_make_runner_class", lambda: DryRun)
    monkeypatch.setattr(pf, "live_rows", lambda t, ctx=None: int(t.shape[0]))
    monkeypatch.setattr(pf, "_context_forward_batch", lambda: None)
    round0 = host_rt._cursor.round
    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        assert pf.build_host_prefill_graph(_model_runner()) == "EAGER"
    assert host_rt.exchange.stats == {"waits": 7, "pulls": 3, "puts": 11} and host_rt._cursor.round == round0
    assert host_rt.graph.calls == [] and calls == []  # neither the decode window nor the eager runtime ran
    assert "peer exchange untouched by the build" in caplog.text


def test_k27_the_prefix_case_fits_the_buffers_of_a_trimmed_set(runner_cls, host_rt, monkeypatch):
    """nemochonk-1220 (k27): device 20.12. (1-Mio. boot e4e2e99101): after the TRIM the runner held [96] only, the prefix run of 128
    tokens went through its static buffers ("The size of tensor a (96) must match the size of tensor b (128)"), and the failed prefix case
    turned bucket 96 (+14 %) off. The prefix is the largest bucket's rows at most; a full set keeps SELFTEST_PREFIX."""
    cls, _ = runner_cls
    seen = []

    def case(self, bucket, rows, prefix, gain_min):
        seen.append((bucket, rows, prefix))
        top = max(int(b) for b in self.capture_num_tokens)
        if prefix > top:                                   # what the static buffers do with a longer prefix run
            raise RuntimeError(f"The size of tensor a ({top}) must match the size of tensor b ({prefix}) at non-singleton dimension 0")
        return {"bucket": bucket, "rows": rows, "prefix": prefix, "on": True, "why": "ok"}

    monkeypatch.setattr(cls, "_pf_selftest_case", case)
    trimmed = cls(_model_runner(), (96,))
    trimmed.selftest(0.1)
    assert seen == [(96, 84, 0), (96, 84, 96)]
    assert trimmed._pf_ok == {96: "ok"}                    # the bucket that passed stays on
    seen.clear()
    full = cls(_model_runner(), (64, 96, 128, 512))
    full.selftest(0.1)
    assert seen[-1] == (64, 56, pf.SELFTEST_PREFIX)        # a set that holds the prefix: unchanged
    # mutant: the prefix as before (128 into a [96] set) -> the case raises and every bucket goes off
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    seen.clear()
    mutant = cls(_model_runner(), (96,))
    rep = mutant._pf_guarded_case(96, 84, 128, None)
    assert rep["on"] is False and "must match the size of tensor b (128)" in rep["why"]
