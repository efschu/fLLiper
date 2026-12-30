# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1106 §25: FORMHP-GRAPHCLOCK inside a RUN. 230dk bs6 (ecc2544ad): the C++ round engine replays the verify graph, so
the clock's before_replay / after_replay never ran -- 4 GRAPHCLOCK lines in the whole boot, the one in the bs6 window stale
(``marks_stale=5``); dense / host tier / peer wait / door wait of the 5090 were unmeasurable and the load-adjusted +2.5 ms wait on the 5090
could not be split. Now the trace copy rides the RUN program's post ops into a pinned host ring with a stream-ordered round stamp per slot,
and the RUN consumer (``run_lagged``) reads the slot of every ``every``-th protocol round into the same readout."""

from __future__ import annotations

import inspect
import types

import pytest
import torch

from flliper.srt import formhp_graphclock as gc

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _table(layers, start=10_000_000, dense=1_000_000, rtt_peer=500_000, rtt_cpu=300_000):
    import test_formhp_graphclock_1026 as t

    return t._table(layers, start=start, dense=dense, rtt_peer=rtt_peer, rtt_cpu=rtt_cpu)


def _clock(layers=3, every=2, per_line=2):
    lines = []
    clk = gc.FormhpGraphClock(layers, "cpu", every=every, per_line=per_line, rank=0, emit=lines.append)
    n = clk.RUN_RING
    clk._run_ring = {"x": torch.zeros((n,) + tuple(clk.xchg_trace.shape), dtype=torch.int64),
                     "d": torch.zeros((n,) + tuple(clk.door_trace.shape), dtype=torch.int64), "h": None,
                     "st": torch.full((n,), -1, dtype=torch.int64)}
    return clk, lines


def _land(clk, engine_round, X, D):
    """What the engine's post ops do for ``engine_round``: the two D2H into the slot, then the stamp."""
    s = engine_round % clk.RUN_RING
    clk._run_ring["x"][s].copy_(X)
    clk._run_ring["d"][s].copy_(D)
    clk._run_ring["st"][s] = engine_round


def test_run_samples_feed_the_same_readout_every_nth_protocol_round():
    clk, lines = _clock()
    X, D = _table(3)
    for er in range(100, 104):                   # protocol rounds 40..43 -> samples at 40 and 42
        _land(clk, er, X, D)
        clk.run_sample(er, round_no=er - 60)
    assert len(lines) == 1, lines
    kv = gc.parse_clock_line(lines[0])
    assert kv["samples"] == "2" and kv["invalid"] == "0"
    assert kv["dense_ms"] == "2.00/2.00" and kv["peer_rtt_layer_us"] == "500.0/500.0"
    assert kv["span_src"] == "run_moe_span" and kv["run_samples"] == "2/2" and kv["run_torn"] == "0"
    assert kv["span_ms"] == kv["moe_span_ms"]    # no event pair around an engine replay: the MoE span stands for it


def test_a_slot_whose_stamp_names_another_round_is_refused():
    clk, lines = _clock(per_line=1)
    X, D = _table(3)
    _land(clk, 100, X, D)
    clk._run_ring["st"][100 % clk.RUN_RING] = 84  # an older round's slot (the copy of round 100 has not landed)
    assert clk.run_sample(100, round_no=40) is not None   # per_line=1: the refusal itself closes a line
    kv = gc.parse_clock_line(lines[0])
    assert kv["samples"] == "0" and kv["invalid"] == "1" and kv["run_torn"] == "1"


def test_without_a_ring_the_sample_is_a_no_op():
    clk = gc.FormhpGraphClock(3, "cpu", every=1, per_line=1, rank=0, emit=lambda ln: None)
    assert clk.run_sample(100, round_no=40) is None and clk._run_samples == 0


def test_engine_ops_copy_every_table_into_its_ring_slot_then_stamp_the_round():
    from flliper.srt.speculative import formhp_round_loop as rl

    clk, _ = _clock()
    clk.cuda = True                              # the op list only (no allocation: the ring exists)
    ops, keep = clk.run_engine_ops()
    names = [o.name for o in ops]
    assert names == ["gclk.run.x", "gclk.run.d", "gclk.run.stamp"]
    nb = clk.xchg_trace.numel() * 8
    x, st = ops[0], ops[-1]
    assert x.kind == rl.OP_D2H and x.flags & rl.F_RING_A and x.ring_stride == nb and x.user == clk.RUN_RING and x.n == nb
    assert x.a == clk._run_ring["x"].data_ptr() and x.b == clk.xchg_trace.data_ptr()
    assert st.kind == rl.OP_WRITE64 and st.flags & rl.F_ROUND_VALUE and st.flags & rl.F_RING_A and st.ring_stride == 8 and st.b == 0
    assert keep == [clk._run_ring]


def test_a_cpu_clock_has_no_engine_ops():
    clk = gc.FormhpGraphClock(3, "cpu", every=1, per_line=1, rank=0, emit=lambda ln: None)
    with pytest.raises(ValueError):
        clk.run_engine_ops()


def test_the_run_plan_carries_the_clock_ops_and_run_lagged_samples(monkeypatch):
    from flliper.srt import formhp_graph_window as gw

    seen = []

    class Clk:
        def run_engine_ops(self):
            return ["op"], ["buf"]

        def run_sample(self, er, rno):
            seen.append((er, rno))

    g = gw.FormhpGraphRuntime.__new__(gw.FormhpGraphRuntime)
    g.clock = Clk()
    g._wl_tried = True
    g._wl = types.SimpleNamespace(engine_ops_pre=lambda *a: ["pre"], engine_ops_post=lambda: ["post"], replay_event=None)
    g.window = types.SimpleNamespace(zc=None)
    plan = g.run_plan(0, 0, 4)
    assert plan["post"] == ["post", "op"] and "buf" in plan["keep"] and plan["clock_ring"] is True
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_GRAPHCLOCK", "0")
    assert g.run_plan(0, 0, 4)["clock_ring"] is False
    src = inspect.getsource(gw.FormhpGraphRuntime.run_lagged)
    assert "self.clock.run_sample(int(er), int(cur.round) - 1)" in src and 'er = plan.get("engine_round")' in src


def test_the_rings_consumer_passes_the_engine_round():
    from flliper.srt.speculative import formhp_df_run as dfr

    assert 'cur.plan["engine_round"] = int(out.round)' in inspect.getsource(dfr.DfRun.result)


def test_run_only_samples_do_not_feed_the_tuner_a_window_span(monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_tune as st

    got = []
    monkeypatch.setattr(st, "publish_clock", lambda d: got.append(d))
    clk, lines = _clock()
    X, D = _table(3)
    for er in (100, 102):
        _land(clk, er, X, D)
        clk.run_sample(er, round_no=er - 60)
    assert lines and not got


# -- §25 (2): the lead search's sampling key (230dk under agent load: 380 key_unarmed + 132 no_chain rounds outside the RUN) ------------
def _samp_batch(tensors=True):
    t = (lambda v: torch.tensor([v])) if tensors else (lambda v: v)
    si = types.SimpleNamespace(is_all_greedy=False, need_top_k_sampling=False, need_top_p_sampling=False, need_min_p_sampling=False,
                               temperatures=t(0.7), top_ks=t(1 << 30), top_ps=t(1.0), min_ps=t(0.0))
    return types.SimpleNamespace(sampling_info=si, spec_info=types.SimpleNamespace(max_top_k=1 << 30, uniform_top_k_value=1 << 30),
                                 reqs=[object()])


def test_the_lead_search_uses_the_tails_selacc_sampling_key(monkeypatch):
    from flliper.srt.speculative import formhp_df_run as dfr

    monkeypatch.delenv("FLLIPER_FORMHP_SELACC_FAMILY", raising=False)
    assert dfr._sampling_flags(types.SimpleNamespace(sampling_info=types.SimpleNamespace(is_all_greedy=True))) is None
    assert dfr._sampling_flags(_samp_batch()) == ("selacc",)
    assert dfr._sampling_flags(_samp_batch(tensors=False)) == (False, False, False, 1 << 30, 1 << 30)   # no tensors: the legacy key
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_FAMILY", "0")
    assert dfr._sampling_flags(_samp_batch()) == (False, False, False, 1 << 30, 1 << 30)


def test_a_sampling_batch_change_finds_the_armed_selacc_key_with_its_lead_span(monkeypatch):
    from flliper.srt.speculative import formhp_df_run as dfr

    monkeypatch.delenv("FLLIPER_FORMHP_SELACC_FAMILY", raising=False)
    try:
        from flliper.srt.speculative import dflash_worker_v2 as dw

        monkeypatch.setattr(dw, "_verify_adjust_noop", lambda si: True)
    except Exception:  # noqa: BLE001 -- the lead search then skips that check itself
        pass
    st = dfr.DfRun.__new__(dfr.DfRun)
    st.w = types.SimpleNamespace(_draft_chain=types.SimpleNamespace(mode="armed"))
    te = types.SimpleNamespace(state="armed", lead={"i0": 0}, program=object(), outs=object())
    ct = types.SimpleNamespace(entries={(1, 0, 0, False, ("selacc",)): te})
    de = types.SimpleNamespace(state="pass")
    dff = types.SimpleNamespace(entries={(1, "p"): de})
    got = st._lead_keys(_samp_batch(), ct, dff, 1)
    assert not isinstance(got, str), got
    assert got[1] == (1, 0, 0, False, ("selacc",)) and got[2] is te and got[3] is de
