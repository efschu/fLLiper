# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1106 §23: the findings of the independent review of §15-§22:
M1 the selacc switch appends each variant graph to the program's keep list once (it grew by one per switch, every RUN install copies it);
M2 a round prepares the prep check only when its bs has a key in ``checking`` (a key of a bs that never returns kept ``pending`` and the
compare buffers alive for good) and a check never holds the round's buffers past the round; M3 no LRU reclaim inside an open RUN (§17's
refresh only reads); M4 the RUN slots' LRU counts starts, not offers; L1 an unreadable top-k is a named refusal, never the last
prepare_for_decode's variant."""

from __future__ import annotations

import types
import weakref

import pytest

torch = pytest.importorskip("torch")

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _w2():
    import test_formhp_cxxrun_s2b2_1105 as w2

    return w2


def test_m1_each_variant_graph_is_kept_once(monkeypatch):
    import test_formhp_cxxrun_s15_1105 as s15

    from flliper.srt.speculative import formhp_cxx_tail as ct
    from flliper.srt.speculative import formhp_round_loop as rl
    from flliper.srt.speculative import formhp_round_record as rr

    seg = s15._seg(monkeypatch)
    c, t = torch.tensor([1, 2]), torch.tensor([5, 6])
    for var in [(0,), (1,)]:
        for _ in range(3):
            seg.run(key_extra=("bs2",), staged=[c, t], pinned=[], body=s15._variant_body(var), eager=lambda v=var: s15._variant_body(v)(c, t),
                    variant=var)
    handles = {}
    monkeypatch.setattr(rr, "graph_exec", lambda g: handles.setdefault(id(g), len(handles) + 7000))

    class Rec:
        def __init__(self):
            self.switches, self.nested_owners = [], []

        def nested(self, graph, name, keep=(), lookup=None, switch=None):
            op = rl.Op(rl.OP_GRAPH, a=rr.graph_exec(graph), name=name)
            self.op = op
            if switch is not None:
                self.switches.append((op, switch))

    rec = Rec()
    rr._TLS.rec = rec
    try:
        seg.run(key_extra=("bs2",), staged=[c, t], pinned=[], body=s15._variant_body((0,)), eager=lambda: None, variant=(0,))
    finally:
        rr._TLS.rec = None
    tail = ct.CxxTail(types.SimpleNamespace(block_size=8))
    tail.engine = None
    e = ct.Entry((2, True, 256, True, ("selacc",)))
    e.rec, e.program, e.pid = rec, rl.Program(ops=[rec.op]), 3
    import flliper.srt.speculative.dflash_worker_v2 as dw

    monkeypatch.setattr(dw, "selacc_variant", lambda si, di: si)
    n0 = len(e.program.keep)
    for _ in range(50):  # greedy / sampling mixes switch nearly every round
        assert tail.switch_selacc(e, (1,), None) == ""
        assert tail.switch_selacc(e, (0,), None) == ""
    assert tail.selacc_switches == 100
    assert len(e.program.keep) <= n0 + 2, len(e.program.keep)  # one entry per variant graph, not one per switch


def _dff_entry(bs, runner="R"):
    from flliper.srt.speculative import formhp_df_full as dff

    e = dff.Entry((bs, 8, f"g{bs}"))
    e.state, e.statics, e.runner = "checking", [torch.zeros(bs, dtype=torch.int64), torch.zeros(bs, dtype=torch.int64)], runner
    return e


def test_m2_only_a_round_of_a_checking_bs_prepares_the_check():
    from flliper.srt.speculative import formhp_df_full as dff

    st = dff.DfFull.__new__(dff.DfFull)
    st.counts, st._said, st.live_now, st.compare_extra = {}, set(), None, []
    st.pending = _dff_entry(5)  # 230de: prep:bs5 recorded in growbs, its bs never comes back in the phases bs1..4
    assert st.checking_for(5) and not st.checking_for(1) and not st.checking_for(4)
    st.pending = None
    assert not st.checking_for(5)


def test_m2_the_check_never_holds_the_rounds_buffers(monkeypatch):
    from flliper.srt.speculative import formhp_df_full as dff

    st = dff.DfFull.__new__(dff.DfFull)
    st.counts, st._said = {}, set()
    st.engine_fn = lambda: object()
    st.live_now, st.compare_extra = None, []
    st.pending = _dff_entry(5)
    buf = torch.zeros(4, dtype=torch.int64)
    ref = weakref.ref(buf)
    st.set_live([torch.zeros(1, dtype=torch.int64), torch.zeros(1, dtype=torch.int64)], [("worker.block_ids", buf)])
    del buf
    st.after_load("R", types.SimpleNamespace(seq_lens=torch.zeros(1, dtype=torch.int64), req_pool_indices=torch.zeros(1, dtype=torch.int64)))
    assert st.compare_extra == [] and st.live_now is None
    assert ref() is None  # the round's buffer is released after the round (no key of its bs checked it)


def test_m2_the_worker_prepares_the_check_only_for_a_checking_bs():
    import inspect

    from flliper.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    src = inspect.getsource(DFlashWorkerV2.forward_batch_generation)
    i = src.index("_dff_pre.set_live(")
    assert "_dff_pre.checking_for(" in src[i - 400:i] and "_dff_pre.pending is not None" not in src


def test_m3_the_refresh_inside_a_run_never_reclaims():
    w2 = _w2()
    from flliper.srt.speculative import formhp_round_loop as rl

    w = w2.World(rl.lib(), mapper_slots=2049)
    try:
        g_ret, g_live = w2._fill_mapper(w.m, 150, 2 * w2.ROWS * w2.BLOCK)
        calls = []
        real = w.m._reclaim
        w.m._reclaim = lambda short: calls.append(short) or real(short)
        need = int(w.m._counters[0]) + 64  # the exact count is short by 64
        gate = types.SimpleNamespace(first_round=100, mapper_lb=0, mapper_per_round=32)
        cur = types.SimpleNamespace(m=w.m, ent=types.SimpleNamespace(driver=types.SimpleNamespace(gate=gate)), per_round=need // (w.run.lag + 1) + 1,
                                    first=100)
        w.run._mapper_refresh(cur, 110)
        assert calls == [] and w.run.counts.get("mapper_refresh_short") == 1  # read only; the run ends on its bound as before
        w.run._mapper_boundary(w.m, need)  # at a boundary with no run open the reclaim still runs
        assert calls, "the offer-side boundary keeps the reclaim"
    finally:
        w.close()


def test_m4_a_refused_offer_does_not_stamp_the_lru():
    w2 = _w2()
    from flliper.srt.speculative import formhp_round_loop as rl

    w = w2.World(rl.lib(), dtype_bonus=torch.int32)  # the chain refuses AFTER _entry created the slot
    try:
        w2._armed(w)
        assert w.run.offer(w.batch) == "chain_dtype"
        assert w.run.offer(w.batch) == "chain_dtype"  # the second refusal finds the existing entry
        ent = next(iter(w.run.entries.values()))
        assert ent.last_used == 0 and ent.starts == 0
    finally:
        w.close()
    w = w2.World(rl.lib())
    try:
        w2._armed(w)
        offer = w.run.offer(w.batch)
        assert not isinstance(offer, str), offer
        ent = next(iter(w.run.entries.values()))
        assert ent.last_used == w.run.offers == 1 and ent.starts == 1
        w.run.cancel(w.batch)
    finally:
        w.close()


def test_l1_an_unreadable_top_k_is_a_named_refusal():
    w2 = _w2()
    from flliper.srt.speculative import formhp_df_run as dfr
    from flliper.srt.speculative import formhp_round_loop as rl

    b = types.SimpleNamespace(reqs=[types.SimpleNamespace(sampling_params=types.SimpleNamespace(top_k=None))],
                              spec_info=types.SimpleNamespace(max_top_k=40, uniform_top_k_value=40))
    assert dfr._variant_input(b) is None  # never the last prepare_for_decode's values
    assert dfr._variant_input(types.SimpleNamespace(reqs=[], spec_info=b.spec_info)) is None
    w = w2.World(rl.lib(), sampling=True)
    try:
        w2._armed(w)
        seen = []
        w.ct.switch_selacc = lambda te, si, di: seen.append(di) or ""
        for r in w.reqs:
            r.sampling_params.top_k = None
        assert w.run.offer(w.batch) == "selacc_capture" and not seen
    finally:
        w.close()
