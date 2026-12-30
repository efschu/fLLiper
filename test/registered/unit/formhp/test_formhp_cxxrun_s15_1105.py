# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1105 §15 (the key space exploded -- bs x sampling tuple x narrow; 230dc ran 83 CXXWARM phases):
NARROW AS DATA. While adaptive-K chooses widths, every window takes the masked accept form -- the greedy accept reads the block through
the row mask, the sampling accepts get the widths tensor, the mask is filled back to ones after the accept. A wide window is the same form
on a mask of ones: identical tokens. Narrow and wide rounds share ONE recorded tail key."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_verify_rowmask as rowmask  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

BLOCK = 8


def _arm(rows=64):
    return rowmask.RowMaskArm(BLOCK, masks=[torch.ones(rows, dtype=torch.int8), torch.ones(rows, dtype=torch.int8)])


def _rt(monkeypatch, masked=True):
    from flliper.srt.speculative import formhp_adaptive_k_rt as akrt

    monkeypatch.setenv("FLLIPER_FORMHP_AK_MASKED_FORM", "1" if masked else "0")
    rt = akrt.AdaptiveKRuntime.__new__(akrt.AdaptiveKRuntime)
    rt.block, rt.arm, rt.narrowed, rt.masked = BLOCK, _arm(), False, False
    rt._masked_on = masked
    rt.device = torch.device("cpu")
    return rt


def test_the_wide_masked_accept_is_the_plain_accept_bit_for_bit():
    """Greedy: the block read through an all-ones mask is the block. Sampling: the chain kernel with verify_lens = block is the full chain."""
    from flliper.srt.speculative import formhp_adaptive_k_rt as akrt

    rt = akrt.AdaptiveKRuntime.__new__(akrt.AdaptiveKRuntime)
    rt.block, rt.arm = BLOCK, _arm()
    cand = torch.randint(0, 900, (3, BLOCK))
    assert torch.equal(rt.accept_candidates(cand, 3), cand)
    assert rt.widths_tensor(3).tolist() == [BLOCK] * 3


def test_chain_kernel_with_full_verify_lens_equals_no_verify_lens():
    from flliper.srt.speculative import reject_sampling as rs

    g = torch.Generator().manual_seed(7)
    bs, V = 3, 50
    cand = torch.randint(0, V, (bs, BLOCK), generator=g)
    tp = torch.softmax(torch.randn(bs, BLOCK, V, generator=g), -1)
    dp = torch.softmax(torch.randn(bs, BLOCK - 1, V, generator=g), -1)
    uni = torch.rand(bs, BLOCK - 1, generator=g)
    unif = torch.rand(bs, generator=g)

    def run(vl):
        idx = torch.arange(bs * BLOCK).view(bs, BLOCK)
        nxt = torch.arange(1, BLOCK + 1).unsqueeze(0).expand(bs, -1).clone()
        nxt[:, -1] = -1
        sib = torch.full((bs, BLOCK), -1)
        pred = torch.zeros(bs * BLOCK, dtype=torch.int32)
        ai = torch.zeros(bs, BLOCK, dtype=torch.int32)
        an = torch.zeros(bs, dtype=torch.int32)
        rs.chain_speculative_sampling_triton(predicts=pred, accept_index=ai, accept_token_num=an, candidates=cand, retrive_index=idx,
                                             retrive_next_token=nxt, retrive_next_sibling=sib, uniform_samples=uni,
                                             uniform_samples_for_final_sampling=unif, target_probs=tp, draft_probs=dp, threshold_single=1.0,
                                             threshold_acc=1.0, deterministic=True, verify_lens=vl)
        return pred, ai, an

    a = run(None)
    b = run(torch.full((bs,), BLOCK, dtype=torch.int64))
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    c = run(torch.tensor([3, BLOCK, 2]))  # a narrowed row really ends earlier (the form is not a no-op)
    assert int(c[2][0]) <= 2 and int(c[2][2]) <= 1


def test_the_masked_form_fills_the_mask_every_round_and_clamps(monkeypatch):
    rt = _rt(monkeypatch)
    rt.masked = True
    rt.arm.masks[0][:4] = 0  # a mask left over (a narrowed window's)
    out = torch.tensor([[5, -1, 7]])
    rt.after_accept(out)
    assert out.min() >= 0 and all(int(m.min()) == 1 for m in rt.arm.masks)  # filled although ``armed`` is False (the recorded form)
    rt2 = _rt(monkeypatch, masked=False)
    rt2.arm.masks[0][:4] = 0
    rt2.after_accept(torch.tensor([[1, 2]]))
    assert int(rt2.arm.masks[0].min()) == 0  # the per-round form: no fill without an armed mask (unchanged)


def test_widths_now_gives_full_widths_for_a_wide_masked_round(monkeypatch):
    rt = _rt(monkeypatch)
    rt.masked = True
    assert rt.widths_now(3, None) == [BLOCK] * 3 and rt.widths_now(2, [4, 8]) == [4, 8]
    rt.masked = False
    assert rt.widths_now(3, None) is None


def _tail_key(ak_widths):
    from flliper.srt.speculative import formhp_cxx_tail as ct

    t = ct.CxxTail(types.SimpleNamespace(block_size=BLOCK))
    w = types.SimpleNamespace(_solo_is_shadow=False, _draft_chain=types.SimpleNamespace(mode="armed"), _selector_sample=None,
                              _solo_pool_mapper=types.SimpleNamespace(sync_free=True))
    w.__dict__["_accept_tail_mode"] = True
    t.w = w
    b = types.SimpleNamespace(has_grammar=False, return_logprob=False, return_hidden_states=False, mamba_track_indices=None)
    c = types.SimpleNamespace(batch=b, bs=2, sampling_info=None, grammar_vocab_mask=None, vocab_target_predict=None, ak_widths=ak_widths,
                              seq_lens_cpu_ready=object(), logits_output=types.SimpleNamespace(next_token_logits=torch.zeros(1)))
    return t._key(c)


def test_narrow_and_wide_rounds_of_the_masked_form_are_one_key():
    k_wide, _ = _tail_key([BLOCK, BLOCK])
    k_narrow, _ = _tail_key([4, 6])
    assert k_wide == k_narrow and k_wide[3] is True


def test_a_wide_run_of_the_masked_key_arms_nothing(monkeypatch):
    from flliper.srt.speculative import formhp_df_run as dfr

    run = dfr.DfRun.__new__(dfr.DfRun)
    run.w = types.SimpleNamespace()
    run.w.__dict__["_cxxrun_ak"] = [BLOCK, BLOCK]
    rt = types.SimpleNamespace(arm=_arm())
    run.ak_fn = lambda: rt
    got = run._ak_ops(2, BLOCK)
    assert not isinstance(got, str) and got[0] == []
    run.w.__dict__["_cxxrun_ak"] = [4, BLOCK]
    got = run._ak_ops(2, BLOCK)
    assert len(got[0]) == 2  # a narrowed run arms both masks per round


def test_cxxwarm_has_no_narrow_phases_in_the_masked_form(monkeypatch):
    from flliper.srt import formhp_cxxwarm as cw

    monkeypatch.delenv("FLLIPER_FORMHP_AK_MASKED_FORM", raising=False)
    names = [p.name for p in cw.plan(6, 2048, 8, 16384)]
    assert not any(n.startswith("narrow") for n in names) and "growbs-narrow-bs6" in names
    b3 = [n for n in names if n.endswith("-bs3")]
    assert b3[:2] == ["greedy-bs3", "default-bs3"] and all(n.startswith(("var", "penalty")) for n in b3[2:])  # the rest: selacc variants (§15b), the rounds with a penalty


# ---------------------------------------------------------------------------------------------------------------------------------
# §15 program slots (230dc: ``no_slot`` 70x; the tail counted its ids up to 64 through the prep 40..51 and RUN 52..63 ranges)
# ---------------------------------------------------------------------------------------------------------------------------------
def test_tail_program_ids_stay_in_their_range_and_dead_keys_give_theirs_back():
    from flliper.srt.speculative import formhp_cxx_tail as ct

    t = ct.CxxTail(types.SimpleNamespace(block_size=BLOCK))
    t.engine = None
    ids = []
    for i in range(ct.TAIL_PID_END):
        e = ct.Entry((i % 6 + 1, True, 256, False, ("k", i)))
        e.pid = t._alloc_pid(e)
        t.entries[e.key] = e
        ids.append(e.pid)
    assert ids == list(range(ct.TAIL_PID_END)) and t._alloc_pid(ct.Entry(("x",))) == -1  # never into the prep range (40)
    victim = t.entries[(3, True, 256, False, ("k", 2))]
    victim.state = "dead"
    t._drop_program(victim)
    assert victim.pid == -1 and t._alloc_pid(ct.Entry(("y",))) == 2  # the dead key's slot is recycled
    from flliper.srt.speculative import formhp_df_full as dff

    assert ct.TAIL_PID_END <= dff.PREP_PID_BEGIN


def test_run_slots_are_recycled_least_recently_started_first(monkeypatch, caplog):
    import logging

    from flliper.srt.speculative import formhp_df_run as dfr
    from flliper.srt.speculative import formhp_round_run as rrun

    caplog.set_level(logging.INFO)

    class Drv:
        disabled = None

        def __init__(self, *a, **k):
            pass

    monkeypatch.setattr(rrun, "RunDriver", Drv)
    run = dfr.DfRun.__new__(dfr.DfRun)
    run.entries, run.counts, run._said, run.cur, run.offers = {}, {}, set(), None, 0
    run._next_pid, run.lag, run.grant = dfr.RUN_PID_BEGIN, 2, 12
    ct = types.SimpleNamespace(engine=object(), ring=types.SimpleNamespace(ring=8), rank=0)
    n = dfr.RUN_PID_END - dfr.RUN_PID_BEGIN
    for i in range(n):
        run.offers = i
        ent = run._entry(("k", i), 2, BLOCK, ct)
        assert not isinstance(ent, str)
        ent.last_used = i + 1  # review M4: the offer stamps an entry when its RUN STARTS (after every refusal)
    run.offers = 100
    run._entry(("k", 0), 2, BLOCK, ct).last_used = 101  # key 0 started again: the least recent is now key 1
    got = run._entry(("new",), 2, BLOCK, ct)
    assert not isinstance(got, str) and got.pid == dfr.RUN_PID_BEGIN + 1 and ("k", 1) not in run.entries
    assert run.counts["slot_recycled"] == 1 and any("stage=run slot recycled n=1" in m for m in caplog.messages)


def test_the_worker_hands_the_masked_widths_to_the_tail_and_the_run():
    import inspect

    from flliper.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    src = inspect.getsource(DFlashWorkerV2)
    assert "_ak_widths_key = _ak.widths_now(bs, _ak_widths)" in src
    assert 'self.__dict__["_cxxrun_ak"] = list(_ak_widths_key)' in src and "ak_widths=_ak_widths_key," in src
    assert 'if _ak_widths is not None or (_ak is not None and getattr(_ak, "masked", False)):' in src


# ---------------------------------------------------------------------------------------------------------------------------------
# §15 SAMPLING AS DATA, design (b): one sampling tail key per bs; the selector accept's flag combinations are VARIANTS of one segment
# family (shared static inputs + output buffers); the recorded launch is switched per batch
# ---------------------------------------------------------------------------------------------------------------------------------
class _CpuGraph:
    def capture(self, body):
        self.body = body
        body()

    def replay(self):
        self.body()


class _GraphHandle:
    """What rr.graph_exec reads: a distinct integer handle per captured graph."""

    _n = [1000]

    def __init__(self):
        _GraphHandle._n[0] += 1
        self.h = _GraphHandle._n[0]


def _seg(monkeypatch):
    from flliper.srt.speculative import formhp_segment_graph as sg

    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_GRAPH", "1")
    return sg.SegmentGraph("selacc", switch_env="FLLIPER_FORMHP_SELACC_GRAPH", graph_cls=_CpuGraph, require_cuda=False, warmup=2)


def _variant_body(var):
    """A body that branches on the HOST variant (as the accept does on the flags): variant k multiplies by k + 2."""

    def body(c, t):
        return ((c * (var[0] + 2) + t).to(torch.int64),)

    return body


def test_variants_share_statics_and_outputs_and_each_replays_its_own_branch(monkeypatch, caplog):
    import logging

    caplog.set_level(logging.INFO)
    seg = _seg(monkeypatch)
    c, t = torch.tensor([1, 2, 3]), torch.tensor([10, 20, 30])
    fam_key = None
    for var in [(0,), (1,), (2,)]:
        body = _variant_body(var)
        got = None
        for _ in range(3):
            got = seg.run(key_extra=("bs3",), staged=[c, t], pinned=[], body=body, eager=lambda b=body: b(c, t), variant=var)
        assert got is not None and torch.equal(got[0], body(c, t)[0]), var  # the self-test capture's result = the eager branch
    fams = list(seg._fams.values())
    assert len(fams) == 1 and len(fams[0].variants) == 3
    ents = [e for e in seg._ents.values() if e.graph is not None]
    assert len(ents) == 3 and all(e.statics is ents[0].statics for e in ents) and all(e.holder[-1][0] is fams[0].outs[0] for e in ents)
    # switching: replay variant 2's graph on the shared statics -> its branch lands in the shared output buffer
    fam_key = ents[0].family
    seg.variant_graph(fam_key, (2,)).replay()
    assert torch.equal(fams[0].outs[0], _variant_body((2,))(c, t)[0])
    seg.variant_graph(fam_key, (0,)).replay()
    assert torch.equal(fams[0].outs[0], _variant_body((0,))(c, t)[0])
    assert sum("new variant" in m for m in caplog.messages) == 2 and sum("captured:" in m for m in caplog.messages) == 2


def test_a_recorded_switchable_launch_and_the_tail_switch(monkeypatch):
    from flliper.srt.speculative import formhp_cxx_tail as ct
    from flliper.srt.speculative import formhp_round_loop as rl
    from flliper.srt.speculative import formhp_round_record as rr

    seg = _seg(monkeypatch)
    c, t = torch.tensor([1, 2]), torch.tensor([5, 6])
    for var in [(0,), (1,)]:
        for _ in range(3):
            seg.run(key_extra=("bs2",), staged=[c, t], pinned=[], body=_variant_body(var), eager=lambda v=var: _variant_body(v)(c, t),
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
        seg.run(key_extra=("bs2",), staged=[c, t], pinned=[], body=_variant_body((0,)), eager=lambda: None, variant=(0,))
    finally:
        rr._TLS.rec = None
    assert rec.switches and rec.switches[0][1][2] == (0,)
    tail = ct.CxxTail(types.SimpleNamespace(block_size=BLOCK))
    tail.engine = None
    e = ct.Entry((2, True, 256, True, ("selacc",)))
    e.rec, e.program, e.pid = rec, rl.Program(ops=[rec.op]), 3
    import flliper.srt.speculative.dflash_worker_v2 as dw

    monkeypatch.setattr(dw, "selacc_variant", lambda si, di: si)
    a0 = rec.op.a
    assert tail.switch_selacc(e, (1,), None) == "" and rec.op.a != a0 and tail.selacc_switches == 1  # the batch's variant (1,)
    assert tail.switch_selacc(e, (1,), None) == "" and tail.selacc_switches == 1                     # unchanged: no re-install
    assert tail.switch_selacc(e, (9,), None) == "selacc_capture"                                    # not captured yet: named refusal


def test_the_sampling_tail_key_has_no_flags_any_more(monkeypatch):
    from flliper.srt.speculative import formhp_cxx_tail as ct

    t = ct.CxxTail(types.SimpleNamespace(block_size=BLOCK))
    t.w = types.SimpleNamespace(_selector_sample=object(), _draft_sampler=types.SimpleNamespace(rng=object()))
    t.w.__dict__["_selacc_seg"] = types.SimpleNamespace(on=True)
    from flliper.srt.speculative import formhp_round_rng as rrng

    monkeypatch.setattr(rrng, "active", lambda dev: object())

    def ctx(k, p, m, maxk, uni):
        si = types.SimpleNamespace(is_all_greedy=False, need_top_k_sampling=k, need_top_p_sampling=p, need_min_p_sampling=m,
                                   temperatures=torch.ones(2), top_ks=torch.full((2,), maxk), top_ps=torch.ones(2), min_ps=torch.zeros(2))
        return types.SimpleNamespace(sampling_info=si, draft_input=types.SimpleNamespace(max_top_k=maxk, uniform_top_k_value=uni),
                                     batch=types.SimpleNamespace(seq_lens=torch.zeros(2)))

    keys = {t._sampling_key(ctx(*v))[0] for v in [(False, False, False, 1 << 30, 1 << 30), (True, True, False, 20, 20),
                                                  (True, False, False, 40, 40), (False, False, True, 1 << 30, None), (True, True, True, 20, None)]}
    assert keys == {("selacc",)}, keys


def test_the_run_offer_switches_the_variant_or_refuses_by_name():
    """Review T2 (06.11.): the offer RUNS -- it hands switch_selacc the variant input derived from the REQUESTS (not the last
    prepare_for_decode's spec_info) before the chain ops, and a refusal stops it there."""
    import test_formhp_cxxrun_s2b2_1105 as w2

    from flliper.srt.speculative import formhp_df_run as dfr
    from flliper.srt.speculative import formhp_round_loop as rl

    assert "selacc_capture" in dfr.REFUSALS
    w = w2.World(rl.lib())
    try:
        w2._armed(w)
        for r, k in zip(w.reqs, (20, 40)):
            r.sampling_params.top_k = k
        w.batch.spec_info.max_top_k, w.batch.spec_info.uniform_top_k_value = 1, 1  # stale values of another batch
        got, chained = [], []
        real_chain = w.run.chain_ops
        w.run.chain_ops = lambda de, te: chained.append(1) or real_chain(de, te)
        w.ct.switch_selacc = lambda te, si, di: got.append(di) or "selacc_capture"
        assert w.run.offer(w.batch) == "selacc_capture" and not chained
        assert got[0].max_top_k == 40 and got[0].uniform_top_k_value is None
        w.ct.switch_selacc = lambda te, si, di: got.append(di) or ""
        offer = w.run.offer(w.batch)
        assert not isinstance(offer, str) and chained, offer
        w.run.cancel(w.batch)
    finally:
        w.close()
    b = types.SimpleNamespace(reqs=[types.SimpleNamespace(sampling_params=types.SimpleNamespace(top_k=k)) for k in (20, 1, 20)])
    v = dfr._variant_input(b)
    assert v.max_top_k == 20 and v.uniform_top_k_value is None
    b2 = types.SimpleNamespace(reqs=[types.SimpleNamespace(sampling_params=types.SimpleNamespace(top_k=20)) for _ in range(2)])
    assert dfr._variant_input(b2).uniform_top_k_value == 20


def test_cxxwarm_records_one_sampling_key_and_captures_the_variants(monkeypatch):
    from flliper.srt import formhp_cxxwarm as cw

    monkeypatch.delenv("FLLIPER_FORMHP_SELACC_FAMILY", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_AK_MASKED_FORM", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_SWEEP", "0")   # CX1B3: this pins the phase route (one decode phase per variant); the sweep form is pinned in test_formhp_cxxwarm_direkt_b3_1113.py
    ph = cw.plan(6, 2048, 8, 16384)
    b3 = [p for p in ph if p.name.endswith("-bs3")]
    assert [p.name for p in b3][:2] == ["greedy-bs3", "default-bs3"]
    names = {p.name for p in b3}
    for v in ("vartopp", "vartopk20", "vartopk40", "varminp", "vartopk20topp", "vartemp", "varmixgreedy", "varmixall"):
        assert f"{v}-bs3" in names, v
    mix = next(p for p in b3 if p.name == "varmixall-bs3")
    js = cw.payload(mix, 32000)
    assert isinstance(js["sampling_params"], list) and len(js["sampling_params"]) == 3
    assert all(sp["ignore_eos"] and sp["max_new_tokens"] == mix.max_new for sp in js["sampling_params"])
    one = cw.payload(next(p for p in ph if p.name == "vartopk40-bs1"), 32000)
    assert one["sampling_params"]["top_k"] == 40 and one["sampling_params"]["top_p"] == 1.0


def test_the_run_offer_refuses_a_batch_whose_variant_has_no_graph_yet():
    import test_formhp_cxxrun_s2b2_1105 as w2

    from flliper.srt.speculative import formhp_round_loop as rl

    w = w2.World(rl.lib())
    try:
        w2._armed(w)
        calls = []
        w.ct.switch_selacc = lambda te, si, di: calls.append((te, si, di)) or "selacc_capture"
        assert w.run.offer(w.batch) == "selacc_capture" and calls and calls[0][0] is w.te
        w.ct.switch_selacc = lambda te, si, di: ""
        offer = w.run.offer(w.batch)
        assert not isinstance(offer, str), offer
        w.run.cancel(w.batch)
    finally:
        w.close()


def test_the_variant_carries_the_flags_the_top_k_shape_and_the_filter_order():
    from flliper.srt.speculative.dflash_worker_v2 import selacc_variant

    si = lambda k, p, m: types.SimpleNamespace(need_top_k_sampling=k, need_top_p_sampling=p, need_min_p_sampling=m)  # noqa: E731
    di = lambda mk, u: types.SimpleNamespace(max_top_k=mk, uniform_top_k_value=u)  # noqa: E731
    vs = {selacc_variant(si(True, False, False), di(20, 20)), selacc_variant(si(True, False, False), di(40, 40)),
          selacc_variant(si(True, False, False), di(40, None)), selacc_variant(si(True, True, False), di(20, 20)),
          selacc_variant(si(False, False, True), di(1, None)), selacc_variant(si(False, False, False), di(1, None))}
    assert len(vs) == 6  # each one a different graph (host branches / topk shape / uniform masking / filter order)
