# SPDX-License-Identifier: Apache-2.0
"""formhp-stagepersist-1103, the fixes after the review of package 1: B1 (the wavefront refused every extend that carried the new
ForwardBatch field), W1 (the capacity booked twice from the second chunk: a credit for a live holder, named UNBOOKED when it fails), W2 (a pass with several requests
makes ONE buffer for the largest capacity), W3 (a thread wavefront gets the named fallback, not K unbooked holders), W4 (outside a model pass scope), W5 (TARGET_VERIFY,
the tick's precheck), G1 (priced >= ran by construction), G2 (one end-length function), G3 (empty holders leave the registry), G4 (remakes counted apart), G6.
CPU only (CUDA_VISIBLE_DEVICES=, TRITON_INTERPRET=1). The harness is the one of test_formhp_stagepersist_1103.py."""

from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["TRITON_INTERPRET"] = "1"

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kvstream as ks  # noqa: E402
from test_formhp_stagepersist_1103 import (  # noqa: E402,F401  (fixtures + the harness)
    CELL, END, PERSIST, PREFIX0, _best_config, _clean, _holder, _L, _Prompt, _run_inside, pool,
)


# ======================================================================================================================================================
# B1 -- the wavefront must know the field (a real ForwardBatch, the real refusals, the real cut)
# ======================================================================================================================================================
def _real_fb(T=10, p=4, end=14, with_end=True):
    from flliper.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

    kw = dict(forward_mode=ForwardMode.EXTEND, batch_size=1, input_ids=torch.arange(T), req_pool_indices=torch.tensor([3]),
              seq_lens=torch.tensor([p + T]), out_cache_loc=torch.arange(100, 100 + T), seq_lens_sum=p + T,
              seq_lens_cpu=torch.tensor([p + T]), positions=torch.arange(p, p + T), extend_num_tokens=T,
              extend_seq_lens=torch.tensor([T]), extend_prefix_lens=torch.tensor([p]), extend_start_loc=torch.tensor([0]),
              extend_prefix_lens_cpu=[p], extend_seq_lens_cpu=[T], rids=["r0"])
    if with_end:
        kw["kvs_end_lens"] = [end]
    return ForwardBatch(**kw)


def _real_fb_multi(lens=(40, 12), pres=(8, 0), ends=(60, 12)):
    from flliper.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

    T = sum(lens)
    bs = len(lens)
    starts = [sum(lens[:i]) for i in range(bs)]
    return ForwardBatch(forward_mode=ForwardMode.EXTEND, batch_size=bs, input_ids=torch.arange(T), req_pool_indices=torch.tensor([7 + i for i in range(bs)]),
                        seq_lens=torch.tensor([p + n for p, n in zip(pres, lens)]), out_cache_loc=torch.arange(1000, 1000 + T),
                        seq_lens_sum=sum(p + n for p, n in zip(pres, lens)), seq_lens_cpu=torch.tensor([p + n for p, n in zip(pres, lens)]),
                        positions=torch.cat([torch.arange(p, p + n) for p, n in zip(pres, lens)]), extend_num_tokens=T,
                        extend_seq_lens=torch.tensor(list(lens)), extend_prefix_lens=torch.tensor(list(pres)), extend_start_loc=torch.tensor(starts),
                        extend_prefix_lens_cpu=list(pres), extend_seq_lens_cpu=list(lens), rids=[f"r{i}" for i in range(bs)], kvs_end_lens=list(ends))


def test_b1_the_wavefront_accepts_a_real_forward_batch_that_carries_kvs_end_lens():
    """Before the fix: batch_refusal -> ``field:kvs_end_lens`` for EVERY Form B extend with the default switch ON -- the wavefront (the 3080 overlap, +33 % pass wall without
    it, formb112) was off, and only the boot log would have said so."""
    from flliper.srt import formhp_pf_overlap as pfo

    assert pfo.batch_refusal(_real_fb(with_end=False)) is None            # the old batch
    assert pfo.batch_refusal(_real_fb()) is None                           # the new field is known
    assert pfo.multi_refusal(_real_fb_multi()) is None


def test_b1_both_children_of_a_one_request_cut_carry_the_end_length():
    from flliper.srt import formhp_pf_overlap as pfo

    a, b = pfo.build_children(_real_fb(T=10, p=4, end=14), 4)
    assert a.kvs_end_lens == [14] and b.kvs_end_lens == [14]
    assert a.rids == ["r0"] and b.rids == ["r0"]


def test_b1_the_multi_request_cut_gives_range_a_the_first_request_alone_and_b_the_whole_list():
    from flliper.srt import formhp_pf_overlap as pfo

    fb = _real_fb_multi(lens=(40, 12), pres=(8, 0), ends=(60, 12))
    a, b = pfo.build_children_multi(fb, 16)
    assert a.kvs_end_lens == [60] and a.rids == ["r0"]                    # A = r0 alone (_PER_REQ_A): index i of every per-request list stays r0's
    assert b.kvs_end_lens == [60, 12] and b.rids == ["r0", "r1"]          # B = the parent's requests


def test_b1_general_every_field_init_new_sets_is_known_to_the_wavefront_or_proven_empty():
    """The class of the defect: a field ``ForwardBatch.init_new`` sets must be in one of the wavefront's lists, else ``batch_refusal`` refuses every non-empty value.
    The fields below are the ones init_new set at b4bd1003e that are in none of them and are empty / default in a Form B text extend (the wavefront ran before this
    change); a NEW field of init_new fails here until it is put in a list (_COPIED / _PER_REQ_A / _TOKEN_FIELDS ...) or proven empty and added below on purpose."""
    import ast
    import inspect

    from flliper.srt import formhp_pf_overlap as pfo
    from flliper.srt.model_executor import forward_batch_info as fbi

    src = inspect.getsource(fbi)
    tree = ast.parse(src)
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "init_new":
            for m in ast.walk(node):
                if isinstance(m, ast.Assign):
                    for t in m.targets:
                        if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "ret":
                            names.add(t.attr)
                if isinstance(m, ast.Call) and getattr(m.func, "id", None) == "cls":
                    names |= {k.arg for k in m.keywords}
    known = set(pfo._TOKEN_FIELDS) | set(pfo._TOKEN_LAST_AXIS) | set(pfo._REWRITTEN) | set(pfo._COPIED) | set(pfo._PARENT_ONLY) | {"pdflip_turn_tracks"}
    known |= set(pfo._DYN_DROPPED)                                              # no field of the class: every range gets its own (FORMHP-DRAFT-TAIL's rows)
    proven_empty = {"dcp_kv_mask", "encoder_cached", "encoder_lens", "encoder_lens_cpu", "encoder_out_cache_loc", "extend_input_logprob_token_ids_gpu", "global_num_tokens_cpu",
                    "global_num_tokens_for_logprob_cpu", "global_num_tokens_for_logprob_gpu", "global_num_tokens_gpu", "input_embeds", "lora_ids", "mm_inputs",
                    "original_global_num_tokens_cpu", "out_cache_loc_dsv4", "replace_embeds", "replace_positions", "spec_info", "tbo_split_seq_index", "token_ids_logprobs",
                    "top_logprobs_nums"}
    assert "kvs_end_lens" in names and "kvs_end_lens" in known
    assert names - known == proven_empty, sorted((names - known) ^ proven_empty)
    assert "kvs_end_lens" in pfo._PER_REQ_A                                  # a per-request list: range A (r0 alone) is sliced like ``rids``


# ======================================================================================================================================================
# W1 -- the credit for a live holder, and the UNBOOKED line when it does not hold
# ======================================================================================================================================================
@pytest.fixture
def kept(monkeypatch):
    """A kept shared pass pool cut on stream 0 (the CPU stream handle), widest pass 10 000 rows, no drop wanted or assumed, the switches at their defaults."""
    from flliper.srt import formhp_pfpool as pp

    monkeypatch.setattr(pp, "on", lambda: True)                      # (on() needs a CUDA torch)
    monkeypatch.setitem(pp._KEPT, "pass", object())
    monkeypatch.setitem(pp._POOL_STREAM, "h", 0)
    monkeypatch.setitem(pp._LEND, "rows_max", 10_000)
    monkeypatch.setitem(pp._DROP, "want", False)
    monkeypatch.setitem(pp._DROP, "assume", False)
    monkeypatch.setattr(ks, "_routes_here", lambda: True)
    yield pp
    pp._KEPT.pop("pass", None)


def _two_chunks(pool):
    p = _Prompt(pool)
    ch = list(p.chunks())
    return p, ch


def test_w1_chunk_two_books_only_the_scratch_when_a_live_holder_of_the_kept_pool_holds_the_capacity(pool, kept):
    p, ch = _two_chunks(pool)
    need1 = p.price(*ch[0])
    p.run_chunk(*ch[0])
    ks.take_staged_peak()                                   # (the pass's staging bytes of chunk 1: read by CHUNK-FIT's _collect before the next pass)
    h = _holder()
    assert h is not None and h.in_pool and h.cap == END
    need2 = p.price(*ch[1])
    full = ks._seq_price_persist(ch[1][0], END - ch[1][0], ch[1][1])
    credited = ks._seq_price_persist(ch[1][0], END - ch[1][0], ch[1][1], credit=True)
    assert need1 >= END * CELL and need2 == credited < full and full - credited == END * CELL
    assert ks._STAGE["priced_credit"] == 1 and ks._STAGE["priced_cap"] == END
    p.run_chunk(*ch[1])
    ran = ks.take_staged_peak()
    assert ks._HSTAT["allocs"] == 1 and ks._HSTAT["unbooked"] == 0
    assert need2 >= ran and "UNDER-PRICED" not in ks.staging_line(need2, ran)


@pytest.mark.parametrize("what", ["no_holder", "drop_wanted", "drop_assumed", "wider_than_lend", "other_stream", "smaller_capacity", "not_in_pool", "in_use", "no_kept_pool",
                                  "pool_passes_off", "pending_release"])
def test_w1_every_condition_of_the_credit_is_needed(pool, kept, monkeypatch, what):
    """Each of these books the capacity IN FULL (the safe direction)."""
    p, ch = _two_chunks(pool)
    p.price(*ch[0])
    p.run_chunk(*ch[0])
    pf, m = ch[1]
    h = _holder()
    rows = m
    if what == "no_holder":
        ks.stage_release_all("test")
    elif what == "drop_wanted":
        monkeypatch.setitem(kept._DROP, "want", True)
    elif what == "drop_assumed":
        monkeypatch.setitem(kept._DROP, "assume", True)
    elif what == "wider_than_lend":
        monkeypatch.setitem(kept._LEND, "rows_max", m - 1)
    elif what == "other_stream":
        monkeypatch.setitem(kept._POOL_STREAM, "h", 9)
    elif what == "smaller_capacity":
        h.cap = END - 5                          # the booked capacity is END: a holder below it would be re-made
    elif what == "not_in_pool":
        h.in_pool = False
    elif what == "in_use":
        h.in_use = True
    elif what == "no_kept_pool":
        kept._KEPT.pop("pass", None)
    elif what == "pool_passes_off":
        monkeypatch.setattr(kept, "on", lambda: False)
    elif what == "pending_release":
        h.release_pending = True
    need = p.price(pf, m)
    assert ks._STAGE["priced_credit"] == 0, what
    assert need == ks._seq_price_persist(pf, END - pf, rows), what
    assert need >= END * CELL
    if what in ("in_use", "pending_release") and h is not None:
        h.in_use = False
        h.release_pending = False


def test_w1_a_holder_freed_between_the_decision_and_the_pass_is_named_unbooked(pool, kept, caplog):
    """The danger direction: priced with the capacity credited, then the holder is gone (a gc, a drop, another stream) -- what the pass makes is not in the booking."""
    caplog.set_level(logging.INFO)
    p, ch = _two_chunks(pool)
    p.price(*ch[0])
    p.run_chunk(*ch[0])
    ks.take_staged_peak()
    need2 = p.price(*ch[1])
    assert ks._STAGE["priced_credit"] == 1
    ks.stage_release_all("simulated gc between the decision and the pass")
    p.run_chunk(*ch[1])
    ran = ks.take_staged_peak()
    assert ks._HSTAT["unbooked"] == 1 and ks._HSTAT["allocs"] == 2
    line = [r.getMessage() for r in caplog.records if "stage-buffer UNBOOKED" in r.getMessage()]
    assert line and "reason=" in line[0] and "end_len=44" in line[0] and "rid=req-1" in line[0] and "priced_cap_cells=44" in line[0], line
    assert ran > need2 and ran - need2 >= END * CELL - 3000   # the pass ran the capacity the price did not book (the line's 1 MiB tolerance is above this test's sizes)
    h = _holder()
    assert h is not None and h.cap == END                                          # made once, at its capacity: the layers after the first re-use it (not named again)
    ks.take_attn_stage(emit=False)
    ks._HSTAT["unbooked_t"] = 1
    ks.note_attn_stage(100, 10, 1024, 0.1, 0.1)
    assert "unbooked=1" in ks.take_attn_stage()
    import time

    now = time.monotonic()
    fe._STATE["t0"] = now
    ln = [x for x in fe.tick(now + 61) if " name=kv-stage-buffer " in x]
    assert ln and "verdict=IMPL_GAP" in ln[0] and "unbooked=1" in ln[0], ln


# ======================================================================================================================================================
# W2 -- one buffer per pass, for the largest capacity of its requests
# ======================================================================================================================================================
def _two_seq_pass(pool, ends=(12, 30), pres=(6, 5), ms=(3, 2), price=True):
    from flliper.srt.layers.attention import qwen_sparse_attn_backend as be

    g = torch.Generator().manual_seed(21)
    slots = torch.randperm(ROWS - 4, generator=g)[: sum(e for e in ends)].to(torch.int32)
    s0, s1 = slots[: ends[0]], slots[ends[0]: ends[0] + ends[1]]
    for layer in range(2):
        for sl in (s0, s1):
            pool.set_kv_buffer(_L(layer), sl.long(), torch.randn(len(sl), 2, 256, generator=g).to(torch.float16), torch.randn(len(sl), 2, 256, generator=g).to(torch.float16))
    hybrid = types.SimpleNamespace(full_kv_pool=pool, get_key_buffer=pool.get_key_buffer, get_value_buffer=pool.get_value_buffer)
    r2t = torch.zeros(3, ROWS, dtype=torch.int32)
    r2t[1, : ends[0]] = s0
    r2t[2, : ends[1]] = s1
    fake = types.SimpleNamespace(token_to_kv_pool=hybrid, req_to_token_pool=types.SimpleNamespace(req_to_token=r2t))
    ns = [pres[0] + ms[0], pres[1] + ms[1]]
    fb = types.SimpleNamespace(req_pool_indices=torch.tensor([1, 2]), rids=["a", "b"], kvs_end_lens=list(ends))
    idx = torch.randint(0, min(ns), (sum(ms), 4), generator=g, dtype=torch.int32)
    idx[:, 3] = -1
    q = torch.randn(sum(ms), 4, 256, generator=g).to(torch.float16)
    if price:
        ks.set_pass_requests([(pres[0], ends[0] - pres[0]), (pres[1], ends[1] - pres[1])])
        ks.set_pass(None)
        ks.note_priced(ks.staging_need_bytes(max(ms), pres[0]))
    with ks.stage_pass_scope(True):
        return be.QwenSparseAttnBackend._forward_streamed_prefix_extend(fake, q, _L(0), fb, idx, ns, list(ms))


ROWS = 64


def test_w2_a_pass_with_several_requests_makes_one_buffer_for_the_largest_capacity(pool, monkeypatch):
    ks.take_attn_stage(emit=False)
    ks.note_topk_cells(4)
    out = _two_seq_pass(pool)
    assert ks._HSTAT["allocs"] == 1 and ks._HSTAT["grows"] == 0 and ks._HSTAT["bound_gaps"] == 0, ks._HSTAT
    assert ks._HSTAT["cap_t"] == 30                                                  # request b's capacity, made at request a's call
    peak = ks.take_staged_peak()
    priced = ks.priced()
    assert priced >= peak > 0
    # the same pass without the per-call buffers is bit-identical
    monkeypatch.setenv(PERSIST, "0")
    ks.reset_holders_for_tests()
    ks._TLS_SCOPE.depth = 1
    ref = _two_seq_pass(pool, price=False)
    assert torch.equal(out, ref)


def test_w2_normal_k3_passes_with_several_requests_are_not_an_impl_gap(pool):
    """The ascending case (small request first) used to re-make the buffer mid-pass and flag IMPL_GAP in the FEATURE-EFFECT line."""
    import time

    ks.take_attn_stage(emit=False)
    ks.note_topk_cells(4)
    _two_seq_pass(pool, ends=(12, 30))
    ks.note_attn_stage(100, 10, 1024, 0.1, 0.1)
    ks.take_attn_stage()
    now = time.monotonic()
    fe._STATE["t0"] = now
    ln = [x for x in fe.tick(now + 61) if " name=kv-stage-buffer " in x]
    assert ln and "IMPL_GAP" not in ln[0] and "bound_gaps=0" in ln[0] and "grows=0" in ln[0], ln


def test_w2_pass_capacity_helper():
    assert ks.pass_capacity_cells([12, 30], [9, 7], [3, 2], 4) == 30
    assert ks.pass_capacity_cells([12, None], [9, 7], [3, 2], 4) == 12
    assert ks.pass_capacity_cells(None, [9], [3], 4) == 0 and ks.pass_capacity_cells([], [9], [3], 4) == 0


# ======================================================================================================================================================
# W3 / W4 -- thread wavefront, outside a pass scope
# ======================================================================================================================================================
def test_w3_a_thread_wavefront_range_gets_the_named_fallback_a_greenlet_range_the_callers_holder(pool, caplog):
    from flliper.srt import formhp_pf_overlap as pfo

    caplog.set_level(logging.INFO)
    dev = torch.device("cpu")
    args = (dev, 20, 44, 8, 12, 512)
    wf = pfo.Wavefront(10, 4)
    try:
        pfo._TLS.wf, pfo._TLS.child = wf, 1
        wf._green = False                                       # a real THREAD range (no greenlet baton)
        assert ks._thread_wavefront() is True
        assert ks.stage_acquire(*args, rid="x", n_seq=20) is None
        wf._green = True                                        # a greenlet range runs on the calling thread
        assert ks._thread_wavefront() is False
        lease = ks.stage_acquire(*args, rid="x", n_seq=20)
        assert lease is not None
        lease.release()
    finally:
        pfo._TLS.wf = None
    assert ks._thread_wavefront() is False                      # outside a wavefront
    msg = [r.getMessage() for r in caplog.records if "reason=thread-wavefront" in r.getMessage()]
    assert msg and "end_len=44" in msg[0] and "K buffers for one booking" in msg[0], msg


def test_w3_a_real_greenlet_wavefront_shares_one_holder_and_makes_one_buffer(pool):
    from flliper.srt import formhp_pf_overlap as pfo

    if not pfo.greenlet_baton():
        pytest.skip("no greenlet module in this environment")
    wf = pfo.Wavefront(10, 4)
    got = {}

    def a():
        got["a"] = ks.stage_acquire(torch.device("cpu"), 20, 44, 8, 12, 512, rid="x", n_seq=20)
        got["a"].release()
        wf.switch()
        got["a2"] = ks.stage_acquire(torch.device("cpu"), 20, 44, 8, 12, 512, rid="x", n_seq=20)
        got["a2"].release()

    def b():
        got["b"] = ks.stage_acquire(torch.device("cpu"), 20, 44, 8, 12, 512, rid="x", n_seq=20)
        got["b"].release()

    wf.run(a, b)
    assert got["a"] is not None and got["b"] is not None and got["a2"] is not None
    assert got["a"].holder is got["b"].holder is got["a2"].holder and ks._HSTAT["allocs"] == 1


def test_w4_outside_a_pass_scope_the_per_call_buffer_runs_bit_identical(pool, caplog, monkeypatch):
    caplog.set_level(logging.INFO)
    ks._TLS_SCOPE.depth = 0
    ref_p = _Prompt(pool)
    for pf, m in ref_p.chunks():                                  # the model scope is NOT entered here: run_chunk's own scope is bypassed by calling the backend directly
        ref_p.price(pf, m)
        _run_direct(ref_p, pf, m)
    assert ks._HSTAT["allocs"] == 0 and ks._HSTAT["fb"].get("no-pass-scope") == 6 and not ks._HOLD
    # run_chunk enters the real scope: inside it the same prompt makes its buffer
    ks.reset_holders_for_tests()
    ks._TLS_SCOPE.depth = 0
    p = _Prompt(pool)
    for pf, m in p.chunks():
        p.price(pf, m)
        with ks.stage_pass_scope(True):                          # depth 1 inside the real scope
            p.run_chunk(pf, m)
    assert ks._HSTAT["allocs"] >= 1
    msg = [r.getMessage() for r in caplog.records if "reason=no-pass-scope" in r.getMessage()]
    assert msg and "MIXED" in msg[0] and "nothing would free the buffer" in msg[0]


def _run_direct(p, pf, m):
    from test_formhp_stagepersist_1103 import _run_inside

    _run_inside(p, pf, m)


def test_w4_the_on_line_and_the_made_line_say_where_the_buffer_lives(pool, caplog, monkeypatch):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(ks, "_routes_here", lambda: True)
    p = _Prompt(pool)
    ch = list(p.chunks())
    p.price(*ch[0])
    p.run_chunk(*ch[0])
    on = [r.getMessage() for r in caplog.records if "stage-buffer on: persistent per prompt" in r.getMessage()]
    assert on and "in_pool=1" in on[0]
    longer = _Prompt(pool, rid="L", end=56, prefix0=8, chunk=12, seed=6)
    longer.price(*list(longer.chunks())[0])
    monkeypatch.setattr(ks, "_routes_here", lambda: False)
    longer.run_chunk(*list(longer.chunks())[0])
    made = [r.getMessage() for r in caplog.records if "stage-buffer made: reason=longer-prompt" in r.getMessage()]
    assert made and "in_pool=0" in made[0]


# ======================================================================================================================================================
# W5 -- the tick's precheck, G3 (the registry shrinks)
# ======================================================================================================================================================
def test_w5_g3_the_registry_is_empty_without_a_buffer_and_the_tick_prechecks_it(pool):
    import threading

    assert not ks.holders_live()
    p = _Prompt(pool)
    for pf, m in p.chunks():
        p.run_priced(pf, m)
    assert not ks.holders_live() and not ks._HOLD                                  # prompt end: the holder object left the registry too
    done = threading.Event()

    def child():                                                                   # a short-lived thread (a side lane / a thread child) leaves no empty holder behind
        ks._TLS_SCOPE.depth = 1
        lease = ks.stage_acquire(torch.device("cpu"), 20, 44, 8, 12, 512, rid="t", n_seq=44)
        lease.release()
        done.set()

    t = threading.Thread(target=child)
    t.start()
    t.join()
    assert done.is_set() and ks.holders_live()
    ks.stage_gc(["somebody"])
    assert not ks.holders_live()
    import inspect

    from flliper.srt import formhp_scheduler_hooks as hooks

    src = inspect.getsource(hooks.round_tick)
    assert src.index("holders_live()") < src.index("live_rids_of")                # nothing is read from the scheduler while no holder exists


def test_w5_target_verify_and_mixed_get_no_end_lengths():
    """init_new fills the field only for ForwardMode.EXTEND: TARGET_VERIFY (every DFlash decode step) and MIXED never carry it, so their backend call falls back by name
    and the model's pass scope (entered for EXTEND only) is never missing for a call that holds a buffer."""
    import inspect

    from flliper.srt.model_executor import forward_batch_info as fbi

    src = inspect.getsource(fbi.ForwardBatch.init_new)
    block = src.split("if batch.forward_mode == ForwardMode.EXTEND:")[1].split("device = model_runner.device")[0]
    assert "kvs_end_lens" in block
    assert fbi.ForwardMode.TARGET_VERIFY != fbi.ForwardMode.EXTEND and fbi.ForwardMode.MIXED != fbi.ForwardMode.EXTEND


# ======================================================================================================================================================
# G1 -- priced >= ran by construction;  G2 -- one end-length function;  G4 -- remakes apart;  G6 -- the discard take
# ======================================================================================================================================================
def test_g1_the_buffer_is_never_larger_than_the_booking_and_an_unpriced_call_makes_just_its_need():
    dev = torch.device("cpu")
    args = (dev, 20, 44, 8, 12, 512)
    lease = ks.stage_acquire(*args, rid="u", n_seq=20)                              # nothing priced (priced_cap 0): the per-call size, held
    assert lease.holder.cap == 20
    lease.release()
    ks.stage_release_all("t")
    ks._STAGE["priced_cap"] = 30                                                     # a pass booked 30 cells for a prompt whose capacity is 44
    lease = ks.stage_acquire(*args, rid="u", n_seq=20)
    assert lease.holder.cap == 30                                                    # min(capacity 44, booked 30)
    lease.release()
    ks.stage_release_all("t")
    ks._STAGE["priced_cap"] = 60
    lease = ks.stage_acquire(*args, rid="u", n_seq=20)
    assert lease.holder.cap == 44                                                    # the capacity, not the larger booking
    lease.release()


def test_g1_an_unreadable_forecast_prices_per_call_and_the_buffer_is_per_call_sized(pool):
    p = _Prompt(pool)
    ch = list(p.chunks())
    for pf, m in ch:
        ks.set_pass_requests(())
        ks.set_pass(None)
        need = ks.staging_need_bytes(m, pf)
        ks.note_priced(need)
        assert ks._STAGE["priced_cap"] == 0
        p.run_chunk(pf, m)
        ran = ks.take_staged_peak()
        assert need >= ran and "UNDER-PRICED" not in ks.staging_line(need, ran), (pf, m, need, ran)


def test_g2_price_side_and_backend_side_read_the_same_end_length():
    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_scheduler_hooks as hooks

    def req(origin, full, out, prefix, rid="x"):
        return types.SimpleNamespace(origin_input_ids=list(range(origin)), full_untruncated_fill_ids=list(range(full)), output_ids=list(range(out)),
                                     prefix_indices=list(range(prefix)), rid=rid)

    r = req(1000, 1040, 0, 300)          # a fill longer than the origin (a re-prefill carrying output)
    assert ks.req_end_len(r) == 1040 and ks.req_end_len(req(1000, 0, 2, 0)) == 1002      # a fill array not yet refreshed: origin + output
    assert ks.end_lens_of(types.SimpleNamespace(reqs=[r])) == [1040]
    orig = cf.uncached_rows
    cf.uncached_rows = lambda x: ks.req_end_len(x) - len(x.prefix_indices)
    try:
        sched = types.SimpleNamespace(chunked_req=r, waiting_queue=[req(500, 500, 0, 0)])
        hooks_seats = hooks.room_seats
        hooks.room_seats = lambda s: 2
        try:
            assert hooks.pass_staging_forecast(sched) == [(300, 740), (0, 500)]       # prefix + rows left = the end length the backend sees
        finally:
            hooks.room_seats = hooks_seats
    finally:
        cf.uncached_rows = orig


def test_g4_a_buffer_made_again_within_a_prompt_after_a_free_is_a_remake_a_new_prompt_is_not(pool, monkeypatch, caplog):
    from flliper.srt import formhp_pfpool as pp

    caplog.set_level(logging.INFO)
    p = _Prompt(pool)
    ch = list(p.chunks())
    p.run_priced(*ch[0])
    monkeypatch.setitem(pp._KEPT, "pass", object())
    monkeypatch.setitem(pp._LEND, "rows_max", 100)
    assert pp._widen(200) is True                              # the kept pool is dropped in the middle of the prompt
    pp._KEPT.pop("pass", None)
    p.run_priced(*ch[1])
    assert ks._HSTAT["allocs"] == 2 and ks._HSTAT["remakes"] == 1
    p.run_priced(*ch[2])                                       # prompt end
    other = _Prompt(pool, rid="next")
    other.run_priced(*list(other.chunks())[0])
    assert ks._HSTAT["allocs"] == 3 and ks._HSTAT["remakes"] == 1       # a new prompt after a prompt end is not a remake
    assert any("reason=after-release" in r.getMessage() for r in caplog.records)
    ks.take_attn_stage(emit=False)
    ks._HSTAT["remakes_t"] = 2
    ks.note_attn_stage(100, 10, 1024, 0.1, 0.1)
    assert " remakes=2" in ks.take_attn_stage()


def test_g6_a_discarded_take_does_not_carry_the_buffer_counters_into_the_next_round(pool):
    p = _Prompt(pool)
    p.run_priced(*list(p.chunks())[0])
    ks.take_attn_stage(emit=False)                              # the layer-0 discard take
    ks.note_attn_stage(100, 10, 1024, 0.1, 0.1)
    assert " stage_buf=0/0/0 remakes=0" in ks.take_attn_stage()


def test_g5_no_compaction_events_are_made_once_the_lists_are_full(monkeypatch):
    made = []

    class Ev:
        def __init__(self, **kw):
            made.append(1)

    class Q:
        is_cuda = True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", Ev)
    assert ks.compact_events(torch.zeros(1)) is None                                 # a CPU tensor: none
    ev = ks.compact_events(Q())                                                       # room in the lists: a pair
    assert ev is not None and len(ev) == 2 and len(made) == 2
    for _ in range(ks._ATT_CAP):
        ks.note_compact(10, 10, None, lanes=100, cev=(object(), object()))
    before = len(made)
    assert ks.compact_events(Q()) is None and len(made) == before                    # full: no event is made that nothing would keep
    ks.take_attn_stage(emit=False)


# ======================================================================================================================================================
# review v2 of package 1: a credited holder is never freed between the decision and the pass; the credit does not outlive its pass
# ======================================================================================================================================================
def _credited_chunk_two(pool, caplog):
    caplog.set_level(logging.INFO)
    p, ch = _two_chunks(pool)
    p.price(*ch[0])
    p.run_chunk(*ch[0])
    ks.take_staged_peak()
    need2 = p.price(*ch[1])
    assert ks._STAGE["priced_credit"] == 1
    return p, ch, need2


@pytest.mark.parametrize("how", ["room-credit", "prefill-done", "widen"])
def test_v2_a_credited_holder_survives_the_pools_release_and_widen_and_the_pass_makes_nothing_new(pool, kept, caplog, monkeypatch, how):
    """release("room-credit") (the KV's stage_fallback_grow, AFTER the decision), release("prefill-done") (the give-back of the last chunk), a WIDEN: before the fix each freed the
    credited holder, the KV (or another user) took its bytes and the pass made the buffer anew with nothing booked (OOM at 15-219 MiB free, 230av)."""
    pp = kept
    p, ch, need2 = _credited_chunk_two(pool, caplog)
    holder_bytes = END * CELL
    monkeypatch.setattr(pp, "_pool_bytes", lambda pool_: 1 << 20)                      # the dropped pool's reserved bytes (the holder's segments inside)
    monkeypatch.setitem(pp._LEND, "rows_max", 100)
    if how == "widen":
        assert pp._widen(200) is True
    else:
        n = pp.release(how)
        assert n == (1 << 20) - holder_bytes, n                                         # the release does NOT report the kept holder's bytes as returned
    h = _holder()
    assert h is not None and h.cap == END and h.kept_credit and not h.in_pool           # alive, marked: the next pass books the capacity in full again
    assert ks.kept_credited_bytes() == holder_bytes
    pp._KEPT.pop("pass", None)
    p.run_chunk(*ch[1])                                                                  # the pass the decision priced
    ran = ks.take_staged_peak()
    assert ks._HSTAT["allocs"] == 1 and ks._HSTAT["unbooked"] == 0 and need2 >= ran
    assert not [r for r in caplog.records if "UNBOOKED" in r.getMessage()]
    assert any("stage-buffer kept through" in r.getMessage() for r in caplog.records)
    # the credit was this pass's: the pass end reset it and cleared the mark; the next decision books the capacity in full (in_pool False)
    assert ks._STAGE["priced_credit"] == 0 and ks._STAGE["priced_cap"] == 0
    h = _holder()
    assert h is not None and not h.kept_credit and ks.kept_credited_bytes() == 0
    if len(ch) > 2:
        pf, m = ch[2]
        need3 = p.price(pf, m)
        assert ks._STAGE["priced_credit"] == 0 and need3 >= END * CELL                  # no credit: in_pool is False after the keep


def test_v2_without_a_credit_the_release_frees_as_before(pool, kept, caplog, monkeypatch):
    pp = kept
    caplog.set_level(logging.INFO)
    p, ch = _two_chunks(pool)
    p.price(*ch[0])
    p.run_chunk(*ch[0])
    assert ks._STAGE["priced_credit"] == 0 and _holder() is not None
    monkeypatch.setattr(pp, "_pool_bytes", lambda pool_: 1 << 20)
    n = pp.release("room-credit")
    assert n == 1 << 20 and _holder() is None and ks.kept_credited_bytes() == 0         # freed; the whole pool is reported
    assert not [r for r in caplog.records if "kept through" in r.getMessage()]


def test_v2_the_process_exit_and_a_holder_without_a_live_owner_are_never_kept(pool, kept, caplog):
    p, ch, _need2 = _credited_chunk_two(pool, caplog)
    h = _holder()
    ks.stage_release_all("process exit", keep_credited=True)                             # shutdown: freed whatever the credit says
    assert _holder() is None
    p.price(*ch[0])
    p.run_chunk(*ch[0])
    ks.take_staged_peak()
    p.price(*ch[1])
    assert ks._STAGE["priced_credit"] == 1
    h = _holder()
    h.owners.clear()                                                                     # nothing will run on it
    ks.stage_release_all("the lend is over", keep_credited=True)
    assert _holder() is None


def test_v2_a_pass_without_a_decision_of_its_own_inherits_no_credit(pool, kept, caplog):
    """priced_credit / priced_cap are reset at the pass end: a later pass without a decide (a pass the scheduler did not price) neither inherits a credit nor a cap."""
    p, ch, _need2 = _credited_chunk_two(pool, caplog)
    assert ks._STAGE["priced_credit"] == 1 and ks._STAGE["priced_cap"] == END
    p.run_chunk(*ch[1])                                                                  # the priced pass ends: its booking goes with it
    assert ks._STAGE["priced_credit"] == 0 and ks._STAGE["priced_cap"] == 0
    ks.stage_release_all("simulated gc")
    # a pass with no decide: nothing credited, so a new buffer is not an UNBOOKED one (only need, per call)
    p2 = _Prompt(pool, rid="nodecide")
    p2.run_chunk(*list(p2.chunks())[0])
    assert ks._HSTAT["unbooked"] == 0 and not [r for r in caplog.records if "UNBOOKED" in r.getMessage()]
    h = _holder()
    assert h is not None and h.cap == 20                                                 # per-call size: priced_cap 0
