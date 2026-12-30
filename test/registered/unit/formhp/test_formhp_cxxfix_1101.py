# SPDX-License-Identifier: Apache-2.0
"""formhp-cxxfix-1101: the CXXLOOP tail's self-test (a) re-runs the stretch on its INPUTS, (b) never leaves a failed re-run's state behind.

formb229d (boot_weg2_dkrnfnvfp4bbar1sw311010413_f237eb10c2_1101_041320.D.log, the first boot that COMPARES since 02670a764):
``SELFTEST FAIL ... key=bs1/track=True/interval=256/sampling=True,True,False,20,20: engine != python: out_tokens: python=[3262, 178219, ...]
engine=[4294967295, 40472, ...]`` then ``STATE OVERWRITTEN``. The stretch's last stage (the chained draft of N+1) writes the buffers round N's accept
reads (``candidates = w._draft_block_tokens_buf[:bs]``, the selector rows, the verify slot buffer, the mapper tables, FutureMap rows, the ReplaySSM
cursors) and the self-test re-ran the recording on that post-stretch state.

Pinned (CPU, fakes): the sweep + snapshot / put / bitwise diff helpers; the failure mode itself on a toy stretch (re-run on the overwritten input
differs, after put-back it equals); ``_selftest`` snapshots BEFORE and AFTER the stretch and the statics come from the pre-run inputs; a failing /
differing engine run is rolled back to the Python run's state (small tensors, GDN rows, draft KV rows, RNG word) and only its KEY dies; a failing
rollback is the OVERWRITTEN case; ``_diff`` lists every differing field.
"""

from __future__ import annotations

import logging
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt.speculative import formhp_cxx_tail as ct

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


# ------------------------------------------------------------------------------------------------------------------ helpers
def test_collect_small_sweeps_attributes_one_level_deep_dedupes_and_skips_big_and_foreign():
    block = torch.arange(16)
    o = types.SimpleNamespace(
        block=block, view=block[:4], pair=(torch.zeros(3), torch.ones(3)), bufs=[torch.zeros(2), torch.zeros(2)],
        d={"a": torch.zeros(5)}, big=torch.zeros(100), n=3, name="x", deep=[[[torch.zeros(1)]]],
        grad=torch.zeros(2, requires_grad=True), meta=torch.empty(3, device="meta"))
    got = dict(ct.collect_small([("o", o), ("none", None)], "cpu", max_elems=50))
    assert "o.block" in got and "o.pair[0]" in got and "o.pair[1]" in got and "o.bufs[1]" in got and "o.d['a']" in got
    assert "o.big" not in got and "o.n" not in got and "o.grad" not in got and "o.meta" not in got and "o.deep[0][0][0]" not in got
    assert "o.view" in got                                   # a view with another shape is another key: swept as its own entry
    assert ct.collect_small([("o", o)], "cuda") == []        # another device type: nothing


def test_collect_small_keeps_a_view_of_the_same_bytes_once():
    t = torch.arange(8)
    o = types.SimpleNamespace(a=t, b=t, c=t.view(8))
    assert len(ct.collect_small([("o", o)], "cpu")) == 1


def test_snapshot_put_and_bitwise_diff_with_nan_patterns():
    a, b = torch.arange(6).float(), torch.tensor([float("nan"), 1.0])
    named = [("a", a), ("b", b)]
    snaps = ct.snap_small(named)
    assert ct.diff_small(named, snaps) == []                 # NaN == NaN bitwise (torch.equal would say False)
    a[2] = 99
    b[1] = 5
    assert ct.diff_small(named, snaps) == ["a", "b"]
    ct.put_small(named, snaps)
    assert torch.equal(a, torch.arange(6).float()) and ct.diff_small(named, snaps) == []
    many = [(f"t{i}", torch.zeros(1)) for i in range(12)]
    s2 = ct.snap_small(many)
    for _n, t in many:
        t += 1
    out = ct.diff_small(many, s2, limit=8)
    assert len(out) == 9 and out[-1] == "... +4 more"


def test_host_shadow_round_trips_views_without_a_device_allocation():
    pool = torch.arange(24).view(4, 6).float()
    views = [pool[1], pool[3, 2:5]]
    shadow = ct.host_take(views)
    pool.zero_()
    ct.host_put(views, shadow)
    assert torch.equal(pool[1], torch.arange(6, 12).float()) and torch.equal(pool[3, 2:5], torch.tensor([20.0, 21.0, 22.0]))
    assert float(pool[0].sum()) == 0.0                        # rows outside the views are not part of the shadow


# ------------------------------------------------------------------------------------------------------------------ the failure mode
def test_the_re_run_on_the_post_stretch_state_differs_and_after_the_put_back_it_equals():
    """The formb229d failure on a toy: round N's accept reads ``block``; the stretch's chained draft rewrites ``block`` for N+1."""
    block = torch.tensor([[11, 12, 13, 14]])
    cursor = torch.tensor([5])
    out = torch.zeros(1, 4, dtype=torch.long)

    def stretch(o):                                          # the Python stretch == the recorded program (same ops)
        o.copy_(block + cursor)                              # accept: reads the block of round N
        cursor.add_(2)                                       # ReplaySSM write_pos += commit_len (not idempotent)
        block.copy_(block * 100)                             # the chained draft leaves the block of N+1

    named = [("block", block), ("cursor", cursor)]
    pre = ct.snap_small(named)
    stretch(out)
    py_out, post = out.clone(), ct.snap_small(named)
    out2 = torch.zeros_like(out)
    stretch(out2)                                            # the OLD self-test: re-run on the post state
    assert not torch.equal(out2, py_out)                     # tokens of another round, exactly the log's picture
    ct.put_small(named, post)                                # (restore for the second experiment)
    ct.put_small(named, pre)                                 # the NEW self-test: inputs back, then the engine's run
    out3 = torch.zeros_like(out)
    stretch(out3)
    assert torch.equal(out3, py_out) and ct.diff_small(named, post) == []


# ------------------------------------------------------------------------------------------------------------------ _selftest flow
def _harness(monkeypatch):
    import test_formhp_cxxloop_1029 as base

    t, c, _py_tail, _out, _buf = base._selftest_harness(monkeypatch, overwrite_slots=False)
    block = torch.tensor([[1, 2, 3, 4]])
    w = t.w
    w._draft_block_tokens_buf = block
    w._selector_sample = (torch.tensor([7, 8]), torch.tensor([[0.5, 0.5]]))
    c.prefix_lens = torch.tensor([10])
    c.seq_lens_pre_verify = torch.tensor([10])
    c.draft_input = types.SimpleNamespace(max_top_k=torch.tensor([20]))
    pool = torch.arange(30, dtype=torch.float32).view(5, 6)
    kvpool = torch.arange(20, dtype=torch.float32).view(5, 4)
    monkeypatch.setattr(t, "_mamba_slots", lambda c_: ([1, 3], ""))
    monkeypatch.setattr(t, "_gdn_views", lambda c_, m: [pool[1], pool[3]])
    monkeypatch.setattr(t, "_kv_views", lambda rows: [kvpool[r] for r in rows])
    monkeypatch.setattr(t, "_probe_rows", lambda c_, g: ([2], [1, 3], []))
    monkeypatch.setattr(t, "_probe", lambda *a: {"out_tokens": torch.zeros(4)})
    monkeypatch.setattr(t, "_statics_for", lambda e, c_: [(None, "prefix_lens", c.prefix_lens), (None, "seq_lens_pre_verify", c.seq_lens_pre_verify)])
    out = (torch.zeros(1, 4, dtype=torch.long), torch.ones(1, dtype=torch.int32), torch.tensor([13]),
           types.SimpleNamespace(bonus_tokens=torch.tensor([3]), new_seq_lens=torch.tensor([13])))

    def py_tail(prefix, seq_pre, onp):
        block.copy_(block * 100)                              # the chained draft of N+1
        w._selector_sample[0].fill_(-9)
        c.prefix_lens.add_(3)                                 # a per-round input updated in place
        pool[1].zero_()                                       # the GDN commit
        kvpool[2].fill_(-5)                                   # the draft KV append
        return out

    return t, c, py_tail, out, block, pool, kvpool


def test_selftest_snapshots_before_and_after_the_stretch_and_takes_the_statics_from_the_pre_run_inputs(monkeypatch):
    t, c, py_tail, out, block, pool, kvpool = _harness(monkeypatch)
    seen = {}

    def rec_and_test(*a):
        seen["sh"] = a[-1]
        return out

    monkeypatch.setattr(t, "_record_and_test", rec_and_test)
    e = ct.Entry(key=(1, False, 0, False, None))
    assert t._selftest(e, c, py_tail) is out
    sh = seen["sh"]
    names = [n for n, _t in sh["small"]]
    assert any(n.endswith("_draft_block_tokens_buf") for n in names) and any("_selector_sample[0]" in n for n in names)
    i = next(i for i, n in enumerate(names) if n.endswith("_draft_block_tokens_buf"))
    assert sh["small_pre"][i].tolist() == [[1, 2, 3, 4]] and sh["small_post"][i].tolist() == [[100, 200, 300, 400]]
    assert [x.tolist() for x in sh["items_pre"]] == [[10], [10]] and c.prefix_lens.tolist() == [13]   # clones: the in-place update is not in them
    assert torch.equal(sh["gdn_pre"][0], torch.arange(6, 12).float()) and float(sh["gdn_post"][0].sum()) == 0.0
    assert float(sh["kv_post"][0].sum()) == -20.0


def test_selftest_without_a_shadow_never_reaches_the_engine(monkeypatch):
    t, c, py_tail, out, *_ = _harness(monkeypatch)
    monkeypatch.setattr(t, "_mamba_slots", lambda c_: ([], "mamba slots n/a (x)"))
    monkeypatch.setattr(t, "_record_and_test", lambda *a: (_ for _ in ()).throw(AssertionError("engine run without a shadow")))
    e = ct.Entry(key=(1, False, 0, False, None))
    assert t._selftest(e, c, py_tail) is out
    assert e.state == "dead" and "no shadow of the round's state" in e.dead


# ------------------------------------------------------------------------------------------------------------------ rollback
class _Rng:
    def __init__(self):
        self.counter = torch.tensor([17])

    def restore(self, w):
        self.counter = w.clone()


def _shadowed(t):
    small = [("a", torch.tensor([1, 2, 3])), ("b", torch.tensor([9]))]
    gdn = [torch.arange(4).float()]
    kv = [torch.arange(3).float()]
    sh = {"small": small, "small_post": ct.snap_small(small), "gdn": gdn, "gdn_post": ct.host_take(gdn), "kv": kv,
          "kv_post": ct.host_take(kv)}
    return sh


def test_a_differing_engine_run_is_rolled_back_to_the_python_state_and_the_stage_goes_off(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_CHAIN_TOKEN_GUARD", "0")  # formhp-cxxbadtok-1101: the old stage-off rule = guard off
    import test_formhp_cxxloop_1029 as base

    t, c, *_ = base._selftest_harness(monkeypatch)
    sh = _shadowed(t)
    for _n, x in sh["small"]:
        x.fill_(-1)                                           # the engine's run wrote something else
    sh["gdn"][0].fill_(-1)
    sh["kv"][0].fill_(-1)
    e = ct.Entry(key=(1, False, 0, False, None), pid=2, rec=object(), program=object(), outs=(1,))
    other = ct.Entry(key=(2, False, 0, False, None), pid=3, rec=object(), program=object(), outs=(1,))
    t.entries = {e.key: e, other.key: other}

    class _Eng:
        def set_program(self, pid, prog):
            pass

    t.engine = _Eng()
    rng = _Rng()
    with caplog.at_level(logging.ERROR):
        t._rollback(e, c, sh, rng, torch.tensor([12]), {}, "engine != python: x")
    assert sh["small"][0][1].tolist() == [1, 2, 3] and sh["small"][1][1].tolist() == [9]
    assert sh["gdn"][0].tolist() == [0, 1, 2, 3] and sh["kv"][0].tolist() == [0, 1, 2] and int(rng.counter) == 12
    assert e.state == "dead" and "no request state was changed" in e.dead
    # formb230b: a differing engine run means the recording is wrong -- the stage goes off for the process (no further key is recorded
    # the same broken way; both 230b NVFP4 boots died on the next key's engine run), still no OVERWRITTEN (the requests kept their state)
    assert t.disabled is not None and "recording is not trusted" in t.disabled
    assert other.program is None                              # every other key's program is dropped with the stage
    assert "stage=tail OFF for this process" in caplog.text
    assert "STATE OVERWRITTEN" not in caplog.text


def test_any_failed_self_test_turns_the_stage_off_and_drops_every_program(monkeypatch, caplog):
    # formb230c: the first key failed BEFORE the engine ran ("the recording planned no draft wrapper"), the stage stayed on
    # and the next key's recording took the rank down -- any self-test failure now turns the stage off
    import test_formhp_cxxloop_1029 as base

    t, _c, *_ = base._selftest_harness(monkeypatch)
    e = ct.Entry(key=(1, False, 0, False, None), pid=2, rec=object(), program=object(), outs=(1,))
    other = ct.Entry(key=(2, False, 0, False, None), pid=3, rec=object(), program=object(), outs=(1,))
    t.entries = {e.key: e, other.key: other}

    class _Eng:
        def set_program(self, pid, prog):
            pass

    t.engine = _Eng()
    with caplog.at_level(logging.ERROR):
        t._kill(e, "engine self-test run failed: RecordUnsupported('the recording planned no draft wrapper')")
    assert e.state == "dead"
    assert t.disabled is not None and "no further key is recorded" in t.disabled
    assert other.program is None
    assert "stage=tail OFF for this process" in caplog.text


def test_a_rollback_that_fails_is_the_overwritten_case(monkeypatch, caplog):
    import test_formhp_cxxloop_1029 as base

    t, c, *_ = base._selftest_harness(monkeypatch)
    sh = _shadowed(t)
    sh["gdn_post"] = None                                     # a broken shadow: the rollback raises
    e = ct.Entry(key=(1, False, 0, False, None))
    t.entries = {e.key: e}
    t.engine = types.SimpleNamespace(set_program=lambda *a: None)
    with caplog.at_level(logging.ERROR):
        t._rollback(e, c, sh, _Rng(), torch.tensor([12]), {}, "engine != python: x")
    assert t.disabled is not None and "ROLLBACK FAILED" in caplog.text and "SELFTEST STATE OVERWRITTEN" in caplog.text


def test_diff_lists_every_differing_field():
    a = {"out_tokens": torch.tensor([1, 2]), "commit": torch.tensor([3]), "big": [1, 2, 3], "rng_word": torch.tensor([5]), "x_error": "e"}
    b = {"out_tokens": torch.tensor([9, 2]), "commit": torch.tensor([4]), "big": [1, 7, 8], "rng_word": torch.tensor([5])}
    d = ct.CxxTail._diff(a, b)
    assert "out_tokens: python=[1, 2] engine=[9, 2]" in d and "commit: python=[3] engine=[4]" in d and "state checksum differs in 2 of 3" in d
    assert "rng_word" not in d and ct.CxxTail._diff(a, dict(a)) is None


# ------------------------------------------------------------------------------------------------------------------ formhp-cxxfix2-1101
def test_the_re_run_on_graph_pool_inputs_the_chained_draft_overwrote_differs_and_after_the_put_back_it_equals():
    """formb230n (and 16:31 / 16:25 before it, the same constants): ``bonus engine=[2]``, first token ``4294967295`` -- a sampler on
    junk logits. The verify's logits / context hidden live in a CUDA-graph pool SHARED with the chained draft forward of N+1, which the
    stretch's last stage runs: after the Python stretch those bytes hold the draft graph's values. The old put-back swept worker / mapper /
    FutureMap tensors, never the logits. Toy: accept = argmax of the logits row, the chain overwrites the logits."""
    logits = torch.tensor([[0.1, 5.0, 0.2, 0.3]])
    out = torch.zeros(1, dtype=torch.long)

    def stretch(o):
        o.copy_(logits.argmax(dim=-1))                       # accept: reads round N's logits
        logits.copy_(torch.tensor([[-1.0, -1.0, -1.0, -1.0]]))   # the chained draft's intermediates land on the same pool bytes

    lo = types.SimpleNamespace(next_token_logits=logits, hidden_states="not a tensor")
    live = ct.graph_inputs(lo, "hidden_states")
    assert live == [logits] and live[0] is logits           # the live object (in-place put-back), non-tensors skipped
    pre = [t.detach().clone() for t in live]
    stretch(out)
    py_out = out.clone()
    out2 = torch.zeros_like(out)
    stretch(out2)                                            # the OLD self-test: the engine's accept on the overwritten logits
    assert not torch.equal(out2, py_out)
    for t, p in zip(live, pre):                              # the NEW one: the verify's values back, in place
        t.copy_(p)
    out3 = torch.zeros_like(out)
    stretch(out3)
    assert torch.equal(out3, py_out)


def test_graph_inputs_take_logits_and_hidden_and_refuse_what_is_too_big(monkeypatch):
    lg, hid = torch.zeros(2, 8), torch.zeros(2, 4)
    lo = types.SimpleNamespace(next_token_logits=lg, cross_aux_hidden_states=hid, hidden_states=None)
    assert ct.graph_inputs(lo, "cross_aux_hidden_states") == [lg, hid]
    assert ct.graph_inputs(lo, "hidden_states") == [lg]
    monkeypatch.setattr(ct, "GRAPH_INPUT_MAX_BYTES", 16)
    with pytest.raises(RuntimeError, match="too big to shadow"):
        ct.graph_inputs(lo, "hidden_states")


def test_selftest_clones_the_graph_inputs_before_the_stretch(monkeypatch):
    t, c, py_tail, out, block, pool, kvpool = _harness(monkeypatch)
    logits = torch.arange(8, dtype=torch.float32).view(2, 4)
    c.logits_output = types.SimpleNamespace(next_token_logits=logits, hidden_states="H")
    inner = py_tail

    def tail(*a):
        logits.fill_(-3.0)                                    # the chained draft of N+1 lands on the logits bytes
        return inner(*a)

    seen = {}
    monkeypatch.setattr(t, "_record_and_test", lambda *a: seen.setdefault("sh", a[-1]) and out)
    e = ct.Entry(key=(1, False, 0, False, None))
    t._selftest(e, c, tail)
    sh = seen["sh"]
    assert sh["gin"] == [logits] and sh["gin"][0] is logits
    assert sh["gin_pre"][0].tolist() == torch.arange(8, dtype=torch.float32).view(2, 4).tolist() and float(logits.sum()) == -24.0


def test_the_rings_bonus_slot_is_the_keys_own_int32_buffer_not_the_greedy_accepts():
    """formb230n bs2: ``no int32 bonus slot buffer`` -- a sampling-only process has no ``_bonus_id_bufs`` (only the
    greedy Triton accept allocates them), and the slot of a process that ran one greedy round holds THAT round's value."""
    like = torch.tensor([91304], dtype=torch.int64)
    b = ct.own_bonus32(like)
    assert b.dtype == torch.int32 and b.shape == (1,) and b.is_contiguous()
    b.copy_(like.reshape(-1))
    assert b.tolist() == [91304]
    ring = types.SimpleNamespace()
    ring_ops = ct.ResultRing.ops
    assert callable(ring_ops)                                # ring.ops accepts a contiguous int32 [bs] slot (pinned in test_formhp_cxxloop_1029)
    assert ct.own_bonus32(torch.zeros(3, 1, dtype=torch.int64)).shape == (3,)


def test_the_graph_inputs_probe_logs_once_which_inputs_the_stretch_moved_and_how_the_draft_tokens_are_covered(monkeypatch, caplog):
    """Review (a) + (b): one line per process right after the Python stretch -- moved graph inputs by name, and whether the verify's draft
    tokens are a view of the worker's ``_draft_block_tokens_buf`` (swept with it) or swept on their own."""
    t, c, py_tail, out, block, pool, kvpool = _harness(monkeypatch)
    logits = torch.arange(8, dtype=torch.float32).view(2, 4)
    c.logits_output = types.SimpleNamespace(next_token_logits=logits, hidden_states=torch.ones(2, 2))
    c.draft_tokens = block[:1]                                # a view of the worker buffer (the verify's ``draft_tokens``)
    inner = py_tail

    hid = c.logits_output.hidden_states

    def tail(*a):
        logits.fill_(-3.0)                                    # moved by the stretch
        hid.fill_(7.0)
        c.logits_output.hidden_states = None                  # ... and the stretch RELEASES the hidden attribute (review: it was named '#1')
        return inner(*a)

    monkeypatch.setattr(t, "_record_and_test", lambda *a: out)
    e = ct.Entry(key=(1, False, 0, False, None))
    with caplog.at_level(logging.INFO):
        t._selftest(e, c, tail)
        t._selftest(ct.Entry(key=(1, False, 0, False, None)), c, tail)
    lines = [r.getMessage() for r in caplog.records if "graph inputs after the Python stretch" in r.getMessage()]
    assert len(lines) == 1                                    # once per process
    assert "2 of 2 changed ['next_token_logits', 'hidden_states']" in lines[0] and "a view of the worker's _draft_block_tokens_buf" in lines[0]


def test_a_verify_draft_token_object_that_is_not_the_worker_buffer_is_swept_on_its_own(monkeypatch):
    t, c, py_tail, out, block, pool, kvpool = _harness(monkeypatch)
    own = torch.tensor([[5, 6, 7, 8]])
    c.draft_tokens = own
    seen = {}
    monkeypatch.setattr(t, "_record_and_test", lambda *a: seen.setdefault("sh", a[-1]) and out)
    t._selftest(ct.Entry(key=(1, False, 0, False, None)), c, py_tail)
    names = [n for n, _x in seen["sh"]["small"]]
    assert "verify.draft_tokens" in names


# ------------------------------------------------------------------------------------------------------------------ formhp-cxxfix2-1101: key isolation + launch gates
def _tail_with_entries(monkeypatch):
    import test_formhp_cxxloop_1029 as base

    t, c, *_ = base._selftest_harness(monkeypatch)
    keys = [ct.Entry(key=(1, False, 0, False, None), pid=2, rec=object(), program=object(), outs=(1,)),
            ct.Entry(key=(2, False, 0, False, None), pid=3, rec=object(), program=object(), outs=(1,))]
    t.entries = {e.key: e for e in keys}
    t.engine = types.SimpleNamespace(set_program=lambda *a: None)
    return t, c, keys


def test_a_refusal_before_anything_was_recorded_leaves_the_other_keys_and_the_stage_alone(monkeypatch, caplog):
    """formb230o: the first key tested was bs2 narrow and its refusal stopped the stage for bs1 too (never tested)."""
    t, c, (e1, e2) = _tail_with_entries(monkeypatch)
    with caplog.at_level(logging.ERROR):
        t._kill(e2, "no state to compare (draft KV rows 0, mamba slots 1)", stage_off=False)
    assert e2.state == "dead" and e2.program is None and t.disabled is None
    assert e1.program is not None and e1.state == "warm"
    assert "stage=tail OFF" not in caplog.text
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_KEY_ISOLATION", "0")      # the Notaus: as before
    t._kill(e1, "no state to compare", stage_off=False)
    assert t.disabled is not None and "stage=tail OFF" in caplog.text


def test_everything_after_a_successful_capture_still_stops_the_stage(monkeypatch):
    """formb230c: a second recording after a failed one took the rank down -- the default of ``_kill`` is the stage off."""
    t, c, (e1, e2) = _tail_with_entries(monkeypatch)
    t._kill(e1, "engine self-test run failed: RecordUnsupported('ring: ...')")
    assert t.disabled is not None and e2.program is None


def test_a_failed_recording_clean_or_invalid_still_stops_the_stage(monkeypatch):
    """formb230b / 230c: the next recording after ANY failed one took the rank down (the request to isolate this too was refused
    on that evidence): only refusals BEFORE a recording are key-only; the old test of the stage-off rule is test_formhp_cxxloop_1029."""
    monkeypatch.setenv("FLLIPER_FORMHP_CHAIN_TOKEN_GUARD", "0")  # formhp-cxxbadtok-1101: the old stage-off rule = guard off
    t, c, (e1, e2) = _tail_with_entries(monkeypatch)
    t._record_failed(e1, types.SimpleNamespace(failed="RecordUnsupported: x", capture_error=None), RuntimeError("x"))
    assert e1.state == "dead" and t.disabled is not None and e2.program is None
    t2, _c, (f1, f2) = _tail_with_entries(monkeypatch)
    t2._record_failed(f1, types.SimpleNamespace(failed="capture invalid: x", capture_error="err"), RuntimeError("x"))
    assert t2.disabled is not None and "invalidated its capture" in t2.disabled


def test_a_round_whose_chained_draft_would_not_launch_never_takes_the_self_test(monkeypatch):
    """formb230o: ``the recording planned no draft wrapper (no draft forward recorded?)`` -- the self-test ran on a round whose
    ``gate_launch`` / chain structure / mapper bound was closed, so the recorded stretch had no draft forward. Now the key waits (warm, alive) for
    the next round whose gates are open."""
    t, c, _ = _tail_with_entries(monkeypatch)
    t.entries = {}
    t.warmup = 1
    gates = ["chain_gate"]
    ran = []
    monkeypatch.setattr(t, "_key", lambda c_: ((1, False, 0, False, None), ""))
    monkeypatch.setattr(t, "_launch_gates", lambda c_: gates[0])
    monkeypatch.setattr(t, "_ensure_engine", lambda: True)
    monkeypatch.setattr(t, "_selftest", lambda e, c_, py: ran.append(1) or "SELFTEST")
    assert t.round(c, lambda *a: None) is None                  # round 1: warm-up
    assert t.round(c, lambda *a: None) is None and not ran      # gate closed: no self-test, the Python round runs
    e = t.entries[(1, False, 0, False, None)]
    assert e.state == "warm" and t.counts.get("selftest_wait_chain_gate") == 1 and t.disabled is None
    gates[0] = ""
    assert t.round(c, lambda *a: None) == "SELFTEST" and ran == [1]


def test_the_launch_gates_are_the_armed_rounds_gates(monkeypatch):
    t, c, _ = _tail_with_entries(monkeypatch)
    c.seq_lens_cpu_ready = None
    t.w._draft_chain_struct = lambda b, s: "struct"
    assert t._launch_gates(c) == "chain_struct"


# ---- formhp-cxxbadtok-1101 -------------------------------------------------------------------------------------------------------------
def test_chain_sanitize_bonus_clamps_and_counts_invalid_ids(monkeypatch):
    """formb230p / 230o: the chained draft embedded a -1 bonus (GPU core: indexSelectSmallIndex, index 0xFFFFFFFF) -> device
    assert, rank dead. The guard counts an id outside [0, vocab) and clamps it; valid ids pass unchanged."""
    from flliper.srt.speculative import dflash_worker_v2 as dw

    w = dw.DFlashWorkerV2.__new__(dw.DFlashWorkerV2)
    w._chain_vocab = 100
    ids = torch.tensor([[5, 7, 7], [-1, 7, 7], [100, 7, 7], [99, 7, 7]], dtype=torch.int64)
    w._chain_sanitize_bonus(ids)
    assert ids[:, 0].tolist() == [5, 0, 99, 99] and ids[:, 1:].tolist() == [[7, 7]] * 4   # only column 0, only invalid ids changed
    assert w.chain_bad_tokens() == 2 and w.chain_bad_tokens(reset=True) == 2 and w.chain_bad_tokens() == 0
    ok = torch.tensor([[3, 1], [4, 1]], dtype=torch.int64)
    w._chain_sanitize_bonus(ok)
    assert ok.tolist() == [[3, 1], [4, 1]] and w.chain_bad_tokens() == 0
    monkeypatch.setenv("FLLIPER_FORMHP_CHAIN_TOKEN_GUARD", "0")
    bad = torch.tensor([[-1, 1]], dtype=torch.int64)
    w._chain_sanitize_bonus(bad)
    assert bad.tolist() == [[-1, 1]] and w.chain_bad_tokens() == 0                          # switch off = untouched


def test_with_the_chain_guard_a_failed_recording_costs_its_key_not_the_stage(monkeypatch):
    """Features that bring speed are fixed, never switched off. The stage-off rule existed because the next recording after a
    failed one killed the rank (the -1 embedding fault); with the guard that cannot happen: key only. A retired capture pool stays stage-off."""
    monkeypatch.delenv("FLLIPER_FORMHP_CHAIN_TOKEN_GUARD", raising=False)
    t, c, (e1, e2) = _tail_with_entries(monkeypatch)
    t._record_failed(e1, types.SimpleNamespace(failed="RecordUnsupported: x", capture_error=None), RuntimeError("x"))
    assert e1.state == "dead" and t.disabled is None and e2.program is not None
    # formhp-cxxtailon-1102: an invalid capture that retired only the recordings' OWN pool costs its key too (NF 26a8d41081: one
    # bs1 key took the stage down, shared pool 0/8); a SHARED-pool retirement (the graphs' budget) still stops the stage
    t2, _c, (f1, f2) = _tail_with_entries(monkeypatch)
    t2._record_failed(f1, types.SimpleNamespace(failed="capture invalid: x", capture_error="err"), RuntimeError("x"))
    # item 12 (§52 / capgate-ab: ONE traced retry for a key whose own-pool capture went INVALIDATED): the first invalid recording keeps the key warm for its retry (and is
    # not charged); the SECOND kills it -- key only, the stage stays on
    assert f1.state == "warm" and f1.trace_retry_used and t2.disabled is None and f2.program is not None
    t2._record_failed(f1, types.SimpleNamespace(failed="capture invalid: x", capture_error="err"), RuntimeError("x"))
    assert f1.state == "dead" and t2.disabled is None and f2.program is not None
    t3, _c, (g1, _g2) = _tail_with_entries(monkeypatch)
    t3._record_failed(g1, types.SimpleNamespace(failed="capture invalid: x", capture_error="err"), RuntimeError("x"), retired=True,
                      shared_retired=True)
    assert t3.disabled is not None and "invalidated its capture" in t3.disabled


def test_with_the_chain_guard_a_differing_engine_run_is_rolled_back_key_only(monkeypatch, caplog):
    monkeypatch.delenv("FLLIPER_FORMHP_CHAIN_TOKEN_GUARD", raising=False)
    import test_formhp_cxxloop_1029 as base

    t, c, *_ = base._selftest_harness(monkeypatch)
    sh = _shadowed(t)
    for _n, x in sh["small"]:
        x.fill_(-1)
    sh["gdn"][0].fill_(-1)
    sh["kv"][0].fill_(-1)
    e = ct.Entry(key=(1, False, 0, False, None), pid=2, rec=object(), program=object(), outs=(1,))
    other = ct.Entry(key=(2, False, 0, False, None), pid=3, rec=object(), program=object(), outs=(1,))
    t.entries = {e.key: e, other.key: other}

    class _Eng:
        def set_program(self, pid, prog):
            pass

    t.engine = _Eng()
    rng = _Rng()
    with caplog.at_level(logging.ERROR):
        t._rollback(e, c, sh, rng, torch.tensor([12]), {}, "engine run produced 1 invalid bonus id(s)")
    assert sh["small"][0][1].tolist() == [1, 2, 3] and sh["gdn"][0].tolist() == [0, 1, 2, 3] and int(rng.counter) == 12
    assert e.state == "dead" and "key only" in e.dead
    assert t.disabled is None and other.program is not None
    assert "stage=tail OFF for this process" not in caplog.text


def test_sentinel_names_the_outputs_the_engine_never_wrote():
    """formhp-cxxsentinel-1101: every output is filled with -2 before the engine run; what still holds it was never written."""
    a = torch.tensor([[5, 6], [7, 8]], dtype=torch.int64)
    b = torch.tensor([1, 2, 3], dtype=torch.int32)
    f = torch.tensor([0.5])
    named = ct._sentinel_fill([("out_tokens", a), ("bonus32", b), ("float", f), ("none", None)])
    assert [n for n, _ in named] == ["out_tokens", "bonus32"] and int(a.min()) == -2 and float(f[0]) == 0.5
    a[:, :] = torch.tensor([[1, 2], [3, 4]])
    b[1:] = 9                                                   # the "engine" wrote bonus32[1:] only
    assert ct._sentinel_unwritten(named) == ["bonus32[0 of 3]"]


def test_chain_sanitize_lens_clamps_and_counts_out_of_range_lengths():
    """Review: a garbage / sentinel new_seq_lens would give negative positions / cache_loc in the chained draft -> device fault."""
    import types as _t

    from flliper.srt.speculative import dflash_worker_v2 as dw

    w = dw.DFlashWorkerV2.__new__(dw.DFlashWorkerV2)
    w.model_runner = _t.SimpleNamespace(req_to_token_pool=_t.SimpleNamespace(req_to_token=torch.zeros(2, 100, dtype=torch.int32)))
    lens = torch.tensor([50, -2, 0, 95, 92], dtype=torch.int64)
    w._chain_sanitize_lens(lens, 8)
    assert lens.tolist() == [50, 1, 1, 92, 92] and w.chain_bad_tokens(reset=True) == 3
    ok = torch.tensor([1, 92], dtype=torch.int64)
    w._chain_sanitize_lens(ok, 8)
    assert ok.tolist() == [1, 92] and w.chain_bad_tokens() == 0


def test_round_buffers_are_born_at_the_seat_count_and_never_move(monkeypatch):
    """formhp-stablebuf-1101: the accept / bonus slots and the draft block are allocated once at max_running_requests -- a later,
    larger batch must not re-allocate them (recordings and segment graphs keep the addresses)."""
    import types as _t

    from flliper.srt.speculative import dflash_worker_v2 as dw

    monkeypatch.delenv("FLLIPER_FORMHP_STABLE_ROUND_BUFFERS", raising=False)
    w = dw.DFlashWorkerV2.__new__(dw.DFlashWorkerV2)
    w.server_args = _t.SimpleNamespace(max_running_requests=6)
    w.device = torch.device("cpu")
    w.block_size = 8
    w._draft_block_ids_buf = None
    w._ensure_draft_block_buffers(1)
    ptr = w._draft_block_ids_buf.data_ptr()
    assert w._draft_block_ids_buf.shape[0] == 6
    for bs in (2, 3, 6):
        w._ensure_draft_block_buffers(bs)
        assert w._draft_block_ids_buf.data_ptr() == ptr
    assert w._stable_buffer_cap(1) == 6 and w._stable_buffer_cap(9) == 9
    monkeypatch.setenv("FLLIPER_FORMHP_STABLE_ROUND_BUFFERS", "0")
    assert w._stable_buffer_cap(1) == 1
