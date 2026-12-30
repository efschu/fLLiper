# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1105 §14 (Abnahmeboot 230cz, 601ddeb6b): why CXXWARM stopped at bs2 and the keys stayed unarmed.

* the TokenizerManager died at the finish of the batched warm ``/generate`` (SEQ-HASH over prompt ids it never kept) -> every later
  response hung -> CXXWARM's greedy-bs2 phase never came back, no BOOT OK / FAIL;
* ``REALLOC dflash.prepare_lens_gpu`` 8x in the first minute (``"cuda"`` vs ``cuda:0``) -> every armed recording stale -> re-records;
* the selector-accept segment (FORMHP-SEGGRAPH selacc) had no graph for the bs2 key yet -> the tail recording FAILED the key for good
  (now: deferred, the key stays warm; the chain-verify buffers the segment pins are born at the seat count);
* CXXWARM names a dead key / a phase that does not come back AT ONCE (BOOT FAIL), never a silent wait.
"""

from __future__ import annotations

import inspect
import time
import logging
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt import formhp_cxxwarm as cw  # noqa: E402
from flliper.srt.speculative import formhp_round_record as rr  # noqa: E402
from flliper.srt.speculative import formhp_segment_graph as sg  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


class _CpuGraph:
    def capture(self, body):
        self.body = body
        body()

    def replay(self):
        self.body()


class _Rec:
    def __init__(self):
        self.nested_calls = []

    def nested(self, graph, name, keep=(), lookup=None):
        self.nested_calls.append((graph, name))


class _recording:
    def __init__(self, rec):
        self.rec = rec

    def __enter__(self):
        rr._TLS.rec = self.rec
        return self.rec

    def __exit__(self, *a):
        rr._TLS.rec = None


# ---------------------------------------------------------------------------------------------------------------------------------
# the segment graph inside a tail recording, in the profile's capture order (warm-up 2 eager calls, the self-test capture on the 3rd)
# ---------------------------------------------------------------------------------------------------------------------------------
def test_a_segment_without_its_graph_yet_defers_the_recording_and_records_after_its_capture(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_GRAPH", "1")
    seg = sg.SegmentGraph("selacc", switch_env="FLLIPER_FORMHP_SELACC_GRAPH", graph_cls=_CpuGraph, require_cuda=False, warmup=2)
    stats = torch.zeros(2, dtype=torch.int64)

    def body(c):
        return ((c * 2).to(torch.int32),)

    def run(c):
        return seg.run(key_extra=("bs2",), staged=[c], pinned=[stats], body=body, eager=lambda: body(c))

    rec = _Rec()
    c = torch.tensor([1, 2])
    for i in range(3):
        # the tail key's recording rounds come BEFORE the segment has its graph (230cz: a new bs2 key under load): deferred, not dead
        with _recording(rec):
            with pytest.raises(rr.RecordDeferred, match="not captured yet"):
                run(c)
        assert all(e.dead is None for e in seg._ents.values())
        if i < 2:
            assert run(c) is None  # the Python round's eager call: the segment's own warm-up
        else:
            assert run(c)[0].tolist() == [2, 4]  # the self-test capture
    assert seg.counts["record_wait"] == 3
    with _recording(rec):
        out = run(torch.tensor([3, 4]))
    assert rec.nested_calls and rec.nested_calls[-1][1] == "seg.selacc" and out[0].tolist() == [2, 4]  # the captured clone


def test_a_dead_segment_key_is_still_a_key_failure(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_GRAPH", "1")
    seg = sg.SegmentGraph("selacc", switch_env="FLLIPER_FORMHP_SELACC_GRAPH", graph_cls=_CpuGraph, require_cuda=False, warmup=0)
    c = torch.tensor([1])
    key = (("k",), tuple(sg._skey(t) for t in [c]), ())
    e = seg._ents[key] = sg._Entry()
    e.dead = "selftest"
    with _recording(_Rec()):
        with pytest.raises(rr.RecordUnsupported) as ei:
            seg.run(key_extra=("k",), staged=[c], pinned=[], body=lambda x: (x,), eager=lambda: (c,))
    assert not isinstance(ei.value, rr.RecordDeferred)


def test_the_tail_stage_keeps_a_deferred_key_warm():
    """The tail's recording path turns a RecordDeferred into ``_defer`` (key warm past its warm-up, no failure charged)."""
    from flliper.srt.speculative import formhp_cxx_tail as ct

    src = inspect.getsource(ct.CxxTail._record_stretch)
    assert "isinstance(exc, rr.RecordDeferred)" in src and "self._defer(e, rec, exc)" in src


# ---------------------------------------------------------------------------------------------------------------------------------
# buffers whose address the recordings / segment graphs bake: born once
# ---------------------------------------------------------------------------------------------------------------------------------
def test_prepare_length_buffers_are_not_reallocated_for_cuda_vs_cuda0():
    from flliper.srt.speculative import dflash_info_v2 as di

    assert di._same_device(torch.device("cuda", 0), "cuda") is True
    assert di._same_device(torch.device("cuda", 0), "cuda:0") is True
    assert di._same_device(torch.device("cuda", 1), "cuda:0") is False
    assert di._same_device(torch.device("cpu"), "cuda") is False
    assert di._same_device(torch.device("cpu"), "cpu") is True
    x = di.DFlashDraftInputV2.__new__(di.DFlashDraftInputV2)
    for f in ("_prepare_cur_kv_lens_gpu_buf", "_prepare_nxt_kv_lens_gpu_buf"):
        setattr(x, f, None)
    x._ensure_prepare_length_buffers(3, "cpu")
    p0 = x._prepare_cur_kv_lens_gpu_buf.data_ptr()
    gen0 = rr.realloc_generation()
    for bs in (1, 2, 6):
        x._ensure_prepare_length_buffers(bs, "cpu")
    assert x._prepare_cur_kv_lens_gpu_buf.data_ptr() == p0 and rr.realloc_generation() == gen0

    # the profile's shape: ScheduleBatch.device is the STRING "cuda", the buffers live on cuda:0 -- the second call must not re-allocate
    class _CudaBuf:
        device = torch.device("cuda", 0)

        def numel(self):
            return 32

    y = di.DFlashDraftInputV2.__new__(di.DFlashDraftInputV2)
    cur, nxt = _CudaBuf(), _CudaBuf()
    y._prepare_cur_kv_lens_gpu_buf, y._prepare_nxt_kv_lens_gpu_buf = cur, nxt
    y._ensure_prepare_length_buffers(6, "cuda")  # a re-allocation would call torch.empty(device="cuda")
    assert y._prepare_cur_kv_lens_gpu_buf is cur and y._prepare_nxt_kv_lens_gpu_buf is nxt


def test_chain_verify_buffers_are_born_at_the_seat_count():
    from flliper.srt.speculative import dflash_utils as du

    dev = torch.device("cpu")
    key = (dev.index, 7)
    du._DFLASH_CHAIN_VERIFY_BUFFERS.pop(key, None)
    old = du._CHAIN_VERIFY_STABLE_CAP
    try:
        du._CHAIN_VERIFY_STABLE_CAP = 0  # a worker of another test may have set a larger seat count (module-level, order-dependent)
        du.set_chain_verify_stable_cap(6)
        ptrs = set()
        for bs in (1, 2, 3, 5, 6):
            bufs = du._get_or_create_chain_verify_buffers(bs=bs, draft_token_num=7, device=dev)
            assert int(bufs[0].shape[0]) == bs
            ptrs.add(tuple(t.data_ptr() for t in bufs))
        assert len(ptrs) == 1, "a chain-verify buffer moved while the batch grew within the seat count"
        assert du._DFLASH_CHAIN_VERIFY_BUFFERS[key]["cap_bs"] == 6
    finally:
        du._CHAIN_VERIFY_STABLE_CAP = old
        du._DFLASH_CHAIN_VERIFY_BUFFERS.pop(key, None)


# ---------------------------------------------------------------------------------------------------------------------------------
# the TokenizerManager crash that hung CXXWARM
# ---------------------------------------------------------------------------------------------------------------------------------
def test_seq_hash_without_prompt_ids_is_no_crash():
    from flliper.srt.managers import pdflip_seq_hash as sh

    assert sh.mark(sh.sequence(None, [1, 2, 3]), 2048) is None
    assert sh.mark(None, 5) is None
    assert sh.mark([1, 2, 3, 4], 3) is not None


def test_the_batched_generate_paths_keep_the_prompt_ids_for_the_seq_hash():
    from flliper.srt.managers.tokenizer_manager import TokenizerManager

    src = inspect.getsource(TokenizerManager)
    assert src.count("state.pdflip_prompt_ids = tokenized_objs[i].input_ids") == 1
    assert src.count("state.pdflip_prompt_ids = tokenized_obj.input_ids") >= 2  # single path + sequential batch path


# ---------------------------------------------------------------------------------------------------------------------------------
# CXXWARM never waits silently
# ---------------------------------------------------------------------------------------------------------------------------------
ARGS = types.SimpleNamespace(max_running_requests=6, speculative_draft_window_size=2048, speculative_num_draft_tokens=8,
                             chunked_prefill_size=16384)


def _status(dead=None):
    st = {"tail": {"bs1/track=True/interval=256": "armed"}, "prep": {"bs1/block8/g1": "pass"}, "chain": "armed",
          "tail_bs_armed": [1], "prep_bs_pass": [1], "run_rounds": 5}
    if dead:
        st["tail"][dead] = "dead"
        st["dead_why"] = {dead: "recording failed: RecordUnsupported: FORMHP-SEGGRAPH name=selacc ..."}
    return st


def test_a_dead_key_is_a_boot_failure_right_after_its_phase(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_STRICT", "1")
    sent = []
    calls = {"n": 0}

    def status():
        calls["n"] += 1
        return _status("bs2/track=True/interval=256" if len(sent) >= 3 else None)

    assert cw.run(ARGS, lambda js, timeout=None: sent.append((js, timeout)), status) is False
    assert len(sent) == 3, "the phases after the dead key still ran"
    assert any("BOOT FAIL key=tail:bs2/track=True/interval=256 by=recording failed" in m and "after phase" in m for m in caplog.messages)
    assert sent[0][1] == cw.phase_timeout_s()


def test_a_phase_that_does_not_come_back_is_a_boot_failure_by_name(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_STRICT", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_PHASE_S", "30")
    sent = []

    def post(js, timeout=None):
        sent.append(timeout)
        if len(sent) == 2:
            raise TimeoutError("read timed out")

    assert cw.run(ARGS, post, lambda: _status()) is False
    assert sent == [30.0, 30.0]
    assert any("BOOT FAIL phase=grow by=TimeoutError" in m for m in caplog.messages)  # §14d: the 2nd phase (§29: prewarm, then grow)


def test_the_http_driver_passes_the_phase_timeout():
    from flliper.srt.entrypoints import http_server as hs

    src = inspect.getsource(hs._formhp_cxxwarm)
    assert "def _post(js, timeout=None):" in src and "timeout=min(tmo, timeout) if timeout else tmo" in src


# ---------------------------------------------------------------------------------------------------------------------------------
# defect 3: the RUN's round period is the CARD's round (seq-word publish times), never the host's issue period
# ---------------------------------------------------------------------------------------------------------------------------------
def test_run_period_is_the_card_round_not_the_issue_period(monkeypatch):
    import test_formhp_cxxrun_s2b2_1105 as w2  # the RUN world over the real event_loop_overlap (sim card with a round time)

    from flliper.srt.speculative import formhp_round_loop as rl
    from flliper.srt.speculative import formhp_round_run as rrun

    for k, v in (("FLLIPER_FORMHP_CXXLOOP", "1"), ("FLLIPER_FORMHP_CXXLOOP_RUN", "1"), ("FLLIPER_FORMHP_CXXRUN_FULL", "1"),
                 ("FLLIPER_FORMHP_CXXRUN_GRANT", "12")):
        monkeypatch.setenv(k, v)
    rrun.reset_for_tests()
    seen = {"period_ms": [], "metric": []}
    real = rrun._fe_observe

    def obs(v, key):
        if key in seen:
            seen[key].append(float(v))
        return real(v, key)

    monkeypatch.setattr(rrun, "_fe_observe", obs)
    gpu = 0.020
    s, w = w2._loop(rl.lib(), monkeypatch, gpu_s=gpu, launch_s=0.002, max_tokens=90)
    w2._check_streams(w)
    p = sorted(seen["period_ms"])
    assert len(p) >= 10, p
    med = p[len(p) // 2]
    print("CXXRUN-S14-PERIOD", round(med, 2), "min", round(p[0], 2), "n", len(p))
    assert med >= 0.9 * gpu * 1e3, f"period p50 {med:.2f} ms < card round {gpu * 1e3:.0f} ms (the host's issue period?)"
    assert p[0] >= 0.7 * gpu * 1e3, f"a period {p[0]:.2f} ms below the card round"
    # FE metric = card round - best round of the batch size: never the impossible "-17 ms" of an issue period
    assert seen["metric"] and min(seen["metric"]) > gpu * 1e3 * 0.7 - rrun.best_round_ms(w2.ROWS) - 0.01, seen["metric"][:5]


# ---------------------------------------------------------------------------------------------------------------------------------
# defect 2: RUN rounds keep the commit cadence of the captured decode path (230cz: a commit wished on EVERY RUN tick -> 3-4-round runs)
# ---------------------------------------------------------------------------------------------------------------------------------
def test_run_ticks_keep_the_commit_cadence(monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    monkeypatch.setattr(sc, "_commit_every", lambda: 12)
    D = sc.CascadeSwapDriver
    fake = types.SimpleNamespace(state="COMMITTING", COMMITTING="COMMITTING", _replay_tick=False, _last_record_tick=100, ticks=105,
                                 _cancel=False, _everything=lambda job=None: False, job=None)
    assert D._commit_due(fake) is True          # a plain (eager) boundary: at once, as before
    fake._run_cadence = True                     # a RUN round's tick
    assert D._commit_due(fake) is False          # 5 boundaries since the last record < 12
    fake.ticks = 112
    assert D._commit_due(fake) is True
    assert D._part_rounds(fake) == 12            # the part carries the boundaries since the last record (capped at the cadence)
    fake._run_cadence = False
    assert D._part_rounds(fake) == 1


# ---------------------------------------------------------------------------------------------------------------------------------
# S5 regression (regression-boots-1105.md: 601ddeb6b5 x_cxx 26.3 ms per round, the RUN armed in 16 of 640 rounds): an unarmed key costs
# nothing of the stage; a key's learning (self-test rounds, deferrals, closed-gate rounds) is bounded, then the key is LOCKED
# ---------------------------------------------------------------------------------------------------------------------------------
def _tail_stage(monkeypatch, selftest_ms=0.0, arm=False):
    from flliper.srt.speculative import formhp_cxx_tail as ct

    t = ct.CxxTail(types.SimpleNamespace(block_size=8))
    t.disabled = None
    key = (2, True, 256, False, None)
    monkeypatch.setattr(t, "_key", lambda c: (key, ""))
    monkeypatch.setattr(t, "_launch_gates", lambda c: "")
    monkeypatch.setattr(t, "_record_gate", lambda: "")
    monkeypatch.setattr(t, "_ensure_engine", lambda: True)
    calls = {"selftest": 0}

    def selftest(e, c, py_tail):  # the real one records + re-runs on the engine (~100s of ms); here: its cost and a failed arming
        calls["selftest"] += 1
        time.sleep(selftest_ms / 1e3)
        if arm:
            e.state = "armed"
        return None

    monkeypatch.setattr(t, "_selftest", selftest)
    monkeypatch.setattr(t, "_engine_round", lambda e, c: None)
    return t, key, calls


def test_unarmed_key_rounds_cost_nothing_over_the_real_event_loop(monkeypatch, caplog):
    import test_formhp_cxxrun_s2b2_1105 as w2

    from flliper.srt.speculative import formhp_round_loop as rl
    from flliper.srt.speculative import formhp_round_run as rrun

    caplog.set_level(logging.INFO)
    rrun.reset_for_tests()
    t, key, calls = _tail_stage(monkeypatch, selftest_ms=40.0)
    real_init = w2.World.__init__

    def init(self, *a, **k):
        real_init(self, *a, **k)
        self.tail_stage = t

    monkeypatch.setattr(w2.World, "__init__", init)
    s, w = w2._loop(rl.lib(), monkeypatch, run_on=False, max_tokens=160)
    w2._check_streams(w)
    n = len(w.py_rounds)
    e = t.entries[key]
    idle = sorted(t._x_ms.get("idle", []))
    print("CXXRUN-S14-S5 rounds", n, "selftests", calls["selftest"], "idle_p50_ms", round(idle[len(idle) // 2], 4) if idle else None,
          "idle_max_ms", round(idle[-1], 3) if idle else None, "state", e.state, e.dead)
    assert n >= 25
    from flliper.srt.speculative import formhp_cxx_tail as ct

    # bounded learning: at most MAX_TESTS self-test rounds for the key, then LOCKED with one DEFECT line
    assert calls["selftest"] == ct.MAX_TESTS_PER_KEY, calls
    assert e.state == "dead" and str(e.dead).startswith("locked:"), (e.state, e.dead)
    assert sum("DEFECT key_locked" in m for m in caplog.messages) == 1
    # every other round: the stage's own host time ~0 (no staging, no snapshot, no fingerprint, no recording)
    assert len(idle) >= n - ct.MAX_TESTS_PER_KEY - 1
    assert idle[len(idle) // 2] < 0.05 and idle[-1] < 2.0, (idle[len(idle) // 2], idle[-1])
    tests = t._x_ms.get("test", [])
    assert len(tests) == ct.MAX_TESTS_PER_KEY


def test_x_cxx_line_names_armed_test_and_idle(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    t, key, calls = _tail_stage(monkeypatch, arm=True)
    t.rank, t.engine = 0, None
    for _ in range(12):
        t.round(types.SimpleNamespace(batch=None, bs=2), lambda *a: None)
    assert calls["selftest"] == 1 and t.entries[key].state == "armed"
    assert len(t._x_ms["idle"]) == t.warmup and len(t._x_ms["test"]) == 1 and len(t._x_ms["armed"]) == 12 - t.warmup - 1
    t.line()
    assert any("stage=tail x_cxx_ms armed=" in m and " test=" in m and " idle=" in m for m in caplog.messages)


def test_deferrals_and_closed_gates_are_bounded(monkeypatch, caplog):
    from flliper.srt.speculative import formhp_cxx_tail as ct

    caplog.set_level(logging.INFO)
    t, key, calls = _tail_stage(monkeypatch)
    monkeypatch.setattr(t, "_launch_gates", lambda c: "mapper_stream")
    monkeypatch.setattr(t, "_note_wait", lambda why: None)
    for _ in range(t.warmup + ct.MAX_WAITS_PER_KEY + 2):
        t.round(types.SimpleNamespace(batch=None, bs=2), lambda *a: None)
    e = t.entries[key]
    assert e.state == "dead" and "closed gate" in str(e.dead) and calls["selftest"] == 0
    t2, key2, _ = _tail_stage(monkeypatch)
    monkeypatch.setattr(t2, "_launch_gates", lambda c: "chain_gate")  # rows shorter than the window: passes by itself, never locks
    monkeypatch.setattr(t2, "_note_wait", lambda why: None)
    for _ in range(t2.warmup + ct.MAX_WAITS_PER_KEY + 20):
        t2.round(types.SimpleNamespace(batch=None, bs=2), lambda *a: None)
    assert t2.entries[key2].state == "warm"


def test_df_full_check_waits_cost_no_snapshot_and_are_bounded(monkeypatch):
    from flliper.srt.speculative import formhp_df_full as dff

    st = dff.DfFull.__new__(dff.DfFull)
    st.engine_fn = lambda: object()
    st.counts, st._said = {}, set()
    e = dff.Entry(("k",))
    e.state, e.statics, e.runner = "checking", [torch.zeros(3, dtype=torch.int64)], "R"
    st.pending, st.live_now, st.compare_extra = e, None, []
    snaps = []
    monkeypatch.setattr(dff, "snap_set", lambda runner: snaps.append(runner) or [])
    monkeypatch.setattr(dff, "MAX_CHECK_WAITS", 5)
    bs4 = types.SimpleNamespace(seq_lens=torch.zeros(4, dtype=torch.int64), req_pool_indices=torch.zeros(4, dtype=torch.int64))
    for _ in range(9):  # §15c: rounds of another batch size cost no budget (they can never check the key)
        st.after_load("R", bs4)
    assert not snaps and e.state == "checking" and e.check_waits == 0
    other = types.SimpleNamespace(seq_lens=torch.zeros(3, dtype=torch.int32), req_pool_indices=torch.zeros(3, dtype=torch.int32))
    for _ in range(5):  # its own batch size, but not its shape (dtype): a wait
        st.after_load("R", other)
    assert not snaps and e.state == "checking" and e.check_waits == 5
    st.after_load("R", other)
    assert e.state == "dead" and "locked" in str(e.dead)


# ---------------------------------------------------------------------------------------------------------------------------------
# §14d (230db: 7 tail keys still "warm" after the 31 phases -> BOOT FAIL): a key that did not arm in its phase is CAUGHT UP
# (its batch size's phases again, more tokens) until armed or locked; the BOOT FAIL names state + last reason + rounds per key
# ---------------------------------------------------------------------------------------------------------------------------------
class _FakeServer:
    """The scheduler's key states as the warm phases drive them: every posted phase brings ``max_new // per_round`` rounds to the key of
    its batch size / narrowness; a key arms after ``need`` rounds (warm-up + self-test)."""

    def __init__(self, slow_bs=2, need=13):
        self.rounds, self.posted, self.slow_bs, self.need = {}, [], slow_bs, need

    def post(self, js, timeout=None):
        rids = js["rid"] if isinstance(js["rid"], list) else [js["rid"]]
        bs, narrow = len(rids), "-narrow-" in rids[0]
        self.posted.append(rids[0])
        phase = rids[0][len(cw.RID_PREFIX):].split("-narrow-")[0].rsplit("-", 2)[0]  # e.g. catchup1-greedy-bs2 / greedy-bs2
        variant = phase.split("-", 1)[1] if phase.startswith("catchup") else phase
        variant = variant.rsplit("-bs", 1)[0]
        if variant.startswith("grow"):
            return
        if variant.startswith("var"):
            variant = "default"  # §15: a selector-accept variant phase drives the ONE sampling key of its bs (its flags are data)
        # §19: the real key names -- greedy = no sampling tuple, sampling = "/sampling=selacc" (the verdict checks both families per bs)
        key = f"bs{bs}/track=True/interval=256" + ("" if variant == "greedy" else "/sampling=selacc")
        per = 32 if (bs == self.slow_bs and variant == "greedy") else 4   # the slow key: 3 rounds per 96 tokens (needs the longer catch-up)
        sp = js["sampling_params"]
        new = (sp[0] if isinstance(sp, list) else sp)["max_new_tokens"]  # §15: a variant phase names its parameters per request
        self.rounds[key] = self.rounds.get(key, 0) + new // per

    def status(self):
        tail = {k: ("armed" if n >= self.need else "warm") for k, n in self.rounds.items()}
        det = {k: {"seen": n, "tests": 0, "defers": 0, "waits": 0, "last": "warmup" if n < self.need else "-"} for k, n in self.rounds.items()}
        bs_armed = sorted({int(k.split("/")[0][2:]) for k, s in tail.items() if s == "armed"})
        return {"tail": tail, "tail_detail": det, "prep": {f"bs{b}/block8/g": "pass" for b in range(1, 7)}, "chain": "armed",
                "tail_bs_armed": bs_armed, "prep_bs_pass": list(range(1, 7)), "run_rounds": 5}


def test_a_key_short_of_rounds_in_its_phase_is_caught_up_and_arms(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_STRICT", "1")
    srv = _FakeServer()
    assert cw.run(ARGS, srv.post, srv.status) is True
    assert srv.status()["tail"]["bs2/track=True/interval=256"] == "armed"
    assert any("CXXWARM CATCHUP attempt=1" in m and ("tail:bs2/track=True/interval=256," in m or "tail:bs2/track=True/interval=256)" in m) for m in caplog.messages)
    assert any("catchup1-greedy-bs2" in r for r in srv.posted) and not any("catchup1-greedy-bs3" in r for r in srv.posted)
    assert any("BOOT OK" in m for m in caplog.messages)
    # the plan grows the batch-dependent buffers at the seat count FIRST (230db: REARMs when a later phase brought a bigger batch)
    names = [p.name for p in cw.plan(6, 2048, 8, 16384)]
    assert names[:4] == ["prewarm", "grow", "growbs-sampling-bs6", "growbs-narrow-bs6"] and names[4] == "greedy-bs1"  # §29: prewarm first


def test_without_catch_up_the_boot_fail_names_state_reason_and_rounds(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_STRICT", "1")
    monkeypatch.setattr(cw, "CATCHUP_ATTEMPTS", 0)
    srv = _FakeServer()
    assert cw.run(ARGS, srv.post, srv.status) is False
    assert any("BOOT FAIL key=tail:bs2/track=True/interval=256 by=warm (last=warmup seen=3 tests=0 defers=0 waits=0)" in m
               for m in caplog.messages), [m for m in caplog.messages if "BOOT FAIL" in m]


def test_the_tail_stage_names_each_keys_last_reason(monkeypatch):
    t, key, calls = _tail_stage(monkeypatch)
    for _ in range(2):
        t.round(types.SimpleNamespace(batch=None, bs=2), lambda *a: None)
    assert t.entries[key].last_why == "warmup"
    w = types.SimpleNamespace(__dict__={})
    w.__dict__["_cxx_tail_stage"] = t
    st = cw.status(w)
    d = st["tail_detail"]["bs2/track=True/interval=256"]
    assert d["last"] == "warmup" and d["seen"] == 2 and d["tests"] == 0
