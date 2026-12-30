# SPDX-License-Identifier: Apache-2.0
"""formhp-yarnstage-run-1108 (review ropelazy-1108 (1b) HOCH, (3)): staged YaRN inside the C++ round RUN.

Checked (CPU; the REAL StagedYaRNMRotaryEmbedding (original 64, 4 stages), the REAL ``ForwardBatch.compute_spec_mrope_positions``, the REAL
``DfRun._lengths``, the REAL ``SchedRun._consume`` + ``formhp_decodeown.ReleaseList``, the REAL lazy reservation / in-place fill):

* COHERENCE (plausibility, tolerance -- NO bit-equality criterion): a prep "recorded" on a stage-1 batch (the key's static swapped in, no host
  copy allowed) and "replayed" (the same add reading the static) after the OFFER copied rows of stages 1..4 into the static rotates q / k like
  the Python round (old host-offset path) and like the standalone YaRN-f module; after a JOIN (FIRST_ONLY D2D op, executed as the memmove it
  is) likewise; MUTANT: replay without the offset copy -> red.
* the recording reads the static: no H2D inside it (the host copy is forbidden there and the result still carries the offsets).
* CROSSING IN THE RUN: a stage-1 row reaching its threshold leaves (dead + gate retire + release-list entry, no GL-5 key); once the card
  completed its last round (sealed by the switch) it is retracted (stage 2, re-queued, seat event) -- its next positions rotate as stage 2;
  a RUN that ended with the row still in its composition hands it to update_running_batch (``crossing_indices`` takes the flagged row);
  every position a RUN round could read before (the gate's physical bound = block end) rotates as stage 1.
* ``_lengths``: with the key's offset static a stage >= 2 row runs (the brake d6c1a99d7 does not fire, also with its switch on), the block end
  bounds a sub-top row physically, a row at its threshold is refused and flagged; without the static the brake refuses as before.
* fill per row (review (3)): a top-stage row near ctx with a page-rounded kv_allocated_len is covered with the per-row bound, the old bound
  calls it uncovered.
* worker wiring: the offset is the last extra static and the last live tensor (same order).

CPU only (box_pytest.sh), one file, never -n.
"""

from __future__ import annotations

import ctypes
import inspect
import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

torch = pytest.importorskip("torch")

from flliper.srt.layers.rotary_embedding import yarn_staged as ys  # noqa: E402
from flliper.srt.layers.rotary_embedding.mrope import MRotaryEmbedding, YaRNScalingMRotaryEmbedding  # noqa: E402
from flliper.srt.speculative import formhp_df_run as dfr  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_yarn_run as yr  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=60, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

ORIG, HEAD, ROT, BASE = 64, 64, 64, 10000000
SEC = [11, 11, 10]
LA = 8
BLOCK, LAG = 4, 1


def _args():
    from flliper.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))


@pytest.fixture(autouse=True)
def staged(monkeypatch):
    monkeypatch.setitem(ys._LA_CACHE, "v", LA)
    monkeypatch.delenv("FLLIPER_FORMHP_YARN_OFF_STATIC", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXRUN_ROPE_STAGE_GUARD", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXRUN_ROPE_CROSS_EARLY", raising=False)
    monkeypatch.setitem(ys._ACTIVE, "original", ORIG)
    monkeypatch.setitem(ys._ACTIVE, "stages", 4)
    yr.reset_for_tests()
    yield
    yr.reset_for_tests()


@pytest.fixture(scope="module")
def rope():
    _args()
    st = ys.StagedYaRNMRotaryEmbedding(HEAD, ROT, ORIG, BASE, True, 4.0, torch.float32, mrope_section=SEC, mrope_interleaved=True)
    ys._ACTIVE["original"], ys._ACTIVE["stages"] = None, None   # the fixture above sets the geometry per test
    return st


def _ref_module(f):
    if f == 1:
        return MRotaryEmbedding(HEAD, ROT, ORIG, BASE, True, torch.float32, mrope_section=SEC, mrope_interleaved=True)
    return YaRNScalingMRotaryEmbedding(HEAD, ROT, ORIG, BASE, True, float(f), torch.float32, mrope_section=SEC, mrope_interleaved=True)


class Req(types.SimpleNamespace):
    def finished(self):
        return bool(getattr(self, "done", False))


def _req(rid, stage, length):
    return Req(rid=rid, rope_stage=stage, origin_input_ids=list(range(length)), output_ids=[], kv_committed_len=length,
               sampling_params=types.SimpleNamespace(max_new_tokens=None))


class Batch(types.SimpleNamespace):
    @property
    def rope_stages(self):
        if ys.active_geometry() is None:
            return None
        return [int(getattr(r, "rope_stage", 1) or 1) for r in self.reqs]


def _batch(reqs, positions):
    """``positions`` per row: the verify window's first position (block tokens follow)."""
    pos = torch.tensor([[p + j for j in range(BLOCK)] for p in positions], dtype=torch.int64)
    return Batch(reqs=list(reqs), multimodal_inputs=[None] * len(reqs), spec_info=types.SimpleNamespace(positions=pos.flatten()),
                 token_to_kv_pool_allocator=types.SimpleNamespace(page_size=1))


def _mrope(batch):
    from flliper.srt.model_executor.forward_batch_info import ForwardBatch

    fb = object.__new__(ForwardBatch)
    fb.seq_lens = torch.zeros(len(batch.reqs), dtype=torch.int64)
    fb.compute_spec_mrope_positions(types.SimpleNamespace(device="cpu"), batch)
    return fb.mrope_positions


def _python_round(batch, monkeypatch):
    """The reference: the Python round's OLD host-offset path (request_offsets -> H2D -> add)."""
    monkeypatch.setenv("FLLIPER_FORMHP_YARN_OFF_STATIC", "0")
    try:
        return _mrope(Batch(**{k: v for k, v in vars(batch).items() if k not in (yr.STATIC, yr._KEY)}))
    finally:
        monkeypatch.delenv("FLLIPER_FORMHP_YARN_OFF_STATIC")


def _record(batch, monkeypatch):
    """The key's recording on ``batch`` (its own Python round first, as the worker does): the static = a copy of the live tensor, swapped in for
    the attribute; inside, a host copy is forbidden (HostInputFence); returns (de, replay) -- ``replay()`` re-runs the recorded add (it reads the
    static's memory and nothing of the host's present stages)."""
    _mrope(batch)                                          # the round's own prep builds the batch's offset tensor
    live = getattr(batch, yr.STATIC)
    static = torch.empty_like(live)
    static.copy_(live)
    rec_stages = [int(r.rope_stage) for r in batch.reqs]

    def no_h2d(*a, **k):
        raise AssertionError("host -> device copy inside the recording")

    def replay(seq_positions):
        b = Batch(reqs=[types.SimpleNamespace(rope_stage=s) for s in rec_stages], multimodal_inputs=[None] * len(rec_stages),
                  spec_info=types.SimpleNamespace(positions=seq_positions), **{yr.STATIC: static, yr._KEY: getattr(batch, yr._KEY)})
        with monkeypatch.context() as m:
            m.setattr(yr, "_h2d", no_h2d)
            return _mrope(b)

    de = types.SimpleNamespace(static_names=["seq_lens", "req_pool_indices", "bonus_tokens", yr.STATIC],
                               statics=[torch.zeros(len(rec_stages)), torch.zeros(len(rec_stages)), torch.zeros(len(rec_stages)), static])
    return de, replay


def _rotate(st, pos3, seed=3):
    g = torch.Generator().manual_seed(seed)
    T = int(pos3.shape[1])
    q = torch.randn(T, 2 * HEAD, generator=g)
    k = torch.randn(T, HEAD, generator=g)
    return st.forward_native(pos3, q.clone(), k.clone()), (q, k)


def _close(a, b):
    return all(torch.allclose(x, y, rtol=1e-5, atol=1e-5) for x, y in zip(a, b))


def _positions_in_stages():
    # one row per stage, positions inside the stage's block and past the previous block (the rows that were wrong in the RUN)
    return [(1, 5), (2, ORIG + 9), (3, 2 * ORIG + 17), (4, 3 * ORIG + 30)]


# ---- coherence: offer --------------------------------------------------------------------------------------------------------------
def test_offer_rows_of_stages_1_to_4_rotate_in_the_replayed_prep_like_the_python_round(rope, monkeypatch):
    rows = _positions_in_stages()
    rec_batch = _batch([_req(i, 1, 10) for i in range(4)], [1, 2, 3, 4])        # recorded at boot: every row stage 1 (zero offsets)
    de, replay = _record(rec_batch, monkeypatch)
    batch = _batch([_req(i, f, p) for i, (f, p) in enumerate(rows)], [p for _f, p in rows])
    assert yr.offer_copy(de, batch) is None                                    # the offer's copy into the key's static
    got = replay(batch.spec_info.positions)
    ref = _python_round(batch, monkeypatch)
    assert torch.equal(got, ref)                                               # int positions: equal values
    (q1, k1), (q, k) = _rotate(rope, got)
    (q2, k2), _ = _rotate(rope, ref)
    assert _close((q1, k1), (q2, k2))
    # plausibility against the standalone YaRN-f module of each row (the offset selects block f)
    for i, (f, p) in enumerate(rows):
        sl = slice(i * BLOCK, (i + 1) * BLOCK)
        base = batch.spec_info.positions.view(4, BLOCK)[i].unsqueeze(0).repeat(3, 1)
        qr, kr = _ref_module(f).forward_native(base, q[sl].clone(), k[sl].clone())
        assert torch.allclose(q1[sl], qr, rtol=1e-4, atol=1e-4) and torch.allclose(k1[sl], kr, rtol=1e-4, atol=1e-4), f
    assert yr.counts().get("offer_copies_staged") == 1


def test_mutant_replay_without_the_offset_copy_rotates_wrong(rope, monkeypatch):
    rows = _positions_in_stages()
    de, replay = _record(_batch([_req(i, 1, 10) for i in range(4)], [1, 2, 3, 4]), monkeypatch)
    batch = _batch([_req(i, f, p) for i, (f, p) in enumerate(rows)], [p for _f, p in rows])
    got = replay(batch.spec_info.positions)                                    # MUTANT: no offer copy -- the recorded zero delta
    ref = _python_round(batch, monkeypatch)
    assert not torch.equal(got, ref)
    assert not _close(_rotate(rope, got)[0], _rotate(rope, ref)[0])


def test_the_recording_reads_the_static_and_copies_nothing_from_the_host(monkeypatch):
    batch = _batch([_req(0, 1, 10), _req(1, 3, 10)], [3, 2 * ORIG + 1])
    de, replay = _record(batch, monkeypatch)
    static = de.statics[-1]
    assert static.tolist() == [0, ys.stage_offsets(ORIG, 4)[3]]
    out = replay(batch.spec_info.positions)                                    # host copy forbidden inside
    assert torch.equal(out, _python_round(batch, monkeypatch))
    static.fill_(0)                                                            # a later offer of stage-1 rows (zeros) is read by the replay too
    assert torch.equal(replay(batch.spec_info.positions)[0], batch.spec_info.positions)


def test_the_offset_tensor_is_cached_per_batch_one_host_copy_per_stage_change(monkeypatch):
    n = {"h2d": 0}
    real = yr._h2d

    def spy(offs, device):
        n["h2d"] += 1
        return real(offs, device)

    monkeypatch.setattr(yr, "_h2d", spy)
    batch = _batch([_req(0, 1, 10), _req(1, 2, 10)], [3, ORIG + 1])
    for _ in range(5):
        _mrope(batch)                                                          # five Python rounds of the same composition
    assert n["h2d"] == 1
    batch.reqs[0].rope_stage = 2                                               # a stage change: one copy
    _mrope(batch)
    assert n["h2d"] == 2


def test_an_index_less_device_request_hits_the_cache_of_an_indexed_tensor():
    assert yr._same_device(torch.device("cuda", 0), "cuda") and yr._same_device(torch.device("cuda", 1), torch.device("cuda", 1))
    assert not yr._same_device(torch.device("cuda", 0), "cuda:1") and not yr._same_device(torch.device("cpu"), "cuda")
    assert yr._same_device(torch.device("cpu"), "cpu") and yr._same_device(torch.device("cpu"), None)


def test_without_a_staged_rotary_nothing_changes(monkeypatch):
    monkeypatch.setitem(ys._ACTIVE, "original", None)
    batch = _batch([_req(0, 1, 10)], [7])
    out = _mrope(batch)
    assert torch.equal(out[0], batch.spec_info.positions) and getattr(batch, yr.STATIC, None) is None


# ---- coherence: join ---------------------------------------------------------------------------------------------------------------
def _exec_d2d(op):
    assert int(op.kind) == rl.OP_D2D and int(op.flags) & rl.F_FIRST_ONLY
    ctypes.memmove(int(op.a), int(op.b), int(op.n))                            # the engine's D2D, on host memory


def test_join_writes_the_successor_rows_offsets_by_a_first_only_d2d(rope, monkeypatch):
    rows = _positions_in_stages()
    de, replay = _record(_batch([_req(i, 1, 10) for i in range(4)], [1, 2, 3, 4]), monkeypatch)
    old = _batch([_req(i, f, p) for i, (f, p) in enumerate(rows)], [p for _f, p in rows])
    assert yr.offer_copy(de, old) is None
    # the successor: row 0 left, a stage-3 request joined at the end (the same key: bs 4)
    jr = _req(9, 3, 2 * ORIG + 40)
    new = _batch([*old.reqs[1:], jr], [ORIG + 9, 2 * ORIG + 17, 3 * ORIG + 30, 2 * ORIG + 40])
    op, src = yr.join_op(de, new, rl)
    assert op is not None and src is getattr(new, yr.STATIC)
    _exec_d2d(op)
    got = replay(new.spec_info.positions)
    ref = _python_round(new, monkeypatch)
    assert torch.equal(got, ref)
    assert _close(_rotate(rope, got)[0], _rotate(rope, ref)[0])
    # MUTANT: the join without its op -- the successor reads the previous composition's offsets
    de2, replay2 = _record(_batch([_req(i, 1, 10) for i in range(4)], [1, 2, 3, 4]), monkeypatch)
    assert yr.offer_copy(de2, old) is None
    bad = replay2(new.spec_info.positions)
    assert not torch.equal(bad, ref)


def test_join_without_the_static_composes_no_op_and_a_shape_clash_refuses():
    de = types.SimpleNamespace(static_names=["seq_lens"], statics=[torch.zeros(2)])
    assert yr.join_op(de, _batch([_req(0, 2, 10)], [ORIG + 1]), rl) == (None, None)
    de = types.SimpleNamespace(static_names=[yr.STATIC], statics=[torch.zeros(3, dtype=torch.int64)])
    with pytest.raises(ValueError):
        yr.join_op(de, _batch([_req(0, 2, 10)], [ORIG + 1]), rl)


def test_compose_puts_the_offset_op_among_the_first_only_statics():
    from flliper.srt.speculative import formhp_df_switch as sw

    src = inspect.getsource(sw._compose)
    i = src.index("off_op, off_src = _yr.join_op(de, new, rl)")
    assert i < src.index("verify_part = [*st_ops, *lead_ops") and "st_ops.append(off_op)" in src
    assert 'raise Refuse("switch_statics", str(exc))' in src


# ---- _lengths: the brake and the fix ------------------------------------------------------------------------------------------------
def _self(width=1 << 20):
    rt = types.SimpleNamespace(req_to_token=torch.zeros(1, width, dtype=torch.int32))
    return types.SimpleNamespace(w=types.SimpleNamespace(model_runner=types.SimpleNamespace(req_to_token_pool=rt)), reserve_fn=lambda b: 2 * b, grant=64)


def test_lengths_with_the_static_runs_stage_two_rows_and_bounds_at_the_block_end():
    b = _batch([_req(0, 1, 10), _req(1, 2, ORIG + 10), _req(2, 4, 3 * ORIG + 10)], [10, ORIG + 10, 3 * ORIG + 10])
    lens = dfr.DfRun._lengths(_self(), b, 3, BLOCK, LAG, ("k", False, 0), off_static=True)
    assert not isinstance(lens, str), lens
    assert list(lens.phys) == [ORIG, 2 * ORIG, 1 << 20]                      # block ends for stages 1 / 2, the top stage only by the width
    assert yr.counts().get("refused_brake") is None


def test_lengths_brake_switch_on_does_not_fire_with_the_static(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_ROPE_STAGE_GUARD", "1")
    b = _batch([_req(1, 3, 2 * ORIG + 10)], [2 * ORIG + 10])
    assert not isinstance(dfr.DfRun._lengths(_self(), b, 1, BLOCK, LAG, ("k", False, 0), off_static=True), str)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_ROPE_STAGE_GUARD", "0")          # the fix's bound is not the brake: it stays with the switch off
    lens = dfr.DfRun._lengths(_self(), b, 1, BLOCK, LAG, ("k", False, 0), off_static=True)
    assert list(lens.phys) == [3 * ORIG]


def test_lengths_without_the_static_keeps_the_brake():
    b = _batch([_req(1, 2, ORIG + 10)], [ORIG + 10])
    assert dfr.DfRun._lengths(_self(), b, 1, BLOCK, LAG, ("k", False, 0), off_static=False) == "rope_stage"
    assert yr.counts().get("refused_brake") == 1


def test_lengths_static_switched_off_keeps_the_brake(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_YARN_OFF_STATIC", "0")
    b = _batch([_req(1, 2, ORIG + 10)], [ORIG + 10])
    assert dfr.DfRun._lengths(_self(), b, 1, BLOCK, LAG, ("k", False, 0), off_static=True) == "rope_stage"


def test_a_row_at_its_crossing_threshold_is_refused_and_not_flagged():
    """review yarnstage-run-1108 (1c): refused by name, NOT flagged -- the Python rounds carry it to its own crossing (no forced re-prefill of a
    request that may finish inside the band); the Python check fires at n + lookahead >= block end as without a RUN."""
    ca = ORIG - yr.cross_margin(BLOCK, LAG)
    r = _req(0, 1, ca)
    lens = dfr.DfRun._lengths(_self(), _batch([r], [ca]), 1, BLOCK, LAG, ("k", False, 0), off_static=True)
    assert lens == "rope_stage" and getattr(r, "_rope_cross_due", False) is False
    assert yr.counts().get("refused_at_threshold") == 1
    assert ca + LA < ORIG and ys.crossing_indices([r]) == []
    r.output_ids = [1] * (ORIG - LA - ca)                                        # the Python rounds reach n + lookahead = block end
    assert ys.crossing_indices([r]) == [0]


# ---- the crossing inside the RUN ----------------------------------------------------------------------------------------------------
class Drv:
    def __init__(self):
        self.retired, self.asked, self.comps = [], [], []

    def retire(self, i):
        self.retired.append(int(i))

    def request(self, what):
        self.asked.append(what)


class Sched:
    def __init__(self):
        self.server_args = types.SimpleNamespace()
        self.queued, self.notes = [], []
        self.grow = {}

    def process_batch_result(self, batch, result):
        for r in batch.reqs:
            if not r.finished():
                r.output_ids.extend([1] * self.grow.get(r.rid, BLOCK))

    def _969ad_note_retract(self, req, why):
        self.notes.append(why)

    def _add_request_to_queue(self, req, is_retracted=False):
        self.queued.append((req, is_retracted))


def _run_state(batch, leave=True):
    from flliper.srt.speculative import formhp_decodeown as do
    from flliper.srt.speculative import formhp_round_run_sched as rs

    st = rs.SchedRun(types.SimpleNamespace(cxxrun_result=lambda b, o: None))
    st.driver = Drv()
    st.batch = batch
    st.comps = [(0, batch)]
    st.dead = {}
    st.plan = None
    st.leave_on = leave
    st.rel = do.ReleaseList() if leave else None
    return st


def _consume(st, sched, rnd):
    st._consume(sched, types.SimpleNamespace(round=rnd, rows=len(st.batch.reqs), gen=0))


def test_a_row_reaching_its_threshold_leaves_and_is_retracted_after_its_last_round(rope, monkeypatch):
    from flliper.srt.managers import schedule_batch as sb

    released = []
    monkeypatch.setattr(sb, "release_req", lambda **kw: released.append((kw["req"].rid, kw["retain"])))
    ca = ORIG - yr.cross_margin(BLOCK, LAG)
    a, b = _req("a", 1, ca - 2 * BLOCK), _req("b", 2, ORIG + 3)
    batch = _batch([a, b], [ca - 2 * BLOCK, ORIG + 3])
    batch.req_to_token_pool = batch.token_to_kv_pool_allocator = batch.tree_cache = object()
    yr.arm_rows(batch.reqs, BLOCK, LAG)
    assert a._rope_cross_at == ca and b._rope_cross_at == 2 * ORIG - yr.cross_margin(BLOCK, LAG)
    sched = Sched()
    st = _run_state(batch)
    _consume(st, sched, 10)                                                    # a: ca - BLOCK -- not yet
    assert st.dead == {} and st.driver.retired == []
    _consume(st, sched, 11)                                                    # a reaches ca: it leaves
    assert st.dead == {0: 11} and st.driver.retired == [0] and a._rope_cross_due is True
    assert len(st.rel) == 1 and st.rel.items[0][3] is None                     # no GL-5 key: the retract inserts nothing into the tree
    assert st.driver.asked == []                                               # no RUN end: the other row decodes on
    # the RUN's positions for row a stayed inside block 1: the gate's physical bound is the block end (phys = ORIG) -- they rotate as stage 1
    lens = dfr.DfRun._lengths(_self(), _batch([_req("x", 1, 10)], [0]), 1, BLOCK, LAG, ("k", False, 0), off_static=True)
    assert list(lens.phys) == [ORIG]
    last = torch.arange(ORIG - BLOCK, ORIG).unsqueeze(0).repeat(3, 1)
    q = torch.randn(BLOCK, 2 * HEAD, generator=torch.Generator().manual_seed(5))
    k = torch.randn(BLOCK, HEAD, generator=torch.Generator().manual_seed(6))
    assert _close(rope.forward_native(last, q.clone(), k.clone()), _ref_module(1).forward_native(last, q.clone(), k.clone()))
    # the switch takes the row out (S = 14): sealed at 13, due once the card completed round 13
    st.batch = _batch([b], [ORIG + 3])
    st.batch.req_to_token_pool = st.batch.token_to_kv_pool_allocator = st.batch.tree_cache = object()   # a composition's pools (ScheduleBatch)
    st.comps.append((14, st.batch))
    st.rel.seal(13, only=[a])
    assert st.rel.due(12) == 0 and sched.queued == []
    assert st.rel.due(13) == 1
    assert released == [("a", False)] and a.rope_stage == 2 and sched.queued == [(a, True)] and a._rp_yarn == (1, 2)
    assert sched.notes == ["retract_rope_crossings"] and st.seat_ev == "rope_cross" and a._rope_cross_due is False
    assert yr.counts()["cross_detected"] == 1 and yr.counts()["cross_retracted"] == 1
    # re-prefilled at stage 2: its next positions (past the old block end) rotate as stage 2 (the YaRN-2 module), in the RUN as in Python
    nxt = _batch([a], [ORIG + 2])
    de, replay = _record(_batch([_req("z", 1, 10)], [1]), monkeypatch)
    assert yr.offer_copy(de, nxt) is None
    got = replay(nxt.spec_info.positions)
    assert torch.equal(got, _python_round(nxt, monkeypatch))
    (q1, k1), (q0, k0) = _rotate(rope, got)
    base = nxt.spec_info.positions.unsqueeze(0).repeat(3, 1)
    assert _close((q1, k1), _ref_module(2).forward_native(base, q0.clone(), k0.clone()))


def test_the_retract_waits_until_the_successor_ran_its_first_round(monkeypatch):
    """A successor that never issued round S is taken back at the RUN's end (_end_unseen_switch) -- the retract must not run before round S was
    consumed; at the final flush a reverted composition holds the row again -> handed, never retracted."""
    from flliper.srt.managers import schedule_batch as sb

    released = []
    monkeypatch.setattr(sb, "release_req", lambda **kw: released.append(kw["req"].rid))
    ca = ORIG - yr.cross_margin(BLOCK, LAG)
    a, b = _req("a", 1, ca - 1), _req("b", 2, ORIG + 3)
    batch = _batch([a, b], [ca - 1, ORIG + 3])
    yr.arm_rows(batch.reqs, BLOCK, LAG)
    sched = Sched()
    st = _run_state(batch)
    st.driver.consumed = types.SimpleNamespace(value=6)
    _consume(st, sched, 5)
    succ = _batch([b], [ORIG + 3])
    succ.req_to_token_pool = succ.token_to_kv_pool_allocator = succ.tree_cache = object()
    st.batch = succ
    st.comps.append((8, succ))
    st.rel.seal(7, only=[a])
    st.driver.consumed.value = 8                                               # round 7 done, round 8 (the successor's first) not yet
    assert st.rel.due(7) == 1 and released == [] and len(st.rel) == 1 and st.rel.items[0][2] == 8
    assert yr.counts()["cross_wait_successor"] == 1
    # the RUN ends before round 8: revert to the composition with the row, final flush -> handed, no retract
    st.comps.pop()
    st.batch = batch
    st.__dict__["_rel_final"] = True
    assert st.rel.flush_all() == 1 and released == [] and yr.counts()["cross_handed"] == 1
    st.__dict__["_rel_final"] = False
    # the other way: the successor ran round 8 -> due(8) retracts
    st2 = _run_state(_batch([a, b], [ca - 1, ORIG + 3]))
    a._rope_cross_at, a._rope_cross_due = ca, False
    st2.driver.consumed = types.SimpleNamespace(value=6)
    _consume(st2, sched, 5)
    st2.batch = succ
    st2.comps.append((8, succ))
    st2.rel.seal(7, only=[a])
    st2.driver.consumed.value = 9
    assert st2.rel.due(8) == 1 and released == ["a"]


def test_a_run_ending_before_the_switch_hands_the_row_to_update_running_batch(monkeypatch):
    from flliper.srt.managers import schedule_batch as sb

    monkeypatch.setattr(sb, "release_req", lambda **kw: (_ for _ in ()).throw(AssertionError("no retract while the row is in the batch")))
    ca = ORIG - yr.cross_margin(BLOCK, LAG)
    a, b = _req("a", 1, ca - 1), _req("b", 1, 10)
    batch = _batch([a, b], [ca - 1, 10])
    yr.arm_rows(batch.reqs, BLOCK, LAG)
    sched = Sched()
    st = _run_state(batch)
    _consume(st, sched, 3)
    assert st.dead == {0: 3}
    st.rel.seal(5)                                                             # the RUN's end (no switch took the row)
    assert st.rel.flush_all() == 1 and sched.queued == []
    assert yr.counts()["cross_handed"] == 1
    assert ys.crossing_indices(batch.reqs) == [0]                              # update_running_batch retracts it at once


def test_a_row_that_finished_meanwhile_is_not_retracted(monkeypatch):
    from flliper.srt.managers import schedule_batch as sb

    monkeypatch.setattr(sb, "release_req", lambda **kw: (_ for _ in ()).throw(AssertionError("no retract of a finished request")))
    ca = ORIG - yr.cross_margin(BLOCK, LAG)
    a = _req("a", 1, ca)
    batch = _batch([a, _req("b", 1, 10)], [ca, 10])
    yr.arm_rows(batch.reqs, BLOCK, LAG)
    st = _run_state(batch)
    _consume(st, Sched(), 1)
    a.done = True
    st.batch = _batch([batch.reqs[1]], [10])
    st.rel.seal(2, only=[a])
    assert st.rel.due(2) == 1 and yr.counts()["cross_finished"] == 1


def test_without_leave_in_run_the_crossing_ends_the_run_and_flags_the_row():
    ca = ORIG - yr.cross_margin(BLOCK, LAG)
    a = _req("a", 1, ca)
    batch = _batch([a, _req("b", 1, 10)], [ca, 10])
    yr.arm_rows(batch.reqs, BLOCK, LAG)
    st = _run_state(batch, leave=False)
    _consume(st, Sched(), 1)
    assert st.driver.asked == ["finish"] and a._rope_cross_due is True and ys.crossing_indices(batch.reqs) == [0]


def test_a_top_stage_row_never_crosses():
    r = _req("t", 4, 3 * ORIG + 10)
    yr.arm_rows([r], BLOCK, LAG)
    assert r._rope_cross_at is None


def test_take_switch_retires_a_crossing_row_that_rides_into_the_successor():
    src = inspect.getsource(__import__("flliper.srt.speculative.formhp_round_run_sched", fromlist=["x"])._take_switch)
    assert 'if _finished(r) or getattr(r, "_rope_cross_due", False) is True:' in src


# ---- the fill bound per row (review (3)) -------------------------------------------------------------------------------------------
class StagedFake:
    """A staged lazy cache stand-in (``stage_offsets``) grown through the REAL lazy branch; capacity = OFF[4] + 4 x original + lookahead."""

    def __init__(self, capacity):
        from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as lc
        from flliper.srt.layers.rotary_embedding.base import RotaryEmbedding

        self._ensure = RotaryEmbedding._ensure_cos_sin_cache_length
        self.rotary_dim = 4
        self.stage_offsets = ys.stage_offsets(ORIG, 4)
        self.cos_sin_cache = lc.reserve(self, capacity, 4, torch.device("cpu"), torch.float32)
        assert self.cos_sin_cache is not None

    def _ensure_cos_sin_cache_length(self, n):
        return self._ensure(self, n)

    def _relinquish_lazy_cos_sin_cache(self, *a, **k):  # pragma: no cover - never reached (the event fill never reallocates)
        raise AssertionError("relinquished")

    def _build_cos_sin_rows(self, start, end, *, device=None, dtype=None):
        return torch.arange(start, end, dtype=torch.float32).unsqueeze(1).repeat(1, 4)


def test_a_top_stage_row_near_ctx_is_covered_with_the_per_row_bound(monkeypatch):
    from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as lc
    from flliper.srt.speculative import formhp_rope_event as rev

    monkeypatch.setattr(lc, "lazy_chunk_rows", lambda: 16)
    for m in list(lc._LAZY_MODULES):
        lc.drop(m)
    rev.reset_for_tests()
    off4 = ys.stage_offsets(ORIG, 4)[4]
    cap = off4 + 4 * ORIG + LA
    m = StagedFake(cap)
    try:
        ctx = 4 * ORIG
        r = _req("t", 4, ctx - 40)
        r.kv_allocated_len = ctx + 16                                          # page-rounded past ctx
        w = types.SimpleNamespace(model_runner=types.SimpleNamespace(_rope_lazy_batch_margin=4), block_size=BLOCK)
        b = Batch(reqs=[r])
        assert rev.fill_for_run(w, b, where="offer").startswith("uncovered")  # the old bound: kv_allocated_len taken as a position
        end = ctx + LA                                                         # the gate's exclusive bound (max_phys <= row width = ctx + lookahead)
        assert rev.fill_for_run(w, b, where="offer", row_ends=[end]) is None
        assert m._lazy_cos_sin.filled >= end - 1 + off4                        # every row the RUN can read is written
        assert yr.staged_need([r], [end]) == end - 1 + off4 < cap
    finally:
        for mm in list(lc._LAZY_MODULES):
            lc.drop(mm)
        rev.reset_for_tests()


def test_the_offer_and_the_join_pass_the_per_row_ends():
    from flliper.srt.speculative import formhp_df_switch as sw

    src = inspect.getsource(dfr.DfRun.offer)
    assert 'fill_for_run(w, batch, where="offer", row_ends=' in src and src.index("max_phys = [") < src.index("fill_for_run(")
    assert "_yr.offer_copy(de, batch)" in src and "_yr.arm_rows(batch.reqs, block, lag)" in src
    assert "off_static=_yr.has_static(de)" in src
    src = inspect.getsource(sw._compose)
    assert 'where="join", row_ends=' in src and "_yr.arm_rows(jreqs, block, lag)" in src


# ---- worker wiring --------------------------------------------------------------------------------------------------------------------
def test_worker_takes_the_offset_as_the_last_static_and_live_tensor(monkeypatch):
    from flliper.srt.speculative import dflash_worker_v2 as dw

    src = inspect.getsource(dw)
    i_live = src.index("+ _yarn_off_live(batch),")
    i_track = src.index('+ ([batch.mamba_track_indices] if isinstance(getattr(batch, "mamba_track_indices", None), torch.Tensor) else [])')
    assert i_track < i_live
    j_track = src.index('_dff_extra.append((batch, "mamba_track_indices"))')
    j_off = src.index("_dff_extra.append((batch, _YSTATIC))")
    assert j_track < j_off < src.index("_dff.after_verify(")
    b = types.SimpleNamespace(**{yr.STATIC: torch.zeros(2, dtype=torch.int64)})
    assert len(dw._yarn_off_live(b)) == 1
    monkeypatch.setenv("FLLIPER_FORMHP_YARN_OFF_STATIC", "0")
    assert dw._yarn_off_live(b) == []
    monkeypatch.delenv("FLLIPER_FORMHP_YARN_OFF_STATIC")
    monkeypatch.setitem(ys._ACTIVE, "original", None)
    assert dw._yarn_off_live(b) == []


def test_effect_lines_name_offer_stages_and_crossings(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    de, _replay = _record(_batch([_req(i, 1, 10) for i in range(2)], [1, 2]), monkeypatch)
    yr.offer_copy(de, _batch([_req(0, 1, 5), _req(1, 3, 2 * ORIG + 1)], [5, 2 * ORIG + 1]))
    assert any("FORMHP-YARN-RUN offer stages=[1, 3]" in m for m in caplog.messages)
