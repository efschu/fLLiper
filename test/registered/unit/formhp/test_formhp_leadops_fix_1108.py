"""formhp-leadops-fix-1108: 230v7u (af0c50c17) died 08.11. in ``DfRun.lead_ops`` -- ``int(getattr(req, "req_pool_idx"))`` -> TypeError NoneType.

Log sequence (boot_weg2_dkrnfnvfp4bbar1sw311081741_af0c50c179_1108_174125.D.log): rid 521feb.. prefilled 221 rows (pass 276), ``#801 ABORT RECEIVED`` for it
while that prefill was in flight, ``FINISH-TRACK`` (its result processed -> finished + released), the handback gate (``FORMHP-ROOM-HANDBACK GATE``), then the
RUN offer of the decode batch -> crash. The decode batch was built by ``get_next_batch_to_run`` BEFORE the queued prefill result was processed (overlap); the
handback gate's review A5a (``gate_would_wait``) processed that result BEFORE the launch -- the abort finished the request there, ``release_kv_cache`` set
``req_pool_idx = None`` -- and the already built batch still carried it into ``try_start``.

Pinned here (each red on af0c50c17):
  * the cause: over the REAL ``Scheduler.event_loop_overlap`` -- both pre-launch result paths (the handback gate's A5a pop, ``is_disable_overlap_for_batch``) --
    a request that result finishes leaves the built decode batch before the launch; the batch handed to ``try_start`` / ``run_batch`` has no released row;
    a batch left empty launches nothing;
  * ``drop_finished_before_launch``: filter + the per-row decode preparation redone for the kept rows; only speculative decode batches; a released but
    unfinished row is named (DEFECT) and not filtered;
  * the offer: a released row = named DEFECT + refusal ``row_released`` before ANY side effect (the tail / prep stages are not even asked);
  * ``lead_ops``: a released row raises the named ``RowReleased`` (a ``ChainDtype``), never the TypeError;
  * the switch's except clause: ``compose`` turns ``ChainDtype`` / ``RowReleased`` into a named refusal (it named ``rr.ChainDtype``, which does not exist ->
    AttributeError at the except).
"""

from __future__ import annotations

import logging
import threading
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt.speculative import formhp_df_run as dfr  # noqa: E402
from flliper.srt.speculative import formhp_df_switch as dsw  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------------------------
# stand-ins
# ---------------------------------------------------------------------------------------------------------------------------------
class Req:
    def __init__(self, rid, pool_idx):
        self.rid, self.req_pool_idx = rid, pool_idx
        self.to_finish = None
        self.finished_reason = None
        self.out = []

    def finished(self):
        return self.finished_reason is not None


class Mode:
    def __init__(self, name):
        self.name = name

    def is_decode(self):
        return self.name == "DECODE"

    def is_extend(self):
        return self.name == "EXTEND"

    def is_idle(self):
        return False

    def is_target_verify(self):
        return False


class Spec:
    def __init__(self, none=False):
        self._none = none

    def is_none(self):
        return self._none


class Batch:
    def __init__(self, reqs, mode="DECODE", spec_none=False):
        self.reqs = list(reqs)
        self.forward_mode = Mode(mode)
        self.spec_algorithm = Spec(spec_none)
        self.batch_is_full = True
        self.prepared = 0
        self.filtered = 0
        self.is_extend_in_batch = mode == "EXTEND"
        self.has_grammar = False
        self.return_logprob = False

    def filter_batch(self):
        self.filtered += 1
        self.reqs = [r for r in self.reqs if not r.finished()]

    def prepare_for_decode(self):
        self.prepared += 1

    def is_empty(self):
        return not self.reqs

    def batch_size(self):
        return len(self.reqs)

    def copy(self):
        return self

    def __bool__(self):
        return True


def _finish_released(req):
    """``process_batch_result`` of a request the abort finished: finish + ``release_kv_cache`` (req_to_token_pool.free -> req_pool_idx None)."""
    req.finished_reason = "FINISH_ABORT"
    req.req_pool_idx = None


# ---------------------------------------------------------------------------------------------------------------------------------
# the cause over the real event_loop_overlap
# ---------------------------------------------------------------------------------------------------------------------------------
class StubScheduler:
    """Iteration 1: the prefill of R launches (its result queued, overlap). The abort of R arrives. Iteration 2: the decode batch [A, R] is built (R not finished
    yet), the previous result is processed BEFORE the launch (``path``: the handback gate's A5a, or disable_overlap) -- it finishes + releases R. Iteration 3:
    nothing to run -> on_idle ends the loop."""

    def __init__(self, path, only_r=False):
        self.path = path
        self.gracefully_exit = False
        self._engine_paused = False
        self._formhp_solo = path == "gate"
        self.enable_unified_memory = False
        self.idle_sleeper = None
        self._pending_spill_batch = None
        self.last_batch = None
        self.running_batch = None
        self.is_generation = True
        self.waiting_queue = []
        self.chunked_req = None
        self.it = 0
        self.a = Req("A-live", 3)
        self.r = Req("R-aborted", 5)
        self.only_r = only_r
        self.prefill = Batch([self.r], mode="EXTEND")
        self.launched = []       # (mode, [(rid, req_pool_idx)]) of every batch run_batch launched
        self.offered = []        # rows of every decode batch offered to the RUN (try_start)
        self.request_receiver = types.SimpleNamespace(recv_requests=self._recv)

    def _idle_quiet_skip(self, recv):      # the loop asks this since formhp-z4d-1114
        from flliper.srt.managers.scheduler import Scheduler

        return Scheduler._idle_quiet_skip(self, recv)

    def _recv(self):
        if self.it == 1:
            self.r.to_finish = "FINISH_ABORT"   # #801 ABORT RECEIVED while R's prefill is in flight
        return []

    def process_input_requests(self, recv):
        pass

    def _pdflip_d_ext_commit(self):
        pass

    def _dual_group_lane_tick(self):
        pass

    def _pdflip_d_ext_poll(self):
        pass

    def _pdflip_d_ext_resolve(self, batch):
        pass

    def _apply_war_barrier(self):
        pass

    def _pdflip_post_wake_pass_log(self, batch):
        pass

    def is_disable_overlap_for_batch(self, batch, last_batch=None):
        return self.path == "disable_overlap" and batch is not None and batch.forward_mode.is_decode()

    def get_next_batch_to_run(self, running_batch=None, last_batch=None):
        self.it += 1
        if self.it == 1:
            b = self.prefill
            return types.SimpleNamespace(running_batch=None, batch_to_run=b)
        if self.it == 2:
            # update_running_batch filtered finished rows -- R is not finished yet (its result is still queued); prepare_for_decode reserved its round
            reqs = [self.r] if self.only_r else [self.a, self.r]
            d = Batch(reqs)
            d.prepare_for_decode()
            return types.SimpleNamespace(running_batch=d, batch_to_run=d)
        return types.SimpleNamespace(running_batch=running_batch, batch_to_run=None)

    def _note(self, batch):
        self.launched.append((batch.forward_mode.name, [(r.rid, r.req_pool_idx) for r in batch.reqs]))

    def run_batch(self, batch):
        self._note(batch)
        return types.SimpleNamespace(batch=batch)

    def process_batch_result(self, batch, result):
        for req in batch.reqs:
            if req.to_finish is not None and not req.finished():
                _finish_released(req)

    def launch_batch_sample_if_needed(self, batch_result, batch):
        pass

    def on_idle(self):
        self.gracefully_exit = True

    def _dispatch_concurrent_spill(self, b):
        pass


def _try_start_like_lead_ops(sched, batch):
    """The RUN offer's first read of every row (``lead_ops``: ``int(req.req_pool_idx)``) -- recorded; then refused, so today's round (``run_batch``) launches
    the same batch (both are pinned)."""
    if batch is None or not batch.forward_mode.is_decode():
        return False
    sched.offered.append([(r.rid, r.req_pool_idx) for r in batch.reqs])
    for req in batch.reqs:
        int(req.req_pool_idx)   # TypeError on a released row -- what killed 230v7u
    return False


def _loop(monkeypatch, path, only_r=False):
    from flliper.srt.managers import scheduler as S

    monkeypatch.setattr(rs, "try_start", _try_start_like_lead_ops)
    # the case is a prompt's result still queued while the next batch is built and the abort lands; FORMHP-FIRST-TOKEN-AT-ONCE takes it in the iteration of its launch (what it leaves: a sample a grammar delays)
    monkeypatch.setenv("FLLIPER_FORMHP_FIRST_TOKEN_AT_ONCE", "0")
    if path == "gate":
        monkeypatch.setattr(hooks, "gate_would_wait", lambda self, batch: bool(batch) and batch.forward_mode.is_decode() and bool(self.result_queue))
        monkeypatch.setattr(hooks, "handback_gate", lambda self, batch: None)
        monkeypatch.setattr(hooks, "handback_pre_run", lambda self, batch: None)
        for mod, names in ((S._formhp_pfgap, ("emit",)), (S._formhp_pfpause, ("observe", "emit")), (S._formhp_prefill_first, ("note_iteration",))):
            for nm in names:
                monkeypatch.setattr(mod, nm, lambda *a, **k: None)
        monkeypatch.setattr(S, "_formhp_side_launch", lambda sched, batch: False)
        monkeypatch.setattr(S, "_formhp_side_idle", lambda sched: False)
    s = StubScheduler(path, only_r=only_r)
    err = []

    def _run():
        try:
            S.Scheduler.event_loop_overlap(s)
        except BaseException as e:  # noqa: BLE001
            err.append(e)

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(60.0)
    assert not th.is_alive(), "event_loop_overlap did not finish"
    return s, err


def _reset_counts():
    c = getattr(hooks, "PRELAUNCH_FINISHED", None)   # (absent on af0c50c17: the test then fails on the scheduler's death, the real defect)
    if c is not None:
        c.update(events=0, rows=0, emptied=0)


@pytest.mark.parametrize("path", ["gate", "disable_overlap"])
def test_prelaunch_result_finishing_a_row_never_reaches_the_launch(monkeypatch, caplog, path):
    caplog.set_level(logging.INFO)
    _reset_counts()
    s, err = _loop(monkeypatch, path)
    assert not err, f"the scheduler died: {err[0]!r}"
    assert s.r.finished() and s.r.req_pool_idx is None        # the abort landed with the prefill result, before the launch
    dec = [rows for mode, rows in s.launched if mode == "DECODE"]
    assert s.offered == [[("A-live", 3)]], s.offered          # the RUN offer saw only the live row; no row with req_pool_idx None
    assert dec == [[("A-live", 3)]], s.launched                # and so did the launch
    assert hooks.PRELAUNCH_FINISHED["events"] == 1 and hooks.PRELAUNCH_FINISHED["rows"] == 1
    assert any("FORMHP-PRELAUNCH-FINISHED" in r.getMessage() and "R-aborted"[:12] in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("path", ["gate", "disable_overlap"])
def test_prelaunch_result_emptying_the_batch_launches_nothing(monkeypatch, path):
    _reset_counts()
    s, err = _loop(monkeypatch, path, only_r=True)
    assert not err, f"the scheduler died: {err[0]!r}"
    assert [m for m, _rows in s.launched if m == "DECODE"] == [] and s.offered == [], (s.launched, s.offered)
    assert hooks.PRELAUNCH_FINISHED["emptied"] == 1


# ---------------------------------------------------------------------------------------------------------------------------------
# the helper
# ---------------------------------------------------------------------------------------------------------------------------------
def test_drop_redoes_the_decode_preparation_for_the_kept_rows():
    a, r = Req("a", 1), Req("r", 2)
    _finish_released(r)
    b = Batch([a, r])
    out = hooks.drop_finished_before_launch(None, b, "t")
    assert out is b and [q.rid for q in b.reqs] == ["a"] and b.filtered == 1 and b.prepared == 1 and b.batch_is_full is False


def test_drop_leaves_other_batches_alone():
    r = Req("r", 2)
    _finish_released(r)
    for b in (Batch([Req("a", 1), r], mode="EXTEND"), Batch([Req("a", 1), r], spec_none=True)):
        assert hooks.drop_finished_before_launch(None, b, "t") is b and b.filtered == 0 and len(b.reqs) == 2
    b = Batch([Req("a", 1), Req("c", 4)])
    assert hooks.drop_finished_before_launch(None, b, "t") is b and b.filtered == 0 and b.prepared == 0
    assert hooks.drop_finished_before_launch(None, None, "t") is None


def test_released_but_unfinished_row_is_named_not_filtered(caplog):
    caplog.set_level(logging.INFO)
    r = Req("r-unfin", 2)
    r.req_pool_idx = None
    b = Batch([Req("a", 1), r])
    assert hooks.drop_finished_before_launch(None, b, "t") is b and b.filtered == 0
    assert any("FORMHP-PRELAUNCH-FINISHED DEFECT" in x.getMessage() for x in caplog.records)


# ---------------------------------------------------------------------------------------------------------------------------------
# the offer / lead_ops / switch guards
# ---------------------------------------------------------------------------------------------------------------------------------
def _dfrun(monkeypatch):
    from flliper.srt.speculative import formhp_df_full as dff_mod
    from flliper.srt.speculative import formhp_round_run as rr

    monkeypatch.setattr(rr, "stage_on", lambda: True)
    monkeypatch.setattr(dff_mod, "stage_on", lambda: True)

    def _boom():
        raise AssertionError("the offer asked a stage behind a released row (a side effect before the refusal)")

    w = types.SimpleNamespace()
    return dfr.DfRun(w, _boom, _boom, lambda: None, side_read_fn=lambda: False, reserve_fn=lambda b: 2 * b)


def test_offer_refuses_a_released_row_by_name_before_any_side_effect(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    run = _dfrun(monkeypatch)
    r = Req("521febfebcbd481785f8d362d8d14317", 5)
    _finish_released(r)
    b = Batch([Req("a", 3), r])
    n0 = getattr(dfr, "ROW_RELEASED_DEFECTS", [0])[0]
    assert run.offer(b) == "row_released"                                   # af0c50c17: the offer reads on and asks the tail stage
    assert run.counts.get("row_released") == 1 and dfr.ROW_RELEASED_DEFECTS[0] == n0 + 1
    assert any("DEFECT row_released" in x.getMessage() for x in caplog.records)
    assert "row_released" in dfr.REFUSALS


def test_lead_ops_names_a_released_row(monkeypatch):
    run = _dfrun(monkeypatch)
    i64 = lambda n: torch.zeros(n, dtype=torch.int64)  # noqa: E731
    te = types.SimpleNamespace(lead={"bonus": i64(2), "nsl": i64(2), "words": 0, "i0": 0, "i1": 0}, outs=[None, None, None, None, i64(2), i64(2)],
                               program=types.SimpleNamespace(ops=[]))
    fm = types.SimpleNamespace(new_seq_lens_buf=i64(8), output_tokens_buf=i64(8))
    r = Req("r", 5)
    _finish_released(r)
    with pytest.raises(Exception) as ei:
        run.lead_ops(Batch([Req("a", 3), r]), te, fm)
    assert type(ei.value).__name__ == "RowReleased", repr(ei.value)          # af0c50c17: TypeError int(None) -- the 230v7u death
    assert isinstance(ei.value, dfr.ChainDtype) and "row 1" in str(ei.value)


@pytest.mark.parametrize("cls,name", [("RowReleased", "switch_row_released"), ("ChainDtype", "switch_chain_dtype")])
def test_switch_compose_names_chain_errors(monkeypatch, cls, name):
    exc = getattr(dfr, cls)("lead: row 1")

    def _raise(*a, **k):
        raise exc

    monkeypatch.setattr(dsw, "_compose", _raise)
    stub = types.SimpleNamespace(counts={}, said=[])
    stub._no = lambda by, detail="": stub.said.append(by) or by
    got = dsw.compose(stub, None, (), None)
    assert isinstance(got, str) and got.startswith(name) and stub.said == [name]
    assert name in dsw.REFUSALS
