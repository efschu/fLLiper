# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b S3 (review F1, 12.11.): the abort of a stage pass reaches the requests of a REAL ForwardBatch.

The earlier tests set ``fb.reqs`` by hand on a SimpleNamespace; the real ForwardBatch had no such field, so in operation nothing was marked and the aborted
pass's prefix went into the radix tree. Pinned here:
  * ForwardBatch declares ``reqs`` (default None) and ``init_new`` hands ``batch.reqs`` over by reference (ast: the constructor call carries ``reqs=batch.reqs``);
  * a REAL ForwardBatch dataclass instance with ``reqs`` goes through a stage pass that raises: every unfinished request has insert off + to_finish ABORT,
    a finished one is left alone, origin_input_ids untouched;
  * the rids reach the mailbox; ``scheduler_tick`` hands each (once) to ``Scheduler.abort_request`` as an AbortReq -- the mid-chunk path;
  * a ForwardBatch without request objects still reaches the scheduler by its rids.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import ast
import dataclasses
import inspect
import os
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_pf2b_exec_1109 as T  # noqa: E402

from test_formhp_pf2b_exec_1109 import _reset  # noqa: E402,F401 -- the executor world's autouse fixture

from flliper.srt import formhp_pf2b_exec as X  # noqa: E402
from flliper.srt.model_executor import forward_batch_info as FBI  # noqa: E402


class Rq:
    def __init__(self, rid, done=False):
        self.rid, self.skip_radix_cache_insert, self.to_finish, self.origin_input_ids = rid, False, None, [1, 2, 3]
        self._done = done

    def finished(self):
        return self._done


def real_fb(lens, rqs=None, rids=None):
    n = len(lens)
    t = sum(lens)
    return FBI.ForwardBatch(forward_mode=FBI.ForwardMode.EXTEND, batch_size=n, input_ids=torch.arange(t) + 100, req_pool_indices=torch.arange(1, n + 1),
                            seq_lens=torch.tensor(lens), out_cache_loc=torch.zeros(t, dtype=torch.int64), seq_lens_sum=t,
                            extend_seq_lens_cpu=list(lens), extend_prefix_lens_cpu=[0] * n, return_logprob=False, reqs=rqs, rids=rids)


def test_forward_batch_declares_reqs_and_init_new_hands_the_schedule_batchs_list_over():
    f = {x.name: x for x in dataclasses.fields(FBI.ForwardBatch)}
    assert "reqs" in f and f["reqs"].default is None
    tree = ast.parse(__import__("textwrap").dedent(inspect.getsource(FBI.ForwardBatch.init_new)))
    ok = [k for c in ast.walk(tree) if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "cls" or getattr(getattr(c, "func", None), "id", "") == "ForwardBatch"
          for k in c.keywords if k.arg == "reqs" and ast.unparse(k.value) == "batch.reqs"]
    assert ok, "init_new must pass reqs=batch.reqs into the constructor"


def _abort_world(fb_rqs, rids=None):
    calls = {"n": 0}

    def boom(blk, l0, l1):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("cuda says no")

    ex, ep, ctl, holder, finals, haus = T.make([("5090", 0, 4), ("3080a", 4, 8)], swap=T.FakeSwap(), stage_fn=boom)
    X._ABORT_MAILBOX.clear()
    return ex, real_fb([12, 6], rqs=fb_rqs, rids=rids)


def test_a_real_forward_batch_marks_its_requests_and_feeds_the_scheduler_tick():
    rqs = [Rq("r0"), Rq("r1"), Rq("r2", done=True)]
    ex, fb = _abort_world(rqs)
    assert ex.on_forward(T.MR, fb) is None
    assert ex.run.phase == "ended" and "cuda says no" in ex.run.reason, (ex.run.phase, ex.run.reason)
    live = rqs[:2]
    assert all(r.skip_radix_cache_insert is True and r.to_finish is not None and "cuda says no" in r.to_finish.message for r in live)
    assert all(r.origin_input_ids == [1, 2, 3] for r in rqs)
    assert rqs[2].skip_radix_cache_insert is False and rqs[2].to_finish is None            # a finished request is left alone
    assert X.abort_pending()
    got = []
    sched = types.SimpleNamespace(abort_request=lambda a: got.append((a.rid, a.finished_reason["status_code"])))
    assert X.scheduler_tick(sched) == 2 and [g[0] for g in got] == ["r0", "r1"] and not X.abort_pending()
    assert X.scheduler_tick(sched) == 0                                                   # drained once


def test_a_forward_batch_without_request_objects_still_reaches_the_scheduler_by_rid():
    ex, fb = _abort_world(None, rids=["a", "b"])
    assert fb.reqs is None
    assert ex.on_forward(T.MR, fb) is None
    got = []
    X.scheduler_tick(types.SimpleNamespace(abort_request=lambda a: got.append(a.rid)))
    assert got == ["a", "b"]


def test_the_scheduler_hook_drains_the_mailbox():
    src = inspect.getsource(__import__("flliper.srt.formhp_scheduler_hooks", fromlist=["x"]).round_tick)
    assert "abort_pending()" in src and "scheduler_tick(self)" in src


def test_a_mixed_batch_is_no_stage_pass_so_an_aborted_pass_never_has_decode_members():
    """Decision 12.11.: after an aborted stage pass today's path runs the forward over the WHOLE batch again; a decode member of a MIXED batch would advance its GDN state
    twice. So pass_refusal names MIXED, with the real ForwardMode (EXTEND is a pass, MIXED is not), and the refusal is counted (RUN line ``mixed_refused``)."""
    ok = real_fb([8])
    assert X.pass_refusal(ok) is None
    mixed = real_fb([8, 1])
    mixed.forward_mode = FBI.ForwardMode.MIXED
    assert mixed.forward_mode.is_extend() and X.pass_refusal(mixed) == X.MIXED_REFUSAL
    # through the executor: the episode's forward is refused by name and counted
    X.MIXED_REFUSED[0] = 0
    ex, ep, ctl, holder, finals, haus = T.make([("5090", 0, 4), ("3080a", 4, 8)], swap=T.FakeSwap())
    assert ex.on_forward(T.MR, mixed) is None
    assert X.MIXED_REFUSED[0] >= 1 and ex.run.phase == "ended" and "mixed batch" in ex.run.reason, (ex.run.phase, ex.run.reason)
    assert "mixed_refused=" in ex.lines[-1]


def test_mutant_without_the_mixed_refusal_a_mixed_batch_enters_a_stage_pass():
    src = inspect.getsource(X.pass_refusal)
    assert "return MIXED_REFUSAL" in src
    mutated = src.replace("return MIXED_REFUSAL", "pass")
    ns: dict = {}
    exec(compile(__import__("textwrap").dedent(mutated), "m", "exec"), vars(X) | ns, ns)
    mixed = real_fb([8, 1])
    mixed.forward_mode = FBI.ForwardMode.MIXED
    assert ns["pass_refusal"](mixed) is None                    # the mutant lets it through: the real pin above would be red


# ---------------------------------------------------------------------------------------------------------------------------------------------
# review A1b / hint 1 (12.11.)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_a_split_prefill_forward_is_no_stage_pass_refused_by_name_like_mixed():
    sp = real_fb([8])
    sp.forward_mode = FBI.ForwardMode.SPLIT_PREFILL
    assert sp.forward_mode.is_extend() and X.pass_refusal(sp) == X.SPLIT_PREFILL_REFUSAL and "pdmux" in X.SPLIT_PREFILL_REFUSAL
    assert X.pass_refusal(real_fb([8])) is None


def test_mutant_without_the_split_prefill_refusal_a_split_batch_enters_a_stage_pass():
    src = inspect.getsource(X.pass_refusal)
    assert "return SPLIT_PREFILL_REFUSAL" in src
    mutated = src.replace("return SPLIT_PREFILL_REFUSAL", "pass")
    ns: dict = {}
    exec(compile(__import__("textwrap").dedent(mutated), "m", "exec"), vars(X) | ns, ns)
    sp = real_fb([8])
    sp.forward_mode = FBI.ForwardMode.SPLIT_PREFILL
    assert ns["pass_refusal"](sp) is None


def _two_pass_world():
    ex, ep, ctl, holder, finals, haus = T.make([("5090", 0, 4), ("3080a", 4, 8)], swap=T.FakeSwap(), boot=T.FakeBoot(state_reqs=3))
    ep.requests = 3
    X._ABORT_MAILBOX.clear()
    assert ex.on_forward(T.MR, real_fb([12])) is not None or ex.run.phase != "ended", (ex.run.phase, ex.run.reason)   # pass 1: the episode is up (rid "1")
    return ex


def _second_pass(prefixes):
    fb = real_fb([12, 6])
    fb.extend_prefix_lens_cpu = list(prefixes)
    return fb


def test_a_request_joining_a_later_pass_with_a_prefix_above_the_booked_kv_in_ends_the_episode_named():
    """A1b: the KV_IN buffer is booked once (at the first pass's prefix); the card allocates per request at its first appearance. A NEW request with a larger prefix would blow the booking:
    checked BEFORE every GO -- the episode ends named, the forward runs today's path. One at or below the booked prefix goes on."""
    ex = _two_pass_world()
    ex.run.kv_in_pre_booked = 100                                       # a V100 stage was booked at prefix 100
    ex.on_forward(T.MR, _second_pass([12, 96]))                         # new request "2" at prefix 96 <= 100: not refused for the KV_IN (the toy stage may still abort for its own reasons)
    assert "KV_IN overrun" not in ex.run.reason, ex.run.reason
    ex = _two_pass_world()
    ex.run.kv_in_pre_booked = 100
    assert ex.on_forward(T.MR, _second_pass([12, 200])) is None
    assert ex.run.phase == "ended" and "KV_IN overrun" in ex.run.reason and "'slot2'" in ex.run.reason and "prefix 200" in ex.run.reason and "booked 100" in ex.run.reason, (ex.run.phase, ex.run.reason)


def test_a_known_request_with_a_growing_prefix_and_a_run_without_a_v100_stage_are_no_overrun():
    ex = _two_pass_world()
    ex.run.kv_in_pre_booked = 100
    fb = real_fb([12])
    fb.extend_prefix_lens_cpu = [5000]                                  # request "1" is known: its state is on the card already, no new buffer
    ex.on_forward(T.MR, fb)
    assert not (ex.run.phase == "ended" and "KV_IN overrun" in ex.run.reason), ex.run.reason
    ex = _two_pass_world()
    assert ex.run.kv_in_pre_booked is None                              # no V100 stage booked in this harness
    ex.on_forward(T.MR, _second_pass([12, 99996]))
    assert not (ex.run.phase == "ended" and "KV_IN overrun" in ex.run.reason)


def test_mutant_without_the_kv_in_overrun_check_the_large_new_request_enters_the_pass(monkeypatch):
    ex = _two_pass_world()
    ex.run.kv_in_pre_booked = 100
    monkeypatch.setattr(X.EpisodeRun, "_kv_in_overrun", lambda self, reqs: None)
    ex.on_forward(T.MR, _second_pass([12, 200]))
    assert not (ex.run.phase == "ended" and "KV_IN overrun" in ex.run.reason)       # the real pin above would be red


def test_the_booking_stores_the_prefix_the_kv_in_share_was_priced_at_and_state_in_uses_the_one_formula():
    src = inspect.getsource(X.EpisodeRun._book)
    assert "self.kv_in_pre_booked = EpisodeRun._kv_in_prefix(self, forward_batch)" in src
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    ssrc = inspect.getsource(C1.V100Stage._state_in)
    assert "kv_in_bytes_of(self.attn_layers, self.gdn_layers, int(prefix), g)" in ssrc and "_al(n)" not in ssrc
