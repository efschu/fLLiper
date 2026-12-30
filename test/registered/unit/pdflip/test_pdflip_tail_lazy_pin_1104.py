"""hostram-audit-1103 point 5: the tail-stage arena is pinned LAZY.

Measured (audited boot 1103_214945, D TP0): every PDFLIP-MEM-RANK line of the
whole boot carried ``n_tail_jobs=0`` while the TAIL-STAGE-ARENA's 2.68 GiB sat
pinned from boot on -- the staging never ran. Before this change the pin ran
at BOOT, in the TpModelWorker init; only a failed boot pin let the first job
pin. Fix: boot only ARMS the arena from the form (seat count + byte plan);
``StageWorker._run`` pins it when the first job arrives, on the staging
worker's thread (``submit`` only queues). First job ~0.5-0.65 s = pin
420-548 ms + job 81-84 ms, inside STAGE_JOIN_S 1.0 s and the 1500 ms tail
hold. Whether the cudaHostRegister underneath holds up the scheduler thread's
CUDA calls through the driver lock is NOT yet measured; a flip-form boot with
tail jobs checks it against the first flip's round time. Form B never had
tail jobs, so its boots only gain.

Hermetic (CPU), rig shape as in test_pdflip_tail_stage_worker_0930.
"""

import logging
import os
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.environ import envs  # noqa: E402
from flliper.srt.pdflip import tail_adopt as ta  # noqa: E402
from flliper.srt.pdflip import tail_handoff as th  # noqa: E402

LOGGER = "flliper.srt.pdflip.tail_adopt"


def _held():
    bf = str(torch.bfloat16)
    return ta.HeldShapes(fa={3: [ta.RowSpec([2, 8], bf), ta.RowSpec([2, 8], bf)]},
                         gdn={0: [ta.RowSpec([4, 16], bf), ta.RowSpec([3, 16], bf)]}, qsa_ratio=0)


@pytest.fixture
def rig(monkeypatch):
    ta._JOBS.clear()
    ta._AGREED.clear()
    ta.SKIP_PLANS.clear()
    ta.PENDING_INSTALLS.clear()
    ta._VERIFYING.clear()
    ta._STAGE_WORKER[0] = ta.StageWorker(pin=False)
    state = {"order": [], "threads": set()}
    monkeypatch.setattr(ta, "_candidate", lambda rid: rid.startswith("pdflip-"))
    monkeypatch.setattr(ta, "adopt_enabled", lambda: True)
    monkeypatch.setattr(th, "headers_for", lambda rid: [types.SimpleNamespace(rid=rid)])
    monkeypatch.setattr(th, "manifest_state", lambda headers: ("complete", 3, 3))
    monkeypatch.setattr(ta, "held_shapes", lambda kv, r2t: _held())

    def fake_stage_into(box, headers, held, check_digest, device):
        state["threads"].add(threading.current_thread().name)
        staged = ta._pin(torch.ones(2, 8, dtype=torch.bfloat16), False)   # goes through the arena of this thread
        state["order"].append(headers[0].rid)
        box.append(types.SimpleNamespace(ok=True, end_ok=True, e1=True))
        assert staged.numel() == 16

    monkeypatch.setattr(ta, "_stage_into", fake_stage_into)
    tree = types.SimpleNamespace(token_to_kv_pool_allocator=types.SimpleNamespace(get_kvcache=lambda: None),
                                 req_to_token_pool=None, page_size=64)
    yield state, tree
    for job in list(ta._JOBS.values()):
        if job.thread is not None:
            job.thread.join(5)
    ta._JOBS.clear()
    ta._AGREED.clear()
    ta._VERIFYING.clear()
    ta._STAGE_WORKER[0] = None


def _runner_args():
    runner = types.SimpleNamespace(token_to_kv_pool=None, req_to_token_pool=None)
    args = types.SimpleNamespace(max_running_requests=6, page_size=64)
    return runner, args


def test_boot_arms_without_pinning(rig, caplog):
    """After boot the arena is ARMED (seat count from the form) but NOT pinned:
    a boot whose tail never fires holds no arena bytes at all."""
    state, tree = rig
    runner, args = _runner_args()
    per = ta.rid_bytes(_held(), 64, verify=True)
    with envs.FLLIPER_PDFLIP_TAIL_STAGE_WORKER.override(True), envs.FLLIPER_PDFLIP_TAIL_VERIFY.override(True), \
            caplog.at_level(logging.INFO, logger=LOGGER):
        n = ta.prepare_arena(runner, args)
        w = ta._STAGE_WORKER[0]
        assert n == 6 * per and w.seats == 6            # sized from the form, synchronously (cheap)
        assert w.arena is None                          # ... but the PIN is lazy
        # nothing is logged at boot either: the ledger line comes with the pin
        assert [r.getMessage() for r in caplog.records if ta.LEDGER_LINE in r.getMessage()] == []


def test_first_job_pins_once_on_the_worker_thread(rig, caplog):
    """The first staging pins (once) on the staging worker's thread; the copy
    lands in the arena; boots with tail jobs still pay exactly one pin."""
    state, tree = rig
    runner, args = _runner_args()
    with envs.FLLIPER_PDFLIP_TAIL_STAGE_WORKER.override(True), envs.FLLIPER_PDFLIP_TAIL_VERIFY.override(True), \
            caplog.at_level(logging.INFO, logger=LOGGER):
        n = ta.prepare_arena(runner, args)
        w = ta._STAGE_WORKER[0]
        assert w.arena is None
        rids = ("pdflip-7-1", "pdflip-7-2")
        for rid in rids:
            ta.stage(rid, tree)                          # scheduler side: queues only
        for rid in rids:
            ta._JOBS[rid].thread.join(5)
    assert w.arena is not None and w.arena.nbytes == n   # pinned by the staging, sized as armed
    assert state["order"] == list(rids)                  # both jobs ran behind the pin
    assert state["threads"] == {"pdflip-tail-stage-worker"}   # never the scheduler/main thread
    lines = [r.getMessage() for r in caplog.records if ta.LEDGER_LINE in r.getMessage()]
    assert len(lines) == 1 and "seats=6" in lines[0]     # pinned ONCE


def test_switch_off_arms_nothing(rig):
    state, tree = rig
    runner, args = _runner_args()
    with envs.FLLIPER_PDFLIP_TAIL_STAGE_WORKER.override(False):
        assert ta.prepare_arena(runner, args) is None
        assert ta._STAGE_WORKER[0].arena is None
