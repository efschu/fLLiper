# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5f-1113 (PF5f, second part): what the PF5D boot showed AFTER the capture refused -- the refusal left its allocation on the card, the arena's next claim hit OOM, and the NACK came too late.

Boot PF5D (a87a88fac7), D log boot_weg2_dkrnfnvfp4bbar1sw311132200_1d451ecf55_1113_220112.D.log:
  Z.4844 stage MIB booked 846, Z.4850 BOOT-CAPTURE refused (mempool) -- the half-built stage stayed on the card:
  Z.8905 "cuMemCreate: 2097152 bytes refused by the driver; releasing torch's cached blocks and retrying once. torch reserved 2.11 GiB / allocated 0.86 GiB before the reclaim."   (rank 3's card: free 1473 MiB at init
  Z.4524-ish, "VRAMASK rank 3: first ask answered (free 49 / 16384 MiB)"; PX2B5 without the stage allocation had 1099 MiB free and no land_nack)
  Z.8906 "land_nack ... claim w13 [5952307200, 5953945600): AcceleratorError: CUDA error: invalid argument"  (torch.cuda.empty_cache() inside the OOM reclaim raised: kv_vmm_backing._mem_create_reclaiming)
  Z.11244 "FORMHP-CONTROL-ACK-LATE record=2 kind=LAND job=1 unacked 10.4 s of rounds ... raising next" -> RANK-DEATH; the peers' rounds had stalled (FORMHP-V100-ROUND max_ms 50725 / 74861) and the NACK
  waited for the peer's next boundary because the waiter thread's early ack wanted the digest cache even for a refusal that carries no digest.

  F1  a refused boot capture releases what it allocated: cycles collected, torch's cache handed back (the stage object is gone when boot_capture returns, no collector help from outside)
  F2  empty_cache() failing inside the OOM reclaim is named and the create is retried (before: an unnamed AcceleratorError)
  F3  a LAND / PREPARE the swap thread REFUSED is NACKed by the waiter thread at once, also with a stale digest cache (before: 'stale' / 'miss', the boundary acked)

MUTANTS (each scenario must fail on its own): no release after a refused capture, the unguarded empty_cache, the NACK waiting for the digest."""

from __future__ import annotations

import gc
import importlib.util
import os
import pathlib
import sys
import time
import types
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pf2b_compute_1cat_1110 as T  # noqa: E402
import test_formhp_pf2b_compute_1cat_boot_1110 as B  # noqa: E402
import test_formhp_relocev_s1_1109 as R  # noqa: E402

from flliper.srt import formhp_pf2b_compute_1cat as C1  # noqa: E402
from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

SRT = pathlib.Path(C1.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError, RuntimeError)
_N = [0]


def _mutant(path: pathlib.Path, old: str, new: str, tag: str):
    src = path.read_text()
    assert src.count(old) == 1, (path.name, old)
    _N[0] += 1
    name = f"_mutant_pf5f_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _clean():
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)
    yield
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)
    gc.enable()


# ---------------------------------------------------------------------------------------------------------------------------------------------- F1
class _Boom(T.FakeOps):
    """The device's failure: the stage's allocation step raised (``new_pools`` / ``use_mem_pool`` -- NOT a part's capture, which LayerGraph turns into a named eager gap)."""

    def new_pools(self):
        raise RuntimeError("beginAllocateToPool: already recording to mempool_id")


def scenario_failed_capture_is_released(mod=C1):
    made = []

    class Stage(mod.V100Stage):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._cycle = self                  # a reference cycle: only the collector frees it (the real stage is full of them: closures, parts, ops)
            made.append(weakref.ref(self))

    ops = _Boom()
    ad = B.FakeAdapter(ops)
    logs = []
    old = mod.V100Stage
    mod.V100Stage = Stage
    gc.collect()
    gc.disable()
    try:
        bs = mod.boot_capture(None, T.spec_dict(), adapter=ad, vmm=lambda: (True, ""), ops=ops, factory=lambda sp, slot: T.ToyParts(ops), dev=torch.device("cpu"), logf=logs.append)
    finally:
        mod.V100Stage = old
    assert bs is None and any("BOOT-CAPTURE refused" in l for l in logs), logs
    assert made and all(w() is None for w in made), "the half-built stage is still alive after the refusal (nobody collected it)"
    ops = None


def test_f1_a_refused_boot_capture_releases_what_it_allocated():
    scenario_failed_capture_is_released()


def test_mutant_f1_no_release_after_a_refused_capture_is_caught():
    mut = _mutant(SRT / "formhp_pf2b_compute_1cat.py", "        gc.collect()\n        if torch.cuda.is_available():\n            before", "        if torch.cuda.is_available():\n            before", "f1")
    with pytest.raises(CAUGHT):
        scenario_failed_capture_is_released(mut)


def test_control_f1_an_unchanged_reload_passes():
    same = "        gc.collect()\n        if torch.cuda.is_available():\n            before"
    scenario_failed_capture_is_released(_mutant(SRT / "formhp_pf2b_compute_1cat.py", same, same, "f1c"))


def test_f1_the_release_hands_torchs_cache_back_and_says_so(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 2 << 30 if not calls else 1 << 29)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(1))
    logs = []
    C1._release_failed_capture(logs.append)
    assert calls == [1] and "reserved 2048 -> 512 MiB" in logs[0], logs


def test_f1_a_failing_release_is_named_not_raised(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)

    def boom():
        raise RuntimeError("CUDA error: invalid argument")

    monkeypatch.setattr(torch.cuda, "empty_cache", boom)
    logs = []
    C1._release_failed_capture(logs.append)
    assert logs and "release after the refusal failed" in logs[0]


# ---------------------------------------------------------------------------------------------------------------------------------------------- F2
class _Res:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return self.name


SUCCESS, OOM = _Res("CUDA_SUCCESS"), _Res("CUDA_ERROR_OUT_OF_MEMORY")


class _Driver:
    class CUresult:
        CUDA_SUCCESS = SUCCESS
        CUDA_ERROR_OUT_OF_MEMORY = OOM

    def __init__(self):
        self.res = [(OOM, None), (SUCCESS, 77)]
        self.calls = 0

    def cuMemCreate(self, step, prop, flags):  # noqa: N802
        self.calls += 1
        return self.res.pop(0)


def scenario_reclaim_failure_is_named_and_retried(path=SRT / "mem_cache" / "kv_vmm_backing.py", mod=None):
    if mod is None:
        import flliper.srt.mem_cache.kv_vmm_backing as mod

    drv = _Driver()

    def boom():
        raise RuntimeError("CUDA error: invalid argument")

    cuda = types.SimpleNamespace(empty_cache=boom, memory_reserved=lambda *a: 2 << 30, memory_allocated=lambda *a: 1 << 30)
    saved = (mod._driver, mod.torch)
    mod._driver, mod.torch = (lambda: drv), types.SimpleNamespace(cuda=cuda)
    try:
        h = mod._mem_create_reclaiming(1 << 21, object())
    finally:
        mod._driver, mod.torch = saved
    assert h == 77 and drv.calls == 2


def test_f2_empty_cache_failing_in_the_oom_reclaim_is_named_and_the_create_retried():
    scenario_reclaim_failure_is_named_and_retried()


def test_mutant_f2_the_unguarded_empty_cache_is_caught():
    p = SRT / "mem_cache" / "kv_vmm_backing.py"
    mut = _mutant(p, "        try:\n            _blocks_back()\n        except Exception as exc:", "        try:\n            _blocks_back()\n        except ZeroDivisionError as exc:", "f2")
    with pytest.raises(CAUGHT):
        scenario_reclaim_failure_is_named_and_retried(p, mut)


# ---------------------------------------------------------------------------------------------------------------------------------------------- F3
def scenario_nack_is_acked_at_once(cls=fc.PeerControl):
    import types as _t

    rig = R._rig_async()
    ctl = rig.pc[R.P1]
    if cls is not fc.PeerControl:
        ctl._ack_inflight_now_locked = _t.MethodType(cls._ack_inflight_now_locked, ctl)
    rig.publish(fc.KIND_LAND, job=21)
    ctl.apply_pending()
    h = rig.async_data.handles[0]
    h.nack = "LAND layer 34 expert 55: local slot 103 could not be backed (ArenaCommitRefused)"
    rig.tmaps[R.P1].version += 1                      # the digest cache no longer belongs to this map: the old rule answered 'stale' and left the NACK to the boundary
    h.finish()
    assert R._wait_seat(rig), "the NACK of a refused LAND waited for the next round boundary of the peer"


def test_f3_a_refused_land_is_nacked_by_the_waiter_thread_at_once_also_with_a_stale_digest_cache():
    scenario_nack_is_acked_at_once()


def test_mutant_f3_the_nack_waiting_for_the_digest_is_caught():
    mut = _mutant(SRT / "layers" / "moe" / "formhp_control.py", "            if not nacked and (kind != \"STAGE\" or not", "            if (kind != \"STAGE\" or not", "f3")
    with pytest.raises(CAUGHT):
        scenario_nack_is_acked_at_once(mut.PeerControl)


def test_control_f3_an_unchanged_reload_passes():
    same = "            if not nacked and (kind != \"STAGE\" or not"
    mut = _mutant(SRT / "layers" / "moe" / "formhp_control.py", same, same, "f3c")
    scenario_nack_is_acked_at_once(mut.PeerControl)
