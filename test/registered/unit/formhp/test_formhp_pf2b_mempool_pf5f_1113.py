# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5f-1113 (PF5f): the V100 stage's boot capture does not enter the same allocator pool twice.

Boot PF5D (a87a88fac7), D log boot_weg2_dkrnfnvfp4bbar1sw311132200_1d451ecf55_1113_220112.D.log: after PF5c the stage capture got as far as its allocation
  Z.4844 "[v100stage ] PF2B-V100-STAGE MIB rank=4 episode=0 phase=booked stage_mib=846 ..."
  Z.4850 "[v100stage ] PF2B-V100-STAGE BOOT-CAPTURE refused: RuntimeError: beginAllocateToPool: already recording to mempool_id offload=none" (rank 3 Z.7384 the same)
The peer's own graphs were long done (Z.4401 "captured 64 round graphs", Z.4521 "captured 240 prefill pieces"): nothing recorded in parallel. Cause (formhp_pf2b_compute_1cat.py): ``CudaOps.stream_ctx`` enters
``torch.cuda.use_mem_pool(pool_eager)``; ``V100Stage._ensure`` holds ``stream_ctx()`` and ``LayerGraph.__init__`` opens ``ops.warmup_ctx()`` (= ``stream_ctx()``) inside it -> the SAME pool id entered twice in one thread; the allocator
refuses the second ``beginAllocateToPool``. The CPU tests use FakeOps (no MemPool), so no test ever saw it.

  M1  stream_ctx is re-entrant: only the outermost entry of a thread enters the pool (a fake use_mem_pool that raises on the same id twice, the real error text)
  M2  the mark is cleared when the outermost context ends (the next top-level entry enters the pool again), also after an exception inside
  M3  another thread enters the pool on its own (the mark is per thread)
  M4  the very nesting of the capture path (``_ensure``'s stream_ctx around ``warmup_ctx``) passes

MUTANT: the old unconditional entry -> M1 / M4 fail with the device's RuntimeError."""

from __future__ import annotations

import contextlib
import importlib.util
import pathlib
import sys
import threading

import pytest
import torch

from flliper.srt import formhp_pf2b_compute_1cat as C1
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

SRC = pathlib.Path(C1.__file__)
_N = [0]


def _mutant(old: str, new: str):
    src = SRC.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_pf5f_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(SRC)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(SRC), "exec"), m.__dict__)
    return m


class _Pool:
    id = (0, 4242)


class _Alloc:
    """What the allocator does with use_mem_pool: one registration per pool id at a time (the device's own refusal text)."""

    def __init__(self):
        self.active = {}
        self.entered = 0
        self.lock = threading.Lock()

    @contextlib.contextmanager
    def use_mem_pool(self, pool):
        key = (threading.get_ident(), pool.id)
        with self.lock:
            if key in self.active:
                raise RuntimeError("beginAllocateToPool: already recording to mempool_id")
            self.active[key] = True
            self.entered += 1
        try:
            yield
        finally:
            with self.lock:
                del self.active[key]


@pytest.fixture
def alloc(monkeypatch):
    a = _Alloc()
    monkeypatch.setattr(torch.cuda, "use_mem_pool", a.use_mem_pool, raising=False)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext(), raising=False)
    return a


def _ops(mod=C1):
    o = object.__new__(mod.CudaOps)               # no CUDA: only what stream_ctx reads
    o.stream = object()
    o.pool_eager = _Pool()
    return o


def scenario_nested(mod=C1, alloc=None):
    o = _ops(mod)
    with o.stream_ctx():                           # V100Stage._ensure
        with o.warmup_ctx():                       # LayerGraph.__init__ warm-up
            assert alloc.entered == 1
        with o.stream_ctx():                       # any further nested use in the capture path
            pass
    assert not alloc.active


def test_m1_the_nested_stream_ctx_enters_the_pool_once(alloc):
    scenario_nested(C1, alloc)


def test_mutant_m1_the_old_unconditional_entry_is_the_devices_error(alloc):
    mut = _mutant('not getattr(self._pool_tls(), "eager", False):', "True:")
    with pytest.raises(RuntimeError, match="already recording to mempool_id"):
        scenario_nested(mut, alloc)


def test_m2_the_mark_goes_with_the_outermost_context_also_after_an_exception(alloc):
    o = _ops()
    with o.stream_ctx():
        pass
    with pytest.raises(ValueError):
        with o.stream_ctx():
            raise ValueError("boom")
    with o.stream_ctx():
        pass
    assert alloc.entered == 3 and not alloc.active


def test_m3_another_thread_enters_the_pool_on_its_own(alloc):
    o = _ops()
    seen = []

    def other():
        with o.stream_ctx():
            seen.append(alloc.entered)

    with o.stream_ctx():
        t = threading.Thread(target=other)
        t.start()
        t.join()
    assert seen and alloc.entered == 2, (seen, alloc.entered)


def test_m4_without_a_pool_nothing_is_entered(alloc):
    o = _ops()
    o.pool_eager = None
    with o.stream_ctx():
        with o.warmup_ctx():
            pass
    assert alloc.entered == 0
