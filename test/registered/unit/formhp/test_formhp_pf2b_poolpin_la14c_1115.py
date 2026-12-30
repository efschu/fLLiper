# SPDX-License-Identifier: Apache-2.0
"""LA14c: the V100 member's boot capture that FAILS must not run the destructor of its stage pools, and must say what failed.

Boot LA14b (D log boot_weg2_dkrnfnvfp4bbar1sw311151815_03befb7780_1115_181542.D.log Z.8340-8433, TP3 / TP4): after "PF2B-V100-STAGE MIB ... phase=booked" the process died with
``terminate called ... c10::AcceleratorError: CUDA error: invalid argument ... release_block ... at::cuda::MemPool::~MemPool()``. The stage's two pools (``CudaOps.pool_eager`` / ``pool_graph``,
plain ``torch.cuda.MemPool()``) hold segments cudaMalloc'd inside torch_memory_saver's BOOT_TAG region; handing those back through the caching allocator fails (managers/pdflip_memory_saver.py
``_transient_pool``: "fnFL2x6 aborted in MemPool::~MemPool -> release_block: CUDA error: invalid argument, the same message v56 died on"). pf5f (8c4a6e250d) made a refused capture drop the stage
-- the first time those pools were destroyed -- and the exception that refused it was never logged (the "BOOT-CAPTURE refused" line comes AFTER the release that killed the process).

  P1  a failed capture logs ONE named line 'PF2B-V100-STAGE BOOT-CAPTURE FAILED rank=.. episode=.. stage_mib=.. exc=.. traceback=..' BEFORE anything is released
  P2  the stage's pool objects get a reference that is never dropped (formhp_pool_exit.pin) BEFORE the stage is dropped: no ~MemPool can run; the line names the leak (pools, MiB)
  P3  the refusal itself is unchanged (returns None, 'BOOT-CAPTURE refused', _BOOT why) and the release of the stage's tensors still runs

MUTANTS (each scenario must fail on its own): no pin, no FAILED line, the FAILED line after the release."""

from __future__ import annotations

import gc
import importlib.util
import os
import pathlib
import sys
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pf2b_compute_1cat_1110 as T  # noqa: E402
import test_formhp_pf2b_compute_1cat_boot_1110 as B  # noqa: E402

from flliper.srt import formhp_pf2b_compute_1cat as C1  # noqa: E402
from flliper.srt import formhp_pool_exit as PE  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

SRT = pathlib.Path(C1.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError, RuntimeError)
_N = [0]


def _mutant(path: pathlib.Path, old: str, new: str, tag: str):
    src = path.read_text()
    assert src.count(old) == 1, (path.name, old)
    _N[0] += 1
    name = f"_mutant_la14c_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _clean():
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)
    n = len(PE._PINNED)
    yield
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)
    del PE._PINNED[n:]          # the test pools (plain objects) were given a never-dropped reference by pin(); the list entry goes, the leaked refcount of a dummy is harmless


class _Pool:
    """A stand-in for a torch.cuda.MemPool: weak-referenceable, its 'destructor' is observable (``__del__``)."""
    dtor = []

    def __init__(self, name):
        self.name = name

    def __del__(self):
        _Pool.dtor.append(self.name)

    def snapshot(self):
        return [{"total_size": 3 << 20}]


class _Boom(T.FakeOps):
    """The device's failure after the pools were made and the stage booked (what LA14b hit; the real exception is not in the log -- that is what the FAILED line is for)."""

    def new_pools(self):
        self.pool_eager, self.pool_graph = _Pool("eager"), _Pool("graph")
        raise RuntimeError("stage allocation failed: the sentinel of this test")


def scenario(mod=C1):
    _Pool.dtor.clear()
    ops = _Boom()
    ad = B.FakeAdapter(ops)
    logs = []
    gc.collect()
    bs = mod.boot_capture(None, T.spec_dict(), adapter=ad, vmm=lambda: (True, ""), ops=ops, factory=lambda sp, slot: T.ToyParts(ops), dev=torch.device("cpu"), logf=logs.append)
    pools = [ops.pool_eager, ops.pool_graph]
    refs = [weakref.ref(p) for p in pools]
    ops = ad = None
    pools = None
    gc.collect()
    return bs, logs, refs


def scenario_pinned_and_named(mod=C1):
    bs, logs, refs = scenario(mod)
    assert bs is None and mod._BOOT["boot"] is None                                                   # P3: the refusal is what it was
    assert any("BOOT-CAPTURE refused" in l and "sentinel of this test" in l for l in logs), logs
    assert all(r() is not None for r in refs), "a stage pool was destroyed by the refusal (the real ~MemPool aborts the process)"   # P2
    assert _Pool.dtor == [], _Pool.dtor
    assert sum(1 for p in PE._PINNED if isinstance(p, _Pool)) == 2, PE._PINNED
    failed = [l for l in logs if "BOOT-CAPTURE FAILED" in l]
    assert len(failed) == 1, logs                                                                    # P1
    ln = failed[0]
    assert "rank=2" in ln and "episode=3" in ln and "stage_mib=" in ln and "RuntimeError: stage allocation failed" in ln and "traceback=" in ln, ln
    assert "pools_pinned=2" in ln and "pool_mib=" in ln and "reserved until the process ends" in ln, ln    # the leak is named
    assert logs.index(failed[0]) < max(i for i, l in enumerate(logs) if "BOOT-CAPTURE released what the refused capture held" in l or "BOOT-CAPTURE refused" in l), logs


def test_p1_p2_p3_a_failed_capture_names_its_exception_and_keeps_its_pools():
    scenario_pinned_and_named()


def test_p2_the_pools_of_a_failed_capture_survive_the_collector():
    _, logs, refs = scenario()
    gc.collect()
    gc.collect()
    assert all(r() is not None for r in refs) and _Pool.dtor == []


def test_p3_the_stage_itself_is_still_released(monkeypatch):
    made = []

    class Stage(C1.V100Stage):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._cycle = self
            made.append(weakref.ref(self))

    monkeypatch.setattr(C1, "V100Stage", Stage)
    scenario()
    assert made and all(w() is None for w in made), "the half-built stage is alive after the refusal"


def test_p1_a_stage_without_pools_logs_the_failure_and_pins_nothing():
    class Plain(T.FakeOps):
        def new_pools(self):
            raise RuntimeError("no pools yet")

    ops = Plain()
    logs = []
    bs = C1.boot_capture(None, T.spec_dict(), adapter=B.FakeAdapter(ops), vmm=lambda: (True, ""), ops=ops, factory=lambda sp, slot: T.ToyParts(ops), dev=torch.device("cpu"), logf=logs.append)
    ops = None
    assert bs is None
    ln = [l for l in logs if "BOOT-CAPTURE FAILED" in l]
    assert len(ln) == 1 and "pools_pinned=0" in ln[0], logs


def test_mutant_p2_no_pin_is_caught():
    mut = _mutant(SRT / "formhp_pf2b_compute_1cat.py", "        _pin_failed_stage_pools(o, st, sp, exc, logf)\n", "        pass\n", "nopin")
    with pytest.raises(CAUGHT):
        scenario_pinned_and_named(mut)


def test_mutant_p1_no_failed_line_is_caught():
    mut = _mutant(SRT / "formhp_pf2b_compute_1cat.py", "logf(f\"{LINE} BOOT-CAPTURE FAILED rank=", "logf(f\"{LINE} BOOT-CAPTURE FAIL rank=", "noline")
    with pytest.raises(CAUGHT):
        scenario_pinned_and_named(mut)


def test_control_an_unchanged_reload_passes():
    same = "        _pin_failed_stage_pools(o, st, sp, exc, logf)\n"
    scenario_pinned_and_named(_mutant(SRT / "formhp_pf2b_compute_1cat.py", same, same, "ctl"))
