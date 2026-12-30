# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5l3-1113: boot fdddb8d01d_1114_010725 (PF5L2), D log 01:10:0x: V100 rank 3 "PF2B-V100-STAGE MIB rank=3 episode=0 phase=booked stage_mib=1166" ->
"[torch_memory_saver.cpp] CUresult error: 2 (out of memory) cu_mem_create" -> "Rank 3 scheduler died during initialization" (the card's free at the init: V100-VRAM-BILL rank 3 free 1101 MiB
= card 16144 - plan 15051; PF5J / PF5F rank 3 had 3267 / 3543 MiB free only because the demand-committed arena was not yet backed when the capture ran).

  V1  the boot capture checks the stage's planned bytes against a FRESH free reading AFTER the windows are open and BEFORE the allocation: too little free -> a NAMED refusal with the numbers
      (``reason=vram need=<MiB> free=<MiB> floor=400``), no allocation made, the rank lives; enough free -> the capture runs
  V2 on the existing ledger step: the OOM step of card 3 (V100x16) is 256 on the rig's card set, card 4 and every other card set 0 (never all cards alike); the
      store's own value wins; the plan's floor of card 3 is user reserve + near-OOM 400 + step 256 and card 4 keeps 400

MUTANTS (each scenario must fail on its own): the check removed (the capture allocates into an OOM), the step seeded on every V100 / on the wrong card set."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pf2b_compute_1cat_1110 as T  # noqa: E402
import test_formhp_pf2b_compute_1cat_boot_1110 as B  # noqa: E402

from flliper.srt import formhp_pf2b_compute_1cat as C1  # noqa: E402
from flliper.srt import formhp_vram_ledger as L  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

SRT = pathlib.Path(C1.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError, RuntimeError)
_N = [0]
TOTALS5 = (32607, 20480, 20480, 16144, 16144)


def _mutant(path: pathlib.Path, old: str, new: str, tag: str):
    src = path.read_text()
    assert src.count(old) == 1, (path.name, old)
    _N[0] += 1
    name = f"_mutant_pf5l3_{tag}_{_N[0]}"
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


class _Count(T.FakeOps):
    def __init__(self):
        super().__init__()
        self.pools = 0

    def new_pools(self):
        self.pools += 1


def _run(mod, free_b):
    ops = _Count()
    logs = []
    bs = mod.boot_capture(None, T.spec_dict(), adapter=B.FakeAdapter(ops), vmm=lambda: (True, ""), ops=ops, factory=lambda sp, slot: T.ToyParts(ops), dev=torch.device("cpu"),
                          logf=logs.append, free_fn=lambda: free_b)
    return bs, ops, logs


# ---------------------------------------------------------------------------------------------------------------------------------------------- V1
def scenario_named_refusal_before_the_allocation(mod=C1):
    bs, ops, logs = _run(mod, 1 << 20)                       # 1 MiB free: the stage cannot fit
    assert bs is None, logs
    ref = [l for l in logs if "BOOT-CAPTURE refused" in l]
    assert ref and "reason=vram need=" in ref[0] and " free=1 " in ref[0] and "floor=400" in ref[0], logs
    assert any("BOOT-CAPTURE-VRAM check" in l and "REFUSED" in l for l in logs), logs
    assert ops.pools == 0, "the stage allocated although the check refused (the TMS C++ would abort on the OOM)"
    assert C1.boot_stage() is None if mod is C1 else True


def test_v1_too_little_free_is_a_named_refusal_and_nothing_is_allocated():
    scenario_named_refusal_before_the_allocation()


def test_v1_enough_free_runs_the_capture():
    bs, ops, logs = _run(C1, 1 << 40)
    assert bs is not None and ops.pools >= 1, logs
    assert any("BOOT-CAPTURE-VRAM check" in l and "fits" in l for l in logs), logs


def test_v1_the_floor_is_the_near_oom_line():
    st_need = []

    class _Peek(T.FakeOps):
        pass

    ops = _Count()
    logs = []
    # exactly need + 399 MiB free refuses, need + 400 MiB passes: read the need from the check's own line
    C1.boot_capture(None, T.spec_dict(), adapter=B.FakeAdapter(ops), vmm=lambda: (True, ""), ops=ops, factory=lambda sp, slot: T.ToyParts(ops), dev=torch.device("cpu"),
                    logf=logs.append, free_fn=lambda: 0)
    line = [l for l in logs if "BOOT-CAPTURE-VRAM check" in l][0]
    need_mib = int(line.split("stage needs ")[1].split(" MiB")[0])
    for free_mib, ok in ((need_mib + 399, False), (need_mib + 401, True)):
        C1._BOOT.update(boot=None, why="", spec=None)
        bs, o2, _l = _run(C1, free_mib << 20)
        assert (bs is not None) == ok, (free_mib, need_mib)


def test_mutant_v1_without_the_check_the_capture_allocates_into_the_oom_and_is_caught():
    mut = _mutant(SRT / "formhp_pf2b_compute_1cat.py", "            boot_capture_vram_check(st, dv, free_fn, logf)", "            pass", "v1")
    with pytest.raises(CAUGHT):
        scenario_named_refusal_before_the_allocation(mut)


def test_control_v1_an_unchanged_reload_passes():
    same = "            boot_capture_vram_check(st, dv, free_fn, logf)"
    scenario_named_refusal_before_the_allocation(_mutant(SRT / "formhp_pf2b_compute_1cat.py", same, same, "v1c"))


# (V2 -- the name-bound seed OOM step of rank 3 -- is NOT carried, an OOM / a refusal of the distributor is a BOOKING error, the stage is booked as a plan post instead)


def test_v3_the_graph_pool_is_part_of_the_need():
    """pf5l3b-1113 (review (d)): planned_bytes has no graph pool; the check adds the measured seed (142 MiB measured, 160 seeded) -- a free that fits the planned bytes only is refused."""
    ops = _Count()
    logs = []
    C1.boot_capture(None, T.spec_dict(), adapter=B.FakeAdapter(ops), vmm=lambda: (True, ""), ops=ops, factory=lambda sp, slot: T.ToyParts(ops), dev=torch.device("cpu"), logf=logs.append, free_fn=lambda: 0)
    line = [l for l in logs if "BOOT-CAPTURE-VRAM check" in l][0]
    planned = int(line.split("planned ")[1].split(" +")[0])
    graph = int(line.split("graph pool ")[1].split(";")[0])
    assert graph == C1.BOOT_GRAPH_POOL_SEED_MIB == 160
    free_planned_only = (planned + 400 + 1) << 20                    # fits the planned bytes + floor, not the graph pool on top
    C1._BOOT.update(boot=None, why="", spec=None)
    bs, o2, _l = _run(C1, free_planned_only)
    assert bs is None and o2.pools == 0, _l
    C1._BOOT.update(boot=None, why="", spec=None)
    bs, o3, _l = _run(C1, (planned + graph + 400 + 2) << 20)
    assert bs is not None


def test_mutant_v3_a_check_without_the_graph_pool_is_caught():
    mut = _mutant(SRT / "formhp_pf2b_compute_1cat.py", "    need = stage_b + graph_b ", "    need = stage_b ", "v3")
    C1._BOOT.update(boot=None, why="", spec=None)
    planned_free = None
    ops = _Count()
    logs = []
    C1.boot_capture(None, T.spec_dict(), adapter=B.FakeAdapter(ops), vmm=lambda: (True, ""), ops=ops, factory=lambda sp, slot: T.ToyParts(ops), dev=torch.device("cpu"), logf=logs.append, free_fn=lambda: 0)
    line = [l for l in logs if "BOOT-CAPTURE-VRAM check" in l][0]
    planned = int(line.split("planned ")[1].split(" +")[0])
    C1._BOOT.update(boot=None, why="", spec=None)
    with pytest.raises(CAUGHT):
        bs, o2, _l = _run(mut, (planned + 400 + 1) << 20)
        assert bs is None and o2.pools == 0, _l


def test_the_refusal_names_a_booking_error_and_never_an_oom_step():
    """The refusal says WHERE to book the stage (formhp_plan.v100_stage_mib / V100_STAGE_ITEM), never 'raise this card's OOM step'."""
    st = types.SimpleNamespace(planned_bytes=lambda: 900 << 20, pinned_bytes=lambda: 83 << 20, graph_need={})
    with pytest.raises(C1.VramRefused) as ei:
        C1.boot_capture_vram_check(st, "cpu", free_fn=lambda: 1000 << 20, logf=lambda l: None)
    msg = str(ei.value)
    assert "BOOKING ERROR" in msg and "v100_stage_mib" in msg and "raise this card's OOM step" not in msg and "SEED_EXT_OOM_STEP_MIB" not in msg
