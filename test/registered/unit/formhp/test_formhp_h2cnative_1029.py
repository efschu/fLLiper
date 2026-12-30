# SPDX-License-Identifier: Apache-2.0
"""formhp-h2cnative-1029: the 5090 -> CPU rows units of the swap lanes (``slots_to_cpu`` / ``slots_to_cpu_groups`` /
``slots_into_rows``) are engine jobs around ONE conversion launch. CPU only (the engine's CPU build, the layout kernels in
the Triton interpreter).

They were the last unit kind of the seat lanes that ran the interpreter per expert: ``convert_block(block, "ggml", ids)`` per
group (an index tensor, four launches, ~20 device ops for the global scales) and then a view, a copy and a scale copy per
expert (``_ggml_into`` / ``_ggml_to_experts_bulk``), so their stage stayed serial beside the decode (formhp-hostpeer-1029:
``u.native = False``, ``python_stages`` > 0 on the FORMHP-SWAP-LANES line).

Pinned: the three entries write the same bytes and the same scales as the torch path (blocks with and without the fp32
sidecar, padded field rows, ids out of order across layers); two engine jobs per call (gather + scales, landing); the same
number of tensor ops for 2 and for 8 experts; the switch off / a refused engine / a block the engine cannot address = the
torch path; the units count no Python stage when native.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402
import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layout_kernels as kx  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

E, N_FF, HID = 9, 128, 128


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "1")
    se.prepare(["cpu"], wait=True)
    assert ("cpu", -1) in se._ENGINES, se._FAILED
    yield


def _padded(t, pad=2):
    """``t`` [E, ...] as rows ``pad`` apart in a bigger buffer: each row one contiguous run, the pitch != the row bytes (the
    slot arena's form)."""
    big = torch.zeros((t.shape[0] * pad,) + tuple(t.shape[1:]), dtype=t.dtype)
    big[::pad] = t
    return big[::pad]


def _ggml_experts(n, seed):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        gu = torch.randint(0, 256, (2 * N_FF, HID // 64, 36), dtype=torch.uint8, generator=g)
        dn = torch.randint(0, 256, (HID, N_FF // 64, 36), dtype=torch.uint8, generator=g)
        s = float(torch.rand(1, generator=g)) * 3 + 1e-3
        out.append(k.ExpertGGML(gu, dn, s, s, float(torch.rand(1, generator=g)) * 2 + 1e-4))
    return out


def _block(seed, sidecar=True, padded=False):
    """A real Marlin block of E experts (made by the mover from random ggml experts: valid codes / block scales)."""
    fields, exact = sc.ExpertLayoutMover("cpu", mode="gpu").cpu_to_marlin_stacked(_ggml_experts(E, seed))
    f = {n: (_padded(t) if padded else t.contiguous()) for n, t in fields.items()}
    s13 = exact[:, 0].contiguous() if sidecar else None
    s2 = exact[:, 1].contiguous() if sidecar else None
    if sidecar:  # the sidecar is what the block carries; make it differ from the processed bf16 field
        s13, s2 = s13 * 1.0009765625, s2 * 0.9990234375
    return nl.MarlinExpertBlock(f["w13"], f["w2"], f["s13"], f["s2"], f["gs13"].reshape(E, 1), f["gs2"].reshape(E, 1),
                                s13, s2)


BLOCKS = {0: _block(1), 1: _block(2, sidecar=False), 2: _block(3, padded=True)}
GROUPS = [(BLOCKS[2], [5, 0, 8]), (BLOCKS[0], [3]), (BLOCKS[1], [1, 4, 2, 7])]


def _row():
    return k.ExpertGGML(torch.full((2 * N_FF, HID // 64, 36), 0x5A, dtype=torch.uint8),
                        torch.full((HID, N_FF // 64, 36), 0x5A, dtype=torch.uint8), 1.0, 1.0, 1.0)


def _same(got, ref):
    assert len(got) == len(ref)
    for a, b in zip(got, ref):
        assert torch.equal(a.gu, b.gu) and torch.equal(a.down, b.down)
        assert (a.sg, a.su, a.sd) == (b.sg, b.su, b.sd)
        assert tuple(a.gu.shape) == tuple(b.gu.shape) and tuple(a.down.shape) == tuple(b.down.shape)


class _Ops(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.n, self.on = 0, True

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if self.on:
            self.n += 1
        return func(*args, **(kwargs or {}))


def _silent(m):
    """``_convert_codes_kernel`` launched without counting its interpreter ops (the kernel is not the unit's Python)."""
    one = kx._convert_codes_kernel

    class _L:
        def __getitem__(self, grid):
            launch = one[grid]

            def run(*a, **kw):
                m.on = False
                try:
                    return launch(*a, **kw)
                finally:
                    m.on = True
            return run
    return _L()


def test_slots_to_cpu_groups_native_same_bytes_and_scales(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "0")
    ref = sc.ExpertLayoutMover("cpu", mode="gpu").slots_to_cpu_groups(GROUPS)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "1")
    mv = sc.ExpertLayoutMover("cpu", mode="gpu")
    j0 = se.stats["jobs"]
    got = mv.slots_to_cpu_groups(GROUPS)
    assert se.stats["jobs"] - j0 == 2  # gather + scales, landing into the host run
    _same(got, ref)
    assert mv.experts == 8
    # the no-sidecar block's scales are the processed bf16 field, the sidecar blocks' the fp32 sidecar as is
    assert got[3].sg == float(BLOCKS[0].gs13_f32[3]) and got[3].sd == float(BLOCKS[0].gs2_f32[3])
    assert got[4].sg == float(nl.global_scale_marlin_to_f32(BLOCKS[1].gs13[1]).float())


def test_slots_into_rows_native_same_rows_and_scales(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "0")
    ref_rows = [_row() for _ in range(8)]
    ref = sc.ExpertLayoutMover("cpu", mode="gpu").slots_into_rows(GROUPS, ref_rows)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "1")
    rows = [_row() for _ in range(8)]
    keep = [r.gu.data_ptr() for r in rows]
    j0 = se.stats["jobs"]
    got = sc.ExpertLayoutMover("cpu", mode="gpu").slots_into_rows(GROUPS, rows)
    assert se.stats["jobs"] - j0 == 2  # gather + scales, the rows straight into the spare rows
    assert got == ref
    for a, b, p in zip(rows, ref_rows, keep):
        assert a.gu.data_ptr() == p  # in place: the spare row keeps its arena address
        assert torch.equal(a.gu, b.gu) and torch.equal(a.down, b.down)
    with pytest.raises(sc.FormhpControlError):  # rows that do not fit: the torch path names it
        sc.ExpertLayoutMover("cpu", mode="gpu").slots_into_rows(GROUPS, rows[:7])


def test_slots_to_cpu_native_by_batch(monkeypatch):
    addrs = [6, 2, 0, 8, 1]
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "0")
    ref = sc.ExpertLayoutMover("cpu", mode="gpu", batch=2).slots_to_cpu(BLOCKS[1], addrs)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "1")
    j0 = se.stats["jobs"]
    got = sc.ExpertLayoutMover("cpu", mode="gpu", batch=2).slots_to_cpu(BLOCKS[1], addrs)
    assert se.stats["jobs"] - j0 == 6  # three batches, two jobs each
    _same(got, ref)


def _groups(n):
    ids = [(3 * i + 1) % E for i in range(n)]
    return [(BLOCKS[0], ids[: n // 2]), (BLOCKS[1], ids[n // 2:])]


@pytest.mark.parametrize("entry", ["groups", "rows"])
def test_repro_h2c_units_have_no_tensor_op_per_expert(monkeypatch, entry):
    """formb177 swap jobs: host_cpu (5090 -> CPU rows) was the one unit kind left in Python -- per call one index tensor, four
    launches, the scale ops, and per expert a view, a copy and a scale copy; its stage stayed serial beside the decode."""
    mv = sc.ExpertLayoutMover("cpu", mode="gpu")

    def call(n):
        if entry == "groups":
            mv.slots_to_cpu_groups(_groups(n))
        else:
            mv.slots_into_rows(_groups(n), [_row() for _ in range(n)])

    def count(n):
        call(n)  # steady state (lru-cached tables)
        m = _Ops()
        monkeypatch.setattr(kx, "_convert_codes_kernel", _silent(m))
        rows = [_row() for _ in range(n)] if entry == "rows" else None
        try:
            with m:
                if rows is None:
                    mv.slots_to_cpu_groups(_groups(n))
                else:
                    mv.slots_into_rows(_groups(n), rows)
        finally:
            monkeypatch.undo()
            monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
        return m.n

    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "1")
    a, b = count(2), count(8)
    assert a == b, (a, b)


def test_the_switch_off_is_the_torch_path_with_ops_per_expert(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "0")
    mv = sc.ExpertLayoutMover("cpu", mode="gpu")

    def count(n):
        mv.slots_to_cpu_groups(_groups(n))
        m = _Ops()
        with m:
            mv.slots_to_cpu_groups(_groups(n))
        return m.n

    assert count(8) > count(2)


@pytest.mark.parametrize("refuse", ["gather", "landing"])
def test_a_refused_engine_takes_the_torch_path(monkeypatch, refuse):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "0")
    ref = sc.ExpertLayoutMover("cpu", mode="gpu").slots_to_cpu_groups(GROUPS)
    ref_rows = [_row() for _ in range(8)]
    ref_sc = sc.ExpertLayoutMover("cpu", mode="gpu").slots_into_rows(GROUPS, ref_rows)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "1")
    real = se.submit_copies
    what = "h2c_gather" if refuse == "gather" else ("rows_to_cpu", "convert_rows_out")
    monkeypatch.setattr(se, "submit_copies", lambda dev, host, ops, w: None if w in what else real(dev, host, ops, w))
    _same(sc.ExpertLayoutMover("cpu", mode="gpu").slots_to_cpu_groups(GROUPS), ref)
    rows = [_row() for _ in range(8)]
    assert sc.ExpertLayoutMover("cpu", mode="gpu").slots_into_rows(GROUPS, rows) == ref_sc
    for a, b in zip(rows, ref_rows):
        assert torch.equal(a.gu, b.gu) and torch.equal(a.down, b.down)


def test_a_block_the_engine_cannot_address_runs_the_torch_path(monkeypatch):
    b = BLOCKS[0]
    strided = nl.MarlinExpertBlock(b.w13.transpose(1, 2).contiguous().transpose(1, 2), b.w2, b.s13, b.s2, b.gs13, b.gs2,
                                   b.gs13_f32, b.gs2_f32)  # w13 rows not one run each
    groups = [(strided, [4, 1])]
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "0")
    ref = sc.ExpertLayoutMover("cpu", mode="gpu").slots_to_cpu_groups(groups)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "1")
    j0 = se.stats["jobs"]
    _same(sc.ExpertLayoutMover("cpu", mode="gpu").slots_to_cpu_groups(groups), ref)
    assert se.stats["jobs"] == j0  # not taken: no engine job
    assert sc.ExpertLayoutMover("cpu", mode="gpu")._slots_codes_native([(BLOCKS[0], [E])]) is None  # slot out of range


def test_the_h2c_units_count_no_python_stage_when_native(monkeypatch):
    """The FORMHP-SWAP-LANES python_stages: the 5090 -> CPU unit kinds are native (flip rows always, staged rows on the bulk
    landing) unless the switch is off or the mover converts on the host."""
    nat = sc.CascadeSwapDriver._h2c_unit_native
    gpu_bulk = SimpleNamespace(mode="gpu", bulk=True)
    gpu_plain = SimpleNamespace(mode="gpu", bulk=False)
    assert nat(gpu_bulk, False) and nat(gpu_bulk, True) and nat(gpu_plain, True)
    assert not nat(gpu_plain, False)  # the per-batch pageable landing stays Python
    assert not nat(SimpleNamespace(mode="cpu", bulk=True), True)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "0")
    assert not nat(gpu_bulk, True)

    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "1")
    ran = []
    drv = SimpleNamespace(lane_serial=0, lane_parallel=0, lane_cpu_ms=0.0)
    drv._decode_live = lambda: True
    drv._lanes_on = lambda job: True
    drv._paced = lambda units, call, **kw: [call(u) for u in units]
    drv._lane_cpu = lambda ms: None
    drv._lane_run = lambda units, job, link: [u() for u in units]
    drv._lane_pool = lambda n: SimpleNamespace(submit=lambda f, *a: SimpleNamespace(result=lambda r=f(*a): r))

    def h2c_unit(mv, flip):
        u = lambda: ran.append("h2c")  # noqa: E731
        if not sc.CascadeSwapDriver._h2c_unit_native(mv, flip):  # as _stage_down_units marks it
            u.native = False
        return u

    job = SimpleNamespace(urgent=False, unbounded=False, lanes=1)
    sc.CascadeSwapDriver._run_lanes(drv, {"host_cpu": [h2c_unit(gpu_bulk, False)], "seat0": [lambda: ran.append("s0")]},
                                    job)
    assert sorted(ran) == ["h2c", "s0"]
    assert drv.lane_parallel == 1 and drv.lane_serial == 0 and int(getattr(drv, "lane_python_stage", 0)) == 0
    sc.CascadeSwapDriver._run_lanes(drv, {"host_cpu": [h2c_unit(gpu_plain, False)], "seat0": [lambda: ran.append("s0")]},
                                    job)
    assert drv.lane_python_stage == 1 and drv.lane_serial == 1  # a Python form still holds its stage serial
