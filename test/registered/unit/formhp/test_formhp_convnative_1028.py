# SPDX-License-Identifier: Apache-2.0
"""formhp-convnative-1028: a swap conversion unit has no tensor op per expert and no device op for its global scales. CPU only
(the layout kernels in the Triton interpreter, the C++ swap engine's CPU build).

formb169 bs1 py-spy (pyspy_tp0_bs1_169), formhp-swap-stage thread 40.6 % busy -- ~8.5 ms of a 21-ms round: cpu_mail_run 3.4 ms
(the CPU -> Marlin unit), rows_into_rows 2.7 ms (the mailbox run -> spare CPU rows unit). formb171 bs6: GIL wait 10.1 ms a round,
swap-thread CPU 23.8 ms. Counted outside the Triton kernels, the CPU -> Marlin unit issued 35 aten ops for 2 experts and 71 for
8 (6 views per expert for its copies, ~20 for the global / exact scales the host already held as floats); the mailbox -> CPU
unit read the exact / processed scales back through ~10 device ops and staged the rows through views per expert.

Pinned: both units issue the same number of tensor ops for 2 and for 8 experts; their bytes and scales equal the torch path's
bit for bit (a NaN exact scale takes the processed one); an engine that refuses runs the torch path with the same result; the
switch off is the torch path; FORMHP-SWAP-LANES splits the lanes' CPU by unit kind.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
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

N_FF, HID = 128, 128


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CONVERT_NATIVE", "1")
    se.prepare(["cpu"], wait=True)
    assert ("cpu", -1) in se._ENGINES, se._FAILED
    yield


def _experts(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        gu = torch.randint(0, 256, (2 * N_FF, HID // 64, 36), dtype=torch.uint8, generator=g)
        dn = torch.randint(0, 256, (HID, N_FF // 64, 36), dtype=torch.uint8, generator=g)
        s = float(torch.rand(1, generator=g)) * 3 + 1e-3
        out.append(k.ExpertGGML(gu, dn, s, s, float(torch.rand(1, generator=g)) * 2 + 1e-4))
    return out


def _spare(n, fill=7):
    return [k.ExpertGGML(torch.full((2 * N_FF, HID // 64, 36), fill, dtype=torch.uint8),
                         torch.full((HID, N_FF // 64, 36), fill, dtype=torch.uint8), 1.0, 1.0, 1.0) for _ in range(n)]


class _Ops(TorchDispatchMode):
    """aten ops issued OUTSIDE the layout kernels (their interpreter runs are not the unit's own ops)."""

    def __init__(self):
        super().__init__()
        self.n, self.on = 0, True

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if self.on:
            self.n += 1
        return func(*args, **(kwargs or {}))


@pytest.fixture
def ops(monkeypatch):
    box = {}

    def quiet(fn):
        def run(*a, **kw):
            m = box.get("m")
            if m is not None:
                m.on = False
            try:
                return fn(*a, **kw)
            finally:
                if m is not None:
                    m.on = True
        return run

    monkeypatch.setattr(kx, "convert_weights", quiet(kx.convert_weights))
    monkeypatch.setattr(kx, "convert_scales", quiet(kx.convert_scales))
    one = getattr(kx, "_convert_codes_kernel", None)
    if one is not None:  # formhp-onelaunch-1029: the one-launch kernel's interpreter run is not the unit's own ops either

        class _QuietLaunch:
            def __getitem__(self, grid):
                return quiet(one[grid])

        monkeypatch.setattr(kx, "_convert_codes_kernel", _QuietLaunch())

    def count(fn):
        fn()  # steady state: the lru-cached kernel tables are built once per device, not per unit
        box["m"] = m = _Ops()
        with m:
            fn()
        box["m"] = None
        return m.n

    return count


def _bits(t):
    return t.contiguous().view(torch.uint8).reshape(-1)


def _down(ex, native, monkeypatch, param_dtype=torch.bfloat16):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CONVERT_NATIVE", "1" if native else "0")
    return sc.ExpertLayoutMover("cpu", param_dtype=param_dtype, mode="gpu").cpu_to_marlin_stacked(ex)


def test_host_global_scales_equal_the_device_ops():
    g = torch.tensor([1e-3, 0.0371, 0.5, 1.0, 1.7, 3.14159, 1e-30, 6.5e4, 2.0**-100], dtype=torch.float32)
    g = torch.cat([g, torch.rand(500, generator=torch.Generator().manual_seed(3)) * 4])
    ref = nl.global_scale_f32_to_marlin(g).reshape(-1).view(torch.int16).numpy().view(np.uint16)
    assert np.array_equal(sc.marlin_gs_host(g.numpy()), ref)
    back = nl.global_scale_marlin_to_f32(torch.from_numpy(ref.view(np.int16)).view(torch.bfloat16)).numpy()
    assert np.array_equal(sc.marlin_gs_f32_host(ref).view(np.uint32), back.view(np.uint32))


def test_repro_formb169_the_down_unit_has_no_tensor_op_per_expert(ops, monkeypatch):
    mv = sc.ExpertLayoutMover("cpu", mode="gpu")
    few, many = _experts(2), _experts(8, seed=1)
    a = ops(lambda: mv.cpu_to_marlin_stacked(few))
    b = ops(lambda: mv.cpu_to_marlin_stacked(many))
    assert a == b, (a, b)  # before: 35 for 2 experts, 71 for 8 (6 views per expert + the device global-scale pass)
    assert b <= 36, b  # incl. the one-launch wrapper's outputs + byte views (formhp-onelaunch-1029; the four launches' were not counted)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CONVERT_NATIVE", "0")  # the torch path still grows with the experts
    assert ops(lambda: mv.cpu_to_marlin_stacked(many)) > ops(lambda: mv.cpu_to_marlin_stacked(few))


@pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float16])
def test_the_down_unit_is_bit_identical_to_the_torch_path(monkeypatch, param_dtype):
    ex = _experts(5, seed=4)
    f0, e0 = _down(ex, False, monkeypatch, param_dtype)
    f1, e1 = _down(ex, True, monkeypatch, param_dtype)
    assert list(f1) == list(f0) == list(sc.MARLIN_FIELDS)
    for f in sc.MARLIN_FIELDS:
        assert f1[f].dtype == f0[f].dtype and tuple(f1[f].shape) == tuple(f0[f].shape), f
        assert f1[f].is_contiguous(), f
        assert torch.equal(_bits(f1[f]), _bits(f0[f])), f
    assert e1.dtype == torch.float32 and tuple(e1.shape) == (5, 2) and e1.is_contiguous()
    assert torch.equal(_bits(e1), _bits(e0))


def test_a_refused_down_engine_job_takes_the_torch_copies(monkeypatch):
    ex = _experts(4, seed=5)
    f0, e0 = _down(ex, False, monkeypatch)
    monkeypatch.setattr(se, "submit_copies", lambda *a, **kw: None)
    f1, e1 = _down(ex, True, monkeypatch)
    for f in sc.MARLIN_FIELDS:
        assert torch.equal(_bits(f1[f]), _bits(f0[f])), f
    assert torch.equal(_bits(e1), _bits(e0))


def test_a_strided_cpu_row_runs_the_torch_path(monkeypatch):
    ex = _experts(3, seed=6)
    f0, _ = _down(ex, False, monkeypatch)
    big = torch.zeros((2 * N_FF, HID // 64, 72), dtype=torch.uint8)
    big[..., :36] = ex[1].gu
    ex[1] = k.ExpertGGML(big[..., :36], ex[1].down, ex[1].sg, ex[1].su, ex[1].sd)  # a strided view
    seen = []
    monkeypatch.setattr(se, "submit_copies", lambda *a, **kw: seen.append(a) or None)
    f1, _ = _down(ex, True, monkeypatch)
    assert not seen  # never handed to the engine
    assert torch.equal(_bits(f1["w13"]), _bits(f0["w13"]))


def _run(n, seed, nan_at=()):
    """A mailbox UP run of ``n`` experts (Marlin slots, pinned-like host rows) + the fields it carries."""
    fields, exact = sc.ExpertLayoutMover("cpu", mode="gpu").cpu_to_marlin_stacked(_experts(n, seed=seed))
    exact = exact.clone()
    for i in nan_at:
        exact[i] = float("nan")
    codec = sc.MarlinPayloadCodec.from_block(SimpleNamespace(**fields))
    stride = sc._align(sc._HDR_BYTES + codec.nbytes, sc._SLOT_ALIGN)
    rows = torch.zeros((n, stride), dtype=torch.uint8)
    sc.pack_fields_rows(codec, fields, exact, rows)
    return codec, rows


def _up(codec, rows, native, monkeypatch, fill=7):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CONVERT_NATIVE", "1" if native else "0")
    dsts = _spare(int(rows.shape[0]), fill)
    keep = [(d.gu.data_ptr(), d.down.data_ptr()) for d in dsts]
    scs = sc.ExpertLayoutMover("cpu", mode="gpu").rows_into_rows(codec, rows, dsts)
    assert [(d.gu.data_ptr(), d.down.data_ptr()) for d in dsts] == keep  # written IN PLACE
    return dsts, scs


@pytest.mark.parametrize("nan_at", [(), (1, 3)])
def test_the_up_unit_is_bit_identical_to_the_torch_path(monkeypatch, nan_at):
    codec, rows = _run(5, 7, nan_at)
    d0, s0 = _up(codec, rows, False, monkeypatch)
    d1, s1 = _up(codec, rows, True, monkeypatch, fill=9)
    assert s1 == s0
    for a, b in zip(d1, d0):
        assert torch.equal(a.gu, b.gu) and torch.equal(a.down, b.down)


def test_repro_formb169_the_up_unit_has_no_tensor_op_per_expert(ops, monkeypatch):
    c2, r2 = _run(2, 8)
    c8, r8 = _run(8, 9)
    mv = sc.ExpertLayoutMover("cpu", mode="gpu")
    s2, s8 = _spare(2), _spare(8)  # the spare rows exist before the unit (the arena)
    a = ops(lambda: mv.rows_into_rows(c2, r2, s2))
    b = ops(lambda: mv.rows_into_rows(c8, r8, s8))
    assert a == b, (a, b)  # before: the views per expert of the row staging + ~10 device scale ops
    assert b <= 24, b  # the one-launch wrapper's outputs + byte views (formhp-onelaunch-1029)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CONVERT_NATIVE", "0")
    assert ops(lambda: mv.rows_into_rows(c8, r8, s8)) > ops(lambda: mv.rows_into_rows(c2, r2, s2))


@pytest.mark.parametrize("refuse", ["convert_rows_in", "convert_rows_out"])
def test_a_refused_up_engine_job_takes_the_torch_path(monkeypatch, refuse):
    codec, rows = _run(4, 10, (2,))
    d0, s0 = _up(codec, rows, False, monkeypatch)
    real = se.submit_copies
    monkeypatch.setattr(se, "submit_copies", lambda dev, host, o, what: None if what == refuse else real(dev, host, o, what))
    d1, s1 = _up(codec, rows, True, monkeypatch, fill=3)
    assert s1 == s0
    for a, b in zip(d1, d0):
        assert torch.equal(a.gu, b.gu) and torch.equal(a.down, b.down)


def test_the_lanes_line_splits_the_cpu_by_unit_kind():
    assert sc._unit_kind("host_peer2") == "host_peer*" and sc._unit_kind("down_mailbox_seat1") == "down_mailbox_seat*"
    assert sc._unit_kind("peer_cpu") == "peer_cpu"
    drv = SimpleNamespace(mover=SimpleNamespace(thread_bytes=lambda: 0), executor=SimpleNamespace(tuner=None))
    for link in ("host_peer1", "host_peer2", None):
        sc.CascadeSwapDriver._timed(drv, "peer_cpu", 1.0, lambda: 0, None, link)()
    assert {k_: v[0] for k_, v in drv.unit_cpu.items()} == {"host_peer*": 2, "peer_cpu": 1}
    drv.unit_cpu = {"host_peer*": [2, 0.004], "peer_cpu": [1, 0.010]}
    assert sc.CascadeSwapDriver._unit_cpu_fmt(drv, 2) == "peer_cpu:1/5.00,host_peer*:2/2.00"
    drv.unit_cpu["peer_cpu"] = [3, 0.016]
    assert sc.CascadeSwapDriver._unit_cpu_fmt(drv, 3) == "peer_cpu:2/2.00"  # only what ran since the last line
    assert sc.CascadeSwapDriver._unit_cpu_fmt(drv, 3) == "-"


def test_formhp_unitgate_a_python_host_peer_unit_keeps_the_lanes_serial(monkeypatch):
    """formhp-unitgate-1028: native conversion + an open engine is not enough -- put_runs (host <-> peer, in the seat lanes)
    and the conversion's Triton launches are still Python; one Python unit in a lane is the formb171 picture."""
    drv = SimpleNamespace(device=torch.device("cpu"), lane_units_native=None)
    drv.lane_units_native = lambda: sc.CascadeSwapDriver._units_native(drv)
    assert sc._convert_native_on() and ("cpu", -1) in se._ENGINES
    monkeypatch.setitem(sc._LANE_UNITS_NATIVE, "host_peer", False)
    assert sc.CascadeSwapDriver._units_native(drv) is False  # 5c0329b95 said True here
    assert sc.CascadeSwapDriver._lanes_gil_free_peek(drv) is False  # -> serial beside the decode
    monkeypatch.setitem(sc._LANE_UNITS_NATIVE, "host_peer", True)
    drv._host_peer_native = lambda: sc.CascadeSwapDriver._host_peer_native(drv)
    assert sc.CascadeSwapDriver._units_native(drv) is True
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CONVERT_ONE_LAUNCH", "0")  # four launches per unit again: not native
    assert sc.CascadeSwapDriver._units_native(drv) is False


def test_the_lanes_coupling_sees_native_units_only_with_the_engine_open(monkeypatch):
    for k_ in sc._LANE_UNITS_NATIVE:
        monkeypatch.setitem(sc._LANE_UNITS_NATIVE, k_, True)
    drv = SimpleNamespace(device=torch.device("cpu"))
    drv._host_peer_native = lambda: sc.CascadeSwapDriver._host_peer_native(drv)
    assert sc.CascadeSwapDriver._units_native(drv) is True  # every kind native, switch on, the CPU engine open (fixture)
    monkeypatch.setitem(se._COOL, ("cpu", -1), 3)
    assert sc.CascadeSwapDriver._units_native(drv) is False  # a paused engine: the torch path runs
    monkeypatch.delitem(se._COOL, ("cpu", -1))
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CONVERT_NATIVE", "0")
    assert sc.CascadeSwapDriver._units_native(drv) is False
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CONVERT_NATIVE", "1")
    monkeypatch.delitem(se._ENGINES, ("cpu", -1))
    assert sc.CascadeSwapDriver._units_native(drv) is False  # not built / opened yet
