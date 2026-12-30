# SPDX-License-Identifier: Apache-2.0
"""v3 (S5b) on the PRODUCTION path, all four expert forms: the arena is demand-committed BY DEFAULT (new features ship ON), nobody passes ``demand=`` in production code,
and each form's own ``claim_slot`` / ``release_slot(s)`` move real (fake-driver) physical bytes through the one ChunkLedger.

The other v100lend tests pin ``demand=False`` on purpose (they test the v2 backing, FakeKv has no ``cover_sink``); THIS file is the one that runs the default.
What is faked: the device (a CUDA VMM driver with the real invariants, v100lend_fakes) and the tensors (CPU zeros). What is real: the production allocators
(``alloc_arena_fields`` / ``alloc_layer_fields`` called exactly as the form constructors call them, no ``demand`` argument), the forms' ``field_rows`` / ``claim_slot`` /
``release_slot(s)`` and the ledger.
"""

import ast
import inspect
import os
import sys
import types
from unittest import mock

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import flliper.srt.mem_cache.kv_vmm_backing as backing  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_vmm as VM  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts as FX  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_int4 as FI  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_tm as FT  # noqa: E402

from v100lend_fakes import G, FakeDriver, _fake_torch  # noqa: E402

MOE = os.path.dirname(VM.__file__)
FORM_FILES = ("formhp_v100_experts.py", "formhp_v100_experts_tm.py", "formhp_v100_experts_int4.py")


@pytest.fixture
def env():
    drv = FakeDriver()
    with mock.patch.multiple(backing, _driver=lambda: drv, torch=_fake_torch()):
        yield drv


def _kw():
    """The only thing a test adds to the production call: the device stand-in. NO ``demand``."""
    return dict(kv=backing, tensor_of=lambda f, o, nb, dt, sh: torch.zeros(sh, dtype=dt))


# ---- the default and the call sites -----------------------------------------------------------------------------------------------------------------------------
def test_the_default_of_the_arena_is_demand_on():
    assert inspect.signature(VM.VmmFields.__init__).parameters["demand"].default is True
    assert inspect.signature(VM.open_fields).parameters["kw"].kind is inspect.Parameter.VAR_KEYWORD


def test_no_production_caller_turns_demand_off_or_sets_it_at_all():
    """Every place that builds the arena or the backend: no ``demand=False`` literal and no ``demand=`` on the allocators (the flag is only READ from the fields)."""
    for name in FORM_FILES + ("formhp_arena_vmm.py",):
        tree = ast.parse(open(os.path.join(MOE, name)).read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = getattr(node.func, "attr", getattr(node.func, "id", ""))
                for kwd in node.keywords:
                    if kwd.arg == "demand":
                        assert fn in ("VmmFields", "ReleaseBackend") and not (isinstance(kwd.value, ast.Constant) and kwd.value.value is False), (name, node.lineno)
    peer = open(os.path.join(MOE, "formhp_v100_peer.py")).read()
    assert 'demand=bool(getattr(vm, "demand", False))' in peer       # the backend FOLLOWS the fields; the fields default ON


def test_the_constructors_unpack_the_allocators_in_the_order_they_return():
    """alloc_arena_fields / alloc_layer_fields return (fields, tensors, why). The NVFP4 forms once unpacked (fields, why, tensors): a TypeError at the first real boot with VMM."""
    for name in FORM_FILES:
        tree = ast.parse(open(os.path.join(MOE, name)).read())
        n = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and getattr(node.value.func, "attr", "") == "alloc_arena_fields":
                tg = node.targets[0]
                assert [ast.unparse(e) for e in tg.elts] == ["self.vmm", "_vt", "self.vmm_why"], (name, node.lineno)
                n += 1
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.IfExp):          # tm / int4: ``(None, None, "cpu device") if ... else alloc_layer_fields(...)``
                call = node.value.orelse
                if isinstance(call, ast.Call) and getattr(call.func, "attr", "") == "alloc_layer_fields":
                    assert [ast.unparse(e) for e in node.targets[0].elts] == ["self.vmm", "_vt", "self.vmm_why"], (name, node.lineno)
                    n += 1
        assert n >= 1, name


def _at_va(vf, tensors_by_field, layers):
    """The per-layer forms read each layer's slot rows from ``tensor.data_ptr()``: on the device the tensors LIVE on the arena's VA, here (CPU zeros) they do not, so stand-ins
    report the VA the production allocator laid them out at (layers back to back in every field)."""
    out = {f: {} for f in tensors_by_field}
    for f, per_layer in tensors_by_field.items():
        off = 0
        for L in layers:
            t = per_layer[L]
            out[f][L] = types.SimpleNamespace(data_ptr=(lambda f=f, off=off: vf.va(f, off)), numel=t.numel, element_size=t.element_size, shape=t.shape)
            off += t.numel() * t.element_size()
    return out


# ---- the four forms, each through its production allocator with the default -------------------------------------------------------------------------------------
def _fast():
    o = object.__new__(FX.V100Experts)
    o.off, o.cap, o.layers = {0: 0, 1: 8 * FX.NSH}, {0: 8, 1: 8}, [0, 1]
    n = 16 * FX.NSH
    o.vmm, _vt, o.vmm_why = VM.alloc_arena_fields(
        torch.device("cpu"), n, {"w13": ((2560, 40), torch.int32), "w2": ((160, 320), torch.int32), "c13": ((160, 320), torch.uint8), "c2": ((10, 2560), torch.uint8)},
        lambda s: None, **_kw())
    return o


def _grouped():
    H, I, n = 256, 256, 16
    o = object.__new__(FX.V100ExpertsGrouped)
    o.off, o.cap, o.layers = {0: 0, 1: 8}, {0: 8, 1: 8}, [0, 1]
    o.P13, o.P2 = (H // 16) * 2 * I, (I // 16) * H
    o.vmm, _vt, o.vmm_why = VM.alloc_arena_fields(
        torch.device("cpu"), n, {"w13": ((H, 2 * I // 8), torch.int32), "w2": ((I, H // 8), torch.int32), "c13": ((o.P13,), torch.uint8), "c2": ((o.P2,), torch.uint8)},
        lambda s: None, **_kw())
    o.w13, o.w2, o.c13, o.c2 = _vt["w13"], _vt["w2"], _vt["c13"], _vt["c2"]
    o.g13, o.g2 = torch.zeros(n, 2), torch.zeros(n, 1)
    return o


def _tm():
    o = object.__new__(FT.V100ExpertsTm)
    o.layers, o.cap = [0, 1], {0: 8, 1: 8}
    o.vmm, _vt, o.vmm_why = VM.alloc_layer_fields(
        torch.device("cpu"), {"w13": ((512, 512), torch.uint8, 0), "s13": ((64, 512), torch.float16, 0), "w2": ((512, 512), torch.uint8, 0), "s2": ((64, 512), torch.float16, 0)},
        {0: 8, 1: 8}, o.layers, lambda s: None, **_kw())
    _vt = _at_va(o.vmm, _vt, o.layers)
    o.w13, o.s13, o.w2, o.s2 = _vt["w13"], _vt["s13"], _vt["w2"], _vt["s2"]
    return o


def _int4():
    H, I, Gq = 512, 512, 64
    o = object.__new__(FI.V100ExpertsInt4)
    o.layers, o.cap = [0, 1], {0: 8, 1: 8}
    o.vmm, _vt, o.vmm_why = VM.alloc_layer_fields(
        torch.device("cpu"), {"q13": ((2 * I, H // 2), torch.uint8, 0), "s13": ((2 * I, H // Gq), torch.float16, 0), "z13": ((I, H // Gq), torch.uint8, 0x88),
                              "q2": ((H, I // 2), torch.uint8, 0), "s2": ((H, I // Gq), torch.float16, 0), "z2": ((H // 2, I // Gq), torch.uint8, 0x88)},
        {0: 8, 1: 8}, o.layers, lambda s: None, **_kw())
    _vt = _at_va(o.vmm, _vt, o.layers)
    o.q13, o.s13, o.z13, o.q2, o.s2, o.z2 = (_vt[k] for k in ("q13", "s13", "z13", "q2", "s2", "z2"))
    return o


@pytest.mark.parametrize("build", [_fast, _grouped, _tm, _int4], ids=["nvfp4-fast", "nvfp4-grouped", "turbomind", "int4"])
def test_each_form_on_the_default_arena_commits_nothing_at_boot_backs_a_placed_expert_and_gives_it_back(env, build):
    f = build()
    assert f.vmm is not None, f.vmm_why
    assert f.vmm.demand is True and f.vmm.ledger is not None, "the default arena of every form is the demand-committed one"
    base = env.physical()
    assert base == G and f.vmm.ledger.committed_bytes() == 0, "nothing is held at the boot but the ONE replacement page"
    rows = f.field_rows(0)
    assert rows and set(rows) == set(f.vmm.sizes)
    got = f.claim_slot(0, 0)                                                   # the form's own claim -- what its placement loop calls
    assert got > 0 and env.physical() == base + got and f.vmm.ledger.experts_bytes() == sum(bpe for (_p, bpe, _c) in rows.values())
    got2 = f.claim_slot(1, 3)                                                  # another layer's slot (the ledger counts shared granules)
    assert env.physical() == base + got + got2 and got2 >= 0
    assert f.release_slot(0, 0) >= 0
    assert f.release_slots(1, [3]) >= 0
    assert env.physical() == base and f.vmm.ledger.committed_bytes() == 0 and f.vmm.ledger.experts_bytes() == 0


@pytest.mark.parametrize("build", [_fast, _grouped, _tm, _int4], ids=["nvfp4-fast", "nvfp4-grouped", "turbomind", "int4"])
def test_each_form_release_many_is_one_pass_and_a_double_release_is_named(env, build):
    f = build()
    base = env.physical()
    for s in range(4):
        f.claim_slot(0, s)
    assert env.physical() > base
    f.release_slots(0, [0, 1, 2, 3])
    assert env.physical() == base
    with pytest.raises(Exception):
        f.release_slots(0, [0])


def test_the_v2_alternative_is_the_named_off_switch_of_the_forms_and_changes_the_boot(env):
    """The deliberate counter-test: ``demand=False`` through the same production allocator backs everything at the boot and the forms' claims become no-ops."""
    o = object.__new__(FX.V100ExpertsGrouped)
    vf, _t, why = VM.alloc_arena_fields(torch.device("cpu"), 16, {"w13": ((256, 64), torch.int32)}, lambda s: None, demand=False, **_kw())
    o.vmm = vf
    assert vf.demand is False and env.physical() > 0 and o.claim_slot(0, 0) == 0
