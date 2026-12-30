# SPDX-License-Identifier: Apache-2.0
"""v100lend-peer-1110 (contract P2): the V100 experts' big fields on a fixed VMM reservation, the Join's ``vram.geometry``.

Step 3 (CPU only: a fake ``KvVmmArena`` / CPU tensors stand in for the device):
  * the closure of ``formhp_v100_peer`` (derived by the AST test of test_formhp_pf2b_v100stage_1109) now holds ``formhp_arena_vmm.py`` and ``kv_vmm_backing.py`` -- neither
    imports flliper; ``formhp_arena_vmm`` loads ``kv_vmm_backing`` by path under a flliper-refusing finder;
  * the per-sub byte constants are the contract's (409600 / 204800 / 51200 / 25600 / 8 / 4, expert 2 764 848 B) and equal the experts module's own slot constants;
  * the four big fields get ONE region each, granule aligned, backed in full; ``tensor`` is zero at birth, a fill byte (the int4 zero points 0x88) is honoured;
  * the per-layer forms (fp8 / mxfp4 / int4) lay the layers back to back: layer L starts at ``sum(n before L) x slot bytes`` -- the SAME formula as the NVFP4 arena;
  * no VMM (attribute 102 = 0, or a refused boot commit): ``open_fields`` -> (None, why), the ON line says OFF with the reason, the Join says backend=none -- never silent;
  * ``field_rows`` / ``vmm_geometry`` of every form (GGUF: named none).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import ast
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import types

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.layers.moe import formhp_v100_experts as X  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_gguf as XG  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_int4 as XI  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_tm as XT  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_vmm as VM  # noqa: E402

MOE = pathlib.Path(VM.__file__).parent
SRT = MOE.parent.parent
G = 2 << 20
MIB = 1 << 20


# ---------------------------------------------------------------------------------------------------------------------------------------------
# a fake device: a granule-2-MiB arena over CPU buffers
# ---------------------------------------------------------------------------------------------------------------------------------------------
class FakeKv:
    """The slice of kv_vmm_backing ``formhp_arena_vmm`` uses."""

    class KvVmmArena:
        made = []

        def __init__(self, device_id, reserve_bytes, commit_chunk_bytes, retain_handles, with_pool, sink):
            assert with_pool is False and sink is True and retain_handles is False and commit_chunk_bytes == 1
            self.device_id, self.reserved, self.granularity, self.base = device_id, reserve_bytes, G, 0x7F00_0000_0000
            self.committed = []
            self.backed_bytes = 0
            self.closed = False
            FakeKv.KvVmmArena.made.append(self)

        def commit_range(self, offset, n):
            assert offset % G == 0, "a field must start on a granule"
            self.committed.append((offset, n))
            self.backed_bytes += -(-n // G) * G

        def close(self):
            self.closed = True

    @staticmethod
    def query_granularity(idx):
        return G


def _cpu_tensor_of(bufs):
    def f(field, off, nb, dtype, shape):
        buf = bufs.setdefault(field, torch.full((1 << 24,), 0xAB, dtype=torch.uint8))   # dirty on purpose: ``tensor`` must zero it
        return buf[off:off + nb].view(dtype).view(tuple(shape))
    return f


@pytest.fixture(autouse=True)
def _fresh_fake(monkeypatch):
    FakeKv.KvVmmArena.made = []
    # these tests pin the v2 behaviour (the whole field backed at the boot); the demand-committed arena (S5b v3) has its own tests in test_formhp_arena_ledger_1110
    orig = VM.open_fields
    monkeypatch.setattr(VM, "open_fields", lambda dev, sizes, log=print, **kw: orig(dev, sizes, log, **{"demand": False, **kw}))
    yield


def _fields(sizes, bufs=None, **kw):
    bufs = {} if bufs is None else bufs
    return VM.VmmFields(torch.device("cpu"), sizes, kv=FakeKv, tensor_of=_cpu_tensor_of(bufs), log=lambda s: None, **{"demand": False, **kw})


# ---------------------------------------------------------------------------------------------------------------------------------------------
# closure / imports
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _flliper_imports(src):
    bad = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "flliper":
            bad.append(node.lineno)
        elif isinstance(node, ast.Import) and any(a.name.split(".")[0] == "flliper" for a in node.names):
            bad.append(node.lineno)
    return bad


# einecode S2 (fed7879ac8 / aa0cfa6710): the expert libraries are members of the one tree and import their siblings; what still loads BY PATH (and so must import nothing of flliper)
# are the arena module and the VMM carrier it loads
@pytest.mark.parametrize("path", [MOE / "formhp_arena_vmm.py", SRT / "mem_cache" / "kv_vmm_backing.py"], ids=lambda p: p.name)
def test_no_module_of_the_vmm_arena_imports_flliper(path):
    assert _flliper_imports(path.read_text()) == []


_REFUSING = r"""
import importlib.abc, importlib.util, json, sys

class Refuse(importlib.abc.MetaPathFinder):
    asked = []
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "flliper":
            Refuse.asked.append(name)
            raise ModuleNotFoundError("refused: " + name)
        return None
sys.meta_path.insert(0, Refuse())
spec = importlib.util.spec_from_file_location("formhp_arena_vmm", sys.argv[1])
m = importlib.util.module_from_spec(spec)
sys.modules["formhp_arena_vmm"] = m
spec.loader.exec_module(m)
kv = m.load_backing()
print("RESULT " + json.dumps({"kv": kv.__name__, "has_arena": hasattr(kv, "KvVmmArena"), "asked": Refuse.asked,
                              "named": sorted(k for k in sys.modules if k.split(".")[0] == "flliper")}))
"""


def test_the_vmm_module_loads_kv_vmm_backing_BY_PATH_under_a_flliper_refusing_finder():
    r = subprocess.run([sys.executable, "-I", "-c", _REFUSING, str(MOE / "formhp_arena_vmm.py")], capture_output=True, text=True, timeout=300)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    assert line, (r.stdout[-1500:], r.stderr[-2500:])
    res = json.loads(line[-1][7:])
    assert res["kv"] == "kv_vmm_backing_v100" and res["has_arena"] and res["asked"] == [] and res["named"] == [], res


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the contract's numbers
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_the_per_sub_constants_are_the_contracts_and_the_experts_own():
    assert X.V100Experts.PER_SUB == {"w13": 409600, "w2": 204800, "c13": 51200, "c2": 25600, "g13": 8, "g2": 4}
    assert (X.V100Experts.PER_SUB["w13"], X.V100Experts.PER_SUB["w2"], X.V100Experts.PER_SUB["c13"], X.V100Experts.PER_SUB["c2"]) == \
        (X.W13_BYTES, X.W2_BYTES, X.C13_BYTES, X.C2_BYTES)
    assert X.NSH * sum(X.V100Experts.PER_SUB.values()) == 2764848                      # the platzpreis of this card (contract 5.1: expert_bytes)
    assert X.V100Experts.PER_SUB["w13"] == 2560 * 40 * 4 and X.V100Experts.PER_SUB["w2"] == 160 * 320 * 4        # the plain tensors' shapes ([n,2560,40] i32, [n,160,320] i32)
    assert X.SLOT_BYTES == sum(X.V100Experts.PER_SUB.values())


# ---------------------------------------------------------------------------------------------------------------------------------------------
# VmmFields
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_each_field_gets_its_own_region_on_a_granule_and_the_boot_commit_backs_all_of_it():
    vf = _fields({"w13": 5 * G + 7, "w2": 3 * G, "c13": 100})
    assert vf.offsets == {"w13": 0, "w2": 6 * G, "c13": 9 * G} and vf.reserve == 10 * G
    a = FakeKv.KvVmmArena.made[0]
    assert a.committed == [(0, 5 * G + 7), (6 * G, 3 * G), (9 * G, 100)] and a.backed_bytes == 6 * G + 3 * G + G
    assert vf.va("w2", 12) == a.base + 6 * G + 12


def test_a_tensor_is_zero_at_birth_even_over_dirty_memory_and_honours_a_fill_byte():
    bufs = {}
    vf = _fields({"w13": 4 * G, "z13": G}, bufs)
    t = vf.tensor("w13", 0, (8, 16), torch.int32)
    assert t.dtype == torch.int32 and tuple(t.shape) == (8, 16) and not bool(t.any())
    z = vf.tensor("z13", 0, (100,), torch.uint8, fill=0x88)
    assert bool((z == 0x88).all())
    with pytest.raises(VM.VmmUnavailable):
        vf.tensor("z13", 0, (G + 1,), torch.uint8)                  # outside its field


def test_the_per_layer_forms_lay_the_layers_back_to_back_with_the_nvfp4_formula():
    """tm / int4: layer L of a field starts at ``sum(n[l < L]) x slot bytes`` -> ``off_sub x per_sub`` holds for every form (contract: one yield function)."""
    bufs = {}
    specs = {"q": ((6, 8), torch.uint8, 0), "z": ((16,), torch.uint8, 0x88), "s": ((8,), torch.float16, 0)}
    n = {0: 3, 1: 1, 2: 4}
    vf, tens, why = VM.alloc_layer_fields(torch.device("cpu"), specs, n, [0, 1, 2], log=lambda s: None, kv=FakeKv, tensor_of=_cpu_tensor_of(bufs))
    assert why == "registered" and vf is not None
    assert tens["q"][1].shape == (1, 6, 8) and tens["s"][2].dtype == torch.float16
    assert bool((tens["z"][0] == 0x88).all()) and not bool(tens["q"][2].any())
    base_q = bufs["q"].data_ptr()
    assert [tens["q"][L].data_ptr() - base_q for L in (0, 1, 2)] == [0, 3 * 48, 4 * 48]
    base_s = bufs["s"].data_ptr()
    assert [tens["s"][L].data_ptr() - base_s for L in (0, 1, 2)] == [0, 3 * 16, 4 * 16]
    geo = VM.layer_form_geometry(vf, why, tens, [0, 1, 2], {0: 3, 1: 0, 2: 4})
    assert geo["backend"] == "release" and geo["nsh"] == 1 and geo["fields"] == {"q": {"per_sub": 48, "vmm": 1}, "z": {"per_sub": 16, "vmm": 1}, "s": {"per_sub": 16, "vmm": 1}}
    assert geo["layers"] == [[0, 0, 3], [1, 3, 0], [2, 4, 4]] and geo["expert_bytes"] == 80
    rows = VM.layer_form_rows(tens, 2, 4)
    assert rows["q"] == (tens["q"][2].data_ptr(), 48, 4)


def test_a_slot_that_is_not_16_byte_aligned_is_refused_by_name_before_anything_is_reserved():
    vf, tens, why = VM.alloc_layer_fields(torch.device("cpu"), {"odd": ((5,), torch.uint8, 0)}, {0: 2}, [0], log=lambda s: None, kv=FakeKv, tensor_of=_cpu_tensor_of({}))
    assert vf is None and tens is None and "not 16-byte aligned" in why and FakeKv.KvVmmArena.made == []


# ---------------------------------------------------------------------------------------------------------------------------------------------
# no VMM: the old way, named
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_without_vmm_the_arena_stays_plain_and_the_reason_is_named_in_the_log_and_the_join(monkeypatch):
    monkeypatch.setattr(VM, "device_attrs", lambda idx: {"vmm": 0, "rdma_vmm": -1})
    said = []
    vf, why = VM.open_fields(torch.device("cuda:0"), {"w13": G}, said.append, kv=FakeKv)
    assert vf is None and "VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 0" in why
    assert any("OFF" in s and "VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 0" in s and "backend=none" in s for s in said), said
    assert FakeKv.KvVmmArena.made == []                                               # nothing was reserved
    geo = VM.geometry_dict(vf, why, nsh=4, per_sub={"w13": 1}, vmm_fields=("w13",), layers=[], expert_bytes=0)
    assert geo["backend"] == "none" and "VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED" in geo["why"] and geo["v"] == 2


def test_a_refused_boot_commit_closes_the_reservation_and_falls_back_named(monkeypatch):
    class Refusing(FakeKv):
        class KvVmmArena(FakeKv.KvVmmArena):
            def commit_range(self, offset, n):
                raise RuntimeError("cuMemCreate failed: CUDA_ERROR_OUT_OF_MEMORY")
    said = []
    vf, why = VM.open_fields(torch.device("cpu"), {"w13": G}, said.append, kv=Refusing, tensor_of=_cpu_tensor_of({}))
    assert vf is None and "CUDA_ERROR_OUT_OF_MEMORY" in why and Refusing.KvVmmArena.made[0].closed
    assert any("OFF" in s and "OUT_OF_MEMORY" in s for s in said)


def test_an_import_error_of_cuda_bindings_is_the_same_named_fallback_never_a_dead_peer(monkeypatch):
    def boom(idx):
        raise ModuleNotFoundError("No module named 'cuda'")
    monkeypatch.setattr(VM, "device_attrs", boom)
    said = []
    vf, why = VM.open_fields(torch.device("cuda:0"), {"w13": G}, said.append, kv=FakeKv)
    assert vf is None and "ModuleNotFoundError" in why and any("OFF" in s for s in said)


def test_the_on_line_names_what_it_did():
    said = []
    VM.VmmFields(torch.device("cpu"), {"w13": 4 * G}, kv=FakeKv, tensor_of=_cpu_tensor_of({}), log=said.append, demand=False)
    assert any(s.startswith(VM.MARK + " ON") and "replacement page 0xFF" in s and "ONE reservation" in s for s in said), said


# ---------------------------------------------------------------------------------------------------------------------------------------------
# field_rows / vmm_geometry of every form
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _bare(cls, **attrs):
    o = object.__new__(cls)
    for k, v in attrs.items():
        setattr(o, k, v)
    return o


def test_nvfp4_fast_field_rows_and_geometry():
    vf = _fields({f: 3 * G for f in ("w13", "w2", "c13", "c2")})
    x = _bare(X.V100Experts, vmm=vf, vmm_why="registered", layers=[0, 1], off={0: 0, 1: 40}, cap={0: 10, 1: 12})
    rows = x.field_rows(1)
    assert rows == {f: (vf.va(f, 40 * x.PER_SUB[f]), 4 * x.PER_SUB[f], 12) for f in ("w13", "w2", "c13", "c2")}
    geo = x.vmm_geometry()
    assert geo["backend"] == "release" and geo["nsh"] == 4 and geo["granule"] == G and geo["chunk"] == G and geo["v"] == 2
    assert geo["fields"]["w13"] == {"per_sub": 409600, "vmm": 1} and geo["fields"]["g13"] == {"per_sub": 8, "vmm": 0} and geo["fields"]["g2"] == {"per_sub": 4, "vmm": 0}
    assert geo["layers"] == [[0, 0, 10], [1, 40, 12]] and geo["expert_bytes"] == 2764848


def test_nvfp4_fast_without_vmm_says_none_and_lends_nothing():
    x = _bare(X.V100Experts, vmm=None, vmm_why="CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 0 on device 0", layers=[0], off={0: 0}, cap={0: 4})
    assert x.field_rows(0) is None
    g = x.vmm_geometry()
    assert g["backend"] == "none" and "= 0 on device 0" in g["why"]


def test_nvfp4_grouped_geometry_is_one_slot_per_expert():
    vf = _fields({f: 3 * G for f in ("w13", "w2", "c13", "c2")})
    t = lambda *s, dt=torch.int32: torch.zeros(*s, dtype=dt)       # noqa: E731
    x = _bare(X.V100ExpertsGrouped, vmm=vf, vmm_why="registered", layers=[0, 1], off={0: 0, 1: 5}, cap={0: 5, 1: 7},
              w13=t(12, 4, 8), w2=t(12, 4, 2), c13=t(12, 10, dt=torch.uint8), c2=t(12, 6, dt=torch.uint8), g13=t(12, 2, dt=torch.float32), g2=t(12, 1, dt=torch.float32))
    per = x._per_slot()
    assert per == {"w13": 128, "w2": 32, "c13": 10, "c2": 6, "g13": 8, "g2": 4}
    assert x.field_rows(1) == {f: (vf.va(f, 5 * per[f]), per[f], 7) for f in ("w13", "w2", "c13", "c2")}
    geo = x.vmm_geometry()
    assert geo["nsh"] == 1 and geo["layers"] == [[0, 0, 5], [1, 5, 7]] and geo["expert_bytes"] == sum(per.values())


def test_tm_and_int4_geometry_follow_their_per_layer_tensors():
    bufs = {}
    vf, tens, why = VM.alloc_layer_fields(torch.device("cpu"), {"w13": ((16,), torch.uint8, 0), "s13": ((32,), torch.uint8, 0)}, {0: 2, 1: 3}, [0, 1], log=lambda s: None,
                                          kv=FakeKv, tensor_of=_cpu_tensor_of(bufs))
    xt = _bare(XT.V100ExpertsTm, vmm=vf, vmm_why=why, layers=[0, 1], cap={0: 2, 1: 3}, w13=tens["w13"], s13=tens["s13"], w2={}, s2={})
    xt._vmm_tensors = lambda: {"w13": tens["w13"], "s13": tens["s13"]}
    assert xt.field_rows(1)["w13"] == (tens["w13"][1].data_ptr(), 16, 3)
    assert xt.vmm_geometry()["layers"] == [[0, 0, 2], [1, 2, 3]]
    xi = _bare(XI.V100ExpertsInt4, vmm=None, vmm_why="cpu device", layers=[0], cap={0: 1})
    assert xi.field_rows(0) is None and xi.vmm_geometry()["backend"] == "none"


def test_gguf_is_named_none_with_the_guard_tail_reason():
    x = _bare(XG.V100ExpertsGguf)
    assert x.field_rows(0) is None and x.vmm is None
    g = x.vmm_geometry()
    assert g["backend"] == "none" and "guard tail" in g["why"] and g["v"] == 2


def test_the_big_field_allocations_of_the_forms_go_through_the_vmm_helpers():
    """The constructors cannot run on a CPU; pin the wiring in the source: the NVFP4 forms call ``alloc_arena_fields``, tm / int4 ``alloc_layer_fields``, and every one keeps
    the plain allocation as the named fallback (``vmm_why``). Mutant: a constructor that goes back to ``torch.zeros`` only turns this red."""
    for path, call in ((MOE / "formhp_v100_experts.py", "alloc_arena_fields"), (MOE / "formhp_v100_experts_tm.py", "alloc_layer_fields"),
                       (MOE / "formhp_v100_experts_int4.py", "alloc_layer_fields")):
        src = path.read_text()
        assert call in src and "self.vmm_why" in src and "self.vmm," in src, path.name
    assert (MOE / "formhp_v100_experts.py").read_text().count("alloc_arena_fields(") == 2          # the fast form and the grouped form
