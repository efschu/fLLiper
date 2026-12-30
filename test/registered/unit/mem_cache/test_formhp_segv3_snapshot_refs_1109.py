"""formhp-segv3-1109: torch._C._cuda_memorySnapshot takes one reference from each pool-id element (pytorch#198372).

Danger direction: from the 257th MemPool on, ``MemPool.snapshot()`` frees its id int one DECREF
early; the id tuple's DECREF then writes the freed pymalloc block (free-list link NULL -> -1) and the next 32-byte allocation burst
(``memory_stats()``) dies with SIGSEGV. Hermetic part: a fake binding that takes the reference exactly like torch 2.11
(``Module.cpp`` THPObjectPtr over PyTuple_GetItem). Real part: the installed torch in a child process (CPU only, no GPU), including
the crash itself without the wrapper and its absence with it."""

import ctypes
import os
import subprocess
import sys
import textwrap
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.utils import torch_snapshot_refs as tsr

_decref = ctypes.pythonapi.Py_DecRef
_decref.argtypes = [ctypes.py_object]
_decref.restype = None


def _fake_torch(steals, steals3=None):
    """A torch stand-in whose ``_C._cuda_memorySnapshot`` drops ``steals`` references from every element of a 2-tuple and
    ``steals3`` (default: the same) from every element of a 3-tuple."""
    calls = []
    by_len = {2: steals, 3: steals if steals3 is None else steals3}

    def _cuda_memorySnapshot(arg):  # noqa: N802
        calls.append(type(arg).__name__)  # never the argument itself: it would hold the ids
        if type(arg) is tuple and len(arg) in (2, 3):
            for el in arg:
                for _ in range(by_len[len(arg)]):
                    _decref(el)
        return {"segments": [], "device_traces": []}

    t = types.SimpleNamespace(_C=types.SimpleNamespace(_cuda_memorySnapshot=_cuda_memorySnapshot), __version__="fake",
                              version=types.SimpleNamespace(git_version="0" * 9))
    return t, calls


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(tsr.ENV, raising=False)
    tsr._reset_for_tests()
    yield
    tsr._reset_for_tests()


def _snapshot(torch, pool_id, include_traces=False):
    # torch/cuda/memory.py:625 (2.11): a NEW tuple around the pool id's elements
    return torch._C._cuda_memorySnapshot((pool_id[0], pool_id[1], include_traces))


def test_probe_measures_the_taken_reference():
    buggy, _ = _fake_torch(1)
    assert tsr._probe(buggy._C._cuda_memorySnapshot) == 1
    fixed, _ = _fake_torch(0)
    assert tsr._probe(fixed._C._cuda_memorySnapshot) == 0
    half, _ = _fake_torch(1, 0)
    assert tsr._probe(half._C._cuda_memorySnapshot, 2) == 1 and tsr._probe(half._C._cuda_memorySnapshot, 3) == 0


def test_each_tuple_form_gets_exactly_what_it_loses():
    torch, _ = _fake_torch(1, 0)  # a torch fixed in one form only
    assert tsr.install(torch) and tsr.STATE["steals_by_len"] == {2: 1, 3: 0}
    uid = int("304")
    before = sys.getrefcount(uid)
    for _ in range(200):
        torch._C._cuda_memorySnapshot((0, uid))
        torch._C._cuda_memorySnapshot((0, uid, False))
    assert sys.getrefcount(uid) == before


def test_wrapper_keeps_heap_int_pool_ids_alive(caplog):
    torch, calls = _fake_torch(1)
    assert tsr.install(torch)
    assert tsr.STATE["steals"] == 1
    uid = int("300")  # a heap int (> 256) like the 257th pool's id
    pool_id = (0, uid)
    before = sys.getrefcount(uid)
    caplog.set_level("INFO", logger=tsr.__name__)
    for _ in range(1000):
        _snapshot(torch, pool_id)
        torch._C._cuda_memorySnapshot(pool_id)  # the 2-tuple form
    assert sys.getrefcount(uid) == before
    assert len(calls) == 2002  # two probes (2- and 3-tuple) + 2000
    assert tsr.STATE["kept"] == 2000
    assert any("FORMHP-SNAPSHOT-REFS EFFECT" in r.getMessage() for r in caplog.records)
    assert not any("DEFECT" in r.getMessage() for r in caplog.records)


def test_without_the_wrapper_the_binding_drains_the_id():
    """The control (danger direction): the raw binding takes one reference per call. Extra references guard the int, and are
    given back afterwards, so the test process is never corrupted."""
    torch, _ = _fake_torch(1)
    uid = int("301")
    guard = [uid] * 10
    before = sys.getrefcount(uid)
    for _ in range(3):
        _snapshot(torch, (0, uid))
    assert sys.getrefcount(uid) == before - 3
    for _ in range(3):
        ctypes.pythonapi.Py_IncRef(ctypes.py_object(uid))
    assert sys.getrefcount(uid) == before
    del guard


def test_fixed_torch_passes_through_without_leak():
    torch, _ = _fake_torch(0)
    assert tsr.install(torch)
    assert tsr.STATE["steals"] == 0
    uid = int("302")
    before = sys.getrefcount(uid)
    for _ in range(100):
        _snapshot(torch, (0, uid))
    assert sys.getrefcount(uid) == before


@pytest.mark.parametrize("arg", [None, (0,), (0, 1, 2, 3), [0, 1]])
def test_shapes_the_binding_does_not_parse_get_nothing(arg):
    torch, _ = _fake_torch(1)
    assert tsr.install(torch)
    probe = int("303")
    if isinstance(arg, (tuple, list)):
        arg = type(arg)(probe if i == 0 else v for i, v in enumerate(arg))
    before = sys.getrefcount(probe)
    torch._C._cuda_memorySnapshot(arg)
    assert sys.getrefcount(probe) == before  # the fake takes nothing from these shapes, the wrapper gives nothing


def test_install_is_idempotent_and_switchable(monkeypatch):
    torch, calls = _fake_torch(1)
    assert tsr.install(torch)
    w = torch._C._cuda_memorySnapshot
    assert getattr(w, "_formhp_snapshot_refs", False)
    assert tsr.install(torch) and torch._C._cuda_memorySnapshot is w
    tsr._reset_for_tests(torch)
    assert not getattr(torch._C._cuda_memorySnapshot, "_formhp_snapshot_refs", False)
    monkeypatch.setenv(tsr.ENV, "0")
    assert not tsr.install(torch)
    assert not getattr(torch._C._cuda_memorySnapshot, "_formhp_snapshot_refs", False)


def test_install_points_are_wired():
    """ModelRunner.__init__ and formhp_pfpool._pool_snapshot install the wrapper (source check: both import torch-heavy code)."""
    here = os.path.dirname(tsr.__file__)
    srt = os.path.dirname(here)
    with open(os.path.join(srt, "model_executor", "model_runner.py")) as f:
        mr = f.read()
    init = mr[mr.index("class ModelRunner("):]
    init = init[init.index("def __init__"):]
    body = init[:init.index("self.is_dual_group_lane = is_dual_group_lane")]
    assert "_snap_refs.install(torch)" in body
    with open(os.path.join(srt, "formhp_pfpool.py")) as f:
        pf = f.read()
    fn = pf[pf.index("def _pool_snapshot("):]
    fn = fn[:fn.index("\ndef ")]
    assert "_snap_refs.install()" in fn


# --- the installed torch, in a child process (CPU only: CUDA_VISIBLE_DEVICES="") ---------------------------------------

_CHILD = textwrap.dedent("""
    import collections, os, sys
    import torch
    if not hasattr(torch._C, "_cuda_memorySnapshot"):
        print("NOCUDA"); sys.exit(0)
    if sys.argv[1] == "shim":
        from flliper.srt.utils import torch_snapshot_refs as t
        assert t.install(torch)
        print("STEALS", t.STATE["steals"], flush=True)
    elif sys.argv[1] == "probe":
        from flliper.srt.utils import torch_snapshot_refs as t
        print("STEALS", t._probe(torch._C._cuda_memorySnapshot), flush=True); sys.exit(0)

    class Pool:  # torch.cuda.MemPool: ``id`` builds a fresh (0, uid) tuple on every read
        def __init__(self, uid): self._uid = uid
        @property
        def id(self): return (0, int(str(self._uid)))

    def memory_snapshot(mempool_id, include_traces=True):  # torch/cuda/memory.py:625
        return torch._C._cuda_memorySnapshot((mempool_id[0], mempool_id[1], include_traces))["segments"]

    keep = []
    for i in range(int(sys.argv[2])):
        memory_snapshot(Pool(int(sys.argv[3]) + i % int(sys.argv[4])).id, False)
        keep.append(collections.OrderedDict(("k%d" % j, 10**6 + j) for j in range(270)))  # memory_stats()-like burst
        if len(keep) > 4:
            keep.pop(0)
    print("SURVIVED", flush=True)
""")


def _child(mode: str, n: int = 200000, uid0: int = 257, span: int = 4000):
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(tsr.__file__)))))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONFAULTHANDLER="")
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, "-c", _CHILD, mode, str(n), str(uid0), str(span)], capture_output=True, text=True, env=env,
                          timeout=600)


def _real_steals() -> int:
    pytest.importorskip("torch")
    r = _child("probe")
    if "NOCUDA" in r.stdout:
        pytest.skip("torch without CUDA bindings")
    assert r.returncode == 0, r.stderr[-2000:]
    return int(r.stdout.split("STEALS", 1)[1].split()[0])


def test_real_torch_with_wrapper_survives_pool_ids_past_256():
    steals = _real_steals()
    r = _child("shim")
    assert r.returncode == 0, (r.returncode, r.stderr[-2000:])
    assert "SURVIVED" in r.stdout and ("STEALS %d" % steals) in r.stdout


def test_real_torch_raw_binding_crashes_past_256_but_not_below():
    """The cause, reproduced with the installed binary: heap-int pool ids + the raw binding = SIGSEGV; ids <= 256 (immortal
    small ints, the first 256 pools of a boot) never do."""
    if _real_steals() == 0:
        pytest.skip("this torch keeps the references (fixed upstream, pytorch#199044)")
    low = _child("raw", uid0=1, n=50000, span=256)  # ids 1..256
    assert low.returncode == 0 and "SURVIVED" in low.stdout, (low.returncode, low.stderr[-2000:])
    crashed = _child("raw")
    assert crashed.returncode != 0 and "SURVIVED" not in crashed.stdout
