"""formhp-segv2-1108: the arena / L3-index mapping is held while native code may use its address.

Danger direction: ``addressof(c_char.from_buffer(mm))`` with a TEMPORARY export lets
``mm.close()`` / GC unmap the pages while arena.c / l3idx still write (-1 gens, 0xFF TOMB) through the integer address --
after an unmap the range can be re-mmapped as a pymalloc arena. Hermetic: tmp files, arena.c built by gcc, no CUDA."""

import ast
import gc
import logging
import mmap
import os
import shutil

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.mem_cache.storage.file import native_addr as na
from flliper.srt.mem_cache.storage.file.hicache_arena import ArenaView, ShmArena
from flliper.srt.mem_cache.storage.file.l3_index import L3Index

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")

SRC = os.path.join(os.path.dirname(na.__file__))


def _mapped(path: str) -> bool:
    real = os.path.realpath(path)
    with open("/proc/self/maps") as f:
        return any(line.rstrip().endswith(real) for line in f)


@pytest.fixture
def arena(tmp_path, monkeypatch):
    monkeypatch.delenv(na.ENV_HOLD, raising=False)
    a = ShmArena(str(tmp_path / "arena.bin"), 4096, 8)
    yield a


def test_shm_arena_mapping_cannot_be_unmapped_under_the_address(arena):
    # the held export: mmap.close() must refuse while the native address exists (the danger: it succeeded silently)
    with pytest.raises(BufferError):
        arena._mm.close()
    assert not arena._mm.closed
    assert arena._addr.anchor is not None
    assert arena._base.value == arena._addr.addr


def test_close_signs_off_and_names_a_later_native_call(arena, caplog):
    path = arena.path
    arena.stats()  # native call works before close
    caplog.set_level(logging.ERROR, logger=na.__name__)
    refused0 = na.stats()[3]
    arena.close()
    assert na.is_closed(arena)
    with pytest.raises(na.NativeAddrReleased):
        arena.stats()
    with pytest.raises(na.NativeAddrReleased):
        arena.stats()
    defects = [r for r in caplog.records if "DEFECT" in r.getMessage() and "arena_stats" in r.getMessage()]
    assert len(defects) == 1, "named once per owner+call"
    assert na.stats()[3] == refused0 + 2
    # the mapping is still valid memory (released with the object, never under a running call)
    assert _mapped(path)
    assert not arena._mm.closed
    arena.close()  # idempotent


def test_mapping_released_with_the_owner(tmp_path, monkeypatch):
    monkeypatch.delenv(na.ENV_HOLD, raising=False)
    # the ref census thread holds its arena until its next tick sees the sign-off -- off here, so only the owner counts
    monkeypatch.setenv("FLLIPER_HICACHE_ARENA_REF_CENSUS_S", "0")
    p = str(tmp_path / "arena2.bin")
    a = ShmArena(p, 4096, 8)
    a.close()
    assert _mapped(p)
    del a
    gc.collect()
    assert not _mapped(p), "the owner's death unmaps (no leak of the mapping)"


def test_l3_index_held_and_signed_off(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv(na.ENV_HOLD, raising=False)
    ix = L3Index(str(tmp_path / "l3idx.bin"), 1024)
    with pytest.raises(BufferError):
        ix._mm.close()
    assert ix.add(["s1", "s2"]) >= 0
    caplog.set_level(logging.ERROR, logger=na.__name__)
    ix.close()
    with pytest.raises(na.NativeAddrReleased):
        ix.remove(["s1"])
    assert any("DEFECT" in r.getMessage() and "L3Index" in r.getMessage() for r in caplog.records)


def test_arena_view_held_and_signed_off(arena):
    v = ArenaView(arena.path)
    with pytest.raises(BufferError):
        v._mm.close()
    assert v.find_states(["x"]) == [0]
    v.close()
    with pytest.raises(na.NativeAddrReleased):
        v.find_states(["x"])


def test_census_sees_a_signed_off_arena_as_closed(arena):
    assert not na.is_closed(arena)
    arena.close()
    assert na.is_closed(arena)


def test_switch_zero_is_the_old_temporary_export(tmp_path, monkeypatch):
    monkeypatch.setenv(na.ENV_HOLD, "0")
    a = ShmArena(str(tmp_path / "arena3.bin"), 4096, 8)
    assert a._addr.anchor is None
    a._mm.close()  # the old path: nothing holds the mapping
    assert a._mm.closed


def test_no_temporary_export_left_in_the_native_owners():
    # AST: no addressof(<...>.from_buffer(...)) whose export is not kept, in the modules that hand mappings to arena.c
    for name in ("hicache_arena.py", "l3_index.py"):
        tree = ast.parse(open(os.path.join(SRC, name)).read())
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "addressof" and node.args
                    and isinstance(node.args[0], ast.Call) and getattr(node.args[0].func, "attr", "") == "from_buffer"):
                pytest.fail(f"{name}:{node.lineno}: temporary from_buffer export handed to native code")


def test_no_per_call_cost_on_the_native_path(arena):
    # the guard is a one-time swap at close(): before it, _lib IS the ctypes library (no wrapper per call)
    import ctypes

    assert isinstance(arena._lib, ctypes.CDLL)
    assert type(arena).stats is ShmArena.stats
