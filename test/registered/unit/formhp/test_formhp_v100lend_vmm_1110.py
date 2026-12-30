# SPDX-License-Identifier: Apache-2.0
"""v100lend-peer-1110 (contract P1): ``kv_vmm_backing.KvVmmArena`` as the V100 expert arena's carrier.

Step 2: ``with_pool=False`` (a bare reservation: no ``load_inline`` stub, no MemPool), ``sink=True`` (a 0xFF replacement page: ``decommit_span`` maps it over every
VA chunk it un-maps, ``commit_span`` un-maps it again), package-relative imports (the V100 loads the file by path under ``python -I``).

The fake driver below keeps the REAL invariants the device enforces: a VA chunk is mapped at most once, an un-map names a mapped chunk, a handle must live to be
mapped, physical bytes = created and not yet released. The tests assert the contract's danger directions: no VA is ever left un-mapped (Streuzugriff), the
address range never changes (Adressaenderung unter Graph), the handles come back (Leck nach Episode), a failed cover maps the real memory back.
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
from unittest import mock

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import flliper.srt.mem_cache.kv_vmm_backing as backing  # noqa: E402

from v100lend_fakes import G, MIB, BAD, OOM, SUCCESS, FakeDriver, _fake_torch  # noqa: E402


@pytest.fixture
def env():
    drv = FakeDriver()
    with mock.patch.multiple(backing, _driver=lambda: drv, torch=_fake_torch()):
        yield drv


def _arena(drv, reserve=64 * G, sink=True):
    a = backing.KvVmmArena(0, reserve_bytes=reserve, commit_chunk_bytes=G, retain_handles=False, with_pool=False, sink=sink)
    return a


def _all_covered(drv, arena, off, n_granules):
    """Every granule of [off, off + n) is mapped (real memory or the replacement page): nothing is ever left un-mapped."""
    return [drv.mapped(arena.base + off + i * G) is not None for i in range(n_granules)]


def test_a_bare_reservation_builds_no_stub_and_no_pool(env):
    with mock.patch.object(backing.KvVmmArena, "_build_stub", side_effect=AssertionError("load_inline stub built")):
        a = _arena(env, sink=False)
    assert a.pool is None and a._lib is None and a.cursor_bytes == 0
    assert a.base in env.reserved and env.maps == {} and env.handles == {}


def test_the_replacement_page_is_one_handle_filled_with_0xFF(env):
    a = _arena(env)
    assert len(env.handles) == 1 and len(env.maps) == 1
    (va, v, n), = env.memset
    assert v == 0xFF and n == G and env.mapped(va) == a._sink_handle
    assert a.sunk_bytes == 0
    assert a._sink_home == va


def test_decommit_span_covers_every_chunk_with_the_page_and_keeps_the_address(env):
    a = _arena(env)
    a.commit_range(0, 16 * G)
    base0, h0, p0 = a.base, len(env.handles), env.physical()
    assert h0 == 1 + 16 and p0 == 17 * G
    rel = a.decommit_span(0, 10 * G, 16 * G)
    assert rel == 6 * G and a.sunk_bytes == 6 * G
    assert env.physical() == 11 * G and len(env.handles) == 1 + 10
    assert a.base == base0 and list(env.reserved) == [base0, a._sink_home]
    assert all(_all_covered(env, a, 0, 16)), "an un-mapped VA chunk would be a fault for a stray read"
    for i in range(10, 16):
        assert env.mapped(a.base + i * G) == a._sink_handle
    for i in range(10):
        assert env.mapped(a.base + i * G) not in (None, a._sink_handle)


def test_the_span_rounds_INWARD_a_chunk_that_still_holds_rows_is_never_unmapped(env):
    a = _arena(env)
    a.commit_range(0, 8 * G)
    got = a.decommit_span(0, 3 * G + 5, 7 * G - 5)             # [3G+5, 7G-5): whole chunks inside are 4, 5 and 6? -> 4G..6G only (chunk 3 and 6 are partial)
    assert got == 2 * G and a.sunk_bytes == 2 * G
    assert env.mapped(a.base + 3 * G) != a._sink_handle and env.mapped(a.base + 6 * G) != a._sink_handle
    assert env.mapped(a.base + 4 * G) == a._sink_handle and env.mapped(a.base + 5 * G) == a._sink_handle


def test_return_maps_real_memory_back_at_the_SAME_address_and_the_handles_come_back(env):
    a = _arena(env)
    a.commit_range(0, 12 * G)
    h0, p0 = len(env.handles), env.physical()
    a.decommit_span(0, 4 * G, 12 * G)
    got = a.commit_span(0, 4 * G, 12 * G)
    assert got == 8 * G and a.sunk_bytes == 0
    assert len(env.handles) == h0 and env.physical() == p0
    assert all(env.mapped(a.base + i * G) not in (None, a._sink_handle) for i in range(12))
    assert a.committed_bytes(0) == 12 * G and a.backed_bytes == 12 * G


def test_twenty_episodes_leave_no_handle_no_mapping_and_no_drift(env):
    """Leak after an episode: the handle count, the physical bytes and the mapping count are the boot values after every round trip."""
    a = _arena(env)
    a.commit_range(0, 20 * G)
    a.commit_range(20 * G, 8 * G)
    h0, p0, m0 = len(env.handles), env.physical(), len(env.maps)
    for k in range(20):
        a.decommit_span(0, (4 + k % 5) * G, 20 * G)
        a.decommit_span(20 * G, 2 * G, 8 * G)
        a.commit_span(20 * G, 2 * G, 8 * G)
        a.commit_span(0, (4 + k % 5) * G, 20 * G)
    assert (len(env.handles), env.physical(), len(env.maps)) == (h0, p0, m0)
    assert a.sunk_bytes == 0 and a._leaked_handles == 0 and a.backed_bytes == 28 * G


def test_reserve_is_called_once_and_never_freed_while_the_arena_lives(env):
    """Adressaenderung unter Graph: the only AddressReserve calls are the boot's (the range and the page's home); AddressFree never runs during an episode."""
    a = _arena(env)
    a.commit_range(0, 10 * G)
    n_reserved = len(env.reserved)
    for _ in range(5):
        a.decommit_span(0, 4 * G, 10 * G)
        a.commit_span(0, 4 * G, 10 * G)
    assert len(env.reserved) == n_reserved == 2 and a.base in env.reserved


def test_a_failed_cover_maps_the_real_handle_back_and_raises(env, monkeypatch):
    """Page by page; a run the driver refuses goes page by page and ends no give-back (test_formhp_vmm_back_runs_1229)."""
    monkeypatch.setenv(backing.BACK_RUNS_ENV, "0")
    a = _arena(env)
    a.commit_range(0, 6 * G)
    env.fail_on("cuMemMap", 3)           # the third sink map of the span fails
    with pytest.raises(RuntimeError, match="cuMemMap"):
        a.decommit_span(0, 2 * G, 6 * G)
    assert all(_all_covered(env, a, 0, 6)), "nothing may stay un-mapped after a failed decommit"
    # the two chunks that were covered before the failure are released; the failing one went back to its own handle, the rest were not touched
    assert a.sunk_bytes == 2 * G and a.backed_bytes == 4 * G
    assert sum(1 for r, z, h in a._extents_by_offset[0]) == 4
    # the retry of the same span completes
    assert a.decommit_span(0, 2 * G, 6 * G) == 2 * G and a.sunk_bytes == 4 * G


def test_a_refused_re_commit_keeps_the_page_on_the_chunk_and_names_the_oom(env):
    a = _arena(env)
    a.commit_range(0, 6 * G)
    a.decommit_span(0, 2 * G, 6 * G)
    env.oom_after_creates = env.creates       # the next cuMemCreate is refused (physical memory taken by the decode side meanwhile)
    with pytest.raises(RuntimeError, match="OUT_OF_MEMORY|cuMemCreate"):
        a.commit_span(0, 2 * G, 6 * G)
    assert all(_all_covered(env, a, 0, 6)) and a.sunk_bytes == 4 * G
    env.oom_after_creates = None
    assert a.commit_span(0, 2 * G, 6 * G) == 4 * G and a.sunk_bytes == 0


def test_a_failed_real_map_puts_the_page_back(env):
    a = _arena(env)
    a.commit_range(0, 6 * G)
    a.decommit_span(0, 2 * G, 6 * G)
    n0 = len(env.handles)
    env.fail_on("cuMemMap", 1)
    with pytest.raises(RuntimeError, match="cuMemMap"):
        a.commit_span(0, 2 * G, 6 * G)
    assert all(_all_covered(env, a, 0, 6)), "the chunk whose real map failed must be covered by the page again"
    assert len(env.handles) == n0                    # the handle of the failed map was released again


def test_close_unmaps_everything_and_releases_every_handle_and_the_page(env):
    a = _arena(env)
    a.commit_range(0, 8 * G)
    a.decommit_span(0, 4 * G, 8 * G)
    a.close()
    assert env.maps == {} and env.handles == {} and env.reserved == {}


def test_a_kv_arena_without_the_flags_behaves_as_before(env):
    """The KV callers pass neither flag: no page, the legacy per-extent unmap + release (no extra handle, no extra map)."""
    calls = []

    def stub(self):
        calls.append(1)
        self._fn_set_base = self._fn_set_reserved = self._fn_set_align = mock.MagicMock()
        self._so_path = "/x.so"
        return mock.MagicMock()

    with mock.patch.object(backing.KvVmmArena, "_build_stub", stub), \
            mock.patch.object(backing, "CUDAPluggableAllocator", mock.MagicMock()), \
            mock.patch.object(backing.torch.cuda, "MemPool", mock.MagicMock(), create=True):
        a = backing.KvVmmArena(0, reserve_bytes=32 * G, commit_chunk_bytes=G)
    assert len(calls) == 1 and a._sink_handle is None and not env.handles and not env.maps
    a.commit_range(0, 6 * G)
    assert a.decommit_span(0, 2 * G, 6 * G) == 4 * G
    assert len(env.handles) == 2 and len(env.maps) == 2 and a.sunk_bytes == 0 and env.invalid_unmaps == 0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the file loads by path (the V100 peer, python -I, no flliper)
# ---------------------------------------------------------------------------------------------------------------------------------------------
KV = pathlib.Path(backing.__file__)


def _flliper_import_lines(src):
    bad = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "flliper":
            bad.append(node.lineno)
        elif isinstance(node, ast.Import) and any(a.name.split(".")[0] == "flliper" for a in node.names):
            bad.append(node.lineno)
    return bad


def test_kv_vmm_backing_imports_no_flliper_anywhere():
    assert _flliper_import_lines(KV.read_text()) == []


def test_the_ast_check_sees_the_old_absolute_imports():
    assert _flliper_import_lines("if TYPE_CHECKING:\n    from flliper.srt.mem_cache.memory_pool import X\n") == [2]
    assert _flliper_import_lines("def f():\n    from flliper.jit_kernel.baton_health import g\n") == [2]


_BY_PATH = r"""
import importlib.abc, importlib.util, json, logging, sys

class Refuse(importlib.abc.MetaPathFinder):
    asked = []
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "flliper":
            Refuse.asked.append(name)
            raise ModuleNotFoundError("refused: " + name)
        return None
sys.meta_path.insert(0, Refuse())
spec = importlib.util.spec_from_file_location("kv_vmm_backing_v100", sys.argv[1])
m = importlib.util.module_from_spec(spec)
sys.modules["kv_vmm_backing_v100"] = m
spec.loader.exec_module(m)
msgs = []
class H(logging.Handler):
    def emit(self, r): msgs.append(r.getMessage())
m.logger.addHandler(H()); m.logger.setLevel(logging.INFO)
a = m._corridor_law_floor_bytes()
b = m._corridor_law_floor_bytes()
print("RESULT " + json.dumps({"floor": [a, b], "said": sum("corridor preemption OFF" in x for x in msgs), "asked": Refuse.asked,
                              "named": sorted(k for k in sys.modules if k.split(".")[0] == "flliper")}))
"""


def test_path_loaded_kv_vmm_backing_has_no_corridor_floor_says_so_once_and_asks_for_no_flliper():
    r = subprocess.run([sys.executable, "-I", "-c", _BY_PATH, str(KV)], capture_output=True, text=True, timeout=300)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    assert line, (r.stdout[-1500:], r.stderr[-2500:])
    res = json.loads(line[-1][7:])
    assert res["floor"] == [0, 0] and res["said"] == 1, res
    assert res["asked"] == [] and res["named"] == [], res
