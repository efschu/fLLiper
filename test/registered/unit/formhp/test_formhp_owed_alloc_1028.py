# SPDX-License-Identifier: Apache-2.0
"""formhp-hostfill-1028 FORMHP-OWED-ALLOC: the first chunk-room lend arms the allocation history, the first owed rest >= 512 MiB
names the live allocation sites (by first flliper frame) and dumps the snapshot, then the recording stops (one shot).

Finding: formb147 d6d229eaa PDFLIP-VRAM-PEAK rank=0 allocated 35522 -> 37213 MiB across the lends, card free
unchanged ~1.2 GB, the room owed 2366 MiB (median) for good; formb129 in the night +430 MiB, owed 190. See formhp_owed_alloc.

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_kv_elastic as KE
from flliper.srt import formhp_owed_alloc as OA
from flliper.test.ci.ci_register import register_cpu_ci

try:  # imported before torch is stubbed (handback_keep_parts reads SWAP_DECODE_RESERVE_MIB from it)
    from flliper.srt.layers.moe import formhp_swap_cascade as _SC  # noqa: F401
except Exception:  # noqa: BLE001
    _SC = None

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20
ROW = int(2.64 * MIB)
STREAM = 7


def _frames(fn, line, name):
    return [{"filename": "/usr/lib/python3/torch/nn/functional.py", "line": 1, "name": "linear"},
            {"filename": f"/sgl-workspace/flliper/python/flliper/srt/{fn}", "line": line, "name": name}]


def _snap():
    return {"segments": [
        {"device": 0, "segment_pool_id": (0, 0), "stream": STREAM, "blocks": [
            {"state": "active_allocated", "size": 900 * MIB, "frames": _frames("layers/moe/door.py", 41, "grow_buf")},
            {"state": "active_allocated", "size": 300 * MIB, "frames": _frames("layers/moe/door.py", 41, "grow_buf")},
            {"state": "active_allocated", "size": 200 * MIB, "frames": _frames("mem/anchor.py", 7, "keep")},
            {"state": "inactive", "size": 600 * MIB, "frames": []}]},
        # captured graph pool: not what grows
        {"device": 0, "segment_pool_id": (1, 3), "stream": STREAM, "blocks": [
            {"state": "active_allocated", "size": 2000 * MIB, "frames": _frames("graph.py", 1, "capture")}]},
    ]}


class _Mem:
    def __init__(self):
        self.calls = []

    def _record_memory_history(self, enabled="all", **kw):
        self.calls.append(("history", enabled))

    def _snapshot(self):
        self.calls.append(("snapshot",))
        return _snap()

    def _dump_snapshot(self, path):
        self.calls.append(("dump", path))


def _stub_torch(monkeypatch, mem, **cuda_kw):
    cuda = types.SimpleNamespace(memory=mem, **cuda_kw)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))


def test_summary_names_the_live_sites_by_flliper_frame_without_graph_pools():
    sites = OA.summarize(_snap())
    assert sites[0] == ("flliper/srt/layers/moe/door.py:41 grow_buf", 1200 * MIB, 2)
    assert sites[1] == ("flliper/srt/mem/anchor.py:7 keep", 200 * MIB, 1)
    assert len(sites) == 2  # the inactive block and the graph pool are not counted


def test_one_shot_arm_at_lend_dump_at_owed(monkeypatch, tmp_path):
    OA.reset_for_tests()
    monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(tmp_path))
    mem = _Mem()
    _stub_torch(monkeypatch, mem)
    assert OA.on_lend(now=100.0) is True
    assert OA.on_lend(now=101.0) is False  # armed once
    assert OA.on_owed(300 * MIB, now=110.0) is None  # below 512 MiB: nothing to explain yet
    sites = OA.on_owed(2366 * MIB, now=120.0)
    assert sites and sites[0][0].endswith("door.py:41 grow_buf")
    dumps = [c for c in mem.calls if c[0] == "dump"]
    assert len(dumps) == 1 and dumps[0][1].startswith(str(tmp_path))
    assert ("history", None) in mem.calls  # the recording stopped
    assert OA.on_lend(now=200.0) is False and OA.on_owed(3000 * MIB, now=201.0) is None  # one shot per process


def test_no_owed_rest_stops_the_recording_after_the_window(monkeypatch):
    OA.reset_for_tests()
    mem = _Mem()
    _stub_torch(monkeypatch, mem)
    OA.on_lend(now=0.0)
    assert OA.on_owed(0, now=OA.WINDOW_S + 1.0) is None
    assert ("history", None) in mem.calls and not [c for c in mem.calls if c[0] == "dump"]


def test_switch_off_never_arms(monkeypatch):
    OA.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_OWED_ALLOC", "0")
    monkeypatch.setattr(OA, "_on", lambda: False)
    mem = _Mem()
    _stub_torch(monkeypatch, mem)
    assert OA.on_lend(now=0.0) is False and mem.calls == []


def test_a_failing_history_never_raises(monkeypatch):
    OA.reset_for_tests()

    class _Bad(_Mem):
        def _record_memory_history(self, *a, **kw):
            raise RuntimeError("no history in this build")

    _stub_torch(monkeypatch, _Bad())
    assert OA.on_lend(now=0.0) is False
    assert OA.on_owed(4000 * MIB, now=1.0) is None


class _Ex:
    def __init__(self, transient):
        self.transient = transient
        self.k = 62
        self.room_owed = False

    def give_back_fit(self, want, budget):
        pay = max(0, int(budget)) // ROW * ROW
        return max(int(want), int(self.transient) - pay)

    def set_transient(self, n):
        self.transient = int(n)


def test_repro_formb147_owed_give_back_reaches_the_instrument(monkeypatch, tmp_path):
    """The chunk room's give-back with the formb147 numbers (held 2440, card free 1294, keep 1296) stays owed and hands the
    rest to FORMHP-OWED-ALLOC (armed by the lend before it)."""
    OA.reset_for_tests()
    monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(tmp_path))
    mem = _Mem()
    ex = _Ex(2440 * MIB)
    cuda = dict(is_available=lambda: True, mem_get_info=lambda: (1294 * MIB, 32111 * MIB), synchronize=lambda: None,
                empty_cache=lambda: None, memory_snapshot=lambda: [], current_device=lambda: 0,
                current_stream=lambda: types.SimpleNamespace(cuda_stream=STREAM))
    _stub_torch(monkeypatch, mem, **cuda)
    monkeypatch.setattr(KE, "installed", lambda: ex)
    monkeypatch.setattr(CF, "_host_general_cache", lambda: 1066 * MIB)
    monkeypatch.setattr(CF, "decode_verify_bytes", lambda: 136 * MIB)
    monkeypatch.setattr(CF, "handback_stage_bytes", lambda: 256 * MIB)
    monkeypatch.setattr(CF, "user_reserve_bytes", lambda: 0)
    monkeypatch.setattr(CF, "room_linger_s", lambda: 0.0)
    OA.on_lend()
    f = CF.ChunkFit(16384, 64)
    f._avail = 2000 * MIB
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.room_owed and ex.transient >= 2000 * MIB  # the card pays (almost) nothing back
    assert [c for c in mem.calls if c[0] == "dump"], mem.calls  # the owed rest was named
