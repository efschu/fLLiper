# SPDX-License-Identifier: Apache-2.0
"""formhp-l3finite-1102: a GDN/mamba state blob that is not finite is NEVER persisted to L3, and one read back from L3 is never used.

02.11.: 83 GDN states in the persistent L3 store held NaN (written inside a boot that produced NaN); L3-CSUM (dae863c7c8)
computed its CRC over the poisoned bytes, so every later boot restored them as valid and went NaN from layer 4 on. No earlier commit checked
the CONTENTS of a stored state (history list 02.11.). Now:
* WRITE (both L2 -> L3 writers, before the CRC): a registered state layout (the mamba arena pool registers its per-layer extents at bind) is
  checked layer by layer; a non-finite blob is not written, its reservation aborted, counted (``nonfinite``) and NAMED (stem, first bad layer,
  bad layers / values). A finite blob's sidecar carries ``finite`` and one CRC32 per layer (the digest per stage).
* LOAD (the L3 -> L2 fill, beside L3-CSUM): a non-finite blob is moved aside (``.nonfinite706`` -- kept, never deleted), struck from the index,
  a named miss (the request recomputes); a CRC mismatch names the first layer whose digest differs.
CPU: the real HiCacheFile writer / load check over a numpy-backed arena double and the real batched C page writer."""

from __future__ import annotations

import json
import logging
import os
import shutil
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.mem_cache import hicache_storage as hs  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc (pageio)")

L, T, C = 4, 4096, 256  # layers, SSM bytes per layer (fp32), conv bytes per layer (fp32): a small model of the real 36 x (3145728 + 61440)
PER = T + C
TOTAL = L * PER          # below L3_CSUM_MIN_BYTES: the test lowers the bound


def _layout():
    return [[(l * PER, T, 4, "f4"), (l * PER + T, C, 4, "f4")] for l in range(L)]


class _Arena:
    """Two slots of TOTAL bytes in one numpy buffer; the calls arena_secure_to_disk / the fill check make."""

    def __init__(self, blobs):
        self.buf = np.zeros((len(blobs), TOTAL), dtype=np.uint8)
        for i, b in enumerate(blobs):
            self.buf[i] = np.frombuffer(b, dtype=np.uint8)
        self._stems = {}
        self._base = 0
        buf = self.buf
        self._lib = types.SimpleNamespace(arena_slot_ptr=lambda base, slot: int(buf[int(slot)].ctypes.data))

    def slot_view(self, slot, total):
        return memoryview(self.buf[int(slot), : int(total)])

    def slot_stem(self, slot):
        return None

    def slot_states(self, slots):
        return [2] * len(slots)   # COMPLETE


def _blob(seed, poison_layer=None):
    g = np.random.default_rng(seed)
    a = g.standard_normal(TOTAL // 4).astype(np.float32)
    if poison_layer is not None:
        off = (poison_layer * PER + 128) // 4
        a[off : off + 7] = np.nan   # a few SSM values of one layer
    return a.tobytes()


def _store(tmp_path, monkeypatch):
    root = tmp_path / "l3"
    root.mkdir()
    ev = types.SimpleNamespace(reserved=[], committed=[], aborted=[], l3_index=None)
    ev.reserve = lambda stem, total, key=None, owner_writes_whole_file=False: ev.reserved.append(stem) or True
    ev.commit = lambda stem: ev.committed.append(stem)
    ev.abort = lambda stem: ev.aborted.append(stem)
    fake = object.__new__(hs.HiCacheFile)
    fake._evictor = ev
    fake._sharded_path = lambda s: str(root / (s + ".bin"))
    fake._ensure_shard_dir = lambda p: None
    fake._key_geom = {"is_mla_model": False}
    fake._stat_stems = lambda stems, use_index=True: {}
    fake._l3_pair_gate = lambda arena, stems, writer: (set(stems), {"qsa_written": 0, "qsa_on_disk": 0, "qsa_missing": 0, "qsa_busy": 0})
    fake._l3_refresh_kept = lambda stems, mtime=True: 0
    monkeypatch.setattr(hs, "L3_CSUM_MIN_BYTES", 1)
    monkeypatch.setattr(hs, "l3_csum_on", lambda: True)
    hs._STATE_LAYOUTS.clear()
    hs.register_state_layout(TOTAL, _layout())
    return fake, root, ev


def test_a_non_finite_state_is_never_persisted_and_a_finite_one_carries_its_layer_digests(tmp_path, monkeypatch, caplog):
    fake, root, ev = _store(tmp_path, monkeypatch)
    arena = _Arena([_blob(1), _blob(2, poison_layer=2)])
    arena._stems = {(1, 1): "good.mamba_M", (2, 2): "bad.mamba_M"}
    with caplog.at_level(logging.INFO):
        out = hs.HiCacheFile.arena_secure_to_disk(fake, arena, [(0, 1, 1, TOTAL), (1, 2, 2, TOTAL)], writer="test")
    assert (root / "good.mamba_M.bin").exists()
    assert not (root / "bad.mamba_M.bin").exists() and not (root / ("bad.mamba_M.bin" + hs.L3_CSUM_SUFFIX)).exists()
    assert ev.aborted == ["bad.mamba_M"] and ev.committed == ["good.mamba_M"]
    assert out["nonfinite"] == 1 and out["lost"] == 1 and out["written"] == 1
    side = json.loads((root / ("good.mamba_M.bin" + hs.L3_CSUM_SUFFIX)).read_text())
    assert side["finite"] is True and len(side["layer_crc"]) == L
    msgs = [r.getMessage() for r in caplog.records if "L3-STATE-NONFINITE" in r.getMessage()]
    assert msgs and "bad.mamba_M" in msgs[0] and "first_bad_layer=2" in msgs[0] and "bad_values=7" in msgs[0], msgs


def test_a_non_finite_state_read_from_l3_is_moved_aside_and_missed(tmp_path, monkeypatch, caplog):
    fake, root, ev = _store(tmp_path, monkeypatch)
    arena = _Arena([_blob(3, poison_layer=1)])
    path = str(root / "old.mamba_M.bin")
    open(path, "wb").write(arena.buf[0].tobytes())   # a blob persisted before this check (no finite flag)
    idx = types.SimpleNamespace(removed=[])
    idx.remove = lambda stems: idx.removed.extend(stems)
    ev.l3_index = idx
    with caplog.at_level(logging.INFO):
        ok = hs.HiCacheFile._l3_state_load_ok(fake, arena, 0, "old.mamba_M", path, TOTAL)
    assert ok is False
    assert not os.path.exists(path) and os.path.exists(path + hs.L3_STATE_BAD_SUFFIX)   # kept, never deleted
    assert idx.removed == ["old.mamba_M"]
    assert any("L3-STATE-NONFINITE load" in r.getMessage() and "first_bad_layer=1" in r.getMessage() for r in caplog.records)
    # a finite blob passes
    arena2 = _Arena([_blob(4)])
    assert hs.HiCacheFile._l3_state_load_ok(fake, arena2, 0, "fine.mamba_M", str(root / "fine.mamba_M.bin"), TOTAL) is True


def test_a_crc_mismatch_names_the_first_layer_whose_digest_differs(tmp_path, monkeypatch, caplog):
    fake, root, ev = _store(tmp_path, monkeypatch)
    good = _blob(5)
    arena = _Arena([good])
    arena._stems = {(1, 1): "s.mamba_M"}
    hs.HiCacheFile.arena_secure_to_disk(fake, arena, [(0, 1, 1, TOTAL)], writer="test")
    path = str(root / "s.mamba_M.bin")
    arena.buf[0, 3 * PER + 40] ^= 0x01   # the bytes read back differ in layer 3 only (still finite)
    with caplog.at_level(logging.WARNING):
        assert hs.HiCacheFile._l3_csum_verify(fake, arena, 0, "s.mamba_M", path, TOTAL) is False
    assert any("L3-CSUM MISMATCH" in r.getMessage() and "first_diff_layer=3" in r.getMessage() for r in caplog.records)


def test_both_writers_gate_before_the_crc_and_the_fill_checks_after_the_read():
    import inspect

    wb = inspect.getsource(hs.HiCacheFile.l3_write_behind_pass)
    sec = inspect.getsource(hs.HiCacheFile.arena_secure_to_disk)
    fill = inspect.getsource(hs.HiCacheFile._arena_fill_read_todo)
    for src in (wb, sec):
        assert src.index("_l3_state_gate(") < src.index("_crc32_of(")
    assert "_l3_state_load_ok(" in fill
    from flliper.srt.mem_cache.pool_host import arena_mamba_pool as amp

    assert "register_state_layout(" in inspect.getsource(amp.ArenaMambaPoolHost.bind)
