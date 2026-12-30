"""formhp-swapbw-1026 -- FORMHP-CPU-PLACE: the packed CPU tier store + parallel direct reads into the arenas, CPU only.

Boot formb22 (26.10.): 252 s from the mailbox to the door's 10944 CPU experts (28.2 GiB): ~160 s of per-expert
``safe_open`` + mmap faults + repack, ~90 s of ``CpuTier.place`` copying the same bytes again into fresh hugepage
mappings; the standby rows read from the disk a second time. Pinned here:

* the store build gives exactly the bytes and scales of ``build_cpu_arenas`` (+ ``append_standby_rows``), first boot
  (all packed + written) and second boot (all read, crc-checked); a changed placement packs only the difference;
* a corrupted record is caught by its crc32 and packed again; a full disk is a named skip, never a refusal;
* the experts come back placed: ``CpuTier.place`` returns them unchanged (no second copy);
* the checkpoint key moves with the index / a shard; the background prefetch is joined by ``take``.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import copy
import json
import logging

import numpy as np
import pytest
import torch

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_kv_elastic as fke
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_cpu_store as cs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

from test_formhp_construct_nvfp4_wp11b import SyntheticNvfp4Source, make_boot  # noqa: E402


@pytest.fixture(scope="module")
def boot(tmp_path_factory):
    return make_boot(tmp_path_factory.mktemp("cpustore"))


def _reference(boot, standby):
    src = SyntheticNvfp4Source()
    ca = fc.build_cpu_arenas(src, boot.tables)
    hold = fke.append_standby_rows(ca, src, boot.tables) if standby else {}
    return ca, hold


def _same(a, b):
    assert sorted(a) == sorted(b)
    for l in a:
        assert len(a[l]) == len(b[l]), l
        for x, y in zip(a[l], b[l]):
            assert torch.equal(x.gu, y.gu) and torch.equal(x.down, y.down), l
            assert (x.sg, x.su, x.sd) == (y.sg, y.su, y.sd), l


def _store(tmp_path, boot, key="k1"):
    return cs.CpuTierStore(str(tmp_path / "store"), key, boot.num_layers, boot.num_experts)


@pytest.mark.parametrize("standby", [False, True])
def test_first_and_second_boot_equal_the_serial_build(boot, tmp_path, standby):
    ref, ref_hold = _reference(boot, standby)
    st = _store(tmp_path, boot)
    a1, h1, r1 = cs.build_cpu_tier(SyntheticNvfp4Source(), boot.tables, standby=standby, store=st, threads=4)
    _same(a1, ref)
    assert h1 == ref_hold
    assert r1.hits == 0 and r1.misses == r1.experts and r1.written == r1.experts * st.geom.rec
    assert all(getattr(e, "_placed", False) and e._arena is not None for v in a1.values() for e in v)
    # second boot: everything from the store, nothing packed
    st2 = _store(tmp_path, boot)
    calls = []

    class Spy(SyntheticNvfp4Source):
        def native_expert(self, layer, expert):
            calls.append((layer, expert))
            return super().native_expert(layer, expert)

    a2, h2, r2 = cs.build_cpu_tier(Spy(), boot.tables, standby=standby, store=st2, threads=4)
    _same(a2, ref)
    assert h2 == ref_hold
    assert r2.hits == r2.experts and r2.misses == 0 and r2.crc_misses == 0 and not calls
    assert cs.MARK in r2.line() and "hits=" in r2.line() and "gbps=" in r2.line()


def test_changed_placement_packs_only_the_difference(boot, tmp_path):
    st = _store(tmp_path, boot)
    cs.build_cpu_tier(SyntheticNvfp4Source(), boot.tables, store=st, threads=2)
    t2 = copy.deepcopy(boot.tables)
    # exchange one CPU expert with one host expert on layer 0 (rows / slots swap)
    l = 0
    c = int(np.flatnonzero(np.asarray(t2.tier_of[l]) == TIER_CPU)[0])
    h = int(np.flatnonzero(np.asarray(t2.tier_of[l]) == TIER_HOST)[0])
    t2.tier_of[l][c], t2.tier_of[l][h] = TIER_HOST, TIER_CPU
    t2.cpu_row[l][h], t2.slot_of[l][c] = t2.cpu_row[l][c], t2.slot_of[l][h]
    calls = []

    class Spy(SyntheticNvfp4Source):
        def native_expert(self, layer, expert):
            calls.append((layer, expert))
            return super().native_expert(layer, expert)

    a, _h, r = cs.build_cpu_tier(Spy(), t2, store=_store(tmp_path, boot), threads=2)
    assert calls == [(0, h)] and r.misses == 1
    _same(a, fc.build_cpu_arenas(SyntheticNvfp4Source(), t2))


def test_corrupt_record_is_caught_and_repacked(boot, tmp_path):
    st = _store(tmp_path, boot)
    ref, _ = _reference(boot, False)
    cs.build_cpu_tier(SyntheticNvfp4Source(), boot.tables, store=st, threads=2)
    l = next(l for l, v in ref.items() if v)
    e = int(fc._layer_order(boot.tables, l, TIER_CPU)[0])
    with open(st.bin_path(l), "r+b") as f:
        f.seek(e * st.geom.rec + 100)
        b = f.read(1)
        f.seek(e * st.geom.rec + 100)
        f.write(bytes([b[0] ^ 0xFF]))
    a, _h, r = cs.build_cpu_tier(SyntheticNvfp4Source(), boot.tables, store=_store(tmp_path, boot), threads=2)
    assert r.crc_misses == 1
    _same(a, ref)
    _a, _h, r3 = cs.build_cpu_tier(SyntheticNvfp4Source(), boot.tables, store=_store(tmp_path, boot), threads=2)
    assert r3.crc_misses == 0 and r3.misses == 0  # rewritten


def test_full_disk_is_a_named_skip(boot, tmp_path):
    st = cs.CpuTierStore(str(tmp_path / "store"), "k1", boot.num_layers, boot.num_experts, min_free_frac=1.0)
    ref, _ = _reference(boot, False)
    a, _h, r = cs.build_cpu_tier(SyntheticNvfp4Source(), boot.tables, store=st, threads=2)
    _same(a, ref)
    assert r.written == 0 and "free floor" in r.write_skip and "write_skip=" in r.line()
    a2, _h, r2 = cs.build_cpu_tier(SyntheticNvfp4Source(), boot.tables, store=None, threads=2, store_note="disabled")
    _same(a2, ref)
    assert r2.write_skip == "disabled"


@pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2 for the CPU tier pools")
def test_place_returns_store_placed_experts_unchanged(boot, tmp_path):
    from flliper.srt.layers.moe.formhp_cpu_tier import CpuTier

    a, _h, _r = cs.build_cpu_tier(SyntheticNvfp4Source(), boot.tables, store=None, threads=2)
    l = next(l for l, v in a.items() if v)
    with CpuTier() as tier:
        got = tier.place(a[l])
    assert all(x is y for x, y in zip(got, a[l]))


def test_store_from_env_needs_an_existing_dir(tmp_path, monkeypatch):
    d = tmp_path / "m"
    d.mkdir()
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    monkeypatch.setenv("FLLIPER_FORMHP_CPU_STORE_DIR", str(tmp_path / "nope"))
    st, why = cs.store_from_env(str(d), 2, 4)
    assert st is None and "does not exist" in why and not (tmp_path / "nope").exists()
    (tmp_path / "yes").mkdir()
    monkeypatch.setenv("FLLIPER_FORMHP_CPU_STORE_DIR", str(tmp_path / "yes"))
    st, why = cs.store_from_env(str(d), 2, 4)
    assert st is not None and why == "" and st.dir.startswith(str(tmp_path / "yes"))
    monkeypatch.setenv("FLLIPER_FORMHP_CPU_STORE_DIR", "off")
    assert cs.store_from_env(str(d), 2, 4)[0] is None


def test_model_key_moves_with_the_checkpoint(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "a.safetensors").write_bytes(b"x" * 10)
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"t": "a.safetensors"}}))
    k1 = cs.model_key(str(d))
    assert k1 == cs.model_key(str(d))
    (d / "a.safetensors").write_bytes(b"y" * 11)
    assert cs.model_key(str(d)) != k1


def test_prefetch_is_joined_by_take(boot, tmp_path, monkeypatch, caplog):
    calls = {"n": 0}

    def fake(b, standby):
        calls["n"] += 1
        return cs.build_cpu_tier(SyntheticNvfp4Source(), b.tables, standby=standby, store=None, threads=2)

    monkeypatch.setattr(cs, "_build_for_boot", fake)
    caplog.set_level(logging.INFO, logger=cs.logger.name)
    assert cs.prefetch(boot, standby=False) is True
    arenas, hold = cs.take(boot, standby=False)
    assert calls["n"] == 1 and hold == {}
    _same(arenas, _reference(boot, False)[0])
    line = [r.getMessage() for r in caplog.records if r.getMessage().startswith(cs.MARK + " experts=")][-1]
    assert "background=1" in line
    # a failing build falls back by name
    monkeypatch.setattr(cs, "_build_for_boot", lambda b, s: (_ for _ in ()).throw(OSError("boom")))
    got = cs.take(boot, standby=False, fallback=lambda: ("serial", {}))
    assert got == ("serial", {})
