# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k40): every allocation of the host's boot phases booked by name.

Pinned:
  * the MXFP8 GEMM workspaces by the libraries' own figures (flashinfer's DEFAULT_WORKSPACE_SIZE, torch 2.11's cuBLAS / cuBLASLt defaults);
    none without an MXFP8 part;
  * the model profile's host items land in the named runtime items, at the phase the profile names (exchange region / cxxloop after the
    pools); an unknown phase is refused; the MTP ring is booked apart from the drafter's weights, in its own phase;
  * the host card MEASURES the tag pools' inactive blocks and outside torch beyond its posts at every boot phase and books them at once
    (no number in the code: they shrink with the source); the store hands them to the next plan; off: nothing (MUTANT);
  * .. and what torch's blocks take beyond the tensors in them, less what the weights' post has of it (ds41-1230);
  * the K/V stream's H5a miss stamps ride in the K/V cell (1 B a row and attention layer);
  * FLLIPER_LOAD_MEMSNAP_DIR: snapshots at load / load-draft / pools, the history off after pools-draft; without it nothing.
CPU only, plain pytest.
"""

from __future__ import annotations

import json
import os
import sys
import types
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_vramledger_1029 as T  # noqa: E402,F401 -- fixtures (_store)
from test_formhp_vramledger_1029 import Clock, FakeMem, _booking  # noqa: E402
from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _no_profile():
    fp.set_model_profile(None)
    yield
    fp.set_model_profile(None)


@pytest.fixture
def _store(tmp_path, monkeypatch):
    p = str(tmp_path / "ledger.json")
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_FILE", p)
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_ARM", raising=False)
    vl.set_plan(None)
    vl._CARD["ledger"] = None
    yield p
    vl.set_plan(None)
    vl._CARD["ledger"] = None


# --- the GEMM workspaces, by the libraries' figures ---------------------------------------------------------------------------------
def test_blas_workspaces_follow_torch_2_11_defaults_and_env():
    b, why = fc.blas_workspace_bytes(12, 0, env={})                       # the 5090: not sm90 -> ":4096:2:16:8" + cuBLASLt 1024 KiB
    assert b == 4096 * 1024 * 2 + 16 * 1024 * 8 + 1024 * 1024 and "not sm90" in why
    assert fc.blas_workspace_bytes(9, 0, env={})[0] == 32 * MIB + MIB    # Hopper exactly: 32 MiB
    assert fc.blas_workspace_bytes(10, 0, env={})[0] == 4096 * 1024 * 2 + 16 * 1024 * 8 + MIB
    assert fc.blas_workspace_bytes(12, 0, env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"})[0] == 32 * MIB + MIB
    assert fc.blas_workspace_bytes(12, 0, env={"CUBLASLT_WORKSPACE_SIZE": "2048"})[0] == 4096 * 1024 * 2 + 16 * 1024 * 8 + 2 * MIB
    b, why = fc.blas_workspace_bytes(12, 0, env={"TORCH_CUBLASLT_UNIFIED_WORKSPACE": "1"})
    assert b == 4096 * 1024 * 2 + 16 * 1024 * 8 and "shares it" in why


def test_the_flashinfer_workspace_is_read_from_the_library(monkeypatch):
    gb = types.ModuleType("flashinfer.gemm.gemm_base")
    gb.DEFAULT_WORKSPACE_SIZE = 123 * MIB
    pkg, gemm = types.ModuleType("flashinfer"), types.ModuleType("flashinfer.gemm")
    gemm.gemm_base = gb
    pkg.gemm = gemm
    monkeypatch.setitem(sys.modules, "flashinfer", pkg)
    monkeypatch.setitem(sys.modules, "flashinfer.gemm", gemm)
    monkeypatch.setitem(sys.modules, "flashinfer.gemm.gemm_base", gb)
    assert fc.mx_gemm_workspace_bytes() == (123 * MIB, "flashinfer.gemm.gemm_base.DEFAULT_WORKSPACE_SIZE")
    monkeypatch.setitem(sys.modules, "flashinfer.gemm.gemm_base", None)   # not importable: the image's figure, named
    monkeypatch.delattr(gemm, "gemm_base")
    b, why = fc.mx_gemm_workspace_bytes()
    assert b == 40 * MIB and "not readable" in why


def test_the_host_items_exist_only_with_an_mxfp8_part(monkeypatch):
    monkeypatch.setattr(fc, "mx_gemm_workspace_bytes", lambda: (40 * MIB, "lib"))
    monkeypatch.setattr(fc, "blas_workspace_bytes", lambda: (9 * MIB, "torch"))
    for k in ("FLLIPER_ML5_MXFP8", "FLLIPER_ML5_MXFP8_HEAD", "FLLIPER_ML5_MXFP8_GDP", "FLLIPER_ML5_MXFP8_QAT", "FLLIPER_ML5_MXFP8_MTP"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("FLLIPER_ML5_MXFP8_ACT", raising=False)
    items, why = fc.ml5_host_runtime_items()                               # W8A16 (nemochonk-1222): no part quantises its activations, flashinfer's GEMM never runs
    assert items == {fc.ML5_MX_BLAS_WS_ITEM: 9.0} and f"no {fc.ML5_MX_GEMM_WS_ITEM}" in why
    monkeypatch.setenv("FLLIPER_ML5_MXFP8_ACT", "e4m3")
    items, why = fc.ml5_host_runtime_items()
    assert items == {fc.ML5_MX_GEMM_WS_ITEM: 40.0, fc.ML5_MX_BLAS_WS_ITEM: 9.0} and "lib" in why
    for p in ("HEAD", "GDP", "QAT"):
        monkeypatch.setenv(f"FLLIPER_ML5_MXFP8_{p}", "0")
    assert fc.ml5_host_runtime_items()[0]                                  # the MTP head still runs MXFP8 GEMMs on the host
    monkeypatch.setenv("FLLIPER_ML5_MXFP8_MTP", "0")
    assert fc.ml5_host_runtime_items()[0] == {}
    monkeypatch.setenv("FLLIPER_ML5_MXFP8", "0")
    monkeypatch.delenv("FLLIPER_ML5_MXFP8_MTP")
    assert fc.ml5_host_runtime_items()[0] == {}


# --- the profile: named items, their phases, the MTP ring apart ------------------------------------------------------------------------
def _host_plan(terms, posts=None):
    return NS(plan=NS(card_terms=(terms,), posts=posts if posts is not None else NS(prefill_graph_pool_gib=0.0)))


def test_profile_items_are_named_runtime_items_at_the_profiles_phase():
    base = fp.host_runtime_items_gib(NS(prefill_graph_pool_gib=0.0))
    fp.set_model_profile({"host_runtime_items": {fc.ML5_MX_GEMM_WS_ITEM: 40.0, fc.ML5_MX_BLAS_WS_ITEM: 9.125},
                          "host_item_phases": dict(fc.ML5_HOST_ITEM_PHASES)})
    items = fp.host_runtime_items_gib(NS(prefill_graph_pool_gib=0.0))
    assert items[fc.ML5_MX_GEMM_WS_ITEM] * 1024 == pytest.approx(40.0) and items[fc.ML5_MX_BLAS_WS_ITEM] * 1024 == pytest.approx(9.125)
    assert set(items) - set(base) == {fc.ML5_MX_GEMM_WS_ITEM, fc.ML5_MX_BLAS_WS_ITEM}
    lump = sum(items.values())
    ents = {e.name: e for e in vl.entries_for_card(_host_plan({"runtime": lump}), 0)}
    assert ents["runtime: " + fc.ML5_MX_GEMM_WS_ITEM].phase == "load" and ents["runtime: " + fc.ML5_MX_GEMM_WS_ITEM].mib == pytest.approx(40.0)
    assert ents["runtime: exchange region (host: push inbox, formhp-push-1026)"].phase == "capture"
    assert ents["runtime: C++ round engine recordings (cxxloop)"].phase == "capture"
    assert ents["runtime: unnamed lump (context, modules, non-model torch)"].mib == pytest.approx(0.0, abs=1e-6)   # the lump = its items
    fp.set_model_profile(None)                                              # MUTANT: without the profile the table's phases (load)
    ents = {e.name: e for e in vl.entries_for_card(_host_plan({"runtime": sum(base.values())}), 0)}
    assert ents["runtime: exchange region (host: push inbox, formhp-push-1026)"].phase == "load"
    assert "runtime: " + fc.ML5_MX_GEMM_WS_ITEM not in ents


def test_a_profile_phase_must_be_a_ledger_phase():
    with pytest.raises(KeyError, match="names no ledger phase"):
        fp.set_model_profile({"host_item_phases": {"x": "later"}})
    with pytest.raises(KeyError, match="mtp_ring_phase"):
        fp.set_model_profile({"mtp_ring_phase": "soon"})
    assert fp.model_profile() == {}
    assert set(fp.PROFILE_PHASES) == set(vl.PHASES)


def test_the_mtp_ring_is_booked_apart_in_its_phase():
    terms = {"drafter[mtp]": 2005.0 / 1024.0}
    assert not fp.note_model_profile("mtp_ring_mib", 288.8)                # no profile: nothing noted, the post whole as before
    ents = {e.name: e for e in vl.entries_for_card(_host_plan(terms), 0)}
    assert ents["drafter[mtp] weights"].mib == pytest.approx(2005.0) and ents["drafter[mtp] weights"].phase == "load-draft"
    fp.set_model_profile({"mtp_ring_phase": "capture"})
    assert fp.note_model_profile("mtp_ring_mib", 288.8)
    ents = {e.name: e for e in vl.entries_for_card(_host_plan(terms), 0)}
    assert ents["drafter[mtp] weights"].mib == pytest.approx(2005.0 - 288.8)
    ring = ents["drafter[mtp] K/V ring (FORMHP-MTP-RING)"]
    assert ring.mib == pytest.approx(288.8) and ring.phase == "capture"
    assert sum(e.mib for n, e in ents.items() if n.startswith("drafter")) == pytest.approx(2005.0)   # one post, two phases


# --- the measured boot posts -------------------------------------------------------------------------------------------------------
def _host_ledger(mem, boot="b1"):
    return vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(rem=0, reserve=0), key="k", boot=boot,
                         mem=mem, clock=Clock())


def test_the_host_measures_and_books_the_tag_pools_and_outside_torch(monkeypatch, _store):
    reads = {"tag": 0.0, "runs": 0.0}
    monkeypatch.setattr(vl, "tag_pools_inactive_mib", lambda: reads["tag"])
    monkeypatch.setattr(vl, "statecache_device_mib", lambda: reads["runs"])
    mem = FakeMem(total_mib=32111, free_mib=30919, alloc_mib=0, reserved_mib=2)        # init: outside torch 32111 - 30919 - 2 = 1190
    led = _host_ledger(mem)
    led.selftest("init")
    assert vl.TAGPOOL_ITEM not in led.entries
    # the load: 157 MiB of dead transients in the weights tag pool, +16 outside torch (the selftest's modules)
    reads["tag"] = 157.0
    mem.alloc, mem.reserved, mem.free = 20219, 20378, 32111 - 20378 - 1206
    line = led.selftest("load")
    assert led.entries[vl.TAGPOOL_ITEM].mib == pytest.approx(157.0) and led.entries[vl.TAGPOOL_ITEM].phase == "load"
    assert led.entries[vl.OUTSIDE_ITEM].mib == pytest.approx(16.0)
    assert "measured posts (k40" in line and vl.TAGPOOL_ITEM in line
    # the pools: the state cache's 384 MiB of runs are its own post's -- outside torch +408 books 24 beyond them
    reads["tag"], reads["runs"] = 287.0, 384.0
    mem.reserved, mem.free = mem.reserved + 4168, mem.free - 4168 - 408
    led.selftest("pools")
    assert led.entries[vl.TAGPOOL_ITEM].mib == pytest.approx(287.0)
    assert led.entries[vl.OUTSIDE_ITEM].mib == pytest.approx(16.0 + 408.0 - 384.0)
    # after the boot phases nothing is re-read
    reads["tag"] = 999.0
    led.selftest("capture")
    assert led.entries[vl.TAGPOOL_ITEM].mib == pytest.approx(287.0)
    # the store keeps the readings, the next plan books them as host side items at 'load'
    led._record_task()
    ent = vl.card_entry("k", 0, path=_store)
    assert ent["tagpool_inactive_mib"] == pytest.approx(287.0) and ent["outside_beyond_mib"] == pytest.approx(40.0)
    pl = vl.plan_ledger(key="k", totals_mib=(32607,), user_reserve_mib=(0,), roles=("host",), path=_store)
    side = pl.cards[0].side_mib
    assert side[vl.TAGPOOL_ITEM] == 287 and side[vl.OUTSIDE_ITEM] == 40
    terms = pl.cards[0].extra_terms_gib()
    ents = {e.name: e for e in vl.entries_for_card(_host_plan({k: v for k, v in terms.items()}), 0)}
    assert ents[vl.TAGPOOL_ITEM].phase == "load" and ents[vl.TAGPOOL_ITEM].mib == pytest.approx(287.0)


def test_the_ends_of_torchs_blocks_are_read_from_torch_and_the_arenas_are_left_out(monkeypatch):
    """MUTANTS: a free block counts; another card's counts; the experts' arena counts (its end follows the rows the plan makes)."""
    import torch

    def block(at, asked, size, state="active_allocated"):
        return {"address": at, "requested_size": int(asked * MIB), "size": int(size * MIB), "state": state}

    segments = [{"blocks": [block(1 << 30, 25, 26), block(2 << 30, 2.5, 3.4375), block(3 << 30, 0, 20, "inactive")]}, {"blocks": [block(4 << 30, 300.25, 302)]}, {"blocks": [{"address": 5 << 30, "size": MIB, "state": "active_allocated"}]},
                {"device": 1, "blocks": [block(6 << 30, 25, 26)]}]
    segments[0]["device"] = 0
    monkeypatch.setitem(vl.BLOCK_ENDS, "arenas", set())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert vl.block_ends_mib() is None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda: segments)
    assert vl.block_ends_mib() == pytest.approx(1 + 0.9375 + 1.75)

    def tensor(at, kind="cuda"):
        return NS(device=NS(type=kind), untyped_storage=lambda: NS(data_ptr=lambda: at))

    vl.note_arenas(NS(named_parameters=lambda: iter([("model.layers.0.mlp.experts.w13_weight", tensor(4 << 30)), ("model.layers.0.self_attn.qkv_proj.weight", tensor(1 << 30)), ("model.layers.1.mlp.experts.w2_weight", tensor(2 << 30, "cpu"))])))
    assert vl.block_ends_mib() == pytest.approx(1 + 0.9375)
    vl.note_arenas(object())
    assert vl.BLOCK_ENDS["arenas"] == {4 << 30}, "who has no parameters adds none, and ends no self-test"


def test_the_ends_of_torchs_blocks_are_booked_less_what_the_weights_post_has(monkeypatch, _store):
    """DeepSeek-V4.1 with its weights in blocks of their own: 127.5 MiB, in no post. MUTANT (nothing is taken off): the NemoChonk 422B books 73.75 of its 80 twice."""
    ends = {"mib": 127.5}
    monkeypatch.setattr(vl, "tag_pools_inactive_mib", lambda: None)
    monkeypatch.setattr(vl, "block_ends_mib", lambda: ends["mib"])
    monkeypatch.setitem(vl.BLOCK_ENDS, "booked_mib", 0.0)
    mem = FakeMem(total_mib=32111, free_mib=30919, alloc_mib=0, reserved_mib=2)
    led = _host_ledger(mem)
    led.selftest("init")
    assert vl.BLOCK_ENDS_ITEM not in led.entries
    mem.alloc, mem.reserved, mem.free = 8663, 8974, 32111 - 8974 - 1190
    before = led.booked_mib("load")
    line = led.selftest("load")
    assert led.entries[vl.BLOCK_ENDS_ITEM].mib == pytest.approx(127.5) == led.booked_mib("load") - before and vl.BLOCK_ENDS_ITEM in line
    led._record_task()
    assert vl.card_entry("k", 0, path=_store)["block_ends_mib"] == pytest.approx(127.5)
    pl = vl.plan_ledger(key="k", totals_mib=(32607,), user_reserve_mib=(0,), roles=("host",), path=_store)
    assert pl.cards[0].side_mib[vl.BLOCK_ENDS_ITEM] == 128
    ents = {e.name: e for e in vl.entries_for_card(_host_plan(dict(pl.cards[0].extra_terms_gib())), 0)}
    assert ents[vl.BLOCK_ENDS_ITEM].phase == "load" and ents[vl.BLOCK_ENDS_ITEM].mib == pytest.approx(128.0)
    ends["mib"], vl.BLOCK_ENDS["booked_mib"] = 80.25, 73.75
    led.selftest("pools")
    assert led.entries[vl.BLOCK_ENDS_ITEM].mib == pytest.approx(6.5)
    vl.BLOCK_ENDS["booked_mib"] = 90.0
    led.selftest("pools-draft")
    assert led.entries[vl.BLOCK_ENDS_ITEM].mib == 0.0


def test_k48_the_vmm_expert_arena_is_no_outside_torch_post(monkeypatch, _store):
    """nemochonk-1221 (k48 way B): the host's VMM expert arena maps its boot rows outside torch -- booked by the 'experts' post and FORMHP-LEND-VMM's hold,
    so the measured post leaves it out. MUTANT (no arena term): the post reads 14266 -- the arena booked twice (20c16fc6a9: SELFTEST load
    delta=-14290, FORMHP-VRAMLEDGER OVERBOOKED by 14005 MiB; the store would have handed it to the next plan)."""
    from flliper.srt import formhp_lend_vmm as LV

    monkeypatch.setattr(vl, "tag_pools_inactive_mib", lambda: None)
    monkeypatch.setattr(vl, "statecache_device_mib", lambda: 0.0)
    arena = {"b": 0}
    monkeypatch.setattr(LV, "device_bytes", lambda: arena["b"])

    def run():
        mem = FakeMem(total_mib=32111, free_mib=30919, alloc_mib=0, reserved_mib=2)        # init: outside torch 1190
        led = _host_ledger(mem)
        led.selftest("init")
        arena["b"] = (14248 + 2) * (1 << 20)          # the boot rows' chunks + the replacement page (cuMemCreate: outside torch)
        mem.alloc, mem.reserved, mem.free = 4367, 4484, 32111 - 4484 - 1190 - 14250 - 16
        led.selftest("load")
        arena["b"] = 0
        return led.entries[vl.OUTSIDE_ITEM].mib

    assert vl.lendvmm_device_mib() == 0.0
    assert run() == pytest.approx(16.0)
    monkeypatch.setattr(vl, "lendvmm_device_mib", lambda: 0.0)
    assert run() == pytest.approx(14266.0)


def test_rows_without_a_page_do_not_hide_what_grew_outside_torch(monkeypatch, _store):
    """Qwen3.8-Flash-Next behind its load: torch has 39 824 MiB reserved, 16 073 of them rows no page is behind. The driver had 23 796 MiB more in use than before it, 143 of them outside torch. MUTANT (all that is reserved counts as
    used): 15 930 MiB less than nothing, so 0 was booked, in nine starts of nine."""
    from flliper.srt.pdflip import d_seat_vram as V

    monkeypatch.setattr(vl, "tag_pools_inactive_mib", lambda: None)
    monkeypatch.setattr(vl, "block_ends_mib", lambda: None)
    monkeypatch.setattr(vl, "statecache_device_mib", lambda: 0.0)
    monkeypatch.setattr(vl, "lendvmm_device_mib", lambda: 0.0)
    bare = {"b": 0}
    monkeypatch.setattr(V, "tms", lambda: NS(unmapped_bytes=lambda: bare["b"]))
    mem = FakeMem(total_mib=32111, free_mib=32111 - 790, alloc_mib=96, reserved_mib=98)
    led = _host_ledger(mem)
    led.selftest("init")
    bare["b"], mem.alloc, mem.reserved, mem.free = 16073 * MIB, 39515, 39824, 32111 - 790 - 23796
    line = led.selftest("load")
    assert led.entries[vl.OUTSIDE_ITEM].mib == pytest.approx(143.0) and "16073 MiB torch has reserved have no page" in line
    # the pools: 704 MiB of the state cache, the K/V ring and the check's rows outside torch, in posts of their own. MUTANT (it is read again): 847 are booked, most of them twice, and the next plan has them
    bare["b"], mem.reserved, mem.free = (16073 + 1464) * MIB, mem.reserved + 1736, mem.free - 976
    line = led.selftest("pools")
    assert led.entries[vl.OUTSIDE_ITEM].mib == pytest.approx(143.0) == led.measured_posts[vl.OUTSIDE_ITEM] and "as read behind the load" in line
    bare["b"], mem.reserved, mem.free = 0, mem.reserved - 1736, mem.free + 976
    led.selftest("load")
    assert led.entries[vl.OUTSIDE_ITEM].mib == 0.0
    monkeypatch.setattr(V, "tms", lambda: NS())
    assert vl.unmapped_mib() == 0.0, "a saver without the account"


def test_what_is_in_use_in_front_of_the_load_beyond_its_posts_is_booked_too(monkeypatch, _store):
    """1 286 MiB of the RTX 5090 before Qwen3.8-Flash-Next's load, 1 250 in the two posts for it. MUTANTS: another process's memory is this model's from then on; the figure of the last start is counted as booked and
    swings to nothing in every second one."""
    class Card(FakeMem):
        others = 0.0

        def nvml(self):
            return {"used_mib": self.used, "proc_mib": 776.0, "others_mib": self.others}

    def start(used, others=0.0, before=None, posts=True):
        mem = Card(total_mib=32111, free_mib=30825, alloc_mib=96, reserved_mib=98)
        mem.used, mem.others = used, others
        led = _host_ledger(mem)
        if posts:
            led.book("runtime: cuda context (outside torch)", 495.0, "init")
            led.book(f"runtime: {fp.HOST_PRELOAD_CONTEXT_ITEM}", 755.0, "init")
        if before is not None:
            led.book(vl.PRELOAD_ITEM, before, "init")
        led.selftest("init")
        return led, None if vl.PRELOAD_ITEM not in led.entries else led.entries[vl.PRELOAD_ITEM].mib

    led, more = start(1286.0)
    assert more == pytest.approx(36.0) and led.booked_mib("init") == pytest.approx(1286.0)
    led._record_task()
    pl = vl.plan_ledger(key="k", totals_mib=(32607,), user_reserve_mib=(0,), roles=("host",), path=_store)
    assert pl.cards[0].side_mib[vl.PRELOAD_ITEM] == 36
    ents = {e.name: e for e in vl.entries_for_card(_host_plan(dict(pl.cards[0].extra_terms_gib())), 0)}
    assert ents[vl.PRELOAD_ITEM].phase == "init"
    without = vl.CardBooking(**{**{f: getattr(pl.cards[0], f) for f in pl.cards[0].__dataclass_fields__}, "side_mib": {k: v for k, v in pl.cards[0].side_mib.items() if k != vl.PRELOAD_ITEM}})
    assert pl.cards[0].pool_holdback_mib() == without.pool_holdback_mib(), "it is there before anything is loaded"
    assert start(1286.0, before=36.0)[1] == pytest.approx(36.0)
    assert start(1190.0)[1] == 0.0, "DeepSeek-V4.1: 60 less than the posts, and they stay"
    assert start(6286.0, others=5000.0)[1] is None and start(6286.0, others=5000.0, before=36.0)[1] == 36.0
    assert start(1286.0, posts=False)[1] is None


def test_the_savers_account_of_the_pages_that_are_gone():
    from flliper.srt.pdflip import d_seat_vram as V

    class Saver(V.TmsSpans):
        available = True

        def __init__(self):
            self.there, self.rc = {1: [10, 10], 2: [20, 20]}, 0
            self._set = self._made

        def info(self, ptr):
            i = self.there.get(int(ptr))
            return None if i is None else V.AllocInfo(i[0], i[1], i[1], True)

        def _make_room(self, ptr, spans):
            return None

        def _made(self, ptr, n, lo, hi, now):
            if self.rc == 0:
                self.there[ptr.value][1] = sum(hi[k] - lo[k] for k in range(n.value))
            return self.rc

    s = Saver()
    assert s.unmapped_bytes() == 0
    assert s.set_spans(1, [(0, 4)], now=True) == 0 and s.set_spans(2, [(0, 5), (8, 10)], now=True) == 0
    assert s.unmapped_bytes() == 6 + 13
    assert s.set_spans(1, [(0, 10)], now=True) == 0 and s.unmapped_bytes() == 13
    s.there.pop(2)
    assert s.unmapped_bytes() == 0 and list(s._cut) == [1], "an allocation that went back is forgotten"


def test_mutant_measured_posts_off_books_nothing(monkeypatch, _store):
    monkeypatch.setenv(vl.MEASURED_POSTS_ENV, "0")
    monkeypatch.setattr(vl, "tag_pools_inactive_mib", lambda: 157.0)
    monkeypatch.setattr(vl, "block_ends_mib", lambda: 80.0)
    mem = FakeMem(total_mib=32111, free_mib=30919, alloc_mib=0, reserved_mib=2)
    led = _host_ledger(mem)
    led.selftest("init")
    led.selftest("load")
    assert vl.TAGPOOL_ITEM not in led.entries and vl.OUTSIDE_ITEM not in led.entries and vl.BLOCK_ENDS_ITEM not in led.entries
    vl.update_card("k", 0, lambda e: e.update(tagpool_inactive_mib=287.0))
    pl = vl.plan_ledger(key="k", totals_mib=(32607,), user_reserve_mib=(0,), roles=("host",), path=_store)
    assert vl.TAGPOOL_ITEM not in pl.cards[0].side_mib


def test_a_peer_books_no_measured_post(monkeypatch):
    monkeypatch.setattr(vl, "tag_pools_inactive_mib", lambda: 157.0)
    mem = FakeMem(total_mib=20055, free_mib=19000, alloc_mib=0, reserved_mib=2)
    led = vl.CardLedger(card=1, role="peer", rank=1, nvml_total_mib=20480, booking=_booking(card=1, role="peer", total=20480, rem=0, reserve=0),
                        key="k", boot="b1", mem=mem, clock=Clock())
    led.selftest("init")
    led.selftest("load")
    assert vl.TAGPOOL_ITEM not in led.entries


def test_tag_pool_reader_sums_every_tag(monkeypatch):
    from flliper.srt.managers import pdflip_memory_saver as pms

    monkeypatch.setattr(pms, "_TAG_MEM_POOLS", {"weights": object(), "weights_draft": object()})
    occ = {"weights": {"inactive_gib": 0.25}, "weights_draft": {"inactive_gib": 0.125}}
    monkeypatch.setattr(pms, "tag_pool_occupancy", lambda t: occ.get(t))
    assert vl.tag_pools_inactive_mib() == pytest.approx(384.0)
    monkeypatch.setattr(pms, "_TAG_MEM_POOLS", {})
    assert vl.tag_pools_inactive_mib() is None


# --- the H5a stamps in the K/V cell ------------------------------------------------------------------------------------------------
def test_the_stream_stamps_ride_in_the_kv_cell(monkeypatch, tmp_path):
    import torch
    from safetensors.torch import save_file

    from flliper.srt import formhp_kvstream as ks

    monkeypatch.setenv("FLLIPER_ML5_STATE", "pool")
    monkeypatch.setattr(ks, "wanted", lambda: True)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "..", "models", "nc_ref_nano_params.json")) as fh:
        params = json.load(fh)
    d = tmp_path / "ml5"
    d.mkdir()
    (d / "params.json").write_text(json.dumps(params))
    tensors = {"layers.0.attention.wq.weight": torch.zeros(3072, 3072, dtype=torch.bfloat16),
               "output.weight": torch.zeros(1024, 3072, dtype=torch.bfloat16),
               "tok_embeddings.weight": torch.zeros(1024, 3072, dtype=torch.bfloat16)}
    save_file(tensors, str(d / "consolidated-00001-of-00001.safetensors"))
    (d / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in tensors}}))
    base = fp.FormHPPosts.measured_formb(1.741)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_MISS", "1")
    on, _ = fc._measure_posts_ml5(base, str(d), 8, "mtp")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_MISS", "0")
    off, _ = fc._measure_posts_ml5(base, str(d), 8, "mtp")
    assert on.kv_bytes_per_token - off.kv_bytes_per_token == ks.miss_stamp_bytes(8, 1) == 8     # NemoChonk-Nano: 8 attention blocks
    assert "H5a miss stamps" in on.source_of("kv_bytes_per_token")[1] and "H5a" not in off.source_of("kv_bytes_per_token")[1]


# --- the snapshots of the next window ----------------------------------------------------------------------------------------------
def test_phase_snapshots_and_the_history_off(monkeypatch, tmp_path):
    import torch

    from flliper.srt.model_executor import vram_family_census as vfc

    calls = []
    monkeypatch.setattr(vfc, "dump_load_memsnap", lambda tag: calls.append(("dump", tag)))
    monkeypatch.setattr(torch.cuda.memory, "_record_memory_history", lambda enabled="all", **kw: calls.append(("history", enabled)))
    monkeypatch.delenv("FLLIPER_LOAD_MEMSNAP_DIR", raising=False)
    for ph in vl.PHASES:
        vfc.phase_memsnap(ph)
    assert calls == []                                                       # without the variable: nothing
    monkeypatch.setenv("FLLIPER_LOAD_MEMSNAP_DIR", str(tmp_path))
    for ph in vl.PHASES:
        vfc.phase_memsnap(ph)
    assert calls == [("dump", "ledger-load"), ("dump", "ledger-load-draft"), ("dump", "ledger-pools"), ("history", None)]
    calls.clear()
    # k42: a peer (3080, V100 member) has no 'pools-draft' self-test -- its history goes off at 'pools', the phase every rank reaches
    for ph in ("init", "load", "load-draft", "pools", "capture", "serve"):
        vfc.phase_memsnap(ph, dump=False)
    assert calls == [("history", None)]                                     # a peer: only the switch-off, once
    assert vfc.MEMSNAP_OFF_AFTER == vfc.MEMSNAP_PHASES[-1] == "pools"       # MUTANT k40 'pools-draft': the peers recorded through the serve
