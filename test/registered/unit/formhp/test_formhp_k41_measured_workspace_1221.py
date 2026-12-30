# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k41): the MXFP8 selftest's GEMM workspaces as a MEASURED post from the VRAM ledger's store, and the versions of the libraries
the plan reads figures from in the plan's own line (after the K3⁵ window: the dry plan on the build box imported flashinfer
0.6.14 -- a 32 MiB workspace -- the device 0.7.0 -- 40 MiB -- and placed 2 expert-layers more on the 5090 than the device).

Pinned:
  * the selftest's reading (torch allocated it leaves) goes to the store with the HOST card's record -- never a peer's (MUTANT), never with the
    measured posts switched off;
  * the next plan books the reading as ONE measured item; the libraries' figures only without a reading or for a reading measured under other
    MXFP8 switches (named);
  * the device and the dry plan book the same bytes from the same store copy whatever flashinfer they import (without the store they do not:
    the K3⁵ finding);
  * the profile reads the store under the ledger's own form key (one derivation), not when the ledger is off for the plan;
  * the plan line names the libraries' versions; a version that moved since the reading is named, the reading stands.
CPU only, plain pytest.
"""

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_vramledger_1029 import Clock, FakeMem, _booking  # noqa: E402
from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20
#: nemochonk-1222 (v100 W8A16): the parts line names the activations too -- the default "bf16" (W8A16: no flashinfer MXFP8 GEMM, no
#: workspace of it); the W8A8 line (the named switch FLLIPER_ML5_MXFP8_ACT=e4m3) carries the flashinfer workspace
PARTS = "parts head=on gdp=on qat=on mtp=on act=bf16 mtp_act=bf16"
PARTS_W8A8 = "parts head=on gdp=on qat=on mtp=on act=e4m3 mtp_act=e4m3"
LIBS_DEVICE = {"flashinfer": "0.7.0", "torch": "2.11.0", "cuBLAS": "13.1.0.3", "triton": "3.6.0", "torch.cuda": "13.0"}
#: the device's reading of K3⁵ 21.12.: "torch allocated +49.1 MiB (stays: GEMM workspaces)" = 40 + 8.125 + 1
READING_B = 40 * MIB + 8 * MIB + 128 * 1024 + MIB


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    fp.set_model_profile(None)
    vl._SELFTEST_WS.clear()
    for k in ("FLLIPER_ML5_MXFP8", "FLLIPER_ML5_MXFP8_HEAD", "FLLIPER_ML5_MXFP8_GDP", "FLLIPER_ML5_MXFP8_QAT", "FLLIPER_ML5_MXFP8_MTP",
              "FLLIPER_ML5_MXFP8_ACT", "FLLIPER_ML5_MXFP8_MTP_ACT", "FLLIPER_ML5_W8A16_SCRATCH_MIB",
              vl.MEASURED_POSTS_ENV, "FLLIPER_FORMHP_VRAMLEDGER"):
        monkeypatch.delenv(k, raising=False)
    yield
    fp.set_model_profile(None)
    vl._SELFTEST_WS.clear()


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


def _libs(monkeypatch, flashinfer_ws_mib, versions=None):
    """THIS process's libraries: flashinfer's workspace figure, the cuBLAS figure, the versions the plan line reads."""
    monkeypatch.setattr(fc, "mx_gemm_workspace_bytes", lambda: (int(flashinfer_ws_mib * MIB), f"flashinfer {flashinfer_ws_mib} MiB"))
    monkeypatch.setattr(fc, "blas_workspace_bytes", lambda: (8 * MIB + 128 * 1024 + MIB, "torch 2.11 defaults"))
    monkeypatch.setattr(fc, "plan_library_versions", lambda: dict(versions or LIBS_DEVICE))


def _ledger(role, card, store_key="k"):
    total = 32607 if role == "host" else 20480
    return vl.CardLedger(card=card, role=role, rank=card, nvml_total_mib=total, booking=_booking(card=card, role=role, total=total, rem=0, reserve=0),
                         key=store_key, boot="b1", mem=FakeMem(total_mib=total - 500, free_mib=total - 1500, alloc_mib=0, reserved_mib=2), clock=Clock())


# --- the reading goes to the store with the host's record ------------------------------------------------------------------------------
def test_the_selftest_reading_goes_to_the_store_with_the_host_record(_store):
    rec = vl.note_selftest_workspace(READING_B, PARTS, LIBS_DEVICE)
    assert rec["bytes"] == READING_B and rec["mib"] == pytest.approx(49.125) and rec["parts"] == PARTS and rec["libs"] == LIBS_DEVICE
    _ledger("host", 0)._record_task()
    got = vl.card_entry("k", 0, path=_store)[vl.SELFTEST_WS_STORE_KEY]
    assert got["bytes"] == READING_B and got["parts"] == PARTS and got["libs"]["flashinfer"] == "0.7.0"
    assert vl.stored_selftest_workspace("k", path=_store)["bytes"] == READING_B
    assert vl.stored_selftest_workspace("other-form", path=_store) == {}                 # another form key: none


def test_mutant_a_peer_record_never_carries_the_reading(_store):
    vl.note_selftest_workspace(READING_B, PARTS, LIBS_DEVICE)
    _ledger("peer", 1)._record_task()
    assert vl.SELFTEST_WS_STORE_KEY not in vl.card_entry("k", 1, path=_store)
    assert vl.stored_selftest_workspace("k", path=_store) == {}                          # the plan reads the HOST card's entry only


def test_a_negative_reading_is_kept_as_zero():
    assert vl.note_selftest_workspace(-5 * MIB, PARTS, {})["bytes"] == 0


def test_measured_posts_off_neither_stores_nor_reads_the_reading(monkeypatch, _store):
    vl.note_selftest_workspace(READING_B, PARTS, LIBS_DEVICE)
    monkeypatch.setenv(vl.MEASURED_POSTS_ENV, "0")
    _ledger("host", 0)._record_task()
    assert vl.SELFTEST_WS_STORE_KEY not in vl.card_entry("k", 0, path=_store)
    vl.update_card("k", 0, lambda e: e.update({vl.SELFTEST_WS_STORE_KEY: {"bytes": READING_B, "parts": PARTS}}), path=_store)
    assert vl.stored_selftest_workspace("k", path=_store) == {}
    monkeypatch.setenv(vl.MEASURED_POSTS_ENV, "1")
    assert vl.stored_selftest_workspace("k", path=_store)["bytes"] == READING_B


def test_an_unreadable_stored_record_is_no_reading(_store):
    vl.update_card("k", 0, lambda e: e.update({vl.SELFTEST_WS_STORE_KEY: {"bytes": "x", "parts": PARTS}}), path=_store)
    assert vl.stored_selftest_workspace("k", path=_store) == {}
    vl.update_card("k", 0, lambda e: e.update({vl.SELFTEST_WS_STORE_KEY: 49.1}), path=_store)
    assert vl.stored_selftest_workspace("k", path=_store) == {}


# --- the next plan books the reading -------------------------------------------------------------------------------------------------
def test_the_next_plan_books_the_reading_not_the_libraries_figures(monkeypatch):
    _libs(monkeypatch, 40)
    stored = {"bytes": READING_B, "parts": PARTS, "libs": dict(LIBS_DEVICE)}
    items, why = fc.ml5_host_runtime_items(stored)
    assert items == {fc.ML5_MX_WS_MEASURED_ITEM: pytest.approx(READING_B / MIB)}
    assert "read from the VRAM ledger's store" in why and "differ" not in why
    assert fc.ML5_HOST_ITEM_PHASES[fc.ML5_MX_WS_MEASURED_ITEM] == "load"
    items, why = fc.ml5_host_runtime_items(None)                                          # no reading: the libraries' figures, named
    assert set(items) == {fc.ML5_MX_BLAS_WS_ITEM} and why.startswith("no selftest reading") and "W8A16" in why   # no flashinfer GEMM
    monkeypatch.setenv("FLLIPER_ML5_MXFP8_ACT", "e4m3")                                   # the named W8A8 switch: its workspace too
    items, why = fc.ml5_host_runtime_items(None)
    assert set(items) == {fc.ML5_MX_GEMM_WS_ITEM, fc.ML5_MX_BLAS_WS_ITEM} and why.startswith("no selftest reading")


def test_a_reading_under_other_mxfp8_switches_is_not_booked(monkeypatch):
    _libs(monkeypatch, 40)
    stored = {"bytes": READING_B, "parts": "parts head=on gdp=off qat=on mtp=on", "libs": dict(LIBS_DEVICE)}
    items, why = fc.ml5_host_runtime_items(stored)
    assert set(items) == {fc.ML5_MX_BLAS_WS_ITEM}
    assert "gdp=off" in why and PARTS in why
    # nemochonk-1222: a reading of the W8A8 era (its parts line had no activations; its flashinfer workspace) is not booked under W8A16
    items, why = fc.ml5_host_runtime_items(dict(stored, parts="parts head=on gdp=on qat=on mtp=on"))
    assert set(items) == {fc.ML5_MX_BLAS_WS_ITEM} and "act=bf16" in why
    monkeypatch.setenv("FLLIPER_ML5_MXFP8", "0")                                          # no MXFP8 at all: nothing, reading or not
    assert fc.ml5_host_runtime_items(dict(stored, parts=PARTS))[0] == {}


def test_device_and_dry_plan_book_the_same_bytes_whatever_flashinfer(monkeypatch):
    monkeypatch.setenv("FLLIPER_ML5_MXFP8_ACT", "e4m3")                                   # the flashinfer workspace exists under W8A8 only
    stored = {"bytes": READING_B, "parts": PARTS_W8A8, "libs": dict(LIBS_DEVICE)}
    _libs(monkeypatch, 40)                                                                # the device: flashinfer 0.7.0
    dev_items, _ = fc.ml5_host_runtime_items(stored)
    dev_lib, _ = fc.ml5_host_runtime_items(None)
    _libs(monkeypatch, 32, dict(LIBS_DEVICE, flashinfer="0.6.14"))                        # the build box: flashinfer 0.6.14
    box_items, box_why = fc.ml5_host_runtime_items(stored)
    box_lib, _ = fc.ml5_host_runtime_items(None)
    assert box_items == dev_items                                                         # one store copy: the same bytes
    assert "flashinfer 0.7.0 -> 0.6.14" in box_why and "the reading stands" in box_why    # the moved version named
    assert sum(dev_lib.values()) - sum(box_lib.values()) == pytest.approx(8.0)            # without it: the K3⁵ 8 MiB (2 expert-layers)


# --- the profile reads the store under the ledger's own key ------------------------------------------------------------------------------
def _tiny_ml5(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file

    monkeypatch.setenv("FLLIPER_ML5_STATE", "pool")
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "..", "models", "nc_ref_nano_params.json")) as fh:
        params = json.load(fh)
    d = tmp_path / "ml5"
    d.mkdir()
    (d / "params.json").write_text(json.dumps(params))
    tensors = {"layers.0.attention.wq.weight": torch.zeros(8, 8, dtype=torch.bfloat16)}
    save_file(tensors, str(d / "consolidated-00001-of-00001.safetensors"))
    (d / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in tensors}}))
    return str(d)


def _inputs(model_dir, vram_ledger=None):
    return NS(model_dir=model_dir, budgets_mib=(32607, 20480, 20480, 16144, 16144), seats=8, gdn=None, posts=None, vram_ledger=vram_ledger,
              ring_seats=(8, 4), drafter="mtp")


def test_the_profile_reads_the_reading_under_the_ledgers_form_key(monkeypatch, tmp_path, _store):
    _libs(monkeypatch, 32, dict(LIBS_DEVICE, flashinfer="0.6.14"))
    inp = _inputs(_tiny_ml5(tmp_path, monkeypatch))
    key = fc._form_key_of(inp)
    assert key.endswith("/32607-20480-20480-16144-16144MiB/8seats") and len(key.split("/")[0]) == 16
    vl.update_card(key, 0, lambda e: e.update({vl.SELFTEST_WS_STORE_KEY: {"bytes": READING_B, "parts": PARTS, "libs": dict(LIBS_DEVICE)}}), path=_store)
    assert fc._stored_selftest_workspace_of(inp)["bytes"] == READING_B
    fc._ml5_plan_profile(inp)
    prof = fp.model_profile()
    # nemochonk-1222 (v100 d1): beside the MXFP8 reading the profile books the prefill indexer's persistent score buffer (its own item at load)
    sc_item, sc_mib, _ = fc.ml5_index_score_item()
    # nemochonk-1222 (v100 W8A16): and the prefill's unpack scratch (its own item at load; the real geometry: the dense FFN's 72 MiB)
    w16_item, w16_mib, _ = fc.ml5_w16_scratch_item(inp.model_dir)
    assert w16_mib == 72 and prof["host_runtime_items"][w16_item] == 72.0 and prof["host_item_phases"][w16_item] == "load"
    # nemochonk-1224: and the recordings of the MTP's rounds (test_formhp_recordings_book_1224)
    mx_items = {k: v for k, v in prof["host_runtime_items"].items() if k not in (sc_item, w16_item, fp.CXXLOOP_RECORD_MORE_ITEM)}
    assert mx_items == {fc.ML5_MX_WS_MEASURED_ITEM: pytest.approx(READING_B / MIB)}
    assert prof["host_runtime_items"].get(sc_item, 0.0) == float(sc_mib)
    assert "VRAM ledger's store" in prof["host_runtime_items_why"]
    items = fp.host_runtime_items_gib(NS(prefill_graph_pool_gib=0.0))
    assert items[fc.ML5_MX_WS_MEASURED_ITEM] * 1024 == pytest.approx(READING_B / MIB) and fc.ML5_MX_GEMM_WS_ITEM not in items
    # MUTANT: the ledger off for this plan -- no store read, the libraries' figures (this process: 32 MiB)
    assert fc._stored_selftest_workspace_of(_inputs(inp.model_dir, vram_ledger=False)) == {}
    fc._ml5_plan_profile(_inputs(inp.model_dir, vram_ledger=False))
    hri = fp.model_profile()["host_runtime_items"]
    assert fc.ML5_MX_GEMM_WS_ITEM not in hri and fc.ML5_MX_BLAS_WS_ITEM in hri             # W8A16: cuBLAS only
    monkeypatch.setenv("FLLIPER_ML5_MXFP8_ACT", "e4m3")
    fc._ml5_plan_profile(_inputs(inp.model_dir, vram_ledger=False))
    assert fp.model_profile()["host_runtime_items"][fc.ML5_MX_GEMM_WS_ITEM] == pytest.approx(32.0)
    monkeypatch.delenv("FLLIPER_ML5_MXFP8_ACT")
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER", "0")                                  # the ledger's Notaus: the same
    assert fc._stored_selftest_workspace_of(inp) == {}


def test_one_form_key_for_the_ledger_plan_and_the_profile(monkeypatch, tmp_path, _store):
    inp = _inputs(_tiny_ml5(tmp_path, monkeypatch))
    seen = {}
    monkeypatch.setattr(vl, "plan_ledger", lambda **kw: seen.update(kw) or "pl")
    assert fc._vram_ledger_for(NS(**dict(vars(inp), card_names=None, prefill_chunk_tokens=None, peer_ladder_rungs=0)), (0, 0, 0, 0, 0)) == "pl"
    assert seen["key"] == fc._form_key_of(inp)


# --- the libraries' versions in the plan's line ------------------------------------------------------------------------------------
def test_the_plan_line_names_the_libraries_versions(monkeypatch):
    import importlib.metadata as md

    have = {"flashinfer-python": "0.7.0", "torch": "2.11.0", "nvidia-cublas": "13.1.0.3", "triton": "3.6.0"}

    def _ver(name):
        if name in have:
            return have[name]
        raise md.PackageNotFoundError(name)

    monkeypatch.setattr(md, "version", _ver)
    libs = fc.plan_library_versions()
    assert [k for k in libs][:4] == ["flashinfer", "torch", "cuBLAS", "triton"] and "torch.cuda" in libs
    assert libs["flashinfer"] == "0.7.0" and libs["cuBLAS"] == "13.1.0.3"
    # k41b: torch by its own build identity, not by the distribution's metadata (production '2.11.0', the build box '2.11.0+cu130': one build)
    import torch

    assert libs["torch"] == f"{torch.__version__}@{str(getattr(torch.version, 'git_version', '') or '-')[:9]}"
    have["torch"] = "9.9.9"
    assert fc.plan_library_versions()["torch"] == libs["torch"]
    line = fc.plan_library_line(libs)
    assert line.startswith(fc.PLAN_LIBRARY_MARK + ": ") and "flashinfer=0.7.0" in line and "triton=3.6.0" in line
    del have["nvidia-cublas"]
    have["nvidia-cublas-cu12"] = "12.9.1.4"                                               # the cu12 wheel when no cu13 one is installed
    assert fc.plan_library_versions()["cuBLAS"] == "12.9.1.4"
    del have["triton"]
    assert fc.plan_library_versions()["triton"] == "-"


# --- the model's selftest hands its reading ------------------------------------------------------------------------------------------
def test_the_model_selftest_hands_its_reading_to_the_ledger(monkeypatch):
    from flliper.srt.models import mistral_large_5 as m5

    monkeypatch.setattr(m5._mx, "parts_line", lambda: PARTS)
    monkeypatch.setattr(fc, "plan_library_versions", lambda: dict(LIBS_DEVICE))
    txt = m5._note_selftest_workspace((1000 * MIB, 1100 * MIB, 2000 * MIB), (1000 * MIB + READING_B, 1300 * MIB, 2300 * MIB))
    assert f"{READING_B} B" in txt and vl._SELFTEST_WS["bytes"] == READING_B and vl._SELFTEST_WS["parts"] == PARTS
    vl._SELFTEST_WS.clear()
    assert m5._note_selftest_workspace(None, (1, 2, 3)) == "" and vl._SELFTEST_WS == {}   # not measured: nothing noted
