# SPDX-License-Identifier: Apache-2.0
"""formhp-gs0-1110: a ZERO global scale never travels, lands or computes -- named refusal in the shared pack / gate way, every card.

Boot 7xc4d (10.11., d15fc67a6): V100 peers r3 / r4 named ``[v100ingest] exact global table GUARD layer 47 expert N: payload processed
globals [0, 0] != table [...]`` (7 + 9 of ~22 900 lands, layer 47 only, ``checksum_nacks=0``: the zeros stood in the packed row already),
and the live audit named ``FINDING peer1 layer=47 expert=490 home=124 ... scales=(0.0, 0.0, 0.0)`` -- a 3080 slot that computes with zero
weights. Every scale gate asked ``isfinite`` only (0.0 is finite); ``pack_rows_multi`` copied slot ``addr`` verbatim, and a negative
address (NO_SLOT / NO_ROW = -1; the cascade's own STANDBY-UNBACKED line named ``rows=[(-1, 200)]`` for layer 47) wraps to the LAST slot of
the block -- an unfilled spare, zeros -- in Python indexing.

Pinned (red before the guard, CPU only, one file, plain pytest, never -n):

* ``pack_rows_multi`` refuses a source slot whose processed global scale is 0 (``ZeroGlobalsError``, a ``ScaleNonfiniteError``: the
  cascade's drop path takes it), names row + slot; the boundary case of layer 47 (the block's last slot unfilled, 94 of 95) packs slot 93
  and refuses slot 94;
* a negative / out-of-range slot address is a named ``FormhpControlError`` in the pack and the scatter, never the last slot;
* the landing gates -- ``mailbox_rows_scale_gate`` (host rows), ``tensor_rows_scale_gate`` / ``_converted_gate`` (5090 slots, converted
  stacks), ``landed_scale_gate`` (3080 spare slots) -- refuse a zero word like a NaN one, and quarantine the expert;
* ``formhp_globals_guard`` (the standalone rule the V100 ingest takes over): ``bad_words`` / ``payload_bad_rows`` / ``fields_bad``;
* the switch ``FLLIPER_FORMHP_ZERO_GLOBALS_GUARD=0`` restores the old behaviour (so the mutant "guard gone" is red).
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_quarantine as fq  # noqa: E402
from flliper.srt.layers.moe import formhp_globals_guard as gg  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

import test_formhp_nanscale_1029 as nz  # noqa: E402  (a real Marlin block of E experts)

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

E = nz.E


@pytest.fixture(autouse=True, params=["engine", "python"])
def _paths(request, monkeypatch):
    """Both pack paths: the C++ engine (its CPU build) and the Python ``_foreach_copy_`` path."""
    monkeypatch.delenv(gg.ENV, raising=False)
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 0)
    fq.QUARANTINE.clear()
    if request.param == "engine":
        monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
        se.prepare(["cpu"], wait=True)
        assert ("cpu", -1) in se._ENGINES, se._FAILED
    else:
        monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "0")
    yield


def _rows(codec, n):
    st = sc._align(sc._HDR_BYTES + codec.nbytes, sc._SLOT_ALIGN)
    return torch.zeros((n, st), dtype=torch.uint8)


def _layer47_block(seed=47):
    """A real block whose LAST slot no write filled: processed gs13 / gs2 and every other field zero (a spare slot of the layer's arena,
    94 filled of 95 in the boundary case of the boot)."""
    blk = nz._block(seed)
    last = E - 1
    for f in sc.MARLIN_FIELDS:
        t = getattr(blk, f)
        t[last].zero_() if t.dtype != torch.float8_e4m3fn else t[last].view(torch.uint8).zero_()
    return blk


def test_pack_refuses_a_zero_global_source_slot_at_the_layer_end():
    blk = _layer47_block()
    codec = sc.MarlinPayloadCodec.from_block(blk)
    rows = _rows(codec, 2)
    sc.pack_rows_multi(codec, [(blk, E - 2, 0)], rows)   # the last FILLED slot (93 of 94) packs
    with pytest.raises(sc.ZeroGlobalsError, match=rf"slot {E - 1}"):   # the unfilled one (94) does not
        sc.pack_rows_multi(codec, [(blk, E - 2, 0), (blk, E - 1, 1)], rows)
    assert issubclass(sc.ZeroGlobalsError, sc.ScaleNonfiniteError)   # the cascade's drop path takes it


def test_pack_names_the_row_among_many_layers():
    good, bad = nz._block(11), _layer47_block()
    codec = sc.MarlinPayloadCodec.from_block(good)
    rows = _rows(codec, 4)
    items = [(good, 0, 0), (good, 3, 1), (bad, E - 1, 2), (good, 5, 3)]
    with pytest.raises(sc.ZeroGlobalsError, match=r"row 2"):
        sc.pack_rows_multi(codec, items, rows)


def test_pack_without_zero_globals_is_unchanged():
    blk = nz._block(3)
    codec = sc.MarlinPayloadCodec.from_block(blk)
    rows = _rows(codec, 3)
    sc.pack_rows_multi(codec, [(blk, i, i) for i in range(3)], rows)
    ref = _rows(codec, 3)
    sc._pack_block_rows_legacy(codec, blk, [0, 1, 2], ref)   # the kept legacy path: the same bytes, the guard changes none
    assert torch.equal(rows[:, sc._HDR_BYTES:], ref[:, sc._HDR_BYTES:])


@pytest.mark.parametrize("addr", [-1, E, E + 7])
def test_pack_and_scatter_refuse_an_address_outside_the_block(addr):
    """A -1 (NO_SLOT / NO_ROW) wrapped to the last slot in Python indexing; the engine rejected it into the Python path, which did not raise."""
    blk = _layer47_block()
    codec = sc.MarlinPayloadCodec.from_block(blk)
    rows = _rows(codec, 1)
    with pytest.raises(sc.FormhpControlError, match="outside"):
        sc.pack_rows_multi(codec, [(blk, addr, 0)], rows)
    full = nz._block(5)
    pr = _rows(codec, 1)
    sc.pack_rows_multi(codec, [(full, 1, 0)], pr)
    before = [t.clone() for t in (blk.w13, blk.gs13)]
    with pytest.raises(sc.FormhpControlError, match="outside"):
        sc.scatter_rows_multi(codec, [(blk, addr, 0)], pr)
    assert torch.equal(blk.w13, before[0]) and torch.equal(blk.gs13, before[1])   # nothing written to the last slot


def test_switch_off_restores_the_old_pack(monkeypatch):
    """The mutant "guard gone" (what the switch does) is exactly the old behaviour: the zero row packs, silently."""
    monkeypatch.setenv(gg.ENV, "0")
    blk = _layer47_block()
    codec = sc.MarlinPayloadCodec.from_block(blk)
    rows = _rows(codec, 1)
    sc.pack_rows_multi(codec, [(blk, E - 1, 0)], rows)   # no raise


def _packed_rows(n=3, zero=None, field="gs13"):
    blk = nz._block(1)
    codec = sc.MarlinPayloadCodec.from_block(blk)
    rows = torch.zeros((n, codec.nbytes), dtype=torch.uint8)
    for i in range(n):
        f = {k_: getattr(blk, k_)[i:i + 1] for k_ in sc.block_fields(blk)}
        codec.pack(f, (float("nan"), float("nan")), rows[i])
    if zero is not None:
        a, nb = codec.offsets[field]
        rows[zero, a:a + nb].zero_()
    return codec, rows


def _with_hdr(rows):
    """formhp-hdrgap-1111 (A3): a mailbox row is [header _HDR_BYTES | payload]; ``_packed_rows`` builds payload-only rows."""
    return torch.cat([torch.zeros((rows.shape[0], sc._HDR_BYTES), dtype=torch.uint8), rows], dim=1)



def test_mailbox_rows_gate_refuses_a_zero_global_in_host_memory():
    codec, rows = _packed_rows(3, zero=1, field="gs2")
    with pytest.raises(sc.ZeroGlobalsError, match="layer=47 expert=8 gs2"):
        sc.mailbox_rows_scale_gate(codec, _with_hdr(rows), ["layer=47 expert=7", "layer=47 expert=8", "layer=47 expert=9"], "DOWN mailbox")
    assert (47, 8) in fq.QUARANTINE and (47, 7) not in fq.QUARANTINE
    codec, rows = _packed_rows(3)
    sc.mailbox_rows_scale_gate(codec, _with_hdr(rows), ["a", "b", "c"], "ok")


def test_converted_and_5090_destination_gates_refuse_a_zero_global():
    fields, _exact = sc.ExpertLayoutMover("cpu", mode="gpu").cpu_to_marlin_stacked(nz._ggml_experts(3, 9))
    f = {k_: t.contiguous().clone() for k_, t in fields.items()}
    assert sc._converted_gate(f, [(47, 0, 20), (47, 1, 21), (47, 2, 22)], "conv") == 6
    f["gs13"].view(-1)[2] = 0.0
    with pytest.raises(sc.ZeroGlobalsError, match="layer=47 expert=22 cpu_row=2 gs13"):
        sc._converted_gate(f, [(47, 0, 20), (47, 1, 21), (47, 2, 22)], "conv")


def test_landed_gate_refuses_a_zero_global_in_a_3080_spare_slot():
    peers = {0: {47: nz._block(100)}, 1: {47: nz._block(110)}}
    lanes = sd.DirectLanes.in_process(peers)
    peers[0][47].gs13[6] = 0.0   # what the landing left in seat 0's slot 6 (expert 490 of the boot's finding)
    with pytest.raises(sc.ZeroGlobalsError, match="layer=47 expert=490 -> seat0:6"):
        sd.landed_scale_gate(lanes, [(0, 47, 31, 5), (0, 47, 490, 6), (1, 47, 35, 2)], torch.bfloat16, torch.device("cpu"), 7)
    assert (47, 490) in fq.QUARANTINE and (47, 31) not in fq.QUARANTINE
    assert sd.landed_scale_gate(lanes, [(0, 47, 31, 5), (1, 47, 35, 2)], torch.bfloat16, torch.device("cpu"), 8) == 4


def test_standalone_rule_for_the_v100_ingest():
    v = np.asarray([1e-4, 0.0, float("nan"), float("inf"), -0.0, 3e-5], dtype=np.float32)
    assert gg.bad_words(v).tolist() == [False, True, True, True, True, False]
    ok = {"gs13": torch.tensor([29872], dtype=torch.int16).view(torch.bfloat16), "gs2": torch.tensor([29601], dtype=torch.int16).view(torch.bfloat16)}
    assert gg.fields_bad(ok) == []
    zero = {"gs13": torch.zeros(1, dtype=torch.bfloat16), "gs2": ok["gs2"]}
    assert gg.fields_bad(zero) == [("gs13", 0.0)]
    assert gg.fields_bad({"w13": torch.zeros(2)}) == []   # a format without a global scale (INT4 g128): nothing to guard
    codec, rows = _packed_rows(3, zero=2, field="gs13")
    bad = gg.payload_bad_rows(rows.numpy(), codec.offsets, {f: codec.shapes[f][1] for f in gg.GLOBAL_FIELDS})
    assert [(i, f) for i, f, _v in bad] == [(2, "gs13")]
    assert gg.slot_range_error(95, 94) is None and "outside" in gg.slot_range_error(95, -1) and "outside" in gg.slot_range_error(95, 95)
