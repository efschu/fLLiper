# SPDX-License-Identifier: Apache-2.0
"""formhp-p2pcheck-1028 -- the BAR1 swap lanes check what crossed the switch, bit-exact. CPU only.

Rig task #174: P2P over the PEX switch delivered wrong data without ACS redirect. A wrong expert in a 5090 or 3080 slot is
silently wrong output, so every N-th expert moved card to card is checked (FLLIPER_FORMHP_SWAP_P2P_CHECK_EVERY, default 16):

  * DOWN (5090 -> 3080 DOWN slot): the host reads the slot back over BAR1 after the fence and compares the bytes;
  * UP (3080 -> 5090): the 3080 writes a payload checksum (two int64 words + flag) into the slot header, the 5090 recomputes
    it before it lands;
  * a boot self-test writes random slot-sized rows into first / middle / last DOWN slot of every seat and reads them back.

A mismatch is never landed: DOWN rewrites the chunk once, UP re-reads the 3080's own slot over BAR1; then the lanes fall back
to the mailbox for every later plan (``disabled``; the plan tags its chosen pairs with the decision, so one job is never split).
A second mismatch raises (the cascade disables itself by name: placement frozen, no table flips).

MUTANT GUARD (danger direction: wrong weights landed silently): a persistently corrupting link raises and the block keeps its
old bytes; a single corrupted write is repaired before anything lands.
"""

from __future__ import annotations

import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt.formhp_placement import TIER_HOST, TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

from test_formhp_construct_nvfp4_wp11b import SyntheticNvfp4Source, _clone_marlin, make_boot  # noqa: E402


@pytest.fixture(scope="module")
def nv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p2pcheck")
    boot = make_boot(tmp)
    src = SyntheticNvfp4Source()
    gpu = {t: fc.MarlinArenas(fc.build_marlin_arenas(src, boot.tables, t)) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2)}
    return gpu


@pytest.fixture(autouse=True)
def _every(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK_EVERY", "1")


def _lanes(gpu, slots=4):
    blk = gpu[TIER_HOST].blocks[0]
    return sc.SwapBar1Lanes.in_process(sc.MarlinPayloadCodec.from_block(blk), slots), blk


def _flaky(lanes, times):
    """The link flips one payload byte of the next ``times`` writes (after they landed). formhp-putruns-1029: injected at the
    Python put, so these lanes take the Python put path (the native put_runs' check is pinned in test_formhp_putruns_1029)."""
    lanes.addr = None
    orig = lanes._put
    left = {"n": int(times)}

    def put(seat, off, src):
        orig(seat, off, src)
        if left["n"] > 0:
            left["n"] -= 1
            lanes.regions[seat][off + sc._HDR_BYTES + 5] ^= 0xFF

    lanes._put = put


def _bytes(b):
    return torch.cat([getattr(b, f).reshape(-1).view(torch.uint8) for f in sc.MARLIN_FIELDS if getattr(b, f, None) is not None])


# ------------------------------------------------------------------------------------------------------------------------------
def test_checksum_is_exact_and_position_sensitive():
    row = torch.randint(0, 256, (sc._HDR_BYTES + 4096,), dtype=torch.uint8)
    a = sc.payload_checksum_row(row, 4096)
    assert torch.equal(a, sc.payload_checksum_row(row.clone(), 4096))
    sw = row.clone()
    w = sw[sc._HDR_BYTES:].view(torch.int32)
    w[[3, 9]] = w[[9, 3]].clone()  # two words swapped: same plain sum, other weighted sum
    if not torch.equal(w[3], w[9]):
        assert not torch.equal(sc.payload_checksum_row(sw, 4096), a)
    z = row.clone()
    z[sc._HDR_BYTES + 100] ^= 1
    assert not torch.equal(sc.payload_checksum_row(z, 4096), a)
    h = row.clone()
    h[:sc._HDR_BYTES] = 7  # the header is not part of it
    assert torch.equal(sc.payload_checksum_row(h, 4096), a)


def test_selftest_passes_on_a_clean_link_and_names_a_corrupting_one(nv):
    lanes, _blk = _lanes(nv)
    assert lanes.selftest([0, 1], "cpu") == ""
    assert all(int(r.sum()) == 0 for r in lanes.regions)  # zeroed again: no 3080 ever reads a test row
    bad, _ = _lanes(nv)
    _flaky(bad, 1)
    why = bad.selftest([0, 1], "cpu")
    assert "seat 0" in why and "bytes differ" in why


def test_down_single_corrupt_write_is_rewritten_before_anything_lands(nv, caplog):
    lanes, blk = _lanes(nv)
    ref, _ = _lanes(nv)
    _flaky(lanes, 1)
    with caplog.at_level(logging.ERROR):
        lanes.put_block_run(1, 0, 9, 0, [10, 11, 12], blk, [3, 0, 2])
    ref.put_block_run(1, 0, 9, 0, [10, 11, 12], blk, [3, 0, 2])
    assert torch.equal(lanes.regions[1], ref.regions[1])  # the 3080's slots hold the right bytes
    assert lanes.check["mismatch"] == 1 and lanes.check["retry_ok"] == 1 and lanes.check["down_checked"] >= 3
    assert lanes.disabled.startswith("DOWN seat 1 job 9")
    assert "FORMHP-SWAP-P2P-CHECKSUM MISMATCH down seat=1 job=9 slots=[0]" in caplog.text
    assert sc._plan_bar(types_ns(bar=lanes)) is None  # later plans: the mailbox
    assert "fallback" in sc._bar_label(types_ns(bar=lanes))


def test_mutant_guard_down_persistent_corruption_raises(nv):
    lanes, blk = _lanes(nv)
    _flaky(lanes, 10**6)
    with pytest.raises(sc.FormhpControlError, match="rewrite over BAR1 mismatches too"):
        lanes.put_block_run(1, 0, 9, 0, [10, 11], blk, [3, 0])
    assert lanes.disabled


def test_down_sampling_every_nth(nv, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK_EVERY", "2")
    lanes, blk = _lanes(nv)
    lanes.put_block_run(0, 0, 3, 0, [1, 2, 3, 4], blk, [0, 1, 2, 3])
    assert lanes.check["down_checked"] == 2 and lanes.check["mismatch"] == 0 and lanes.disabled == ""
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK", "0")
    off, _ = _lanes(nv)
    off.put_block_run(0, 0, 3, 0, [1, 2], blk, [0, 1])
    assert off.check["down_checked"] == 0


def test_up_push_corruption_is_reread_from_the_3080_and_lands_exact(nv):
    gpu = nv
    lanes, blk = _lanes(gpu)
    lanes.in_process_up()
    lanes.put_own_run(0, 0, 5, 0, [7, 8], blk, [1, 3])  # the 3080 packs + marks (every=1)
    assert lanes.check["up_marked"] == 2
    lanes.push_up_rows(0, 0, 2)
    lanes.up_zone[lanes.up_offset(0, 1) + sc._HDR_BYTES + 11] ^= 0x5A  # the switch corrupted slot 1 on its way to the 5090
    z, w = _clone_marlin(gpu[TIER_HOST].blocks[1]), _clone_marlin(gpu[TIER_HOST].blocks[1])
    lanes.land_run(0, [0, 1], 5, 0, [7, 8], z, [0, 2])
    for a_src, a_dst in zip([1, 3], [0, 2]):
        sc.block_write(w, a_dst, sc.block_read(blk, a_src), sc.block_exact(blk, a_src))
    assert torch.equal(_bytes(z), _bytes(w))
    assert lanes.check["up_checked"] == 2 and lanes.check["mismatch"] == 1 and lanes.check["retry_ok"] == 1
    assert lanes.disabled.startswith("UP seat 0 job 5")


def test_mutant_guard_up_persistent_corruption_lands_nothing(nv):
    gpu = nv
    lanes, blk = _lanes(gpu)  # pull mode: the host reads the 3080's UP slots over BAR1
    lanes.put_own_run(0, 0, 5, 0, [7], blk, [1])
    lanes.regions[0][lanes.offset(sc.UP, 0) + sc._HDR_BYTES + 3] ^= 0x01  # the 3080's slot itself reads wrong
    z = _clone_marlin(gpu[TIER_HOST].blocks[1])
    before = _bytes(z).clone()
    with pytest.raises(sc.FormhpControlError, match="re-read over BAR1 mismatches too"):
        lanes.land_run(0, [0], 5, 0, [7], z, [0])
    assert torch.equal(_bytes(z), before) and lanes.disabled


def test_unmarked_up_slots_are_not_checked(nv, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK_EVERY", "0")
    lanes, blk = _lanes(nv)
    lanes.put_own_run(0, 0, 5, 0, [7], blk, [1])
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK_EVERY", "1")
    z = _clone_marlin(nv[TIER_HOST].blocks[1])
    lanes.land_run(0, [0], 5, 0, [7], z, [0])
    assert lanes.check["up_checked"] == 0 and lanes.check["mismatch"] == 0


def test_plan_tag_and_fallback_helpers():
    ch = sc._Chosen([1, 2])
    assert ch.bar_on is True and list(ch) == [1, 2]
    ch.bar_on = False
    assert sc._Chosen([]).bar_on is True  # the class default is untouched
    lanes = types_ns(slots=4, disabled="", label="bar1", check={})
    mb = types_ns(bar=lanes)
    assert sc._plan_bar(mb) is lanes and sc._plan_bar(types_ns(bar=None)) is None
    lanes.disabled = "DOWN seat 0 job 1: rewrite matched"
    assert sc._plan_bar(mb) is None and getattr(mb, "bar") is lanes  # in-flight jobs keep their lanes


def types_ns(**kw):
    import types

    return types.SimpleNamespace(**kw)
