# SPDX-License-Identifier: Apache-2.0
"""formhp-peerrows-merge-1130 (432): the field tails of a layer lent WHOLE are one contiguous range of the stage pool. Measured Z1E59 30.11.
(524k tokens, YaRN stage 3, both 3080): ``ARM step pools: OutOfMemoryError ... Tried to allocate 266.00 MiB`` although the pool held 5371 MiB."""

from __future__ import annotations

import torch

from flliper.srt import formhp_peer_rows as PR
from flliper.srt import formhp_pf2b_stagesvc as SV
from flliper.srt.layers.moe.formhp_swap_direct import LayerLayout, _align

MIB = 1 << 20
W13, W2 = 1843200, 921600 + 512          # bytes per expert row of the two fields (about 2.64 MiB a row; the second NOT a 4-KiB multiple: padding follows)
K_ROW = 530                              # the int8 K row of one QSA layer per token


def _layer(base: int, slots: int):
    off2 = _align(slots * W13)
    lay = LayerLayout(0, _align(off2 + slots * W2) + 4096, {"w13": (0, W13, slots), "w2": (off2, W2, slots)}, _align(off2 + slots * W2))
    return base, lay


def test_a_layer_lent_whole_is_one_range_and_holds_the_k_buffer_of_524k_tokens():
    geo = {5: _layer(1 << 30, 136)}
    per_field = PR.tail_ranges(geo, {5: (0, 0)}, merge=False)
    merged = PR.tail_ranges(geo, {5: (0, 0)}, merge=True)
    need = 525761 * K_ROW                 # 266 MiB
    assert len(per_field) == 2 and max(n for _b, n in per_field) < need       # what refused the ARM: no single field holds it
    assert len(merged) == 1 and merged[0][0] == 1 << 30 and merged[0][1] >= need
    base, lay = geo[5]
    assert merged[0][1] == lay.fields["w2"][0] + 136 * W2                      # from the first field's start to the last field's end, the padding inside
    assert merged[0][1] - sum(n for _b, n in per_field) < PR.MERGE_GAP         # the sum grows by the field padding only


def test_kept_rows_or_dense_views_keep_the_ranges_per_field():
    geo = {5: _layer(1 << 30, 136)}
    for v in ((40, 0), (0, 8), (3, 2), 17):
        assert PR.tail_ranges(geo, {5: v}, merge=True) == sorted(PR.tail_ranges(geo, {5: v}, merge=False))
        assert len(PR.tail_ranges(geo, {5: v}, merge=True)) == 2


def test_two_layers_are_never_one_range_and_the_switch_gives_the_old_ranges(monkeypatch):
    geo = {5: _layer(1 << 30, 136), 6: _layer((1 << 30) + (400 << 20), 136)}
    rs = PR.tail_ranges(geo, {5: (0, 0), 6: (0, 0)}, merge=True)
    assert len(rs) == 2 and rs[0][0] + rs[0][1] <= rs[1][0]
    monkeypatch.setenv(PR.MERGE_ENV, "0")
    assert len(PR.tail_ranges(geo, {5: (0, 0), 6: (0, 0)})) == 4
    monkeypatch.delenv(PR.MERGE_ENV)
    assert len(PR.tail_ranges(geo, {5: (0, 0), 6: (0, 0)})) == 2             # default ON


def test_the_largest_range_of_the_standing_lend(monkeypatch):
    geo = {5: _layer(1 << 30, 136), 9: _layer(1 << 31, 40)}
    lib = type("L", (), {"fhpr_total": lambda self: 1})()
    monkeypatch.setitem(PR._ST, "geo", geo)
    monkeypatch.setitem(PR._ST, "lent", {5: (0, 0), 9: (0, 30)})
    monkeypatch.setitem(PR._ST, "lib", None)
    assert PR.largest_range() == 0                                            # no allocator: nothing is known
    monkeypatch.setitem(PR._ST, "lib", lib)
    assert PR.largest_range() == PR.tail_ranges(geo, {5: (0, 0)})[0][1]
    monkeypatch.setitem(PR._ST, "lent", {})
    assert PR.largest_range() == 0


def test_tiny_fields_with_kept_rows_never_merge_across_rows_in_use():
    """The distance between two field ranges can be below the padding bound while it holds KEPT rows (a tiny field): only a layer lent whole merges."""
    lay = LayerLayout(0, 8192, {"a": (0, 100, 10), "b": (1024, 100, 10)}, 4096)
    geo = {1: (1 << 20, lay)}
    assert len(PR.tail_ranges(geo, {1: (2, 0)}, merge=True)) == 2
    assert len(PR.tail_ranges(geo, {1: (0, 1)}, merge=True)) == 2
    assert PR.tail_ranges(geo, {1: (0, 0)}, merge=True) == [(1 << 20, 1024 + 1000)]


def test_the_stage_names_a_k_buffer_that_fits_no_range_instead_of_running_into_the_pools_oom():
    big = 136 * (W13 + W2)
    assert SV.kv_piece_refusal(525761, (1, K_ROW), torch.uint8, big, 2) is None
    why = SV.kv_piece_refusal(788993, (1, K_ROW), torch.uint8, big, 2)          # 786k tokens: 399 MiB in one piece
    assert why is not None and "ONE piece" in why and f"{big // K_ROW} token rows fit" in why
    assert SV.kv_piece_refusal(788993, (1, K_ROW), torch.uint8, 0, 2) is None   # no geometry known: no check
    assert SV.kv_piece_refusal(788993, (1, K_ROW), torch.uint8, big, 0) is None # a GDN-only stage has no K buffer
    assert SV.kv_piece_refusal(1000, (4, 128), torch.bfloat16, 1 << 20, 1) is None and SV.kv_piece_refusal(2000, (4, 128), torch.bfloat16, 1 << 20, 1)


# ---- (438) formhp-born-adjacent-1201: two neighbouring layers lent whole are one range ----------------------------------------------------------
def _two(gap_alloc=True):
    b0, l0 = _layer(1 << 30, 136)
    full0 = ((l0.size + (2 << 20) - 1) // (2 << 20)) * (2 << 20)          # the allocation is rounded to the driver's 2 MiB
    b1 = b0 + full0 if gap_alloc else b0 + full0 + (64 << 20)
    _b, l1 = _layer(b1, 144)
    full1 = ((l1.size + (2 << 20) - 1) // (2 << 20)) * (2 << 20)
    return {5: (b0, l0), 6: (b1, l1)}, {5: full0, 6: full1}


def test_438_neighbours_lent_whole_are_one_range_that_holds_the_k_buffer_of_786k_and_of_1m_tokens():
    geo, alloc = _two()
    one = PR.tail_ranges(geo, {5: (0, 0), 6: (0, 0)}, alloc=alloc)
    assert len(one) == 1 and one[0][0] == geo[5][0]
    assert one[0][0] + one[0][1] == geo[6][0] + geo[6][1].fields["w2"][0] + 144 * W2      # to the end of the second layer's last field
    assert one[0][1] >= 811009 * K_ROW and one[0][1] >= 1073153 * K_ROW                  # 410 MiB and 543 MiB in one piece
    assert max(n for _b, n in PR.tail_ranges(geo, {5: (0, 0), 6: (0, 0)})) < 811009 * K_ROW   # without the allocation sizes: per layer, too small


def test_438_no_merge_when_not_back_to_back_or_not_whole_or_switched_off(monkeypatch):
    geo, alloc = _two(gap_alloc=False)
    assert len(PR.tail_ranges(geo, {5: (0, 0), 6: (0, 0)}, alloc=alloc)) == 2            # another allocation lies between
    geo, alloc = _two()
    assert len(PR.tail_ranges(geo, {5: (0, 0), 6: (0, 3)}, alloc=alloc)) == 3            # dense views in the second: its fields stay apart
    assert len(PR.tail_ranges(geo, {5: (2, 0), 6: (0, 0)}, alloc=alloc)) == 3            # kept rows in the first
    assert len(PR.tail_ranges(geo, {5: (0, 0), 6: (0, 0)}, alloc={5: alloc[5]})) == 1     # the second's size is not needed to append it
    assert len(PR.tail_ranges(geo, {5: (0, 0), 6: (0, 0)}, alloc={6: alloc[6]})) == 2     # the first's end is unknown: no merge
    monkeypatch.setenv(PR.MERGE_LAYERS_ENV, "0")
    assert len(PR.tail_ranges(geo, {5: (0, 0), 6: (0, 0)}, alloc=alloc)) == 2


def test_438_three_neighbours_chain_and_the_born_arena_asks_for_the_previous_end(monkeypatch):
    geo, alloc = _two()
    b2 = geo[6][0] + alloc[6]
    geo[7] = _layer(b2, 100)
    alloc[7] = ((geo[7][1].size + (2 << 20) - 1) // (2 << 20)) * (2 << 20)
    one = PR.tail_ranges(geo, {5: (0, 0), 6: (0, 0), 7: (0, 0)}, alloc=alloc)
    assert len(one) == 1 and one[0][1] > 900 * MIB
    from flliper.srt.layers.moe import formhp_swap_direct as SD

    asked = []

    class Cuda:
        def vmm_alloc(self, ordinal, size, hint=0):
            asked.append(int(hint))
            base = hint or (7 << 30)
            return base, 99, ((size + (2 << 20) - 1) // (2 << 20)) * (2 << 20)

    import flliper.srt.distributed.device_communicators.barlink_bar1 as bb
    import flliper.srt.distributed.device_communicators.barlink_user_region as ur

    monkeypatch.setattr(bb, "_Cuda", Cuda)
    monkeypatch.setattr(ur, "_CudaArrayView", lambda dptr, full, keep=None: torch.zeros(8, dtype=torch.uint8))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch, "as_tensor", lambda v, device=None: v)
    monkeypatch.setattr(SD, "_BORN_NEXT", {})
    h1, _ = SD._default_born_alloc(3 << 20)
    h2, _ = SD._default_born_alloc(5 << 20)
    assert asked == [0, h1[0] + h1[2]] and h2[0] == h1[0] + h1[2]                       # the second arena starts where the first ended
    monkeypatch.setenv(SD.BORN_ADJACENT_ENV, "0")
    SD._default_born_alloc(1 << 20)
    assert asked[-1] == 0


def test_439_register_born_reads_the_allocation_size_from_the_experts_module(monkeypatch, caplog):
    """Z1E66: 'born arenas: 0 of 47 neighbouring layer pairs lie back to back' -- the size was asked from the block, the arena sits on
    block.experts: no size was known, nothing merged."""
    import types

    geo, alloc = _two()
    blocks = []
    for o in (5, 6):
        base, lay = geo[o]
        arena = types.SimpleNamespace(handle=(base, 7, alloc[o]), layout=lay, buf=types.SimpleNamespace(data_ptr=lambda b=base: b))
        blocks.append((o, types.SimpleNamespace(experts=types.SimpleNamespace(_formhp_direct_arena=arena))))
    monkeypatch.setattr(PR, "enabled", lambda: True)
    monkeypatch.setattr(PR, "register_geometry", lambda g, tier, **kw: PR._ST.__setitem__("geo", dict(g)))
    from flliper.srt.layers.moe import formhp_swap_direct as SD

    monkeypatch.setattr(SD, "born_geometry", lambda ex, a: a.layout)
    with caplog.at_level("INFO"):
        PR.register_born(blocks, 1)
    assert PR._ST["alloc"] == {0: alloc[5], 1: alloc[6]}                       # keyed by the block's ordinal, like the geometry
    assert "1 of 1 neighbouring layer pairs lie back to back, allocation size known for 2 layer(s)" in caplog.text
    PR.reset_for_tests()


def test_439_the_stage_needs_k_and_v_of_every_qsa_layer_side_by_side(monkeypatch):
    """Z1E66 3080a: largest range 401 MiB, the first 398 MiB buffer fitted, the second raised the pool's OutOfMemoryError."""
    big = 401 * MIB
    assert SV.kv_piece_refusal(787905, (1, 528), torch.uint8, big, 2, lambda need: 1) and "4 pieces of 397 MiB" in SV.kv_piece_refusal(
        787905, (1, 528), torch.uint8, big, 2, lambda need: 1)
    assert SV.kv_piece_refusal(787905, (1, 528), torch.uint8, big, 2, lambda need: 4) is None
    assert SV.kv_piece_refusal(787905, (1, 528), torch.uint8, big, 2, lambda need: 0) is None      # unknown: no check
    assert SV.kv_piece_refusal(787905, (1, 528), torch.uint8, big, 2) is None                     # old callers
    geo, alloc = _two()
    monkeypatch.setitem(PR._ST, "geo", geo)
    monkeypatch.setitem(PR._ST, "lent", {5: (0, 0), 6: (0, 0)})
    monkeypatch.setitem(PR._ST, "lib", type("L", (), {"fhpr_total": lambda self: 1})())
    monkeypatch.setitem(PR._ST, "alloc", {})
    assert PR.pieces_that_fit(300 * MIB) == 2                                                       # one per layer
    monkeypatch.setitem(PR._ST, "alloc", alloc)
    assert PR.pieces_that_fit(398 * MIB) == 1 and PR.pieces_that_fit(300 * MIB) == 2 and PR.pieces_that_fit(200 * MIB) == 3   # one merged range


def test_440_every_arena_is_mapped_right_behind_the_previous_one_in_one_reserved_range(monkeypatch):
    """Z1E67: with the asked address alone 1-2 of 47 neighbouring layer pairs lay back to back."""
    from flliper.srt.layers.moe import formhp_swap_direct as SD

    calls = []

    class Cuda:
        def granularity(self, ordinal):
            return 2 << 20

        def vmm_reserve(self, ordinal, size):
            calls.append(("reserve", size))
            return 9 << 40, size

        def vmm_alloc_at(self, ordinal, size, addr):
            calls.append(("at", addr))
            return addr, 5, ((size + (2 << 20) - 1) // (2 << 20)) * (2 << 20)

        def vmm_alloc(self, ordinal, size, hint=0):
            calls.append(("own", hint))
            return (3 << 40) + len(calls), 6, ((size + (2 << 20) - 1) // (2 << 20)) * (2 << 20)

    monkeypatch.setattr(SD, "_BORN_REGION", {})
    monkeypatch.setattr(SD, "_BORN_NEXT", {})
    c = Cuda()
    a = SD._born_in_region(c, 0, 3 << 20)
    b = SD._born_in_region(c, 0, 5 << 20)
    assert a[0] == 9 << 40 and b[0] == a[0] + a[2] and b[2] == 6 << 20           # back to back, each rounded to the granule
    assert [k for k, _v in calls] == ["reserve", "at", "at"]                      # ONE reservation for the card
    monkeypatch.setenv(SD.BORN_REGION_ENV, "0")
    monkeypatch.setattr(SD, "_BORN_REGION", {})
    assert SD._born_in_region(c, 0, 1 << 20) is None                              # 0 GiB: own addresses, the caller's old way
    monkeypatch.delenv(SD.BORN_REGION_ENV)
    monkeypatch.setattr(SD, "_BORN_REGION", {0: [9 << 40, 4 << 20, 0]})
    assert SD._born_in_region(c, 0, 3 << 20) is not None and SD._born_in_region(c, 0, 3 << 20) is None   # the range is full: the old way
    assert SD._born_in_region(object(), 0, 1 << 20) is None                       # a wrapper without the calls
