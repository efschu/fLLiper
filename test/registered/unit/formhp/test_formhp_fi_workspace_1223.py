"""pd-v100 1223: FlashInfer's float workspace on the 5090 serves the drafter's attention alone and takes the size its largest
plan needs -- the split rule of FlashInfer's own planner, replayed here for every number of sessions and every length of their lists --, and what a start asks for is what its plan books."""
from __future__ import annotations

import os
import random
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_plan as fp
from flliper.srt.environ import envs
from flliper.srt.layers.attention import flashinfer_backend as fb
from flliper.srt.layers.attention import flashinfer_workspace as fw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
MIB = 1 << 20
ITEM = "attention backends + workspaces"


def _plan(qo, kv, rows, q_heads, kv_heads, d, num_sm, window, per_group):
    """``PrefillSplitQOKVIndptr`` + the float part of ``PrefillPlan`` in graph mode, line by line (scheduler.cuh). ``per_group``: 0.7.0's buffers, one row a query row instead of one a packed row. -> (bytes, items)"""
    ceil = lambda a, b: -(-a // b)  # noqa: E731
    g, most, batch = q_heads // kv_heads, 2 * num_sm // kv_heads, len(qo)
    tile = 128 if (rows - batch + 1) * g > 64 and d <= 128 else 32
    tiles = ceil(rows * g, tile) + batch - 1
    packed, eff = [q * g for q in qo], [min(window + tile, k) for k in kv]
    count = lambda chunk: sum(ceil(p, tile) * ceil(max(k, 1), chunk) for p, k in zip(packed, eff))  # noqa: E731
    low, high, split = 128, max(128, max(eff)), False                                    # PrefillBinarySearchKVChunkSize: the smallest chunk that still fits the blocks
    if count(high) <= max(most, 1):
        while low < high:
            mid = (low + high) // 2
            if count(mid) > max(most, tiles):
                low = mid + 1
            else:
                high = mid
        split = True
    padded = max(most, tiles)
    items = count(low)
    assert items <= padded
    held = ceil(padded * tile, g) if per_group else padded * tile
    return (q_heads * held * (d + 1) * 4 if split else 0), items


def test_the_largest_pass_of_the_drafter_fits():
    """1..8 sessions of eight rows, their lists from empty to longer than the window, 170 SMs (the 5090): never more than the bound, and the bound is met."""
    need = fw.draft_need_bytes(8, 8, 32, 8, 128, 170)
    assert need == 32 * 42 * 128 * 129 * 4 + 32 and need < 96 * MIB
    rng, most = random.Random(1223), 0
    for n in range(1, 9):
        for _ in range(300):
            kv = [rng.choice((1, 9, 130, 700, 2056, 5000, rng.randrange(1, 2057))) for _ in range(n)]
            for per_group in (False, True):
                got, _ = _plan([8] * n, kv, 8 * n, 32, 8, 128, 170, 2047, per_group)
                assert got <= fw.prefill_split_bytes(8 * n, n, 32, 8, 128, 170) <= need
                most = max(most, got)
    assert need - 32 == most                                                             # a bound that is reached, not a guess with room
    assert fw.draft_need_bytes(16, 8, 32, 8, 128, 170) < 96 * MIB                        # sixteen seats too
    assert fw.draft_need_bytes(8, 8, 32, 8, 128, 340) > 96 * MIB                         # ... and it moves with the card


def _env(v):
    return envs.FLLIPER_FLASHINFER_WORKSPACE_SIZE.override(v)


def test_the_plan_books_what_the_start_asks_for():
    with _env(384 * MIB):
        assert fp.attention_backends_mib() == 530 == fp.host_post_pool_items_mib()[ITEM]
        before = fp.host_post_pool_items_mib()
    with _env(96 * MIB):
        assert fp.attention_backends_mib() == 242 == fp.host_post_pool_items_mib()[ITEM]
        now = fp.host_post_pool_items_mib()
        moved = {k: before[k] - now[k] for k in before if before[k] != now[k]}
        assert set(before) == set(now) and moved[ITEM] == 288                            # two levels of experts and a bit
        assert set(moved) <= {ITEM, fp.PDCONC_SIDE_ITEM} and set(moved.values()) == {288}   # ... and the same for the side lane's own workspace, where one is booked; nothing else moves
        fp.set_model_profile({"post_pool_items": {ITEM: 300}})                           # a model with a measured post of its own keeps it
        try:
            assert fp.host_post_pool_items_mib()[ITEM] == 300
        finally:
            fp.set_model_profile(None)


def test_the_experts_get_what_the_workspace_gives_back():
    """The runtime lump the plan takes off the card was measured WITH the 384 MiB: it shrinks with them, else a smaller item is only a larger unnamed rest (qwen's dry plan of start 14: 112 rows a layer
    before and after)."""
    lump, rest = [], []
    for mib in (384, 96):
        with _env(mib * MIB):
            p = fp.FormHPPosts.measured_formb(0.5)
            lump.append(p.host_runtime_gib * 1024)
            rest.append(lump[-1] - sum(fp.host_runtime_items_gib(p).values()) * 1024)
    side = 288 if fp.pdconc_side_mib() else 0
    assert lump[0] - lump[1] == pytest.approx(288 + side) and rest[0] == pytest.approx(rest[1], abs=0.01)


def _runner(solo=True):
    mc = SimpleNamespace(num_attention_heads=32, get_total_num_kv_heads=lambda: 8, head_dim=128)
    return SimpleNamespace(is_draft_worker=solo, is_draft_solo_host=solo, model_config=mc, device="cuda", server_args=SimpleNamespace(max_running_requests=8, speculative_num_draft_tokens=8))


@pytest.mark.parametrize("asked,ends", [(48 * MIB, 85 * MIB), (96 * MIB, 96 * MIB), (384 * MIB, 384 * MIB)])
def test_a_workspace_too_small_is_raised_before_it_is_made(monkeypatch, caplog, asked, ends):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setattr(fb, "_FORMHP_SOLO_DRAFT_HEADS_LOGGED", True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: SimpleNamespace(multi_processor_count=170))
    with _env(asked), envs.FLLIPER_FORMHP.override(True), caplog.at_level("INFO"):
        fb._workspace_covers_the_draft(_runner(solo=False))
        assert envs.FLLIPER_FLASHINFER_WORKSPACE_SIZE.get() == asked and not caplog.text  # another backend's size is not touched
        fb._workspace_covers_the_draft(_runner())
        assert envs.FLLIPER_FLASHINFER_WORKSPACE_SIZE.get() == ends
        assert ("raised" in caplog.text) == (ends != asked)
