# SPDX-License-Identifier: Apache-2.0
"""formhp-vision-lease (07.11., boots 230v5m and 230v5p): an image request the lease ENCODED reached
the forward and the forward asked the tower that is not there -- the whole server died, twice.

METAL (D log ``..._74a46282a6_1107_094350.D.log``):
  W102 PdFlipVisionStage SKIP rid=20536bc8 reason=image-cached covered=47360 image_end=25206   (images in the prefix)
  FORMHP-VISION-LEASE rid=96fbc189 ok=True items=1 ...  /  PDFLIP VISION-ROWS PUT items=1       (the lease encoded)
  #969 EXTENT n=159 reqs=[(20536bc8, 47488, 47568), (96fbc189, 0, 122)]                       (ONE forward, two image requests)
  mm_utils.py get_embedding_and_mask -> _get_chunked_prefill_embedding -> _get_chunked_embedding_by_item
           -> get_image_feature -> _require_visual: RuntimeError "image input reached a model whose vision tower was not built"
  (boot ``..._272b278638_1107_092901``: n=156 e363 alone 0..64 fine, n=157 e363 64..14016 + 8ef05 image-cached -> the same death)

THE BREAK. The lease hands its rows to the prefill as ``item.precomputed_embeddings`` (``attach_precomputed_embeddings``). Only
``mm_utils._get_precomputed_embedding`` read them, and that function serves ONLY a batch in which every request is fully
precomputed (a request without rows and more than one item -> ``return None``; with one item -> ``NotImplementedError``). A SKIPped
request (its images lie in the prefix) has no rows and needs none, so the mix "one leased request + one request whose images are
cached in the prefix" fell through to ``_get_chunked_prefill_embedding`` -> ``_get_chunked_embedding_by_item``, which looks at the
per-image cache and at ``pdflip_tail_rows`` but never at ``precomputed_embeddings``: the leased image was a "miss" -> the tower.

Pinned here: the repro and the forward taking the leased rows in every mix (the fix itself is 31ddc0f8b, the hotfix; these tests ran
red against 1a7a6a1ca), the flow from the stage's attach to the forward, the USED line, and the safety net (an item with no rows and no
tower aborts ONLY its request, by name, at the admission -- never the server).
"""
from __future__ import annotations

import inspect
import os
import types

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.managers import mm_utils  # noqa: E402
from flliper.srt.managers.schedule_batch import Modality, MultimodalDataItem  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="stage-a-pdflip-unit")

W = 32  # tower width stand-in


class NoTower(Exception):
    pass


def no_tower(items):
    # what qwen3_vl.get_image_feature does on the lease host (visual is None): _require_visual raises RuntimeError
    raise RuntimeError("image input reached a model whose vision tower was not built")


def _item(span, h, rows=None):
    """Inclusive offsets, like the scheduler's items; ``rows`` = what the lease attached (precomputed_embeddings)."""
    it = MultimodalDataItem(modality=Modality.IMAGE, hash=h, pad_value=h % (1 << 20) + 1000, offsets=[span])
    if rows is not None:
        it.precomputed_embeddings = rows
        it.feature = None
    return it


def _rows(n, seed=0):
    return torch.randn((n, W), generator=torch.Generator().manual_seed(seed))


@pytest.fixture(autouse=True)
def _cache():
    mm_utils.init_mm_embedding_cache(100 << 20)


def _embed(reqs, tower=no_tower):
    """reqs: list of (items, prefix_len, extend_len, ids|None). One batch through get_embedding_and_mask."""
    flat, sizes, offs, pre, ext, ids = [], [0], [], [], [], []
    for items, p, e, tokens in reqs:
        flat += items
        sizes.append(sizes[-1] + len(items))
        offs.append([o for it in items for o in it.offsets])
        pre.append(p)
        ext.append(e)
        t = torch.full((e,), 7, dtype=torch.long)
        for it in items:
            for s, en in it.offsets:
                lo, hi = max(s, p), min(en, p + e - 1)
                if lo <= hi:
                    t[lo - p:hi - p + 1] = it.pad_value
        ids.append(t)
    placeholder = torch.as_tensor([it.pad_value for it in flat])
    return mm_utils.get_embedding_and_mask(tower, flat, placeholder, torch.cat(ids), sizes, pre, ext, offs)


# ------------------------------------------------------------------------------------------------------ the repro
def test_repro_230v5p_leased_request_with_a_prefix_cached_multi_image_request_in_one_forward():
    """RED before the fix (RuntimeError from the tower). req A: two images, both inside its prefix (SKIP, no rows, no
    need); req B: one image the lease encoded, positions 5..14 of its first chunk."""
    a = [_item((10, 19), 1), _item((30, 39), 2)]
    r = _rows(10)
    b = [_item((5, 14), 3, rows=r)]
    emb, mask, _ = _embed([(a, 100, 12, None), (b, 0, 30, None)])
    assert emb.shape == (10, W) and torch.equal(emb, r)
    assert int(mask.sum()) == 10


def test_repro_230v5m_single_item_prefix_cached_request_used_to_raise_not_implemented():
    """The sibling of the repro: with ONE cached item the same mix raised NotImplementedError ('only some items are
    precomputed') -- the same death by another name."""
    a = [_item((10, 19), 1)]
    r = _rows(10, seed=1)
    b = [_item((5, 14), 3, rows=r)]
    emb, _, _ = _embed([(a, 100, 12, None), (b, 0, 30, None)])
    assert torch.equal(emb, r)


def test_leased_chunk_two_inside_the_image_next_to_a_cached_request():
    """Chunked prefill: the leased request's SECOND chunk starts inside its image; the neighbour is image-cached."""
    a = [_item((10, 19), 1), _item((30, 39), 2)]
    r = _rows(64, seed=2)
    b = [_item((0, 63), 3, rows=r)]
    emb, mask, _ = _embed([(b, 20, 44, None), (a, 100, 12, None)])
    assert torch.equal(emb, r[20:]) and int(mask.sum()) == 44


def test_two_leased_requests_and_a_cached_one_in_one_batch_keep_the_batch_order():
    r1, r2 = _rows(6, seed=3), _rows(8, seed=4)
    a = [_item((10, 19), 1), _item((30, 39), 2)]
    b1 = [_item((2, 7), 11, rows=r1)]
    b2 = [_item((1, 8), 12, rows=r2)]
    emb, mask, _ = _embed([(b1, 0, 10, None), (a, 100, 5, None), (b2, 0, 12, None)])
    assert torch.equal(emb, torch.cat([r1, r2])) and int(mask.sum()) == 14


def test_a_precomputed_request_whose_images_are_all_prefilled_next_to_a_leased_one_does_not_raise():
    """Guard (green before and after): a request whose rows are attached but whose chunk holds no image position
    yields an EMPTY chunk (``get_embedding_chunk``), which the concat takes -- the neighbour's rows still arrive."""
    done = [_item((0, 5), 21, rows=_rows(6, seed=5))]
    r = _rows(10, seed=6)
    b = [_item((5, 14), 3, rows=r)]
    emb, _, _ = _embed([(done, 50, 10, None), (b, 0, 30, None)])
    assert torch.equal(emb, r)


def test_all_precomputed_batch_is_unchanged_and_never_asks_the_tower():
    r1, r2 = _rows(6, seed=7), _rows(8, seed=8)
    emb, _, _ = _embed([([_item((2, 7), 11, rows=r1)], 0, 10, None), ([_item((1, 8), 12, rows=r2)], 0, 12, None)])
    assert torch.equal(emb, torch.cat([r1, r2]))


def test_per_item_path_takes_attached_rows_before_the_tower_and_the_cache():
    r = _rows(10, seed=9)
    it = _item((5, 14), 3, rows=r)
    out = mm_utils._get_chunked_embedding_by_item(no_tower, [it], [it.offsets[0]], 0, 30, torch.device("cpu"))
    assert torch.equal(out, r)


def test_a_request_with_a_wrong_row_count_is_not_silently_misaligned():
    """Rows that do not match the placeholder count are no rows: the item is a miss (the tower is asked, and the
    admission belt below refuses such a request before it gets here)."""
    it = _item((5, 14), 3, rows=_rows(9, seed=10))
    with pytest.raises(RuntimeError, match="vision tower was not built"):
        mm_utils._get_chunked_embedding_by_item(no_tower, [it], [it.offsets[0]], 0, 30, torch.device("cpu"))


# ------------------------------------------------------------------------------------------------ safety net
def _lease_sched(armed=True):
    return types.SimpleNamespace(_formhp_vision_lease=armed)


def _req(items, prefix=0, host=0, rid="r1"):
    return types.SimpleNamespace(
        rid=rid, prefix_indices=list(range(prefix)), host_hit_length=host,
        multimodal_inputs=types.SimpleNamespace(mm_items=items),
        time_stats=types.SimpleNamespace(trace_ctx=types.SimpleNamespace(abort=lambda **k: None)))


def test_belt_names_an_image_without_rows_and_without_a_tower():
    from flliper.srt.pdflip import vision_rank_runner as vrr

    msg = vrr.rows_missing(_lease_sched(), _req([_item((5, 14), 3)]))
    assert msg and vrr.W_ROWS_MISSING in msg and "r1" in msg


def test_belt_is_silent_for_rows_attached_cached_in_the_prefix_or_a_text_request():
    from flliper.srt.pdflip import vision_rank_runner as vrr
    from flliper.srt.pdflip import vision_row_store as vrs

    s = _lease_sched()
    assert vrr.rows_missing(s, _req([_item((5, 14), 3, rows=_rows(10))])) is None
    assert vrr.rows_missing(s, _req([_item((5, 14), 3)], prefix=15)) is None         # image inside the prefix (SKIP)
    assert vrr.rows_missing(s, _req([_item((5, 14), 3)], prefix=10, host=5)) is None  # prefix = device + host hit
    assert vrr.rows_missing(s, _req([])) is None
    d = _item((5, 14), 4)
    vrs.attach([d], [_rows(10)])                                                       # D-side tail rows
    assert vrr.rows_missing(s, _req([d])) is None
    c = _item((5, 14), 5)
    mm_utils.embedding_cache.set(5, mm_utils.EmbeddingResult(embedding=_rows(10)))     # the per-image cache
    assert vrr.rows_missing(s, _req([c])) is None


def test_belt_counts_rows_exactly_and_looks_past_the_prefix_only():
    from flliper.srt.pdflip import vision_rank_runner as vrr

    s = _lease_sched()
    assert vrr.rows_missing(s, _req([_item((5, 14), 3, rows=_rows(9))])) is not None        # wrong count
    two = [_item((5, 14), 3, rows=_rows(10)), _item((20, 29), 4)]
    assert vrr.rows_missing(s, _req(two)) is not None                                        # the second has none
    assert vrr.rows_missing(s, _req(two, prefix=30)) is None                                 # both inside the prefix
    assert vrr.rows_missing(s, _req(two, prefix=15)) is not None                             # the second reaches past


def test_belt_is_off_where_no_lease_is_armed():
    from flliper.srt.pdflip import vision_rank_runner as vrr

    assert vrr.rows_missing(_lease_sched(False), _req([_item((5, 14), 3)])) is None
    assert vrr.rows_missing(types.SimpleNamespace(), _req([_item((5, 14), 3)])) is None


def test_the_answer_aborts_only_that_request_by_name():
    from flliper.srt.managers.io_struct import AbortReq
    from flliper.srt.managers.scheduler import Scheduler

    sent = []
    bad, good = _req([_item((5, 14), 3)], rid="bad"), _req([], rid="good")
    h = types.SimpleNamespace(
        waiting_queue=[bad, good], tree_cache=None, enable_hicache_storage=False, enable_hierarchical_cache=False,
        ipc_channels=types.SimpleNamespace(send_to_tokenizer=types.SimpleNamespace(
            send_output=lambda out, r: sent.append(out))))
    Scheduler._formhp_answer_vision_rows_refusals(h, [bad], ["W102 PdFlipVisionStage ROWS-MISSING: rid=bad ..."])
    assert h.waiting_queue == [good]
    assert len(sent) == 1 and isinstance(sent[0], AbortReq) and sent[0].rid == "bad"
    assert "ROWS-MISSING" in sent[0].finished_reason["message"] and sent[0].finished_reason["type"] == "abort"


def test_the_belt_sits_in_the_admission_behind_the_skip_belt_and_its_answer_after_the_loop():
    from flliper.srt.managers.scheduler import Scheduler

    src = inspect.getsource(Scheduler._get_new_batch_prefill_raw)
    skip, belt = src.index("skip_still_covered(self, req)"), src.index("rows_missing(self, req)")
    assert skip < belt
    assert "_formhp_answer_vision_rows_refusals(_rows_refused" in src
    # the belt's refusal leaves the admission by `continue`, never by a raise
    seg = src[belt:belt + 700]
    assert "_rows_refused.append" in seg and "continue" in seg and "raise" not in seg


# ------------------------------------------------------------------------- the flow: lease encode -> forward
def test_flow_the_stage_attach_then_the_forward_takes_the_rows_in_a_mixed_batch():
    """The producer (``attach_precomputed_embeddings``, what ``run_rank_stage`` calls after the lease's encode) and the
    consumer (the forward's embed path) joined: pixels in, rows out of the stage, the forward scatters them without the
    tower even though a SKIPped request shares the batch."""
    from flliper.srt.planner.vision_stage_load import attach_precomputed_embeddings

    leased = _item((5, 14), 3)
    leased.feature = torch.zeros(40, 8)                     # the pixels the stage consumed
    rows = _rows(10, seed=11)
    assert attach_precomputed_embeddings([leased], [rows], expected_width=W) == 10
    assert leased.feature is None
    skipped = [_item((10, 19), 1), _item((30, 39), 2)]       # W102 SKIP: images inside the prefix, no rows
    emb, mask, _ = _embed([(skipped, 100, 12, None), ([leased], 0, 30, None)])
    assert torch.equal(emb, rows) and int(mask.sum()) == 10


def test_used_line_names_the_request_chunk_and_rows(caplog):
    import logging

    a = _item((5, 14), 3, rows=_rows(10, seed=12))
    b = _item((10, 19), 1)                                   # no rows: not counted
    fb = types.SimpleNamespace(
        rids=["leased", "text", "cached"],
        mm_inputs=[types.SimpleNamespace(mm_items=[a]), None, types.SimpleNamespace(mm_items=[b])],
        extend_prefix_lens_cpu=[0, 5, 100], extend_seq_lens_cpu=[30, 7, 12])
    with caplog.at_level(logging.INFO):
        mm_utils._note_precomputed_rows_used(fb)
    msgs = [r.getMessage() for r in caplog.records if "FORMHP-VISION-ROWS USED" in r.getMessage()]
    assert len(msgs) == 1 and "rid=leased" in msgs[0] and "rows=10" in msgs[0] and "chunk=[0,30)" in msgs[0]


def test_used_line_sits_after_the_embed_and_before_the_features_are_dropped():
    src = inspect.getsource(mm_utils.general_mm_embed_routine)
    assert src.index("_embed_mm_inputs_with_split(") < src.index("_note_precomputed_rows_used(forward_batch)") \
        < src.index("forward_batch.mm_inputs = None")
