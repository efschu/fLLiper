# SPDX-License-Identifier: Apache-2.0
"""formhp-embedoffcard-1104 ON A CARD (D1): the tag-pool semantics the CPU tests cannot show. Runs in a GPU window only (skipped without CUDA).

The production order inside the memory saver's live 'weights' tag pool (a ``torch.cuda.MemPool``): build ``embed_tokens`` -> the seam moves the table to
pinned host RAM -> the model-level hc mixer cuts its two BF16 10240 x 320 weights (6553600 B each). Before the fix the freed table's segment stays
reserved in the live pool with the mixer's blocks at its front (230br: seg 1272971264 B, active 13107200, the free rest 1202 MiB). With the meta build
the pool never sees the table. Pinned, on a real card, at a production-shaped table (hidden 2560 BF16, 131072 rows = 640 MiB, so a test fits beside
other work):
  * REPRO (FLLIPER_FORMHP_EMBED_HOST_META_BUILD=0): the pool keeps an inactive part >= 90 % of the table in a segment that holds a live block;
  * FIX (default): no pinned inactive part >= 64 MiB in the pool, the pool's reserve is the mixer's alone; the placeholder sits on the card, the host table
    is pinned, the real UVA gather equals F.embedding of the host table bit for bit; the FEATURE-EFFECT line says build=meta.
Window budget: < 1.5 GiB on the card, a few seconds.
"""

from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from flliper.test.ci.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="stage-a-test-1")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not hasattr(torch.cuda, "MemPool"), reason="needs a card and torch.cuda.MemPool")

ROWS, HIDDEN = 131072, 2560
MIXER = (10240, 320)  # hc_count 4 x hidden 2560, hc_lowrank 320 (configs/qwen4_exp.py defaults)


@pytest.fixture(autouse=True)
def _state(tmp_path, monkeypatch):
    from flliper.srt import formhp_embed_host as eh

    monkeypatch.setenv("FLLIPER_FORMHP_EMBED_HOST_MARKER", str(tmp_path / "embed-host-off.json"))
    monkeypatch.delenv("FLLIPER_FORMHP_EMBED_HOST_RETRY", raising=False)
    eh.reset_for_tests()
    yield
    eh.reset_for_tests()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def _pool_pins(pool, min_mib=64):
    """(pinned inactive MiB, reserved MiB) of THIS pool's segments -- the vram-census rule (inactive >= min_mib beside a live block)."""
    pinned = reserved = 0
    for seg in torch.cuda.memory._snapshot()["segments"]:
        if tuple(seg.get("segment_pool_id", (0, 0))) != tuple(pool.id):
            continue
        total, active = int(seg["total_size"]), int(seg["active_size"])
        reserved += total
        if active > 0 and total - active >= min_mib * 2**20:
            pinned += total - active
    return pinned / 2**20, reserved / 2**20


def _build_in_tag_pool(monkeypatch, tag):
    """The production sequence inside a fresh tag pool: the real builder (fake module of production width), the seam, then the hc mixer's weights."""
    from flliper.srt import formhp_embed_host as eh
    from flliper.srt import formhp_heads as hh
    from flliper.srt.managers import pdflip_memory_saver as ms
    from flliper.srt.models import qwen4_exp as q4

    from test_formhp_embedhost_1102 import _FakeEmbed

    monkeypatch.setattr(q4, "VocabParallelEmbedding", lambda *a, **k: _FakeEmbed(rows=ROWS, hidden=HIDDEN, org=ROWS))
    monkeypatch.setattr(q4, "skip_on_worker", lambda *a, **k: None)
    monkeypatch.setattr(q4, "is_dp_attention_enabled", lambda: False)
    monkeypatch.setattr(q4, "vocab_is_unsharded", lambda: True)
    monkeypatch.setattr(hh, "host_only_heads_enabled", lambda: True)
    eh._PLAN.update(decided=True, nbytes=ROWS * HIDDEN * 2, reason="", facts={})
    cfg = types.SimpleNamespace(vocab_size=ROWS, hidden_size=HIDDEN, tie_word_embeddings=False)
    stub = types.SimpleNamespace(pp_group=types.SimpleNamespace(is_first_rank=True), _defer_embed=False, _embed_quant_config=None, is_nextn=False)
    pool = ms.tag_mem_pool(tag)
    assert pool is not None
    with torch.cuda.use_mem_pool(pool), torch.device(f"cuda:{torch.cuda.current_device()}"):
        emb = q4.Qwen4ExpModel._build_embed_tokens(stub, cfg, None, "model.language_model")
        down = torch.nn.Linear(MIXER[0], MIXER[1], bias=False, dtype=torch.bfloat16)
        up = torch.nn.Linear(MIXER[1], MIXER[0], bias=False, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    return pool, emb, (down, up)


def test_repro_the_card_build_leaves_the_table_segment_pinned_in_the_tag_pool(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_EMBED_HOST_META_BUILD", "0")
    pool, emb, keep = _build_in_tag_pool(monkeypatch, "embedoffcard_test_repro")
    torch.cuda.empty_cache()  # cannot reach a live private pool's segment
    pinned, reserved = _pool_pins(pool)
    table_mib = ROWS * HIDDEN * 2 / 2**20
    assert getattr(emb, "_embed_host_meta_built", None) is False
    assert pinned >= 0.9 * table_mib, (pinned, reserved, table_mib)
    del keep, emb


def test_the_meta_build_never_cuts_the_table_in_the_tag_pool_and_the_gather_is_exact(monkeypatch, caplog):
    from flliper.srt import formhp_embed_host as eh

    pool, emb, keep = _build_in_tag_pool(monkeypatch, "embedoffcard_test_fix")
    torch.cuda.empty_cache()
    pinned, reserved = _pool_pins(pool)
    mixer_mib = 2 * MIXER[0] * MIXER[1] * 2 / 2**20
    assert emb._embed_host_meta_built is True and emb.weight.is_cuda and tuple(emb.weight.shape) == (1, HIDDEN)
    assert pinned < 64 and reserved < mixer_mib + 64, (pinned, reserved)
    assert emb._embed_host.device.type == "cpu" and emb._embed_host.is_pinned()
    torch.manual_seed(1104)
    ckpt = torch.randn(ROWS, HIDDEN).to(torch.bfloat16)
    emb.weight.weight_loader(emb.weight, ckpt)
    emb.quant_method.process_weights_after_loading(emb)  # the real self-test through the UVA kernel (aborts on a mismatch)
    ids = torch.tensor([0, 1, 777, ROWS - 1, 4096, 65535], device="cuda")
    got = emb(ids).cpu()
    assert torch.equal(got.view(torch.int16), F.embedding(ids.cpu(), ckpt).view(torch.int16))
    with caplog.at_level("INFO"):
        line = eh.effect_after_load(emb)
    assert line is not None and "build=meta" in line
    del keep, emb
