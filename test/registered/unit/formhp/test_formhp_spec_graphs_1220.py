# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (v100 dfplan): the host's SPEC DECODE GRAPHS are booked per drafter variant -- measured, not Qwen's one 256 MiB.

Device 20.12. (tree c3e43e4749, Mistral Large 5, 8 seats), the captures of the speculative stage ("Capture ... CUDA graph end ... mem usage=X GB"):
mtp 0.15 + 0.08 + 0.12 GB, dflash2 block 4 / 8 / 16: target verify 0.15 / 0.22 / 0.36 + draft verify 0.95 / 1.24 / 1.62 GB. The plan booked 256 MiB
("draft verify graph") for every variant; the VRAM ledger named the rest at the capture ("phase=capture ... -> DEVIATION unbooked") and CHUNK-FIT paid
it out of the prefill -- d16: every chunk ONE row, "FORMHP-CHUNK-FIT rows=1 cap=4096 need=256 MiB avail=348 MiB (free 448 + cache 1329 - graph-private 915)".
Pinned:
  * ``ml5_spec_graphs_mib``: the measured key, linear between measured rows (seats x tokens), the last slope above, the smallest below, the window
    named, no verify tokens / no measurement = None (the table's seat rule stays);
  * the boot's plan profile hands the value as its "draft verify graph" item: ``host_post_pool_items_mib`` (pool budget, ledger capture entry) books it
    instead of the seat rule, and ``_measure_posts_ml5`` raises the host runtime lump by (measured - 256) -- the slot plan, the pool budget and the
    ledger take the SAME MiB off the card, the ledger's unnamed lump stays as it was;
  * MUTANT (no measurement, the code before): the lump and the item are Qwen's 256 again.
"""

from __future__ import annotations

import json
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

#: params.json of NemoChonk-Nano-95B-A7B (19.12.2026): the model the measurements were taken on
REAL_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
REAL_PARAMS = {
    "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288, "n_heads": 16, "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-05,
    "vocab_size": 262144, "tied_embeddings": False, "max_position_embeddings": 1048576, "nope": "nope", "yarn": None,
    "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "match_nope": True, "ssmax_scaling": False, "norm_eps": 1e-06,
            "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,"
                       "off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,"
                       "off,off,off,off,off", "fp8_indexer": True, "fp8_kv_cache": True},
    "moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1, "first_k_dense_replace": 0, "num_experts": 512, "num_experts_per_tok": 10,
            "num_expert_groups": 1, "num_expert_groups_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1,
            "expert_latent_dim": 768, "expert_latent_rms_norm": True, "shortcut_moe_pos1": True, "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": True, "router_bias_space": "score"},
    "mtp": {"n_layers": 1, "depth": 3, "is_moe": True, "nope": "nope", "shortcut_moe": True},
    "hybrid_layer_pattern": REAL_PATTERN, "layer_naming_convention": "megatron", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
    "unemb_logits_in_fp32": True,
    "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
    "residual": {"residual_discount": None, "wide_residual": {"num_residuals": 3, "wide_embedding": False, "write_init_scale": 0.01,
                                                              "retention": {"init": 0.999, "max_forget": 0.1}}},
    "converted": {"PackMxfp4RoutedExperts": True},
}


@pytest.fixture(autouse=True)
def _clean_profile(monkeypatch):
    monkeypatch.setenv("FLLIPER_ML5_STATE", "pool")
    fp.set_model_profile(None)
    yield
    fp.set_model_profile(None)


def _ml5_dir(tmp_path):
    """A Mistral Large 5 checkpoint the plan reads: the real params.json and a consolidated index of one small shard (the dense / head bytes do not
    matter here, only that the posts are the ML5 posts)."""
    from safetensors.torch import save_file
    import torch

    d = tmp_path / "ml5"
    d.mkdir()
    (d / "params.json").write_text(json.dumps(REAL_PARAMS))
    tensors = {"layers.0.attention.wq.weight": torch.zeros(8, 8, dtype=torch.bfloat16), "output.weight": torch.zeros(8, 8, dtype=torch.bfloat16)}
    save_file(tensors, str(d / "consolidated-00001-of-00001.safetensors"))
    (d / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in tensors}}))
    return str(d)


def _inputs(model_dir, drafter, seats=8, tokens=4):
    return types.SimpleNamespace(posts=None, model_dir=model_dir, drafter=drafter, seats=seats, ring_seats=(seats, tokens))


def _profile(monkeypatch, model_dir, drafter, seats=8, tokens=4):
    monkeypatch.setattr(fc, "_ml5_pool_checkpoint", lambda m: True)
    monkeypatch.setattr(fc, "_ml5_copy_ahead_gate", lambda: (True, "test"))
    fc._ml5_plan_profile(_inputs(model_dir, drafter, seats, tokens))
    return fp.model_profile()


# -- the measured table and its pricing --------------------------------------------------------------------------------------------------------
def test_every_measured_variant_is_its_device_measurement():
    """The four device boots of 20.12., each key its own captures' sum (GB x 1024, ceil)."""
    assert fc.ml5_spec_graphs_mib("mtp", 4, 8)[0] == 359                    # 0.15 + 0.08 + 0.12 GB
    assert fc.ml5_spec_graphs_mib("dflash2", 4, 8, 4096)[0] == 1127          # 0.15 + 0.95
    assert fc.ml5_spec_graphs_mib("dflash2", 8, 8, 4096)[0] == 1496          # 0.22 + 1.24
    assert fc.ml5_spec_graphs_mib("dflash2", 16, 8, 4096)[0] == 2028         # 0.36 + 1.62
    for k, t, s, w, m, ev in fc.ML5_SPEC_GRAPHS_MEASURED:
        assert "boot 20.12." in ev and "c3e43e4749" in ev and m > fp.DRAFT_VERIFY_GRAPH_MIB   # every variant held more than Qwen's 256
    mib, how = fc.ml5_spec_graphs_mib("dflash2", 16, 8, 4096)
    assert "measured for dflash2 16 tokens x 8 seats" in how and "0.36 + draft verify 1.62 GB" in how


def test_other_launches_are_priced_from_the_measured_rows_and_named():
    mib, how = fc.ml5_spec_graphs_mib("dflash2", 12, 8, 4096)                # 96 rows: between 64 (1496) and 128 (2028)
    assert mib == 1496 + (2028 - 1496) // 2 and "linear between the measured 64 rows (1496 MiB) and 128 rows (2028 MiB)" in how
    mib, how = fc.ml5_spec_graphs_mib("dflash2", 16, 16, 4096)               # 256 rows: above the measured range, the last segment's slope
    assert mib == 2028 + (2028 - 1496) * 2 and "slope of the last measured segment" in how
    mib, how = fc.ml5_spec_graphs_mib("dflash2", 2, 8, 4096)                 # 16 rows: below -- the smallest measurement, never under-booked
    assert mib == 1127 and "the smallest measurement" in how
    mib, how = fc.ml5_spec_graphs_mib("mtp", 4, 16)                          # one measured point: the table's growth per seat above 8
    assert mib == 359 + 8 * fp.DRAFT_VERIFY_GRAPH_PER_SEAT_ABOVE_8_MIB and "growth per seat above 8" in how
    mib, how = fc.ml5_spec_graphs_mib("dflash2", 8, 8, 8192)                 # another draft window: the measurement, NAMED
    assert mib == 1496 and "measured at draft window 4096, this boot runs 8192" in how
    assert fc.ml5_spec_graphs_mib("eagle3", 4, 8)[0] is None                  # no measurement for the drafter: the table's rule stays
    assert fc.ml5_spec_graphs_mib("dflash2", None, 8)[0] is None             # no verify tokens in the launch: nothing new
    assert fc.ml5_spec_graphs_mib("dflash2", 0, 8)[0] is None


# -- the draft vocabulary the boot has, against the one of the measured boots -----------------------------------------------------------------
@pytest.mark.parametrize("numbers,seats,tokens,more", [(65_792, 8, 4, 0), (50_000, 8, 4, 0), (65_793, 8, 4, 2), (94_528, 8, 4, 12), (94_528, 4, 4, 6), (131_072, 8, 4, 25)])
def test_a_longer_draft_vocabulary_is_booked_with_the_graphs(monkeypatch, tmp_path, numbers, seats, tokens, more):
    """Three buffers of seats x tokens rows, 4 bytes a number, and in every recording 8 bytes for each row that is read exactly beyond the 64 of the measured boots. MUTANTS: the 359 MiB stay whatever list ships --
    what it takes more is on no post / the rows kept beyond 64 are on none."""
    import numpy as np

    from flliper.srt.speculative import formhp_mtp_draft_vocab as dv

    asked = []
    monkeypatch.setattr(dv, "source", lambda vocab, hidden, model_dir="": asked.append((vocab, model_dir)) or ("the list", "shipped", None, {}))
    monkeypatch.setattr(dv, "load_ids", lambda path, vocab, verify=True, sha256=None: np.arange(numbers))
    monkeypatch.setattr(fc, "_ml5_experts_exl3", lambda: False)
    d = _ml5_dir(tmp_path)
    assert more == -(-(max(0, numbers - 65_792) * 4 * 3 + (64 if numbers > 65_792 else 0) * 8 * 64) * seats * tokens // 2**20)
    prof = _profile(monkeypatch, d, "mtp", seats=seats, tokens=tokens)
    assert asked == [(262144, d)] and prof["post_pool_items"]["draft verify graph"] == 359 + more
    assert (f"+ {more} MiB (a draft vocabulary of {numbers} numbers, 65792 in the measured boots" in prof["spec_graphs_how"]) == (more > 0) and str(359 + more) in prof["spec_graphs_how"]


def test_who_has_no_use_for_the_list_books_nothing_for_it(monkeypatch, tmp_path):
    from flliper.srt.speculative import formhp_mtp_draft_vocab as dv

    def nobody_asks(*a, **k):
        raise AssertionError("asked for a list")

    monkeypatch.setattr(dv, "source", nobody_asks)
    monkeypatch.setattr(fc, "_ml5_experts_exl3", lambda: False)
    d = _ml5_dir(tmp_path)
    assert fc.ml5_draft_list_mib(_inputs(d, "dflash2")) == (0, "no draft vocabulary")
    monkeypatch.setenv("FLLIPER_FORMHP_MTP_DRAFT_VOCAB", "0")
    assert fc.ml5_draft_list_mib(_inputs(d, "mtp")) == (0, "no draft vocabulary")
    monkeypatch.delenv("FLLIPER_FORMHP_MTP_DRAFT_VOCAB")
    monkeypatch.setattr(fc, "_ml5_experts_exl3", lambda: True)                 # (its draft head is packed)
    assert fc.ml5_draft_list_mib(_inputs(d, "mtp")) == (0, "no draft vocabulary")
    monkeypatch.undo()
    assert fc.ml5_draft_list_mib(_inputs(d, "mtp"))[0] == 0                    # a folder without the tokenizer the list was counted with: the head stays whole


def test_the_list_that_ships_for_the_nano_is_the_one_this_was_reckoned_for():
    from flliper.srt.speculative import formhp_mtp_draft_vocab as dv

    facts = {m["file"]: m for _p, m in dv.shipped_lists()}["tekken_v15_262144.bin"]
    assert facts["n_ids"] == 94_528 and dv.screen_bytes(facts["n_ids"], 3072) == 94_528 * 960      # 86.5 MiB in the drafter's post, 12 MiB with the graphs


# -- the real path: profile -> post-pool items (pool budget + ledger) and the plan's runtime lump ---------------------------------------------
#: nemochonk-1223: the window fork's side stream on top (formhp_construct.ml5_fork_graphs_mib): 370 instead of 359 MiB for MTP, 504 with both orders recorded; the DFlash
#: variants' measurements already hold it. main-1224: with EXL3 experts only -- the 95B's boots measured both orders of the fork inside their 359
@pytest.mark.parametrize("drafter,tokens,want,fork,exl3", [("dflash2", 4, 1127, "1", False), ("dflash2", 8, 1496, "1", False), ("dflash2", 16, 2028, "1", False), ("mtp", 4, 370, "1", True),
                                                           ("mtp", 4, 504, "ab", True), ("mtp", 4, 359, "0", True), ("mtp", 4, 359, "1", False), ("mtp", 4, 359, "ab", False)])
def test_the_profile_books_the_variants_graphs_in_the_post_pool_items(monkeypatch, tmp_path, drafter, tokens, want, fork, exl3):
    monkeypatch.setattr(fc, "_ml5_experts_exl3", lambda: exl3)
    monkeypatch.setenv("FLLIPER_ML5_WINDOW_FORK", fork)
    prof = _profile(monkeypatch, _ml5_dir(tmp_path), drafter, tokens=tokens)
    assert prof["post_pool_items"]["draft verify graph"] == want and str(want) in prof["spec_graphs_how"]
    monkeypatch.setattr(fp, "plan_seats", lambda: 8)
    items = fp.host_post_pool_items_mib()
    assert items["draft verify graph"] == want                               # the pool budget's post-pool reserve and the ledger's capture entry
    assert items["attention backends + workspaces"] == fc.ML5_POOL_POST_POOL_ITEMS_MIB["attention backends + workspaces"]   # the other items as before
    assert fp.host_post_pool_reserve_mib() >= want


def test_the_runtime_lump_grows_by_the_measured_graphs_above_the_tables_256(monkeypatch, tmp_path):
    md = _ml5_dir(tmp_path)
    base = fp.FormHPPosts.measured_formb(1.741)
    fp.set_model_profile(None)
    plain, _ = fc._measure_posts_ml5(base, md, 8, "dflash2")                 # no profile: the lump as before
    prof = _profile(monkeypatch, md, "dflash2", tokens=16)
    booked, _src = fc._measure_posts_ml5(base, md, 8, "dflash2")
    extra = (2028 - fp.HOST_POST_POOL_ITEMS_MIB["draft verify graph"]) / 1024.0
    k40 = sum(fc.ml5_host_runtime_items()[0].values()) / 1024.0                # nemochonk-1221 (k40): the profile's MXFP8 GEMM workspaces ride in the lump too
    k40 += fc.ml5_index_score_item()[1] / 1024.0                               # nemochonk-1222 (v100 d1): and the indexer's persistent score buffer
    k40 += fc.ml5_w16_scratch_item(md)[1] / 1024.0                             # nemochonk-1222 (v100 W8A16): and the prefill's unpack scratch
    assert prof["post_pool_items"]["draft verify graph"] == 2028
    assert booked.host_runtime_gib == pytest.approx(plain.host_runtime_gib + extra + k40, abs=1e-9)
    assert "1772 MiB spec decode graphs measured for this drafter above the table's 256 MiB draft verify graph" in booked.source_of("host_runtime_gib")[1]
    # the ledger's split: the named item grows by the same MiB as the lump -- its unnamed rest stays what it was
    monkeypatch.setattr(fp, "plan_seats", lambda: 8)
    named = sum(fp.host_runtime_items_gib(booked).values())
    with monkeypatch.context() as m:                                         # the same ML5 profile without a measurement: the seat rule's 256
        m.setattr(fc, "ML5_SPEC_GRAPHS_MEASURED", ())
        _profile(m, md, "dflash2", tokens=16)
        named_plain = sum(fp.host_runtime_items_gib(plain).values())
    assert named - named_plain == pytest.approx(extra, abs=1e-9)                   # both with the profile: the k40 items on both sides
    assert (booked.host_runtime_gib - named) == pytest.approx(plain.host_runtime_gib + k40 - named_plain, abs=1e-9)


def test_mutant_without_the_measurement_the_lump_and_the_item_are_qwens_256_again(monkeypatch, tmp_path):
    """The code before (no measured spec graphs): the profile carries no item, the seat rule books 256 and the lump does not move -- the device's
    +869 / +1031 / +1723 MiB at the capture stay unbooked."""
    md = _ml5_dir(tmp_path)
    base = fp.FormHPPosts.measured_formb(1.741)
    monkeypatch.setattr(fc, "ML5_SPEC_GRAPHS_MEASURED", ())
    prof = _profile(monkeypatch, md, "dflash2", tokens=16)
    assert "draft verify graph" not in prof["post_pool_items"]
    monkeypatch.setattr(fp, "plan_seats", lambda: 8)
    assert fp.host_post_pool_items_mib()["draft verify graph"] == fp.DRAFT_VERIFY_GRAPH_MIB == 256
    mutant, _ = fc._measure_posts_ml5(base, md, 8, "dflash2")
    fp.set_model_profile(None)
    plain, _ = fc._measure_posts_ml5(base, md, 8, "dflash2")
    k40 = sum(fc.ml5_host_runtime_items()[0].values()) / 1024.0                # nemochonk-1221 (k40): the profile's MXFP8 GEMM workspaces, not graphs
    k40 += fc.ml5_index_score_item()[1] / 1024.0                               # nemochonk-1222 (v100 d1): and the indexer's persistent score buffer
    k40 += fc.ml5_w16_scratch_item(md)[1] / 1024.0                             # nemochonk-1222 (v100 W8A16): and the prefill's unpack scratch
    assert mutant.host_runtime_gib == pytest.approx(plain.host_runtime_gib + k40, abs=1e-9)


def test_a_launch_without_verify_tokens_keeps_the_seat_rule(monkeypatch, tmp_path):
    prof = _profile(monkeypatch, _ml5_dir(tmp_path), "dflash2", tokens=None)
    assert "draft verify graph" not in prof["post_pool_items"] and "no verify tokens" in prof["spec_graphs_how"]
    monkeypatch.setattr(fp, "plan_seats", lambda: 16)
    assert fp.host_post_pool_items_mib()["draft verify graph"] == fp.draft_verify_graph_mib(16)
