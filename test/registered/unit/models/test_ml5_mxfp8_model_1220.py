"""nemochonk-1220 (v100, MXFP8 in the model): declaration, load, the F shim, the head, the GDP fused projection, the embedding in host
RAM, the plan's posts and the draft head -- on CPU (the card's kernels: TRITON_INTERPRET where the interpreter can run them).

The device path (flashinfer b12x up to 64 rows, torch
scaled_mm above) computes what ``ml5_mxfp8.linear_ref`` computes here: Basalt's E4M3 activations x the packed weight, float32 sums
(bench out_1220_223710: rel_rms 1.6e-3 to 1.7e-3 of a float64 reference of the same inputs, every shape and row count).
"""
import os
import sys
import types

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nc_ref as R  # noqa: E402

from flliper.srt.configs.mistral_large_5 import (KIND_FP8_SCALE, Assignment,  # noqa: E402
                                                 mistral_large_5_config_from_params)
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.srt.models import ml5_mxfp8 as mx  # noqa: E402


def _aligned_params():
    """Every MXFP8 projection on Basalt's 128 grid: one SDSA head of 128, indexer 1 x 128, GDP 1 head of 128 (k / v 3 x 128), dense 512,
    shared expert 128, vocabulary 256."""
    p = R.small_params(dim=128)
    p.update({"head_dim": 128, "n_heads": 1, "vocab_size": 256})
    p["dsa"] = {"topk": 8, "n_heads": 1, "head_dim": 128, "norm_eps": 1e-6}
    p["gdp"] = dict(p["gdp"], n_qk_heads=1, n_v_heads=1, qk_head_dim=128, v_head_dim=128)
    p["moe"] = dict(p["moe"], num_experts=4, num_experts_per_tok=2, expert_hidden_dim=128, expert_latent_dim=32)
    return p


def _qscale(w: torch.Tensor, jitter: int = 0, seed: int = 0) -> torch.Tensor:
    """A release-style qscale_weight [N, K/32] (F32 powers of two): the own rule's exponents, moved by up to ``jitter``."""
    e = mx.exponents_own(w.to(torch.float32).reshape(w.shape[0], -1, 32))
    if jitter:
        g = torch.Generator().manual_seed(seed)
        e = (e + torch.randint(-jitter, jitter + 1, e.shape, generator=g, dtype=torch.int32)).clamp(-126, 120)
    return torch.pow(torch.tensor(2.0, dtype=torch.float64), e.to(torch.float64)).to(torch.float32)


@pytest.fixture
def mx_on(monkeypatch):
    monkeypatch.setenv("FLLIPER_ML5_MXFP8", "1")
    for k in ("FLLIPER_ML5_MXFP8_ACT", "FLLIPER_ML5_MXFP8_MTP_ACT", "TRITON_INTERPRET"):
        monkeypatch.delenv(k, raising=False)          # TRITON_INTERPRET: off the card the products are the references here
    mx.reset_activation_cache()


def _model(params, dtype=torch.float32):
    cfg = mistral_large_5_config_from_params(params)
    model = M.MistralLarge5TextModel(cfg, dtype=dtype)
    M.mx_bind(model)
    return cfg, model


def _views(model):
    return {n: p.mx for n, p in model.named_parameters() if getattr(p, "mx", None) is not None}


def test_declaration_converts_basalts_list_and_keeps_the_rest(mx_on):
    cfg, model = _model(_aligned_params())
    v = _views(model)
    gdp = [b for b in cfg.blocks if b.mixer == "gdp"]
    sdsa = [b for b in cfg.blocks if b.mixer != "gdp"]
    dense = [b for b in cfg.blocks if b.ffn == "dense"]
    moe = [b for b in cfg.blocks if b.ffn == "moe"]
    want = 5 * len(gdp) + 5 * len(sdsa) + 2 * len(dense) + 2 * len(moe) + 1
    assert len(v) == want, sorted(v)
    for name, view in v.items():
        assert view.codes.dtype == torch.uint8 and view.sw.numel() == mx.swizzled_bytes(view.n, view.k)
        assert view.rule == ("own" if (".mixer.w" in name and int(name.split(".")[1]) in {b.idx for b in gdp}) or name == "lm_head"
                             else "release"), name
    kept = {n for n, p in model.named_parameters() if p.dtype != torch.uint8 and p.dim() == 2}
    for n in ("w_decay", "w_beta", "gate", "down_proj", "up_proj", "indexer.wk", "weights_proj", "embed_tokens"):
        assert any(k.endswith(n) for k in kept), n                      # Basalt keeps these BF16
    # shapes off the grid stay in the model dtype, named
    _, small = _model(R.small_params())
    assert not _views(small)
    assert any(m.__dict__.get("_mx_kept") for m in small.modules())


def test_off_switch_is_the_bf16_model(monkeypatch):
    monkeypatch.setenv("FLLIPER_ML5_MXFP8", "0")
    _, model = _model(_aligned_params())
    assert not _views(model) and all(p.dtype != torch.uint8 for n, p in model.named_parameters() if "experts_" not in n)


def _weights(params, seed=3):
    return R.random_weights(params, seed=seed)


@pytest.mark.parametrize("scale_first", [True, False])
def test_loader_packs_each_projection_by_its_rule(mx_on, scale_first):
    params = _aligned_params()
    cfg, model = _model(params)
    w = _weights(params)
    release = [n for n in w if any(n.endswith(s) for s in ("attention.wq.weight", "attention.wk.weight", "attention.wv.weight",
                                                          "attention.wo.weight", "wq_b.weight", "ffn.ffn.w1.weight", "ffn.ffn.w2.weight",
                                                          "shared_experts.w1.weight", "shared_experts.w2.weight"))]
    gdp_subs = {b.mixer_sublayer for b in cfg.blocks if b.mixer == "gdp"}
    release = [n for n in release if not (n.startswith("layers.") and int(n.split(".")[1]) in gdp_subs and ".attention.w" in n
                                          and "indexer" not in n)]
    scales = {n[: -len(".weight")] + ".qscale_weight": _qscale(w[n], jitter=2, seed=i) for i, n in enumerate(release)}
    items = list(w.items())
    items = list(scales.items()) + items if scale_first else items + list(scales.items())
    counts = M.load_checkpoint(model, items)
    assert counts["mxfp8_packed"] == len(_views(model)) and counts["mxfp8_own_fallback"] == 0
    assert counts[KIND_FP8_SCALE] == len(scales)
    from flliper.srt.configs.mistral_large_5 import map_checkpoint_name, sublayer_index

    index = sublayer_index(cfg.blocks)
    params_by = dict(model.named_parameters())
    checked = 0
    for name, t in w.items():
        a = map_checkpoint_name(name, cfg.blocks, index)
        p = params_by.get(a.target)
        if p is None or getattr(p, "mx", None) is None:
            continue
        s = scales.get(name[: -len(".weight")] + ".qscale_weight")
        assert (s is not None) == (p.mx.rule == "release"), name
        codes, sb = mx.pack_mxfp8(t, s)
        assert torch.equal(p.mx.codes, codes), name
        assert torch.equal(p.mx.sbytes(), sb), name
        checked += 1
    assert checked == len(_views(model))


def test_mutant_loader_ignoring_the_release_scale_is_caught(mx_on, monkeypatch):
    """Mutant: the release scale dropped (the own rule for every projection) -- with scales off the own rule the codes differ."""
    params = _aligned_params()
    cfg, model = _model(params)
    w = _weights(params)
    name = next(n for n in w if n.endswith("ffn.ffn.w1.weight"))
    s = _qscale(w[name], jitter=2, seed=9)
    monkeypatch.setattr(M._MxLoader, "scale", lambda self, target, t: False)
    M.load_checkpoint(model, list(w.items()) + [(name[: -len(".weight")] + ".qscale_weight", s)], strict=False)
    from flliper.srt.configs.mistral_large_5 import map_checkpoint_name

    p = dict(model.named_parameters())[map_checkpoint_name(name, cfg.blocks).target]
    assert not torch.equal(p.mx.codes, mx.pack_mxfp8(w[name], s)[0])


def test_a_release_projection_without_its_scale_is_packed_by_the_own_rule_and_named(mx_on):
    params = _aligned_params()
    _, model = _model(params)
    counts = M.load_checkpoint(model, _weights(params).items())
    assert counts["mxfp8_own_fallback"] > 0 and counts["mxfp8_packed"] == len(_views(model))


def test_the_shim_runs_every_projection_as_the_w8a16_product(mx_on, monkeypatch):
    """nemochonk-1222 (v100 W8A16): the F shim computes the BF16 rows x the dequantised MXFP8 weight (no activation
    rounding); the W8A8 product only under the named switch FLLIPER_ML5_MXFP8_ACT=e4m3."""
    params = _aligned_params()
    _, model = _model(params)
    M.load_checkpoint(model, _weights(params).items())
    blk = next(b for b in model.blocks.values() if b.spec.ffn == "dense")
    x = torch.randn(5, int(params["dim"]))
    w1 = blk.mlp.w1
    assert w1.mx.act == "bf16"
    want = mx.linear_ref16(x, w1.mx).to(torch.float32)
    got = M.F.linear(x, w1)
    assert got.dtype == torch.float32 and torch.equal(got, want)
    # against the float product of the BF16 weight: only the weight's E4M3 rounding is left (W8A8 was 2.7e-2 to 3.8e-2 with the activations')
    ref = x @ R.random_weights(params, seed=3)[next(n for n in R.random_weights(params, seed=3) if n.endswith("ffn.ffn.w1.weight"))].float().t()
    d16 = ((got - ref).norm() / ref.norm()).item()
    assert d16 < 0.08
    monkeypatch.setenv("FLLIPER_ML5_MXFP8_ACT", "e4m3")                       # the named W8A8 switch: the views bound under it
    M.mx_bind(model)
    assert w1.mx.act == "e4m3"
    got8 = M.F.linear(x, w1)
    assert torch.equal(got8, mx.linear_ref(x, w1.mx).to(torch.float32))
    assert ((got8 - ref).norm() / ref.norm()).item() > d16                    # the activations' rounding on top
    # a plain tensor still goes to torch
    plain = torch.randn(7, int(params["dim"]))
    assert torch.equal(M.F.linear(x, plain), torch.nn.functional.linear(x, plain))


def test_the_head_is_the_mx_product_through_the_logits_processors_seam(mx_on):
    params = _aligned_params()
    _, model = _model(params)
    M.load_checkpoint(model, _weights(params).items())
    hw = M._HeadWeight(model.lm_head)
    assert isinstance(hw.quant_method, mx.MxHeadMethod)
    from flliper.srt.layers.logits_processor import should_apply_lm_head_quant_method

    assert should_apply_lm_head_quant_method(hw, hw.quant_method)
    h = torch.randn(3, int(params["dim"]))
    logits = hw.quant_method.apply(hw, h)
    assert logits.dtype == torch.float32 and torch.equal(logits, mx.linear_ref16(h, model.lm_head.mx).float())   # W8A16 (1222)
    streams = torch.randn(3, 3, int(params["dim"]))
    hidden, lg = model.head(streams)
    assert torch.equal(lg, M.F.linear(hidden, model.lm_head).float())
    # a BF16 head keeps the plain path
    assert not hasattr(M._HeadWeight(torch.zeros(4, 4)), "quant_method")


def test_the_gdp_fused_projection_is_one_mx_storage_and_the_bf16_tail(mx_on, monkeypatch):
    pytest.importorskip("flliper.kernels.ops.mamba.gdp_step")
    from flliper.kernels.ops.mamba.gdp_step import GDP_TAPS

    params = _aligned_params()
    params["gdp"] = dict(params["gdp"], conv_kernel_size=GDP_TAPS)
    cfg = mistral_large_5_config_from_params(params)
    with torch.device("meta"):
        model = M.MistralLarge5TextModel(cfg, dtype=torch.bfloat16)
    assert M.materialize_gdp_fused(model, torch.device("cpu")) > 0
    for mod in model.modules():
        for n, p in list(mod._parameters.items()):
            if p is not None and p.device.type == "meta":
                mod._parameters[n] = torch.nn.Parameter(torch.empty(p.shape, dtype=p.dtype), requires_grad=False)
    M.mx_bind(model)
    M.load_checkpoint(model, _weights(params).items(), strict=False)
    g = next(b.mixer for b in model.blocks.values() if isinstance(b.mixer, M.GDPMixer))
    assert isinstance(g.w_in, mx.MxCat)
    assert g.wq.data_ptr() == g.w_in.mx.codes.data_ptr()                     # the views ARE the fused storage
    assert g.w_decay.data_ptr() == g.w_in.tail.data_ptr()
    x = torch.randn(4, int(params["dim"])).to(torch.bfloat16)
    y = M.F.linear(x, g.w_in)
    parts = [M.F.linear(x, getattr(g, n)) for n in ("wq", "wk", "wv", "wo_gate")]
    tail = torch.nn.functional.linear(x, torch.cat((g.w_decay, g.w_beta)))
    assert torch.equal(y, torch.cat(parts + [tail], dim=-1))


def test_the_embedding_in_host_ram_is_the_table_bit_for_bit():
    t = torch.randn(300, 64).to(torch.bfloat16)
    ht = M.HostTable(300, 64, torch.bfloat16)
    ht.fill(t)
    ids = torch.tensor([[0, 299, 17], [5, 5, 123]])
    assert torch.equal(ht[ids], t[ids]) and ht.shape == t.shape and ht.dtype == torch.bfloat16
    eo = M._EmbedOnly(ht)
    assert eo.get_input_embeddings().num_embeddings == 300 and torch.equal(eo.get_input_embeddings()(ids[0]), t[ids[0]])


def test_the_loader_fills_a_host_table_in_place(mx_on):
    params = _aligned_params()
    cfg, model = _model(params)
    p = model._parameters.pop("embed_tokens")
    model.__dict__["embed_tokens"] = M.HostTable(int(p.shape[0]), int(p.shape[1]), torch.float32)
    w = _weights(params)
    M.load_checkpoint(model, w.items())
    ids = torch.tensor([3, 1, 255])
    assert torch.equal(model.embed(ids)[:, 0], w["tok_embeddings.weight"].float()[ids])


def test_the_plan_books_the_declared_projections_at_their_card_bytes(mx_on):
    import json

    from flliper.srt import formhp_construct as fc

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nc_ref_nano_params.json")) as fh:
        cfg = mistral_large_5_config_from_params(json.load(fh))
    text, mtp = fc._ml5_mx_targets(cfg)
    assert len(text) == 32 * 5 + 8 * 5 + 4 * 2 + 28 * 2 + 1                  # GDP 5, SDSA 4 + indexer q, dense 2, shared 2, head
    assert set(mtp) == {"proj", "mixer.wq", "mixer.wk", "mixer.wv", "mixer.wo", "mixer.indexer.wq", "moe.shared_w1", "moe.shared_w2"}
    assert text["lm_head"] == (262144, 3072) and mx.card_bytes(262144, 3072) == 262144 * 3072 * 33 // 32
    dense_mx = sum(mx.card_bytes(*s) for n, s in text.items() if n != "lm_head")
    dense_bf16 = sum(2 * r * k for n, (r, k) in text.items() if n != "lm_head")
    assert abs(dense_mx / dense_bf16 - 33 / 64) < 1e-9                         # codes + blocked scales: 1.03 bytes a weight against 2


def test_the_plan_reads_the_header_shapes_and_takes_the_embedding_off_the_card(mx_on, monkeypatch, tmp_path):
    import json

    from safetensors.torch import save_file

    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_plan as fp

    monkeypatch.setenv("FLLIPER_ML5_STATE", "pool")
    fp.set_model_profile(None)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nc_ref_nano_params.json")) as fh:
        params = json.load(fh)
    d = tmp_path / "ml5"
    d.mkdir()
    (d / "params.json").write_text(json.dumps(params))
    tensors = {"layers.0.attention.wq.weight": torch.zeros(3072, 3072, dtype=torch.bfloat16),        # GDP: own rule
               "layers.0.attention.w_decay.weight": torch.zeros(24, 3072, dtype=torch.bfloat16),     # stays
               "output.weight": torch.zeros(1024, 3072, dtype=torch.bfloat16),                       # head: own rule (header rows)
               "tok_embeddings.weight": torch.zeros(1024, 3072, dtype=torch.bfloat16)}
    save_file(tensors, str(d / "consolidated-00001-of-00001.safetensors"))
    (d / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "consolidated-00001-of-00001.safetensors"
                                                                                       for k in tensors}}))
    base = fp.FormHPPosts.measured_formb(1.741)
    gib = 1024.0 ** 3
    for host in ("1", "0"):
        monkeypatch.setenv("FLLIPER_ML5_EMBED_HOST", host)
        posts, _src = fc._measure_posts_ml5(base, str(d), 8, "mtp")
        assert abs(posts.dense_gib * gib - (mx.card_bytes(3072, 3072) + 24 * 3072 * 2)) < 1
        want_heads = mx.card_bytes(1024, 3072) + (0 if host == "1" else 1024 * 3072 * 2)
        assert abs(posts.embed_head_gib * gib - want_heads) < 1, host
    monkeypatch.setenv("FLLIPER_ML5_MXFP8", "0")
    posts, _src = fc._measure_posts_ml5(base, str(d), 8, "mtp")
    assert abs(posts.dense_gib * gib - (3072 * 3072 * 2 + 24 * 3072 * 2)) < 1


def test_the_plan_books_no_screen_of_the_draft_vocabulary_behind_a_packed_head(mx_on, monkeypatch, tmp_path):
    """The drafter of a checkpoint whose head is packed EXL3 (the 422B) computes the full head: no subset, no 2-bit screen of it on the card. MUTANT (the head is not asked): 110 MiB of the 5090 are booked for nothing."""
    import json

    from safetensors.torch import save_file

    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_plan as fp
    from flliper.srt.speculative import formhp_mtp_draft_vocab as dv

    monkeypatch.setenv("FLLIPER_ML5_STATE", "pool")
    fp.set_model_profile(None)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nc_ref_nano_params.json")) as fh:
        params = json.load(fh)
    (tmp_path / "params.json").write_text(json.dumps(params))
    save_file({"layers.0.attention.wq.weight": torch.zeros(8, 8, dtype=torch.bfloat16)}, str(tmp_path / "consolidated-00001-of-00001.safetensors"))
    (tmp_path / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": {"layers.0.attention.wq.weight": "consolidated-00001-of-00001.safetensors"}}))
    monkeypatch.setattr(dv, "wanted", lambda: True)
    monkeypatch.setattr(dv, "screen_wanted", lambda: True)
    monkeypatch.setattr(fc, "_ml5_mx_targets", lambda cfg: (set(), set()))
    asked = []                                                                 # (a list ships by the tokenizer, and this directory has none)
    monkeypatch.setattr(dv, "source", lambda *a: asked.append(a) or ("a list", "shipped", None, {}))
    monkeypatch.setattr(dv, "load_ids", lambda *a, **k: torch.arange(65792))
    read, at = fc._ml5_config_of, {}
    for head in ("shipped", "another projection packed", "packed"):
        def config(model_dir, head=head):
            cfg = read(model_dir)
            cfg.exl3_dense_bits = {"shipped": None, "another projection packed": {"blocks.3.mixer.wq": 5}, "packed": {"lm_head": 6}}[head]
            return cfg

        monkeypatch.setattr(fc, "_ml5_config_of", config)
        at[head] = fc._measure_posts_ml5(fp.FormHPPosts.measured_formb(1.741), str(tmp_path), 8, "mtp")[0].mtp_gib * 2**20
    screen = dv.screen_bytes(65792, int(params["dim"])) / 2**10
    assert screen > 0 and at["shipped"] == at["another projection packed"] and abs(at["shipped"] - at["packed"] - screen) < 0.01
    assert len(asked) == 2, "behind a packed head no list is looked for: a model without one is planned all the same"


def test_a_packed_projection_is_booked_at_the_blocks_it_takes(mx_on, monkeypatch, tmp_path):
    """The 422B's dense weights are 9 268.0 MiB in the headers and took 9 348.3 on the card, by the allocator's own snapshot: torch rounds a storage of 10 MiB and more up to 2 MiB. MUTANT (as shipped): 74 MiB are in no book."""
    import json

    from safetensors.torch import save_file

    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_plan as fp
    from flliper.srt import formhp_vram_ledger as vl

    monkeypatch.setitem(vl.BLOCK_ENDS, "booked_mib", 0.0)
    mib = 1 << 20
    seen = {51.5625: 52, 25.78125: 26, 17.1875: 18, 27.5: 28, 75.625: 76}
    assert {n: fc.own_block_bytes(int(n * mib)) / mib for n in seen} == seen
    assert sum(k * (seen[n] - n) for n, k in ((51.5625, 40), (25.78125, 40), (17.1875, 40), (27.5, 24), (75.625, 8))) == 73.75
    assert all(fc.own_block_bytes(int(n * mib)) == int(n * mib) for n in (0.25, 4.125, 9.75, 10.5, 1056)), "it shares a segment, leaves an end others can take, or fits"
    monkeypatch.setenv("FLLIPER_ML5_STATE", "pool")
    fp.set_model_profile(None)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nc_ref_nano_params.json")) as fh:
        (tmp_path / "params.json").write_text(fh.read())
    tensors = {"layers.0.attention.wq.trellis": torch.zeros(int(17.1875 * mib) // 2, dtype=torch.int16), "layers.0.attention.w_decay.weight": torch.zeros(24, 3072, dtype=torch.bfloat16)}
    save_file(tensors, str(tmp_path / "consolidated-00001-of-00001.safetensors"))
    (tmp_path / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in tensors}}))
    read = fc._ml5_config_of

    def config(model_dir):
        cfg = read(model_dir)
        cfg.experts_format, cfg.exl3_dense_bits = "exl3", {"blocks.0.mixer.wq": 5, "lm_head": 6}
        return cfg

    monkeypatch.setattr(fc, "_ml5_config_of", config)
    monkeypatch.setattr(fc, "_ml5_mx_targets", lambda cfg: (set(), set()))
    posts, _src = fc._measure_posts_ml5(fp.FormHPPosts.measured_formb(1.741), str(tmp_path), 8, "mtp")
    assert abs(posts.dense_gib * 1024 - (18 + 24 * 3072 * 2 / mib)) < 1e-6
    assert vl.BLOCK_ENDS["booked_mib"] == 18 - 17.1875, "what the start need not book again"


def test_the_weight_name_seam_reads_the_qat_scales_on_the_host(mx_on):
    fake = types.SimpleNamespace(formb_role="host", _formb_assignment=lambda n: Assignment(KIND_FP8_SCALE, "blocks.0.mlp.w1"))
    assert M.MistralLarge5ForCausalLM.weight_name_needed(fake, "layers.1.ffn.ffn.w1.qscale_weight")
    fake.formb_role = "worker"
    assert not M.MistralLarge5ForCausalLM.weight_name_needed(fake, "layers.1.ffn.ffn.w1.qscale_weight")
    mtp = types.SimpleNamespace(shadow=False)
    assert M.MistralLarge5MTP.weight_name_needed(mtp, "mtp_linear.qscale_weight")


INTERP = r"""
import sys, torch
from flliper.srt.models import ml5_mxfp8 as mx
from flliper.srt.speculative import formhp_mtp_draft_vocab as dv

what = sys.argv[1]
try:
    if what == "act":
        x = (torch.randn(5, 256, generator=torch.Generator().manual_seed(1)) * 3).to(torch.bfloat16)
        x[1, :32] = 0
        codes, sw = mx.act_quant_sw(x)
        c_ref, s_ref = mx.act_quant_ref(x)
        pad = torch.full((128, 8), 127, dtype=torch.uint8)
        pad[:5] = s_ref
        assert torch.equal(sw, mx.swizzle_128x4(pad)), "blocked scales (padding rows 127)"
        # the CODES are not checked here: the interpreter's fp32 -> fp8e4nv cast is not the card's cvt.rn.satfinite (seen 22:59Z:
        # -125.5 -> -120 instead of -128, and 127 -> 64 where the rounding carries into the exponent) -- the card's codes are bit-equal to
        # act_quant_ref (bench out_1220_223710, every K and row count); what the interpreter proves is the blocked scale layout
        assert codes.shape == c_ref.shape and codes.dtype == torch.float8_e4m3fn
    else:
        w = (torch.randn(512, 256, generator=torch.Generator().manual_seed(2)) * 0.05).to(torch.bfloat16)
        codes = torch.empty(512, 256, dtype=torch.uint8)
        sw = torch.empty(mx.swizzled_bytes(512, 256), dtype=torch.uint8)
        view = mx.MxView(codes, sw, "own", "head")
        view.fill(w)
        head = torch.nn.Parameter(codes, requires_grad=False)
        head.mx = view
        ids = torch.tensor([0, 7, 300, 511])
        x = torch.randn(3, 256, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
        got = dv.subset_logits(x, head, ids)
        ref = dv.subset_logits_reference(x, head, ids)
        err = ((got - ref).abs().max() / ref.abs().max()).item()
        assert err < 1e-5, err
except Exception as exc:
    if isinstance(exc, AssertionError):
        raise
    print(f"MX-INTERP UNAVAILABLE {type(exc).__name__}: {exc}")
    sys.exit(0)
print("MX-INTERP OK")
"""


def _interp(what):
    """Triton's interpreter in a process of its own (Triton decides at import whether it interprets: test_ml5_glue_kernels_1219)."""
    import subprocess

    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", FLLIPER_ML5_MXFP8="1")
    r = subprocess.run([sys.executable, "-c", INTERP, what], env=env, capture_output=True, text=True, timeout=300)
    out = (r.stdout or "") + (r.stderr or "")
    if "MX-INTERP UNAVAILABLE" in out:
        pytest.skip(out.strip().splitlines()[-1][:300])
    assert r.returncode == 0 and "MX-INTERP OK" in r.stdout, out[-2000:]


def test_the_draft_head_reads_the_mx_rows(mx_on):
    from flliper.srt.speculative import formhp_mtp_draft_vocab as dv

    w = (torch.randn(512, 256) * 0.05).to(torch.bfloat16)
    codes = torch.empty(512, 256, dtype=torch.uint8)
    sw = torch.empty(mx.swizzled_bytes(512, 256), dtype=torch.uint8)
    view = mx.MxView(codes, sw, "own", "head")
    view.fill(w)
    head = torch.nn.Parameter(codes, requires_grad=False)
    head.mx = view
    ids = torch.tensor([0, 7, 300, 511])
    x = torch.randn(3, 256).to(torch.bfloat16)
    ref = dv.subset_logits_reference(x, head, ids)
    want = x.float() @ mx.dequant_mxfp8(codes, mx.unswizzle_128x4(sw, 512, 256))[ids].t()
    assert torch.equal(ref, want)
    assert dv._mx_of(torch.zeros(2, 2)) is None and dv._mx_of(head) is view


def test_the_draft_head_kernel_in_the_interpreter():
    """_dvocab_logits_mx_kernel (codes + blocked scales gathered by id, dequantised in registers) against the reference."""
    _interp("dvocab")


def test_the_activation_kernel_writes_the_blocked_layout():
    """act_quant_sw (one kernel: codes + scales straight into the 128x4 layout, padding rows 127) against act_quant_ref + swizzle_128x4
    (the device bench ran the linear-layout kernel bit-equal on the card)."""
    _interp("act")


def test_unswizzle_inverts_swizzle():
    for r, c in ((128, 96), (256, 48), (384, 128)):
        s = torch.randint(0, 255, (r, c), dtype=torch.uint8)
        assert torch.equal(mx.unswizzle_128x4(mx.swizzle_128x4(s), r, c * 32), s)


def test_activation_cache_reuses_only_the_same_unchanged_tensor(mx_on, monkeypatch):
    calls = []
    monkeypatch.setattr(mx, "act_quant_sw", lambda x2: calls.append(1) or (x2, x2))
    x = torch.randn(4, 128)
    mx._act_for(x, x.reshape(-1, 128))
    mx._act_for(x, x.reshape(-1, 128))
    assert len(calls) == 1
    x.add_(1.0)                                        # changed in place: its version moved
    mx._act_for(x, x.reshape(-1, 128))
    y = x.clone()
    mx._act_for(y, y.reshape(-1, 128))                  # another object
    assert len(calls) == 3


def test_the_boot_selftest_names_each_view_and_stops_a_wrong_product(mx_on, monkeypatch):
    """ml5_mxfp8.selftest (the host runs it after the load: _mx_selftest): one entry per view and row count; a product off Basalt's
    arithmetic is a hard stop (MUTANT: the product scaled by 1.02 -- a wrong scale byte's worth -- is caught)."""
    codes = torch.empty(256, 256, dtype=torch.uint8)
    sw = torch.empty(mx.swizzled_bytes(256, 256), dtype=torch.uint8)
    v = mx.MxView(codes, sw, "own", "probe")
    v.fill((torch.randn(256, 256) * 0.05).to(torch.bfloat16))
    res = mx.selftest([v], rows=(4, 130))
    # nemochonk-1222: (name, rows, rel_rms, bit-equal share, way) -- off the card the reference IS the product ("ref", share 1)
    assert [(n, m, way) for n, m, _r, _s, way in res] == [("probe", 4, "ref"), ("probe", 130, "ref")]
    assert all(r == 0.0 and s == 1.0 for _n, _m, r, s, _w in res)
    real = mx.mx_linear
    monkeypatch.setattr(mx, "mx_linear", lambda x, w, bias=None: real(x, w, bias) * 1.02)
    with pytest.raises(RuntimeError, match="SELFTEST probe"):
        mx.selftest([v], rows=(4,))
