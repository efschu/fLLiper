# SPDX-License-Identifier: Apache-2.0
"""formhp-422b-1222: a Mistral Large 5 model whose dense projections and routed experts are EXL3 -- packed against unpacked, on the CPU.

The SAME numbers twice: a model with packed storage (models/ml5_exl3) filled through ``load_checkpoint`` from tensors under the checkpoint's own names, and a
plain one that holds the codec's weights. What the two compute must agree to float32; the packed one must hold the checkpoint's bytes."""

from __future__ import annotations

import os
import sys

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import nc_ref as R  # noqa: E402
from flliper.srt.configs import mistral_large_5 as C  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA  # noqa: E402
from flliper.srt.models import mistral_large_5 as M, ml5_exl3 as X  # noqa: E402

BITS = 5


def _params():
    p = R.small_params()
    p.update(dim=256, hidden_dim=512, n_heads=2, head_dim=128, vocab_size=384)
    p["gdp"].update(n_qk_heads=2, n_v_heads=2, qk_head_dim=64, v_head_dim=64, num_householder=2)
    p["moe"].update(expert_hidden_dim=256, expert_latent_dim=128)
    p["dsa"].update(n_heads=1, head_dim=128)
    return p


def _packed(rows, k, bits, g, scale):
    sg = lambda n: torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)   # noqa: E731
    return {"trellis": torch.randint(-32768, 32768, (k // 16, rows // 16, 16 * bits), generator=g, dtype=torch.int32).to(torch.int16),
            "suh": (sg(k) * (torch.rand(k, generator=g) * 0.5 + 0.75) * scale).to(torch.float16),
            "svh": (sg(rows) * (torch.rand(rows, generator=g) * 0.5 + 0.75)).to(torch.float16), "mul1": torch.tensor(1, dtype=torch.int32)}


@pytest.fixture(scope="module")
def pair():
    """(packed model, plain model, the checkpoint dict)."""
    p = _params()
    cfg = C.MistralLarge5Config(**dict(C.mistral_large_5_config_dict(p), experts_format="exl3"))
    os.environ["FLLIPER_ML5_MXFP8"] = "0"
    g = torch.Generator().manual_seed(17)
    inv = {}                                                             # model target -> checkpoint base name
    ck = {}
    for name, t in R.random_weights(p, seed=11).items():
        if ".experts." in name or name.endswith("qscale_weight") or name.startswith(("mtp", "vision")):
            continue
        a = C.map_checkpoint_name(name, cfg.blocks)
        leaf = a.target.rpartition(".")[2]
        if leaf in ("wq", "wk", "wv", "wo", "wo_gate", "w1", "w2", "shared_w1", "shared_w2", "down_proj", "up_proj", "lm_head"):
            inv[a.target] = name[: -len(".weight")]
            for part, v in _packed(int(t.shape[0]), int(t.shape[1]), BITS, g, float(t.float().std()) * 0.9).items():
                ck[f"{inv[a.target]}.{part}"] = v
        else:
            ck[name] = t
    ck["layers.5.experts.0.w1.trellis"] = torch.zeros(1, dtype=torch.int16)   # a routed expert's tensor and a marker pass by
    packed = M.MistralLarge5TextModel(cfg, dtype=torch.float32)
    assert X.declare(packed, {t: BITS for t in inv}) == len(inv) > 10
    M.load_checkpoint(packed, ck.items())
    plain = M.MistralLarge5TextModel(cfg, dtype=torch.float32)
    own = dict(plain.named_parameters())
    for n, q in packed.named_parameters():
        if "__x3" not in n:
            own[n].data.copy_(q.data)
    for t in inv:
        at, _, leaf = t.rpartition(".")
        own[t].data.copy_(getattr(dict(packed.named_modules())[at], leaf).dequant())
    for blk in packed.blocks.values():
        if blk.spec.ffn == C.FFN_MOE:
            n = cfg.n_routed_experts
            pr = [(None,) + tuple(XA.projection(*(q[k] for k in ("trellis", "suh", "svh")), "mul1")
                                  for q in (_packed(256, 128, 3, g, 0.05), _packed(128, 256, 3, g, 0.05))) for _ in range(n)]
            blk.moe.experts_x3 = XA.block_from_projections(pr)
            plain.blocks[str(blk.spec.idx)].moe.experts_x3 = blk.moe.experts_x3
    yield packed, plain, ck
    os.environ.pop("FLLIPER_ML5_MXFP8", None)


@pytest.fixture(autouse=True)
def _clamp(monkeypatch):
    from flliper.srt.expfmt import entry as EE
    from flliper.srt.expfmt.registry import ExpertKind

    monkeypatch.setattr(EE, "current_kind", lambda: ExpertKind(1, "clamped_relu2", 16.0))


def test_packed_and_plain_compute_the_same_logits(pair):
    packed, plain, _ck = pair
    ids = torch.randint(0, 384, (11,), generator=torch.Generator().manual_seed(2))
    out = []
    for m in (packed, plain):
        s = m.run_blocks(m.embed(ids), m.new_state())
        out.append(M.F.linear(m.final_hidden(s), m.lm_head).float())
    assert torch.isfinite(out[1]).all() and float(out[1].abs().max()) > 0
    assert float((out[0] - out[1]).norm() / out[1].norm()) < 1e-5


def test_the_packed_model_holds_the_checkpoints_bytes_and_nothing_unpacked(pair):
    packed, _plain, ck = pair
    names = dict(packed.named_parameters())
    assert "lm_head" not in names and torch.equal(names["lm_head__x3t"], ck["output.trellis"]) and torch.equal(names["lm_head__x3v"], ck["output.svh"])
    w = packed.lm_head
    assert isinstance(w, X.X3Weight) and tuple(w.shape) == (384, 256) and w.dtype == torch.float32
    assert w.nbytes() == 384 * 256 * BITS // 8 + 2 * (384 + 256)
    assert not any(n.endswith((".wq", ".wo", ".down_proj", ".shared_w1")) for n in names)


def test_a_missing_part_and_a_wrong_rate_are_refused(pair):
    packed, _plain, ck = pair
    short = {k: v for k, v in ck.items() if k != "output.suh"}
    with pytest.raises(ValueError, match="lm_head__x3u"):
        M.load_checkpoint(packed, short.items())
    bad = dict(ck)
    bad["output.trellis"] = bad["output.trellis"][..., :48]
    with pytest.raises(ValueError, match="lm_head__x3t: shape"):
        M.load_checkpoint(packed, bad.items())


def test_the_routed_sum_refuses_an_exl3_model_without_an_arena(pair):
    packed, _plain, _ck = pair
    moe = next(b.moe for b in packed.blocks.values() if b.spec.ffn == C.FFN_MOE)
    keep, moe.experts_x3 = moe.experts_x3, None
    try:
        with pytest.raises(RuntimeError, match="no arena"):
            moe.routed(torch.zeros(1, 128), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1))
    finally:
        moe.experts_x3 = keep


@pytest.mark.parametrize("own_norm", [True, False])
def test_the_mtp_layer_routes_from_what_its_checkpoint_ships(own_norm):
    """95B: ``mtp_layers.0.shortcut_moe_pre_norm`` -> router and routed experts read the layer INPUT. 422B: no such tensor -> they read the normed
    residual after the attention, like the shared expert (tqLLM nemochonk_cuda_mtp.cpp, ExLlamaV3 mtp_shortcut_moe). The head's experts are MXFP4 in both."""
    p = _params()
    cfg = C.MistralLarge5Config(**dict(C.mistral_large_5_config_dict(p), experts_format="exl3", mtp_shortcut_norm=own_norm))
    head = M.MistralLarge5MTPHead(cfg, torch.float32)
    names = dict(head.named_parameters())
    assert ("moe.shortcut_norm" in names) is own_norm and "moe.experts_w1_packed" in names
    seen = []
    head.moe.forward = lambda short, x: (seen.append((short, x)), torch.zeros_like(x).float())[1]
    for n, q in names.items():
        q.data.fill_(1.0) if q.dtype.is_floating_point else q.data.zero_()
    x0 = torch.randn(3, 256, generator=torch.Generator().manual_seed(1))
    head.layer(x0, lambda x: torch.flip(x, (1,)) * 3)                       # (an attention that changes the rows)
    short, shared = seen[0]
    assert torch.equal(short, shared) is (not own_norm)


def test_form_b_loads_packed_experts_into_its_tiers_and_the_packed_trunk_on_the_host(monkeypatch):
    """The loader seam under Form B: the filter names exactly this rank's experts (by MoE ordinal), the rows land in the tier module's slots, the trunk's
    packed parts go to the host only, markers and other tiers' experts nowhere; a missing expert tensor stops the load."""
    from types import SimpleNamespace as NS

    from flliper.srt import formhp_construct as FC
    from flliper.srt.layers.quantization import exl3 as Q

    p = _params()
    cfg = C.MistralLarge5Config(**dict(C.mistral_large_5_config_dict(p), experts_format="exl3"))
    with torch.device("meta"):
        text = M.MistralLarge5TextModel(cfg, torch.bfloat16)
    blocks = [int(i) for i in text.block_ids if text.blocks[str(i)].spec.ffn == C.FFN_MOE]
    h, i_ = cfg.moe_latent_size, cfg.moe_intermediate_size
    assert type(M.tier_quant_config(cfg)).__name__ == "Exl3Config" and type(M.tier_quant_config(NS(experts_format="mxfp4"))).__name__ == "_Ml5ExpertQuant"
    held = {(o, e): e // 2 for o in range(len(blocks)) for e in range(0, cfg.n_routed_experts, 2)}           # this rank: the even experts
    n = len({e for _, e in held})
    monkeypatch.setattr(FC, "expert_slot_for_load", lambda l, e: held.get((l, e)))
    monkeypatch.setattr(FC, "expert_places_for_load", lambda l, d: n)
    tiers = [NS(num_local_experts=n, **{k: torch.nn.Parameter(torch.zeros(s, dtype=d), requires_grad=False)
                                        for k, (s, d) in Q.expert_row_shapes(n, h, i_, 3, 3, shards=1).items()}) for _ in blocks]
    st = NS(config=cfg, model=text, formb_role="worker", tiers=tiers, home=torch.device("cpu"), ordinal_of_block={b: o for o, b in enumerate(blocks)})
    for f in ("_formb_assignment", "_exl3_expert"):
        setattr(st, f, getattr(M.MistralLarge5ForCausalLM, f).__get__(st))
    g = torch.Generator().manual_seed(5)
    ck = {}
    for b in blocks:
        for e in range(cfg.n_routed_experts):
            for w, (rows, k) in (("w1", (i_, h)), ("w2", (h, i_))):
                for part, v in _packed(rows, k, 3, g, 0.1).items():
                    ck[f"layers.{text.blocks[str(b)].spec.mixer_sublayer}.experts.{e}.{w}.{part}"] = v
    trunk = "output.trellis"
    need = lambda name: M.MistralLarge5ForCausalLM.weight_name_needed(st, name)    # noqa: E731
    want = [k for k in ck if int(k.split(".")[3]) % 2 == 0 and not k.endswith("mul1")]
    assert [k for k in ck if need(k)] == want and not need(trunk) and not need("output.mul1")
    M.MistralLarge5ForCausalLM._load_weights_formb(st, [(k, ck[k]) for k in want])
    sub = text.blocks[str(blocks[-1])].spec.mixer_sublayer
    assert torch.equal(tiers[-1].w13_trellis[1, 0], ck[f"layers.{sub}.experts.2.w1.trellis"])
    assert torch.equal(tiers[-1].w2_suh[0], ck[f"layers.{sub}.experts.0.w2.suh"])
    with pytest.raises(ValueError, match="expert tensors placed"):
        M.MistralLarge5ForCausalLM._load_weights_formb(st, [(k, ck[k]) for k in want[1:]])
    st.formb_role = "host"
    assert need(trunk) and not need("output.mul1") and need("tok_embeddings.weight") and not need("mtp_layers.0.gate.weight")
