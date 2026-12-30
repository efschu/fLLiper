# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 out of two folders: the routed experts from a GGUF set (FLLIPER_DS41_EXPERTS_GGUF), everything else from the model folder. Which folder answers which question; that a set that is not whole, or another model's, is
refused; that the experts' activation limit reaches the kernels, and that a kernel without one does not start. Small folders with the three mixtures of types unsloth's UD-IQ1_S has."""
import json
import os
import types

import numpy as np
import pytest
import torch

from flliper.srt import expfmt as ef
from flliper.srt.expfmt import entry
from flliper.srt.expfmt.formats import gguf as fg
from flliper.srt.expfmt.kernel_impl import gguf_arena as ga
from flliper.srt.expfmt.loaders import gguf as lg
from flliper.srt.layers.moe import formhp_v100_forms as forms
from flliper.srt.layers.moe import formhp_v100_gguf as vg
from flliper.srt.layers.moe import gguf_layout as gl
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

H, I, E, L = 512, 256, 4, 3
IQ2, IQ1 = 16, 19
#: (gate, up, down) of the blocks: UD-IQ1_S has the blocks 0-19 like the first, 20-29 and 35-38 like the second, 30-34 and 39 like the third
TYPES = [(IQ1, IQ1, IQ1), (IQ1, IQ1, IQ2), (IQ2, IQ2, IQ2)]
RB = {IQ1: 50, IQ2: 66}


def blocks(layer, proj, t, rows, cols):
    """Random bytes of the right shape, [E, rows, row bytes]; every block's scale (fp16, its first two bytes) is a number."""
    g = np.random.default_rng(100 * layer + {"gate": 0, "up": 1, "down": 2}[proj])
    b = g.integers(0, 256, (E, rows, cols // 256, RB[t]), dtype=np.uint8)
    b[..., :2] = (g.random(b.shape[:-1]) * 0.02 + 0.01).astype("<f2")[..., None].view(np.uint8)
    return b.reshape(E, rows, -1)


def write(path, layers, parts=(1, 1), drop=(), wide=H, engram=False):
    import gguf

    w = gguf.GGUFWriter(str(path), "deepseek41")
    w.add_uint16("split.no", parts[0] - 1), w.add_uint16("split.count", parts[1]), w.add_uint32("deepseek41.block_count", L)
    if engram:
        w.add_tensor("per_layer_token_embd.weight", np.zeros((4, 8), dtype=np.float32))
    for l in layers:
        for proj, t in zip(("gate", "up", "down"), TYPES[l]):
            rows, cols = (I, wide) if proj != "down" else (wide, I)
            if (l, proj) not in drop:
                w.add_tensor(f"blk.{l}.ffn_{proj}_exps.weight", blocks(l, proj, t, rows, cols), raw_dtype=gguf.GGMLQuantizationType(t))
        w.add_tensor(f"blk.{l}.ffn_norm.weight", np.ones(8, dtype=np.float32))
    w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file(), w.close()


@pytest.fixture
def two(tmp_path, monkeypatch):
    """(the model folder, the experts' folder with parts 1 to 3 of 4: the last one, the Engram tables', is not there)."""
    m, g = tmp_path / "exl3", tmp_path / "gguf"
    m.mkdir(), g.mkdir()
    (m / "config.json").write_text(json.dumps(dict(architectures=["DeepseekV41ForCausalLM"], quantization_config=dict(quant_method="exl3", codebook="mul1", bits=2.5), text_config=dict(
        hidden_size=H, moe_intermediate_size=I, n_routed_experts=E, num_experts_per_tok=2, num_hidden_layers=L, swiglu_limit=10.0,
        hc_mult=4, kv_source_layer_ids=[0], num_key_value_heads=1, num_attention_heads=2, head_dim=H // 2, index_head_dim=8, index_topk=4,
        vocab_size=64, dspark_target_layer_ids=[0], engram_layer_ids=[1], engram_max_ngram_size=4, engram_n_heads=2, engram_head_dim=4, q_lora_rank=16, o_lora_rank=16, o_groups=2))))          # (what the model's own sizes are read from)
    name = "V41-UD-IQ1_S-{:05d}-of-00004.gguf".format
    write(g / name(1), (), (1, 4)), write(g / name(2), (0, 1), (2, 4)), write(g / name(3), (2,), (3, 4))
    monkeypatch.setattr(lg, "_OPEN", {}), monkeypatch.setattr(gl, "_EXPERTS_SEEN", {})
    monkeypatch.setenv(gl.ENV_EXPERTS, str(g))
    yield m, g
    fg.set_boot_checkpoint(None), entry.set_current(None)


def limits(monkeypatch, on=True):
    """As if every kernel of the format computed the limit."""
    import dataclasses

    from flliper.srt.expfmt import registry as R

    monkeypatch.setattr(R, "_KERNELS", [dataclasses.replace(k, limit=on) if "gguf" in k.name or k.name.startswith("ggml") else k for k in R._KERNELS])


def test_the_experts_have_a_folder_of_their_own_and_nothing_else_has(two, monkeypatch):
    m, g = map(str, two)
    limits(monkeypatch)
    assert gl.experts_source(m) == g and gl.experts_source(g) == g and gl.experts_source("") == ""
    f = entry.activate_from_checkpoint(m)
    assert f.name == "gguf" and fg.boot_types() == dict(enumerate(TYPES)) and fg._BOOT["geometry"] == (H, I)
    # the rest of the model is asked of its own folder: that one is no GGUF source
    assert not gl.is_gguf_source(m) and gl.source_files(m) == []
    kind = entry.current_kind()
    assert kind.clamp == 10.0 and kind.gated and kind.activation == "silu"
    geo = forms.geometry_from_checkpoint(m)
    assert forms.format_from_checkpoint(m)[0] == "gguf" and (geo.hidden, geo.inter, geo.n_experts, geo.top_k, geo.n_layers) == (H, I, E, 2, L)
    monkeypatch.delenv(gl.ENV_EXPERTS)
    assert gl.experts_source(m) == m and forms.format_from_checkpoint(m)[0] == "exl3"


def test_every_reader_gets_the_same_expert(two, monkeypatch):
    """gate, up and down of every expert, byte for byte, through the format's reader, the boot adapter's and the V100's."""
    m, g = map(str, two)
    limits(monkeypatch)
    f = entry.activate_from_checkpoint(m)
    src, v100 = f.ops.expert_source(m), vg.GgufCheckpoint(m)
    assert v100.type_table() == dict(enumerate(TYPES)) and v100.geometry() == (H, I) and v100.num_experts == E
    for l in range(L):
        for e in range(E):
            ne = src.native_expert(l, e)
            for proj, p, t in zip(("gate", "up", "down"), (ne.gate, ne.up, ne.down), TYPES[l]):
                want = blocks(l, proj, t, *((I, H) if proj != "down" else (H, I)))[e]
                assert np.array_equal(p[0].numpy(), want) and p[5] == t
                for q in (f.load_projection(m, l, e, proj + "_proj"), f.adapter().read(m, l, e, proj + "_proj")):
                    assert torch.equal(q[0], p[0])
    assert f.adapter().name == "ds41-gguf"
    a = f.ops.checkpoint_identity(m)
    assert a == f.ops.checkpoint_identity(g) and a.startswith("gguf:")


def test_the_folder_a_boot_keeps_is_read_by_the_same_rule(two, monkeypatch):
    """The boot's format keeps the experts' own folder, and a V100's exchange asks for the bytes of an expert by that one, not by the model's. The part without experts may be missing there as well, and what goes over the wire
    is what the RTX cards make of their rows. RED before: "names 4 parts, 3 found", so no card had an exchange."""
    from flliper.srt import formhp_card_profile as cp
    from flliper.srt.layers.moe import formhp_swap_codec as SC

    m, g = map(str, two)
    limits(monkeypatch)
    f = entry.activate_from_checkpoint(m)
    assert fg._BOOT["model_dir"] == g and gl.is_experts_folder(g) and gl.is_experts_folder(g + "/") and not gl.is_experts_folder(m) and not gl.is_experts_folder("")
    by_model, by_itself = vg.GgufCheckpoint(m), vg.GgufCheckpoint(g)
    assert by_itself.named and by_itself.files == by_model.files and len(by_itself.files) == 3 and by_itself.type_table() == by_model.type_table() == dict(enumerate(TYPES))
    v100, rtx = cp.SM70.swap_codec([], "gguf"), SC.MarlinPayloadCodec.from_blocks({l: f.marlin_block_from_layer(module(l, 2)) for l in range(L)})
    assert v100.nbytes == rtx.nbytes and [v100.for_layer(l).describe() for l in range(L)] == [rtx.for_layer(l).describe() for l in range(L)]
    monkeypatch.delenv(gl.ENV_EXPERTS)                       # (a set nobody has named, and nobody has looked at, is whole or refused)
    with pytest.raises(vg.GgufError, match="names 4 parts, 3 found"):
        vg.GgufCheckpoint(g)


@pytest.mark.parametrize("why", ["a part is missing", "a tensor is missing", "another model", "nothing there"])
def test_a_set_that_is_not_whole_is_refused(two, why, monkeypatch):
    m, g = two
    limits(monkeypatch)
    third = next(p for p in sorted(g.iterdir()) if "00003" in p.name)
    if why == "a part is missing":
        third.rename(str(third) + ".teil")                       # (as a download names what it has not finished)
        says = r"3 of the model's 9 expert tensors are not in its 2 file\(s\): layer 2.gate, 2.up, 2.down"
    elif why == "a tensor is missing":
        write(third, (2,), (3, 4), drop=((2, "up"),))
        says = "layer 2.up"
    elif why == "another model":
        write(third, (2,), (3, 4), wide=2 * H)
        says = "expert tensors of another model"
    else:
        for p in list(g.iterdir()):
            p.unlink()
        says = "no .gguf file there"
    with pytest.raises(ef.ExpertFormatError, match=says):
        entry.activate_from_checkpoint(str(m))


def test_no_kernel_starts_without_the_limit(two, monkeypatch):
    m, _g = map(str, two)
    limits(monkeypatch, False)
    with pytest.raises(ef.ExpertFormatError, match="activation limit of 10 .*gpu_arena: llama-cuda-gguf-moe; cpu: ggml-cpu-vec-dot-q8; zc: gguf-zc-mapped-mmq"):
        entry.activate_from_checkpoint(m)


def test_the_arena_call_refuses_what_it_cannot_compute(two, monkeypatch):
    """Whoever gets there past the start."""
    m, _g = map(str, two)
    limits(monkeypatch)
    f = entry.activate_from_checkpoint(m)
    ne = f.ops.expert_source(m).native_expert(0, 1)
    blk = f.native_block([(ne.gate, ne.up, ne.down)])
    monkeypatch.setattr(ga, "LIMIT", False)
    with pytest.raises(ga.GgufArenaError, match="activation limit of 10"):
        ga.masked_moe(torch.zeros((1, H)), blk, torch.zeros((1, 1), dtype=torch.int32), torch.ones((1, 1)))


def test_other_models_are_as_they_were(two, monkeypatch):
    """The switch is a DeepSeek-V4.1's: another model beside it reads its own folder, and a GGUF set without an activation limit starts with any kernel."""
    m, g = two
    limits(monkeypatch, False)
    (m / "config.json").write_text(json.dumps(dict(architectures=["Qwen4ExpForCausalLM"])))
    monkeypatch.setattr(gl, "_EXPERTS_SEEN", {})
    assert gl.experts_source(str(m)) == str(m)
    f = entry.activate_from_checkpoint(str(g))
    assert f.name == "gguf" and entry.current_kind().clamp == 0.0 and f.adapter().name == "gguf-blocks"
    assert os.environ[gl.ENV_EXPERTS] == str(g)


# ---- a card's module and what is read into it
def module(layer, slots, lent=0):
    """The routed experts of a block as FusedMoE has them, without the rest of it."""
    from flliper.srt.layers.quantization.gguf_rows import GgufRowsConfig, GgufRowsMoEMethod

    m = torch.nn.Module()
    m.num_local_experts, m.layer_id, m._formhp_va_rows = slots, layer, lent
    m.quant_method = GgufRowsMoEMethod(GgufRowsConfig())
    m.quant_method.create_weights(m, slots, H, I, torch.bfloat16, weight_loader=None)
    return m


def expert_of(l, e):
    """(gate rows and up rows, down rows) of an expert as the test's files have it."""
    (a, b, c) = (blocks(l, p, t, *((I, H) if p != "down" else (H, I)))[e] for p, t in zip(("gate", "up", "down"), TYPES[l]))
    return torch.from_numpy(np.concatenate([a, b])), torch.from_numpy(c)


@pytest.mark.parametrize("threads", [1, 4])
def test_a_tiers_experts_land_in_their_slots(two, monkeypatch, threads):
    from flliper.srt.layers.quantization.gguf_rows import fill

    m, _g = map(str, two)
    limits(monkeypatch)
    f = entry.activate_from_checkpoint(m)
    places = {0: [(3, 0), (1, 2)], 1: [(0, 1), (2, 0), (3, 2)], 2: []}
    mods = {l: module(l, 3) for l in places}
    for x in mods.values():
        x.w13_qweight.data.fill_(170), x.w2_qweight.data.fill_(170)
    assert fill(lg.open_checkpoint(m), [(l, mods[l], places[l]) for l in places], threads) == (5, sum(lg.open_checkpoint(m).expert_bytes(l) * len(p) for l, p in places.items()))
    for l, x in mods.items():
        blk, there = f.marlin_block_from_layer(x), {s: e for e, s in places[l]}
        assert blk.fields() == ("w13", "w2", "tt") and (blk.t1, blk.t3, blk.t2) == TYPES[l] and ga.check_block(blk, H) is None and blk.tt.tolist() == [list(TYPES[l])] * 3
        for s in range(3):
            w13, w2 = expert_of(l, there[s]) if s in there else (torch.tensor(170, dtype=torch.uint8), torch.tensor(170, dtype=torch.uint8))
            assert torch.equal(blk.w13[s], w13.expand(blk.w13[s].shape)) and torch.equal(blk.w2[s], w2.expand(blk.w2[s].shape)), (l, s)


def test_the_hosts_rows_are_views_of_the_reservation(two, monkeypatch):
    """With rows to lend the module allocates nothing; a reservation of another shape is refused."""
    from flliper.srt import formhp_lend_vmm as flv
    from flliper.srt.layers.quantization import gguf_rows as gr

    m, _g = map(str, two)
    limits(monkeypatch)
    entry.activate_from_checkpoint(m)
    specs = gr.row_specs(1, H, I)
    assert {k: (v[1], v[2]) for k, v in specs.items()} == {"w13": (2 * I, IQ1), "w2": (H, IQ2)} and specs["w2"][0][1] == RB[IQ2] and specs["w13"][0][1] == 2 * RB[IQ1]
    views = {k: torch.zeros((5, *v[0]), dtype=torch.uint8) for k, v in specs.items()}
    with flv.views_scope(views):
        x = module(1, 5, lent=2)
    assert x._formhp_lend_vmm and all(getattr(x, gr.PARAM_OF[k]).data.data_ptr() == v.data_ptr() for k, v in views.items())
    assert tuple(x.w13_qweight.shape) == (5, 2 * I, 2 * RB[IQ1]) and tuple(x.w2_qweight.shape) == (5, H, RB[IQ2])
    with flv.views_scope({**views, "w2": views["w2"][:, :-1]}), pytest.raises(gr.GgufRowsError, match="w2 is"):
        module(1, 5, lent=2)


def test_the_model_reads_no_expert_twice_and_none_of_the_other_folder(two, monkeypatch):
    """What the loader brings from the EXL3 folder is everything but the routed experts; the drafter's own stay."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt.models import deepseek_v41_server as S

    m, _g = map(str, two)
    limits(monkeypatch)
    entry.activate_from_checkpoint(m)
    M = S.DeepseekV41ForCausalLM
    me = types.SimpleNamespace(host=True, model_dir=m, _gguf_experts=M._gguf_experts, _via_loader=lambda: True, _draft_kept=lambda: ((0, 1),), cfg=types.SimpleNamespace(experts=E), formb_role="host",
                               tiers=[module(l, 2) for l in range(L)])
    monkeypatch.setattr(fc, "expert_slot_for_load", lambda l, e: {1: 0, 3: 1}.get(e))
    monkeypatch.setattr(S, "drafts", lambda: 3)
    need = lambda n: M.weight_name_needed(me, n)  # noqa: E731
    assert not need("layers.0.ffn.experts.1.w1.trellis") and need("layers.0.ffn.shared_experts.w1.trellis") and need("layers.0.ffn.gate.weight") and need("mtp.0.ffn.experts.1.w1.trellis")
    assert M._fill_from_gguf(me) == 2 * L
    for l, x in enumerate(me.tiers):
        for e, s in ((1, 0), (3, 1)):
            assert torch.equal(x.w13_qweight.data[s], expert_of(l, e)[0]) and torch.equal(x.w2_qweight.data[s], expert_of(l, e)[1])
    entry.set_current(None)
    assert need("layers.0.ffn.experts.1.w1.trellis")


def test_a_partner_cards_rows_are_born_where_other_cards_reach_them(two, monkeypatch):
    """One exportable allocation a block, made before anything is read (a full card has no room to move a block afterwards), and the experts are read into it."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import formhp_swap_direct as fsd
    from flliper.srt.layers.quantization import gguf_rows as gr

    m, _g = map(str, two)
    limits(monkeypatch)
    entry.activate_from_checkpoint(m)
    made = []

    def alloc(size):
        made.append(torch.empty(size, dtype=torch.uint8))
        return ("handle", len(made)), made[-1]

    monkeypatch.setattr(fsd, "_default_born_alloc", alloc), monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(fsd, "direct_on", lambda: True), monkeypatch.setattr(fc, "role_of_current_process", lambda: "tp1")
    tier = torch.nn.Module.__setattr__
    real = gr.GgufRowsMoEMethod.create_weights
    monkeypatch.setattr(gr.GgufRowsMoEMethod, "create_weights", lambda self, layer, *a, **kw: (tier(layer, "_formhp_tier_module", True), real(self, layer, *a, **kw))[1])
    x = module(1, 3)
    assert len(made) == 1 and fsd._born_intact(x, 1, x._formhp_direct_arena) == ""
    assert gr.fill(lg.open_checkpoint(m), [(1, x, [(2, 1)])])[0] == 1
    assert fsd._born_intact(x, 1, x._formhp_direct_arena) == ""
    off, per, n = x._formhp_direct_arena.layout.fields["w13"]
    assert n == 3 and torch.equal(made[0][off + per: off + 2 * per].view(2 * I, -1), expert_of(1, 2)[0])
    assert not entry.current().born_in_place                      # (what a GGUF model's own loader builds is still moved behind the load)


def test_the_exact_reference_has_the_limit(two, monkeypatch):
    """What every kernel is held against, with values far beyond the limit; and without one it is what it was."""
    from gguf.constants import GGMLQuantizationType
    from gguf.quants import dequantize

    from flliper.srt import formhp_construct as fc

    m, _g = map(str, two)
    limits(monkeypatch)
    f = entry.activate_from_checkpoint(m)
    ne = f.ops.expert_source(m).native_expert(1, 2)
    g, u, d = (torch.from_numpy(dequantize(p[0].numpy(), GGMLQuantizationType(p[5]))).double() for p in (ne.gate, ne.up, ne.down))
    x = torch.randn((6, H), generator=torch.Generator().manual_seed(1)).double()
    x = x * 40.0 / (x @ g.T).abs().amax()
    a, b = x @ g.T, x @ u.T
    assert int((a > 10).sum()) > 0 and int((b.abs() > 10).sum()) > 0
    want = (torch.nn.functional.silu(a.clamp_max(10.0)) * b.clamp(-10.0, 10.0)) @ d.T
    free = (torch.nn.functional.silu(a) * b) @ d.T
    got = fc.dense_expert_forward(ne, x).double()
    assert float((got - want).norm() / want.norm()) < 1e-5 and float((got - free).norm() / free.norm()) > 0.05
    entry.set_current(None)
    assert float((fc.dense_expert_forward(ne, x).double() - free).norm() / free.norm()) < 1e-5


def test_the_two_versions_are_two_models_to_every_store(two, monkeypatch):
    """Same model folder, same config: what one version left on the drive or measured is not the other's. Without the switch every identity is the one it was before there was one."""
    import hashlib

    from flliper.srt import formhp_boot_measure as bm
    from flliper.srt.mem_cache import hicache_storage as hs
    from flliper.srt.models import deepseek_v41_draft_experts as DE
    from flliper.srt.pdflip import launcher as lc
    from flliper.srt.pdflip import solo_l3 as sl

    m, g = two
    (m / "model-00001-of-00001.safetensors").write_bytes(b"x" * 64), (m / "model.safetensors.index.json").write_text("{}")
    monkeypatch.setattr(hs, "compute_model_identity_hash", lambda *_a, **_k: "same")
    args = types.SimpleNamespace(model_path=str(m), json_model_override_args="")

    drafter, shelves = set(), set()

    def all_of():
        monkeypatch.setattr(gl, "_EXPERTS_SEEN", {})
        ident = lc.l3_persist_identity(str(m))
        assert ident["weights_fp"] == lc.l3_weights_fingerprint(str(m)) == hs.l3_rank_identity(args)["weights_fp"]
        drafter.add(bm.model_fingerprint(str(m), experts=False)), shelves.add(DE.shelf(str(m)).key)
        return ident, bm.model_fingerprint(str(m))

    limits(monkeypatch)
    here, measured = all_of()
    st = os.stat(m / "model-00001-of-00001.safetensors")
    monkeypatch.delenv(gl.ENV_EXPERTS)
    there, before = all_of()
    assert there["weights_fp"] == hashlib.sha1(repr([("model-00001-of-00001.safetensors", st.st_size, st.st_mtime_ns)]).encode()).hexdigest()
    assert before == hashlib.sha256((m / "config.json").read_bytes() + b"{}").hexdigest()[:16]
    assert here["weights_fp"] != there["weights_fp"] and measured != before and not sl.same_model(here, there)
    assert drafter == {before} and len(shelves) == 1             # (the drafter's experts are the same ones: what was learned of them holds)
    # each has a folder of its own beside the other's, and finds it again
    from flliper.srt.pdflip import launcher as L

    store = str(m.parent / "l3")
    os.makedirs(store)
    with open(os.path.join(store, L.L3_IDENTITY_FILE), "w") as f:
        json.dump(there, f)
    assert sl.place(store, there, "v41") == (store, None)
    d, first = sl.place(store, here, "v41")
    assert d != store and first["weights_fp"] == there["weights_fp"]
    os.makedirs(d)
    with open(os.path.join(d, L.L3_IDENTITY_FILE), "w") as f:
        json.dump(here, f)
    for _ in range(2):                                           # (to and fro: each finds its own, and nobody's is moved aside)
        assert sl.place(store, here, "v41")[0] == d and sl.place(store, there, "v41") == (store, None)
    # the environment the caller names counts, not this process's
    assert lc.l3_weights_fingerprint(str(m), {gl.ENV_EXPERTS: str(g)}) == here["weights_fp"] and lc.l3_persist_identity(str(m), env={})["weights_fp"] == there["weights_fp"]
    # one file of the experts' set changed in place: another model again
    monkeypatch.setenv(gl.ENV_EXPERTS, str(g))
    p = sorted(g.iterdir())[1]
    os.utime(p, ns=(1, 1))
    assert all_of()[0]["weights_fp"] not in (here["weights_fp"], there["weights_fp"])


def test_the_two_versions_go_to_and_fro_in_one_folder(two, monkeypatch, tmp_path):
    """By the claim of a start (formhp_l3d: solo_l3.claim), not only its look: neither store is moved aside, and each start finds what the last one of its own version has left."""
    from flliper.srt.pdflip import launcher as lc
    from flliper.srt.pdflip import solo_l3 as sl

    m, g = two
    (m / "model-00001-of-00001.safetensors").write_bytes(b"x" * 64), (m / "model.safetensors.index.json").write_text("{}")
    limits(monkeypatch)
    pot, where = tmp_path / "pot", {}
    pot.mkdir()
    for start in range(4):
        gguf = start % 2 == 0
        monkeypatch.setattr(gl, "_EXPERTS_SEEN", {})
        monkeypatch.setenv(gl.ENV_EXPERTS, str(g)) if gguf else monkeypatch.delenv(gl.ENV_EXPERTS, raising=False)
        d, state, aside, _whose = sl.claim(str(pot / "deepseek-v4.1"), lc.l3_persist_identity(str(m)), "DeepSeek-V4.1-Flash")
        assert (state, aside) == ("new" if start < 2 else "match", None) and where.setdefault(gguf, d) == d
        if start < 2:
            with open(os.path.join(d, "said"), "w") as f:
                f.write(str(gguf))
        with open(os.path.join(d, "said")) as f:
            assert f.read() == str(gguf)
    assert sorted(p.name for p in pot.iterdir()) == ["deepseek-v4.1", "deepseek-v4.1-DeepSeek-V4.1-Flash"] and where[True] != where[False]


def test_the_drafters_own_experts_keep_the_limit(two, monkeypatch):
    """They stay EXL3 beside GGUF ones, and their kernels ask the boot for the limit: the same words, and the same rows from the same call, with values beyond it."""
    from flliper.srt.expfmt.formats import exl3 as fx
    from flliper.srt.expfmt.kernel_impl import exl3_arena as xa

    m, _g = map(str, two)
    limits(monkeypatch)
    entry.activate_from_checkpoint(m)
    g = torch.Generator().manual_seed(3)

    def matrix(n_in, n_out):
        return xa.projection(torch.randint(-32768, 32767, (n_in // 16, n_out // 16, 48), dtype=torch.int16, generator=g), torch.randn(n_in, generator=g).half(), torch.randn(n_out, generator=g).half(), "mul1")

    blk = xa.block_from_projections([(matrix(H, I), matrix(H, I), matrix(I, H)) for _ in range(2)])
    x, ids, w = 6 * torch.randn((3, H), generator=g), torch.tensor([[0, 1], [1, 0], [0, 1]], dtype=torch.int32), torch.full((3, 2), 0.5)
    words, here = fg.DS41_ADAPTER.kernel_words(), xa.masked_moe(x, blk, ids, w, out_fp32=True)
    entry.set_current(entry.FORMATS["exl3"], fx.DS41_ADAPTER)
    assert words == fx.DS41_ADAPTER.kernel_words() == {"activation": "silu", "clamp_limit": 10.0} and torch.equal(here, xa.masked_moe(x, blk, ids, w, out_fp32=True))
    entry.set_current(None)
    assert not torch.allclose(here, xa.masked_moe(x, blk, ids, w, out_fp32=True), rtol=1e-2)          # (without a boot there is no limit: these values are beyond it)
