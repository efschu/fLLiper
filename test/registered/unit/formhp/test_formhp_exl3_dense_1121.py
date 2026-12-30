# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (3): the dense linears of an EXL3 checkpoint for the stock loader (flliper.srt.model_loader.exl3_dense).

Every weight comes from the EXL3 checkpoint; nothing from a second checkpoint.

Pinned here (CPU only, a synthetic checkpoint written by the test):
  * names: a routed expert's trellis / suh / svh stay with the shards, a dense linear's are vetoed (the cache replaces them), every
    codebook marker is vetoed; a non-EXL3 name is never touched; the model's own veto still decides the rest;
  * the cache is a safetensors file the stock readers open: every dense linear as bf16 ``<base>.weight`` [out, in] = the reference
    codec's weight rounded like torch rounds float32 -> bfloat16; a linear wider than one chunk equals the unchunked one bit for bit;
  * the vision file beside the index enters through the cache: EXL3 linears unpacked, plain tensors as shipped, the split q / k / v
    projections left out where the fused ``qkv`` ships;
  * the cache belongs to ONE checkpoint: a changed source file -> another identity -> rebuilt; a truncated file is rebuilt;
  * the loader seam: an EXL3 directory gains the cache file and the composed filter, any other directory is returned unchanged.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.numpy import save_file

from flliper.srt.expfmt import exl3_codec as C
from flliper.srt.model_loader import exl3_dense as D

P = "model.language_model.layers."
MLP = 200                      # the synthetic vision tower's MLP width: stored padded to 256 (one Hadamard block of slack)


def _lin(rng, k_in, n_out, k):
    return {"trellis": rng.integers(-32768, 32768, size=(k_in // 16, n_out // 16, 16 * k), dtype=np.int16),
            "suh": (rng.standard_normal(k_in) * 0.05).astype(np.float16), "svh": (rng.standard_normal(n_out) * 0.05).astype(np.float16),
            "mul1": np.zeros((), dtype=np.int32)}


def _ckpt(root, seed=5, with_vision=True):
    rng = np.random.default_rng(seed)
    lin = {P + "0.linear_attn.in_proj_z": _lin(rng, 256, 384, 6), P + "3.self_attn.k_proj": _lin(rng, 256, 128, 6),
           "lm_head": _lin(rng, 256, 640, 6), "mtp.fc_hidden": _lin(rng, 256, 256, 5),
           P + "0.mlp.experts.1.gate_proj": _lin(rng, 256, 128, 4), "mtp.layers.0.mlp.experts.0.down_proj": _lin(rng, 128, 256, 4)}
    t = {f"{b}.{p}": v for b, d in lin.items() for p, v in d.items()}
    t[P + "0.mlp.gate.weight"] = rng.standard_normal((4, 256)).astype(np.float16)
    names = sorted(t)
    a, b = {n: t[n] for n in names[::2]}, {n: t[n] for n in names[1::2]}
    save_file(a, os.path.join(root, "model-00001-of-00002.safetensors"))
    save_file(b, os.path.join(root, "model-00002-of-00002.safetensors"))
    wm = {n: "model-00001-of-00002.safetensors" for n in a}
    wm.update({n: "model-00002-of-00002.safetensors" for n in b})
    json.dump({"metadata": {}, "weight_map": wm}, open(os.path.join(root, "model.safetensors.index.json"), "w"))
    json.dump({"model_type": "qwen4_exp", "vision_config": {"intermediate_size": MLP},
               "quantization_config": {"quant_method": "exl3", "version": "1.4.4", "bits": 4.05, "codebook": "mul1"}},
              open(os.path.join(root, "config.json"), "w"))
    vis = {}
    if with_vision:
        vl = {"model.visual.blocks.0.attn.proj": _lin(rng, 128, 128, 6), "model.visual.blocks.0.attn.q_proj": _lin(rng, 128, 128, 6),
              "model.visual.blocks.0.attn.k_proj": _lin(rng, 128, 128, 6), "model.visual.merger.linear_fc1": _lin(rng, 128, 256, 6)}
        vis = {f"{b}.{p}": v for b, d in vl.items() for p, v in d.items()}
        vis["model.visual.blocks.0.attn.qkv.weight"] = rng.standard_normal((384, 128)).astype(np.float16)
        vis["model.visual.blocks.0.attn.proj.bias"] = rng.standard_normal(128).astype(np.float16)
        vis["model.visual.blocks.0.attn.q_proj.bias"] = rng.standard_normal(128).astype(np.float16)     # goes with the split projection
        vl["model.visual.blocks.0.mlp.linear_fc1"] = _lin(rng, 128, 256, 6)                         # the model's MLP width is 200:
        vl["model.visual.blocks.0.mlp.linear_fc2"] = _lin(rng, 256, 128, 6)                         # stored padded to 256
        vis.update({f"{b}.{p}": v for b in ("model.visual.blocks.0.mlp.linear_fc1", "model.visual.blocks.0.mlp.linear_fc2")
                    for p, v in vl[b].items()})
        vis["model.visual.blocks.0.mlp.linear_fc1.bias"] = rng.standard_normal(256).astype(np.float16)
        vis["model.visual.blocks.0.mlp.linear_fc2.bias"] = rng.standard_normal(128).astype(np.float16)
        save_file(vis, os.path.join(root, "vision_k6.safetensors"))
        lin.update(vl)
    return lin, t, vis


def _want(d):
    w = C.reconstruct_weight(d["trellis"], d["suh"], d["svh"], "mul1", torch_layout=True)
    return torch.from_numpy(w).to(torch.bfloat16)


def test_names_expert_parts_stay_dense_parts_and_markers_are_vetoed():
    e = P + "7.mlp.experts.12.up_proj."
    assert D.is_routed_expert(e + "trellis") and D.is_routed_expert("mtp.layers.0.mlp.experts.3.down_proj.suh")
    assert not D.is_routed_expert(P + "7.mlp.shared_expert.up_proj.trellis") and not D.is_routed_expert("lm_head.trellis")
    assert [D.veto(e + p) for p in ("trellis", "suh", "svh", "mul1", "mcg")] == [False, False, False, True, True]
    for b in (P + "0.linear_attn.in_proj_qkv", P + "3.self_attn.q_proj", P + "7.mlp.shared_expert.up_proj", "lm_head", "mtp.fc_hidden",
              "model.visual.merger.linear_fc2"):
        assert all(D.veto(f"{b}.{p}") for p in ("trellis", "suh", "svh", "mul1")), b
    for n in (P + "0.mlp.gate.weight", "model.language_model.embed_tokens.weight", P + "1.ple.key_proj.weight", "lm_head.weight"):
        assert not D.veto(n) and D.split_name(n) is None
    seen = []
    flt = D.compose_filter(lambda n: seen.append(n) or n.endswith("suh"))
    assert flt("lm_head.trellis") is False and flt(e + "mul1") is False and seen == []
    assert flt(e + "suh") is True and flt(e + "svh") is False and seen == [e + "suh", e + "svh"]
    assert D.compose_filter(None)(P + "0.mlp.gate.weight") is True


def test_bf16_rounding_is_torchs():
    rng = np.random.default_rng(3)
    w = np.concatenate([rng.standard_normal(4000).astype(np.float32) * 0.02,
                        np.array([0.0, -0.0, 1.0, 1.00390625, 1.0078125, 3.0e-39, 1.5, -2.75], dtype=np.float32)])
    u = np.frombuffer(np.float32(1.0).tobytes(), dtype=np.uint32)[0]
    ties = (np.array([u + 0x8000, u + 0x18000, u + 0x7FFF, u + 0x8001], dtype=np.uint32)).view(np.float32)     # exact halves: to even
    w = np.concatenate([w, ties])
    want = torch.from_numpy(w).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    assert np.array_equal(D.bf16_bits(w), want)


def test_the_cache_holds_every_dense_linear_as_the_codecs_weight_in_bf16(tmp_path):
    root = str(tmp_path)
    lin, _t, vis = _ckpt(root)
    assert D.is_exl3_dir(root) and D.quant_config(root)["codebook"] == "mul1"
    said = []
    path = D.ensure(root, log=said.append, threads=2)
    assert path == os.path.join(root, ".formcache", D.CACHE_NAME) and any("BUILD done" in s for s in said)
    dense = [b for b in lin if not D.is_routed_expert(b + ".trellis") and not b.startswith("mtp.")           # the loader never reads mtp
             and not (b.startswith("model.visual") and b.endswith(("attn.q_proj", "attn.k_proj")))]       # the fused qkv ships beside them
    with safe_open(path, framework="pt") as fh:
        keys = set(fh.keys())
        assert keys == {b + ".weight" for b in dense} | {"model.visual.blocks.0.attn.qkv.weight", "model.visual.blocks.0.attn.proj.bias",
                                                           "model.visual.blocks.0.mlp.linear_fc1.bias", "model.visual.blocks.0.mlp.linear_fc2.bias"}
        assert fh.metadata()["identity"] == D.identity(root) and fh.metadata()["format"] == "pt"
        for b in dense:
            got = fh.get_tensor(b + ".weight")
            want = _want(lin[b])
            if b.endswith("mlp.linear_fc1"):
                want = want[:MLP]                                                   # the padded output rows are cut ...
            if b.endswith("mlp.linear_fc2"):
                want = want[:, :MLP]                                                # ... and the padded input columns
            assert got.dtype == torch.bfloat16 and got.shape == want.shape, b
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), b
        assert fh.get_tensor("lm_head.weight").shape == (640, 256)
        assert tuple(fh.get_tensor("model.visual.blocks.0.mlp.linear_fc1.weight").shape) == (MLP, 128)
        assert tuple(fh.get_tensor("model.visual.blocks.0.mlp.linear_fc2.weight").shape) == (128, MLP)
        b1 = fh.get_tensor("model.visual.blocks.0.mlp.linear_fc1.bias")
        assert tuple(b1.shape) == (MLP,) and np.array_equal(b1.numpy(), vis["model.visual.blocks.0.mlp.linear_fc1.bias"][:MLP])
        assert tuple(fh.get_tensor("model.visual.blocks.0.mlp.linear_fc2.bias").shape) == (128,)
        q = fh.get_tensor("model.visual.blocks.0.attn.qkv.weight")
        assert q.dtype == torch.float16 and np.array_equal(q.numpy(), vis["model.visual.blocks.0.attn.qkv.weight"])
    said.clear()
    assert D.ensure(root, log=said.append) == path and said == []                     # second boot: checked, not rebuilt


def test_a_linear_wider_than_one_chunk_equals_the_unchunked_weight(tmp_path, monkeypatch):
    root = str(tmp_path)
    lin, _t, _v = _ckpt(root, with_vision=False)
    monkeypatch.setattr(D, "CHUNK_COLS", 128)                                           # the 640-wide head in five chunks
    path = D.build(root, threads=1, log=lambda s: None)
    with safe_open(path, framework="pt") as fh:
        for b in ("lm_head", P + "0.linear_attn.in_proj_z"):
            assert torch.equal(fh.get_tensor(b + ".weight").view(torch.int16), _want(lin[b]).view(torch.int16)), b


def test_the_cache_belongs_to_one_checkpoint(tmp_path):
    root = str(tmp_path)
    _ckpt(root, seed=5)
    path = D.ensure(root, log=lambda s: None, threads=2)
    id0 = D.identity(root)
    with open(path, "r+b") as fh:                                                       # a torn file
        fh.truncate(os.path.getsize(path) - 16)
    said = []
    D.ensure(root, log=said.append, threads=2)
    assert any("size" in s and "building" in s for s in said)
    _ckpt(root, seed=6)                                                                  # same names and shapes, other bytes: same headers
    assert D.identity(root) == id0
    rng = np.random.default_rng(9)
    extra = {"model.visual.merger.linear_fc2." + p: v for p, v in _lin(rng, 256, 128, 6).items()}
    save_file(extra, os.path.join(root, "vision_k6.safetensors"))                         # another vision file: another identity
    assert D.identity(root) != id0
    said.clear()
    D.ensure(root, log=said.append, threads=2)
    assert any("identity" in s and "building" in s for s in said)
    with safe_open(path, framework="pt") as fh:
        assert "model.visual.merger.linear_fc2.weight" in fh.keys() and "model.visual.blocks.0.attn.qkv.weight" not in fh.keys()


def test_the_plans_tensor_table_prices_what_the_loader_reads(tmp_path, monkeypatch):
    """The plan books VRAM from the tensor table. On the CACHE arm (``FLLIPER_EXL3_DENSE_PACKED=0``; since 21.11. the default keeps the
    language model's linears packed -- test_formhp_exl3_linear_1121) it is the unpacked bf16 weight of every dense linear (2 B per
    element at the model's widths), never its packed parts; experts and plain tensors as shipped; the extra file's plain tensors;
    nothing of a split projection the cache drops. ``formhp_loader_plan.read_tensor_table`` hands out exactly this table."""
    from flliper.srt.formhp_loader_plan import read_tensor_table

    monkeypatch.setenv(D.ENV_PACKED, "0")
    root = str(tmp_path)
    _ckpt(root, seed=11)
    path = D.ensure(root, log=lambda s: None, threads=2)
    table = D.loaded_tensor_table(root)
    assert list(read_tensor_table(root)) == table
    got = {n: (nb, fn) for n, nb, fn in table}
    assert len(got) == len(table), "a name twice"
    with safe_open(path, framework="pt") as fh:
        cached = {k: fh.get_slice(k).get_shape() for k in fh.keys()}
    weights = {n for n in cached if n.endswith(".weight") and n not in ("model.visual.blocks.0.attn.qkv.weight",)}
    lin_names = {n for n, _parts, *_r in D.plan(root)["linears"]}
    assert lin_names and lin_names <= weights
    for n in lin_names:                                                                  # the unpacked weight: the cache's own bytes
        shape = cached[n]
        assert got[n] == (int(np.prod(shape)) * 2, os.path.relpath(path, root)), n
        base = n[: -len(".weight")]
        assert not any(f"{base}.{part}" in got for part in ("trellis", "suh", "svh", "mul1", "mcg")), f"{base}: a packed part is priced too"
    assert got["model.visual.blocks.0.mlp.linear_fc1.weight"][0] == 200 * 128 * 2          # the model's width, not the stored 256
    assert got["model.visual.blocks.0.mlp.linear_fc1.bias"][0] == 200 * 2                  # its bias cut the same way
    split = [n for n in got if n.startswith(("model.visual.blocks.0.attn.q_proj.", "model.visual.blocks.0.attn.k_proj."))]
    assert not split, split                                                              # the fused qkv ships: the split ones never load
    assert "model.visual.blocks.0.attn.qkv.weight" in got and "model.visual.blocks.0.attn.proj.bias" in got
    exp = [n for n in got if ".experts." in n]
    assert exp and all(n.rsplit(".", 1)[-1] in ("trellis", "suh", "svh", "mul1", "mcg") for n in exp)   # the routed experts: as shipped


def test_a_missing_cache_on_a_read_only_model_directory_is_refused_by_name(tmp_path, monkeypatch):
    """The server mounts the model read-only: a cache that is not there cannot be built at boot -- said so, with what to do."""
    root = str(tmp_path)
    _ckpt(root, seed=3)

    def ro(*a, **k):
        raise OSError(30, "Read-only file system")

    monkeypatch.setattr(D.os, "makedirs", ro)
    with pytest.raises(D.Exl3DenseError, match="cannot be built here.*Read-only file system.*build it once"):
        D.ensure(root, log=lambda s: None, threads=2)
    monkeypatch.undo()
    path = D.ensure(root, log=lambda s: None, threads=2)                                  # built where it is writable ...
    monkeypatch.setattr(D.os, "makedirs", ro)
    assert D.ensure(root, log=lambda s: None, threads=2) == path                         # ... a valid cache needs no write at all


def test_refusals_by_name(tmp_path):
    root = str(tmp_path)
    json.dump({"quantization_config": {"quant_method": "exl3", "codebook": "mul1"}}, open(os.path.join(root, "config.json"), "w"))
    rng = np.random.default_rng(1)
    half = _lin(rng, 256, 128, 3)
    half["trellis"] = rng.integers(-9, 9, size=(16, 8, 60), dtype=np.int16)              # 3.75 bits
    save_file({f"lm_head.{p}": v for p, v in half.items()}, os.path.join(root, "model-00001-of-00001.safetensors"))
    with pytest.raises(D.Exl3DenseError, match="a bit rate of 3.75"):
        D.plan(root)
    lone = _lin(rng, 256, 128, 6)
    save_file({"lm_head.trellis": lone["trellis"], "lm_head.suh": lone["suh"]}, os.path.join(root, "model-00001-of-00001.safetensors"))
    with pytest.raises(D.Exl3DenseError, match="lacks"):
        D.plan(root)
    other = str(tmp_path / "plain")
    os.makedirs(other)
    json.dump({"model_type": "x"}, open(os.path.join(other, "config.json"), "w"))
    assert not D.is_exl3_dir(other) and not D.is_exl3_dir(None) and not D.is_exl3_dir(str(tmp_path / "nope"))
    with pytest.raises(D.Exl3DenseError, match="not an EXL3"):
        D.plan(other)


def test_the_loader_seam_adds_the_cache_and_the_filter_only_for_exl3(tmp_path):
    root = str(tmp_path / "e")
    os.makedirs(root)
    _ckpt(root, with_vision=False)
    shards = [os.path.join(root, f) for f in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")]
    inner = lambda n: "experts" not in n                                                # noqa: E731
    files, flt = D.attach(root, shards, inner, log=lambda s: None)
    assert files == shards + [D.cache_path(root)] and flt is not inner
    assert flt("lm_head.trellis") is False and flt(P + "0.mlp.gate.weight") is True and flt(P + "0.mlp.experts.1.gate_proj.trellis") is False
    assert D.attach(root, files, None, log=lambda s: None)[0] == files                  # the cache is not added twice
    plain = str(tmp_path / "p")
    os.makedirs(plain)
    json.dump({"model_type": "x"}, open(os.path.join(plain, "config.json"), "w"))
    assert D.attach(plain, ["a.safetensors"], inner) == (["a.safetensors"], inner)


@pytest.mark.parametrize("packed", [False, True])
def test_the_stock_iterator_reads_shards_and_cache_into_the_names_the_model_loads(tmp_path, monkeypatch, packed):
    """What the model sees: the experts' three parts from the shards, no part of a dense linear, and as ``.weight`` every dense linear
    of the cache arm -- or, by default (packed), only those that are not packed on the card (the vision tower; none here): a packed
    module loads its own rows (layers/quantization/exl3.Exl3LinearMethod)."""
    from flliper.srt.model_loader.weight_utils import safetensors_weights_iterator

    monkeypatch.setenv(D.ENV_PACKED, "1" if packed else "0")
    root = str(tmp_path)
    lin, t, _v = _ckpt(root, with_vision=False)
    shards = [os.path.join(root, f) for f in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")]
    files, flt = D.attach(root, shards, None, log=lambda s: None)
    got = {n: w for n, w in safetensors_weights_iterator(files, should_load=flt)}
    exp = {b for b in lin if D.is_routed_expert(b + ".trellis")}
    want = ({f"{b}.{p}" for b in exp for p in ("trellis", "suh", "svh")}
            | {b + ".weight" for b in lin if b not in exp and not b.startswith("mtp.") and not packed}
            | {P + "0.mlp.gate.weight"})
    assert set(got) == want
    for b in exp:
        assert np.array_equal(got[b + ".trellis"].numpy(), t[b + ".trellis"])
    if not packed:
        assert torch.equal(got["lm_head.weight"].view(torch.int16), _want(lin["lm_head"]).view(torch.int16))


def test_a_width_rule_that_is_not_the_stored_widths_padding_is_refused(tmp_path):
    root = str(tmp_path)
    _ckpt(root)
    cfg = json.load(open(os.path.join(root, "config.json")))
    for bad in (100, 300):                                                              # more than one block below / above the stored 256
        cfg["vision_config"]["intermediate_size"] = bad
        json.dump(cfg, open(os.path.join(root, "config.json"), "w"))
        with pytest.raises(D.Exl3DenseError, match="not its padding"):
            D.plan(root)
    cfg["vision_config"]["intermediate_size"] = 256                                      # no padding at all: the stored shape
    json.dump(cfg, open(os.path.join(root, "config.json"), "w"))
    pl = D.plan(root)
    fc1 = next(l for l in pl["linears"] if l[0].endswith("linear_fc1.weight"))
    assert (fc1[6], fc1[7]) == (128, 256)


def test_the_ngram_tables_side_tensors_and_marker_ride_the_cache_the_table_itself_never(tmp_path):
    """``ngram_embedding.safetensors`` (36 GiB in the real checkpoint) is mapped by the PLE table, never copied: the cache carries its three
    small side tensors under the model's buffer names and a 4-word marker under the table's own name."""
    root = str(tmp_path)
    _ckpt(root, with_vision=False)
    pre = P + "1.ple.ple_embedding.ngram_embedding"
    rng = np.random.default_rng(2)
    tr = rng.integers(-9, 9, size=(40, 61), dtype=np.int16)
    side = {pre + ".head_bias": rng.standard_normal((4, 160)).astype(np.float16), pre + ".head_offsets": np.array([0, 11, 24, 31], np.int64),
            pre + ".head_vocab_sizes": np.array([11, 13, 7, 9], np.int64), pre + ".layer_multipliers": np.array([3, 5, 7], np.int64)}
    save_file({pre + ".trellis": tr, **side}, os.path.join(root, D.NGRAM_FILE),
              metadata={"format": "exl3_ngram_trellis", "version": "1", "K": "6", "codebook": "mul1", "row_dim": "160", "rows": "40"})
    id0 = D.identity(root)
    path = D.ensure(root, log=lambda s: None, threads=2)
    own = P + "1.ple.ple_embedding"
    with safe_open(path, framework="pt") as fh:
        keys = set(fh.keys())
        assert {own + ".ngram_heads_offsets", own + ".ngram_heads_vocab_sizes", own + ".layer_multipliers", pre + ".exl3_table"} <= keys
        assert pre + ".trellis" not in keys and pre + ".head_bias" not in keys and not any(k.startswith("mtp.") for k in keys)
        assert fh.get_tensor(own + ".ngram_heads_offsets").tolist() == [0, 11, 24, 31]
        assert fh.get_tensor(own + ".ngram_heads_vocab_sizes").tolist() == [11, 13, 7, 9]
        assert fh.get_tensor(own + ".layer_multipliers").tolist() == [3, 5, 7]
        mark = fh.get_tensor(pre + ".exl3_table")
        assert mark.dtype == torch.int64 and mark.tolist() == [1, 6, 160, 40]
    assert os.path.getsize(path) < 4 * 1024 * 1024                                       # the table's rows are not in it
    os.remove(os.path.join(root, D.NGRAM_FILE))
    assert D.identity(root) != id0                                                       # the table file is part of the cache's identity
