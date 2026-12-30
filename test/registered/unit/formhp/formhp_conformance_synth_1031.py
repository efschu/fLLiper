# SPDX-License-Identifier: Apache-2.0
"""formhp-conform-1031 test helper: SYNTHETIC routed experts of every Form B format -- the checkpoint a loader reads, the canonical
record a stage consumes and the float64 weights the stages are checked against -- all derived from ONE set of integer codes by
independent re-statements of the exporters' own layouts (never through flliper.srt.expfmt's converters; the packers are
``expfmt_more_synth``'s, restated from compressed-tensors / AutoGPTQ / OCP MX; the GGUF weights are gguf-py's own dequantiser).

The rule 31.10.: Form B is ONE generic path, the formats differ only in their
weights. This module is the data side of ``test_formhp_conformance_1031.py``: one :class:`Case` per format, same geometry for all
(H, I, L layers, E experts) so every stage test can be parametrised over the whole list.

Nothing here converts a real model; values are random but valid (finite scales, no NaN codes).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import expfmt_more_synth as S  # noqa: E402

#: the geometry every format is tested at: gate/up [I, H], down [H, I]; H % 256 == I % 256 == 0 (IQ3_S / IQ4_XS have 256-value
#: blocks along the row), H, I % 128 (block-FP8 [128, 128], GPTQ g128), 2I and H multiples of 128 (the NVFP4 block-scale swizzle)
H, I = 512, 256
LAYERS, EXPERTS = 2, 4
PROJS = ("gate_proj", "up_proj", "down_proj")
SHAPE = {"gate_proj": (I, H), "up_proj": (I, H), "down_proj": (H, I)}


@dataclass
class Proj:
    """One projection as integers: ``q`` unsigned codes [R, C], ``z`` unsigned zero points [R, G] (None = none / symmetric),
    ``s`` scales in the checkpoint's scale dtype [scale rows, G], ``gi`` g_idx [C] (act_order), ``factor`` second-level scalar."""

    q: torch.Tensor
    s: torch.Tensor
    z: Optional[torch.Tensor] = None
    gi: Optional[torch.Tensor] = None
    factor: float = 1.0
    #: GGUF: the ggml type id and the raw block bytes [R, row_bytes]
    ggml_type: Optional[int] = None
    blocks: Optional[torch.Tensor] = None
    #: compressed-tensors NVFP4 only (formhp-ctnv-1031): the shipped ``weight_global_scale`` (quantise direction); ``factor`` = its fp32 reciprocal
    ct_global: Optional[float] = None
    #: EXL3 (formhp-exl3-1121): the trellis int16 [C/16, R/16, 16 K], suh fp16 [C], svh fp16 [R] and the codebook name
    trellis: Optional[torch.Tensor] = None
    suh: Optional[torch.Tensor] = None
    svh: Optional[torch.Tensor] = None
    codebook: Optional[str] = None


@dataclass
class Case:
    """One routed-expert format of the conformance set."""

    id: str
    label: str
    #: the ExpertFormat entry name the registry must pick for this checkpoint (``ExpertFormat.name``)
    entry: str
    #: relative L2 tolerance of the CPU stage against the float64 oracle (kernel arithmetic of the format)
    cpu_tol: float
    #: ``fn(rng_seed, layer, expert, proj) -> Proj``
    gen: Callable[[int, int, int, str], Proj]
    #: ``fn(Proj, rows, cols) -> {safetensors suffix: tensor}`` (None for GGUF)
    tensors: Optional[Callable[[Proj, int, int], Dict[str, torch.Tensor]]]
    #: ``fn(root)`` writes config.json (+ hf_quant_config.json) next to the shards
    write_config: Callable[[str], None]
    #: ``fn(Proj, rows, cols) -> float64 [rows, cols]`` -- the weights straight from the integers
    truth: Callable[[Proj, int, int], torch.Tensor]
    #: ``fn(Proj, rows, cols) -> expfmt Projection`` -- the canonical record straight from the integers (no loader)
    record: Callable[[Proj, int, int], Any]
    #: ``fn(descriptor key) -> bool`` True when the descriptor the registry read matches the format of this case
    descriptor_ok: Callable[[Any], bool]
    gguf_types: Optional[Dict[int, Tuple[str, str, str]]] = None
    #: FormatDescriptor kwargs of the descriptor the registry must read (None = the format is not descriptor-parametric: GGUF)
    desc: Optional[Dict[str, Any]] = None
    note: str = ""


# ---------------------------------------------------------------------------------------------------------------------
# generators (integers)
# ---------------------------------------------------------------------------------------------------------------------
def _g(seed: int, layer: int, expert: int, proj: str) -> torch.Generator:
    return S.gen(seed * 100003 + layer * 7919 + expert * 104729 + PROJS.index(proj) * 31 + 1)


def _shared_g(seed: int, layer: int, expert: int, proj: str) -> torch.Generator:
    """gate and up of one expert share their input-side parameters (global scale / g_idx): one generator for both."""
    return S.gen(seed * 100003 + layer * 7919 + expert * 104729 + (1 if proj != "down_proj" else 2))


def gen_nvfp4(seed, layer, expert, proj):
    r, c = SHAPE[proj]
    g = _g(seed, layer, expert, proj)
    q = torch.randint(0, 16, (r, c), generator=g)
    s = (torch.rand((r, c // 16), generator=g) * 0.5 + 0.01).to(torch.float8_e4m3fn)
    fg = _shared_g(seed, layer, expert, proj)
    factor = float(torch.tensor(float(torch.rand(1, generator=fg)) * 0.004 + 0.001, dtype=torch.float32))
    return Proj(q, s, factor=factor)


def gen_ct_nvfp4(seed, layer, expert, proj):
    """formhp-ctnv-1031: the codes / block scales of gen_nvfp4, the global scale in the compressed-tensors direction (a ``weight_global_scale`` of the
    real RedHatAI export is 7264.0 .. 12928.0, bf16-exact fp32; gate and up of one expert share it, as llm-compressor fuses them) and ``factor`` =
    its fp32 reciprocal (the record's definition)."""
    p = gen_nvfp4(seed, layer, expert, proj)
    fg = _shared_g(seed, layer, expert, proj)
    g = torch.tensor(float(torch.rand(1, generator=fg)) * 8000.0 + 4000.0, dtype=torch.float32).to(torch.bfloat16).to(torch.float32)
    return Proj(p.q, p.s, factor=float(torch.reciprocal(g)), ct_global=float(g))


def _int_gen(bits, group, sdt, sym, act):
    def gen(seed, layer, expert, proj):
        r, c = SHAPE[proj]
        g = _g(seed, layer, expert, proj)
        gs = c if group < 0 else group
        q = torch.randint(0, 1 << bits, (r, c), generator=g)
        s = S.rand_scales((r, c // gs), sdt, g, -7, -4)
        z = None if sym else torch.randint(0, 1 << bits, (r, c // gs), generator=g)
        gi = S.random_g_idx(c, gs, _shared_g(seed, layer, expert, proj)) if act else None
        return Proj(q, s, z=z, gi=gi)

    return gen


def _fp8_gen(seed, layer, expert, proj):
    r, c = SHAPE[proj]
    g = _g(seed, layer, expert, proj)
    q = S.fp8_bytes((r, c), g).to(torch.int64)
    s = S.rand_scales((-(-r // 128), c // 128), torch.float32, g, -6, -3)
    return Proj(q, s)


def _mx_gen(seed, layer, expert, proj):
    r, c = SHAPE[proj]
    g = _g(seed, layer, expert, proj)
    q = torch.randint(0, 16, (r, c), generator=g)
    e = torch.randint(115, 130, (r, c // 32), generator=g).to(torch.uint8)
    return Proj(q, e.view(torch.float8_e8m0fnu))


#: ggml types per layer and projection (gate, up, down): the unsloth UD-IQ4_XS mix the first GGUF boot ran (IQ3_S / IQ4_XS gate+up,
#: IQ4_NL / Q8_0 down), one layer each
GGUF_TYPES = {0: ("IQ3_S", "IQ3_S", "IQ4_NL"), 1: ("IQ4_XS", "IQ4_XS", "Q8_0")}


def _ggml_id(name: str) -> int:
    from gguf.constants import GGMLQuantizationType as Q

    return int(Q[name].value)


def gen_gguf(seed, layer, expert, proj):
    from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType as Q

    r, c = SHAPE[proj]
    tname = GGUF_TYPES[layer][PROJS.index(proj)]
    qt = Q[tname]
    bv, bb = GGML_QUANT_SIZES[qt]
    rb = c // bv * bb
    g = _g(seed, layer, expert, proj)
    b = torch.randint(0, 256, (r, rb), generator=g, dtype=torch.uint8)
    v = b.view(r, c // bv, bb)
    v[:, :, 0:2] = torch.full((r, c // bv), 0.02, dtype=torch.float16).view(torch.uint8).view(r, c // bv, 2)  # a finite fp16 d
    return Proj(torch.zeros(0, dtype=torch.int64), torch.zeros(0), ggml_type=int(qt.value), blocks=b)


#: EXL3 (formhp-exl3-1121): the bit rates (K gate/up, K down) of the two layers -- mixed, as the mixed checkpoints of the model are
EXL3_BITS = {0: (4, 4), 1: (3, 5)}


def gen_exl3(seed, layer, expert, proj):
    """A random trellis (every 16-bit pattern is a valid bit stream), small random sign-scale vectors, the mul1 codebook."""
    r, c = SHAPE[proj]                                        # weight [r = out, c = in]
    k = EXL3_BITS[layer][1 if proj == "down_proj" else 0]
    g = _g(seed, layer, expert, proj)
    tr = torch.randint(-32768, 32768, (c // 16, r // 16, 16 * k), generator=g, dtype=torch.int32).to(torch.int16)
    suh = (torch.randn(c, generator=g) * 0.05).to(torch.float16)
    svh = (torch.randn(r, generator=g) * 0.05).to(torch.float16)
    return Proj(torch.zeros(0, dtype=torch.int64), torch.zeros(0), trellis=tr, suh=suh, svh=svh, codebook="mul1")


# ---------------------------------------------------------------------------------------------------------------------
# truth: float64 weights straight from the integers
# ---------------------------------------------------------------------------------------------------------------------
def _groups(p: Proj, cols: int, group: int):
    gs = cols if group < 0 else group
    return p.gi.to(torch.int64) if p.gi is not None else torch.arange(cols) // gs


def _truth_int(bits, group, sym):
    def truth(p: Proj, r: int, c: int):
        gi = _groups(p, c, group)
        s = p.s.to(torch.float64)[:, gi]
        z = float(1 << (bits - 1)) if sym else p.z.to(torch.float64)[:, gi]
        return (p.q.to(torch.float64) - z) * s

    return truth


_E2M1 = torch.tensor(S.E2M1, dtype=torch.float64)


def truth_nvfp4(p: Proj, r: int, c: int):
    s = p.s.to(torch.float64).repeat_interleave(16, 1)
    return _E2M1[p.q] * s * float(p.factor)


def truth_mx(p: Proj, r: int, c: int):
    e = p.s.view(torch.uint8).to(torch.float64)
    return _E2M1[p.q] * torch.pow(2.0, e - 127).repeat_interleave(32, 1)


def truth_fp8(p: Proj, r: int, c: int):
    w = p.q.to(torch.uint8).view(torch.float8_e4m3fn).to(torch.float64)
    s = p.s.to(torch.float64).repeat_interleave(128, 0)[:r].repeat_interleave(128, 1)
    return w * s


def truth_gguf(p: Proj, r: int, c: int):
    from gguf.constants import GGMLQuantizationType as Q
    from gguf.quants import dequantize

    return torch.from_numpy(dequantize(p.blocks.numpy(), Q(int(p.ggml_type))).astype(np.float64)).reshape(r, c)


# ---------------------------------------------------------------------------------------------------------------------
# records (canonical Projection straight from the integers)
# ---------------------------------------------------------------------------------------------------------------------
def truth_exl3(p: Proj, r: int, c: int):
    """float64 [r, c] through the reference codec (flliper.srt.expfmt.exl3_codec: checked against the real checkpoint's weights)."""
    from flliper.srt.expfmt import exl3_codec

    w = exl3_codec.reconstruct_weight(p.trellis.numpy(), p.suh.numpy(), p.svh.numpy(), p.codebook, torch_layout=True)
    assert w.shape == (r, c)
    return torch.from_numpy(w.astype("float64"))


def rec_exl3(p: Proj, r: int, c: int):
    from flliper.srt.expfmt import exl3_codec
    from flliper.srt.expfmt.record import Projection

    return Projection(p.trellis, torch.cat([p.suh, p.svh]), 1.0, None, None, int(exl3_codec.CODEBOOKS[p.codebook]))


def ck_exl3(p, r, c):
    return {"trellis": p.trellis, "suh": p.suh, "svh": p.svh, p.codebook: torch.zeros((), dtype=torch.int32)}


def cfg_exl3(root):
    _write(root, cfg={"model_type": "qwen4_exp", "quantization_config": {"quant_method": "exl3", "version": "1.4.4", "bits": 4.05,
                                                                          "head_bits": 6, "codebook": "mul1", "mtp_bits": 4}})


def _rec_bits(bits):
    def rec(p: Proj, r: int, c: int):
        from flliper.srt.expfmt.loaders import grouped_common as gcm
        from flliper.srt.expfmt.record import Projection

        codes = gcm.pack_bitstream(p.q.to(torch.uint8), bits)
        if p.z is None and p.gi is None and p.factor == 1.0:
            return Projection(codes, p.s.contiguous(), 1.0)
        return Projection(codes, p.s.contiguous(), float(p.factor), None if p.z is None else p.z.to(torch.uint8).contiguous(),
                          None if p.gi is None else p.gi.to(torch.int32).contiguous())

    return rec


def rec_fp8(p: Proj, r: int, c: int):
    from flliper.srt.expfmt.record import Projection

    return Projection(p.q.to(torch.uint8).contiguous(), p.s.contiguous(), 1.0)


def rec_gguf(p: Proj, r: int, c: int):
    from flliper.srt.expfmt.record import Projection

    return Projection(p.blocks.clone(), torch.empty((r, 0), dtype=torch.uint8), 1.0, None, None, int(p.ggml_type))


# ---------------------------------------------------------------------------------------------------------------------
# checkpoint tensors per convention (the exporters' own names and packings)
# ---------------------------------------------------------------------------------------------------------------------
def ck_nvfp4(p, r, c):
    from flliper.srt.expfmt.loaders import grouped_common as gcm

    return {"weight": gcm.pack_bitstream(p.q.to(torch.uint8), 4), "weight_scale": p.s,
            "weight_scale_2": torch.tensor(p.factor, dtype=torch.float32), "input_scale": torch.tensor(1.0, dtype=torch.float32)}


def ck_ct_nvfp4(p, r, c):
    """compressed-tensors ``nvfp4-pack-quantized`` (the real RedHatAI header: weight_packed U8 [N, K/2], weight_scale F8_E4M3 [N, K/16],
    weight_global_scale F32 [1], input_global_scale F32 [1]); the W4A4 export's ``input_global_scale`` is shipped too (the adapter drops it)"""
    from flliper.srt.expfmt.loaders import grouped_common as gcm

    return {"weight_packed": gcm.pack_bitstream(p.q.to(torch.uint8), 4), "weight_scale": p.s,
            "weight_global_scale": torch.tensor([p.ct_global], dtype=torch.float32),
            "input_global_scale": torch.tensor([812.0], dtype=torch.float32)}


def ck_ct_sym4(p, r, c):
    q_s = (p.q - 8).to(torch.int8)
    return {"weight_packed": S.ct_pack_to_int32(q_s, 4, 1), "weight_scale": p.s,
            "weight_shape": torch.tensor([r, c], dtype=torch.int64)}


def ck_gptq_sym4(p, r, c):
    gs = 128
    ck = {"qweight": S.gptq_pack_rows(p.q.t().contiguous(), 4),
          "qzeros": S.gptq_pack_cols(torch.full((c // gs, r), 7), 4),     # v1: stored zero - 1 (true zero 8)
          "scales": p.s.t().contiguous(),
          "g_idx": (p.gi if p.gi is not None else torch.arange(c, dtype=torch.int32) // gs).to(torch.int32)}
    return ck


def ck_ct_awq(p, r, c):
    q_s = (p.q - 8).to(torch.int8)
    z_s = (p.z - 8).to(torch.int8)
    return {"weight_packed": S.ct_pack_to_int32(q_s, 4, 1), "weight_scale": p.s,
            "weight_zero_point": S.ct_pack_to_int32(z_s, 4, 0), "weight_shape": torch.tensor([r, c], dtype=torch.int64)}


def ck_ct_int8(p, r, c):
    return {"weight": (p.q - 128).to(torch.int8), "weight_scale": p.s}


def ck_ct_int8_pack(p, r, c):
    """compressed-tensors ``pack-quantized`` int8 channel (llm-compressor W8A16: four codes per int32 along K, + 128)."""
    return {"weight_packed": S.ct_pack_to_int32((p.q - 128).to(torch.int8), 8, 1), "weight_scale": p.s,
            "weight_shape": torch.tensor([r, c], dtype=torch.int64)}


def ck_fp8(p, r, c):
    return {"weight": p.q.to(torch.uint8).view(torch.float8_e4m3fn), "weight_scale_inv": p.s}


def ck_mx(p, r, c):
    from flliper.srt.expfmt.loaders import grouped_common as gcm

    return {"weight_packed": gcm.pack_bitstream(p.q.to(torch.uint8), 4), "weight_scale": p.s.view(torch.uint8)}


# ---------------------------------------------------------------------------------------------------------------------
# config files
# ---------------------------------------------------------------------------------------------------------------------
def _write(root, cfg=None, hq=None):
    with open(os.path.join(root, "config.json"), "w") as fh:
        json.dump(cfg if cfg is not None else {"architectures": ["Qwen4ExpForConditionalGeneration"]}, fh)
    if hq is not None:
        with open(os.path.join(root, "hf_quant_config.json"), "w") as fh:
            json.dump(hq, fh)


def cfg_nvfp4(root):
    _write(root, hq={"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "NVFP4", "group_size": 16}})


def _ct(weights, fmt, acts=None):
    return {"architectures": ["Qwen4ExpForConditionalGeneration"],
            "quantization_config": {"quant_method": "compressed-tensors", "format": fmt, "config_groups": {"group_0": {
                "format": fmt, "targets": ["re:.*mlp\\.experts.*"], "input_activations": acts, "weights": weights}}}}


#: ``quantization_config`` of the Hugging Face export RedHatAI/Qwen3-30B-A3B-NVFP4 (compressed-tensors, read 31.10.2026): targets ``Linear``, W4A4 (input_activations
#: tensor_group g16 dynamic local), ignore = the 48 router gates + lm_head
REDHATAI_NVFP4_QCONFIG = {
    "config_groups": {"group_0": {
        "input_activations": {"actorder": None, "block_structure": None, "dynamic": "local", "group_size": 16, "num_bits": 4, "observer": "minmax",
                              "observer_kwargs": {}, "strategy": "tensor_group", "symmetric": True, "type": "float"},
        "output_activations": None, "targets": ["Linear"],
        "weights": {"actorder": None, "block_structure": None, "dynamic": False, "group_size": 16, "num_bits": 4, "observer": "minmax",
                    "observer_kwargs": {}, "strategy": "tensor_group", "symmetric": True, "type": "float"}}},
    "format": "nvfp4-pack-quantized", "global_compression_ratio": None,
    "ignore": [f"model.layers.{i}.mlp.gate" for i in range(48)] + ["lm_head"], "kv_cache_scheme": None,
    "quant_method": "compressed-tensors", "quantization_status": "compressed"}


def cfg_ct_nvfp4(root):
    import copy

    _write(root, {"architectures": ["Qwen4ExpForConditionalGeneration"], "quantization_config": copy.deepcopy(REDHATAI_NVFP4_QCONFIG)})


def cfg_ct_sym4(root):
    _write(root, _ct({"num_bits": 4, "type": "int", "symmetric": True, "strategy": "group", "group_size": 128}, "pack-quantized"))


def cfg_ct_awq(root):   # the cyankiwi export as read 30.10.
    _write(root, _ct({"num_bits": 4, "type": "int", "symmetric": False, "strategy": "group", "group_size": 32,
                      "zp_dtype": "torch.int8"}, "pack-quantized"))


def cfg_ct_int8(root):
    _write(root, _ct({"num_bits": 8, "type": "int", "symmetric": True, "strategy": "channel"}, "int-quantized"))


def cfg_ct_int8_pack(root):
    _write(root, _ct({"num_bits": 8, "type": "int", "symmetric": True, "strategy": "channel"}, "pack-quantized"))


def cfg_ct_mx(root):
    _write(root, _ct({"num_bits": 4, "type": "float", "symmetric": True, "strategy": "group", "group_size": 32},
                     "mxfp4-pack-quantized"))


def cfg_gptq(act):
    def w(root):
        _write(root, {"architectures": ["Qwen4ExpForConditionalGeneration"], "quantization_config": {
            "quant_method": "gptq", "bits": 4, "group_size": 128, "sym": True, "desc_act": act, "checkpoint_format": "gptq"}})

    return w


def cfg_fp8(root):
    _write(root, {"architectures": ["Qwen4ExpForConditionalGeneration"], "quantization_config": {
        "quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128], "activation_scheme": "dynamic"}})


def cfg_gguf(root):
    _write(root, {"architectures": ["Qwen4ExpForConditionalGeneration"]})


# ---------------------------------------------------------------------------------------------------------------------
# the cases
# ---------------------------------------------------------------------------------------------------------------------
def _dk(**kw):
    return lambda d: all(getattr(d, k) == v for k, v in kw.items())


CASES: List[Case] = [
    Case("nvfp4", "NVFP4 (ModelOpt)", "nvfp4", 1e-5, gen_nvfp4, ck_nvfp4, cfg_nvfp4, truth_nvfp4, _rec_bits(4),
         _dk(number="fp4-e2m1", bits=4, group_size=16, second_scale="global"),
         desc=dict(number="fp4-e2m1", bits=4, group_size=16, scale_dtype="float8_e4m3fn", packing="modelopt", second_scale="global",
                   second_scale_dtype="float32")),
    Case("ct_nvfp4", "NVFP4 (compressed-tensors nvfp4-pack-quantized: weight_global_scale = 1 / ModelOpt weight_scale_2)", "nvfp4", 1e-5,
         gen_ct_nvfp4, ck_ct_nvfp4, cfg_ct_nvfp4, truth_nvfp4, _rec_bits(4),
         _dk(number="fp4-e2m1", bits=4, group_size=16, second_scale="global"),
         desc=dict(number="fp4-e2m1", bits=4, group_size=16, scale_dtype="float8_e4m3fn", packing="ct-pack-quantized", second_scale="global",
                   second_scale_dtype="float32")),
    Case("int4g128", "int4 g128 sym (compressed-tensors / AutoRound)", "int4g128", 1e-5,
         _int_gen(4, 128, torch.float16, True, False), ck_ct_sym4, cfg_ct_sym4, _truth_int(4, 128, True), _rec_bits(4),
         _dk(number="int-sym", bits=4, group_size=128),
         desc=dict(number="int-sym", bits=4, group_size=128, scale_dtype="float16", packing="ct-pack-quantized")),
    Case("awq_g32zp", "int4 g32 asym + zero point (cyankiwi AWQ, ct pack-quantized)", "grouped", 1e-5,
         _int_gen(4, 32, torch.bfloat16, False, False), ck_ct_awq, cfg_ct_awq, _truth_int(4, 32, False), _rec_bits(4),
         _dk(number="int-zp", bits=4, group_size=32),
         desc=dict(number="int-zp", bits=4, group_size=32, scale_dtype="bfloat16", packing="ct-pack-quantized", zp_dtype="int4")),
    Case("gptq", "GPTQ int4 g128 sym", "int4g128", 1e-5, _int_gen(4, 128, torch.float16, True, False), ck_gptq_sym4,
         cfg_gptq(False), _truth_int(4, 128, True), _rec_bits(4), _dk(number="int-sym", bits=4, group_size=128),
         desc=dict(number="int-sym", bits=4, group_size=128, scale_dtype="float16", packing="gptq")),
    Case("gptq_act", "GPTQ int4 g128 sym desc_act (act_order, g_idx)", "grouped", 1e-5,
         _int_gen(4, 128, torch.float16, True, True), ck_gptq_sym4, cfg_gptq(True), _truth_int(4, 128, True), _rec_bits(4),
         _dk(number="int-sym", bits=4, group_size=128, act_order=True),
         desc=dict(number="int-sym", bits=4, group_size=128, scale_dtype="float16", packing="gptq", act_order=True)),
    Case("int8", "int8 sym per channel (compressed-tensors int-quantized)", "grouped", 1e-5,
         _int_gen(8, -1, torch.bfloat16, True, False), ck_ct_int8, cfg_ct_int8, _truth_int(8, -1, True), _rec_bits(8),
         _dk(number="int-sym", bits=8, group_size=-1),
         desc=dict(number="int-sym", bits=8, group_size=-1, scale_dtype="bfloat16", packing="ct-int-quantized")),
    Case("int8_pack", "int8 sym per channel (compressed-tensors pack-quantized = the llm-compressor W8A16 export)", "grouped", 1e-5,
         _int_gen(8, -1, torch.bfloat16, True, False), ck_ct_int8_pack, cfg_ct_int8_pack, _truth_int(8, -1, True), _rec_bits(8),
         _dk(number="int-sym", bits=8, group_size=-1),
         desc=dict(number="int-sym", bits=8, group_size=-1, scale_dtype="bfloat16", packing="ct-pack-quantized")),
    Case("fp8", "FP8 e4m3 block [128, 128] (weight_scale_inv)", "grouped", 1e-5, _fp8_gen, ck_fp8, cfg_fp8, truth_fp8, rec_fp8,
         _dk(number="fp8-e4m3", bits=8, block_rows=128),
         desc=dict(number="fp8-e4m3", bits=8, group_size=128, scale_dtype="float32", packing="fp8-block", block_rows=128)),
    Case("mxfp4", "MXFP4 e2m1 g32 e8m0 (compressed-tensors mxfp4-pack-quantized)", "grouped", 1e-5, _mx_gen, ck_mx, cfg_ct_mx,
         truth_mx, _rec_bits(4), _dk(number="fp4-e2m1", bits=4, group_size=32, scale_dtype="float8_e8m0fnu"),
         desc=dict(number="fp4-e2m1", bits=4, group_size=32, scale_dtype="float8_e8m0fnu", packing="ct-pack-quantized")),
    Case("gguf", "GGUF IQ3_S / IQ4_XS / IQ4_NL / Q8_0 mixed per layer (llama.cpp q8 arithmetic)", "gguf", 3e-2, gen_gguf, None,
         cfg_gguf, truth_gguf, rec_gguf, _dk(packing="gguf-block"), gguf_types=GGUF_TYPES),
    Case("exl3", "EXL3 trellis K 4/4 and 3/5 mixed per layer, codebook mul1 (ExLlamaV3)", "exl3", 1e-5, gen_exl3, ck_exl3, cfg_exl3,
         truth_exl3, rec_exl3, _dk(packing="exl3", number="trellis"), note="one byte form on every tier (layout identity)"),
]
CASE_BY_ID = {c.id: c for c in CASES}
IDS = [c.id for c in CASES]


# ---------------------------------------------------------------------------------------------------------------------
# the data of one case: projections, records, truth, the written checkpoint
# ---------------------------------------------------------------------------------------------------------------------
class Data:
    """All ``LAYERS x EXPERTS x 3`` projections of one case (integers), lazily turned into records / truth."""

    def __init__(self, case: Case, seed: int = 1):
        self.case = case
        self.seed = seed
        self.p: Dict[Tuple[int, int, str], Proj] = {(l, e, pr): case.gen(seed, l, e, pr)
                                                    for l in range(LAYERS) for e in range(EXPERTS) for pr in PROJS}

    def proj(self, l, e, pr) -> Proj:
        return self.p[(int(l), int(e), pr)]

    def record(self, l, e, pr):
        r, c = SHAPE[pr]
        return self.case.record(self.proj(l, e, pr), r, c)

    def expert(self, l, e):
        return tuple(self.record(l, e, pr) for pr in PROJS)

    def experts(self, l, ids=None):
        return [self.expert(l, e) for e in (range(EXPERTS) if ids is None else ids)]

    def truth(self, l, e, pr) -> torch.Tensor:
        r, c = SHAPE[pr]
        return self.case.truth(self.proj(l, e, pr), r, c)

    def oracle(self, l, e, x: torch.Tensor) -> torch.Tensor:
        """float64 swiglu expert from the truth weights: down( silu(gate x) * (up x) )."""
        xd = x.to(torch.float64)
        gv, uv = xd @ self.truth(l, e, "gate_proj").T, xd @ self.truth(l, e, "up_proj").T
        return (gv / (1 + torch.exp(-gv)) * uv) @ self.truth(l, e, "down_proj").T

    # ---- the checkpoint on disk -------------------------------------------------------------------------------------
    def write(self, root: str) -> str:
        os.makedirs(root, exist_ok=True)
        self.case.write_config(root)
        if self.case.id == "gguf":
            self._write_gguf(root)
        else:
            self._write_safetensors(root)
        return root

    def _write_safetensors(self, root: str) -> None:
        from safetensors.torch import save_file

        tensors: Dict[str, torch.Tensor] = {}
        for (l, e, pr), p in self.p.items():
            r, c = SHAPE[pr]
            base = f"model.language_model.layers.{l}.mlp.experts.{e}.{pr}"
            for suf, t in self.case.tensors(p, r, c).items():
                tensors[f"{base}.{suf}"] = t.contiguous()
        save_file(tensors, os.path.join(root, "model.safetensors"))
        with open(os.path.join(root, "model.safetensors.index.json"), "w") as fh:
            json.dump({"weight_map": {k: "model.safetensors" for k in tensors}}, fh)

    def _write_gguf(self, root: str) -> None:
        import gguf
        from gguf.constants import GGMLQuantizationType as Q

        w = gguf.GGUFWriter(os.path.join(root, "synthetic.gguf"), "qwen4exp")
        w.add_block_count(LAYERS)
        for l in range(LAYERS):
            for pr, tn in zip(PROJS, GGUF_TYPES[l]):
                arr = np.stack([self.proj(l, e, pr).blocks.numpy() for e in range(EXPERTS)])
                w.add_tensor(f"blk.{l}.ffn_{pr.split('_')[0]}_exps.weight", arr, raw_dtype=Q[tn])
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()


def x_batch(t: int = 3, seed: int = 5) -> torch.Tensor:
    """bf16-exact activations [t, H] (every CPU kernel reads them as fp32; bf16-representable so a16 / bf16 paths agree)."""
    return (torch.randn(t, H, generator=S.gen(seed)) * 0.3).to(torch.bfloat16).to(torch.float32)
