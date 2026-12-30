# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-more-1030: load adapters of FP8 (E4M3FN) experts -> the canonical group record (fp8-e4m3, codes = the shipped
bytes, value = e4m3(code) x scale). Form B computes them W8A16: the weights as shipped, activations bf16 (an FP8 W8A8
checkpoint's dynamic activation quantisation is replaced by the higher bf16 precision, never the other way round).

* ``ct-fp8`` -- compressed-tensors ``float`` 8 bit (``float-quantized``): ``weight`` float8_e4m3fn [N, K], ``weight_scale``
  per ``channel`` [N, 1] | ``block`` [ceil(N/bn), K/bk] (block_structure [bn, bk]) | ``group`` [N, K/g] | ``tensor`` [1].
* ``fp8-block`` -- Hugging Face / DeepSeek / Qwen native ``quant_method: fp8``: ``weight`` float8_e4m3fn [N, K] and
  ``weight_scale_inv`` float32 [ceil(N/bn), ceil(K/bk)] for ``weight_block_size`` [bn, bk] (the "inv" is multiplied, as every
  loader does), or a per-tensor ``weight_scale`` without block size.

Descriptor mapping: block [bn, bk] -> group bk, block_rows bn; channel -> group -1; tensor -> group -1, block_rows 1 (the
CHANNEL form: formhp-fp8t-1031 -- the shipped tensor scale is broadcast over the rows of ITS projection in ``fp8_from_tensors``, an
exact broadcast, no new value). The older ``TENSOR_ROWS`` form (one scale row for every row of a projection) could not be joined
into w13 = [gate; up] (``_cat_rows`` refused: gate and up carry SEPARATE tensor scales and a block of 2^24 rows straddles the
seam), so a per-tensor FP8 checkpoint died at the arena build. K must be a multiple of bk (scale columns = K / bk).

Fremdprojekte: compressed-tensors ``QuantizationStrategy`` (Apache-2.0); DeepSeek-V3 / Qwen3 FP8 checkpoint convention
(``weight_scale_inv``, ``weight_block_size``); vLLM ``Fp8LinearMethod`` / ``prepare_moe_fp8_layer_for_marlin`` (Apache-2.0) --
semantics only.
"""

from __future__ import annotations

from typing import Optional

import torch

from flliper.srt.expfmt.loaders.ct_scheme import ct_scheme, peek_expert_tensors
from flliper.srt.expfmt.loaders.grouped_common import make_projection, quant_config
from flliper.srt.expfmt.descriptor import ExpertFormatError, FormatDescriptor
from flliper.srt.expfmt.registry import LoadAdapter, register_adapter

__all__ = ["TENSOR_ROWS", "detect_ct_fp8", "detect_fp8_block", "fp8_from_tensors", "FP8_ADAPTERS"]

#: block_rows of a per-tensor scale: larger than any projection's rows, so ONE scale row covers the matrix
TENSOR_ROWS = 1 << 24


def detect_ct_fp8(model_dir, cfg, hq):
    s = ct_scheme(cfg)
    if s is None or s.kind != "float" or s.bits != 8:
        return None
    if s.fmt not in ("float-quantized", "naive-quantized"):
        raise ExpertFormatError(f"compressed-tensors float8 format {s.fmt!r} is not a packing this adapter reads")
    hdr = peek_expert_tensors(model_dir, ("weight_scale",))
    sd = hdr["weight_scale"][0] if "weight_scale" in hdr else (s.scale_dtype or "float32")
    if s.strategy == "channel":
        g, br = -1, 1
    elif s.strategy == "tensor":
        g, br = -1, 1       # the channel form (fp8_from_tensors broadcasts the one scale over the projection's rows)
    elif s.strategy == "group":
        g, br = int(s.group_size), 1
    elif s.strategy == "block" and s.block:
        br, g = int(s.block[0]), int(s.block[1])
    else:
        raise ExpertFormatError(f"compressed-tensors float8 strategy {s.strategy!r} / block {s.block}: not a group format")
    d = FormatDescriptor("fp8-e4m3", 8, g, sd, "ct-float-quantized", block_rows=br)
    an = f"; shipped activations {s.activations} run in bf16 (higher)" if s.activations else ""
    return d, f"config.json compressed-tensors {s.group_name}: float8 e4m3 {s.strategy} {s.block or ''} scales {sd}{an}"


def detect_fp8_block(model_dir, cfg, hq):
    q = quant_config(cfg)
    if q is None or str(q.get("quant_method") or "").lower() != "fp8":
        return None
    fmt = str(q.get("fmt") or "e4m3").lower()
    if fmt != "e4m3":
        raise ExpertFormatError(f"native fp8 fmt {fmt!r}: only e4m3 is a known expert format")
    blk = q.get("weight_block_size")
    if blk:
        bn, bk = int(blk[0]), int(blk[1])
        hdr = peek_expert_tensors(model_dir, ("weight_scale_inv",))
        # the two block-scale conventions (strata's distinction): an F32 inverse (DeepSeek-V3 / Qwen3) or E8M0 exponents
        # ("scale_fmt": "ue8m0", shipped as F8_E8M0 or raw U8)
        sd = hdr["weight_scale_inv"][0] if "weight_scale_inv" in hdr else \
            ("float8_e8m0fnu" if str(q.get("scale_fmt") or "").lower() == "ue8m0" else "float32")
        if sd == "uint8":
            sd = "float8_e8m0fnu"
        d = FormatDescriptor("fp8-e4m3", 8, bk, sd, "fp8-block", block_rows=bn)
        ev = f"block [{bn}, {bk}] weight_scale_inv {sd}"
    else:
        hdr = peek_expert_tensors(model_dir, ("weight_scale",))
        sd = hdr["weight_scale"][0] if "weight_scale" in hdr else "float32"
        d = FormatDescriptor("fp8-e4m3", 8, -1, sd, "fp8-block", block_rows=1)    # channel form: see fp8_from_tensors
        ev = f"per-tensor weight_scale {sd} (broadcast per projection row, no requantisation)"
    act = str(q.get("activation_scheme") or "")
    return d, f"config.json quant_method fp8 e4m3 {ev}" + (f"; shipped activations {act} run in bf16 (higher)" if act else "")


def fp8_from_tensors(r, name="", desc: Optional[FormatDescriptor] = None):
    """FP8 -> record: the weight bytes as codes, the scale tensor as shipped (reshaped to [scale rows, K / group])."""
    from flliper.srt.expfmt.formats.grouped import boot_descriptor

    d = desc or boot_descriptor("fp8-e4m3")
    w = r.get("weight")
    if w is None or w.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise ExpertFormatError(f"{name}: weight {None if w is None else w.dtype} is not float8_e4m3fn")
    codes = w.contiguous().view(torch.uint8)
    n, k = int(codes.shape[0]), int(codes.shape[1])
    sc = r.get("weight_scale_inv")
    if sc is None:
        sc = r.get("weight_scale")
    if sc is None:
        raise ExpertFormatError(f"{name}: no weight_scale / weight_scale_inv")
    g = k if d.group_size < 0 else int(d.group_size)
    if d.scale_dtype == "float8_e8m0fnu" and sc.dtype == torch.uint8:
        sc = sc.view(torch.float8_e8m0fnu)
    if int(d.block_rows) == 1 and d.group_size < 0 and sc.numel() == 1 and n > 1:
        # a per-tensor scale of the CHANNEL descriptor: the shipped value on every row of this projection (gate and up carry their
        # own, so w13 = [gate; up] holds each projection's scale on its own rows -- never the max of the two)
        sc = sc.reshape(1, 1).expand(n, 1)
    rows = -(-n // int(d.block_rows))
    if sc.numel() != rows * (k // g):
        raise ExpertFormatError(f"{name}: scale {tuple(sc.shape)} does not hold {rows} x {k // g} values for weight {(n, k)}")
    return make_projection(d, codes, sc.reshape(rows, k // g).contiguous(), name=name)


FP8_ADAPTERS = (
    LoadAdapter("ct-fp8", "grouped", detect_ct_fp8, ("weight_scale", "weight"), fp8_from_tensors),
    LoadAdapter("fp8-block", "grouped", detect_fp8_block, ("weight", "weight_scale_inv", "weight_scale"), fp8_from_tensors),
)
for _ad in FP8_ADAPTERS:
    register_adapter(_ad, replace=True)
