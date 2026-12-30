# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5 family (NemoChonk-Nano-95B-A7B): the text stack, the normal way (no Form B, no PF2b, no MTP, no vision).

40 blocks on a wide residual of 3 streams. A block is a mixer -- Gated DeltaProduct (GDP: the gated delta rule with 3
Householder updates per token) or sparse multi-query attention (16 query heads, ONE key/value head, no positional encoding,
a DSA indexer picks the top 2048 tokens) -- and at most one feed-forward: dense, or a latent shortcut MoE (512 MXFP4
experts 768 -> 4096 -> 768 with a tanh-clamped squared ReLU, sigmoid router with a load-balancing bias, read from the block's
START, plus a shared expert read after the mixer).

Kernels:
  * GDP -- fla's ``chunk_gated_delta_rule`` over the 3x expanded sequence (decay on a token's first step, the query reads on
    its last): the way of the Mistral reference on cards without the SM90 / SM100 GDP kernels. Short runs (decode) take
    fla's recurrent kernel over the same expansion. Off CUDA (unit tests) the same expansion runs through a torch loop.
  * sparse MQA -- a gather-and-attend in torch over the indexer's top-k rows (any length, chunked over queries).
  * experts -- ``reference``: the selected experts are decoded from MXFP4 on the device and run as BF16 GEMMs.

Rounding: the model dtype is bfloat16 (float32 in the unit tests); norms, the residual read / write, the decay and beta
gates, the router and the delta rule's state are float32, as in the reference.

Fremdprojekte: mistral/Mistral5-NemoChonk-Preview (vLLM fork @16916ca, Apache-2.0) -- Rechenvorschrift: model.py, gdp.py
(``_expand_householder_updates``), moe.py (``sigmoid_bias_routing``, ``clamped_relu2``), wide_residual.py, indexer.py,
sparse_mqa.py; sgl-project/sglang PR #59290 (Apache-2.0) -- models/nemotron_shortcut.py, models/mistral_large_5.py (module
split, loader conventions); fla (MIT, in this tree) -- the delta rule kernels; llama.cpp src/models/nemochonk.cpp (MIT) --
cross-read. Tested against the plain reference ``test/registered/unit/models/nc_ref.py``.
"""
from __future__ import annotations

import contextlib
import logging
import math
import os
import re
import threading
import types
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as _TF
from torch import nn

from flliper.srt import formhp_answer_guard as _answers
from flliper.srt import formhp_window_fork as _fork
from flliper.srt import formhp_pfgraph as _pfgraph  # the Form B host's prefill graph: the mixers are breaks of a captured body
from flliper.srt import formhp_qsacard as _qsacard  # nemochonk-1219 (p10): the indexer's CARD ms of a prefill round (imports feature_effect only)
from flliper.srt.formhp_denseclock import dense_mark, paused as _dense_paused
from flliper.srt.formhp_pfdense import sp_begin as _pfd_begin, sp_end as _pfd_end  # explicit spans of FORMHP-PFDENSE (no-op unless sampled)
from flliper.srt.configs.mistral_large_5 import (FFN_DENSE, FFN_MOE, FFN_NONE, KIND_FP8_SCALE, KIND_MTP, KIND_PARAM,
                                                 KIND_VISION, MIXER_GDP, Assignment, BlockSpec, MistralLarge5Config,
                                                 map_checkpoint_name, map_mtp_name, state_mode, sublayer_index)
from flliper.srt import projection as _projection
from flliper.srt.models import ml5_exl3 as _x3  # formhp-422b-1222: the dense projections of an EXL3 checkpoint, packed
from flliper.srt.models import ml5_mxfp8 as _mx  # nemochonk-1220 (MXFP8): Basalt's pack rule, the product (W8A16, 1222), the GEMMs' layouts
from flliper.kernels.ops.gemm import ml5_mmvf as _mmvf  # nemochonk-1221 (mmvf): the BF16 projections of the decode window's rows
from flliper.kernels.ops.layernorm import ml5_ln as _ln_k  # nemochonk-1221 (ln1): the indexer's layer norms as one kernel each

logger = logging.getLogger(__name__)


class _MxFunctional:
    """``torch.nn.functional`` for this module, with a ``linear`` that also takes an MXFP8 projection -- a parameter carrying ``.mx``
    (:class:`ml5_mxfp8.MxView`: E4M3 codes + blocked UE8M0 scales) or the GDP mixer's fused input projection (:class:`ml5_mxfp8.MxCat`)
    -- and computes it W8A16 (ml5_mxfp8.mx_linear: BF16 activations; W8A8 only under the named switch
    FLLIPER_ML5_MXFP8_ACT=e4m3). Every
    ``F.linear`` call site of the module stays as it is (nemochonk-1220); any other function
    is torch's own."""

    def __getattr__(self, name):
        return getattr(_TF, name)

    @staticmethod
    def linear(x, weight, bias=None):
        if isinstance(weight, _x3.X3Weight):                   # formhp-422b-1222: an EXL3 projection, multiplied from its packed rows
            return _x3.linear(x, weight, bias)
        if isinstance(weight, _mx.MxCat):
            return _mx.mx_linear(x, weight, bias)
        mx = getattr(weight, "mx", None)
        if mx is not None:
            return _mx.mx_linear(x, mx, bias)
        return _TF.linear(x, weight, bias)


F = _MxFunctional()


def _lin16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """nemochonk-1221 (mmvf, main): a BF16 projection of the decode window's rows (<= ml5_mmvf.ROWS_MAX) through the
    mmvf kernel -- one block a few output columns, float32 sums, no split-K -- instead of cuBLAS's one-warp tiles; a prefill / chunk,
    the CPU and FLLIPER_ML5_MMVF=0 keep F.linear. The same BF16 values; only the summation order is the kernel's (named)."""
    if isinstance(w, _x3.X3Weight):
        return _x3.linear(x, w)
    y = _mmvf.linear_small(x, w)
    return F.linear(x, w) if y is None else y


_MX_PART_SCOPE: List[str] = []


@contextlib.contextmanager
def _mx_part(part: str):
    """nemochonk-1221 (mx3): every projection declared inside belongs to ``part`` (the MTP head builds the same mixer / MoE classes as
    the text model: its SDSA, indexer and shared expert are the "mtp" part, not "qat")."""
    _MX_PART_SCOPE.append(part)
    try:
        yield
    finally:
        _MX_PART_SCOPE.pop()


def _mx_declare(mod: nn.Module, rule: str, *names: str, part: str = "qat") -> List[str]:
    """nemochonk-1220 (MXFP8): the named [N, K] projections of ``mod`` (declared in the model dtype, on meta in the serving builds)
    become the MXFP8 storage -- codes uint8 [N, K] under the same name and the blocked scales ``<name>__mxs`` -- when
    FLLIPER_ML5_MXFP8 is on. Both are ordinary parameters: the materialisation gives them their card, the census counts their
    bytes, the loader packs into them (:func:`mx_bind` hands the product its view after the materialisation). A shape off the
    128 grid (Basalt's blocks: N and K multiples of 128) stays in the model dtype, named in ``mod._mx_kept``. -> names converted.
    nemochonk-1221 (mx3): ``part`` (ml5_mxfp8.PARTS; an enclosing :func:`_mx_part` wins) with its boot switch -- a part switched
    off keeps its projections in the model dtype, named in ``mod._mx_off`` ({name: part})."""
    part = _MX_PART_SCOPE[-1] if _MX_PART_SCOPE else part
    if not _mx.part_on(part):
        if _mx.on():
            mod.__dict__.setdefault("_mx_off", {}).update({n: part for n in names})
        return []
    rules = mod.__dict__.setdefault("_mx_rules", {})
    parts = mod.__dict__.setdefault("_mx_parts", {})
    kept = mod.__dict__.setdefault("_mx_kept", [])
    done = []
    for n in names:
        p = mod._parameters[n]
        rows, k = int(p.shape[0]), int(p.shape[1])
        if rows % 128 or k % 128:
            kept.append(n)
            continue
        mod._parameters[n] = nn.Parameter(torch.empty((rows, k), dtype=torch.uint8, device=p.device), requires_grad=False)
        mod.register_parameter(n + "__mxs", nn.Parameter(torch.empty(_mx.swizzled_bytes(rows, k), dtype=torch.uint8, device=p.device),
                                                         requires_grad=False))
        rules[n] = rule
        parts[n] = part
        done.append(n)
    return done


def _mx_product_text() -> str:
    """nemochonk-1222 (v100 W8A16): how the text model's MXFP8 products run, for the boot line."""
    if _mx.act_mode("qat") == "bf16":
        from flliper.kernels.ops.gemm import ml5_w8a16 as _w16

        return (f"W8A16 (BF16 activations): the W8A16 kernel <= {min(_mx.decode_rows_max(), _w16.ROWS_MAX)} rows, above the dequantised "
                f"BF16 weight in the unpack scratch + cuBLASLt")
    return f"W8A8 (E4M3 activations, FLLIPER_ML5_MXFP8_ACT=e4m3): b12x <= {_mx.decode_rows_max()} rows, torch scaled_mm above"


def mx_part_counts(model: nn.Module) -> Dict[str, int]:
    """{part: MXFP8 projections declared} of ``model``, every part of ml5_mxfp8.PARTS named (0 when off or absent)."""
    out = {pt: 0 for pt in _mx.PARTS}
    for mod in model.modules():
        for pt in (mod.__dict__.get("_mx_parts") or {}).values():
            out[pt] += 1
    return out


def mx_bind(model: nn.Module, prefix: str = "") -> int:
    """Attach the product's view (``param.mx``: :class:`ml5_mxfp8.MxView` over the codes and the blocked scales) to every MXFP8
    projection of ``model`` that has its storage -- after the materialisation (which makes new parameter objects). ``prefix``: what the views'
    labels put before the module's path. -> views bound."""
    n = 0
    for at, mod in model.named_modules():
        at = f"{prefix}.{at}" if prefix and at else prefix or at
        parts = mod.__dict__.get("_mx_parts") or {}
        fused = getattr(mod, "w_in", None)
        if isinstance(fused, _mx.MxCat):
            fused.mx.label = f"{at}.w_in" if at else "w_in"      # the GDP input projections as the model multiplies them: one view
        for name, rule in (mod.__dict__.get("_mx_rules") or {}).items():
            p, s = mod._parameters[name], mod._parameters[name + "__mxs"]
            if p.device.type == "meta" or s.device.type == "meta":
                continue
            # nemochonk-1222 (v100 W8A16): the activations by the projection's part (ml5_mxfp8.act_mode: "bf16" unless the named switch)
            p.mx = _mx.MxView(p.data, s.data, rule, name, act=_mx.act_mode(parts.get(name, "qat")))
            p.mx.label = f"{at}.{name}" if at else name
            n += 1
    return n


def _esize(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def _router_probe_rows(moe, tokens: int, g: torch.Generator) -> torch.Tensor:
    """Random unit-RMS rows times the layer's shortcut norm, bf16 on the gate's card (the form the shortcut read hands the router).
    Drawn in float32 BY NAME: the loader calls the selftests inside ``set_default_torch_dtype(model dtype)`` (g1c)."""
    gate = moe.gate
    x = torch.randn(tokens, int(gate.shape[1]), generator=g, dtype=torch.float32)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    return (x.to(gate.device) * moe.shortcut_norm.float().to(gate.device)).to(torch.bfloat16)


@torch.no_grad()
def router_change_rate(moes, tokens: int = 256, seed: int = 1220) -> Tuple[int, int, int]:
    """nemochonk-1220 (v100 r1, main): ``(changed, total, routers)`` --
    tokens whose top-k SET differs between the router before r1 (input and WEIGHT in float32, the float32 GEMM, the torch chain) and
    after (the bf16 GEMM with float32 output, the routing kernel), over the routers ``moes`` with their REAL weights and biases; the
    rows: random unit-RMS rows times the layer's shortcut norm (the form the shortcut read hands the router). The products are the
    same exact float32 values on both sides: what moves is the summation order, i.e. the logits' last bits."""
    from flliper.kernels.ops.moe.ml5_route import route_reference, route_topk

    g = torch.Generator(device="cpu").manual_seed(seed)
    changed = total = n = 0
    for moe in moes:
        gate = moe.gate
        if not gate.is_cuda or gate.dtype != torch.bfloat16:
            continue
        with torch.cuda.device(gate.device):           # a router on another card: its kernels there
            x = _router_probe_rows(moe, tokens, g)
            bias, logit_space, k, sc = moe.router_biases, moe.bias_space == "logit", int(moe.top_k), float(moe.scale)
            ids_old, _ = route_reference(_TF.linear(x.float(), gate.float()), bias, logit_space, k, sc)
            ids_new, _ = route_topk(torch.mm(x, gate.t(), out_dtype=torch.float32), bias, logit_space, k, sc)
            changed += int((ids_old.sort(-1).values != ids_new.sort(-1).values).any(-1).sum().item())
        total += tokens
        n += 1
    return changed, total, n


#: what this boot's self-tests turned off, {the test's name: its message}. A failure turns its way off and names it, the boot goes on -- where the way
#: before it is named and checked: every test below measures the way back beside the new one, and says so when that one fails too
_WAYS_OFF: Dict[str, str] = {}


def _boot_check(name: str, run: Callable[[], str], instead: str, off: Optional[Callable[[str], None]] = None, tail: str = "") -> bool:
    """A boot self-test with a way back: its OK line (True), or the way ``name`` off (``_WAYS_OFF``, ``off``) and a FAILED line that says what runs ``instead`` (False). Only the
    test's own verdict counts ("<name> SELFTEST" in the message): the card's errors, and a way back that is wrong itself, are raised and end the boot."""
    try:
        txt = run()
    except RuntimeError as exc:
        if f"{name} SELFTEST" not in str(exc):
            raise
        why = str(exc).split(f"{name} SELFTEST", 1)[1].strip(" :")
        _WAYS_OFF[name] = why
        if off is not None:
            off(why)
        logger.error("%s SELFTEST FAILED %s -- %s; the boot goes on", name, why, instead)
        return False
    logger.info("%s SELFTEST OK %s%s", name, txt, tail)
    return True


#: the glue's switches (module globals, read at every call) by the name its self-test gives them; the write + read kernels off -> the stream step made of them too
_GLUE_WAYS = {"ROUTE_FUSED": ("ROUTE_FUSED",), "RESIDUAL_STEP": ("RESIDUAL_STEP",), "GLUE_FUSED": ("GLUE_FUSED", "RESIDUAL_STEP")}


def _glue_boot_check(run: Callable[[], str]) -> None:
    """:func:`glue_selftest` at boot: a part that fails turns its own switch off -- the chain it is measured against runs instead -- and the rest is checked again without it."""
    for _ in range(1 + len(_GLUE_WAYS)):
        failed: List[str] = []
        if _boot_check("ML5-GLUE", run, "the separate launches run instead (as with that switch at 0)", off=failed.append):
            return
        way = next((w for w in _GLUE_WAYS if f"FLLIPER_ML5_{w}=0" in failed[0]), None)
        if way is None:
            raise RuntimeError(f"ML5-GLUE SELFTEST {failed[0]} -- it names no switch: no way back")
        for g in _GLUE_WAYS[way]:
            globals()[g] = False


def _route_raise(chk: dict, where: str) -> None:
    """The routing check's hard parts as a named stop:
    ``where`` (the router or the synthetic case), the rows, the first row's kernel / rule / torch ids and both sides' keys."""
    if chk["rule_rows"]:
        raise RuntimeError(f"ML5-GLUE SELFTEST ({where}): the routing kernel's choice is not its rule on its own keys, rows "
                           f"{chk['rule_rows'][:16]}; {chk['describe'](chk['rule_rows'][0])} -- FLLIPER_ML5_ROUTE_FUSED=0 is the torch chain")
    if chk["sigmoid_ulp_max"] > chk["sigmoid_ulps_max"]:
        raise RuntimeError(f"ML5-GLUE SELFTEST ({where}): the routing kernel's scores deviate from torch's float32 sigmoid by up to "
                           f"{chk['sigmoid_ulp_max']} ulps in {chk['sigmoid_bits_differ']} of {chk['values']} values (limit "
                           f"{chk['sigmoid_ulps_max']}) -- FLLIPER_ML5_ROUTE_FUSED=0 is the torch chain")
    if chk["unexplained_rows"]:
        raise RuntimeError(f"ML5-GLUE SELFTEST ({where}): the routing kernel chose other experts than torch.topk where the keys at the "
                           f"10th / 11th place do not tie, rows {chk['unexplained_rows'][:16]}; "
                           f"{chk['describe'](chk['unexplained_rows'][0])} -- FLLIPER_ML5_ROUTE_FUSED=0 is the torch chain")


@torch.no_grad()
def router_rule_check(named_moes, tokens: int = 256, seed: int = 1221) -> Tuple[int, int, list]:
    """g1c: every router of the model with its REAL weight and bias through the decode path (``router_logits``: on the card the bf16
    GEMM with float32 output) into ``route_check`` -- the kernel exactly its rule on its own keys, the float32 torch chain on the SAME
    logits differing only at tied 10th keys. Stops naming the router (``named_moes``: (name, LatentShortcutMoE)) and the row.
    -> (routers, rows a router, [(router, rows that differ from torch at tied keys)])."""
    from flliper.kernels.ops.moe.ml5_route import route_check

    g = torch.Generator(device="cpu").manual_seed(seed)
    n, tied = 0, []
    for name, moe in named_moes:
        gate = moe.gate
        if not gate.is_cuda or gate.dtype != torch.bfloat16:
            continue
        with torch.cuda.device(gate.device):
            logits = moe.router_logits(_router_probe_rows(moe, tokens, g))
            chk = route_check(logits, moe.router_biases, moe.bias_space == "logit", int(moe.top_k), float(moe.scale))
        _route_raise(chk, f"router {name}")
        if chk["explained_rows"]:
            tied.append((name, chk["explained_rows"]))
        n += 1
    return n, tokens, tied


@torch.no_grad()
def glue_selftest(device: torch.device, rows: int = 32, experts: int = 512, top_k: int = 10, scale: float = 3.16,
                  clamp: float = 16.0, model: Optional[nn.Module] = None) -> str:
    """nemochonk-1220 (v100 r1-r3, g1b, g1c): the three fused kernels against what they replace, on the card, one line.
    The routing kernel (kernels.ops.moe.ml5_route.route_check): its choice must be its RULE on its OWN keys exactly (the k largest,
    equal keys by the lower index, in that order); against the float32 torch chain a row may differ only where the 10th and 11th keys
    are equal or within two ulps, named -- on synthetic rows (all equal; equal keys inside the top-k; equal keys straddling the 10th
    place; a zero, a score-space and a logit-space bias) and, with ``model``, on every real router through the decode GEMM. The
    activation, the add and the fused writes / reads against the launches they replace by the tolerance contract (nemochonk-1222: they
    asked for the same bits; no bit identity of arithmetic), the share of equal bits named. Raises by the name of the
    switch (FLLIPER_ML5_ROUTE_FUSED / GLUE_FUSED / RESIDUAL_STEP = 0 are the chains); the boot turns it off (:func:`_glue_boot_check`).
    g1c: every tensor here has its dtype BY NAME. The loader calls this inside ``set_default_torch_dtype(model dtype)`` (loader.py
    load_model: bf16 on the host); g1 drew its rows without a dtype, they came out bf16 there, torch.sigmoid rounded the REFERENCE's
    keys to bf16, and the boot of 21.12. (K3 candidate 66b2173a82) stopped on "the routing kernel chose other experts than
    torch.topk"."""
    from flliper.kernels.ops.activation.clamped_relu2 import clamped_relu2_new
    from flliper.kernels.ops.elementwise.add_f32 import add_f32
    from flliper.kernels.ops.moe.ml5_route import route_check

    from flliper.srt.layers.formhp_tolerance import tol_pair

    def close(what: str, got: torch.Tensor, want: torch.Tensor, switch: str) -> str:
        ok, why, _w = tol_pair(want, got)
        if not ok:
            raise RuntimeError(f"ML5-GLUE SELFTEST: {what} against the launches it replaces: {why} -- FLLIPER_ML5_{switch}=0 is the chain")
        return f"{what} {int((got == want).sum())} of {int(got.numel())} values bit-equal"

    f32 = torch.float32
    g = torch.Generator(device="cpu").manual_seed(1220)
    out = []
    if ROUTE_FUSED:
        lg = torch.randn(rows, experts, generator=g, dtype=f32) * 2.0
        lg[0, 5] = lg[0, 9] = lg[0, 300] = lg[0].max() + 1.0            # equal keys inside the top-k
        lg[1, :] = 0.25                                                  # all equal: the rule takes 0..9
        lg[2, 100] = lg[2, 400] = lg[2, 7] = lg[2].topk(top_k).values[-1].item()   # equal keys straddling the 10th place
        lg = lg.to(device)
        cases = (("zero bias", torch.zeros(experts, dtype=f32), False),
                 ("score bias", torch.randn(experts, generator=g, dtype=f32) * 0.05, False),
                 ("logit bias", torch.randn(experts, generator=g, dtype=f32) * 0.05, True))
        tied, ulp, sig = [], 0, 0
        for what, bias, logit_space in cases:
            chk = route_check(lg, bias.to(device), logit_space, top_k, scale)
            _route_raise(chk, f"synthetic rows, {what}")
            tied.append(f"{what} {chk['explained_rows']}")
            ulp, sig = max(ulp, chk["weights_ulp"]), max(sig, chk["sigmoid_bits_differ"])
        out.append(f"route rule=exact (own keys, ids + order) weights<={ulp}ulp; rows differing from torch.topk at tied 10th keys: "
                   f"{', '.join(tied)}; sigmoid bits differ in {sig}/{rows * experts}")
        if model is not None:
            named = [(nm, m) for nm, m in model.named_modules() if isinstance(m, LatentShortcutMoE)]
            n_r, per, tied_r = router_rule_check(named)
            out.append(f"routers rule=exact over {n_r} real routers x {per} rows (decode GEMM, real biases), rows differing from torch "
                       f"at tied 10th keys {sum(len(t) for _, t in tied_r)}")
            c, t, n = router_change_rate([m for _, m in named])
            pct = 100.0 * c / max(1, t)
            out.append(f"router top-{top_k} changed {c}/{t} tokens ({pct:.3f}%) over {n} routers (fp32 chain vs bf16 GEMM + kernel, "
                       "real weights, unit-RMS rows x the shortcut norm)")
            if pct >= 1.0:
                logger.warning("ML5-GLUE router: %.3f%% of the probe tokens change their top-%d by the bf16 router GEMM (expected << 1%%; "
                               "FLLIPER_ML5_ROUTE_FUSED=0 is the float32 chain)", pct, top_k)
    if GLUE_FUSED:
        x = (torch.randn(rows, 4096, generator=g, dtype=f32) * 20.0).to(device=device, dtype=torch.bfloat16)
        for rf in (False, True):
            got = clamped_relu2_new(x, clamp, rf)
            c = clamp * torch.tanh(x.float() / clamp)
            want = torch.relu(c.to(x.dtype)).square() if rf else torch.relu(c).square().to(x.dtype)
            out.append(close(f"clamped_relu2 (round_first={rf})", got, want, "GLUE_FUSED"))
    if ROUTE_FUSED:
        a = torch.randn(rows, 3072, generator=g, dtype=f32).to(device=device, dtype=torch.bfloat16)
        b = (torch.randn(rows, 3072, generator=g, dtype=f32) * 1e-3).to(device=device, dtype=torch.bfloat16)
        out.append(close("add_f32", add_f32(a, b), a.float() + b.float(), "ROUTE_FUSED"))
    if GLUE_FUSED:
        # v100 p3 (d): the write + read and the double read against the separate launches they replace
        from flliper.kernels.ops.layernorm.wide_residual import read_rms, read_rms2, wide_write, write_read_rms

        bf = torch.bfloat16
        st = torch.randn(rows, 3, 3072, generator=g, dtype=f32).to(device=device, dtype=bf)
        up = torch.randn(rows, 3072, generator=g, dtype=f32).to(device=device, dtype=bf)
        ret, wr = (torch.rand(3, generator=g, dtype=f32) * 0.5 + 0.5).to(device), (torch.rand(3, generator=g, dtype=f32) * 2.0).to(device)
        ca, cb = torch.rand(3, generator=g, dtype=f32).to(bf).float().to(device), torch.rand(3, generator=g, dtype=f32).to(bf).float().to(device)
        wa, wb = (torch.rand(3072, generator=g, dtype=f32) + 0.5).to(device=device, dtype=bf), (torch.rand(3072, generator=g, dtype=f32) + 0.5).to(device=device, dtype=bf)
        ns, y = write_read_rms(st, up, ret, wr, ca, wa, 1e-5, bf)
        ns_w = wide_write(st, up, ret, wr)
        y_w = read_rms(ns_w, ca, wa, 1e-5, bf)
        ya, yb = read_rms2(st, ca, wa, cb, wb, 1e-5, bf)
        for what, got, want in (("write_read_rms streams", ns, ns_w), ("write_read_rms read", y, y_w),
                                ("read_rms2 first", ya, read_rms(st, ca, wa, 1e-5, bf)), ("read_rms2 second", yb, read_rms(st, cb, wb, 1e-5, bf))):
            out.append(close(what, got, want, "GLUE_FUSED"))
        if RESIDUAL_STEP:
            # nemochonk-1222 (v100 c): the stream step against the launches it replaces (add_f32 + wide_write + read_rms2 / read_rms), by the
            # tolerance contract; the bit-equal share named
            from flliper.kernels.ops.elementwise.add_f32 import add_f32 as _add32
            from flliper.kernels.ops.layernorm.wide_residual import stream_step

            up2 = torch.randn(rows, 3072, generator=g, dtype=f32).to(device=device, dtype=bf)
            same, total = 0, 0
            for two, u2 in ((True, up2), (False, None)):
                s2, xa, xb = stream_step(st, up, u2, ret, wr, ca, wa, cb if two else None, wb if two else None, 1e-5, bf)
                ns_w = wide_write(st, _add32(up, u2) if u2 is not None else up, ret, wr)
                ref = (ns_w,) + (read_rms2(ns_w, ca, wa, cb, wb, 1e-5, bf) if two else (read_rms(ns_w, ca, wa, 1e-5, bf),))
                for what, got_t, want_t in zip(("streams", "mixer read", "shortcut read"), (s2, xa, xb), ref):
                    ok, why, _w = tol_pair(want_t, got_t)
                    if not ok:
                        raise RuntimeError(f"ML5-GLUE SELFTEST: stream_step {what} ({'MoE' if two else 'one read'}) against the separate launches: "
                                           f"{why} -- FLLIPER_ML5_RESIDUAL_STEP=0 is the separate write + reads")
                    same += int((got_t.view(torch.int16) == want_t.view(torch.int16)).sum())
                    total += int(got_t.numel())
            out.append(f"stream_step (update + update2, one / two reads) by the tolerance contract, {same} of {total} values bit-equal")
        if _mx.on() and _mx.any_act("e4m3"):
            # v100 p3 (e): the activation inside the down projection's input quantisation against the activation kernel + act_quant_sw
            # (nemochonk-1222: only where a part computes W8A8 -- the named switch; W8A16 quantises no activation)
            h = (torch.randn(rows, 4096, generator=g, dtype=f32) * 20.0).to(device=device, dtype=bf)
            for rf in (False, True):
                c1, s1 = _mx.act_relu2_quant_sw(h, clamp, rf)
                c2, s2 = _mx.act_quant_sw(clamped_relu2_new(h, clamp, rf))
                if not (torch.equal(c1.view(torch.uint8), c2.view(torch.uint8)) and torch.equal(s1, s2)):
                    raise RuntimeError(f"ML5-GLUE SELFTEST: act_relu2_quant_sw (round_first={rf}) differs from clamped_relu2 + act_quant_sw "
                                       f"(codes {int((c1.view(torch.uint8) != c2.view(torch.uint8)).sum())}, scale bytes {int((s1 != s2).sum())}) "
                                       f"-- FLLIPER_ML5_GLUE_FUSED=0 is the chain")
            out.append("act_relu2_quant_sw bits=clamped_relu2 + act_quant_sw (both)")
    return "; ".join(out) or "off"


__all__ = ["MistralLarge5TextModel", "MistralLarge5ForCausalLM", "MistralLarge5MTP", "MistralLarge5MTPHead", "load_mtp_checkpoint",
           "GDPMixer",
           "SparseMQAMixer", "LatentShortcutMoE",
           "DenseFFN", "WideConnection", "plan_checkpoint", "load_checkpoint", "place_experts", "plan_expert_devices",
           "mxfp4_decode", "clamped_relu2",
           "gdp_expand", "delta_rule_torch", "delta_rule", "monotone_chunk_cumsum", "monotone_chunk_cumsum_torch"]

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


# ----------------------------------------------------------------------------------------------------------------------
# small functions
# ----------------------------------------------------------------------------------------------------------------------
#: the RMS norms and the wide-residual reads / writes as one kernel each on CUDA in bfloat16 (``kernels.ops.layernorm.
#: wide_residual``); 0 = the torch path (the comparison: what the CPU tests run and what the device probe measures the kernels against)
# ON by default (nemochonk-1219 g2, a new function is ON). What the glue costs on the torch path is measured
# (the trunk's verify pass as a graph on the 5090: RMS norms +1.39 ms and 1 161 launches,
# residual reads / writes +1.23 ms and 1 340 launches of 17.01 ms and 6 349). The comparison this switch waited for never existed
# (karte/nc_gdpf.py compares the GDP kernels only): it is karte/decode/nc_glue.py -- every call site on real weights with both paths on the
# same inputs (at most one bf16 step), the first graph capture with cold kernels against eager, ms a graph replay -- and the kernels'
# arithmetic runs on the CPU in Triton's interpreter (test/registered/unit/models/test_ml5_glue_kernels_1219.py).
GLUE_FUSED = os.environ.get("FLLIPER_ML5_GLUE_FUSED", "1").strip() != "0"
#: (first what exists): the V100 prefill group computes in fp16 (that card has
#: no bf16 tensor cores) over the bf16 streams, and :func:`_glue` knew bf16 results only -- every read, norm and fp16 write there ran the torch
#: chain (profile at 19 624 rows: read 14.2 + norm 11.5 + write 8.9 of a GDP + MoE block's 239 ms; the fp32 write, already in the kernel, 1.8).
#: The same kernels in fp16: ``wide_residual`` rounds to the dtype of its output tensor. Nothing changes where the model's dtype is bf16.
#: The group's start checks them on its card (formhp_pdv100_block.glue_fp16_check) and falls back to the chain by name; 0 = the chain.
GLUE_FP16 = os.environ.get("FLLIPER_ML5_GLUE_FP16", "1").strip() != "0"
#: nemochonk-1222 (v100 c): every block boundary of the prefill block
#: loops runs as Basalt's stream step. The finished block's write (the MoE's routed + shared as update + update2, no add_f32) and the next
#: block's read(s) with their norms go into ONE kernel (WideConnection.step / wide_residual.stream_step). Per MoE block boundary that is two
#: launches and one pass over the streams less. ON by default; 0 = the separate write, add and reads (the comparison).
RESIDUAL_STEP = os.environ.get("FLLIPER_ML5_RESIDUAL_STEP", "1").strip() != "0"


def pass_lowpeak_on() -> bool:
    """v100-1225 ``FLLIPER_ML5_PASS_LOWPEAK`` (default 1, also in the switch file, read at every prompt pass): what a block of a prompt pass has read goes back to the pool as soon as the block is done
    with it. 0 = it stays until the block returns, and the embedded rows until the pass does.

    WHY. How many rows of a prompt go through in one pass is what the card's free memory carries, and a pass of the 422B streams about 30 GB of cold experts whatever its rows. When a block's experts run,
    every row was there several times: its residual streams as the block wrote them behind its mixer, as it found them (the loop's own variable), and as the embedding made them (the caller's variable, to
    the end of the pass); beside them the mixer's update, the read it was computed from and the shortcut the router had read: 13 rows of the hidden width where 4 are needed, 11 KB each. Python's frames
    held them, not the model: a tensor handed to a function is the caller's until the call is over. So the pass hands them over in a list: the block takes them out, and nobody else has them. The values
    and the kernels are the same.

    2 = as 1, and the check of it (:class:`_Checked`)."""
    return str(os.environ.get("FLLIPER_ML5_PASS_LOWPEAK", "1") or "1").strip().lower() not in ("0", "off", "false", "no")


class _Checked(list):
    """``FLLIPER_ML5_PASS_LOWPEAK=2``: what a block lets go is overwritten with NaN first, behind the kernels that read it in the order of their stream. Whoever read it later -- another stream, an address
    kept somewhere, a view nobody thought of -- would carry NaN into every answer; without the check he would read the next tenant's numbers and nobody would notice. A few hundred fills a pass."""


def _handed(rows: torch.Tensor) -> list:
    """Rows of a prompt pass on their way into its blocks: theirs from here on."""
    return (_Checked if str(os.environ.get("FLLIPER_ML5_PASS_LOWPEAK", "")).strip() == "2" else list)([rows])


def _taken(box: Any) -> Any:
    """What a caller hands over: a tensor (it stays the caller's), or a list of one (:func:`pass_lowpeak_on`): the list is empty afterwards."""
    return box.pop() if isinstance(box, list) else box


def _overwrite(rows: Sequence[Optional[torch.Tensor]]) -> None:
    for t in rows:
        if t is not None:
            t.fill_(float("nan"))


def run_blocks(blocks: Any, ids: Sequence[int], streams: Any, **kw) -> torch.Tensor:
    """nemochonk-1222 (v100 c): the prefill block loop with Basalt's stream step at every block boundary (RESIDUAL_STEP). Block i ends with
    its write and block i + 1's reads in one kernel, and block i + 1 starts from them (``pre``). The last block writes alone. Off: the plain
    loop. ``streams`` in a list of one = handed over (:func:`pass_lowpeak_on`): every block gets its rows, and its reads, the same way."""
    hand = type(streams) if isinstance(streams, list) else None
    if not RESIDUAL_STEP:
        for i in ids:
            streams = blocks[str(i)](streams, **kw)
            if hand is not None:
                streams = hand([streams])
        return _taken(streams)
    ids = list(ids)
    pre = None
    for j, i in enumerate(ids):
        nxt = blocks[str(ids[j + 1])] if j + 1 < len(ids) else None
        out = blocks[str(i)](streams, nxt=nxt, pre=pre, **kw)
        if nxt is None:
            return out
        streams, pre = (hand([out[0]]), list(out[1])) if hand is not None else out
        out = None                                         # (the pair would hold both through the next block)
    return _taken(streams)


#: nemochonk-1220 (v100 r1 / r3, main): the router as ONE bf16 GEMM with float32 output plus ONE routing kernel
#: (sigmoid, bias, top-k, gather, normalise, scale) and the MoE update's routed + shared as ONE add kernel; 0 = the torch chain
#: (the comparison; what the CPU tests run). ON by default.
ROUTE_FUSED = os.environ.get("FLLIPER_ML5_ROUTE_FUSED", "1").strip() != "0"
_ONE: Dict[Any, torch.Tensor] = {}


#: nemochonk-1219 (d1i): a TAP of the MTP head's layer -- the stages of one pass copied into persistent buffers INSIDE the forward, so a
#: replayed graph fills them and the round engine's self-test can read, per run, which stage of which row moved (norm, attention out,
#: the routed experts as index list + weights, their sum, the MoE out, the layer out). An instrument: it puts seven small copies into the
#: draft graphs, so it is OFF unless FLLIPER_ML5_MTP_TAP=1 is set BEFORE the graphs are captured (the test container of the hunt for the
#: one-row difference of the self-test; device 20.12.: an ACCEPTED row, two discrete results, page table and noted streams ruled out).
MTP_TAP_ON = os.environ.get("FLLIPER_ML5_MTP_TAP", "0").strip() != "0"
MTP_TAP_ROWS = 64
_MTP_TAP: Dict[str, torch.Tensor] = {}


def _tap(name: str, t: torch.Tensor) -> None:
    if not MTP_TAP_ON:
        return
    n = int(t.shape[0])
    if n > MTP_TAP_ROWS:
        return
    flat = t.reshape(n, -1)
    buf = _MTP_TAP.get(name)
    if buf is None or buf.shape[1] != flat.shape[1] or buf.dtype != flat.dtype or buf.device != flat.device:
        buf = _MTP_TAP[name] = torch.zeros(MTP_TAP_ROWS, int(flat.shape[1]), dtype=flat.dtype, device=flat.device)
    buf[:n].copy_(flat)


def _glue(x: torch.Tensor, out_dtype: torch.dtype) -> bool:
    if not (GLUE_FUSED and x.is_cuda):
        return False
    if out_dtype == torch.bfloat16:
        return x.dtype in (torch.bfloat16, torch.float32)
    return GLUE_FP16 and out_dtype == torch.float16 and x.dtype in (torch.bfloat16, torch.float32, torch.float16)


def _glue_update(dtype: torch.dtype) -> bool:
    """An update of this dtype goes into the streams through the write kernel."""
    return dtype in (torch.bfloat16, torch.float32) or (GLUE_FP16 and dtype == torch.float16)


def _rms(x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    if x.dim() == 2 and _glue(x, out_dtype):
        from flliper.kernels.ops.layernorm.wide_residual import read_rms

        one = _ONE.get(x.device)
        if one is None:
            one = _ONE[x.device] = torch.ones(1, dtype=torch.float32, device=x.device)
        return read_rms(x.contiguous(), one, weight, eps, out_dtype)
    x = x.to(out_dtype).float()                       # the reference rounds the read to the model dtype first
    return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(out_dtype)


def _read_rms(streams: torch.Tensor, logit: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype,
              holder: Any, key: str) -> torch.Tensor:
    """RMS norm of the read ``sum_s sigmoid(logit_s) streams[:, s]`` (the coefficients rounded to the streams' dtype, as the
    reference): one kernel on CUDA, the coefficients computed once and kept on ``holder`` (weights do not change after the load)."""
    if _glue(streams, out_dtype):
        from flliper.kernels.ops.layernorm.wide_residual import read_rms

        return read_rms(streams.contiguous(), _read_coef(logit, streams, holder, key), weight, eps, out_dtype)
    f = torch.sigmoid(logit.float()).to(streams.dtype).float()
    return _rms(torch.einsum("s,tsd->td", f, streams.float()), weight, eps, out_dtype)


def _read_coef(logit: torch.Tensor, streams: torch.Tensor, holder: Any, key: str) -> torch.Tensor:
    """The read's coefficients sigmoid(logit) rounded to the streams' dtype, float32 [S] on their device, kept on ``holder``."""
    f = holder.__dict__.get(key)
    if f is None or f.device != streams.device:
        f = holder.__dict__[key] = torch.sigmoid(logit.float()).to(streams.dtype).float().to(streams.device).contiguous()
    return f


def _read_rms2(streams: torch.Tensor, a: Tuple[torch.Tensor, torch.Tensor, Any, str], b: Tuple[torch.Tensor, torch.Tensor, Any, str],
               eps: float, out_dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """v100 p3 (d): two :func:`_read_rms` of the same streams -- ``a`` / ``b`` = (logit, weight, holder, key) -- in ONE kernel on the card
    (``wide_residual.read_rms2``, the same bits as the two launches; held at boot by the glue self-test); elsewhere the two calls."""
    if _glue(streams, out_dtype):
        from flliper.kernels.ops.layernorm.wide_residual import read_rms2

        return read_rms2(streams.contiguous(), _read_coef(a[0], streams, a[2], a[3]), a[1], _read_coef(b[0], streams, b[2], b[3]), b[1], eps,
                         out_dtype)
    return (_read_rms(streams, a[0], a[1], eps, out_dtype, a[2], a[3]), _read_rms(streams, b[0], b[1], eps, out_dtype, b[2], b[3]))


def _relu2_linear(h: torch.Tensor, w2: torch.Tensor, clamp: float, round_before_square: bool) -> torch.Tensor:
    """``F.linear(clamped_relu2(h, clamp, round_before_square), w2)``. v100 p3 (e) (Punkt 3): with an
    MXFP8 ``w2`` on the card the activation is computed inside the quantisation of the GEMM's input (``ml5_mxfp8.mx_linear_relu2``: one
    launch instead of two, the same codes and scale bytes -- held at boot by the glue self-test); everything else as before.
    nemochonk-1222 (v100 W8A16): that fused quantisation is the W8A8 path's (FLLIPER_ML5_MXFP8_ACT=e4m3); with the decided BF16 activations
    the activation is computed in BF16 (clamped_relu2) and the product is W8A16 (F.linear -> ml5_mxfp8.mx_linear)."""
    mx = getattr(w2, "mx", None)
    if (mx is not None and mx.act == "e4m3" and GLUE_FUSED and h.is_cuda and h.dtype == torch.bfloat16 and h.is_contiguous()
            and mx.codes.is_cuda and int(h.shape[-1]) % 128 == 0):
        return _mx.mx_linear_relu2(h, mx, clamp, round_before_square)
    return F.linear(clamped_relu2(h, clamp, round_before_square), w2)


def clamped_relu2(x: torch.Tensor, clamp: float, round_before_square: bool) -> torch.Tensor:
    """relu(clamp * tanh(x / clamp))^2 in x's dtype. The routed experts round the clamped value to the model dtype BEFORE
    squaring (reference moe.clamped_relu2); the dense / shared feed-forward squares in float32 (mlp._clamped_relu2_kernel).
    nemochonk-1220 (v100 r2): on the card ONE kernel (kernels.ops.activation.clamped_relu2, ROUND_FIRST = round_before_square) for the
    torch chain's seven, the same bits (FLLIPER_ML5_GLUE_FUSED; the CPU and the switch's 0 keep the chain below)."""
    if GLUE_FUSED and x.is_cuda and x.is_contiguous() and x.dtype in (torch.bfloat16, torch.float16, torch.float32):
        from flliper.kernels.ops.activation.clamped_relu2 import clamped_relu2_new

        return clamped_relu2_new(x, clamp, round_before_square)
    c = clamp * torch.tanh(x.float() / clamp)
    if round_before_square:
        return torch.relu(c.to(x.dtype)).square()
    return torch.relu(c).square().to(x.dtype)


_E8M0_LUT_CPU = torch.ldexp(torch.ones(256, dtype=torch.float32), torch.arange(256, dtype=torch.int32) - 127)   # 2^(e - 127), exact
_E8M0_LUTS: Dict[torch.device, torch.Tensor] = {}


def _e8m0_scales(scale: torch.Tensor) -> torch.Tensor:
    """E8M0 bytes -> float32 2^(e - 127), by a 256-entry table. NOT ``torch.ldexp`` on the device: ldexp(float tensor, int32
    tensor) on a CUDA device other than cuda:0 reads an unmapped address (torch 2.11.0+cu130: "illegal memory access", Xid 31
    on device 0; measured 19.12.2026 with karte/nc_diag2.py, one process per operation -- ldexp with a float exponent,
    pow(2.0, e) and this table are bit-equal to the CPU there)."""
    lut = _E8M0_LUTS.get(scale.device)
    if lut is None:
        lut = _E8M0_LUTS[scale.device] = _E8M0_LUT_CPU.to(scale.device)
    return lut[scale.to(torch.int64)]


def mxfp4_decode(packed: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """MXFP4 -> dense. ``packed`` uint8 [..., N, K/2] (value 2j in the low nibble, E2M1), ``scale`` uint8 [..., N, K/32]
    (E8M0: 2^(e - 127)). Exact in bfloat16 for |e - 127| inside its exponent range."""
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=packed.device)
    pk = packed.to(torch.int64)
    vals = torch.stack((lut[pk & 0xF], lut[pk >> 4]), dim=-1).flatten(-2)
    sc = _e8m0_scales(scale)
    return (vals.unflatten(-1, (scale.shape[-1], 32)) * sc.unsqueeze(-1)).flatten(-2).to(dtype)


def _l2n(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


#: How far a form of the in-projection may sit from the FP32 reference (its arithmetic's exact products): ml5_mxfp8.selftest's
#: own bound of a card product (rel_rms; a correctly rounded BF16 output ~2e-3, E4M3 activations against the BF16 reference ~2.6e-2), and how
#: many times the six products' distance the fused form's may be before it is an error of its own
GDP_IN_REF_TOL = 5e-3
GDP_IN_REF_RATIO = 2.0


@torch.no_grad()
def gdp_in_fused_selftest(mixer: "GDPMixer", device, rows: int = 512, seed: int = 1221) -> str:
    """v100 2a, the boot's check on the card (:func:`gdp_in_fused`): the fused in-projection (:meth:`GDPMixer._in_proj`) against the six
    products on the model's own weights at a prefill-sized row count (512: the prefill chunk's product) -- raw, gate, decay and beta
    (1) by the tolerance contract, the six products as the reference (layers.formhp_tolerance.tol_pair), and (2) BOTH forms against the same
    FP32 reference -- the activations the projection names (BF16 rows; E4M3 under FLLIPER_ML5_MXFP8_ACT=e4m3) x the exactly dequantised
    weight, float32 sums: each at most GDP_IN_REF_TOL, the fused one at most GDP_IN_REF_RATIO x the six products' distance (both equally near:
    the summation order; one of them off: an error). More raises: the boot goes back to the six products (as FLLIPER_ML5_GDP_IN_FUSED=0) --
    unless those are further than GDP_IN_REF_TOL from the reference themselves: then there is no way back, and the message is no verdict of
    this test. One output slice of 1024 columns at a time (~45 MiB beside the two forms). -> the line's text.
    Until 22.12.2026 the bound was one bf16 step at most -- a bit-identity criterion (the summation order is
    free). It held only because W8A8's scaled_mm sums both forms alike; with BF16 activations (cuBLASLt on the dequantised rows, the row chunks
    of the one product cut elsewhere) the first boot died here: "559072 of 8650752 values differ, up to 486.0 bf16 steps" (6d3b533ea3)
    -- float32 order noise on values near zero, where a bf16 step is arbitrarily small."""
    from flliper.srt.layers.formhp_tolerance import tol_pair

    g = torch.Generator(device="cpu").manual_seed(seed)
    d = int(mixer.wq.shape[1])
    x = torch.randn(rows, d, generator=g, dtype=torch.float32).to(device=device, dtype=mixer.dtype_)   # float32 BY NAME (g1c audit)
    proj = mixer._in_proj(x)
    if proj is None:
        return "off (no fused storage or FLLIPER_ML5_GDP_IN_FUSED=0)"
    fused = dict(zip(("raw", "gate", "decay", "beta"), proj))
    at = {n: 0 for n in fused}
    seen = {n: {"worst": 0.0, "diff": 0, "num": 0, "e1": 0.0, "e6": 0.0, "ref": 0.0} for n in fused}
    way_back = "FLLIPER_ML5_GDP_IN_FUSED=0 is the way back"
    for name, part, w in (("raw", "q", mixer.wq), ("raw", "k", mixer.wk), ("raw", "v", mixer.wv), ("gate", "gate", mixer.wo_gate),
                          ("decay", "decay", mixer.w_decay), ("beta", "beta", mixer.w_beta)):
        six, mx, st = F.linear(x, w), getattr(w, "mx", None), seen[name]
        n = int(six.shape[1])
        one = fused[name][:, at[name]:at[name] + n]
        at[name] += n
        if tuple(one.shape) != tuple(six.shape):
            raise RuntimeError(f"GDP-IN-FUSED SELFTEST {name} ({part}): shape {tuple(one.shape)} != the product's {tuple(six.shape)} -- {way_back}")
        x32 = _mx.dequant_mxfp8(*_mx.act_quant_ref(x), torch.float32) if mx is not None and mx.act == "e4m3" else \
            x.to(torch.bfloat16 if mx is not None else x.dtype).to(torch.float32)
        sb = None if mx is None else mx.sbytes()
        for c0 in range(0, n, 1024):
            c1 = min(n, c0 + 1024)
            a, b = one[:, c0:c1], six[:, c0:c1]
            ok, why, worst = tol_pair(b, a)
            w32 = w[c0:c1].to(torch.float32) if mx is None else _mx.dequant_mxfp8(mx.codes[c0:c1], sb[c0:c1], torch.float32)
            with _mx._ieee_fp32():
                ref = x32 @ w32.t()
            if not ok:
                own = _rel_rms(b, ref)
                if not own <= GDP_IN_REF_TOL:
                    raise RuntimeError(f"GDP-IN-FUSED {name} ({part}, columns {c0}..{c1 - 1}): the six products are {own:.2e} from the FP32 reference themselves "
                                       f"(at most {GDP_IN_REF_TOL:g}) -- the card's product is wrong, there is no way back")
                raise RuntimeError(f"GDP-IN-FUSED SELFTEST {name} ({part}, columns {c0}..{c1 - 1}): {why} from the six products -- {way_back}")
            st["e1"] += float((a.float() - ref).square().sum())
            st["e6"] += float((b.float() - ref).square().sum())
            st["ref"] += float(ref.square().sum())
            st["worst"], st["diff"], st["num"] = max(st["worst"], worst), st["diff"] + int((a != b).sum()), st["num"] + int(a.numel())
            del a, b, w32, ref
    parts = []
    for name, st in seen.items():
        if at[name] != int(fused[name].shape[1]):
            raise RuntimeError(f"GDP-IN-FUSED SELFTEST {name}: {int(fused[name].shape[1])} columns, the six products have {at[name]} -- {way_back}")
        e1, e6 = (st["e1"] / max(st["ref"], 1e-30)) ** 0.5, (st["e6"] / max(st["ref"], 1e-30)) ** 0.5
        if not e6 <= GDP_IN_REF_TOL:
            raise RuntimeError(f"GDP-IN-FUSED {name}: rel_rms to the FP32 reference fused {e1:.2e}, six products {e6:.2e} (each at most {GDP_IN_REF_TOL:g}) -- the "
                               "card's product is wrong in both forms, there is no way back")
        if not (e1 <= GDP_IN_REF_TOL and e1 <= GDP_IN_REF_RATIO * e6 + 1e-6):
            raise RuntimeError(f"GDP-IN-FUSED SELFTEST {name}: rel_rms to the FP32 reference fused {e1:.2e}, six products {e6:.2e} (each at most "
                               f"{GDP_IN_REF_TOL:g}, the fused one at most {GDP_IN_REF_RATIO:g} x the six products') -- the card's product is wrong; {way_back}")
        parts.append(f"{name} {'equal' if st['diff'] == 0 else 'worst {:.1e} of the contract, {} of {} not bit-equal'.format(st['worst'], st['diff'], st['num'])}"
                     f", to the FP32 reference fused {e1:.2e} / six {e6:.2e}")
    kind = "MXFP8" if isinstance(mixer.w_in, _mx.MxCat) else "model dtype"
    return f"{rows} rows: q|k|v|gate one {kind} product + decay|beta one product = the six products by the tolerance contract ({'; '.join(parts)})"


def _rel_floor(a: torch.Tensor, ref: torch.Tensor, floor: float = 1e-2) -> float:
    """Basalt's parity metric (src/models/mistral5/kernels/kernels_parity.cpp:69 rel_err): max |a - ref| / (|ref| + floor)."""
    return float(((a.float() - ref.float()).abs() / (ref.float().abs() + floor)).max())


def _rel_on(a: torch.Tensor, b: torch.Tensor, ref: torch.Tensor, floor: float = 1e-2) -> float:
    """max |a - b| / (|ref| + floor): the distance of ``a`` and ``b`` on the denominator of a THIRD tensor (v100 2b-fix2). With the same
    ``ref`` as two :func:`_rel_floor` measurements ``e(a, ref)`` and ``e(b, ref)`` the triangle holds per element for any three tensors:
    ``_rel_on(a, b, ref) <= e(a, ref) + e(b, ref)`` up to float32 rounding."""
    r = ref.float()
    return float(((a.float() - b.float()).abs() / (r.abs() + floor)).max())


#: v100 2b: the tolerance contract of Basalt's prompt kernels against the FP32 step-by-step rule (Basalt's own bound against FP64:
#: 1e-3, kernels_parity.cpp:424-425). Today's expansion + fla is NOT a bound: the first card boot (ae1416a283, 21.12.2026)
#: passed the contract and then stopped on "against today's expansion + fla: outputs 1.30e-01" -- fla's bf16 chunk states are that far
#: from the exact rule on these rows, the prompt kernels 2e-3 at most. Since 2b-fix fla's own distance to the step rule is measured and
#: named beside it. 2b-fix2 (the second card boot, 715916038a, died on 2b-fix's triangle: "1.30e-01 exceeds 1.15e-01 + 1.15e-05
#: + 1e-02"): the gap kernels <-> fla was Basalt's rel_err ON FLA's MAGNITUDE (|fla| + floor) while both legs were on the EXACT rule's --
#: no triangle holds across two denominators (fla 11.5 % below the exact values in magnitude: 0.115 / 0.885 = 0.130). The bound now
#: measures the gap on the exact rule's denominator (:func:`_rel_on`), where it holds per element for any three tensors -- it can only be
#: exceeded by a broken measurement (PROMPT_SCAN_SLACK = rounding room); Basalt's rel_err against fla stays a NAMED number of the line.
PROMPT_SCAN_TOL = 2e-3
PROMPT_SCAN_SLACK = 1e-2


def _rel_rms(a: torch.Tensor, ref: torch.Tensor) -> float:
    """|a - ref|_2 / |ref|_2 over all values (the typical deviation beside the worst value of :func:`_rel_floor`)."""
    r = ref.float()
    return float((a.float() - r).norm() / r.norm().clamp_min(1e-30))


@torch.no_grad()
def gdp_prompt_scan_selftest(mixer: Any, device, rows: int = 384, seed: int = 1222, scan: Optional[Callable] = None,
                             fla: Optional[Callable] = None) -> str:
    """v100 2b, the boot's check on the card (:func:`gdp_prompt_scan_on`): Basalt's prompt kernels on random rows of the mixer's
    geometry (its own a_log / dt_bias) from a random state against (1) the reference -- the expansion to R x T steps through the FP32
    step-by-step rule :func:`delta_rule_torch` -- and (2) today's path (the expansion + fla's chunked kernels). Contract: (1) at most
    PROMPT_SCAN_TOL for the outputs and the final state, else a hard stop; (2) today's path is MEASURED against the step rule and named
    (its bf16 chunk states are no bound for the exact kernels: 2b-fix), the kernels <-> fla gap held to the triangle (fla's distance +
    the kernels' + PROMPT_SCAN_SLACK). FLLIPER_ML5_GDP_PROMPT_SCAN=0 is the way back. ``scan`` / ``fla`` (tests): implementations of
    ``gdp_prompt_basalt.prompt_scan``'s signature / of the expanded fla call (q, k, v, g, beta, s0) -> (o [R T, H, V], state) in place
    of the card's.
    -> the line's text."""
    from flliper.jit_kernel import gdp_prompt_basalt as _gpb

    dev = torch.device(device)
    h, kd, vd, r = int(mixer.h), int(mixer.kd), int(mixer.vd), int(mixer.r)
    g = torch.Generator(device="cpu").manual_seed(seed)

    def f32(*shape, sc=1.0):                       # float32 BY NAME (g1c audit: the loader's default dtype is the model's)
        return torch.randn(*shape, generator=g, dtype=torch.float32) * sc

    q = f32(rows, h, kd).to(dev, torch.bfloat16)
    k = f32(rows, h, r, kd).to(dev, torch.bfloat16)
    v = f32(rows, h, r, vd).to(dev, torch.bfloat16)
    decay = f32(rows, h, sc=2.0).to(dev, torch.bfloat16)
    beta_l = f32(rows, h * r, sc=2.0).to(dev, torch.bfloat16)
    s0 = f32(h, vd, kd, sc=0.05).to(dev)
    a_log, dt_bias = mixer.A_log.detach().float().to(dev).contiguous(), mixer.dt_bias.detach().float().to(dev).contiguous()
    lower = getattr(mixer, "lower", None)
    if lower is not None:
        decay[:2] = decay_bound_rows(a_log, dt_bias, lower).to(decay)
    mixed = torch.cat((q.reshape(rows, -1), k.reshape(rows, -1), v.reshape(rows, -1)), dim=-1)
    conv, ab = _gpb.pack_rows(mixed, decay, beta_l, h, r)
    s_a = s0.clone()
    o_a = (scan or _gpb.prompt_scan)(conv, ab, a_log, dt_bias, s_a, h, r, **({} if lower is None else {"lower": lower}))
    gg = -torch.exp(a_log) * _TF.softplus(decay.float() + dt_bias)
    bound_txt = ""
    if lower is not None:
        gg = gg.clamp_min(float(lower))
        e_d = decay_bound_distance(ab, a_log, dt_bias, decay, lower)
        if not e_d <= DECAY_BOUND_TOL:
            raise RuntimeError(f"GDP-PROMPT-SCAN SELFTEST: the prepared decays are {e_d:.2e} of themselves away from exp(max(g, {float(lower):g})) (contract <= {DECAY_BOUND_TOL:.0e}) "
                               "-- FLLIPER_ML5_GDP_PROMPT_SCAN=0 is the way back")
        bound_txt = f"; log decays held at {float(lower):g}: {e_d:.1e} of a decay from the rule"
    bb = torch.sigmoid(beta_l.float()).reshape(rows, h, r)
    eq, ek, ev, eg, eb = gdp_expand(q, k, v, gg, bb)
    o_c, s_c = delta_rule_torch(eq, ek, ev, eg, eb, s0)
    o_c = o_c.unflatten(0, (rows, r))[:, -1].reshape(rows, h * vd)
    e_o, e_s = _rel_floor(o_a, o_c), _rel_floor(s_a, s_c)
    if not (e_o <= PROMPT_SCAN_TOL and e_s <= PROMPT_SCAN_TOL):
        raise RuntimeError(f"GDP-PROMPT-SCAN SELFTEST: Basalt's prompt kernels against the FP32 step rule: outputs {e_o:.2e} state {e_s:.2e} "
                           f"(contract <= {PROMPT_SCAN_TOL:.0e}, Basalt's rel_err with a floor of 1e-2) -- FLLIPER_ML5_GDP_PROMPT_SCAN=0 is "
                           "the way back")
    fla_txt = "today's expansion + fla: not on this device"
    if dev.type == "cuda" or fla is not None:
        o_b, s_b = (fla or (lambda *args: delta_rule(*args, "fla-chunk")))(eq, ek, ev, eg, eb, s0)
        o_b = o_b.unflatten(0, (rows, r))[:, -1].reshape(rows, h * vd)
        e_bo, e_bs = _rel_floor(o_b, o_c), _rel_floor(s_b, s_c)
        e_ab = _rel_floor(o_a, o_b)                  # Basalt's rel_err of the kernels on fla's magnitude: NAMED, no bound
        # 2b-fix2: the triangle on ONE denominator (the exact rule's, as e_o and e_bo): |kernels - fla| <= |kernels - rule| + |rule - fla|
        # per element, so e_ab_c <= e_o + e_bo for any three tensors -- only a broken measurement gets past the rounding room
        e_ab_c = _rel_on(o_a, o_b, o_c)
        if e_ab_c > e_bo + e_o + PROMPT_SCAN_SLACK:
            raise RuntimeError(f"GDP-PROMPT-SCAN SELFTEST: the prompt kernels against today's expansion + fla on the step rule's magnitude "
                               f"{e_ab_c:.2e} exceeds fla's own distance to the step rule {e_bo:.2e} + the kernels' {e_o:.2e} + "
                               f"{PROMPT_SCAN_SLACK:.0e} (one denominator: a broken measurement) -- FLLIPER_ML5_GDP_PROMPT_SCAN=0 is the way back")
        fla_txt = (f"today's expansion + fla against the step rule: outputs {e_bo:.1e} (rms {_rel_rms(o_b, o_c):.1e}) state {e_bs:.1e} "
                   f"(rms {_rel_rms(s_b, s_c):.1e}); the prompt kernels against fla: outputs {e_ab_c:.1e} on the step rule's magnitude "
                   f"(within fla's distance + theirs), {e_ab:.1e} on fla's (Basalt's rel_err)")
    return (f"{rows} rows, H {h} K {kd} V {vd} R {r} from a random state: Basalt's prompt kernels against the FP32 step rule outputs "
            f"{e_o:.1e} (rms {_rel_rms(o_a, o_c):.1e}) state {e_s:.1e} (rms {_rel_rms(s_a, s_c):.1e}) (contract <= {PROMPT_SCAN_TOL:.0e}, "
            f"Basalt's rel_err with a floor of 1e-2); {fla_txt}{bound_txt}")


def _bf16_steps(a: torch.Tensor, b: torch.Tensor) -> Tuple[int, float]:
    """(values that differ, the largest difference in bf16 steps at the larger magnitude) of two tensors."""
    a32, b32 = a.float(), b.float()
    diff = (a32 - b32).abs()
    n_diff = int((diff > 0).sum())
    if not n_diff:
        return 0, 0.0
    step = torch.exp2(torch.floor(torch.log2(torch.maximum(a32.abs(), b32.abs()).clamp_min(1e-30))) - 7)
    return n_diff, float((diff / step).max())


#: v100 2c: the adapted conv prep against its fp32 form (the same op order: only exp / sqrt differ) and against 2b's path (our conv kernel's
#: bf16 output widened, then gdp_prep -- the bf16 rounding of the conv output, ~2^-9 relative). 2b-fix2 recomputed (never measured on a
#: card: both 2b boots stopped one selftest earlier): the operands are bf16 (the rows read in place, the checkpoint's taps), so every tap
#: product is EXACT in fp32 (8 + 8 significant bits) and the card's FMA chain and torch's product-then-add give the same four roundings;
#: what remains is the L2 norm's summation order and exp / sqrt ulps (~1e-7) -- CONV_PREP_TOL keeps a margin of ~50; the 2b path ~2e-3
#: against CONV_PREP_2B_STOP (10x); the gated norm's fp32 ulps flip at most one bf16 rounding (the one-step rule).
CONV_PREP_TOL = 1e-5
CONV_PREP_2B_STOP = 2e-2
#: a prepared decay against its rule, relative to ITSELF: at the bound (exp(-20) = 2e-9) nothing measured on a row's size sees it. exp turns the few ulps of a log decay of 20 into some 1e-5
DECAY_BOUND_TOL = 1e-4


def decay_bound_rows(a_log: torch.Tensor, dt_bias: torch.Tensor, lower: float) -> torch.Tensor:
    """The decay logits [2, H] that put every head's log decay at twice ``lower`` (the bound holds it) and at half of it (nothing does)."""
    s = (-float(lower) * torch.tensor([[2.0], [0.5]], dtype=torch.float64)) / torch.exp(a_log.detach().cpu().double())[None, :]
    return (s + torch.log(-torch.expm1(-s)) - dt_bias.detach().cpu().double()[None, :]).float()


def decay_bound_distance(ab: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor, logits: torch.Tensor, lower: float) -> float:
    """How far the prepared decays ``ab`` [rows, >= H] of the ``logits`` [rows, H] are from exp(max(g, lower)) at the most, relative to it (float64; no number counts as inf)."""
    h = int(logits.shape[1])
    x = logits.detach().cpu().double() + dt_bias.detach().cpu().double()[None, :]
    want = torch.exp((-torch.exp(a_log.detach().cpu().double())[None, :] * _TF.softplus(x)).clamp_min(float(lower)))
    d = ((ab[:, :h].detach().cpu().double() - want).abs() / want).max()
    return float("inf") if bool(torch.isnan(d)) else float(d)


@torch.no_grad()
def gdp_conv_prep_selftest(mixer: Any, device, rows: int = 384, seed: int = 1223, fns: Optional[Dict[str, Callable]] = None) -> str:
    """v100 2c, the boot's check on the card (:func:`gdp_conv_prep_on`): the adapted conv prep on random bf16 rows read IN PLACE from a
    wider buffer (the in-projection's strides) after a random tail, with the mixer's own taps / a_log / dt_bias / decay bound, against (1) its fp32 form
    ``gdp_prompt_basalt.conv_prep_reference`` (at most CONV_PREP_TOL, decay / betas too; at a bound the decays by DECAY_BOUND_TOL) and (2) 2b's path (the conv kernel's bf16 output
    widened, then gdp_prep: named, above CONV_PREP_2B_STOP a failure); the new conv tail = the conv kernel's bit for bit (moved rows, no
    arithmetic); the adapted gated norm against the torch chain of :meth:`GDPMixer.forward` by the tolerance contract. A failure raises: the
    boot goes back to 2b's path (as FLLIPER_ML5_GDP_CONV_PREP=0), which is held to the fp32 form FIRST -- if that one is off, there is no way
    back. ``fns`` (tests): {"conv_prep", "gate_norm", "prep", "conv"} in place of the card's kernels. -> the line's text."""
    from flliper.jit_kernel import gdp_prompt_basalt as _gpb

    fns = dict(fns or {})
    conv_prep = fns.get("conv_prep", _gpb.conv_prep)
    gate_norm = fns.get("gate_norm", _gpb.gate_norm)
    dev = torch.device(device)
    h, r, vd = int(mixer.h), int(mixer.r), int(mixer.vd)
    c = int(mixer.q_conv1d.shape[0]) + int(mixer.k_conv1d.shape[0]) + int(mixer.v_conv1d.shape[0])
    g = torch.Generator(device="cpu").manual_seed(seed)

    def f32(*shape, sc=1.0):                       # float32 BY NAME (g1c audit)
        return torch.randn(*shape, generator=g, dtype=torch.float32) * sc

    buf = f32(rows, c + 128).to(dev, torch.bfloat16)
    raw = buf[:, :c]                                                         # read in place: the row stride of a wider product
    tail = f32(3, c).to(dev, torch.bfloat16)
    decay, beta_l = f32(rows, h, sc=2.0).to(dev, torch.bfloat16), f32(rows, h * r, sc=2.0).to(dev, torch.bfloat16)
    a_log, dt_bias = mixer.A_log.detach().float().to(dev).contiguous(), mixer.dt_bias.detach().float().to(dev).contiguous()
    lower = getattr(mixer, "lower", None)
    if lower is not None:
        decay[:2] = decay_bound_rows(a_log, dt_bias, lower).to(decay)
    taps = mixer._conv_taps32(dev)
    tail32 = tail.float().contiguous()
    ab_a = _gpb.ab_rows(decay, beta_l, h, r)
    conv_a = conv_prep(raw, taps, tail32, ab_a, a_log, dt_bias, h, r, lower)
    ab_c = _gpb.ab_rows(decay, beta_l, h, r)
    conv_c = _gpb.conv_prep_reference(raw, taps, tail32, ab_c, a_log, dt_bias, h, r, lower)
    # the way back: 2b's form of the same rows
    conv_fn = fns.get("conv", mixer._conv_kernel if dev.type == "cuda" else mixer._conv_chain)
    mixed_b, tail_b = conv_fn(raw, tail)
    conv_b, ab_b = _gpb.pack_rows(mixed_b, decay, beta_l, h, r)
    (fns.get("prep") or (lambda cv, ab_, al, dt, hh, nn, lo: _gpb._jit_gdp_prompt_module().gdp_prompt_prep(cv, ab_, al, dt, hh, nn, _gpb.decay_bound(lo))))(
        conv_b, ab_b, a_log, dt_bias, h, r, lower)
    e_2b, e_2d = _rel_floor(conv_b, conv_c), 0.0 if lower is None else decay_bound_distance(ab_b, a_log, dt_bias, decay, lower)
    if not (e_2b <= CONV_PREP_2B_STOP and e_2d <= DECAY_BOUND_TOL):
        raise RuntimeError(f"GDP-CONV-PREP: 2b's path is {e_2b:.2e} from the fp32 form itself (at most {CONV_PREP_2B_STOP:.0e}), its decays {e_2d:.2e} of themselves from the bound's rule (at most {DECAY_BOUND_TOL:.0e}) "
                           "-- there is no way back")
    e_c, e_ab = _rel_floor(conv_a, conv_c), _rel_floor(ab_a[:, :h * (1 + r)], ab_c[:, :h * (1 + r)])
    if not (e_c <= CONV_PREP_TOL and e_ab <= CONV_PREP_TOL):
        raise RuntimeError(f"GDP-CONV-PREP SELFTEST: the adapted conv prep against its fp32 form: rows {e_c:.2e} decay / betas {e_ab:.2e} "
                           f"(contract <= {CONV_PREP_TOL:.0e}) -- FLLIPER_ML5_GDP_CONV_PREP=0 is the way back")
    if not torch.equal(mixer.new_tail(tail, raw), tail_b.to(raw.dtype)):
        raise RuntimeError("GDP-CONV-PREP SELFTEST: the new conv tail differs from the conv kernel's -- FLLIPER_ML5_GDP_CONV_PREP=0 is the way back")
    e_d = 0.0 if lower is None else max(e_2d, decay_bound_distance(ab_a, a_log, dt_bias, decay, lower))
    if not e_d <= DECAY_BOUND_TOL:
        raise RuntimeError(f"GDP-CONV-PREP SELFTEST: the prepared decays are {e_d:.2e} of themselves away from exp(max(g, {float(lower):g})) (contract <= {DECAY_BOUND_TOL:.0e}) "
                           "-- FLLIPER_ML5_GDP_CONV_PREP=0 is the way back")
    e_b = _rel_floor(conv_a, conv_b)
    if e_b > CONV_PREP_2B_STOP:
        raise RuntimeError(f"GDP-CONV-PREP SELFTEST: the adapted conv prep against 2b's path: rows {e_b:.2e} (stop above "
                           f"{CONV_PREP_2B_STOP:.0e}) -- FLLIPER_ML5_GDP_CONV_PREP=0 is the way back")
    # the gated norm: x the scan's fp32 outputs, the gate read in place from a wider bf16 product
    x = f32(rows, h * vd).to(dev)
    gbuf = f32(rows, h * vd + 64, sc=2.0).to(dev, torch.bfloat16)
    gate = gbuf[:, 64:]
    w32 = mixer.o_norm.detach().float().to(dev).contiguous()
    y_a = gate_norm(x, gate, w32, float(mixer.eps), h)
    y_t = (x.float() * _TF.silu(gate.float())).reshape(rows, h, vd)
    y_t = y_t * torch.rsqrt(y_t.pow(2).mean(-1, keepdim=True) + float(mixer.eps))
    y_t = (y_t.reshape(rows, h * vd) * w32).to(torch.bfloat16)
    from flliper.srt.layers.formhp_tolerance import tol_pair

    n_diff, steps = _bf16_steps(y_a, y_t)
    ok, why, _w = tol_pair(y_t, y_a)
    if not ok:
        raise RuntimeError(f"GDP-CONV-PREP SELFTEST: the adapted gated norm differs from the torch chain: {why}, {n_diff} of {y_a.numel()} values, up to "
                           f"{steps:.1f} bf16 steps -- FLLIPER_ML5_GDP_CONV_PREP=0 is the way back")
    return (f"{rows} rows read in place: conv prep against its fp32 form {e_c:.1e} (decay / betas {e_ab:.1e}, contract <= "
            f"{CONV_PREP_TOL:.0e}), against 2b's bf16 conv + prep {e_b:.1e}; tail = the conv kernel's; gated norm "
            f"{'= the torch chain' if n_diff == 0 else f'{n_diff} of {y_a.numel()} up to {steps:.1f} bf16 steps from the torch chain'}"
            f"{'' if lower is None else f'; log decays held at {float(lower):g}: {e_d:.1e} of a decay from the rule'}")


def gdp_expand(q, k, v, g, beta):
    """T tokens with R Householder updates -> T * R steps of the single-update delta rule (reference
    ``_expand_householder_updates``): the decay acts on a token's first step, the query reads on its last.
    q [T, H, K], k [T, H, R, K], v [T, H, R, V], g [T, H], beta [T, H, R] -> [T*R, H, *]."""
    t_n, _, r_n, _ = k.shape
    eq = q.new_zeros(t_n, r_n, *q.shape[1:])
    eq[:, -1] = q
    eg = g.new_zeros(t_n, r_n, g.shape[1])
    eg[:, 0] = g
    return (eq.flatten(0, 1), k.transpose(1, 2).flatten(0, 1), v.transpose(1, 2).flatten(0, 1), eg.flatten(0, 1),
            beta.transpose(1, 2).flatten(0, 1))


def delta_rule_torch(q, k, v, g, beta, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The single-update gated delta rule, step by step in float32 (CPU and as the kernels' check).
    q, k [N, H, K], v [N, H, V], g, beta [N, H]; state [H, V, K]. S <- exp(g) S; S <- S + beta (v - S k) k^T; o = S q,
    with k and q l2-normalised and q scaled by K^-1/2."""
    kd = k.shape[-1]
    s = state.float().clone()
    qn = _l2n(q.float()) * (kd ** -0.5)
    kn = _l2n(k.float())
    vf, gf, bf = v.float(), g.float(), beta.float()
    out = torch.empty(q.shape[0], v.shape[1], v.shape[2], dtype=torch.float32, device=q.device)
    for i in range(q.shape[0]):
        s = s * torch.exp(gf[i])[:, None, None]
        u = (vf[i] - torch.einsum("hvk,hk->hv", s, kn[i])) * bf[i][:, None]
        s = s + u[:, :, None] * kn[i][:, None, :]
        out[i] = torch.einsum("hvk,hk->hv", s, qn[i])
    return out, s


# fla's recurrent kernel is the cheaper one for short runs; above this many steps the chunked kernels run. Measured on the
# 5090, 19.12., 24 heads, K 128, V 64, one sequence: 900 steps 1.1 ms recurrent / 1.0 ms chunked; 6000 steps 9.2 / 1.8;
# 60000 steps 91.5 / 15.2.
_FLA_RECURRENT_MAX_STEPS = int(os.environ.get("FLLIPER_ML5_GDP_RECURRENT_MAX_STEPS", "768"))
_FLA_CHUNK = 64
# what "auto" takes above _FLA_RECURRENT_MAX_STEPS ("fla-recurrent" = the recurrent kernel for every length)
_AUTO_LONG_KERNEL = os.environ.get("FLLIPER_ML5_GDP_LONG_KERNEL", "fla-chunk")

#: nemochonk-1220 (k37):
#: the small index tables a GDP prefill hands its kernels -- the conv's query_start_loc / cache line / has_initial_state, fla's
#: cu_seqlens and chunk indices -- built ONCE for a length and read by every GDP layer of the pass (Basalt mistral5: "each layer
#: stages ... once for the pass"). Before, every layer and chunk built them with ``torch.tensor(..., device=)`` (a pageable
#: host->device copy: the stream is synchronised), ``prepare_chunk_indices`` (``.tolist()``: a device->host wait, then another
#: copy) and ``new_tensor([0])`` in fla's offsets: profile 20.12. (pf14k, 3 chunks of 4096) 1 112 cudaStreamSynchronize,
#: 516 ms on the forward thread, ~473 ms of them these copies. Built here: by kernels on the card (arange x length, fill) -- no
#: host copy at all -- and fla's tables from the HOST length (``fla.index.note_host_seq_lens``: the P-NOSYNC path, pinned and
#: non-blocking), cached by fla's tensor cache under the one cu_seqlens object. Kept per (device, length); a capture's tensors
#: live in its pool and are never kept.
_PASS_TABLES: Dict[tuple, Any] = {}
_PASS_TABLES_CAP = 32


def _pass_table(key: tuple, build: Callable[[], Any]) -> Any:
    got = _PASS_TABLES.get(key)
    if got is not None:
        return got
    got = build()
    dev = key[1]
    if not (dev.startswith("cuda") and torch.cuda.is_current_stream_capturing()):
        while len(_PASS_TABLES) >= _PASS_TABLES_CAP:
            _PASS_TABLES.pop(next(iter(_PASS_TABLES)))
        _PASS_TABLES[key] = got
    return got


def conv_tables(t_n: int, has_tail: bool, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(query_start_loc int32 [0, t_n], cache_indices int32 [0], has_initial_state bool [has_tail]) of one sequence's conv on ``dev``:
    the same tensors for every layer of the pass, built by kernels (no host copy)."""
    d = str(dev)
    qsl, line = _pass_table(("conv", d, int(t_n)), lambda: (torch.arange(2, dtype=torch.int32, device=dev) * int(t_n),
                                                          torch.zeros(1, dtype=torch.int32, device=dev)))
    init = _pass_table(("conv-init", d, bool(has_tail)), lambda: torch.full((1,), bool(has_tail), dtype=torch.bool, device=dev))
    return qsl, line, init


def fla_tables(n: int, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(cu_seqlens int64 [0, n], chunk_indices of fla's chunk size, initial_state_indices int32 [0]) of one sequence of ``n`` steps on
    ``dev``: one object each for every layer of the pass (fla's tensor cache keys its tables by the cu_seqlens object), the chunk
    tables from the host length (pinned, non-blocking: never a wait)."""
    from flliper.srt.layers.attention.fla.chunk import CHUNK_SIZE
    from flliper.srt.layers.attention.fla.index import note_host_seq_lens, prepare_chunk_indices, prepare_chunk_offsets

    def build():
        cu = torch.arange(2, dtype=torch.long, device=dev) * int(n)
        note_host_seq_lens(cu, [int(n)])
        ci = prepare_chunk_indices(cu, CHUNK_SIZE)
        prepare_chunk_offsets(cu, CHUNK_SIZE)                                # the offsets chunk_gated_delta_rule_fwd_h asks for
        return cu, ci, torch.zeros(1, dtype=torch.int32, device=dev)

    cu, ci, idx = _pass_table(("fla", str(dev), int(n)), build)
    note_host_seq_lens(cu, [int(n)])       # kept fresh in fla's registry (it holds 8): a table its cache dropped comes back without a wait
    return cu, ci, idx


#: nemochonk-1220 (k38): the monotone cumsum as ONE Triton kernel (``_mono_cumsum_kernel``) on CUDA -- the torch form below ran
#: its float64 ``cumsum`` as ``tensor_kernel_scan_outer_dim`` (one thread a head, a load -> add -> store chain over the N steps: 1.76 ms a
#: call at 4096 tokens = 12 288 steps, 32 calls a 4k chunk = 56 ms, profile 20.12.) plus a ``cummax`` and the gathers. The kernel
#: keeps the SAME float64 order (a sequential sum a head, from +0.0) and the same rule, so its output is the torch form's bit for bit:
#: a step that adds 0 everywhere leaves the prefix as it is, and ``pref - base`` is the prefix minus the prefix before the chunk.
#: ``FLLIPER_ML5_MONO_CUMSUM_KERNEL=0`` = the torch form (the comparison).
MONO_CUMSUM_KERNEL = os.environ.get("FLLIPER_ML5_MONO_CUMSUM_KERNEL", "1").strip().lower() not in ("0", "false", "no", "off")
_MONO_KERNEL = None


def _mono_cumsum_kernel():
    """``out[s, h] = f32(acc_s - acc_c)``: ``acc`` the sequential float64 sum of head h's steps (from +0.0, step by step -- the order
    of ``torch.cumsum`` along the step dimension), ``acc_c`` its value before the chunk of step s. One program, the heads on the lanes;
    a chunk's 64 steps unrolled, so their loads leave together and only the float64 additions chain."""
    global _MONO_KERNEL
    if _MONO_KERNEL is not None:
        return _MONO_KERNEL
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["n"])
    def _mono_cumsum(g_ptr, out_ptr, n, sg_n, sg_h, H: tl.constexpr, BH: tl.constexpr, CHUNK: tl.constexpr):
        offs = tl.arange(0, BH)
        mh = offs < H
        acc = tl.zeros([BH], dtype=tl.float64)
        for s0 in range(0, n, CHUNK):
            base = acc
            for i in tl.static_range(CHUNK):
                s = s0 + i
                m = mh & (s < n)
                x = tl.load(g_ptr + s * sg_n + offs * sg_h, mask=m, other=0.0)
                acc = acc + x.to(tl.float64)
                tl.store(out_ptr + s * H + offs, (acc - base).to(tl.float32), mask=m)

    _MONO_KERNEL = _mono_cumsum
    return _MONO_KERNEL


def _mono_on_kernel(t: torch.Tensor) -> bool:
    return MONO_CUMSUM_KERNEL and (bool(t.is_cuda) or os.environ.get("TRITON_INTERPRET") == "1")


def monotone_chunk_cumsum(g_steps: torch.Tensor, chunk: int = _FLA_CHUNK) -> torch.Tensor:
    """Chunk-local cumulative log decay of ONE sequence, [N, H] float32, with EQUAL values wherever no decay is added.
    k38: on CUDA one Triton kernel, bit for bit the torch form :func:`monotone_chunk_cumsum_torch` (the CPU, the comparison)."""
    n, h = int(g_steps.shape[0]), int(g_steps.shape[1])
    if not _mono_on_kernel(g_steps) or h > 128 or n == 0:
        return monotone_chunk_cumsum_torch(g_steps, chunk)
    import triton

    g = g_steps if g_steps.dtype == torch.float32 else g_steps.float()
    out = torch.empty((n, h), dtype=torch.float32, device=g.device)
    _mono_cumsum_kernel()[(1,)](g, out, n, g.stride(0), g.stride(1), H=h, BH=max(16, triton.next_power_of_2(h)), CHUNK=int(chunk),
                                num_warps=1 if h <= 32 else 4)
    return out


def monotone_chunk_cumsum_torch(g_steps: torch.Tensor, chunk: int = _FLA_CHUNK) -> torch.Tensor:
    """Chunk-local cumulative log decay of ONE sequence, [N, H] float32, with EQUAL values wherever no decay is added.

    Why not the kernel's own (``chunk_local_cumsum`` = Triton's ``tl.cumsum``, a parallel prefix scan): the scan sums the
    prefixes of neighbouring steps in different orders, so after a step that adds exactly 0 the float32 prefix may come out
    one ulp ABOVE its predecessor. The chunked kernels weight step pairs by ``safe_exp(g_i - g_j)``, which is 0 for a
    positive argument -- the pair that should count with weight 1 is dropped. A sequence with a decay on every step (GDN)
    never has such a pair; the expanded GDP sequence has two zero-decay steps per token. Measured 19.12. on the 5090
    (24 heads, K 128, V 64, 201 steps, against the step-by-step rule): fla's entry with random decays rel(o) 1.07e-1,
    the same entry with dyadic decays (every prefix exact, so the scan cannot rise) 4.75e-3, this cumsum 4.76e-3 -- the
    bfloat16 level of the chunked kernels on a plain sequence (4.6e-3).

    Here the prefix is summed over the steps that DO decay only (float64), every step reads the prefix of the last decaying
    step at or before it, and the chunk's base is subtracted: steps between two decays hold the same float32 number."""
    n = g_steps.shape[0]
    dev = g_steps.device
    g64 = g_steps.double()
    total = torch.cumsum(g64, dim=0)                                        # values at non-decaying steps are not used
    step = torch.arange(n, device=dev)
    decays = (g64 != 0).any(dim=-1)
    last = torch.cummax(torch.where(decays, step, torch.full_like(step, -1)), dim=0).values   # last decaying step <= s
    pref = torch.where(last[:, None] >= 0, total[last.clamp_min(0)], torch.zeros_like(total))
    start = (step // chunk) * chunk                                          # first step of the chunk
    prev = last[(start - 1).clamp_min(0)]                                    # last decaying step before the chunk
    base = torch.where(((start > 0) & (prev >= 0))[:, None], total[prev.clamp_min(0)], torch.zeros_like(total))
    return (pref - base).float()


def _delta_rule_fla_chunk(q, k, v, g, beta, s0_pool: torch.Tensor) -> torch.Tensor:
    """fla's chunked kernels (flliper's copy: fused intra kernel, pool-indexed state) for one sequence, with
    :func:`monotone_chunk_cumsum` in place of the kernel's cumsum. ``s0_pool`` [1, H, V, K] float32 is updated in place."""
    from flliper.srt.layers.attention.fla.chunk import CHUNK_SIZE
    from flliper.srt.layers.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
    from flliper.srt.layers.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
    from flliper.srt.layers.attention.fla.chunk_o import chunk_fwd_o
    from flliper.srt.layers.attention.fla.l2norm import l2norm_fwd

    assert CHUNK_SIZE == _FLA_CHUNK
    n = q.shape[0]
    dev = q.device
    cu, ci, idx = fla_tables(n, dev)                   # k37: once for the pass, no host wait
    # runtime_t (nemochonk-1219 p9): the stock kernel takes the row count as a constexpr -- one kernel a chunk length (H103)
    qn = l2norm_fwd(q.unsqueeze(0).contiguous(), runtime_t=True)
    kn = l2norm_fwd(k.unsqueeze(0).contiguous(), runtime_t=True)
    vv = v.unsqueeze(0).contiguous()
    gc = monotone_chunk_cumsum(g.float()).unsqueeze(0).contiguous()
    bb = beta.float().unsqueeze(0).contiguous()
    w, u, _ = chunk_gated_delta_rule_fwd_intra(k=kn, v=vv, g=gc, beta=bb, cu_seqlens=cu, chunk_indices=ci)
    h, v_new = chunk_gated_delta_rule_fwd_h(k=kn, w=w, u=u, g=gc, initial_state=s0_pool, initial_state_indices=idx,
                                            cu_seqlens=cu, chunk_indices=ci)
    o = chunk_fwd_o(q=qn, k=kn, v=v_new, h=h, g=gc, scale=k.shape[-1] ** -0.5, cu_seqlens=cu)
    return o[0].to(v.dtype)


def delta_rule(q, k, v, g, beta, state: torch.Tensor, kernel: str = "auto") -> Tuple[torch.Tensor, torch.Tensor]:
    """One sequence of N steps. Returns (o [N, H, V] in v's dtype, final state [H, V, K] float32).
    kernel: "auto" (fla on CUDA with bfloat16 inputs, torch otherwise) | "fla-chunk" (chunked kernels with the monotone
    cumsum) | "fla-chunk-kernel-cumsum" (fla's entry as it is: WRONG on expanded sequences, kept for the measurement) |
    "fla-recurrent" | "torch"."""
    n = q.shape[0]
    if kernel == "auto":
        on_fla = q.is_cuda and q.dtype == torch.bfloat16
        kernel = "torch" if not on_fla else ("fla-recurrent" if n <= _FLA_RECURRENT_MAX_STEPS else _AUTO_LONG_KERNEL)
    if kernel == "torch":
        o, s = delta_rule_torch(q, k, v, g, beta, state)
        return o.to(v.dtype), s
    s0 = state.float().unsqueeze(0).clone()           # a pool of one row; the chunked kernel writes the final state into it
    args = (q.unsqueeze(0).contiguous(), k.unsqueeze(0).contiguous(), v.unsqueeze(0).contiguous(),
            g.float().unsqueeze(0).contiguous(), beta.float().unsqueeze(0).contiguous())
    if kernel == "fla-chunk":
        return _delta_rule_fla_chunk(q, k, v, g, beta, s0), s0[0]
    if kernel == "fla-chunk-kernel-cumsum":
        from flliper.srt.layers.attention.fla.chunk import chunk_gated_delta_rule

        idx = torch.zeros(1, dtype=torch.int32, device=q.device)
        cu = torch.tensor([0, n], dtype=torch.long, device=q.device)
        # flliper's chunked kernel is pool-indexed: sequence i starts from row initial_state_indices[i] of ``initial_state``
        # and leaves its final state IN that row (chunk_delta_h: ht = h0); the returned h are the per-chunk states
        res = chunk_gated_delta_rule(*args, initial_state=s0, initial_state_indices=idx, cu_seqlens=cu,
                                     use_qk_l2norm_in_kernel=True)
        return res[0][0], s0[0]                        # (o, None, h)
    if kernel == "fla-recurrent":
        from flliper.srt.layers.attention.fla.fused_recurrent import fused_recurrent_gated_delta_rule_fwd

        o, h = fused_recurrent_gated_delta_rule_fwd(*args, scale=k.shape[-1] ** -0.5, initial_state=s0,
                                                    output_final_state=True, use_qk_l2norm_in_kernel=True)
        return o[0], h.reshape(state.shape).float()
    raise ValueError(f"unknown delta rule kernel {kernel!r}")


# ----------------------------------------------------------------------------------------------------------------------
# modules
# ----------------------------------------------------------------------------------------------------------------------
def _param(*shape, dtype=None) -> nn.Parameter:
    return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)


class WideConnection(nn.Module):
    """Read of a sublayer's input from the S residual streams and write of its update:
    read = sum_s sigmoid(r_s) x_s;  x_s <- x_s (1 - max_forget sigmoid(-ret_s)) + update 2 sigmoid(w_s)."""

    def __init__(self, cfg: MistralLarge5Config, write: bool = True):
        super().__init__()
        self.streams = cfg.num_residual_streams
        self.max_forget = cfg.wide_residual_max_forget
        self.read_logit = _param(self.streams, dtype=torch.float32)
        if write:
            self.write_logit = _param(self.streams, dtype=torch.float32)
            self.retention_logit = _param(self.streams, dtype=torch.float32)

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        """streams [T, S, D] -> float32 [T, D] (the norm that follows rounds it)."""
        f = torch.sigmoid(self.read_logit.float()).to(streams.dtype).float()
        return torch.einsum("s,tsd->td", f, streams.float())

    def read_norm(self, streams: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        """The RMS norm (``weight``) of :meth:`read`, rounded to ``out_dtype`` -- what every sublayer does with its read."""
        return _read_rms(streams, self.read_logit, weight, eps, out_dtype, self, "_f_read")

    def _write_coefs(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """(retention, write) float32 [S] on ``device`` -- computed once (weights do not change after the load)."""
        c = self.__dict__.get("_f_write")
        if c is None or c[0].device != device:
            c = self.__dict__["_f_write"] = (
                (1.0 - self.max_forget * torch.sigmoid(-self.retention_logit.float())).to(device).contiguous(),
                (2.0 * torch.sigmoid(self.write_logit.float())).to(device).contiguous())
        return c

    def write_(self, streams: torch.Tensor, update: torch.Tensor) -> None:
        """:meth:`write` into ``streams`` itself (contiguous rows): no second [T, S, D] and no copy back (the V100 group's pieces)."""
        if _glue(streams, streams.dtype) and _glue_update(update.dtype) and streams.is_contiguous():
            from flliper.kernels.ops.layernorm.wide_residual import wide_write

            c = self._write_coefs(streams.device)
            wide_write(streams, update.contiguous(), c[0], c[1], out=streams)
            return
        streams.copy_(self.write(streams, update))

    def write(self, streams: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        if _glue(streams, streams.dtype) and _glue_update(update.dtype):
            from flliper.kernels.ops.layernorm.wide_residual import wide_write

            c = self._write_coefs(streams.device)
            return wide_write(streams.contiguous(), update.contiguous(), c[0], c[1])
        wr = 2.0 * torch.sigmoid(self.write_logit.float())
        ret = 1.0 - self.max_forget * torch.sigmoid(-self.retention_logit.float())
        return (streams.float() * ret[None, :, None] + update.float()[:, None, :] * wr[None, :, None]).to(streams.dtype)

    def write_read_norm(self, streams: torch.Tensor, update: torch.Tensor, nxt: "WideConnection", weight: torch.Tensor, eps: float,
                        out_dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        """v100 p3 (d): :meth:`write` of ``update``, then ``nxt.read_norm`` of the streams it wrote -> (streams, the normed read). On the
        card ONE kernel (``wide_residual.write_read_rms``: the same expressions in the same order, the same bits -- held at boot by the glue
        self-test); elsewhere the two calls."""
        if _glue(streams, streams.dtype) and _glue(streams, out_dtype) and update.dtype in (torch.bfloat16, torch.float32):
            from flliper.kernels.ops.layernorm.wide_residual import write_read_rms

            c = self._write_coefs(streams.device)
            f = _read_coef(nxt.read_logit, streams, nxt, "_f_read")
            return write_read_rms(streams.contiguous(), update.contiguous(), c[0], c[1], f, weight, eps, out_dtype)
        streams = self.write(streams, update)
        return streams, nxt.read_norm(streams, weight, eps, out_dtype)

    def step(self, streams: torch.Tensor, update: torch.Tensor, update2: Optional[torch.Tensor], nxt_block: "MistralLarge5Block", eps: float,
             out_dtype: torch.dtype) -> Tuple[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        """nemochonk-1222 (v100 c): a block boundary as Basalt's stream step (kernels/streams.cu:139-232). This connection's write of
        ``update`` (+ ``update2``: the shared expert beside the routed sum, added in float32 as add_f32 does) is followed by
        ``nxt_block``'s read(s) of the streams it wrote: its mixer read, and for a MoE block also its shortcut read. Returns (streams,
        (x, shortcut or None)), the values :meth:`write` + the next block's start computes. On the card ONE kernel
        (wide_residual.stream_step); elsewhere the separate calls."""
        moe = nxt_block.spec.ffn == FFN_MOE
        if _glue(streams, streams.dtype) and _glue(streams, out_dtype) and update.dtype in (torch.bfloat16, torch.float32) \
                and (update2 is None or update2.dtype in (torch.bfloat16, torch.float32)):
            from flliper.kernels.ops.layernorm.wide_residual import stream_step

            c = self._write_coefs(streams.device)
            fa = _read_coef(nxt_block.mixer_conn.read_logit, streams, nxt_block.mixer_conn, "_f_read")
            fb = _read_coef(nxt_block.moe.shortcut_read_logit, streams, nxt_block.moe, "_f_shortcut") if moe else None
            s2, xa, xb = stream_step(streams.contiguous(), update.contiguous(), None if update2 is None else update2.contiguous(), c[0], c[1],
                                     fa, nxt_block.input_norm, fb, nxt_block.moe.shortcut_norm if moe else None, eps, out_dtype)
            return s2, (xa, xb)
        if update2 is not None:
            update = update.float() + update2.float()
        streams = self.write(streams, update)
        return streams, nxt_block.start_reads(streams)


class DenseFFN(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, clamp: float, dtype):
        super().__init__()
        self.clamp = clamp
        self.dtype_ = dtype
        self.w1 = _param(d_hidden, d_in, dtype=dtype)
        self.w2 = _param(d_in, d_hidden, dtype=dtype)
        _mx_declare(self, "release", "w1", "w2")            # the release's qscale_weight (Basalt ffn_up / ffn_down)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _relu2_linear(F.linear(x, self.w1), self.w2, self.clamp, False)


#: the decode / verify step of the GDP mixer as three fused kernels between its two GEMMs (``kernels.ops.mamba.gdp_step``; needs
#: :meth:`GDPMixer.materialize_fused`). 0 = the torch path (the comparison; what the CPU tests run).
GDP_FUSED = os.environ.get("FLLIPER_ML5_GDP_FUSED", "1").strip() != "0"


#: v100-1224: why a mixer with packed projections keeps the chain although the switch is on (the boot self-test's word), None = it does not
_GDP_PACKED_OFF: List[Optional[str]] = [None]


def gdp_packed_on() -> bool:
    """v100-1224: FLLIPER_ML5_GDP_PACKED (default ON; "0" = the chain, as before): the decode step of a GDP mixer whose projections stay PACKED (EXL3) runs the three fused
    kernels too. A packed mixer has no fused input projection (several products), and so it fell back to the torch path's chain of single operations: 79 launches a mixer and
    check pass of 4 tokens, 62 of them between the products, where the Nano's mixer has 8 (0.28 ms against 0.06 ms a mixer; the Nano won 0.14 ms a mixer when its chain went,
    19.12.). Now the products write one behind the other and the kernels read them there (``ml5_exl3.X3In``, ``gdp_step(gate=...)``): 8 launches, 11 where q | k | v | gate keep one
    each (``ml5_exl3.one_start_on``). What is recorded keeps the way it was recorded with."""
    return _GDP_PACKED_OFF[0] is None and str(os.environ.get("FLLIPER_ML5_GDP_PACKED", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


#: the PREFILL's causal convolution of the GDP mixer through the runtime's kernel (``layers.attention.mamba.causal_conv1d.
#: causal_conv1d_fn`` -- what the GDN and Mamba backends call) on CUDA in bfloat16; 0 = the written-out float32 torch chain (the
#: comparison; what the CPU tests run). The chain holds four float32 [T, 16 896] tensors at once (0.33 MiB a row: device 19.12.
#: ``FORMHP-PF-LAYERMEM rows=2082 ... peak_over_start=733 MiB (0.352/row) ... verdict=above_physics``), which is what cut the
#: prefill chunks to ~2 000 of 4 096 rows; the kernel reads the rows where they are and writes the model dtype.
GDP_CONV_KERNEL = os.environ.get("FLLIPER_ML5_GDP_CONV_KERNEL", "1").strip() != "0"


def _gdp_conv_kernel_ok(raw: torch.Tensor) -> bool:
    return GDP_CONV_KERNEL and raw.is_cuda and raw.dtype == torch.bfloat16


def gdp_in_fused() -> bool:
    """v100 2a: FLLIPER_ML5_GDP_IN_FUSED (default ON; "0" = the six products). A prefill
    pass's GDP input projections as ONE product each from the fused storage the loader builds anyway (:meth:`GDPMixer.materialize_fused`:
    under MXFP8 ``w_in`` = MxCat(q | k | v | gate as one MXFP8 storage, decay | beta in the model dtype), else one model-dtype ``w_in``),
    read as column views -- instead of six F.linear calls and the torch.cat of q | k | v (8192 rows: 277 MB written and read again a
    layer, 32 layers a pass). Basalt does the same (models/mistral5/session_forward.cpp:126-130: mx8(in) then bf16(ab), MIT). The conv
    kernel reads the strided rows where they are (causal_conv1d_triton: stride_x_token)."""
    return "GDP-IN-FUSED" not in _WAYS_OFF and str(os.environ.get("FLLIPER_ML5_GDP_IN_FUSED", "1") or "1").strip() != "0"


def gdp_prompt_scan_on() -> bool:
    """v100 2b: FLLIPER_ML5_GDP_PROMPT_SCAN
    (default ON; "0" = the expansion to R x T steps + fla's chunked kernels). A prefill pass's delta rule through Basalt's own prompt
    kernels (jit_kernel/gdp_prompt_basalt: gdp_prep, gdp_gram, gdp_scan_prompt -- Basalt v0.10.0 ops.cu, MIT): fp32 rows, one recurrence
    over the tokens with each token's R steps coupled by their inner products -- no 3x expanded sequence, no WY chunks, no output
    computed for the R - 1 steps nobody reads. Where the kernels do not fit (a CPU tensor, another key / value width, a card below
    compute capability 9.0) the expansion + fla runs as before. Read at every pass (the runtime switch file turns it, formhp_pf2b_switches.NAMES);
    what is recorded keeps the way it was recorded with. A model with a lower bound of the decay (Mistral 5 Flash) ran the expansion + fla until v100-1225,
    and goes back to it where the start's check of the kernels fails (:data:`_PROMPT_SCAN_OFF`); without a bound that check stops the start."""
    return _PROMPT_SCAN_OFF[0] is None and str(os.environ.get("FLLIPER_ML5_GDP_PROMPT_SCAN", "1") or "1").strip() != "0"


#: bytes a row and head the start's checks of the prompt kernels hold at most (:func:`gdp_selftest_mib`): 20.4 thousand counted, the conv prep's forms beside one another
GDP_SELFTEST_BYTES = 24000
#: why the prompt kernels do not run although the switch is on (the start's check of a model with a decay bound), None = they do
_PROMPT_SCAN_OFF: List[Optional[str]] = [None]


def gdp_conv_prep_on() -> bool:
    """v100 2c: FLLIPER_ML5_GDP_CONV_PREP (default ON; "0" =
    the conv kernel + the fp32 widening + gdp_prep, 2b's form). On the prompt kernels' path (:func:`gdp_prompt_scan_on`), the causal conv,
    SiLU, the q / k L2 norms and the decay / beta prep of a prefill pass in ONE kernel reading the in-projection's bf16 rows in place
    (Basalt gdp_conv_prep_rows_kernel, ops.cu:293-357, adapted to bf16 input), and the gated group norm in ONE kernel reading the bf16
    gate (Basalt gdp_gate_norm_kernel, ops.cu:682-713, adapted: bf16 gate in, bf16 y out) -- jit_kernel/gdp_prompt_basalt."""
    return "GDP-CONV-PREP" not in _WAYS_OFF and str(os.environ.get("FLLIPER_ML5_GDP_CONV_PREP", "1") or "1").strip() != "0"


def gdp_piece_rows(packed: bool = False) -> int:
    """v100-1225 ``FLLIPER_ML5_GDP_PIECE_ROWS`` (also in the switch file, read at every prompt pass): the prompt kernels of the linear attention take the rows of a pass so many at a time. 0 = all of them
    at once. Unset: 1024 where the projections are ``packed`` (EXL3, the 422B), all at once elsewhere (the 95B: nobody has measured it there).

    WHY. The kernels want their rows in fp32: q, k and v of the 422B's 40 heads are 28160 numbers a row, 113 KB beside the 56 KB they come from, and with the three products beside their concatenation a row
    had 182 KB for its mixer alone, a row's residual streams being 34. The recurrence goes over the rows in order and hands its state on, the conv needs the three rows before: a piece takes both from the
    one before it, the arithmetic is the same. So the fp32 rows stand for one piece, and packed projections write side by side into the rows themselves, in the fp16 of their kernels. A piece more is about
    a dozen small launches a mixer."""
    raw, unset = str(os.environ.get("FLLIPER_ML5_GDP_PIECE_ROWS", "") or "").strip().lower(), 1024 if packed else 0
    if raw in ("off", "false", "no"):
        return 0
    try:
        return max(0, int(float(raw))) if raw else unset
    except ValueError:
        return unset


#: why a pass with snapshots runs in parts although the switch is on (the boot self-test's word), None = it runs once
_CUT_ONCE_OFF: List[Optional[str]] = [None]


def gdp_cut_once_on() -> bool:
    """nemochonk-1222 (v100, short passes): FLLIPER_ML5_GDP_CUT_ONCE (default ON; "0" = a part a snapshot, as before). A pass whose state the prefix tree
    snapshots (its own track, a turn anchor) computed EVERY kernel of the mixer once a part -- two or three times in each of the 32 mixers, a short turn's
    fixed cost. Only the recurrence has to stop at a snapshot: the products, the conv prep, the gram and the gated norm see the pass once
    (:meth:`GDPMixer._prompt_prepped`). The runtime switch file turns it (formhp_pf2b_switches.NAMES)."""
    return _CUT_ONCE_OFF[0] is None and str(os.environ.get("FLLIPER_ML5_GDP_CUT_ONCE", "1") or "1").strip() != "0"


#: a W8A16 product of another row count: the sums' order and the bf16 rounding of its output (~2e-3 a value), through the mixer
CUT_ONCE_TOL = 1e-2


@torch.no_grad()
def gdp_cut_selftest(mixer: Any, device, rows: int = 160, chunk: int = 64, seed: int = 1224) -> str:
    """The boot's check of :func:`gdp_cut_once_on` on the card (the state at an anchor goes into the prefix tree and onto the disk -- an error there
    would be silent and lasting). Random rows after a carried state, through the mixer with its own weights:

      * for every place an anchor can have -- after the first row, after the last, at a chunk's end, two in one pass, before the first row and before the last --
        the pass computed once against the pass in parts (the way until now): its outputs, the state and the conv tail at every anchor, the final state;
      * a next turn on each anchor the new way left: the rows behind it from that state, against the same rows of a pass computed fresh without any anchor;
      * what the same comparison says of an anchor ONE ROW off: it must stand out by three times the largest difference found, or the check proves nothing.

    The products of a whole pass and of its parts run in differently wide kernels, so the bound is that of a product's rounding (CUT_ONCE_TOL, relative rms), not
    equality. Anything above it: the passes run in parts, as before, the reason named; the boot goes on. -> the line's text."""
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    d = int(mixer.wq.shape[1])
    x = torch.randn(rows + 8, d, generator=g, dtype=torch.float32).to(dev, torch.bfloat16)      # float32 BY NAME (g1c audit)
    before: Dict[str, torch.Tensor] = {}
    mixer.forward(x[rows:], before)

    def run(cuts: Sequence[int], once: bool):
        """-> (outputs, [(S, conv tail) at each cut ..., the final one])."""
        states, st = [], {k: v.clone() for k, v in before.items()}

        def keep(_what, s: Dict[str, torch.Tensor]) -> None:
            states.append((s["S"].clone(), s["conv"].clone()))

        plan = [(int(c), None) for c in cuts]
        y = mixer.forward(x[:rows], st, cuts=plan, snap=keep) if once else mixer.by_parts(x[:rows], st, plan, keep)
        return y, states + [(st["S"], st["conv"])]

    fresh, (end,) = run((), True)
    worst = {"outputs": (0.0, ""), "state": (0.0, ""), "conv tail": (0.0, ""), "next turn": (0.0, "")}

    def note(what: str, dev_: float, where: str) -> None:
        if not dev_ <= worst[what][0]:                                                           # a NaN is the worst
            worst[what] = (dev_, where)

    places = ((1,), (rows,), (chunk,), (chunk, 2 * chunk + 2), (0, rows - 1))
    for cuts in places:
        (ya, sa), (yb, sb) = run(cuts, True), run(cuts, False)
        at = [f"{c} of {cuts}" for c in cuts] + [f"the end of {cuts}"]
        note("outputs", _rel_rms(ya, yb) if ya.shape == yb.shape else float("nan"), str(cuts))
        if len(sa) != len(sb):
            note("state", float("nan"), f"{len(sa)} snapshots for {len(sb)} at {cuts}")
        for a, b, w in zip(sa, sb, at):
            note("state", _rel_rms(a[0], b[0]), w)
            note("conv tail", _rel_rms(a[1], b[1]), w)
        for c, a in zip(cuts, sa):
            if c < rows:
                st = {"S": a[0], "conv": a[1]}
                y = mixer.forward(x[c:rows], st)
                note("next turn", max(_rel_rms(y, fresh[c:]), _rel_rms(st["S"], end[0]), _rel_rms(st["conv"], end[1])), f"from {c}")
    _, off = run((chunk, chunk + 1, rows - 1), False)
    row = min(_rel_rms(off[1][0], off[0][0]), _rel_rms(off[3][0], off[2][0]))
    top = max((v for v, _ in worst.values()), key=lambda v: float("inf") if v != v else v)
    txt = (f"{rows} rows, anchors after {places}: once against in parts, " + ", ".join(f"{k} {v:.1e} ({w})" for k, (v, w) in worst.items())
           + f" (largest relative rms, contract <= {CUT_ONCE_TOL:.0e}); a state one row off differs by {row:.1e}")
    if not (top <= CUT_ONCE_TOL and row >= 3.0 * top):
        _CUT_ONCE_OFF[0] = txt
        logger.error("GDP-CUT-ONCE SELFTEST FAILED %s: passes with anchors run in parts, as before", txt)
    return txt


@torch.no_grad()
def gdp_range_cut_selftest(mixer: Any, device, rows: int = 160, chunk: int = 64, seed: int = 1224) -> str:
    """nemochonk-1222: the boot's check, beside :func:`gdp_cut_selftest` and by its bound, of a turn anchor in a pass that runs as two overlapping ranges
    (formhp_pf_overlap.turn_refusal; the same self-test as for the snapshot). For every place the anchor can have about the cut -- before it, on it,
    the row behind it, the first and the last row -- the rule that cuts the descriptor (``turn_anchor.TurnTracks.cut``) says which range takes the snapshot and where; the two
    ranges run one after the other as the wavefront's do, against the whole pass that runs once: the outputs, the state and the conv tail at the anchor, the final state, and the
    next turn from it. Above CUT_ONCE_TOL, or if a state one row off does not stand out: such a pass runs its layers one after the other, as before, the reason named."""
    from flliper.srt import formhp_pf_overlap as _pfo
    from flliper.srt.pdflip.turn_anchor import TurnTracks

    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(rows + 8, int(mixer.wq.shape[1]), generator=g, dtype=torch.float32).to(dev, torch.bfloat16)      # float32 BY NAME (g1c audit)
    before: Dict[str, torch.Tensor] = {}
    mixer.forward(x[rows:], before)
    prefix = 1000
    worst: Dict[str, Tuple[float, str]] = {k: (0.0, "") for k in ("outputs", "state", "conv tail", "next turn")}

    def note(what: str, dev_: float, where: str) -> None:
        if not dev_ <= worst[what][0]:                                                           # a NaN is the worst
            worst[what] = (dev_, where)

    def run(pieces: Sequence[Tuple[int, int, Sequence[int]]]):
        """Ranges [a, b) with the cuts each takes -> (outputs, the snapshots, the final state)."""
        got, st, ys = [], {k: v.clone() for k, v in before.items()}, []
        for a, b, cuts in pieces:
            ys.append(mixer.forward(x[a:b], st, cuts=[(int(c), None) for c in cuts], snap=lambda _w, s: got.append((s["S"].clone(), s["conv"].clone()))))
        return torch.cat(ys), got, st

    def halves(m: int, r: int) -> List[Tuple[int, int, List[int]]]:
        tt = TurnTracks(1)
        tt.add(0, None, prefix + r, prefix, rows)
        a, b = tt.cut(m)
        return [(0, m, [t - p for t, p in zip(a.targets, a.prefixes)]), (m, rows, [t - p for t, p in zip(b.targets, b.prefixes)])]

    near = float("inf")
    for m in (chunk, 2 * chunk):
        for r in (1, m - 1, m, m + 1, rows):
            at = f"row {r}, cut {m}"
            (y1, s1, e1), (y2, s2, e2) = run([(0, rows, [r])]), run(halves(m, r))
            note("outputs", _rel_rms(y2, y1), at)
            if len(s1) != 1 or len(s2) != 1:
                note("state", float("nan"), f"{len(s2)} snapshots at {at}")
                continue
            note("state", max(_rel_rms(s2[0][0], s1[0][0]), _rel_rms(e2["S"], e1["S"])), at)
            note("conv tail", max(_rel_rms(s2[0][1], s1[0][1]), _rel_rms(e2["conv"], e1["conv"])), at)
            if r < rows:
                st = {"S": s2[0][0], "conv": s2[0][1]}
                y = mixer.forward(x[r:rows], st)
                note("next turn", max(_rel_rms(y, y1[r:]), _rel_rms(st["S"], e1["S"])), at)
                near = min(near, _rel_rms(run([(0, rows, [r + 1])])[1][0][0], s1[0][0]))
    top = max((v for v, _ in worst.values()), key=lambda v: float("inf") if v != v else v)
    txt = (f"{rows} rows in two ranges, an anchor about the cut: " + ", ".join(f"{k} {v:.1e} ({w})" for k, (v, w) in worst.items())
           + f" (largest relative rms, contract <= {CUT_ONCE_TOL:.0e}); a state one row off differs by {near:.1e}")
    if not (top <= CUT_ONCE_TOL and near >= 3.0 * top):
        _pfo.turn_cut_off(txt)
        logger.error("GDP-RANGE-CUT SELFTEST FAILED %s: a pass with a turn anchor runs its layers one after the other, as before", txt)
    return txt


#: v100-1224: how far the packed mixer's kernels may be off: a multiple of the chain's own distance to float64 and what is added to it (output: of a row's rms, states: of the
#: largest value); the conv window is a copy of the products' rows in the model dtype: one bf16 step of the largest value
GDP_PACKED_TOL = (1.5, 1e-3, 2.0 ** -7)


@torch.no_grad()
def gdp_packed_selftest(mixer: Any, device, width: int = 4, seqs: int = 2, seed: int = 1224, case: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None) -> str:
    """The boot's check of :func:`gdp_packed_on` on the card, with the mixer's own packed weights: one check pass of ``seqs`` sequences x ``width`` tokens on a pool of the runtime's
    layout, through the three kernels and through the chain, both against the step written out in float64 (``gdp_step.reference_step``) on the SAME products -- those come from one
    kernel in either form. Judged by distance to float64, not by equality: the new way may be GDP_PACKED_TOL off. More, or a value that is not finite: the mixers keep the chain,
    named; the boot goes on. ``case`` = (rows [seqs x width, D], conv tails [slots, C, 3], states [slots, H, V, K]) instead of random ones (a card probe's, taken from the model at work);
    sequence i lies in slot ``seqs - i``. -> the line's text."""
    from flliper.kernels.ops.mamba.gdp_step import reference_step

    dev, dt = torch.device(device), mixer.dtype_
    g = torch.Generator(device="cpu").manual_seed(seed)
    h, kd, vd, r, d = mixer.h, mixer.kd, mixer.vd, mixer.r, int(mixer.wq.shape[1])
    c, n = int(mixer.cw_all.shape[0]), seqs * width
    rnd = lambda *shape, scale=1.0: torch.randn(*shape, generator=g, dtype=torch.float32) * scale          # noqa: E731  (float32 BY NAME: the loader's default dtype is bf16)
    x, conv, s0 = case if case is not None else (rnd(n, d).to(dev, dt), rnd(seqs + 1, c, 3).to(dev, dt), rnd(seqs + 1, h, vd, kd, scale=0.1).to(dev))
    slots, irows = torch.arange(seqs, 0, -1, device=dev), torch.arange(seqs, device=dev)

    def run() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ssm = torch.zeros(seqs, width, h, vd, kd, dtype=torch.float32, device=dev)
        win = torch.zeros(seqs, c, width + 2, dtype=dt, device=dev)
        return mixer.verify_pool(x, s0, conv, slots, ssm, win, irows, width, phys=win), ssm, win

    if not mixer._fused(x):
        _GDP_PACKED_OFF[0] = f"{n} rows of {dt} on {dev} do not take the three kernels"
        logger.error("GDP-PACKED SELFTEST FAILED %s: packed mixers keep the chain of single operations", _GDP_PACKED_OFF[0])
        return _GDP_PACKED_OFF[0]
    new = run()
    was, _GDP_PACKED_OFF[0] = _GDP_PACKED_OFF[0], "the comparison's other side"
    try:
        old = run()
    finally:
        _GDP_PACKED_OFF[0] = was
    _, (q, k, v, gate) = _x3.products(x, mixer.x3_in.heads)
    ab = x.double() @ mixer.x3_in.tail.double().t()
    y, states, window = reference_step(
        torch.cat((q, k, v), dim=1).view(seqs, width, c), gate.reshape(seqs, width, h * vd), ab.view(seqs, width, h + h * r), cw=mixer.cw_all,
        tail=conv[slots].transpose(1, 2), s0=s0[slots], a_log=mixer.A_log, dt_bias=mixer.dt_bias, o_norm=mixer.o_norm, heads=h, key_dim=kd, value_dim=vd, householder=r,
        eps=float(mixer.eps), lower=mixer.lower)
    out = _x3.linear(y.reshape(n, h * vd).float(), mixer.wo).double()                                       # float32 rows in: the kernel's own float32 sums
    rms = out.pow(2).mean(-1, keepdim=True).sqrt()

    def off(got: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> List[float]:
        # the states a token at a time (all of them in float64 are 21 MB); torch's max, not Python's: a NaN must come through
        far = torch.stack([(got[1][:, t].double() - states[:, t]).abs().max() for t in range(width)]).max()
        return [float(((got[0].double() - out).abs() / rms).max()), float(far / states.abs().max()),
                float((got[2].double() - window).abs().max() / window.abs().max())]

    a, b = off(new), off(old)
    mul, add, step = GDP_PACKED_TOL
    ok = all(e <= bound for e, bound in zip(a, (mul * b[0] + add, mul * b[1] + add, step)))                 # (a NaN is no <=)
    txt = (f"{seqs} sequences x {width} tokens at H {h} K {kd} V {vd} R {r}: distance to float64, three kernels / chain: "
           + ", ".join(f"{name} {e:.1e} / {f:.1e}" for name, e, f in zip(("output", "states", "conv window"), a, b))
           + f" (allowed {mul:g} x the chain's + {add:.0e}, the window {step:.1e})")
    if not ok:
        _GDP_PACKED_OFF[0] = txt
        logger.error("GDP-PACKED SELFTEST FAILED %s: packed mixers keep the chain of single operations", txt)
    return txt


@torch.no_grad()
def gdp_range_cut_selftest(mixer: Any, device, rows: int = 160, chunk: int = 64, seed: int = 1224) -> str:
    """nemochonk-1222: the boot's check, beside :func:`gdp_cut_selftest` and by its bound, of a turn anchor in a pass that runs as two overlapping ranges
    (formhp_pf_overlap.turn_refusal; the same self-test as for the snapshot). For every place the anchor can have about the cut -- before it, on it,
    the row behind it, the first and the last row -- the rule that cuts the descriptor (``turn_anchor.TurnTracks.cut``) says which range takes the snapshot and where; the two
    ranges run one after the other as the wavefront's do, against the whole pass that runs once: the outputs, the state and the conv tail at the anchor, the final state, and the
    next turn from it. Above CUT_ONCE_TOL, or if a state one row off does not stand out: such a pass runs its layers one after the other, as before, the reason named."""
    from flliper.srt import formhp_pf_overlap as _pfo
    from flliper.srt.pdflip.turn_anchor import TurnTracks

    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(rows + 8, int(mixer.wq.shape[1]), generator=g, dtype=torch.float32).to(dev, torch.bfloat16)      # float32 BY NAME (g1c audit)
    before: Dict[str, torch.Tensor] = {}
    mixer.forward(x[rows:], before)
    prefix = 1000
    worst: Dict[str, Tuple[float, str]] = {k: (0.0, "") for k in ("outputs", "state", "conv tail", "next turn")}

    def note(what: str, dev_: float, where: str) -> None:
        if not dev_ <= worst[what][0]:                                                           # a NaN is the worst
            worst[what] = (dev_, where)

    def run(pieces: Sequence[Tuple[int, int, Sequence[int]]]):
        """Ranges [a, b) with the cuts each takes -> (outputs, the snapshots, the final state)."""
        got, st, ys = [], {k: v.clone() for k, v in before.items()}, []
        for a, b, cuts in pieces:
            ys.append(mixer.forward(x[a:b], st, cuts=[(int(c), None) for c in cuts], snap=lambda _w, s: got.append((s["S"].clone(), s["conv"].clone()))))
        return torch.cat(ys), got, st

    def halves(m: int, r: int) -> List[Tuple[int, int, List[int]]]:
        tt = TurnTracks(1)
        tt.add(0, None, prefix + r, prefix, rows)
        a, b = tt.cut(m)
        return [(0, m, [t - p for t, p in zip(a.targets, a.prefixes)]), (m, rows, [t - p for t, p in zip(b.targets, b.prefixes)])]

    near = float("inf")
    for m in (chunk, 2 * chunk):
        for r in (1, m - 1, m, m + 1, rows):
            at = f"row {r}, cut {m}"
            (y1, s1, e1), (y2, s2, e2) = run([(0, rows, [r])]), run(halves(m, r))
            note("outputs", _rel_rms(y2, y1), at)
            if len(s1) != 1 or len(s2) != 1:
                note("state", float("nan"), f"{len(s2)} snapshots at {at}")
                continue
            note("state", max(_rel_rms(s2[0][0], s1[0][0]), _rel_rms(e2["S"], e1["S"])), at)
            note("conv tail", max(_rel_rms(s2[0][1], s1[0][1]), _rel_rms(e2["conv"], e1["conv"])), at)
            if r < rows:
                st = {"S": s2[0][0], "conv": s2[0][1]}
                y = mixer.forward(x[r:rows], st)
                note("next turn", max(_rel_rms(y, y1[r:]), _rel_rms(st["S"], e1["S"])), at)
                near = min(near, _rel_rms(run([(0, rows, [r + 1])])[1][0][0], s1[0][0]))
    top = max((v for v, _ in worst.values()), key=lambda v: float("inf") if v != v else v)
    txt = (f"{rows} rows in two ranges, an anchor about the cut: " + ", ".join(f"{k} {v:.1e} ({w})" for k, (v, w) in worst.items())
           + f" (largest relative rms, contract <= {CUT_ONCE_TOL:.0e}); a state one row off differs by {near:.1e}")
    if not (top <= CUT_ONCE_TOL and near >= 3.0 * top):
        _pfo.turn_cut_off(txt)
        logger.error("GDP-RANGE-CUT SELFTEST FAILED %s: a pass with a turn anchor runs its layers one after the other, as before", txt)
    return txt


def gdp_selftest_mib(mixer: Any, rows: int = 384) -> float:
    """What a check of the prompt kernels holds at its peak, for the ledger: GDP_SELFTEST_BYTES a row and head (R 3; the forms in torch and what they are compared with)."""
    return math.ceil(int(rows) * int(mixer.h) * GDP_SELFTEST_BYTES / float(1 << 20))


def gdp_prompt_checks(gdp: Any, home: torch.device) -> Optional[str]:
    """The start's checks of the prefill's GDP kernels on the card, in their order (v100 2b, 2c, the snapshots), a line each; -> why the prefill keeps the expansion + fla, None = it does not.

    A model WITHOUT a lower bound of the decay stops here where the kernels are not what they should be: it never ran beside them as it runs now. One WITH a bound served on the
    expansion + fla until these kernels knew bounds: it goes back to that way, the reason named as an error, and starts."""
    from flliper.srt import formhp_pf_overlap as _pfo_t
    from flliper.srt import formhp_vram_ledger as _fvl

    why = gdp.prompt_unfit(home)
    if why is not None:
        return why
    try:
        with _fvl.scope("GDP prompt scan selftest (Basalt kernels, step rule, fla)", gdp_selftest_mib(gdp)):
            logger.info("GDP-PROMPT-SCAN SELFTEST OK %s", gdp_prompt_scan_selftest(gdp, home))
        if not gdp_conv_prep_on():
            logger.info("GDP-CONV-PREP off: FLLIPER_ML5_GDP_CONV_PREP=0 (2b's conv kernel + fp32 widening + gdp_prep)")
            return None
        # v100 2c: the adapted conv prep and gated norm (bf16 in) against their fp32 forms and 2b's path
        with _fvl.scope("GDP conv prep selftest (adapted Basalt kernels, 2b path)", gdp_selftest_mib(gdp)):
            _boot_check("GDP-CONV-PREP", lambda: gdp_conv_prep_selftest(gdp, home), "the conv kernel, the fp32 rows and gdp_prep run a prefill pass "
                        "(2b's form, as FLLIPER_ML5_GDP_CONV_PREP=0), one with a snapshot in parts and its layers one after the other")
            if gdp_conv_prep_on():                               # without it a pass with a snapshot runs in parts (GDPMixer.forward): nothing to check
                _cut_txt = gdp_cut_selftest(gdp, home)
                logger.info("GDP-CUT-ONCE %s %s", "SELFTEST OK" if gdp_cut_once_on() else "OFF (passes with anchors in parts)", _cut_txt)
                _pfo_t.turn_cut_off(None)
                _pfo_t.turn_cut_while(gdp_prompt_scan_on)       # what was checked are these kernels: without them such a pass goes as before
                _rng_txt = gdp_range_cut_selftest(gdp, home)
                if _pfo_t.turn_cut_tested():                     # whatever the switch says: the verdict is the kernels'
                    logger.info("GDP-RANGE-CUT SELFTEST OK %s: a pass with a turn anchor may overlap (FLLIPER_FORMHP_PF_OVERLAP_TURN=%s; 0 = one layer after "
                                "the other, probe = probes only)", _rng_txt, os.environ.get(_pfo_t.TURN_ENV, "1"))
    except Exception as e:  # noqa: BLE001 -- a model with a bound has the way it served on until now
        if getattr(gdp, "lower", None) is None:
            raise
        _PROMPT_SCAN_OFF[0] = f"the start's check failed: {e!r}"[:900]
        _pfo_t.turn_cut_off("the snapshot's self-test did not run through on this boot's GDP kernels")
        logger.error("GDP-PROMPT-SCAN SELFTEST FAILED %r: the prefill keeps the expansion + fla", e)
        return _PROMPT_SCAN_OFF[0]
    return None


def materialize_gdp_fused(model: nn.Module, device: torch.device) -> int:
    """Give every GDP mixer of ``model`` whose parameters are still on ``meta`` its fused storage on ``device``
    (:meth:`GDPMixer.materialize_fused`; packed projections, formhp-422b-1222: :meth:`GDPMixer.materialize_packed`); BEFORE the generic materialisation (which then finds these
    parameters placed). -> mixers done."""
    n = 0
    for mod in model.modules():
        if not isinstance(mod, GDPMixer) or mod.wq.device.type != "meta":
            continue
        n += bool(mod.materialize_packed(device) if isinstance(mod.wq, _x3.X3Weight) else mod.materialize_fused(device))
    return n


class GDPMixer(nn.Module):
    """Gated DeltaProduct. State per sequence: ``S`` float32 [H, V, K] and ``conv`` [kernel - 1, C] (the raw q|k|v rows
    of the last tokens)."""

    _LIN = ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta")
    _CONV = ("q_conv1d", "k_conv1d", "v_conv1d")

    def materialize_fused(self, device: torch.device) -> bool:
        """The six input projections as ONE weight ``w_in`` (rows [q | k | v | gate | decay | beta]) and the three conv tap
        tables as one ``cw_all``; the nine parameters become VIEWS of them (the loader fills the views, the sequence form
        reads them): no byte twice. False = left alone (a conv width the fused kernels are not written for)."""
        from flliper.kernels.ops.mamba.gdp_step import GDP_TAPS

        if int(self.q_conv1d.shape[1]) != GDP_TAPS:
            return False
        dt, d = self.dtype_, int(self.wq.shape[1])
        mx_rules = self.__dict__.get("_mx_rules") or {}
        if "wq" in mx_rules:
            # nemochonk-1220 (MXFP8): the input projection as ONE MXFP8 storage for q | k | v | gate (codes + blocked scales; a view's
            # scales are a contiguous run because every group is a multiple of 128 rows) and ONE model-dtype storage for decay | beta;
            # w_in = their product, concatenated as the BF16 w_in gave it (ml5_mxfp8.MxCat)
            mxn, bfn = self._LIN[:4], self._LIN[4:]
            rows = [int(getattr(self, n).shape[0]) for n in mxn]
            codes = torch.empty(sum(rows), d, dtype=torch.uint8, device=device)
            sw = torch.empty(_mx.swizzled_bytes(sum(rows), d), dtype=torch.uint8, device=device)
            per_row = _mx.swizzled_bytes(128, d) // 128
            off = 0
            for n, r in zip(mxn, rows):
                self._parameters[n] = nn.Parameter(codes[off:off + r], requires_grad=False)
                self._parameters[n + "__mxs"] = nn.Parameter(sw[off * per_row:(off + r) * per_row], requires_grad=False)
                off += r
            brow = [int(getattr(self, n).shape[0]) for n in bfn]
            tail = torch.empty(sum(brow), d, dtype=dt, device=device)
            off = 0
            for n, r in zip(bfn, brow):
                self._parameters[n] = nn.Parameter(tail[off:off + r], requires_grad=False)
                off += r
            self.w_in = _mx.MxCat(_mx.MxView(codes, sw, "own", "w_in", act=_mx.act_mode((self.__dict__.get("_mx_parts") or {}).get("wq", "gdp"))),
                                  tail)
        else:
            rows = [int(getattr(self, n).shape[0]) for n in self._LIN]
            self.w_in = torch.empty(sum(rows), d, dtype=dt, device=device)
            off = 0
            for n, r in zip(self._LIN, rows):
                self._parameters[n] = nn.Parameter(self.w_in[off:off + r], requires_grad=False)
                off += r
        self.cw_all = self._views_of_one(self._CONV, GDP_TAPS, device)
        return True

    def _views_of_one(self, names: Sequence[str], columns: int, device: torch.device) -> torch.Tensor:
        """The parameters ``names`` as views of ONE storage [their rows, ``columns``] in the model dtype (the loader fills the views) -> it."""
        rows = [int(getattr(self, n).shape[0]) for n in names]
        one = torch.empty(sum(rows), columns, dtype=self.dtype_, device=device)
        off = 0
        for n, r in zip(names, rows):
            self._parameters[n] = nn.Parameter(one[off:off + r], requires_grad=False)
            off += r
        return one

    def materialize_packed(self, device: torch.device) -> bool:
        """v100-1224: :meth:`materialize_fused` of a mixer whose q | k | v | gate stay packed (EXL3; each keeps its own storage, the generic materialisation gives it): decay | beta
        become views of one weight, the conv taps of one table, no byte twice. The decode step then runs the fused kernels (:func:`gdp_packed_on`); a prefill pass reads the six
        parameters as before. False = left alone (another conv width, a projection that is not packed)."""
        from flliper.kernels.ops.mamba.gdp_step import GDP_TAPS

        heads = [getattr(self, n) for n in self._LIN[:4]]
        if int(self.q_conv1d.shape[1]) != GDP_TAPS or not all(isinstance(w, _x3.X3Weight) for w in [*heads, self.wo]):
            return False
        self.x3_in = _x3.X3In(heads, self._views_of_one(self._LIN[4:], int(self.wq.shape[1]), device))
        self.cw_all = self._views_of_one(self._CONV, GDP_TAPS, device)
        return True

    def _fused(self, x: torch.Tensor) -> bool:
        if not GDP_FUSED or x.dtype != torch.bfloat16:
            return False
        if self.x3_in is not None:                             # v100-1224: packed projections; the few rows of a decode round, on a card or in Triton's interpreter
            return gdp_packed_on() and (x.is_cuda or _mmvf._interp()) and _x3._few_rows(int(x.shape[0]))
        return self.w_in is not None and x.is_cuda

    def _in_proj(self, x: torch.Tensor):
        """v100 2a (:func:`gdp_in_fused`): (raw q | k | v [T, C], gate [T, H V], decay logits [T, H], beta logits [T, H R]) of the rows
        x [T, D] from the fused storage -- ONE product for q | k | v | gate, ONE for decay | beta -- raw, decay and beta as column views,
        the gate as its own copy (the fused product is freed with raw after the conv, as the six products' raw was); None = no fused
        storage (CPU unit models, a conv width the fused kernels are not written for) or switched off."""
        w_in = self.w_in
        if w_in is None or not gdp_in_fused():
            return None
        c = int(self.wq.shape[0]) + int(self.wk.shape[0]) + int(self.wv.shape[0])
        ng = int(self.wo_gate.shape[0])
        if isinstance(w_in, _mx.MxCat):
            lin = _mx.mx_linear(x, w_in.mx)                                   # q | k | v | gate: the MXFP8 rows, one product
            ab = _TF.linear(x.to(w_in.tail.dtype), w_in.tail)                 # decay | beta: the model-dtype rows, one product
        else:
            full = _TF.linear(x, w_in)                                        # the model-dtype w_in: one product, the six row groups
            lin, ab = full[:, :c + ng], full[:, c + ng:].clone()              # decay | beta copied out: full goes with raw
        return lin[:, :c], lin[:, c:c + ng].clone(), ab[:, :self.h], ab[:, self.h:]

    def prompt_unfit(self, device: torch.device) -> Optional[str]:
        """v100 2b (:func:`gdp_prompt_scan_on`): why a prefill pass on ``device`` keeps the expansion + fla (None = Basalt's prompt
        kernels run it). Kept per device (the shape and the card do not change)."""
        if not gdp_prompt_scan_on():
            return _PROMPT_SCAN_OFF[0] or "FLLIPER_ML5_GDP_PROMPT_SCAN=0"
        if self.lower is not None and not float(self.lower) < 0.0:
            return f"a decay lower bound {self.lower}, no negative number"
        memo = self.__dict__.setdefault("_prompt_unfit_memo", {})
        key = str(device)
        if key not in memo:
            from flliper.jit_kernel import gdp_prompt_basalt as _gpb

            memo[key] = _gpb.unfit(torch.device(device), self.kd, self.vd, self.r)
        return memo[key]

    def _prompt_delta(self, conv: torch.Tensor, ab: torch.Tensor, s0: Optional[torch.Tensor], prepared: bool = False, cuts: Sequence[int] = (),
                      at: Optional[Callable[[int, torch.Tensor], None]] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """v100 2b: the delta rule of a prefill pass through Basalt's prompt kernels on the rows ``gdp_prompt_basalt.pack_rows`` laid
        out (``conv`` fp32 q | k | v, ``ab`` fp32 decay | step inputs | records) -> (o [T, H V] fp32 = state . q / sqrt(K) after each
        token's R steps, the final state [H, V, K] fp32). ``cuts`` / ``at``: ``gdp_prompt_basalt.prompt_scan``'s."""
        from flliper.jit_kernel import gdp_prompt_basalt as _gpb

        s = (torch.zeros(self.h, self.vd, self.kd, dtype=torch.float32, device=conv.device) if s0 is None
             else s0.to(torch.float32).clone().contiguous())
        more = {"cuts": cuts, "at": at} if cuts else {}
        if not prepared:                               # (rows made ready before hold the decay's bound already)
            more["lower"] = self.lower
        o = _gpb.prompt_scan(conv, ab, self.A_log.float().contiguous(), self.dt_bias.float().contiguous(), s, self.h, self.r,
                             prepared=prepared, **more)
        return o, s

    def _f32_of(self, name: str, build: Callable[[], torch.Tensor], device: torch.device) -> torch.Tensor:
        """A small fp32 table of the mixer's weights on ``device``, built once (the conv taps, the norm's weights)."""
        got = self.__dict__.get(name)
        if got is None or got.device != device:
            got = self.__dict__[name] = build().to(device=device, dtype=torch.float32).contiguous()
        return got

    def _conv_taps32(self, device: torch.device) -> torch.Tensor:
        return self._f32_of("_taps32_cache", lambda: torch.cat((self.q_conv1d, self.k_conv1d, self.v_conv1d), dim=0).float(), device)

    def prep_fits(self, raw: torch.Tensor, gate: torch.Tensor) -> bool:
        """v100 2c (:func:`gdp_conv_prep_on`): the adapted conv prep + gate norm run this pass (bf16 rows with unit column stride on a card
        where the prompt kernels run, the model's 4 taps)."""
        from flliper.jit_kernel import gdp_prompt_basalt as _gpb

        return bool(raw.is_cuda and raw.dtype == torch.bfloat16 and gate.dtype == torch.bfloat16 and raw.stride(-1) == 1
                    and gate.stride(-1) == 1 and gdp_conv_prep_on() and int(self.q_conv1d.shape[1]) == _gpb.CONV_TAPS
                    and self.prompt_unfit(raw.device) is None)

    def packed_rows(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """v100-1225 (:func:`gdp_piece_rows`): q | k | v [T, C] of a prompt pass from the packed projections, side by side in ONE fp16 block as their kernels write them: no block a projection, no
        concatenation, no second dtype beside it (:meth:`_prompt_prepped` rounds a piece at a time). None = another way through the mixer."""
        from flliper.jit_kernel import gdp_prompt_basalt as _gpb

        heads = (self.wq, self.wk, self.wv)
        if not (all(isinstance(w, _x3.X3Weight) for w in heads) and gdp_piece_rows(True) and (x.is_cuda or _mmvf._interp()) and x.dtype == torch.bfloat16 and not _x3._few_rows(int(x.shape[0]))
                and gdp_conv_prep_on() and int(self.q_conv1d.shape[1]) == _gpb.CONV_TAPS and self.prompt_unfit(x.device) is None):
            return None
        return _x3.side_by_side(x, heads)

    @staticmethod
    def new_tail(tail: Optional[torch.Tensor], raw: torch.Tensor, width_1: int = 3) -> torch.Tensor:
        """The conv's state after ``raw`` [T, C]: the last ``width_1`` rows of [tail | raw] (oldest first) in raw's dtype, contiguous --
        what :meth:`_conv_kernel` / :meth:`_conv_chain` hand back."""
        if int(raw.shape[0]) >= width_1:
            return raw[-width_1:].contiguous()
        old = tail.to(raw.dtype) if tail is not None else raw.new_zeros(width_1, raw.shape[1])
        return torch.cat((old, raw), dim=0)[-width_1:].contiguous()

    def _prompt_prepped(self, raw: torch.Tensor, gate: torch.Tensor, decay: torch.Tensor, beta_l: torch.Tensor,
                        state: Dict[str, torch.Tensor], cuts: Sequence[Tuple[int, Any]] = (), snap: Optional[Callable] = None) -> torch.Tensor:
        """v100 2c: a prefill pass's mixer after its in-projection on the adapted kernels: ONE conv prep (conv, SiLU, L2 norms, decay /
        beta) from the bf16 rows in place, Basalt's gram + scan, ONE gated norm from the bf16 gate -> y [T, H V] bf16 (the
        out-projection's input). ``state`` takes the new conv tail and the final delta state. ``cuts`` / ``snap``: :meth:`forward`'s -- the recurrence
        stops at each cut, everything around it runs once; the conv tail there is the raw rows before the cut."""
        from flliper.jit_kernel import gdp_prompt_basalt as _gpb

        piece = gdp_piece_rows(raw.dtype != torch.bfloat16)
        if raw.dtype != torch.bfloat16 or 0 < piece < int(raw.shape[0]):
            return self._prompt_pieces(raw, gate, decay, beta_l, state, cuts, snap, piece or int(raw.shape[0]))
        tail = state.get("conv")
        dev = raw.device
        tail32 = (tail.to(device=dev, dtype=torch.float32).contiguous() if tail is not None
                  else torch.zeros(int(self.q_conv1d.shape[1]) - 1, int(raw.shape[1]), dtype=torch.float32, device=dev))
        ab32 = _gpb.ab_rows(decay, beta_l, self.h, self.r)
        conv32 = _gpb.conv_prep(raw, self._conv_taps32(dev), tail32, ab32, self.A_log.float().contiguous(),
                                self.dt_bias.float().contiguous(), self.h, self.r, self.lower)
        width_1 = int(self.q_conv1d.shape[1]) - 1

        def at(j: int, s: torch.Tensor) -> None:
            snap(cuts[j][1], {"S": s, "conv": self.new_tail(tail, raw[:cuts[j][0]], width_1)})

        state["conv"] = self.new_tail(tail, raw, width_1)
        o, state["S"] = self._prompt_delta(conv32, ab32, state.get("S"), prepared=True, cuts=[c for c, _ in cuts], at=at)
        del conv32, ab32
        return _gpb.gate_norm(o, gate, self._f32_of("_o_norm32_cache", lambda: self.o_norm.float(), dev), float(self.eps), self.h)

    def _prompt_pieces(self, raw: torch.Tensor, gate: torch.Tensor, decay: torch.Tensor, beta_l: torch.Tensor, state: Dict[str, torch.Tensor],
                       cuts: Sequence[Tuple[int, Any]], snap: Optional[Callable], piece: int) -> torch.Tensor:
        """v100-1225 (:func:`gdp_piece_rows`): :meth:`_prompt_prepped` for ``piece`` rows at a time -- the conv starts on the last three rows of the piece before, the recurrence on its state, a snapshot is
        taken in the piece it lies in. ``raw`` bf16, or fp16 as the packed projections wrote it (a piece is rounded when its turn comes)."""
        from flliper.jit_kernel import gdp_prompt_basalt as _gpb

        n, dev, width_1 = int(raw.shape[0]), raw.device, int(self.q_conv1d.shape[1]) - 1
        first, S = state.get("conv"), state.get("S")
        taps, a_log, dt_bias = self._conv_taps32(dev), self.A_log.float().contiguous(), self.dt_bias.float().contiguous()
        norm = self._f32_of("_o_norm32_cache", lambda: self.o_norm.float(), dev)
        before = first                                         # (the conv's rows before the piece: the state's, then the last ones of the piece before)
        y = torch.empty(n, self.h * self.vd, dtype=torch.bfloat16, device=dev)
        for a in range(0, n, piece):
            b = min(n, a + piece)
            rows = raw[a:b] if raw.dtype == torch.bfloat16 else raw[a:b].to(torch.bfloat16)
            mine = [(c - a, what) for c, what in cuts if a < c <= b or (c == 0 and a == 0)]
            tail32 = (before.to(device=dev, dtype=torch.float32).contiguous() if before is not None
                      else torch.zeros(width_1, int(raw.shape[1]), dtype=torch.float32, device=dev))
            ab32 = _gpb.ab_rows(decay[a:b], beta_l[a:b], self.h, self.r)
            conv32 = _gpb.conv_prep(rows, taps, tail32, ab32, a_log, dt_bias, self.h, self.r, self.lower)

            def at(j: int, s: torch.Tensor, rows=rows, before=before, mine=mine) -> None:
                snap(mine[j][1], {"S": s, "conv": self.new_tail(before, rows[:mine[j][0]], width_1)})

            o, S = self._prompt_delta(conv32, ab32, S, prepared=True, cuts=[c for c, _ in mine], at=at)
            del conv32, ab32
            y[a:b] = _gpb.gate_norm(o, gate[a:b], norm, float(self.eps), self.h)
            before = self.new_tail(before, rows, width_1)
            del o, rows, at
        state["conv"], state["S"] = before, S
        return y

    def _fused_step(self, x, s_buf, conv_buf, slots, width: int, spec=None, conv_cm: bool = False, inter=None, places=None) -> torch.Tensor:
        from flliper.kernels.ops.mamba.gdp_step import gdp_step

        ab = gate = None
        if self.x3_in is not None:
            # v100-1224: q | k | v | gate from the packed rows, one behind the other as their kernel wrote them; decay | beta one product
            lin, gate = self.x3_in.rows(x)
            ab = _lin16(x, self.x3_in.tail)
        elif isinstance(self.w_in, _mx.MxCat) and x.dim() == 2 and _mmvf.mmvf_fits(x, self.w_in.tail):
            # nemochonk-1221 (mmvf, main (a)): the BF16 decay | beta rows through mmvf into their own [rows, H + H R] tensor that the
            # delta kernel reads in place of the fused projection's last columns -- no torch.cat behind the two GEMMs (b12x keeps its
            # own output); the values the delta kernel reads are the same BF16 numbers
            ab = _mmvf.mmvf(x, self.w_in.tail)
            lin = _mx.mx_linear(x, self.w_in.mx)
        else:
            lin = F.linear(x, self.w_in)
        dense_mark("~gdp_in")
        y = gdp_step(lin, cw=self.cw_all, conv_buf=conv_buf, s_buf=s_buf, slots=slots, a_log=self.A_log,
                     dt_bias=self.dt_bias, o_norm=self.o_norm, heads=self.h, key_dim=self.kd, value_dim=self.vd,
                     householder=self.r, eps=float(self.eps), lower=self.lower, width=width, spec=spec, conv_cm=conv_cm,
                     inter=inter, ab=ab, gate=gate, places=places)
        dense_mark("~gdp_core")                                         # (the rest of the segment is wo)
        if gate is not None:
            return _x3.linear(y, self.wo, out_dtype=x.dtype)            # (y is fp16, what wo's kernel reads)
        return F.linear(y, self.wo)

    def __init__(self, cfg: MistralLarge5Config, dtype):
        super().__init__()
        d = cfg.hidden_size
        self.h, self.kd, self.vd, self.r = (cfg.linear_num_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim,
                                            cfg.linear_num_householder)
        self.eps = cfg.rms_norm_eps
        self.lower = cfg.linear_decay_lower_bound
        self.kernel = "auto"
        ck = cfg.linear_conv_kernel_dim
        self.wq = _param(cfg.gdp_q_dim, d, dtype=dtype)
        self.wk = _param(cfg.gdp_k_dim, d, dtype=dtype)             # rows [head, householder, dim]
        self.wv = _param(cfg.gdp_v_dim, d, dtype=dtype)
        self.wo_gate = _param(cfg.gdp_out_dim, d, dtype=dtype)
        self.w_decay = _param(self.h, d, dtype=dtype)
        self.w_beta = _param(self.h * self.r, d, dtype=dtype)       # rows [head, householder]
        self.q_conv1d = _param(cfg.gdp_q_dim, ck, dtype=dtype)
        self.k_conv1d = _param(cfg.gdp_k_dim, ck, dtype=dtype)
        self.v_conv1d = _param(cfg.gdp_v_dim, ck, dtype=dtype)
        self.A_log = _param(self.h, dtype=torch.float32)
        self.dt_bias = _param(self.h, dtype=torch.float32)
        self.o_norm = _param(cfg.gdp_out_dim, dtype=dtype)
        self.wo = _param(d, cfg.gdp_out_dim, dtype=dtype)
        self.w_in: Any = None                          # materialize_fused (a tensor, or ml5_mxfp8.MxCat under MXFP8)
        self.x3_in: Optional[_x3.X3In] = None          # materialize_packed (v100-1224: q | k | v | gate stay EXL3)
        self.cw_all: Optional[torch.Tensor] = None
        self.dtype_ = dtype
        # nemochonk-1220 (MXFP8): q | k | v | gate as ONE group (the fused input projection is one product) and wo, Basalt's own
        # rule (gdp_in, gdp_out); w_decay / w_beta stay in the model dtype (Basalt gdp_ab BF16)
        grp = ("wq", "wk", "wv", "wo_gate")
        if all(int(getattr(self, n).shape[0]) % 128 == 0 for n in grp) and d % 128 == 0:
            _mx_declare(self, "own", *grp, part="gdp")
        _mx_declare(self, "own", "wo", part="gdp")

    def new_state(self, device) -> Dict[str, torch.Tensor]:
        return {"S": torch.zeros(self.h, self.vd, self.kd, dtype=torch.float32, device=device)}

    def _conv_chain(self, raw: torch.Tensor, tail: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """The causal depthwise convolution + SiLU of ``raw`` [T, C] after ``tail``, written out in torch (kernel 4):
        y[t] = sum_j w[:, j] x[t - 3 + j]; float32 sum, rounded once -- no dependence on a backend's bfloat16 convolution.
        -> (mixed [T, C] in the model dtype, the new tail). The reference of :meth:`_conv_kernel`; what the CPU runs."""
        t_n = raw.shape[0]
        width = self.q_conv1d.shape[1]
        if tail is None:
            tail = raw.new_zeros(width - 1, raw.shape[1])
        seq = torch.cat((tail.to(raw.dtype), raw), dim=0)
        cw = torch.cat((self.q_conv1d, self.k_conv1d, self.v_conv1d), dim=0).float()
        seq32 = seq.float()
        conv = seq32[0:t_n] * cw[:, 0]
        for j in range(1, width):
            conv = conv + seq32[j:j + t_n] * cw[:, j]
        return F.silu(conv).to(raw.dtype), seq[-(width - 1):].clone()

    def _conv_kernel(self, raw: torch.Tensor, tail: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """The causal 4-tap convolution + SiLU of ONE sequence's raw q | k | v rows ``raw`` [T, C] after ``tail`` (the last
        ``width - 1`` raw rows before them, [width - 1, C], None = a fresh sequence) through the runtime's kernel
        (``causal_conv1d_fn``, the Triton path: rows read channel-last where they are, no copy) -> (mixed [T, C] in the model
        dtype, the new tail [width - 1, C]). The taps are handed over in FLOAT32: the kernel multiplies a row value by a tap in
        the wider of their two types and accumulates in float32, so a bfloat16 row times a float32 tap is the exact product and
        the result is the torch chain's "float32 sum, rounded once" (with bfloat16 taps each product would be rounded to
        bfloat16 first). The kernel's conv state is the runtime pool's layout [line, C, width - 1]; one line here."""
        from flliper.srt.layers.attention.mamba.causal_conv1d import causal_conv1d_fn

        t_n, c = raw.shape
        width = int(self.q_conv1d.shape[1])
        taps = self._conv_taps32(raw.device)
        line = raw.new_zeros(1, c, width - 1)
        if tail is not None:
            line[0].copy_(tail.to(raw.dtype).transpose(0, 1))
        qsl, cache_idx, init = conv_tables(t_n, tail is not None, raw.device)   # k37: once for the pass, no host copy
        out = causal_conv1d_fn(
            raw.transpose(0, 1), taps, None, query_start_loc=qsl, cache_indices=cache_idx, has_initial_state=init, conv_states=line,
            activation="silu", seq_lens_cpu=[int(t_n)])
        return out.transpose(0, 1), line[0].transpose(0, 1).contiguous()

    def by_parts(self, x: torch.Tensor, state: Dict[str, torch.Tensor], cuts: Sequence[Tuple[int, Any]], snap: Callable) -> torch.Tensor:
        """The pass of rows ``x`` with its state handed to ``snap(what, state)`` after the first ``cut`` rows of each (cut, what) of ``cuts`` (ascending):
        the sequence in one part more per distinct cut, which is the same recurrence. ``snap`` copies what it keeps: the state goes on from there."""
        outs, done, n = [], 0, int(x.shape[0])
        for cut, what in cuts:
            if cut > done:
                outs.append(self.forward(x[done:cut], state))
                done = cut
            snap(what, state)
        if done < n:
            outs.append(self.forward(x[done:n], state))
        return outs[0] if len(outs) == 1 else torch.cat(outs, 0)

    def forward(self, x: torch.Tensor, state: Optional[Dict[str, torch.Tensor]] = None, cuts: Sequence[Tuple[int, Any]] = (),
                snap: Optional[Callable] = None) -> torch.Tensor:
        """``cuts`` / ``snap``: :meth:`by_parts`'s snapshots, the pass computed once where the prompt kernels run it (:func:`gdp_cut_once_on`)."""
        t_n = x.shape[0]
        if state is None:
            state = {}
        if cuts and not (gdp_cut_once_on() and self.prompt_unfit(x.device) is None):
            return self.by_parts(x, state, cuts, snap)
        proj = self._in_proj(x)                    # v100 2a: one product for q | k | v | gate, one for decay | beta
        if proj is None:
            raw = self.packed_rows(x)
            packed = raw is not None
            if not packed:
                raw = torch.cat((F.linear(x, self.wq), F.linear(x, self.wk), F.linear(x, self.wv)), dim=-1)
            gate = F.linear(x, self.wo_gate)
            decay = F.linear(x, self.w_decay)
            beta_l = F.linear(x, self.w_beta)
            if packed:                                 # v100-1225: the prompt kernels take them as they are, a piece at a time
                y = self._prompt_prepped(raw, gate, decay, beta_l, state, cuts, snap)
                del raw
                return F.linear(y, self.wo)
        else:
            raw, gate, decay, beta_l = proj
        del proj
        if self.prep_fits(raw, gate):
            # v100 2c: conv prep + Basalt's gram / scan + gated norm on the adapted kernels, the bf16 rows and gate read in place
            y = self._prompt_prepped(raw, gate, decay, beta_l, state, cuts, snap)
            del raw
            return F.linear(y, self.wo)
        if cuts:                                   # another way through the mixer (the conv prep switched off, another conv width)
            del raw, gate, decay, beta_l
            return self.by_parts(x, state, cuts, snap)
        tail = state.get("conv")
        mixed, state["conv"] = (self._conv_kernel if _gdp_conv_kernel_ok(raw) else self._conv_chain)(raw, tail)
        del raw
        if mixed.is_cuda and self.prompt_unfit(mixed.device) is None:
            # v100 2b: Basalt's prompt kernels -- the rows widened to fp32 once (the bf16 rows freed before the scan), the output of a
            # token's last step only
            from flliper.jit_kernel import gdp_prompt_basalt as _gpb

            conv32, ab32 = _gpb.pack_rows(mixed, decay, beta_l, self.h, self.r)
            del mixed
            o, state["S"] = self._prompt_delta(conv32, ab32, state.get("S"))
            del conv32, ab32
        else:
            q, k, v = mixed.split([self.h * self.kd, self.h * self.r * self.kd, self.h * self.r * self.vd], dim=-1)
            q = q.reshape(t_n, self.h, self.kd)
            k = k.reshape(t_n, self.h, self.r, self.kd)
            v = v.reshape(t_n, self.h, self.r, self.vd)
            g = -torch.exp(self.A_log.float()) * F.softplus(decay.float() + self.dt_bias.float())
            if self.lower is not None:
                g = g.clamp_min(self.lower)
            beta = torch.sigmoid(beta_l.float()).reshape(t_n, self.h, self.r)        # float32: bf16 snaps beta > 0.998 to 1
            s0 = state.get("S")
            if s0 is None:
                s0 = torch.zeros(self.h, self.vd, self.kd, dtype=torch.float32, device=x.device)
            eq, ek, ev, eg, eb = gdp_expand(q, k, v, g, beta)
            o, s1 = delta_rule(eq, ek, ev, eg, eb, s0, self.kernel)
            state["S"] = s1
            o = o.unflatten(0, (t_n, self.r))[:, -1].reshape(t_n, self.h * self.vd)
        # gated group norm (mamba2 output gate): norm_per_head(o * silu(gate)) * weight
        y = (o.float() * F.silu(gate.float())).reshape(t_n, self.h, self.vd)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        y = (y.reshape(t_n, self.h * self.vd) * self.o_norm.float()).to(x.dtype)
        return F.linear(y, self.wo)


    def decode_step(self, x: torch.Tensor, s_buf: torch.Tensor, conv_buf: torch.Tensor, slots: torch.Tensor,
                    conv_cm: bool = False) -> torch.Tensor:
        """:meth:`forward` for ONE new token of each of B sequences (x [B, D], row b = sequence ``slots[b]``), the states in
        static buffers (``s_buf`` [slots, H, V, K] float32, ``conv_buf`` [slots, kernel - 1, C]): read by index, written back by
        index, no shape depends on a value -- what a CUDA graph can replay. The same arithmetic in the same order as the
        sequence form (the conv sum term by term in float32, the delta rule over the R expanded steps).
        ``conv_cm``: ``conv_buf`` is [slots, C, kernel - 1] -- a layer of the RUNTIME's state pool (``slots`` = its slot ids)."""
        if self._fused(x):
            return self._fused_step(x, s_buf, conv_buf, slots, 1, conv_cm=conv_cm)
        slots = slots.to(torch.int64)
        b_n = x.shape[0]
        raw = torch.cat((F.linear(x, self.wq), F.linear(x, self.wk), F.linear(x, self.wv)), dim=-1)
        gate = F.linear(x, self.wo_gate)
        decay = F.linear(x, self.w_decay)
        beta_l = F.linear(x, self.w_beta)
        width = self.q_conv1d.shape[1]
        tail = conv_buf.index_select(0, slots)
        if conv_cm:
            tail = tail.transpose(1, 2)
        seq = torch.cat((tail.to(raw.dtype), raw.unsqueeze(1)), dim=1)                                 # [B, width, C]
        cw = torch.cat((self.q_conv1d, self.k_conv1d, self.v_conv1d), dim=0).float()
        seq32 = seq.float()
        conv = seq32[:, 0] * cw[:, 0]
        for j in range(1, width):
            conv = conv + seq32[:, j] * cw[:, j]
        mixed = F.silu(conv).to(raw.dtype)
        conv_buf.index_copy_(0, slots, (seq[:, 1:].transpose(1, 2) if conv_cm else seq[:, 1:]).to(conv_buf.dtype))
        q, k, v = mixed.split([self.h * self.kd, self.h * self.r * self.kd, self.h * self.r * self.vd], dim=-1)
        q = q.reshape(b_n, self.h, self.kd)
        k = k.reshape(b_n, self.h, self.r, self.kd)
        v = v.reshape(b_n, self.h, self.r, self.vd)
        g = -torch.exp(self.A_log.float()) * F.softplus(decay.float() + self.dt_bias.float())
        if self.lower is not None:
            g = g.clamp_min(self.lower)
        beta = torch.sigmoid(beta_l.float()).reshape(b_n, self.h, self.r)
        eq = q.new_zeros(b_n, self.r, self.h, self.kd)
        eq[:, -1] = q
        eg = g.new_zeros(b_n, self.r, self.h)
        eg[:, 0] = g
        ek, ev, eb = k.transpose(1, 2), v.transpose(1, 2), beta.transpose(1, 2)                         # [B, R, H, *]
        s0 = s_buf.index_select(0, slots)
        if x.is_cuda and x.dtype == torch.bfloat16:
            from flliper.srt.layers.attention.fla.fused_recurrent import fused_recurrent_gated_delta_rule_fwd

            o, h = fused_recurrent_gated_delta_rule_fwd(
                eq.contiguous(), ek.contiguous(), ev.contiguous(), eg.float().contiguous(), eb.float().contiguous(),
                scale=self.kd ** -0.5, initial_state=s0, output_final_state=True, use_qk_l2norm_in_kernel=True)
            s1 = h.reshape(s0.shape).float()
        else:
            outs, finals = [], []
            for b in range(b_n):
                ob, sb = delta_rule_torch(eq[b], ek[b], ev[b], eg[b], eb[b], s0[b])
                outs.append(ob.to(v.dtype))
                finals.append(sb)
            o, s1 = torch.stack(outs), torch.stack(finals)
        s_buf.index_copy_(0, slots, s1.to(s_buf.dtype))
        o = o[:, -1].reshape(b_n, self.h * self.vd)
        y = (o.float() * F.silu(gate.float())).reshape(b_n, self.h, self.vd)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        y = (y.reshape(b_n, self.h * self.vd) * self.o_norm.float()).to(x.dtype)
        return F.linear(y, self.wo)


    def spec_shapes(self, w: int, fused: bool = False) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
        """Per slot: what :meth:`verify_step` keeps of a verify pass over ``w`` tokens (its inputs to the delta rule); the fused
        kernels keep the conv rows instead, as a PAIR (this pass / the pass before, ``kernels.ops.mamba.gdp_step``)."""
        c = self.wq.shape[0] + self.wk.shape[0] + self.wv.shape[0]
        dt = self.dtype_                                    # the model dtype (the projections may be MXFP8 codes)
        if fused:
            return {"fraw": ((2, w, c), dt), "fmixed": ((2, w, c), dt),
                    "fg": ((2, w, self.h), torch.float32), "fb": ((2, w, self.h * self.r), torch.float32)}
        t = w * self.r
        return {"raw": ((w, c), dt), "q": ((t, self.h, self.kd), dt), "k": ((t, self.h, self.kd), dt),
                "v": ((t, self.h, self.vd), dt), "g": ((t, self.h), torch.float32), "b": ((t, self.h), torch.float32)}

    def _delta(self, q, k, v, g, b, s0: torch.Tensor, want_state: bool):
        """The delta rule over [B, T, H, *] steps from ``s0`` [B, H, V, K] -> (o [B, T, H, V], final state or None)."""
        if q.is_cuda and q.dtype == torch.bfloat16:
            from flliper.srt.layers.attention.fla.fused_recurrent import fused_recurrent_gated_delta_rule_fwd

            o, h = fused_recurrent_gated_delta_rule_fwd(
                q.contiguous(), k.contiguous(), v.contiguous(), g.float().contiguous(), b.float().contiguous(),
                scale=self.kd ** -0.5, initial_state=s0, output_final_state=want_state, use_qk_l2norm_in_kernel=True)
            return o, (h.reshape(s0.shape).float() if want_state else None)
        outs, finals = [], []
        for i in range(q.shape[0]):
            ob, sb = delta_rule_torch(q[i], k[i], v[i], g[i], b[i], s0[i])
            outs.append(ob.to(v.dtype))
            finals.append(sb)
        return torch.stack(outs), (torch.stack(finals) if want_state else None)

    def verify_step(self, x: torch.Tensor, s_buf: torch.Tensor, conv_buf: torch.Tensor, spec: Dict[str, torch.Tensor],
                    slots: torch.Tensor, acc: torch.Tensor, w: int, par: Optional[torch.Tensor] = None) -> torch.Tensor:
        """W new tokens of each of B sequences, SPECULATIVE (x [B * W, D], rows (b, j); the target's verify pass of a draft
        chain): the outputs of all W tokens, while the committed state (``s_buf`` / ``conv_buf``) only takes the ``acc[b]``
        tokens the PREVIOUS pass of that slot got accepted (0..W; the caller reads it off the positions). A recurrent state
        cannot be rolled back, so nothing speculative is ever written into it: this pass's delta-rule inputs are kept
        (``spec``, per slot) and the next pass replays them from the committed state with the steps of the rejected tokens
        made the identity (g = 0: no decay, beta = 0: no write -- exact) -- the same kernel on the same inputs from the same
        state as the accepted prefix of this pass, so the committed state is what a token-by-token decode leaves. Two kernel
        launches a pass whatever W; no shape depends on a value. With the fused kernels (``spec`` holds the pair buffers,
        ``par`` [slots] says which half is the pass before; the CALLER flips it after the pass): one launch each of the conv,
        the delta and the output kernel."""
        if "fraw" in spec:
            return self._fused_step(x, s_buf, conv_buf, slots, w,
                                    spec=(spec["fraw"], spec["fmixed"], spec["fg"], spec["fb"], acc, par))
        b_n, r = slots.shape[0], self.r
        width = self.q_conv1d.shape[1]
        dev = x.device
        # 1. commit the accepted tokens of the slot's previous pass
        prev_raw = spec["raw"].index_select(0, slots)                                                 # [B, W, C]
        hist = torch.cat((conv_buf.index_select(0, slots).to(prev_raw.dtype), prev_raw), dim=1)       # [B, width - 1 + W, C]
        take = (acc[:, None] + torch.arange(width - 1, device=dev)[None, :])[:, :, None].expand(-1, -1, hist.shape[-1])
        conv_c = hist.gather(1, take)                                                                 # the last width - 1 committed rows
        conv_buf.index_copy_(0, slots, conv_c.to(conv_buf.dtype))
        keep = (torch.arange(w, device=dev)[None, :] < acc[:, None]).repeat_interleave(r, dim=1)[:, :, None].float()
        _, s_c = self._delta(spec["q"].index_select(0, slots), spec["k"].index_select(0, slots), spec["v"].index_select(0, slots),
                             spec["g"].index_select(0, slots) * keep, spec["b"].index_select(0, slots) * keep,
                             s_buf.index_select(0, slots), True)
        s_buf.index_copy_(0, slots, s_c.to(s_buf.dtype))
        # 2. the W new tokens from the committed state
        raw = torch.cat((F.linear(x, self.wq), F.linear(x, self.wk), F.linear(x, self.wv)), dim=-1)
        gate = F.linear(x, self.wo_gate)
        decay = F.linear(x, self.w_decay)
        beta_l = F.linear(x, self.w_beta)
        raw_b = raw.reshape(b_n, w, raw.shape[-1])
        seq32 = torch.cat((conv_c.to(raw.dtype), raw_b), dim=1).float()                              # [B, width - 1 + W, C]
        cw = torch.cat((self.q_conv1d, self.k_conv1d, self.v_conv1d), dim=0).float()
        conv = seq32[:, 0:w] * cw[:, 0]
        for j in range(1, width):
            conv = conv + seq32[:, j:j + w] * cw[:, j]
        mixed = F.silu(conv).to(raw.dtype)                                                            # [B, W, C]
        q, k, v = mixed.split([self.h * self.kd, self.h * self.r * self.kd, self.h * self.r * self.vd], dim=-1)
        q = q.reshape(b_n, w, self.h, self.kd)
        k = k.reshape(b_n, w, self.h, r, self.kd)
        v = v.reshape(b_n, w, self.h, r, self.vd)
        g = -torch.exp(self.A_log.float()) * F.softplus(decay.float() + self.dt_bias.float())
        if self.lower is not None:
            g = g.clamp_min(self.lower)
        g = g.reshape(b_n, w, self.h)
        beta = torch.sigmoid(beta_l.float()).reshape(b_n, w, self.h, r)
        eq = q.new_zeros(b_n, w, r, self.h, self.kd)
        eq[:, :, -1] = q
        eg = g.new_zeros(b_n, w, r, self.h)
        eg[:, :, 0] = g
        eq, eg = eq.reshape(b_n, w * r, self.h, self.kd), eg.reshape(b_n, w * r, self.h)
        ek = k.transpose(2, 3).reshape(b_n, w * r, self.h, self.kd)
        ev = v.transpose(2, 3).reshape(b_n, w * r, self.h, self.vd)
        eb = beta.transpose(2, 3).reshape(b_n, w * r, self.h)
        o, _ = self._delta(eq, ek, ev, eg, eb, s_c, False)
        for name, val in (("raw", raw_b), ("q", eq), ("k", ek), ("v", ev), ("g", eg), ("b", eb)):
            spec[name].index_copy_(0, slots, val.to(spec[name].dtype))
        o = o.reshape(b_n, w, r, self.h * self.vd)[:, :, -1].reshape(b_n * w, self.h * self.vd)
        y = (o.float() * F.silu(gate.float())).reshape(b_n * w, self.h, self.vd)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        y = (y.reshape(b_n * w, self.h * self.vd) * self.o_norm.float()).to(x.dtype)
        return F.linear(y, self.wo)


    # ---- the runtime's state pool (nemochonk-1219 s4; called by layers.attention.linear.gdp_backend.GDPAttnBackend) --------------
    def verify_pool(self, x: torch.Tensor, s_buf: torch.Tensor, conv_buf: torch.Tensor, slots: torch.Tensor,
                    inter_ssm: torch.Tensor, inter_conv: torch.Tensor, irows: torch.Tensor, w: int,
                    phys: Optional[torch.Tensor] = None, places: Optional[torch.Tensor] = None) -> torch.Tensor:
        """W speculative tokens of each of B sequences on a layer of the runtime's state pool (``s_buf`` [slots, H, V, K],
        ``conv_buf`` [slots, C, kernel - 1], ``slots`` [B] its slot ids): the outputs of all W tokens from the COMMITTED state,
        which is not written. What the runtime's commit needs is left in the pool's intermediate caches, row ``irows[b]``:
        ``inter_ssm`` [rows, D, H, V, K] the state after each token, ``inter_conv`` [rows, D, C, kernel - 1] the conv window
        after each token (``phys``: its shared buffer [rows, C, D + kernel - 2] where the pool keeps the windows overlapped).
        ``HybridLinearAttnBackend.update_mamba_state_after_mtp_verify`` then copies the accepted step into the slot -- the
        same contract as every hybrid model's verify pass. ``places`` int32 [W]: the state after token t goes to ``inter_ssm``'s place ``places[t]`` and its window to ``phys``' columns of it, a negative one to nowhere
        (speculative/formhp_wide_round: a prompt's rest, of which two states are asked for)."""
        if self._fused(x) and phys is not None:
            return self._fused_step(x, s_buf, conv_buf, slots, w, conv_cm=True, inter=(inter_ssm, phys, irows), places=places)
        slots, irows = slots.to(torch.int64), irows.to(torch.int64)
        b_n, r = slots.shape[0], self.r
        width = self.q_conv1d.shape[1]
        raw = torch.cat((F.linear(x, self.wq), F.linear(x, self.wk), F.linear(x, self.wv)), dim=-1)
        gate = F.linear(x, self.wo_gate)
        decay = F.linear(x, self.w_decay)
        beta_l = F.linear(x, self.w_beta)
        raw_b = raw.reshape(b_n, w, raw.shape[-1])
        tail = conv_buf.index_select(0, slots).transpose(1, 2).to(raw.dtype)                          # [B, width - 1, C]
        seq = torch.cat((tail, raw_b), dim=1)                                                         # [B, width - 1 + W, C]
        seq32 = seq.float()
        cw = torch.cat((self.q_conv1d, self.k_conv1d, self.v_conv1d), dim=0).float()
        conv = seq32[:, 0:w] * cw[:, 0]
        for j in range(1, width):
            conv = conv + seq32[:, j:j + w] * cw[:, j]
        mixed = F.silu(conv).to(raw.dtype)                                                            # [B, W, C]
        if places is not None:                             # (the window behind token t in the columns of its place)
            for t, at in enumerate(places.tolist()):
                if at >= 0:
                    phys[irows, :, at * (width - 1): (at + 1) * (width - 1)] = seq[:, t + 1: t + width].transpose(1, 2).to(phys.dtype)
        elif phys is not None:                             # the windows overlapped in one buffer: [c1, c2, raw_0 .. raw_{W-1}]
            phys[irows, :, : w + width - 2] = seq[:, 1: w + width - 1].transpose(1, 2).to(phys.dtype)
        else:
            for t in range(w):                             # the window after token t: rows t + 1 .. t + width - 1 of the sequence
                inter_conv[irows, t] = seq[:, t + 1: t + width].transpose(1, 2).to(inter_conv.dtype)
        q, k, v = mixed.split([self.h * self.kd, self.h * r * self.kd, self.h * r * self.vd], dim=-1)
        q = q.reshape(b_n, w, self.h, self.kd)
        k = k.reshape(b_n, w, self.h, r, self.kd).transpose(2, 3)                                    # [B, W, R, H, K]
        v = v.reshape(b_n, w, self.h, r, self.vd).transpose(2, 3)
        g = -torch.exp(self.A_log.float()) * F.softplus(decay.float() + self.dt_bias.float())
        if self.lower is not None:
            g = g.clamp_min(self.lower)
        g = g.reshape(b_n, w, self.h)
        beta = torch.sigmoid(beta_l.float()).reshape(b_n, w, self.h, r).transpose(2, 3)              # [B, W, R, H]
        eq = q.new_zeros(b_n, w, r, self.h, self.kd)
        eq[:, :, -1] = q
        eg = g.new_zeros(b_n, w, r, self.h)
        eg[:, :, 0] = g
        state = s_buf.index_select(0, slots)
        outs = []
        for t in range(w):                                 # token by token: the state after each one is a commit candidate
            o, state = self._delta(eq[:, t], k[:, t], v[:, t], eg[:, t], beta[:, t], state, True)
            at = t if places is None else int(places[t])
            if at >= 0:
                inter_ssm[irows, at] = state.to(inter_ssm.dtype)
            outs.append(o[:, -1])
        o = torch.stack(outs, dim=1).reshape(b_n * w, self.h * self.vd)
        y = (o.float() * F.silu(gate.float())).reshape(b_n * w, self.h, self.vd)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        y = (y.reshape(b_n * w, self.h * self.vd) * self.o_norm.float()).to(x.dtype)
        return F.linear(y, self.wo)

    def extend_pool(self, x: torch.Tensor, s_buf: torch.Tensor, conv_buf: torch.Tensor, slots: torch.Tensor,
                    bounds: List[int], fresh: List[bool], track: Optional[Dict[int, Tuple[int, torch.Tensor]]] = None
                    ) -> torch.Tensor:
        """A prefill pass on a layer of the runtime's state pool: sequence i owns rows [bounds[i], bounds[i + 1]) of ``x`` and
        slot ``slots[i]``; ``fresh[i]`` = it starts from the empty state (no prefix), else from the slot's. The sequence form
        (:meth:`forward`) runs per sequence, the slot takes its final state. ``track`` {i: (cut, dst)}: the state after the
        first ``cut`` tokens of sequence i's pass also goes into slot ``dst`` -- the prefix tree's snapshot (cut 0 = the
        incoming state). nemochonk-1220 (k29): {i: [(cut, dst), ...]} -- several snapshots of one pass (the step's own track + the TURN
        ANCHOR's second track). nemochonk-1222: the recurrence stops at each cut, the rest of the mixer runs once (:meth:`forward`; before, and
        where the prompt kernels do not run: one part more per distinct cut, :meth:`by_parts`)."""
        def put(slot: torch.Tensor, state: Dict[str, torch.Tensor]) -> None:
            c_dim = int(conv_buf.shape[1])
            s_val = state["S"] if "S" in state else torch.zeros(s_buf.shape[1:], dtype=s_buf.dtype, device=s_buf.device)
            c_val = (state["conv"].transpose(0, 1) if "conv" in state
                     else torch.zeros(c_dim, conv_buf.shape[2], dtype=conv_buf.dtype, device=conv_buf.device))
            s_buf.index_copy_(0, slot, s_val.unsqueeze(0).to(s_buf.dtype))
            conv_buf.index_copy_(0, slot, c_val.unsqueeze(0).to(conv_buf.dtype))

        outs = []
        for i, new in enumerate(fresh):
            a, b = int(bounds[i]), int(bounds[i + 1])
            if b <= a:
                continue
            slot = slots[i: i + 1].to(torch.int64)
            state: Dict[str, torch.Tensor] = {}
            if not new:
                state = {"S": s_buf.index_select(0, slot)[0].clone(), "conv": conv_buf.index_select(0, slot)[0].transpose(0, 1)}
            t = track.get(i) if track else None
            if t is None:
                outs.append(self.forward(x[a:b], state))
            else:
                cuts = sorted(((max(0, min(int(c), b - a)), d) for c, d in (t if isinstance(t, list) else [t])),
                              key=lambda cd: cd[0])
                outs.append(self.forward(x[a:b], state, cuts=cuts, snap=lambda dst, st: put(dst.reshape(1).to(torch.int64), st)))
            put(slot, state)
        return outs[0] if len(outs) == 1 else torch.cat(outs, 0)


class DSAIndexer(nn.Module):
    """score(t, n) = sum_h w[t, h] relu(q[t, h] . k[n]); the attention reads the top-k n <= t."""

    def __init__(self, cfg: MistralLarge5Config, dtype):
        super().__init__()
        d = cfg.hidden_size
        self.heads, self.dim, self.eps, self.topk = cfg.index_n_heads, cfg.index_head_dim, cfg.index_norm_eps, cfg.index_topk
        self.q_norm_weight = _param(d, dtype=dtype)
        self.q_norm_bias = _param(d, dtype=dtype)
        self.wq = _param(self.heads * self.dim, d, dtype=dtype)
        self.wk = _param(self.dim, d, dtype=dtype)
        self.k_norm_weight = _param(self.dim, dtype=dtype)
        self.k_norm_bias = _param(self.dim, dtype=dtype)
        self.weights_proj = _param(self.heads, d, dtype=dtype)
        self.weights_scale = self.dim ** -0.5 * self.heads ** -0.5
        self.dtype_ = dtype
        _mx_declare(self, "release", "wq")                  # wq_b (Basalt idx_q); wk / weights_proj stay (Basalt idx_kw BF16)

    def _ln(self, x, w, b):
        if x.dim() == 2 and _ln_k.ln_fits(x, w, b):
            # nemochonk-1221 (ln1): ONE kernel for torch's five (x / weight / bias to float32 -- weight and bias every call --, the norm, the
            # BF16 copy back): q_norm 12.0 us and k_norm 6.4 us a SDSA layer in a decode profile. The same float32 arithmetic up to the order
            # of the mean / variance sums
            return _ln_k.ln_bf16(x, w, b, self.eps)
        return F.layer_norm(x.float(), (x.shape[-1],), w.float(), b.float(), self.eps).to(x.dtype)

    def qkw(self, x: torch.Tensor):
        q = F.linear(self._ln(x, self.q_norm_weight, self.q_norm_bias), self.wq).reshape(-1, self.heads, self.dim)
        if x.dim() == 2 and _mmvf.mmvf_fits(x, self.wk, self.weights_proj):
            # nemochonk-1221 (mmvf, main (b)): wk and weights_proj in ONE launch (Basalt idx_kw), the head weights' scale in the
            # epilogue rounded as torch rounds F.linear(x, weights_proj) * weights_scale; k and w come out as two contiguous tensors
            kr, w = _mmvf.mmvf(x, self.wk, self.weights_proj, scale_b=self.weights_scale, split=True)
            return q, self._ln(kr, self.k_norm_weight, self.k_norm_bias), w
        k = self._ln(F.linear(x, self.wk), self.k_norm_weight, self.k_norm_bias)
        w = F.linear(x, self.weights_proj) * self.weights_scale
        return q, k, w

    def select(self, q, k_all, w, first_pos: int) -> Optional[torch.Tensor]:
        """indices [T, topk] (int64) of the keys each query reads, or None: every causal key (N <= topk)."""
        n = k_all.shape[0]
        if n <= self.topk:
            return None
        sc = torch.einsum("thn,th->tn", torch.relu(torch.einsum("thd,nd->thn", q.float(), k_all.float())), w.float())
        pos = first_pos + torch.arange(q.shape[0], device=q.device)
        sc = sc.masked_fill(torch.arange(n, device=q.device)[None, :] > pos[:, None], float("-inf"))
        return sc.topk(self.topk, dim=-1).indices


class SparseMQAMixer(nn.Module):
    """Sparse multi-query attention without positions. State per sequence: ``KV`` [N, 2 * head_dim] rows [K | V] and
    ``IK`` [N, index_head_dim] (the indexer's normed keys).

    kernel: "auto" (the Triton kernel on CUDA with bfloat16 and head_dim 256, torch otherwise) | "triton" | "torch"."""

    def __init__(self, cfg: MistralLarge5Config, dtype):
        super().__init__()
        d = cfg.hidden_size
        if cfg.num_key_value_heads != 1:
            raise ValueError("Mistral Large 5 sparse MQA: exactly one key/value head")
        self.heads, self.hd = cfg.num_attention_heads, cfg.head_dim
        self.wq = _param(self.heads * self.hd, d, dtype=dtype)
        self.wk = _param(self.hd, d, dtype=dtype)
        self.wv = _param(self.hd, d, dtype=dtype)
        self.wo = _param(d, self.heads * self.hd, dtype=dtype)
        self.dtype_ = dtype
        _mx_declare(self, "release", "wq", "wk", "wv", "wo")   # Basalt attn_qkv / attn_out (the release's qscale_weight)
        self.indexer = DSAIndexer(cfg, dtype)
        self.query_chunk = int(os.environ.get("FLLIPER_ML5_MQA_QUERY_CHUNK", "128"))
        self.kernel = "auto"

    def _attend_torch(self, q, kv, idx, pos) -> torch.Tensor:
        """q [t, H, hd]; idx [t, k] int64 or None (all rows); pos [t] absolute positions. float32 softmax."""
        n = kv.shape[0]
        if idx is None:
            rows = kv.float()[None]                                                    # [1, N, 2 hd]
            mask = torch.arange(n, device=q.device)[None, :] > pos[:, None]
        else:
            rows = kv.float()[idx]                                                     # [t, k, 2 hd]
            mask = idx > pos[:, None]
        kk, vv = rows[..., : self.hd], rows[..., self.hd:]
        att = torch.einsum("thd,tnd->thn", q.float(), kk.expand(q.shape[0], -1, -1)) * (self.hd ** -0.5)
        att = att.masked_fill(mask[:, None, :], float("-inf")).softmax(-1)
        return torch.einsum("thn,tnd->thd", att, vv.expand(q.shape[0], -1, -1)).to(q.dtype)

    def _attend_triton(self, q, kv, idx, pos) -> torch.Tensor:
        from flliper.srt.layers.attention.dsa.triton_sparse_mqa import triton_sparse_mqa_fwd

        n = kv.shape[0]
        if idx is None:
            # every causal row: row j of query t is key j, the first pos + 1 of them count
            indices = torch.arange(n, dtype=torch.int32, device=q.device)[None, :].expand(q.shape[0], -1).contiguous()
            length = (pos + 1).to(torch.int32)
        else:
            # the top-k of a query whose causal prefix is shorter than k holds non-causal keys: mark them -1 (the kernel
            # skips -1 without reading the row)
            indices = torch.where(idx > pos[:, None], torch.full_like(idx, -1), idx).to(torch.int32).contiguous()
            length = torch.full((q.shape[0],), idx.shape[1], dtype=torch.int32, device=q.device)
        out, _, _ = triton_sparse_mqa_fwd(q.contiguous(), kv.unsqueeze(1), indices.unsqueeze(1), self.hd ** -0.5, None, length)
        return out

    def forward(self, x: torch.Tensor, state: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        t_n = x.shape[0]
        if state is None:
            state = {}
        q = F.linear(x, self.wq).reshape(t_n, self.heads, self.hd)
        kv = torch.cat((F.linear(x, self.wk), F.linear(x, self.wv)), dim=-1)
        iq, ik, iw = self.indexer.qkw(x)
        first = 0
        if "KV" in state:
            first = state["KV"].shape[0]
            kv, ik = torch.cat((state["KV"], kv)), torch.cat((state["IK"], ik))
        state["KV"], state["IK"] = kv, ik
        kernel = self.kernel
        if kernel == "auto":
            kernel = "triton" if (x.is_cuda and x.dtype == torch.bfloat16 and self.hd == 256) else "torch"
        attend = self._attend_triton if kernel == "triton" else self._attend_torch
        out = torch.empty(t_n, self.heads, self.hd, dtype=x.dtype, device=x.device)
        for a in range(0, t_n, self.query_chunk):
            b = min(t_n, a + self.query_chunk)
            pos = first + torch.arange(a, b, device=x.device)
            idx = self.indexer.select(iq[a:b], ik, iw[a:b], first + a)
            out[a:b] = attend(q[a:b], kv, idx, pos)
        return F.linear(out.reshape(t_n, self.heads * self.hd), self.wo)


def _mqa_decode_step(self: "SparseMQAMixer", x: torch.Tensor, kv_buf: torch.Tensor, ik_buf: torch.Tensor, pos: torch.Tensor,
                     slots: torch.Tensor, ctx: int) -> torch.Tensor:
    """:meth:`SparseMQAMixer.forward` for ONE new token of each of B sequences with the rows in static buffers: ``kv_buf``
    [slots * ctx, 2 hd] and ``ik_buf`` [slots * ctx, index dim] (sequence s owns rows [s * ctx, (s + 1) * ctx)), ``pos`` [B]
    = each row's position in its sequence (decode: the rows written so far; several rows of ONE sequence in a call -- a
    verify pass, a draft extend -- are a chain: all rows are written first, each reads the rows up to its own position).
    The token's row is written, the indexer scores every row of the
    sequence's block (rows behind the position masked), the attention reads the top-k -- always the SAME shapes: where the
    sequence form reads "all causal rows" (fewer than top-k exist), the surplus picks are rows behind the position and are
    marked -1, which the kernel skips. The same rows are read; only their order in the softmax differs."""
    b_n = x.shape[0]
    q = F.linear(x, self.wq).reshape(b_n, self.heads, self.hd)
    kv_new = torch.cat((F.linear(x, self.wk), F.linear(x, self.wv)), dim=-1)
    iq, ik_new, iw = self.indexer.qkw(x)
    pos = pos.clamp(0, ctx - 1)
    base = slots * ctx
    row = base + pos
    kv_buf.index_copy_(0, row, kv_new.to(kv_buf.dtype))
    ik_buf.index_copy_(0, row, ik_new.to(ik_buf.dtype))
    ik_all = ik_buf.view(-1, ctx, ik_buf.shape[-1]).index_select(0, slots)                                # [B, ctx, dim]
    sc = torch.einsum("bhn,bh->bn", torch.relu(torch.einsum("bhd,bnd->bhn", iq.float(), ik_all.float())), iw.float())
    sc = sc.masked_fill(torch.arange(ctx, device=x.device)[None, :] > pos[:, None], float("-inf"))
    k_n = min(int(self.indexer.topk), int(ctx))
    idx = sc.topk(k_n, dim=-1).indices
    dead = idx > pos[:, None]
    kernel = self.kernel
    if kernel == "auto":
        kernel = "triton" if (x.is_cuda and x.dtype == torch.bfloat16 and self.hd == 256) else "torch"
    if kernel == "triton":
        from flliper.srt.layers.attention.dsa.triton_sparse_mqa import triton_sparse_mqa_fwd

        glob = torch.where(dead, torch.full_like(idx, -1), idx + base[:, None]).to(torch.int32).contiguous()
        length = torch.full((b_n,), k_n, dtype=torch.int32, device=x.device)
        out, _, _ = triton_sparse_mqa_fwd(q.contiguous(), kv_buf.unsqueeze(1), glob.unsqueeze(1), self.hd ** -0.5, None, length)
    else:
        rows = kv_buf.float()[torch.where(dead, torch.zeros_like(idx), idx) + base[:, None]]              # [B, k, 2 hd]
        kk, vv = rows[..., : self.hd], rows[..., self.hd:]
        att = torch.einsum("bhd,bnd->bhn", q.float(), kk) * (self.hd ** -0.5)
        att = att.masked_fill(dead[:, None, :], float("-inf")).softmax(-1)
        out = torch.einsum("bhn,bnd->bhd", att, vv).to(q.dtype)
    return F.linear(out.reshape(b_n, self.heads * self.hd), self.wo)


SparseMQAMixer.decode_step = _mqa_decode_step


#: the indexer's scores of the pool path as ONE kernel over the page table (``kernels.ops.attention.dsa_index_score``) instead of
#: the torch chain (gather the keys, float32 copy, two einsums): ``1`` (default) = the kernel + an exact top-k; ``fast`` = the
#: kernel + the radix top-k kernel (``kernels.ops.elementwise.fast_topk``: 2.6 x faster at 1M keys, but NOT exact at the rank-k
#: edge -- 1963 .. 1994 of 2048 rows the exact ones on random scores); ``0`` = the torch chain (the comparison; what the CPU runs).
#: Device 19.12. (karte/nc_pool.py, 4 rows x 4 heads, scattered slots): scores against the torch chain max |d| 7.6e-6 (values
#: up to 28); a call (scores + top-k, one layer, one request): 100k keys 0.24 ms torch / 0.08 ms fast, 1M keys 1.59 / 0.86 ms. The
#: chain's [rows, heads, keys] float32 intermediates (238 MiB at 128 rows x 58k keys, twice) made a pool-path prefill chunk measure
#: 1228 MiB at 2453 rows (boot 5): the kernel's only buffer is [rows, keys] float32.
INDEX_KERNEL = os.environ.get("FLLIPER_ML5_INDEX_KERNEL", "1").strip().lower()
#: nemochonk-1221 (d): the kernel path's exact top-k AND its post-processing as one kernel chain (kernels.ops.elementwise.sdsa_topk, Basalt's
#: radix select: the set of torch.topk over the causal keys, a tied k-th key to the lower position, the picks in position order) -- default
#: ON; 0 = index_topk + the dead test / where / page gather in torch. A boot selftest holds it against the exact reference.
SDSA_TOPK = os.environ.get("FLLIPER_ML5_SDSA_TOPK", "1").strip().lower() not in ("0", "false", "no", "off")
#: float32 bytes of scores one scoring call may hold (the rows of a call are cut to fit; 128 rows at 125k keys, 16 at 1M)
INDEX_SCORE_BYTES = 64 << 20
#: nemochonk-1222 (v100 d1): the
#: prefill indexer's persistent score buffer on the host card, {device index: {"buf": flat float32, "owner": the stream that used it last,
#: "ev": an event recorded behind its last use, "busy": a request is being scored into it right now}}. It is made in the boot's selftest block
#: (:func:`index_score_buffer_make`; the planner books it as dsa_index_score.INDEX_SCORE_ITEM at load). Every eager staged prefill step
#: writes its scores into it, ``buffer // (4 ctx)`` rows a step instead of 128, and its top-k straight into the request's picks.
#: One request at a time holds it (:func:`index_score_buffer_acquire` / :func:`index_score_buffer_release`). Another stream takes it over
#: behind the last user's event; it is never used by two at once. While it is held, a second caller keeps the 128-row steps, named once.
_INDEX_SCORE_BUF: Dict[int, Dict[str, Any]] = {}
_INDEX_SCORE_LOCK = threading.Lock()
_INDEX_SCORE_SAID: set = set()


def index_score_buffer_make(device, mib: int) -> torch.Tensor:
    """The persistent score buffer of ``device`` (made once: ``mib`` MiB of float32)."""
    dev = torch.device(device)
    key = int(dev.index or 0)
    ent = _INDEX_SCORE_BUF.get(key)
    if ent is None:
        ent = _INDEX_SCORE_BUF[key] = {"buf": torch.empty((int(mib) << 20) // 4, dtype=torch.float32, device=dev), "owner": None,
                                       "ev": None, "busy": False, "handoffs": 0}
    return ent["buf"]


def _say_index_buffer_once(key: str, msg: str, *args) -> None:
    if key not in _INDEX_SCORE_SAID:
        _INDEX_SCORE_SAID.add(key)
        logger.info(msg, *args)


def index_score_buffer_acquire(device) -> Optional[torch.Tensor]:
    """The persistent score buffer of ``device`` for the CURRENT stream, held until :func:`index_score_buffer_release`, or None. None comes
    back when no buffer was made on this card, the stream is capturing, or another caller holds the buffer right now; those steps allocate
    as before. A stream other than the last user's first waits for that user's event, so the buffer passes in stream order."""
    ent = _INDEX_SCORE_BUF.get(int(torch.device(device).index or 0))
    if ent is None:
        return None
    try:
        st = torch.cuda.current_stream(device)
        h = int(st.cuda_stream)
        if torch.cuda.is_current_stream_capturing():
            return None
    except Exception:  # noqa: BLE001 -- no stream to read: the steps as before
        return None
    with _INDEX_SCORE_LOCK:
        if ent["busy"]:
            _say_index_buffer_once(f"busy:{h}", "ML5-INDEX-STEP the persistent score buffer is held by another caller while stream %#x scores "
                                   "a prefill: this request's steps allocate their scores as before (128 rows)", h)
            return None
        if ent["owner"] is not None and ent["owner"] != h:
            if ent["ev"] is not None:
                st.wait_event(ent["ev"])            # behind everything the last user queued on the buffer
            ent["handoffs"] = int(ent["handoffs"]) + 1
            _say_index_buffer_once(f"handoff:{ent['owner']}:{h}", "ML5-INDEX-STEP the persistent score buffer passes from stream %#x to "
                                   "stream %#x behind the first one's last use (an event wait, no copy)", int(ent["owner"]), h)
        ent["owner"] = h
        ent["busy"] = True
    return ent["buf"]


def index_score_buffer_release(device) -> None:
    """Ends the hold of :func:`index_score_buffer_acquire`: an event is recorded behind the steps just queued, then the buffer is free."""
    ent = _INDEX_SCORE_BUF.get(int(torch.device(device).index or 0))
    if ent is None:
        return
    try:
        if ent["ev"] is None:
            ent["ev"] = torch.cuda.Event()
        ent["ev"].record(torch.cuda.current_stream(device))
    finally:
        with _INDEX_SCORE_LOCK:
            ent["busy"] = False


def index_score_buffer_drop(device) -> None:
    """Gives the persistent score buffer of ``device`` back (its boot check failed): every later acquire finds none, the prefill steps allocate their scores."""
    _INDEX_SCORE_BUF.pop(int(torch.device(device).index or 0), None)


def index_request_picks(sel: torch.Tensor, buf: torch.Tensor, r0: int, r1: int, ctx: int, width: int, pos: torch.Tensor,
                        tile: Optional[Tuple[torch.Tensor, torch.Tensor]], iq: torch.Tensor, iwf: torch.Tensor, ik_buf: torch.Tensor,
                        kpage: torch.Tensor, kkw: Dict[str, Any], topk: int, x: Optional[torch.Tensor] = None, clock: Any = None) -> None:
    """nemochonk-1222 (v100 d1): the top-``topk`` picks of one request's rows [r0, r1) of an eager staged prefill, written into ``sel``
    [r1 - r0, topk] int32 by position. The request is scored in steps of ``buf // (4 ctx)`` rows into the persistent score buffer ``buf``
    (dsa_index_score.index_steps): the FP8 tile when ``tile`` (the pass's (codes, weights) of :func:`q_fp8_rows`) is given, else the bf16
    queries ``iq`` / ``iwf``. Each step's SDSA top-k goes straight into its rows of ``sel``. The positions are clamped and converted ONCE a
    request. ``x`` / ``clock``: the qsa_card event pair a step (formhp_qsacard: begun before the scores, ended after the top-k), as the
    128-row steps have it.
    nemochonk-1223: above 8192 keys the top-k is flashinfer's radix kernel (kernels.ops.elementwise.topk_flashinfer): its row states go with ``buf``, which only one
    request holds at a time."""
    from flliper.kernels.ops.attention import dsa_index_score as _dsi_s
    from flliper.kernels.ops.elementwise import topk_flashinfer as _tfi
    from flliper.kernels.ops.elementwise.sdsa_topk import sdsa_topk_slots
    from flliper.srt import ml5_topk_shadow as _shadow

    p32_req = pos[r0:r1].to(torch.int64).clamp(0, ctx - 1).to(torch.int32)
    radix = _tfi.prefill_topk(buf.device, int(ctx), int(topk))
    lens_req = None if radix is None else p32_req + 1
    ev = [None]

    def score(a: int, e: int, out: torch.Tensor) -> torch.Tensor:
        ev[0] = _qsacard.begin(x, clock, ctx) if clock is not None else None
        if tile is not None:
            return _dsi_s.dsa_index_scores_tile(tile[0][r0 + a:r0 + e], tile[1][r0 + a:r0 + e], ik_buf, kpage, ctx, p32_req[a:e], out=out,
                                                **kkw)
        return _dsi_s.dsa_index_scores(iq[r0 + a:r0 + e].contiguous(), iwf[r0 + a:r0 + e], ik_buf, kpage, ctx, pos=p32_req[a:e],
                                       causal_only=bool(SDSA_TOPK) and ctx == width, out=out, **kkw)

    def topk_rows(sc: torch.Tensor, a: int, e: int, out_rows: torch.Tensor) -> torch.Tensor:
        got = (sdsa_topk_slots(sc, p32_req[a:e], None, int(topk), out=out_rows) if radix is None
               else radix(sc, lens_req[a:e], out_rows))
        _qsacard.end(ev[0])
        if radix is not None and _shadow.due():
            _shadow.look(sc, lens_req[a:e], out_rows, radix, width)
        return got

    _dsi_s.index_steps(score, topk_rows, int(r1) - int(r0), int(ctx), _dsi_s.step_rows(buf.numel(), ctx), buf, picks=sel)


#: the exact top-k of the kernel path in two stages from this many keys a selected key on (``index_topk``); 0 = one ``topk``
INDEX_TOPK_TILED_FROM = int(os.environ.get("FLLIPER_ML5_INDEX_TOPK_TILED_FROM", "64") or 0)


def index_topk(sc: torch.Tensor, k: int) -> torch.Tensor:
    """The positions of the ``k`` largest of ``sc`` [T, N] a row (``-inf`` = not a candidate; such picks come back at positions
    the caller's causal test drops) -- EXACT (the set ``topk`` returns, up to ties), in two stages when N is large against k:
    the maximum of every tile of ``tile`` positions, the k best tiles (every one of the k best keys lies in one of them: a tile
    whose maximum reaches the k-th best score holds one of the k best), then the k best of those k x tile keys. The two ``topk``
    see N / tile and k x tile numbers instead of N: tile = the power of two at sqrt(N / k) (16 at 1M keys and k 2048: 65536 +
    32768 numbers instead of 1048576). Why: a captured pass scores the page table's whole width, and ``topk`` over [rows, 1M]
    was the cost of the kernel path (device 19.12., 4 rows: 0.69 ms a layer and pass at 1M keys, 0.13 ms at 100k).
    Shapes only depend on N and k (a recording replays it)."""
    t, n = int(sc.shape[0]), int(sc.shape[1])
    k = min(int(k), n)
    if INDEX_TOPK_TILED_FROM <= 0 or n < INDEX_TOPK_TILED_FROM * k:
        return sc.topk(k, dim=-1).indices
    tile = 1 << max(1, int(math.log2(math.sqrt(n / k))))
    full = n // tile
    tm = sc[:, : full * tile].reshape(t, full, tile).amax(dim=-1)
    if full * tile < n:
        tm = torch.cat([tm, sc[:, full * tile:].amax(dim=-1, keepdim=True)], dim=1)
    tiles = tm.topk(k, dim=-1).indices                                                       # [T, k]
    cand = (tiles[:, :, None] * tile + torch.arange(tile, device=sc.device)).reshape(t, k * tile)
    over = cand >= n                                                                         # the last tile's surplus
    cand = cand.clamp_max(n - 1)
    cs = sc.gather(1, cand).masked_fill(over, float("-inf"))
    return cand.gather(1, cs.topk(k, dim=-1).indices)


def _rows_attend(self: "SparseMQAMixer", q: torch.Tensor, kp: torch.Tensor, vp: torch.Tensor, rows: torch.Tensor, kernel: str,
                 topk: int, kv8: Any = None) -> torch.Tensor:
    """The attention of query rows ``q`` [t, heads, hd] over the rows ``rows`` [t, k] (int32, -1 = not attended) of ``kp`` / ``vp``
    [cells, 1, hd]: the QSA rows kernel (``kernel == 'triton'``) or the torch form (what the CPU runs). ``kv8`` (nemochonk-1220 k36,
    a ``formhp_kvint8.Geometry``): ``kp`` / ``vp`` are the packed int8 rows [cells, 1, row_bytes] uint8 -- the QSA int8 rows kernel
    (Qwen's operation) reads them, the torch form dequantises the picked rows."""
    if kernel == "triton":
        from flliper.srt.layers.attention.qsa.sparse_attn import sparse_attn_rows_triton

        if int(rows.shape[1]) < topk:
            # nemochonk-1219 (p9): the rows kernel takes the row stride of ``rows`` as a constexpr (the QSA callers hand it
            # [queries, top-k] whatever the context holds) -- a context below the top-k handed it [t, ctx], so every new
            # length below 2048 built that kernel again inside the pass. -1 = not attended: the surplus columns are tiles
            # of masked keys that leave the running maximum, the sum and the accumulator as they are.
            rows = F.pad(rows, (0, topk - int(rows.shape[1])), value=-1)
        o, _ = sparse_attn_rows_triton(q.contiguous(), kp, vp, rows.contiguous(), self.hd ** -0.5, kv_int8=kv8)
        return o
    off = rows < 0                                                                              # not causal (or not placed)
    g = rows.clamp_min(0).to(torch.int64)
    if kv8 is not None:
        from flliper.srt import formhp_kvint8 as _ki

        t_n, k_n = int(g.shape[0]), int(g.shape[1])
        a8 = _ki.align_of(kv8)
        kk = _ki.dequantize_rows(kp[g].reshape(-1, kv8.row_bytes), kv8.kv_heads, kv8.head_dim, align=a8)[:, 0].reshape(t_n, k_n, -1)
        vv = _ki.dequantize_rows(vp[g].reshape(-1, kv8.row_bytes), kv8.kv_heads, kv8.head_dim, align=a8)[:, 0].reshape(t_n, k_n, -1)
    else:
        kk, vv = kp[g][:, :, 0].float(), vp[g][:, :, 0].float()                                # [t, k, hd]
    att = torch.einsum("thd,tnd->thn", q.float(), kk) * (self.hd ** -0.5)
    att = att.masked_fill(off[:, None, :], float("-inf")).softmax(-1)
    return torch.einsum("thn,tnd->thd", att, vv).to(q.dtype)


class PageRows:
    """v100 p3 (as Basalt's decode reads its page table): the runtime's page table READ IN
    PLACE -- ``table`` int32 [rows, width] (``req_to_token``, contiguous) and ``rows`` int64 [B] the requests' rows (``req_pool_indices``; in a
    captured pass the capture's static buffer, so a view of one entry keeps its address across replays). It stands where ``pool_attend``
    took the gathered [B, width] rows (one 32 MB index_select a layer at 8 seats and a 1M width): ``shape`` / ``dtype`` as that tensor;
    the score kernel and the SDSA top-k read ``table`` at ``rows[b]`` themselves; ``row(b, n)`` copies one request's first ``n`` slots for
    the paths that want a row (the eager prefill's staging, the torch path)."""

    __slots__ = ("table", "rows", "shape", "dtype")

    def __init__(self, table: torch.Tensor, rows: torch.Tensor) -> None:
        if table.dtype != torch.int32 or table.dim() != 2 or not table.is_contiguous():
            raise ValueError(f"PageRows: the page table must be a contiguous int32 [rows, width], got {table.dtype} {tuple(table.shape)}")
        if rows.dtype != torch.int64 or rows.dim() != 1:
            raise ValueError(f"PageRows: the row indices must be int64 [requests] (an int32 buffer read as int64 names a wrong row), got "
                             f"{rows.dtype} {tuple(rows.shape)}")
        self.table, self.rows = table, rows
        self.shape = (int(rows.shape[0]), int(table.shape[1]))
        self.dtype = table.dtype

    def batch32(self, bounds: Sequence[int]) -> torch.Tensor:
        """Int32 [bounds[-1]]: the table's row of every row of the pass (request b owns rows [bounds[b], bounds[b + 1]); nemochonk-1223, what CUB's page-table form reads). A tensor
        of THIS pass -- in a recording it is written at every replay from the capture's static row indices. A recorded pass gives every request the same number of rows: one launch."""
        bs, n = len(bounds) - 1, int(bounds[-1])
        out = torch.empty(n, dtype=torch.int32, device=self.rows.device)
        w = n // max(1, bs)
        if all(int(bounds[b]) == b * w for b in range(bs + 1)):
            out.view(bs, w).copy_(self.rows[:bs, None])
        else:
            for b in range(bs):
                out[int(bounds[b]): int(bounds[b + 1])].copy_(self.rows[b: b + 1].expand(int(bounds[b + 1]) - int(bounds[b])))
        return out

    def row(self, b: int, n: int) -> torch.Tensor:
        """Request ``b``'s first ``n`` slots, int32 [n] (a copy of one row, on the device; no host read of the row index)."""
        return self.table.index_select(0, self.rows[b : b + 1])[0, :n]


def _mqa_pool_attend(self: "SparseMQAMixer", x: torch.Tensor, pool: Any, loc: torch.Tensor, page: torch.Tensor,
                     bounds: List[int], pos: torch.Tensor, n_ctx: List[int], save: bool = True,
                     resolve: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
                     stage: Optional[Callable[..., Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Callable[[], None]]]] = None,
                     clock: Any = None) -> torch.Tensor:
    """:meth:`SparseMQAMixer.forward` on the RUNTIME's K/V pool (nemochonk-1219 s4; called by
    ``layers.attention.sparse_mqa_backend.SparseMqaAttnBackend``). ``x`` [N, D] the normed rows of the pass; ``loc`` [N] the K/V
    slots the runtime allocated for them; ``page`` [B, ctx] the requests' page-table rows (position -> slot, the runtime's
    ``req_to_token``); request b owns rows [bounds[b], bounds[b + 1]) of ``x``; ``pos`` [N] each row's position in its
    sequence; ``n_ctx[b]`` = positions of request b that are scored (the page width in a captured pass: no shape depends on a
    value; the sequence length in an eager prefill).

    The rows' K / V go into the pool's K and V buffers (``set_kv_buffer``) and their indexer keys into its token-exact index
    buffer, by slot; the indexer scores the request's keys BY POSITION (gathered through the page table, once a request),
    masks what lies behind a row's position, takes the top-k positions and translates them to slots; the attention reads those
    rows of the pool. Rows of one pass see each other (all are written first). K/V in host RAM (``formhp_kvstream``; the
    pool's K / V buffers are then its resident ring): ``resolve`` makes the selected slots resident and translates them into
    ring rows (the few rows of a decode / verify pass, capturable); ``stage`` gathers the selected slots of a prefill chunk
    from the host copy -- a prefill never runs its rows through the ring. ``clock`` = the pass's forward batch for the indexer's
    card clock (``formhp_qsacard``; None = not measured).

    nemochonk-1219 (k24): ``stage(b, sel, slots, n) -> (K, V, rows into them, release)`` runs ONCE per request and layer with the
    picks of the request's WHOLE chunk (``sel`` [rows, top-k] positions in its ``n`` cells, -1 = not attended; ``slots`` = its
    page-table row): Qwen's staged extend (``qwen_sparse_attn_backend._forward_streamed_prefix_extend``: one compact gather a
    sequence, layer and chunk into the prompt's persistent buffer). It was called per indexer step of 128 rows with
    ``torch.unique`` -- 32 gathers a 4096-row chunk and layer, each fetching the same cells again behind a host wait: device
    20.12. (ks1, boot 2de6dc385b) one 59032-token prefill took the cumulative staging from 1.73 to 61.71 GiB, 58k cold 4159-4349
    tok/s against 5796 without the stream. The indexer still runs by steps (its scores are cut to ``INDEX_SCORE_BYTES``)."""
    n = x.shape[0]
    q = F.linear(x, self.wq).reshape(n, self.heads, self.hd)
    iq, ik_new, iw = self.indexer.qkw(x)
    if save:
        pool.set_kv_buffer(self, loc, F.linear(x, self.wk).unsqueeze(1), F.linear(x, self.wv).unsqueeze(1))
        pool.set_index_k_buffer(self.layer_id, loc, ik_new)
    dense_mark("~qkv")                                      # FORMHP-DENSECLOCK-FINE: q / k / v and the index key projected and stored
    ik_buf = pool.get_index_k_buffer(self.layer_id)
    k_pool, v_pool = pool.get_key_buffer(self.layer_id), pool.get_value_buffer(self.layer_id)
    # nemochonk-1220 (k36): the pool's rows may be formhp_kvint8's packed int8 rows (272 B a row at 1 x 256) and its index keys 132-B e4m3
    # rows (``pool.index_fp8``; sparse_mqa_kv_pool) -- both default ON; the readers below take either form
    from flliper.srt import formhp_kvint8 as _ki

    kv8 = _ki.pool_geometry(pool)
    ik_fp8 = bool(getattr(pool, "index_fp8", False))
    kernel = self.kernel
    if kernel == "auto":
        kernel = "triton" if (x.is_cuda and x.dtype == torch.bfloat16
                              and (k_pool.dtype == torch.bfloat16 or (kv8 is not None and k_pool.dtype == torch.uint8))) else "torch"
    out = torch.empty(n, self.heads, self.hd, dtype=x.dtype, device=x.device)
    # v100 p3 (as Basalt's decode does): ``page`` may be the runtime's table read in place
    # (:class:`PageRows`: req_to_token + the requests' row indices on the device) -- the score kernel and the SDSA top-k read the request's
    # row of it, nothing gathers [requests, width] a layer (8 x 39 us a bs8 round, 32 MB each) and no int64 copy of a row is made where
    # nobody reads it (64 x 5.5 us a round: the kernel path with the SDSA top-k takes the slots from the top-k). The eager / torch paths
    # take a row of their own (``page_row``).
    prows = page if isinstance(page, PageRows) else None
    width = int(page.shape[1])
    topk = int(self.indexer.topk)

    def page_row(b: int, ctx: int) -> torch.Tensor:
        return prows.row(b, ctx) if prows is not None else page[b, :ctx]

    # v100 p3 (c): what the requests of the layer share, once a layer instead of once a request: the head weights in float32 (the score
    # kernel's dtype; bf16 -> float32 is exact) and -- a captured pass scores every request at the page table's width -- the clamped
    # positions in both widths (an eager pass clamps each request at its own length below)
    iwf = iw.float()
    same_ctx = all(int(c) == width for c in n_ctx[: len(bounds) - 1])
    pos64_all = pos.to(torch.int64).clamp(0, width - 1) if same_ctx else None
    pos32_all = pos64_all.to(torch.int32) if same_ctx else None
    # nemochonk-1223 (v100): a pass over the table's whole width takes its top-k from CUB (kernels.ops.elementwise.topk_flashinfer; None = the SDSA kernel): the rows' lengths and
    # their requests' rows of the page table, once a layer for all requests -- made in the pass, never kept from an earlier one: a recording has to write them at every replay
    cub = lens32_all = batch32_all = None
    if same_ctx and prows is not None and SDSA_TOPK and INDEX_KERNEL not in ("0", "fast") and x.is_cuda:
        from flliper.kernels.ops.elementwise import topk_flashinfer as _tfi

        cub = _tfi.decode_topk(x.device, width, topk)
        if cub is not None:
            lens32_all, batch32_all = pos32_all + 1, prows.batch32(bounds)
    # v100 (2): an eager prefill on the pool's FP8 index rows scores in Basalt's FP8 tile (dsa_index_score.dsa_index_scores_tile; the release
    # scores in FP8, params.json dsa.fp8_indexer): the queries' e4m3 codes and weights once a layer for every row of the pass
    tile = None
    if (INDEX_KERNEL not in ("0", "fast") and x.is_cuda and iq.dtype == torch.bfloat16 and ik_fp8 and ik_buf.dtype == torch.uint8
            and not same_ctx and page.dtype == torch.int32):
        from flliper.kernels.ops.attention import dsa_index_score as _dsi_t

        if _dsi_t.score_tile_on(x.device):
            tile = _dsi_t.q_fp8_rows(iq, iwf)
    for b in range(len(bounds) - 1):
        r0, r1 = int(bounds[b]), int(bounds[b + 1])
        if r1 <= r0:
            continue
        ctx = int(n_ctx[b])
        pt = None                                                                               # position -> slot, int64 (made where read)
        k_n = min(topk, ctx)
        by_kernel = (INDEX_KERNEL != "0" and x.is_cuda and iq.dtype == torch.bfloat16
                     and (ik_buf.dtype == torch.bfloat16 or (ik_fp8 and ik_buf.dtype == torch.uint8)) and page.dtype == torch.int32)
        fast = by_kernel and INDEX_KERNEL == "fast" and ctx >= topk and topk in (512, 2048)
        step = self.query_chunk
        if by_kernel:
            from flliper.kernels.ops.attention.dsa_index_score import dsa_index_scores

            if prows is None:
                kpage, kkw = page[b, :ctx].contiguous(), {}
            else:
                kpage, kkw = prows.table, {"prow": prows.rows, "pb": b}
            step = max(1, min(step, INDEX_SCORE_BYTES // (4 * ctx)))
        else:
            pt = page_row(b, ctx).to(torch.int64)
            if ik_fp8:                                                                         # k36: code x scale, float32
                from flliper.srt.mem_cache.sparse_mqa_kv_pool import dequant_index_rows

                keys = dequant_index_rows(ik_buf.index_select(0, pt), int(iq.shape[-1]))
            else:
                keys = ik_buf.index_select(0, pt).float()                                      # [ctx, dim] by position
            col = torch.arange(ctx, device=x.device)
        # k24: a streamed prefill keeps the picks of the request's whole chunk by POSITION and stages them once (below)
        sel = torch.full((r1 - r0, topk), -1, dtype=torch.int32, device=x.device) if stage is not None else None
        # nemochonk-1222 (v100 d1): an eager staged prefill on the kernel path with the SDSA top-k scores into the persistent buffer --
        # buffer // (4 ctx) rows a step instead of 128 (59k deep, 256 MiB: 1137 rows) -- and writes each step's top-k straight into the
        # request's picks (dsa_index_score.index_steps); the positions are converted once a request. No score or pick tensor a step.
        buf = (index_score_buffer_acquire(x.device) if (by_kernel and not fast and SDSA_TOPK and sel is not None and not same_ctx)
               else None)
        if buf is not None:
            try:
                index_request_picks(sel, buf, r0, r1, ctx, width, pos, tile, iq, iwf, ik_buf, kpage, kkw, topk, x=x, clock=clock)
            finally:
                index_score_buffer_release(x.device)
        for a in (range(r0, r1, step) if buf is None else ()):
            e = min(r1, a + step)
            if same_ctx:
                p, p32 = pos64_all[a:e], pos32_all[a:e]
            else:
                p = pos[a:e].to(torch.int64).clamp(0, ctx - 1)
                p32 = p.to(torch.int32)
            # nemochonk-1219 (p10): a CUDA-event pair around the index selection of this call (scores + top-k) -- the runtime's own instrument of the
            # QSA indexer (formhp_qsacard: "qsa_card:MS/N" on FORMHP-PREFILLCLOCK, FEATURE-EFFECT qsa-indexer-card by prefix band). N = the calls of
            # the round: the rows of a call are cut to INDEX_SCORE_BYTES of scores, so their number grows with the context. begin() skips a capture,
            # a CPU and every forward that is no extend; never a wait.
            _qc0 = _qsacard.begin(x, clock, ctx) if clock is not None else None
            picks = None
            if by_kernel:
                # one kernel scores the request's keys through the page table (no [rows, heads, keys] intermediate)
                if fast:
                    from flliper.kernels.ops.elementwise.fast_topk import fast_topk

                    sc = dsa_index_scores(iq[a:e].contiguous(), iwf[a:e], ik_buf, kpage, ctx, **kkw)
                    idx = fast_topk(sc, (p32 + 1).contiguous(), topk).to(torch.int64)          # -1 behind a row's causal length
                    dead = idx < 0
                    idx = idx.clamp_min(0)
                else:
                    # v100 mixer (1b): a captured pass scores the page table's WHOLE width (ctx == the width, 2M positions);
                    # its scores go only to the SDSA top-k, which reads positions 0 .. pos of a row -- the persistent launch walks each row up to
                    # its position (read from the device) and writes nothing behind it (the one-program-a-tile launch filled 2M x rows with -inf,
                    # 31 us a call). An eager prefill (ctx = the sequence) keeps the tile launch.
                    if tile is not None:                # v100 (2): Basalt's FP8 tile (an eager prefill: ctx < the width)
                        sc = _dsi_t.dsa_index_scores_tile(tile[0][a:e], tile[1][a:e], ik_buf, kpage, ctx, p32, **kkw)
                    else:
                        sc = dsa_index_scores(iq[a:e].contiguous(), iwf[a:e], ik_buf, kpage, ctx, pos=p32,
                                              causal_only=bool(SDSA_TOPK) and ctx == width, **kkw)
                    if SDSA_TOPK:
                        # nemochonk-1221 (d): ONE kernel chain for the top-k AND its post-processing (Basalt's radix select, a tied k-th key to
                        # the lower position, the picks in position order): the page-table slots -- or, for the staged prefill, the positions --
                        # with -1 behind a row's causal keys, [rows, topk] (kernels.ops.elementwise.sdsa_topk; FLLIPER_ML5_SDSA_TOPK=0 = below)
                        from flliper.kernels.ops.elementwise.sdsa_topk import sdsa_topk_slots

                        if cub is not None and sel is None:
                            picks = cub(sc, lens32_all[a:e], prows.table, batch32_all[a:e])
                        else:
                            picks = (sdsa_topk_slots(sc, p32, None, topk) if sel is not None
                                     else sdsa_topk_slots(sc, p32, kpage, topk, **kkw))
                    else:
                        idx = index_topk(sc, k_n)
                        dead = idx > p[:, None]
            else:
                sc = torch.einsum("thn,th->tn", torch.relu(torch.einsum("thd,nd->thn", iq[a:e].float(), keys)), iwf[a:e])
                sc = sc.masked_fill(col[None, :] > p[:, None], float("-inf"))
                idx = sc.topk(k_n, dim=-1).indices
                dead = idx > p[:, None]
            _qsacard.end(_qc0)
            if picks is not None:
                if sel is not None:
                    sel[a - r0 : e - r0] = picks
                    continue
                rows = picks
            elif sel is not None:
                sel[a - r0 : e - r0, : int(idx.shape[1])] = torch.where(dead, torch.full_like(idx, -1), idx).to(torch.int32)
                continue
            else:
                if pt is None:
                    pt = page_row(b, ctx).to(torch.int64)
                rows = torch.where(dead, torch.full_like(idx, -1), pt[idx]).to(torch.int32).contiguous()
            dense_mark("~indexer")
            if resolve is not None:
                rows = resolve(rows)
                dense_mark("~resolve")
            out[a:e] = _rows_attend(self, q[a:e], k_pool, v_pool, rows, kernel, topk, kv8)
            dense_mark("~attn")                             # (the rest of the segment is wo)
        if sel is not None:
            # k24: ONE staging of the chunk's picks (compact: only the named cells cross the uplink), then the attention of its rows on it
            kp, vp, rows, release = stage(b, sel, page_row(b, ctx), ctx)
            try:
                if kernel == "triton":
                    out[r0:r1] = _rows_attend(self, q[r0:r1], kp, vp, rows, kernel, topk, kv8)
                    _ar = getattr(stage, "arena", None)
                    if _ar is not None and _ar.served:
                        from flliper.srt import formhp_kvstream as _ks_a

                        if _ks_a.arena_selftest_due(ctx):
                            # nemochonk-1222 (v100): the boot self-test of the prompt arena -- the same attention on the classic staging, judged once
                            with _ks_a.arena_selftest_scope(r1 - r0, int(sel.shape[1]), ctx) as room:
                                if room:
                                    ckp, cvp, crows, crel = stage.classic(b, sel, page_row(b, ctx), ctx)
                                    try:
                                        ref = _rows_attend(self, q[r0:r1], ckp, cvp, crows, kernel, topk, kv8)
                                    finally:
                                        crel()
                                    if not _ks_a.arena_selftest_judge(out[r0:r1], ref, ctx, int(self.layer_id)):
                                        out[r0:r1] = ref
                else:                                                                           # the torch form: [t, k, hd] a step
                    for a in range(r0, r1, step):
                        e = min(r1, a + step)
                        out[a:e] = _rows_attend(self, q[a:e], kp, vp, rows[a - r0 : e - r0], kernel, topk, kv8)
            finally:
                release()
    return F.linear(out.reshape(n, self.heads * self.hd), self.wo)


SparseMQAMixer.pool_attend = _mqa_pool_attend


class _Ml5ExpertQuant:
    """``quant_config`` of the routed experts' FusedMoE: the checkpoint's MXFP4 (E2M1, group 32, E8M0 scales) as shipped, weight-only
    on the Marlin kernel with bf16 activations -- flliper's ``CompressedTensorsW4A16Mxfp4MoE`` (one w13 shard under ``is_gated=False``),
    the method Form B's tier modules are built from. params.json carries no quantization section an HF config class could parse."""

    def get_name(self) -> str:
        return "ml5-mxfp4-w4a16"

    def get_quant_method(self, layer, prefix):
        from flliper.srt.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsFusedMoEMethod
        from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a16_mxfp4_moe import (
            CompressedTensorsW4A16Mxfp4MoE,
        )

        layer.scheme = CompressedTensorsW4A16Mxfp4MoE()       # as CompressedTensorsConfig.get_quant_method does for a FusedMoE
        return CompressedTensorsFusedMoEMethod(self)


def tier_quant_config(cfg: Any) -> Any:
    """The ``quant_config`` Form B's tier modules are built with: what the checkpoint ships its routed experts as -- MXFP4 (:class:`_Ml5ExpertQuant`) or
    EXL3 rows (formhp-422b-1222: ``layers.quantization.exl3``; the bit rate of a layer comes from the shard headers, Form B's layer = the MoE ordinal)."""
    if getattr(cfg, "experts_format", "mxfp4") != "exl3":
        return _Ml5ExpertQuant()
    from flliper.srt.layers.quantization.exl3 import Exl3Config

    return Exl3Config(codebook="mul1")


def _formhp_va_scope(rows: int):
    """The headroom scope the FusedMoE construction reads (``formhp_va_head.scope``; 0 rows = a plain null scope)."""
    from flliper.srt import formhp_va_head as _fva

    return _fva.scope(int(rows))


def _formhp_lend_backend() -> str:
    from flliper.srt import formhp_lend_vmm as _flv

    return _flv.backend()


def _formhp_lend_vmm_views(config: Any, home: Any, rows: Dict[int, Tuple[int, int, Any]]):
    """nemochonk-1221 (k48 way B, Basalt's segmented expert arena -- formhp_lend_vmm): when the headroom runs on the VMM backend (no memory-saver
    hook), the host tier modules' four big MXFP4 fields of EVERY layer on one VMM reservation per field (``formhp_arena_vmm.alloc_layer_fields``), the
    boot rows backed, the headroom on the replacement page. The row shapes are the scheme's own (compressed_tensors_w4a16_mxfp4_moe.create_weights,
    one w13 shard: ``is_gated=False``); create_weights checks them against its own. -> {ordinal: {field: tensor}} or None."""
    from flliper.srt import formhp_lend_vmm as _flv

    if not any(int(h) > 0 for _n, h, _q in rows.values()) or _flv.backend() != "vmm":
        return None
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a16_mxfp4_moe import MXFP4_GROUP_SIZE as _G

    H_, I_ = int(config.moe_latent_size), int(config.moe_intermediate_size)
    layers = sorted(rows)
    if getattr(config, "experts_format", "mxfp4") == "exl3":
        # nemochonk-422b-1222: the six EXL3 row fields (their dtypes and shapes are the arena block's); one bit rate in every layer, else no VMM headroom
        from flliper.srt.expfmt.formats.exl3 import layer_bits
        from flliper.srt.expfmt.kernel_impl.exl3_arena import field_shapes

        bits = {tuple(layer_bits(o)) for o in layers}
        if len(bits) != 1:
            return None
        exl3 = {f: (tuple(s), d) for f, (s, d) in field_shapes(H_, I_, *next(iter(bits))).items()}
        return _flv.alloc_host_fields(home, layers, {o: int(rows[o][0]) for o in layers}, {o: int(rows[o][1]) for o in layers}, exl3)
    specs = {"w13": ((I_, H_ // 2), torch.uint8), "w2": ((H_, I_ // 2), torch.uint8),
             "s13": ((I_, H_ // _G), torch.uint8), "s2": ((H_, I_ // _G), torch.uint8)}
    layers = sorted(rows)
    return _flv.alloc_host_fields(home, layers, {o: int(rows[o][0]) for o in layers}, {o: int(rows[o][1]) for o in layers}, specs)


def formb_tier_rows(ordinal: int, n_routed: int, host: bool, config: Any = None):
    """nemochonk-1221 (k48 S1): (plan rows, headroom rows H, quant config) of the Form B tier module of MoE ordinal
    ``ordinal`` -- the plan's rows (``local_expert_count``, with the buffer row) and, on the HOST, the VA headroom the arena is born with
    (``formhp_va_head.rows_for``: the lend rows, FLLIPER_FORMHP_LEND_ROWS, default ON; 0 without the memory saver's span map, on a peer, or with
    FLLIPER_FORMHP_VA_HEADROOM=0) -- the same seam ``Qwen2MoeSparseMoeBlock`` uses (qwen2_moe.py: ``_moe_num_experts += _formhp_va_rows``)."""
    from flliper.srt import formhp_va_head as _fva
    from flliper.srt.formhp_construct import local_expert_count

    qcfg = tier_quant_config(config)
    n = int(local_expert_count(int(n_routed), layer_id=int(ordinal)))
    h = int(_fva.rows_for(int(ordinal), qcfg, prefix=f"model.layers.{int(ordinal)}.mlp.experts")) if host else 0
    return n, h, qcfg


_MARLIN_ROWS = 512     # rows a Marlin call: 512 x 10 x 4096 bf16 = 40 MiB a cache (a full 3080 has ~1.4 GiB left)


class _CopyAheadRouter:
    """nemochonk-1219 (e15): ONE MoE block as the copy-ahead estimator reads it (``formhp_copy_ahead.estimate_ids``: ``mlp.gate(rows)``
    -> a tensor whose plain top-k is the estimate, ``mlp.topk.topk_config``). ``rows``: the residual streams ``[T, S, d]`` a window
    handed along (this block's own shortcut read is taken of them, with its own read weights and norm -- the same call as the block's
    forward), or rows that already are a shortcut read ``[T, d]``. ``gate`` returns the routing KEYS (:meth:`LatentShortcutMoE.route_keys`:
    the score with the load-balancing bias in its space), so the plain top-k of the estimator reproduces this block's routing for
    those rows; the block's real routing and weights are untouched."""

    def __init__(self, moe: "LatentShortcutMoE"):
        self.moe = moe
        self.topk = types.SimpleNamespace(topk_config=types.SimpleNamespace(
            top_k=int(moe.top_k), num_fused_shared_experts=0, use_grouped_topk=False, correction_bias=None))

    def gate(self, rows: torch.Tensor) -> torch.Tensor:
        from flliper.srt.layers.moe.formhp_copy_ahead import EstimateRefused

        moe = self.moe
        if rows.dim() == 3:
            rows = _read_rms(rows, moe.shortcut_read_logit, moe.shortcut_norm, moe.eps, rows.dtype, moe, "_f_shortcut")
        if rows.dim() != 2 or int(rows.shape[-1]) != int(moe.gate.shape[-1]):
            raise EstimateRefused(f"route rows {tuple(rows.shape)} are not this block's router input (width {int(moe.gate.shape[-1])}): "
                                  "the window did not hand the model's route rows along")
        return moe.route_keys(rows)[0]


class LatentShortcutMoE(nn.Module):
    """router and routed experts read ``shortcut`` (normed read at the block start), the shared expert reads ``x`` (normed
    read after the mixer's write). update = up_proj(norm(sum_e w_e expert_e(down_proj(shortcut)))) + shared(x)."""

    def __init__(self, cfg: MistralLarge5Config, dtype):
        super().__init__()
        d, lat, hid, e = cfg.hidden_size, cfg.moe_latent_size, cfg.moe_intermediate_size, cfg.n_routed_experts
        self.cfg_clamp, self.top_k, self.scale = cfg.activation_clamp, cfg.num_experts_per_tok, cfg.routed_scaling_factor
        self.bias_space, self.eps, self.num_experts = cfg.router_bias_space, cfg.rms_norm_eps, e
        self.shortcut_read_logit = _param(cfg.num_residual_streams, dtype=torch.float32)
        self.shortcut_norm = _param(d, dtype=dtype)
        self.gate = _param(e, d, dtype=dtype)
        self.router_biases = _param(e, dtype=torch.float32) if cfg.use_load_balancing_bias else None
        self.down_proj = _param(lat, d, dtype=dtype)
        self.latent_norm = _param(lat, dtype=dtype)
        self.up_proj = _param(d, lat, dtype=dtype)
        self.shared_w1 = _param(hid * cfg.n_shared_experts, d, dtype=dtype)
        self.shared_w2 = _param(d, hid * cfg.n_shared_experts, dtype=dtype)
        self.dtype_ = dtype
        _mx_declare(self, "release", "shared_w1", "shared_w2")   # Basalt shexp_up / shexp_down; router and latent stay
        if cfg.experts_format not in ("mxfp4", "exl3"):
            raise ValueError(f"Mistral Large 5: experts_format={cfg.experts_format!r} (MXFP4-packed or EXL3)")
        if lat % 32 or hid % 32:
            raise ValueError("MXFP4 experts need widths divisible by 32")
        #: formhp-422b-1222: EXL3 routed experts live in the tiers' arenas (expfmt ``exl3``), never in this module; ``experts_x3`` = an arena block handed in
        #: from outside (a one-process run, a test) that the module's own routed sum computes from
        self.experts_x3: Any = None
        self.config_experts_format = str(cfg.experts_format)
        if cfg.experts_format == "mxfp4":
            self.experts_w1_packed = _param(e, hid, lat // 2, dtype=torch.uint8)
            self.experts_w1_scale = _param(e, hid, lat // 32, dtype=torch.uint8)
            self.experts_w2_packed = _param(e, lat, hid // 2, dtype=torch.uint8)
            self.experts_w2_scale = _param(e, lat, hid // 32, dtype=torch.uint8)
        self.last_route: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self.marlin: Optional[Dict[str, torch.Tensor]] = None      # the experts in the Marlin layout (prepare_marlin)

    def router_logits(self, shortcut: torch.Tensor) -> torch.Tensor:
        """The router's float32 logits [T, E]. nemochonk-1220 (v100 r1, main):
        on the card ONE bf16 GEMM with float32 accumulation and output (``torch.mm(out_dtype=float32)``) -- the products of two bf16
        values are exact in float32 as before, only the summation order is cuBLAS's bf16 kernel's instead of its float32 one's (the
        logits can move in the last bits; named) -- for the float32 copy of the input, the float32 copy of the 512 x 3072 WEIGHT every
        call and the float32 GEMM (0.46 ms a decode round, karte/v100/glue-1220). FLLIPER_ML5_ROUTE_FUSED=0 and the CPU: as before."""
        if ROUTE_FUSED and shortcut.is_cuda and shortcut.dtype == torch.bfloat16 and self.gate.dtype == torch.bfloat16:
            s2 = shortcut.reshape(-1, shortcut.shape[-1])
            # nemochonk-1221 (mmvf): up to ml5_mmvf.ROWS_MAX rows the mmvf kernel, float32 out -- one launch, no split-K reduce
            y = _mmvf.linear_small(s2, self.gate, out_dtype=torch.float32)
            if y is not None:
                return y
            return torch.mm(s2, self.gate.t(), out_dtype=torch.float32)
        return F.linear(shortcut.float(), self.gate.float())                    # router in float32

    def _keys(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = torch.sigmoid(logits)
        keys = scores
        if self.router_biases is not None:
            keys = (logits + self.router_biases) if self.bias_space == "logit" else (scores + self.router_biases)
        return keys, scores

    def route_keys(self, shortcut: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(keys, scores)``: the tensor whose top-k IS this block's routing (the score, with the load-balancing bias in its
        space) and the scores the weights are gathered from. ONE definition for :meth:`route` and for the cold stream's
        copy-ahead estimate of this block (:class:`_CopyAheadRouter`)."""
        return self._keys(self.router_logits(shortcut))

    def route(self, shortcut: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.router_logits(shortcut)
        if self.__dict__.get("probe") is not None:             # nemochonk-422b-1225 (FORMHP-MTP-PROBE): the MTP head's only
            logits = logits + self.probe.bar
        if ROUTE_FUSED and logits.is_cuda:
            # nemochonk-1220 (v100 r1): sigmoid, bias, top-k, gather, normalise and scale as ONE kernel (kernels.ops.moe.ml5_route:
            # torch.topk's choice, ties to the lower index; 8 kernels before)
            from flliper.kernels.ops.moe.ml5_route import route_topk

            return route_topk(logits, self.router_biases, self.bias_space == "logit", int(self.top_k), float(self.scale))
        keys, scores = self._keys(logits)
        ids = keys.topk(self.top_k, dim=-1).indices
        w = scores.gather(1, ids)
        return ids, w / w.sum(-1, keepdim=True) * self.scale

    def expert_weights(self, e: int, dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        return (mxfp4_decode(self.experts_w1_packed[e], self.experts_w1_scale[e], dtype),
                mxfp4_decode(self.experts_w2_packed[e], self.experts_w2_scale[e], dtype))

    def routed(self, latent: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """sum_e w_e W2_e act(W1_e latent), float32 [T, latent] -- the reference path: experts decoded on the fly.
        The experts may live on another device than the trunk (:func:`place_experts`): the latent rows (768 values a
        token) go there, the weighted sum comes back."""
        home = latent.device
        if self.experts_x3 is not None:                        # formhp-422b-1222: an EXL3 arena block (expfmt ``exl3``)
            from flliper.srt.expfmt.kernel_impl.exl3_arena import masked_moe as _x3_moe

            slot = self.__dict__.get("x3_slot")                # nemochonk-422b-1225: an MTP head that holds a part of its experts (-1 = not here: adds nothing)
            return _x3_moe(latent, self.experts_x3, ids if slot is None else slot[ids.long()], w, out_fp32=True)
        if self.config_experts_format == "exl3":
            raise RuntimeError("Mistral Large 5: the routed experts are EXL3 and no arena was handed in (Form B's tiers compute them)")
        dev = self.experts_w1_packed.device
        if dev != home:
            latent, ids, w = latent.to(dev), ids.to(dev), w.to(dev)
        acc = torch.zeros(latent.shape[0], latent.shape[1], dtype=torch.float32, device=dev)
        for e in torch.unique(ids).tolist():
            rows, cols = (ids == e).nonzero(as_tuple=True)
            w1, w2 = self.expert_weights(e, latent.dtype)
            y = F.linear(clamped_relu2(F.linear(latent[rows], w1), self.cfg_clamp, True), w2)
            acc.index_add_(0, rows, y.float() * w[rows, cols, None])
        return acc.to(home)

    def attach_fused(self, layer_id: int, top_k: int, latent: int, inter: int) -> None:
        """The routed experts as flliper's :class:`FusedMoE` (non-gated, ``clamped_relu2``, MXFP4 through the Marlin runner): the module
        kind Form B builds its tiers from. Built on the meta device (its parameters are replaced by the loaded tensors in
        :meth:`prepare_fused`) and kept OUT of the module tree: the checkpoint plan names this block's own expert parameters."""
        from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        with torch.device("meta"):
            fused = FusedMoE(num_experts=self.num_experts, hidden_size=latent, intermediate_size=inter, layer_id=layer_id, top_k=top_k,
                             params_dtype=self.gate.dtype, reduce_results=False, quant_config=_Ml5ExpertQuant(),
                             prefix=f"blocks.{layer_id}.moe.experts", activation="clamped_relu2", inplace=False,
                             gemm1_clamp_limit=float(self.cfg_clamp), is_gated=False)
        object.__setattr__(self, "fused", fused)
        self.fused_ready = False

    def prepare_fused(self, staging: Optional[torch.device] = None) -> None:
        """Hand the loaded checkpoint tensors to the FusedMoE and let its quant method repack them (``staging`` as in
        :meth:`prepare_marlin`: the repack holds the block twice)."""
        from flliper.srt.layers.quantization.marlin_utils import marlin_make_workspace

        f = self.fused
        dev = self.experts_w1_packed.device
        work = staging if staging is not None else dev
        fields = (("w13_weight_packed", "experts_w1_packed"), ("w2_weight_packed", "experts_w2_packed"),
                  ("w13_weight_scale", "experts_w1_scale"), ("w2_weight_scale", "experts_w2_scale"))
        for dst, src in fields:
            packed = getattr(self, src)
            setattr(f, dst, nn.Parameter(packed.data.to(work), requires_grad=False))
            setattr(self, src, nn.Parameter(torch.empty(0, dtype=torch.uint8, device=dev), requires_grad=False))
            del packed
        with torch.cuda.device(work):
            f.quant_method.process_weights_after_loading(f)
        with torch.cuda.device(dev):
            for dst, _src in fields:
                setattr(f, dst, nn.Parameter(getattr(f, dst).data.to(dev), requires_grad=False))
            f.workspace = marlin_make_workspace(dev, 4)
        self.fused_ready = True

    def routed_fused(self, latent: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """:meth:`routed` through the FusedMoE module (dispatcher, Marlin runner, combine)."""
        from flliper.srt.layers.moe.topk import StandardTopKOutput

        f = self.fused
        home, dev = latent.device, f.w13_weight_packed.device
        if dev != home:
            latent, ids, w = latent.to(dev), ids.to(dev), w.to(dev)
        ids32, w32 = ids.to(torch.int32), w.float()
        outs = []
        with torch.cuda.device(dev):
            for a in range(0, latent.shape[0], _MARLIN_ROWS):
                b = a + _MARLIN_ROWS
                outs.append(f(latent[a:b].contiguous(), StandardTopKOutput(w32[a:b].contiguous(), ids32[a:b].contiguous(), w32[a:b])))
        return (outs[0] if len(outs) == 1 else torch.cat(outs, 0)).float().to(home)

    def routed_formb(self, latent: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, beside: Any = None) -> torch.Tensor:
        """:meth:`routed` as ONE Form B window (formhp_worker_forward.formhp_host_routed): the host classifies the ids
        by tier, its own tier and the peers compute their partial sums, the window returns their sum. ``formb_ordinal`` = this
        block's MoE ordinal (Form B's layer); the runtime's cursor checks that every pass walks the ordinals in order.
        e15: the residual streams the block set for this call (``route_rows_scope`` in :meth:`MistralLarge5Block.forward`) go to the
        window as its ROUTE ROWS -- what the NEXT MoE block's router is estimated on (the window's copy-ahead,
        :class:`_CopyAheadRouter`); a reference, nothing is computed from it here.
        ``beside`` (nemochonk-1223): the block's mixer part, run beside this window (:meth:`forward_forked`)."""
        from flliper.srt.formhp_worker_forward import formhp_host_routed, window_route_rows

        return formhp_host_routed(self.formb_ordinal, latent.contiguous(), ids, w, route_rows=window_route_rows(), beside=beside).float()

    def prepare_marlin(self, staging: Optional[torch.device] = None) -> None:
        """Repack the MXFP4 experts into the Marlin layout (the same 4 bits a weight, W4A16: flliper's kernel for sm_86 and
        sm_120) and drop the checkpoint layout. Found, not built: ``prepare_moe_mxfp4_layer_for_marlin`` with one w13 shard
        (non-gated) and ``fused_marlin_moe`` with ``clamped_relu2``. The repack holds the block twice -- ``staging`` names a
        device with room for it (the experts go there, are repacked there, the result comes back; a full 3080 has none)."""
        from flliper.srt.layers.quantization.marlin_utils import marlin_make_workspace
        from flliper.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_mxfp4_layer_for_marlin

        dev = self.experts_w1_packed.device
        work = staging if staging is not None else dev
        shell = nn.Module()
        shell.orig_dtype = self.gate.dtype
        names = (("w13_weight", "experts_w1_packed"), ("w2_weight", "experts_w2_packed"),
                 ("w13_weight_scale", "experts_w1_scale"), ("w2_weight_scale", "experts_w2_scale"))
        for dst, src in names:
            packed = getattr(self, src)
            setattr(shell, dst, nn.Parameter(packed.data.to(work), requires_grad=False))
            setattr(self, src, nn.Parameter(torch.empty(0, dtype=torch.uint8, device=dev), requires_grad=False))
            del packed
        with torch.cuda.device(work):                        # the JIT repack kernel is built for the CURRENT device's arch
            prepare_moe_mxfp4_layer_for_marlin(shell, num_w13_shards=1)
        with torch.cuda.device(dev):
            self.marlin = {"w1": shell.w13_weight.data.to(dev), "w2": shell.w2_weight.data.to(dev),
                           "s1": shell.w13_weight_scale.data.to(dev), "s2": shell.w2_weight_scale.data.to(dev),
                           "ws": marlin_make_workspace(dev, 4)}
        del shell

    def prepare_marlin_from_cpu(self, dev: torch.device, chunk: int = 32) -> None:
        """:meth:`prepare_marlin` for experts whose checkpoint layout lives on the CPU: ``chunk`` experts at a time go to ``dev``,
        are repacked there and written into the block's Marlin tensors (the repack is per expert). The card never holds the
        block twice. nemochonk-1221 (k43):
        the chunks' working set -- the ``.to(dev)`` copies, the repack's temporaries and outputs, the shell's own
        workspace -- runs in the load's TRANSIENT pool (``pdflip_memory_saver.transient_load_scope``: deleted on the way out, a nested
        ``back_into_tag_pool`` stays transient); only the block's Marlin tensors and its workspace are born back in the tag pool
        (``back_into_tag_pool(force=True)``). Before k43 the last chunk's working set stayed as dead blocks in the weights tag pool for the
        whole run: K3⁵ 21.12. the MTP load added 11 segments and +0.15 GiB inactive to tag=weights (PDFLIP-TAG-POOL after-load
        0.14 -> 0.29 GiB) -- booked since k40 as the measured TAGPOOL post, i.e. expert-layers the 5090 did not get."""
        from flliper.srt.layers.quantization.marlin_utils import marlin_make_workspace
        from flliper.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_mxfp4_layer_for_marlin

        try:
            from flliper.srt.managers.pdflip_memory_saver import back_into_tag_pool, transient_load_scope
        except Exception:  # noqa: BLE001 -- no pdflip memory saver in this build: the ordinary allocator, as before
            def transient_load_scope(reason: str):  # noqa: ARG001
                return contextlib.nullcontext(False)

            def back_into_tag_pool(force: bool = False):  # noqa: ARG001
                return contextlib.nullcontext(False)

        names = (("w13_weight", "experts_w1_packed", "w1"), ("w2_weight", "experts_w2_packed", "w2"),
                 ("w13_weight_scale", "experts_w1_scale", "s1"), ("w2_weight_scale", "experts_w2_scale", "s2"))
        out: Dict[str, torch.Tensor] = {}
        with torch.cuda.device(dev), transient_load_scope("ml5-mtp-marlin"):
            for a in range(0, self.num_experts, chunk):
                shell = nn.Module()
                shell.orig_dtype = self.gate.dtype
                for dst, src, _ in names:
                    setattr(shell, dst, nn.Parameter(getattr(self, src).data[a:a + chunk].to(dev), requires_grad=False))
                prepare_moe_mxfp4_layer_for_marlin(shell, num_w13_shards=1)
                for dst, _, key in names:
                    part = getattr(shell, dst).data
                    if key not in out:
                        with back_into_tag_pool(force=True):   # the survivor: born in the tag pool, paused / resumed with it
                            out[key] = torch.empty((self.num_experts,) + tuple(part.shape[1:]), dtype=part.dtype, device=dev)
                    out[key][a:a + part.shape[0]].copy_(part)
                del shell, part
            with back_into_tag_pool(force=True):
                out["ws"] = marlin_make_workspace(dev, 4)
        for _, src, _ in names:
            setattr(self, src, nn.Parameter(torch.empty(0, dtype=torch.uint8), requires_grad=False))
        self.marlin = out

    def routed_marlin(self, latent: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """:meth:`routed` on the Marlin kernel: both GEMMs on the packed 4-bit weights, the activation between them, the
        weighted sum over the token's experts in the activation dtype (the reference path sums in float32)."""
        from flliper.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe

        m = self.marlin
        home, dev = latent.device, m["w1"].device
        if dev != home:
            latent, ids, w = latent.to(dev), ids.to(dev), w.to(dev)
        outs = []
        with torch.cuda.device(dev):                         # arch-keyed JIT module + the launch context of this card
            for a in range(0, latent.shape[0], _MARLIN_ROWS):  # the kernel's caches are rows x top_k x 4096 values each
                b = a + _MARLIN_ROWS
                outs.append(fused_marlin_moe(
                    latent[a:b].contiguous(), m["w1"], m["w2"], m["s1"], m["s2"], w[a:b], w[a:b].float().contiguous(),
                    ids[a:b].to(torch.int32).contiguous(), global_num_experts=self.num_experts, workspace=m["ws"],
                    num_bits=4, activation="clamped_relu2", is_gated=False, clamp_limit=float(self.cfg_clamp)))
        return (outs[0] if len(outs) == 1 else torch.cat(outs, 0)).float().to(home)

    def forward(self, shortcut: torch.Tensor, x: torch.Tensor, split: bool = False) -> Any:
        """The update ``routed + shared`` in float32. With ``split`` (nemochonk-1222 c) on the card: the pair (routed, shared) unsummed;
        the block's stream step adds them in its write (Basalt's update2) instead of add_f32. ``shortcut`` in a list of one: handed over (:func:`pass_lowpeak_on`)."""
        return self.joined(self.widened(self.expert_sum(shortcut), x.dtype), self.shared_expert(x), split)

    def expert_sum(self, shortcut: torch.Tensor) -> torch.Tensor:
        """The router and the routed experts' weighted sum, float32 [T, latent]: the half of :meth:`forward` that reads the shortcut alone (in a list of one: handed over)."""
        hand, checked = isinstance(shortcut, list), isinstance(shortcut, _Checked)
        shortcut = _taken(shortcut)
        ids, w = self.route(shortcut)
        dense_mark("route")
        self.last_route = (ids, w)
        if self.__dict__.get("probe") is not None:             # nemochonk-422b-1225 (FORMHP-MTP-PROBE): the MTP head's only
            self.probe.routed(ids)
            w = self.probe.weigh(ids, w)
        if self.__dict__.get("x3_cache") is not None:          # nemochonk-422b-1225 (FORMHP-MTP-CACHE)
            self.x3_cache.routed(ids)
        tap = MTP_TAP_ON and getattr(self, "tap", False)       # d1i: the MTP head's MoE only (models' blocks do not set it)
        if tap:
            _tap("3 routed experts (ids)", ids)
            _tap("4 routed weights", w)
        routed = (self.routed_formb if getattr(self, "formb_ordinal", None) is not None
                  else self.routed_fused if getattr(self, "fused_ready", False)
                  else self.routed_marlin if self.marlin is not None else self.routed)
        latent = _lin16(shortcut, self.down_proj)                       # nemochonk-1221 (mmvf): the decode rows through mmvf
        if checked:
            _overwrite((shortcut,))
        if hand:
            shortcut = None                                # (router and experts have read it; the experts work on ``latent``)
        dense_mark("~latent_down")
        acc = routed(latent, ids, w)
        if tap:
            _tap("5 experts sum", acc)
        return acc

    def widened(self, acc: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        """The experts' sum normed and projected up to the model width."""
        out = _lin16(_rms(acc, self.latent_norm, self.eps, dt), self.up_proj)          # nemochonk-1221 (mmvf)
        dense_mark("~latent_up")
        return out

    def shared_expert(self, x: torch.Tensor) -> torch.Tensor:
        out = _relu2_linear(F.linear(x, self.shared_w1), self.shared_w2, self.cfg_clamp, False)
        dense_mark("~shared_ffn")
        return out

    def forward_forked(self, shortcut: torch.Tensor, beside: Any) -> torch.Tensor:
        """nemochonk-1223 (formhp_window_fork): :meth:`forward`'s routed half as it stands there, with ``beside`` -- the block's mixer, the read behind it and the shared
        expert -- run beside the Form B window. The router and the experts read ``shortcut``, taken before the mixer: neither half reads the other's result."""
        ids, w = self.route(shortcut)
        dense_mark("route")
        self.last_route = (ids, w)
        return self.widened(self.routed_formb(_lin16(shortcut, self.down_proj), ids, w, beside=beside), shortcut.dtype)

    @staticmethod
    def joined(routed: torch.Tensor, shared: torch.Tensor, split: bool) -> Any:
        """The update of :meth:`forward` from its two halves."""
        if ROUTE_FUSED and routed.is_cuda and routed.shape == shared.shape and routed.is_contiguous() and shared.is_contiguous():
            if split:
                return routed, shared                      # nemochonk-1222 (v100 c): the stream step adds them (update2)
            from flliper.kernels.ops.elementwise.add_f32 import add_f32

            return add_f32(routed, shared)                 # nemochonk-1220 (v100 r3): one kernel for the two float copies + the add
        return routed.float() + shared.float()


class _MixerPart:
    """nemochonk-1223 (formhp_window_fork): what a MoE block runs beside its window -- the mixer, its write with the shared expert's read, the shared expert. Called once by the
    window, on its side stream; ``out`` = (the streams after the mixer's write, the shared expert's update). It holds its inputs until the block is done with it: a block of the
    main stream must not be handed out again while the side stream still reads it. Returns nothing: the window has nothing to add from it (``beside``)."""

    beside = True
    __slots__ = ("block", "streams", "x", "mix", "out", "fb")

    def __init__(self, block: "MistralLarge5Block", streams: torch.Tensor, x: torch.Tensor, mix: Callable[[], torch.Tensor], fb: Any = None):
        self.block, self.streams, self.x, self.mix, self.out, self.fb = block, streams, x, mix, None, fb

    def __call__(self) -> None:
        if self.out is not None:
            raise RuntimeError("the block's mixer part ran twice")
        b = self.block
        with _dense_paused():                             # FORMHP-DENSECLOCK's chain is one stream's: no stamp of the side stream
            streams, x = b.mixer_conn.write_read_norm(self.streams, b.projected(self.mix(), "mixer", self.fb), b.ffn_conn, b.ffn_norm, b.eps, self.streams.dtype)
            self.out = (streams, b.moe.shared_expert(x))


class MistralLarge5Block(nn.Module):
    def __init__(self, cfg: MistralLarge5Config, spec: BlockSpec, dtype):
        super().__init__()
        self.spec = spec
        self.eps = cfg.rms_norm_eps
        self.mixer_conn = WideConnection(cfg)
        self.input_norm = _param(cfg.hidden_size, dtype=dtype)
        self.mixer = GDPMixer(cfg, dtype) if spec.mixer == MIXER_GDP else SparseMQAMixer(cfg, dtype)
        if spec.ffn != FFN_NONE:
            self.ffn_conn = WideConnection(cfg)
            self.ffn_norm = _param(cfg.hidden_size, dtype=dtype)
        if spec.ffn == FFN_DENSE:
            self.mlp = DenseFFN(cfg.hidden_size, cfg.intermediate_size, cfg.activation_clamp, dtype)
        elif spec.ffn == FFN_MOE:
            self.moe = LatentShortcutMoE(cfg, dtype)

    def start_reads(self, streams: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """(x, shortcut or None): the block's reads at its start -- the mixer's input, for a MoE block also the shortcut."""
        dt = streams.dtype
        if self.spec.ffn == FFN_MOE:
            # v100 p3 (d): the mixer's read and the MoE shortcut's read of the same streams in one kernel (the same bits)
            return _read_rms2(streams, (self.mixer_conn.read_logit, self.input_norm, self.mixer_conn, "_f_read"),
                              (self.moe.shortcut_read_logit, self.moe.shortcut_norm, self.moe, "_f_shortcut"), self.eps, dt)
        return self.mixer_conn.read_norm(streams, self.input_norm, self.eps, dt), None

    def forward(self, streams: torch.Tensor, state: Optional[Dict[str, torch.Tensor]] = None, *, slot_state: Any = None,
                slots: Optional[torch.Tensor] = None, block: int = -1, verify: Any = None, backend: Any = None,
                forward_batch: Any = None, nxt: Optional["MistralLarge5Block"] = None,
                pre: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None) -> Any:
        """streams [T, S, D] of ONE sequence (the tokens after ``state``'s), -> streams after the block. With ``slot_state``
        (:class:`SlotState`): row b is ONE new token of sequence ``slots[b]`` (the batched decode step; ``block`` = this
        block's index in the state); with ``verify`` = (acc [B], W, slots per row, position per row) the rows are W
        speculative tokens of each sequence (:meth:`GDPMixer.verify_step`). With ``backend`` (the runtime's attention
        backend: a hybrid of the GDP state backend and the sparse-MQA backend) the rows are the pass of ``forward_batch`` --
        any mode, any number of requests -- and the sequence state lives in the runtime's pools."""
        hand, checked = isinstance(streams, list), isinstance(streams, _Checked)      # v100-1225 (:func:`pass_lowpeak_on`): the rows are this block's alone, and gone as soon as it has read them
        streams = _taken(streams)
        dt = streams.dtype
        # FORMHP-DENSECLOCK (nemochonk-422b-1223: this model had no marks, its 17 ms of dense a round were one number): no-ops unless the verify capture is armed
        dense_mark("in", getattr(self.mixer, "layer_id", None), f"{self.spec.mixer}_{self.spec.ffn}")
        if pre is not None:
            x, shortcut = pre                              # nemochonk-1222 (v100 c): read by the previous block's stream step
            if hand:
                pre.clear()
        else:
            x, shortcut = self.start_reads(streams)
        if backend is not None:
            if forward_batch.forward_mode.is_idle():
                mixed = torch.zeros_like(x)                # an empty tick of the scheduler: nothing is read or written
            elif _pfgraph.active():
                # a prefill chunk captured / replayed as a breakable graph (formhp_pfgraph): the mixer reads live state (pools,
                # page table, the batch's lengths) -- the same backend call as below, as an eager break on the live rows
                mixed = _pfgraph.mixer_break(self.mixer, x, self.spec.mixer == MIXER_GDP)
            elif self._forks(int(x.shape[0])):
                # nemochonk-1223 (formhp_window_fork): a recorded decode window -- the experts run beside the mixer (Basalt session_forward.cpp:359-387)
                part = _MixerPart(self, streams, x, lambda: self._pool_mix(x, backend, forward_batch), forward_batch)
                routed = self.moe.forward_forked(shortcut, part)
                streams, shared = part.out
                return self._moe_end(streams, self.moe.joined(routed, shared, nxt is not None), nxt, dt, forward_batch)
            else:
                mixed = self._pool_mix(x, backend, forward_batch)
        elif slot_state is None:
            mixed = self.mixer(x, state)
        elif verify is not None:
            acc, w, slots_t, pos_t = verify
            if self.spec.mixer == MIXER_GDP:
                mixed = self.mixer.verify_step(x, slot_state.S[block], slot_state.conv[block], slot_state.spec[block], slots, acc, w,
                                               par=slot_state.par)
            else:
                mixed = self.mixer.decode_step(x, slot_state.KV[block], slot_state.IK[block], pos_t, slots_t, slot_state.ctx)
        elif self.spec.mixer == MIXER_GDP:
            mixed = self.mixer.decode_step(x, slot_state.S[block], slot_state.conv[block], slots)
        else:
            mixed = self.mixer.decode_step(x, slot_state.KV[block], slot_state.IK[block], slot_state.lens.index_select(0, slots),
                                           slots, slot_state.ctx)
        mixed = self.projected(mixed, "mixer", forward_batch)
        dense_mark("block")
        if self.spec.ffn == FFN_NONE:
            out = (self.mixer_conn.step(streams, mixed, None, nxt, nxt.eps, dt) if nxt is not None     # nemochonk-1222 (v100 c)
                   else self.mixer_conn.write(streams, mixed))
            dense_mark("hc_comb")
            if checked:
                _overwrite((streams, x, mixed))
            return out
        # v100 p3 (d): the mixer's write and the FFN's read of the streams it wrote in one kernel (the same bits)
        was = (streams, x, mixed) if checked else ()
        streams, x = self.mixer_conn.write_read_norm(streams, mixed, self.ffn_conn, self.ffn_norm, self.eps, dt)
        dense_mark("hc_mlp")
        split = nxt is not None
        if checked:
            _overwrite(was)
            was = ()
        if hand:
            mixed = None
        if self.spec.ffn == FFN_DENSE:
            upd = self.mlp(x)
        elif getattr(self.moe, "formb_ordinal", None) is None:
            upd = self.moe(shortcut, x, split=split)
        else:
            # e15: on the Form B host the streams as they stand at this block's MoE (after its mixer's write) are the ROUTE ROWS of
            # its window (formhp_worker_forward.route_rows_scope; ``routed_formb`` hands them on). The MoE's own call is unchanged.
            from flliper.srt.formhp_worker_forward import route_rows_scope

            if hand:
                shortcut = (_Checked if checked else list)([shortcut])
            with route_rows_scope(streams):
                upd = self.moe(shortcut, x, split=split)
        if checked:
            _overwrite((x,))
        if hand:
            x = None
        return self._moe_end(streams, upd, nxt, dt, forward_batch)

    def projected(self, upd: Any, site: str, forward_batch: Any) -> Any:
        """FORMHP-PROJECTION: the request's strength on a sublayer's update (``mixer`` / ``ffn``), before it is written into the streams. A pair is
        an unsummed update: the projection of the sum is the sum of the projections."""
        rt = _projection.runtime()
        if rt is None or (self.spec.idx, site) not in rt.layers:
            return upd
        if isinstance(upd, tuple):
            return tuple(u if u is None else rt.apply(u, self.spec.idx, forward_batch, site) for u in upd)
        return rt.apply(upd, self.spec.idx, forward_batch, site)

    def _moe_end(self, streams: torch.Tensor, upd: Any, nxt: Optional["MistralLarge5Block"], dt: torch.dtype, forward_batch: Any = None) -> Any:
        upd = self.projected(upd, "ffn", forward_batch)
        if nxt is not None:
            # nemochonk-1222 (v100 c): Basalt's stream step -- this block's write (routed + shared as update + update2) and the next
            # block's read(s) in ONE kernel; returns (streams, the next block's reads) for its ``pre``
            u, u2 = upd if isinstance(upd, tuple) else (upd, None)
            out = self.ffn_conn.step(streams, u, u2, nxt, nxt.eps, dt)
        else:
            out = self.ffn_conn.write(streams, upd)
        dense_mark("hc_comb")
        return out

    def _pool_mix(self, x: torch.Tensor, backend: Any, forward_batch: Any) -> torch.Tensor:
        """The block's mixer on the runtime's pools (a backend call, no module forward: FORMHP-PFDENSE names it here)."""
        tok = _pfd_begin()
        if self.spec.mixer == MIXER_GDP:
            mixed = backend.forward(layer=self.mixer, forward_batch=forward_batch, mixed_qkv=x)
        else:
            mixed = backend.forward(q=x, k=None, v=None, layer=self.mixer, forward_batch=forward_batch)
        _pfd_end(tok, "layer.mixer_gdp" if self.spec.mixer == MIXER_GDP else "layer.mixer_attn")
        return mixed

    def _forks(self, rows: int) -> bool:
        """nemochonk-1223: a MoE block of the Form B host whose window is a recorded decode window (formhp_window_fork)."""
        if self.spec.ffn != FFN_MOE or getattr(self.moe, "formb_ordinal", None) is None:
            return False
        from flliper.srt.formhp_worker_forward import host_window_forks

        return host_window_forks(rows)


def _formb_extend_pass(forward_batch) -> bool:
    """An EXTEND pass of the Form B host outside a prefill graph and a capture: the passes :func:`_formb_pass_scope` scopes and the
    prefill wavefront (:meth:`MistralLarge5TextModel._formb_wavefront`) may cut."""
    try:
        from flliper.srt.formhp_worker_forward import formhp_active
        from flliper.srt.model_executor.forward_batch_info import ForwardMode
        from flliper.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

        return bool(forward_batch.forward_mode == ForwardMode.EXTEND and not _pfgraph.active() and not get_is_capture_mode()
                    and formhp_active())
    except ImportError:                                   # the runner stack is not importable (a bare unit context)
        return False


def _pfo_last_reason() -> str:
    """The last named wavefront fallback reason (formhp_pf_overlap), for the FORMHP-LAYERPF FALLBACK line (models/qwen4_exp.py's)."""
    try:
        from flliper.srt import formhp_pf_overlap as _pfo

        r = _pfo.last_reason()
        if r:
            return str(r)
        c = _pfo.fallback_counts()
        return max(c, key=c.get) if c else "?"
    except Exception:  # noqa: BLE001
        return "?"


def _note_layerpf_pass(rows: int, wave: Optional[torch.Tensor]) -> None:
    """formhp-layerpf2-1031 (models/qwen4_exp.py's block after the wavefront, unchanged): a sequential extend pass is K = 1 for the window's
    price; a pass the planner priced for K ranges that ran with fewer is named (FORMHP-LAYERPF FALLBACK)."""
    try:
        from flliper.srt import formhp_layerpf as _lpf

        if wave is None:
            _lpf.note_pass(int(rows), 1, int(rows))
            if _lpf.forced_k_for(int(rows)):
                _lpf.fallback(f"wavefront refused ({_pfo_last_reason()})")
        elif _lpf.forced_k_for(int(rows)) and _lpf.last_pass()["k"] < _lpf.forced_k_for(int(rows)):
            _lpf.fallback(f"{_lpf.last_pass()['k']} ranges of the {_lpf.forced_k_for(int(rows))} the window was priced for")
        _lpf.clear_force()
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _pfpool_child():
    """formhp-pfpool-1029: a wavefront range's allocations go to its pool of the pass in flight (models/qwen4_exp._pfo_pool_child)."""
    from flliper.srt import formhp_pfpool as _pfpool

    return _pfpool.child_scope()


@contextlib.contextmanager
def _formb_pass_scope(forward_batch, rows: int):
    """Around the block loop of ONE pass on the runtime's pools: an EXTEND pass of the Form B host enters the scopes the runtime
    hangs on a prefill pass -- the seams of ``Qwen4ExpModel.forward`` (models/qwen4_exp.py, "formhp-pfpool-1029"):
    ``formhp_pfpool.pass_scope`` (a large pass runs in its own memory pool, released whole after it; the pass's CHUNK-FIT hold
    leaves the ledger at its end; the pool's growth is the MEASURED price a row the next chunk fit takes -- without it the fit
    keeps its start price: device 19.12., 0 x 'FORMHP-PFPOOL PASS id=', 'pool terms: ratio 2027' = 0.90 MiB a row at a
    measured 0.22) and ``formhp_kvstream.stage_pass_scope`` (the pass's persistent K/V staging ends with it). Decode, verify, a
    captured prefill body, a capture, no Form B: nothing is entered."""
    if not _formb_extend_pass(forward_batch):
        yield False
        return
    from flliper.srt import formhp_kvstream as _kvs
    from flliper.srt import formhp_pfpool as _pfpool
    from flliper.srt.layers.moe.expert_offload import eager_pool_sync_scope

    with _pfpool.pass_scope(int(rows), True) as pooled, _kvs.stage_pass_scope(True), eager_pool_sync_scope():
        yield pooled


class MistralLarge5TextModel(nn.Module):
    """embed -> 40 blocks on the wide residual -> readout + norm -> float32 logits. One sequence per call; ``state`` (a list
    of one dict per block, see :meth:`new_state`) carries GDP states and K/V rows from call to call (prefill, then decode)."""

    def __init__(self, cfg: MistralLarge5Config, dtype: torch.dtype = torch.bfloat16, first_block: int = 0,
                 last_block: Optional[int] = None, with_embed: bool = True, with_head: bool = True):
        super().__init__()
        self.config = cfg
        self.dtype_ = dtype
        specs = cfg.blocks
        last_block = len(specs) - 1 if last_block is None else last_block
        self.block_ids = list(range(first_block, last_block + 1))
        self.blocks = nn.ModuleDict({str(i): MistralLarge5Block(cfg, specs[i], dtype) for i in self.block_ids})
        for i in self.block_ids:
            self.blocks[str(i)].mixer.layer_id = i          # the block's layer in the runtime's pools (the backends read it)
        self.embed_tokens = _param(cfg.vocab_size, cfg.hidden_size, dtype=dtype) if with_embed else None
        if with_head:
            self.readout_logit = _param(cfg.num_residual_streams, dtype=torch.float32)
            self.norm = _param(cfg.hidden_size, dtype=dtype)
            self.lm_head = _param(cfg.vocab_size, cfg.hidden_size, dtype=dtype)
            _mx_declare(self, "own", "lm_head", part="head")  # Basalt "output": MXFP8, the smallest power-of-two scale per 32
        if getattr(cfg, "exl3_dense_bits", None):             # formhp-422b-1222: an EXL3 checkpoint's dense projections stay packed
            _x3.declare(self, cfg.exl3_dense_bits)
        self.with_head = with_head

    def formhp_copy_ahead_layers(self, layer_ids: Sequence[int]) -> Dict[int, Any]:
        """The cold stream's COPY-AHEAD (layers/moe/formhp_copy_ahead.py, ``LAYERS_ATTR``): ``{MoE ordinal: block}`` -- each
        ``block.mlp`` is what the estimator reads of the block whose experts it estimates (:class:`_CopyAheadRouter`: ``.gate(rows)``
        -> the routing keys, ``.topk.topk_config``). These blocks keep their router inside the MoE module and read their OWN normed
        read of the residual streams, so the estimate needs the streams of the pass: the windows hand them along
        (``formhp_host_routed(route_rows=)``). Device 19.12.: without this adapter every window said "FORMHP-COPYAHEAD GATE closed
        reason=no_router ... registered=28" and no copy-ahead pair was ever allocated."""
        moes = [blk.moe for blk in (self.blocks[str(b)] for b in self.block_ids) if blk.spec.ffn == FFN_MOE]   # MoE ordinal = block order
        return {o: types.SimpleNamespace(mlp=_CopyAheadRouter(m)) for o, m in enumerate(moes) if o < len(layer_ids)}

    def new_state(self) -> List[Dict[str, torch.Tensor]]:
        return [dict() for _ in self.config.blocks]

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens[input_ids][:, None, :].repeat(1, self.config.num_residual_streams, 1)

    def embed_rows(self, rows: torch.Tensor) -> torch.Tensor:
        """The residual streams' start from embedding rows [T, D] that were looked up (and composed) outside."""
        return rows[:, None, :].repeat(1, self.config.num_residual_streams, 1)

    def run_blocks(self, streams: torch.Tensor, state: Optional[List[Dict[str, torch.Tensor]]] = None,
                   on_block: Optional[Callable[[int, torch.Tensor], None]] = None) -> torch.Tensor:
        for i in self.block_ids:
            streams = self.blocks[str(i)](streams, None if state is None else state[i])
            if on_block is not None:
                on_block(i, streams)
        return streams

    def final_hidden(self, streams: torch.Tensor) -> torch.Tensor:
        return _read_rms(streams, self.readout_logit, self.norm, self.config.rms_norm_eps, streams.dtype, self, "_f_readout")

    def pool_body(self, input_ids: torch.Tensor, positions: torch.Tensor, forward_batch, input_embeds=None) -> torch.Tensor:
        """The pass of ``forward_batch`` through every block with the sequence state in the runtime's pools -> the hidden states
        before the head [T, D]. Any mode, any number of requests. The signature is the runtime's contract of a layer model
        (``forward(input_ids, positions, forward_batch, input_embeds)``): the serving entry binds it as this module's
        ``forward``, and that is the body a prefill graph captures and replays (the head and the logits processor stay the
        eager tail)."""
        from flliper.srt.model_executor.forward_context import get_attn_backend

        backend = get_attn_backend()
        with _formb_pass_scope(forward_batch, int(input_ids.shape[0])):
            # ``input_embeds``: a pass that carries images (nemochonk-1219, f2) -- the token rows [T, D] with the images' rows
            # at their positions, or a callable that composes them HERE (the serving entry hands one: the rows are then
            # allocated inside the pass's scopes, with the pass's other memory); None = the body looks its tokens up itself
            # (every text pass)
            if callable(input_embeds):
                input_embeds = input_embeds()
            streams = self.embed(input_ids) if input_embeds is None else self.embed_rows(input_embeds)
            # v100 wavefront port (formhp-pfovl-1026): a Form B prefill chunk runs as token
            # ranges in a wavefront over the blocks -- the 3080s compute one range's experts while the 5090 runs another range's
            # mixers; None = the sequential loop (the reason named by formhp_pf_overlap)
            T = int(streams.shape[0])
            lean = T > 0 and pass_lowpeak_on() and _formb_extend_pass(forward_batch)       # v100-1225: a prompt pass alone; the recorded rounds of a decode keep their memory as it was laid out
            if lean:
                input_embeds = None                        # (an image's rows, composed here: they are in the streams now)
            if T > 0 and _formb_extend_pass(forward_batch):
                # the streams go over in a holder: a wavefront that runs takes them out (the ranges' views are the only references,
                # the embedding's rows are freed once every range passed its first block -- as the sequential loop frees them)
                held = [streams]
                del streams
                hidden = self._formb_wavefront(held, forward_batch)
                _note_layerpf_pass(T, hidden)
                if hidden is not None:
                    try:  # (397) a pass ran as a wavefront: the standing refusal of formhp_pf_overlap ends here
                        from flliper.srt import formhp_pf_overlap as _pfo_ok

                        _pfo_ok.note_wave_ok()
                    except Exception:  # noqa: BLE001 -- an instrument
                        pass
                    return hidden
                streams = held.pop()
                if getattr(forward_batch, "pdflip_turn_tracks", None) is not None:
                    from flliper.srt import formhp_pf_overlap as _pfo_whole

                    _pfo_whole.turn_whole(forward_batch)    # nemochonk-1222: a refusal behind the cut -- this pass writes its turn anchor itself
            if lean:
                streams = _handed(streams)
            streams = run_blocks(self.blocks, self.block_ids, streams, backend=backend, forward_batch=forward_batch)   # nemochonk-1222 (c)
            return self.final_hidden(streams)

    def _formb_wavefront(self, held: List[torch.Tensor], forward_batch) -> Optional[torch.Tensor]:
        """v100 wavefront port: the block loop of a Form B prefill chunk as K consecutive token ranges of its request(s), each a
        chunked-prefill chunk with its own forward batch and attention backend, run as a wavefront (formhp_pf_overlap.Wavefront: range
        A's blocks up to its MoE window put A's sub-chunks to the 3080s, then range B's blocks run on the 5090 while they compute; the
        last range owns THE window of the chunk's rows and hands the early ranges their rows). The port of
        ``Qwen4ExpModel._formhp_wavefront_layers`` (models/qwen4_exp.py:3495-3680; no PLE, no aux hidden states here). ``held`` = [the
        chunk's streams after the embedding]: a wavefront that runs takes them out of it. Returns the chunk's hidden rows before the head
        (:meth:`final_hidden` of each range -- row-wise: no [T, streams, hidden] concatenation of the ranges' streams), or None after a NAMED
        fallback (nothing of the chunk ran, ``held`` still holds the streams: the sequential loop runs).

        Exact by construction, as there: per block, range A's mixer writes its GDP state / conv tail (state pool) and its K/V and
        indexer rows (K/V pool) before range B's mixer of the same block reads them -- the order of two chunked-prefill chunks of the
        same cut; the MoE window is ONE protocol window of the chunk's rows (the 3080s see the unsplit window)."""
        from flliper.srt import formhp_pf_overlap as _pfo
        from flliper.srt.layers.moe.expert_offload import eager_pool_sync_scope
        from flliper.srt.model_executor.forward_batch_info import ForwardMode
        from flliper.srt.model_executor.forward_context import ForwardContext, forward_context
        from flliper.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
        from flliper.srt import formhp_worker_forward as _fw

        streams = held[0]
        T = int(streams.shape[0])
        large = T >= _pfo.NAME_MIN_ROWS
        if forward_batch.forward_mode != ForwardMode.EXTEND:
            if large:
                _pfo.fallback(f"mode:{getattr(forward_batch.forward_mode, 'name', forward_batch.forward_mode)}")
            return None
        if not _pfo.enabled():
            if large:
                _pfo.fallback("switched_off")
            return None
        try:
            rt = _fw.get_formhp_host_runtime()
        except Exception:  # noqa: BLE001 -- not the Form B host (a peer, the draft): nothing to overlap
            return None
        if rt is None:
            return None
        reason = None
        if get_is_capture_mode() or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
            reason = "capture"
        else:
            try:
                from flliper.srt.model_executor.forward_context import get_req_to_token_pool

                if "Unified" in type(get_req_to_token_pool()).__name__:
                    reason = "mamba_virtual_slots"
            except Exception:  # noqa: BLE001 -- no pool registered (a bare unit context): the backends' own pools are read
                pass
            if reason is None:
                reason = rt.split_refusal(T)
        cuts = (list(rt.range_cuts(T)) if hasattr(rt, "range_cuts") else [rt.a_rows(T)]) if reason is None else []
        cuts = [c for c in cuts if 0 < c < T]
        # formhp-latte-1029 WAVEFRONT MULTI: a chunk of several requests is cut inside its first request; formhp-pfgap-1110: a first request
        # too short for a cut moves the longest request to the front (the ranges are views of the chunk as it came, the output rows go back)
        multi = int(getattr(forward_batch, "batch_size", 1) or 1) > 1
        rotated_front = None
        if reason is None and multi:
            why_m = _pfo.multi_refusal(forward_batch)
            if why_m is not None:
                reason = why_m
            else:
                _min = _pfo.min_range_rows(rt.exchange.geometry.prefill_sub_chunk_rows) if hasattr(rt, "exchange") else 0
                a0 = rt.a_rows(T) if hasattr(rt, "a_rows") else 0
                try:
                    cuts, front = _pfo.multi_choose(forward_batch, list(cuts), a0, _min)
                except _pfo.ForwardBatchSplitRefused as exc:
                    _pfo.fallback(str(exc), getattr(exc, "detail", ""))
                    return None
                if front is not None:
                    k_front, forward_batch, front_base = front
                    rotated_front = (front_base, k_front)
                if not cuts:
                    reason = "multi_first_short"
        if reason is None and not cuts:
            reason = "split_rows"
        if reason is not None:
            if reason not in ("decode_window",):
                _pfo.fallback(reason)
                _pfo.note_short(reason, T, rt, forward_batch)
            return None
        backends, why = _pfo.child_backends(len(cuts) + 1)
        if backends is None and len(cuts) > 1 and multi:
            _pfo.note_fewer_ranges(len(cuts) + 1, why)
            cuts = cuts[:1]
            backends, why = _pfo.child_backends(2)
        elif backends is None and len(cuts) > 1 and rt.a_rows(T) > 0:
            _pfo.note_fewer_ranges(len(cuts) + 1, why)
            cuts = [rt.a_rows(T)]
            backends, why = _pfo.child_backends(2)
        if backends is None:
            _pfo.fallback(why)
            return None
        why = _pfo.prepare_children(len(cuts) + 1)
        if why is not None:
            _pfo.fallback(why)
            return None
        try:
            track_chunk = None
            if getattr(forward_batch, "mamba_track_mask", None) is not None:
                from flliper.srt.runtime_context import get_server_args

                track_chunk = get_server_args().mamba_cache_chunk_size
            fbs = (_pfo.build_children_multi_k(forward_batch, cuts, track_chunk=track_chunk) if multi
                   else _pfo.build_children_k(forward_batch, cuts, track_chunk=track_chunk))
        except _pfo.ForwardBatchSplitRefused as exc:
            _pfo.fallback(str(exc), getattr(exc, "detail", ""))
            return None
        try:
            for b, fbi in zip(backends, fbs):
                b.init_forward_metadata(fbi)
        except Exception as exc:  # noqa: BLE001 -- named; no block of the chunk ran yet
            _pfo.fallback("child_metadata", f"{type(exc).__name__}: {str(exc)[:200]}")
            return None
        wf = _pfo.Wavefront(T, cuts if len(cuts) > 1 else cuts[0])
        K = wf.K
        if rotated_front is not None:
            _pfo.note_multi_front(rotated_front[1], rotated_front[0], K)
        try:  # formhp-layerpf2-1031: the pass as it RUNS (ranges, largest range) -- the window's price reads it
            from flliper.srt import formhp_layerpf as _lpf

            _b = list(wf.bounds)
            _lpf.note_pass(T, K, max(y - x for x, y in zip(_b[:-1], _b[1:])))
        except Exception:  # noqa: BLE001 -- an instrument of the price
            pass
        if rotated_front is not None:
            parts = _pfo.rotated_range_views(streams, rotated_front[0], wf.bounds, 0)
        else:
            parts = [streams[a:b] for a, b in zip(wf.bounds[:-1], wf.bounds[1:])]
        held.clear()
        del streams

        def child(i: int):
            def run():
                s, fbi, be = parts[i], fbs[i], backends[i]
                parts[i] = None
                if pass_lowpeak_on():                      # v100-1225: else ``s`` holds the embedded rows of the WHOLE pass to its end (the ranges are views of them)
                    s = _handed(s)
                with _pfpool_child(), forward_context(ForwardContext(attn_backend=be)), eager_pool_sync_scope():
                    s = run_blocks(self.blocks, self.block_ids, s, backend=be, forward_batch=fbi)   # nemochonk-1222 (c)
                    return self.final_hidden(s)

            return run

        outs = wf.run(*(child(i) for i in range(K)))
        return _pfo.cat_unrotated(list(outs), rotated_front[0] if rotated_front is not None else 0)

    def head(self, streams: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.final_hidden(streams)
        if getattr(self.lm_head, "mx", None) is not None:
            return hidden, F.linear(hidden, self.lm_head).float()   # MXFP8 head: the W8A8 product, float32 logits
        if isinstance(self.lm_head, _x3.X3Weight):
            return hidden, _x3.linear(hidden.float(), self.lm_head)
        if self.config.lm_head_in_fp32:
            return hidden, F.linear(hidden.float(), self.lm_head.float())
        return hidden, F.linear(hidden, self.lm_head).float()

    def forward(self, input_ids: torch.Tensor, state: Optional[List[Dict[str, torch.Tensor]]] = None,
                on_block: Optional[Callable[[int, torch.Tensor], None]] = None):
        streams = self.run_blocks(self.embed(input_ids), state, on_block)
        return self.head(streams) if self.with_head else (streams, None)


def place_experts(model: "MistralLarge5TextModel", devices: Dict[int, torch.device]) -> None:
    """Put the routed experts of MoE block ``i`` on ``devices[i]`` (before or after loading). The trunk stays where it is:
    a block's experts are 1.6 GiB of MXFP4 for NemoChonk-Nano, the trunk's share of the block 0.2 GiB."""
    for i, dev in devices.items():
        moe = model.blocks[str(i)].moe
        for name in ("experts_w1_packed", "experts_w1_scale", "experts_w2_packed", "experts_w2_scale"):
            p = getattr(moe, name)
            p.data = p.data.to(dev)


def plan_expert_devices(cfg: MistralLarge5Config, budgets_mib: Dict[str, float]) -> Dict[int, str]:
    """Whole MoE blocks onto devices: ``budgets_mib`` {device: MiB for experts}, filled in the order given, blocks in model
    order. Raises naming the shortfall when the blocks do not fit."""
    per_block = cfg.n_routed_experts * (cfg.moe_intermediate_size * cfg.moe_latent_size // 2 * 2
                                        + cfg.moe_intermediate_size * cfg.moe_latent_size // 32 * 2) / 2 ** 20
    left = dict(budgets_mib)
    out: Dict[int, str] = {}
    order = list(left)
    for b in cfg.moe_block_ids:
        dev = next((d for d in order if left[d] >= per_block), None)
        if dev is None:
            raise ValueError(f"experts of block {b} ({per_block:.0f} MiB) fit no device: left {left}")
        left[dev] -= per_block
        out[b] = dev
    return out


# ----------------------------------------------------------------------------------------------------------------------
# checkpoint
# ----------------------------------------------------------------------------------------------------------------------
_ST_DTYPES = {"I16": torch.int16, "BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8, "F16": torch.float16, "I8": torch.int8}


def plan_checkpoint(cfg: MistralLarge5Config, header: Dict[str, Tuple[str, Tuple[int, ...]]], model: Optional[nn.Module] = None
                    ) -> Dict[str, object]:
    """Assign EVERY tensor of a checkpoint (``header``: name -> (safetensors dtype, shape)) -- no weights are read.

    Returns {"assign": {name: Assignment}, "counts": {...}, "fp8_scaled": sorted targets with QAT scales}. Raises
    ``ValueError`` naming the first problems when a tensor belongs to no family, a shape or dtype is not the model's, a
    model parameter stays unfilled or is filled twice. ``model``: a (meta-device) :class:`MistralLarge5TextModel` to check
    against; built on the meta device when omitted (no memory)."""
    if model is None:
        with torch.device("meta"):
            model = MistralLarge5TextModel(cfg)
    params = dict(model.named_parameters())
    blocks = cfg.blocks
    index = sublayer_index(blocks)
    assign: Dict[str, Assignment] = {}
    filled: Dict[str, object] = {}
    problems: List[str] = []
    counts = {KIND_PARAM: 0, KIND_FP8_SCALE: 0, KIND_MTP: 0, KIND_VISION: 0}
    fp8: List[str] = []
    for name, (dt, shape) in header.items():
        packed = _x3.split_target(name) if cfg.experts_format == "exl3" else None      # formhp-422b-1222 (as in load_checkpoint)
        if packed is not None and (packed[1] is None or _EXL3_EXPERT.search(name)):
            counts["exl3_other"] = counts.get("exl3_other", 0) + 1                      # markers and routed experts (the tiers' own index)
            continue
        try:
            a = map_checkpoint_name(name if packed is None else packed[0], blocks, index)
            if packed is not None and a.kind == KIND_PARAM:
                a = Assignment(KIND_PARAM, a.target + packed[1])
        except KeyError as exc:
            problems.append(str(exc))
            continue
        assign[name] = a
        counts[a.kind] += 1
        if a.kind == KIND_FP8_SCALE:
            fp8.append(a.target)
            if a.target not in params:
                problems.append(f"{name}: scales for {a.target}, which the model does not have")
            continue
        if a.kind != KIND_PARAM:
            continue
        p = params.get(a.target)
        if p is None:
            problems.append(f"{name} -> {a.target}: the model has no such parameter")
            continue
        want = tuple(p.shape[1:]) if a.expert is not None else tuple(p.shape)
        if tuple(shape) != want:
            problems.append(f"{name} -> {a.target}: shape {tuple(shape)}, the model wants {want}")
        st = _ST_DTYPES.get(dt)
        if (p.dtype == torch.uint8) != (st == torch.uint8) or st is None:
            problems.append(f"{name} -> {a.target}: dtype {dt} against the model's {p.dtype}")
        if a.expert is None:
            if a.target in filled:
                problems.append(f"{a.target}: filled twice ({filled[a.target]} and {name})")
            filled[a.target] = name
        else:
            seen = filled.setdefault(a.target, set())
            if a.expert in seen or not (0 <= a.expert < p.shape[0]):
                problems.append(f"{a.target}: expert {a.expert} filled twice or out of range ({name})")
            seen.add(a.expert)
    for target, p in params.items():
        got = filled.get(target)
        if got is None:
            problems.append(f"model parameter {target} {tuple(p.shape)}: no checkpoint tensor")
        elif isinstance(got, set) and len(got) != p.shape[0]:
            problems.append(f"model parameter {target}: {len(got)} of {p.shape[0]} experts in the checkpoint")
    if problems:
        raise ValueError(f"Mistral Large 5 checkpoint plan: {len(problems)} problem(s); first: " + " | ".join(problems[:8]))
    return {"assign": assign, "counts": counts, "fp8_scaled": sorted(fp8)}


class _MxLoader:
    """nemochonk-1220 (MXFP8): the load side of the MXFP8 projections (:func:`mx_bind` views). A weight is packed into its view as soon
    as it can be: the own rule at once, a release-rule weight together with its ``qscale_weight`` -- whichever of the two comes first
    waits on the CPU (cloned: a loader may reuse its read buffer). A release weight whose scale never came is packed by the own
    rule at the end, named (``own_fallback``): on the real checkpoint the release's scales ARE the own rule's exponents (every
    sampled block, 16 tensors, 20.12.)."""

    def __init__(self, params: Dict[str, nn.Parameter]):
        self.views = {n: p.mx for n, p in params.items() if getattr(p, "mx", None) is not None}
        self.wait_w: Dict[str, torch.Tensor] = {}
        self.wait_s: Dict[str, torch.Tensor] = {}
        self.packed = 0
        self.own_fallback: List[str] = []

    def weight(self, target: str, t: torch.Tensor) -> bool:
        """True = an MXFP8 projection (packed now or waiting for its scale)."""
        v = self.views.get(target)
        if v is None:
            return False
        if v.rule == "own":
            v.fill(t)
            self.packed += 1
            return True
        s = self.wait_s.pop(target, None)
        if s is None:
            self.wait_w[target] = t.clone()
        else:
            v.fill(t, s)
            self.packed += 1
        return True

    def scale(self, target: str, s: torch.Tensor) -> bool:
        v = self.views.get(target)
        if v is None or v.rule != "release":
            return False
        w = self.wait_w.pop(target, None)
        if w is None:
            self.wait_s[target] = s.clone()
        else:
            v.fill(w, s)
            self.packed += 1
        return True

    def finish(self) -> Dict[str, Any]:
        for target, w in self.wait_w.items():
            self.views[target].fill(w)
            self.own_fallback.append(target)
            self.packed += 1
        if self.own_fallback:
            logger.warning("ML5-MXFP8 %d release projection(s) without their qscale_weight, packed by the own rule: %s",
                           len(self.own_fallback), self.own_fallback[:6])
        self.wait_w.clear()
        self.wait_s.clear()
        return {"mxfp8_packed": self.packed, "mxfp8_own_fallback": len(self.own_fallback)}


_EXL3_EXPERT = re.compile(r"\.experts\.\d+\.")


def load_checkpoint(model: MistralLarge5TextModel, tensors: Iterable[Tuple[str, torch.Tensor]], strict: bool = True
                    ) -> Dict[str, int]:
    """Copy checkpoint tensors (name, tensor) into ``model``. Tensors of blocks the model does not hold (a partial model),
    of MTP and of vision are counted and skipped; QAT scales are counted -- and, for the MXFP8 projections (nemochonk-1220),
    taken: the projection is packed under them (:class:`_MxLoader`). An embedding table in host RAM (:class:`HostTable`) is filled
    in place."""
    cfg = model.config
    blocks = cfg.blocks
    index = sublayer_index(blocks)
    params = dict(model.named_parameters())
    counts = {"loaded": 0, "skipped_other_block": 0, KIND_FP8_SCALE: 0, KIND_MTP: 0, KIND_VISION: 0}
    seen: Dict[str, int] = {}
    mxl = _MxLoader(params)
    host_table = model.__dict__.get("embed_tokens")
    host_table = host_table if isinstance(host_table, HostTable) else None
    for name, t in tensors:
        packed = _x3.split_target(name) if cfg.experts_format == "exl3" else None      # formhp-422b-1222: a part of an EXL3 projection
        if packed is not None and (packed[1] is None or _EXL3_EXPERT.search(name)):
            continue                                            # the codebook marker (no data) / a routed expert (the tiers load their own)
        a = map_checkpoint_name(name if packed is None else packed[0], blocks, index)
        if packed is not None and a.kind == KIND_PARAM:
            a = Assignment(KIND_PARAM, a.target + packed[1])
        if a.kind != KIND_PARAM:
            counts[a.kind] += 1
            if a.kind == KIND_FP8_SCALE and a.target is not None:
                mxl.scale(a.target, t)
            continue
        if host_table is not None and a.target == "embed_tokens":
            host_table.fill(t)
            seen["embed_tokens"] = 1
            counts["loaded"] += 1
            continue
        p = params.get(a.target)
        if p is None:
            counts["skipped_other_block"] += 1
            continue
        if a.expert is None and mxl.weight(a.target, t):
            seen[a.target] = seen.get(a.target, 0) + 1
            seen[a.target + "__mxs"] = seen.get(a.target + "__mxs", 0) + 1
            counts["loaded"] += 1
            continue
        dst = p.data if a.expert is None else p.data[a.expert]
        if tuple(t.shape) != tuple(dst.shape):
            raise ValueError(f"{name} -> {a.target}: shape {tuple(t.shape)} against {tuple(dst.shape)}")
        if (dst.dtype == torch.uint8) != (t.dtype == torch.uint8) or (packed is not None and dst.dtype != t.dtype):
            raise ValueError(f"{name} -> {a.target}: dtype {t.dtype} against {dst.dtype}")
        # straight into the parameter: a ``t.to(device)`` first is a card transient of the tensor's size (the 1.5 GiB head!) that
        # stays behind as a dead block when the load runs inside a tagged weights pool (boot 19.12.: 1.8 GiB inactive)
        dst.copy_(t if t.dtype == dst.dtype else t.to(dst.dtype))
        seen[a.target] = seen.get(a.target, 0) + 1
        counts["loaded"] += 1
    counts.update(mxl.finish())
    if host_table is not None and strict and not seen.get("embed_tokens"):
        raise ValueError("Mistral Large 5: the embedding table in host RAM was not filled (tok_embeddings.weight missing)")
    if strict:
        missing = [n for n, p in params.items() if seen.get(n, 0) != (p.shape[0] if "experts_" in n else 1)]
        if missing:
            raise ValueError(f"Mistral Large 5: {len(missing)} parameter(s) not (fully) loaded, first: {missing[:6]}")
    return counts


def _draft_pass_forks(x0: torch.Tensor) -> bool:
    """nemochonk-1223 (formhp_window_fork.DRAFT): ``x0`` is a draft pass being recorded, or warmed up for it (the draft runners' capture mode). An eager pass and a prefill
    graph's keep the block in a row."""
    if not x0.is_cuda or not _fork.DRAFT.on() or _pfgraph.active():
        return False
    from flliper.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

    return get_is_capture_mode()


class MistralLarge5MTPHead(nn.Module):
    """The checkpoint's multi-token-prediction head (``mtp_*``, params.json ``mtp``: one layer, depth 3, megatron norms,
    shortcut MoE): ``x = mtp_linear([norm_e(embed(next token)) | norm_h(hidden)])`` -> ONE layer on a plain residual (sparse
    MQA with its own indexer and its own K/V rows, then the latent MoE -- router and routed experts read the layer INPUT
    through ``shortcut_moe_pre_norm``, the shared expert the normed residual after the attention) -> ``mtp_norm``. The result
    feeds the TARGET's lm_head (the token after the next) and is the ``hidden`` of the next draft step; the first step's
    ``hidden`` is the target's final-normed hidden state (:meth:`MistralLarge5TextModel.final_hidden`).
    Rechenvorschrift: mistral/Mistral5-NemoChonk-Preview ``nvidia/mtp.py`` (MistralLarge5MTPModel / -DecoderLayer), the same
    in sglang PR 59290 (``nemotron_shortcut_mtp.py``) -- the arithmetic, no code."""

    def __init__(self, cfg: MistralLarge5Config, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        d = cfg.hidden_size
        self.config, self.eps, self.dtype_ = cfg, cfg.rms_norm_eps, dtype
        self.norm_e = _param(d, dtype=dtype)
        self.norm_h = _param(d, dtype=dtype)
        self.proj = _param(d, 2 * d, dtype=dtype)
        with _mx_part("mtp"):                                # nemochonk-1221 (mx3): FLLIPER_ML5_MXFP8_MTP, the head's own switch
            _mx_declare(self, "release", "proj")             # mtp_linear (Basalt mtp.eh_proj)
            self.attn_norm = _param(d, dtype=dtype)
            self.mixer = SparseMQAMixer(cfg, dtype)
            self.ffn_norm = _param(d, dtype=dtype)
            # formhp-422b-1222: the head's own experts are MXFP4 in every checkpoint of the family (an EXL3 export ships the release's MTP file)
            mcfg = cfg
            if cfg.experts_format == "exl3":
                import copy

                mcfg = copy.copy(cfg)
                mcfg.experts_format, mcfg.exl3_dense_bits = "mxfp4", None
            self.moe = LatentShortcutMoE(mcfg, dtype)
        del self.moe.shortcut_read_logit                         # plain residual: the layer input is the shortcut read
        #: formhp-422b-1222: False = no norm of its own for the routed path: router and routed experts read the normed residual after the attention
        self.routed_reads_input = bool(getattr(cfg, "mtp_shortcut_norm", True))
        if not self.routed_reads_input:
            del self.moe.shortcut_norm
        self.norm = _param(d, dtype=dtype)

    def fuse(self, embeds: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        dt = self.dtype_                                     # the model dtype (proj may be MXFP8 codes)
        return F.linear(torch.cat((_rms(embeds, self.norm_e, self.eps, dt), _rms(hidden, self.norm_h, self.eps, dt)), dim=-1),
                        self.proj)

    def _moe_rows(self, x0: torch.Tensor, res: torch.Tensor, dt) -> Tuple[torch.Tensor, torch.Tensor]:
        """(what router and routed experts read, what the shared expert reads)."""
        shared = _rms(res, self.ffn_norm, self.eps, dt)
        return (_rms(x0, self.moe.shortcut_norm, self.eps, dt) if self.routed_reads_input else shared), shared

    def layer(self, x0: torch.Tensor, mix: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """``mix``: the attention on the normed rows (the sequence form or a decode step: the caller owns the K/V rows)."""
        dt = x0.dtype
        if not MTP_TAP_ON:
            if self.routed_reads_input and _draft_pass_forks(x0):      # (the 422B head's experts read the residual AFTER the attention: nothing to run beside it)
                return self._layer_forked(x0, mix)
            res = (x0.float() + mix(_rms(x0, self.attn_norm, self.eps, dt)).float()).to(dt)
            if self.__dict__.pop("cache_pass", False):         # (a prompt pass, never a captured one)
                self.moe.x3_cache.turn()
            seen = self.__dict__.pop("probe_pass", None)
            if seen is not None:                               # (a prompt pass, never a captured one)
                self.moe.probe.keep()
                self.moe.probe.sample(*seen, x0, res)
            upd = self.moe(*self._moe_rows(x0, res, dt))
            return _rms(upd + res.float(), self.norm, self.eps, dt)
        # d1i: the same arithmetic with the stages tapped (see _tap)
        self.moe.tap = True
        _tap("0 fused input", x0)
        xn = _rms(x0, self.attn_norm, self.eps, dt)
        _tap("1 attention norm", xn)
        att = mix(xn)
        _tap("2 attention out", att)
        res = (x0.float() + att.float()).to(dt)
        upd = self.moe(*self._moe_rows(x0, res, dt))
        _tap("6 moe out", upd)
        out = _rms(upd + res.float(), self.norm, self.eps, dt)
        _tap("7 layer out", out)
        return out

    def _layer_forked(self, x0: torch.Tensor, mix: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """nemochonk-1223 (formhp_window_fork.DRAFT): :meth:`layer` with the router and the routed experts on the side stream, beside the attention and the shared expert; the order
        is Basalt's (v0.10.0, MIT: models/mistral5/session_mtp.cpp:165-178). Both halves read the layer INPUT, neither the other's result; they meet before the sum is widened, so
        the two model-wide projections of the update stay on one stream. ``x0`` is held until then: the side stream reads it."""
        dt, moe = x0.dtype, self.moe

        def experts() -> torch.Tensor:
            return moe.expert_sum(_rms(x0, moe.shortcut_norm, self.eps, dt))

        def rest() -> Tuple[torch.Tensor, torch.Tensor]:
            res = (x0.float() + mix(_rms(x0, self.attn_norm, self.eps, dt)).float()).to(dt)
            return res, moe.shared_expert(_rms(res, self.ffn_norm, self.eps, dt))

        acc, (res, shared) = _fork.DRAFT.beside(experts, rest, x0.device, torch.cuda.is_current_stream_capturing())
        return _rms(moe.joined(moe.widened(acc, dt), shared, False) + res.float(), self.norm, self.eps, dt)

    def forward(self, embeds: torch.Tensor, hidden: torch.Tensor, state: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        """ONE sequence: row i = (embedding of token i + 1, hidden of position i), the rows after ``state``'s (its K/V and
        indexer rows, as :class:`SparseMQAMixer`). -> [T, D]: lm_head of it predicts token i + 2."""
        return self.layer(self.fuse(embeds, hidden), lambda x: self.mixer(x, state))


def load_mtp_checkpoint(head: MistralLarge5MTPHead, tensors: Iterable[Tuple[str, torch.Tensor]], strict: bool = True
                        ) -> Dict[str, int]:
    """Copy the checkpoint's ``mtp_*`` tensors into ``head`` (other tensors are skipped; QAT scales are counted -- and taken by the
    MXFP8 projections, nemochonk-1220: :class:`_MxLoader`)."""
    params = dict(head.named_parameters())
    counts = {"loaded": 0, KIND_FP8_SCALE: 0, "other": 0}
    seen: Dict[str, int] = {}
    mxl = _MxLoader(params)
    for name, t in tensors:
        if not name.startswith("mtp_"):
            counts["other"] += 1
            continue
        a = map_mtp_name(name)
        if a.kind != KIND_PARAM:
            counts[a.kind] += 1
            if a.kind == KIND_FP8_SCALE and a.target is not None:
                mxl.scale(a.target, t)
            continue
        if a.expert is None and mxl.weight(a.target, t):
            seen[a.target] = seen.get(a.target, 0) + 1
            seen[a.target + "__mxs"] = seen.get(a.target + "__mxs", 0) + 1
            counts["loaded"] += 1
            continue
        p = params[a.target]
        dst = p.data if a.expert is None else p.data[a.expert]
        if tuple(t.shape) != tuple(dst.shape):
            raise ValueError(f"{name} -> mtp {a.target}: shape {tuple(t.shape)} against {tuple(dst.shape)}")
        if (dst.dtype == torch.uint8) != (t.dtype == torch.uint8):
            raise ValueError(f"{name} -> mtp {a.target}: dtype {t.dtype} against {dst.dtype}")
        dst.copy_(t if t.dtype == dst.dtype else t.to(dst.dtype))
        seen[a.target] = seen.get(a.target, 0) + 1
        counts["loaded"] += 1
    counts.update(mxl.finish())
    if strict:
        missing = [n for n, p in params.items() if seen.get(n, 0) != (p.shape[0] if "experts_" in n else 1)]
        if missing:
            raise ValueError(f"Mistral Large 5 MTP: {len(missing)} parameter(s) not (fully) loaded, first: {missing[:6]}")
    return counts


class _HeadWeight:
    """What the logits processor needs of an output head: ``.weight`` [vocab, hidden] -- and, for an MXFP8 head (nemochonk-1220), the
    ``quant_method`` the processor calls instead of its matmul (``_compute_lm_head``: ml5_mxfp8.MxHeadMethod, float32 logits)."""

    def __init__(self, weight: torch.Tensor):
        self.weight = weight
        if getattr(weight, "mx", None) is not None:
            self.quant_method = _mx.MxHeadMethod()
        elif isinstance(weight, _x3.X3Weight):               # formhp-422b-1222: float32 logits from the packed rows
            self.quant_method = _x3.X3HeadMethod()


def _card_footprint(device) -> Optional[Tuple[int, int, int]]:
    """nemochonk-1221 (k40): (torch allocated, torch reserved, card used) bytes of ``device`` after a sync -- None off the card / unreadable."""
    try:
        if not (isinstance(device, torch.device) and device.type == "cuda") or not torch.cuda.is_available():
            return None
        torch.cuda.synchronize(device)
        free, total = torch.cuda.mem_get_info(device)
        return int(torch.cuda.memory_allocated(device)), int(torch.cuda.memory_reserved(device)), int(total) - int(free)
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def _card_footprint_text(before: Optional[Tuple[int, int, int]], after: Optional[Tuple[int, int, int]]) -> str:
    """nemochonk-1221 (k40): what the MXFP8 boot selftest leaves on the card, split as the VRAM ledger splits it -- torch allocated (stays for
    the run: flashinfer's mm_mxfp8 workspace, the cuBLAS / cuBLASLt workspaces of the boot stream; booked by formhp_construct
    .ml5_host_runtime_items), allocator cache (its dead transients; inside the weights tag pool the ledger's measured TAGPOOL_ITEM), outside
    torch (the kernels' modules: the ledger's measured OUTSIDE_ITEM). '' when not measured."""
    if before is None or after is None:
        return ""
    mib = 1024.0 * 1024.0
    da, dr, du = after[0] - before[0], after[1] - before[1], after[2] - before[2]
    return (f" | card: torch allocated {da / mib:+.1f} MiB (stays: GEMM workspaces), allocator cache {(dr - da) / mib:+.1f} MiB, outside torch "
            f"{(du - dr) / mib:+.1f} MiB (kernel modules)")


def _note_selftest_workspace(before: Optional[Tuple[int, int, int]], after: Optional[Tuple[int, int, int]]) -> str:
    """nemochonk-1221 (k41): the selftest's torch-allocated growth (what it
    leaves for the run: the GEMM workspaces) to the VRAM ledger -- stored with the host card's next record, booked by the NEXT plan of the form
    instead of the libraries' figures (formhp_construct.ml5_host_runtime_items). -> the line's text ('' when not measured)."""
    if before is None or after is None:
        return ""
    try:
        from flliper.srt import formhp_vram_ledger as _fvl
        from flliper.srt.formhp_construct import plan_library_versions

        rec = _fvl.note_selftest_workspace(int(after[0]) - int(before[0]), _mx.parts_line(), plan_library_versions())
        return f" | stored for the next plan: {rec['bytes']} B under '{rec['parts']}' (k41)"
    except Exception as exc:  # noqa: BLE001 -- an instrument: the next plan then books the libraries' figures, named in its line
        return f" | not stored ({type(exc).__name__}: the next plan books the libraries' figures)"


def embed_host_on() -> bool:
    """nemochonk-1220 (scope 3): the Form B host keeps
    the token embedding in pinned host RAM (FLLIPER_ML5_EMBED_HOST, default ON; the same decision the plan reads,
    ``formhp_construct._measure_posts_ml5``)."""
    return str(os.environ.get("FLLIPER_ML5_EMBED_HOST", "1")).strip() != "0"


class HostTable:
    """The token embedding [vocab, hidden] in pinned host RAM, read row by row on the card (``formhp_embed_host.gather``: the Triton
    gather over the UVA pointer -- no host sync, CUDA-graph capturable; FORMHP-EMBED-HOST of the Qwen line, taken over). Indexing
    (``table[ids]``) gives the rows on the ids' device, bit for bit the table's; ``shape`` / ``dtype`` as the parameter had them.
    Same bytes as the checkpoint, another place: 262144 x 3072 BF16 = 1.5 GiB off the 5090."""

    def __init__(self, rows: int, hidden: int, dtype: torch.dtype = torch.bfloat16):
        from flliper.srt import formhp_embed_host as _feh

        self.t = _feh._alloc_host(int(rows), int(hidden), dtype)
        self.shape = torch.Size((int(rows), int(hidden)))
        self.dtype = dtype
        self.device = torch.device("cpu")

    def fill(self, t: torch.Tensor) -> None:
        if tuple(t.shape) != tuple(self.shape):
            raise ValueError(f"ML5 embedding in host RAM: {tuple(t.shape)} against {tuple(self.shape)}")
        self.t.copy_(t if t.dtype == self.dtype else t.to(self.dtype))

    def __getitem__(self, ids: torch.Tensor) -> torch.Tensor:
        from flliper.srt import formhp_embed_host as _feh

        return _feh.gather(self.t, ids)

    def numel(self) -> int:
        return int(self.t.numel())

    def element_size(self) -> int:
        return int(self.t.element_size())


def state_ctx_rows(config) -> int:
    """Rows a request slot holds in the static state and in the MTP drafter's rows: the server's ``--context-length``
    (``FLLIPER_ML5_STATE_CTX`` overrides; outside a server the checkpoint's max_position_embeddings)."""
    import os

    env = int(os.environ.get("FLLIPER_ML5_STATE_CTX", "0") or 0)
    if env:
        return env
    try:
        from flliper.srt.runtime_context import get_server_args

        ctx = int(getattr(get_server_args(), "context_length", 0) or 0)
    except Exception:  # noqa: BLE001 -- no server context (the planner run by the launcher, a test)
        ctx = 0
    return ctx or int(config.max_position_embeddings)


#: above this the static state is not allocated (the per-slot dict state serves; K/V in the runtime's pools is the form for it)
STATIC_STATE_MAX_MIB = 4096


def host_state_bytes(config, slots: int, spec_w: int, with_mtp: bool) -> Dict[str, int]:
    """What the HOST allocates once for the sequence state, in bytes -- the planner's posts (``formhp_construct``) and the
    allocation read the SAME functions: ``static`` = :class:`SlotState` for ``slots`` request slots (0 when a slot is over
    ``STATIC_STATE_MAX_MIB``: the dict state is not a fixed post), ``mtp_rows`` = the MTP drafter's K/V + indexer rows."""
    ctx = state_ctx_rows(config)
    if state_mode() == "pool":      # the sequence state lives in the runtime's pools: their posts book it, the model allocates nothing
        return {"static": 0, "mtp_rows": 0, "ctx": int(ctx), "per_slot": 0}
    with torch.device("meta"):
        model = MistralLarge5TextModel(config, torch.bfloat16)
    per = SlotState(model, ctx, torch.device("meta"), spec_w).bytes_per_slot()
    static = 0 if (per >> 20) > STATIC_STATE_MAX_MIB else per * int(slots)
    att = next(model.blocks[str(i)].mixer for i in model.block_ids if isinstance(model.blocks[str(i)].mixer, SparseMQAMixer))
    rows = int(slots) * ctx * (2 * att.hd + att.indexer.dim) * 2 if with_mtp else 0
    return {"static": int(static), "mtp_rows": int(rows), "ctx": int(ctx), "per_slot": int(per)}


def _request_slots(forward_batch) -> int:
    """Request slots of the runtime's pool (the static buffers are allocated ONCE for all of them: a graph holds addresses)."""
    from flliper.srt.runtime_context import get_server_args

    pool = getattr(getattr(forward_batch, "req_to_token_pool", None), "size", None)
    return int(pool or 0) or (int(getattr(get_server_args(), "max_running_requests", 0) or 0) + 1) or 2


def _spec_width() -> int:
    """Tokens of a verify pass (``--speculative-num-draft-tokens`` under an active speculative algorithm), else 0."""
    from flliper.srt.runtime_context import get_server_args

    sa = get_server_args()
    if not getattr(sa, "speculative_algorithm", None) or str(sa.speculative_algorithm).upper() == "NONE":
        return 0
    return int(getattr(sa, "speculative_num_draft_tokens", 0) or 0)


class SlotState:
    """The sequence state of every request slot in STATIC buffers (nemochonk-1219, the step to a captured decode graph): per GDP
    block ``S`` [slots, H, V, K] float32 and ``conv`` [slots, kernel - 1, C]; per sparse-MQA block ``KV`` [slots * ctx, 2 hd]
    and ``IK`` [slots * ctx, index dim]; ``lens`` [slots] = tokens of the sequence so far. The decode step reads and writes by
    index (no shape depends on a value); a prefill pass runs the sequence form on the slot's rows (:meth:`dicts`) and stores
    the result (:meth:`store`). 10 KiB a token and slot for NemoChonk-Nano (8 attention blocks): this form is for contexts that
    fit a card next to the model; K/V in the runtime's pools replaces it for the long ones."""

    def __init__(self, model: "MistralLarge5TextModel", ctx: int, device: torch.device, spec_w: int = 0):
        self.model, self.ctx, self.device, self.slots = model, int(ctx), device, 0
        #: tokens of a verify pass (0 = no speculative decoding); ``spec`` = per GDP block what the pass keeps for the commit
        self.spec_w = int(spec_w)
        self.spec: Dict[int, Dict[str, torch.Tensor]] = {}
        gdp = [model.blocks[str(i)].mixer for i in model.block_ids if isinstance(model.blocks[str(i)].mixer, GDPMixer)]
        #: the GDP mixers run their fused kernels (then ``spec`` holds their pair buffers and ``par`` [slots] which half is the
        #: pass before -- flipped by :meth:`flip` after a verify pass)
        self.fused = bool(GDP_FUSED and device.type == "cuda" and gdp and all(m.w_in is not None for m in gdp))
        self.par = torch.zeros(0, dtype=torch.int64, device=device)
        self.S: Dict[int, torch.Tensor] = {}
        self.conv: Dict[int, torch.Tensor] = {}
        self.KV: Dict[int, torch.Tensor] = {}
        self.IK: Dict[int, torch.Tensor] = {}
        self.lens = torch.zeros(0, dtype=torch.int64, device=device)

    def bytes_per_slot(self) -> int:
        total = 0
        for i in self.model.block_ids:
            m = self.model.blocks[str(i)].mixer
            if isinstance(m, GDPMixer):
                c = m.wq.shape[0] + m.wk.shape[0] + m.wv.shape[0]
                total += m.h * m.vd * m.kd * 4 + (m.q_conv1d.shape[1] - 1) * c * _esize(m.dtype_)
                if self.spec_w:                        # what a verify pass keeps for the commit
                    for shape, dt in m.spec_shapes(self.spec_w, self.fused).values():
                        n = 1
                        for d in shape:
                            n *= int(d)
                        total += n * (4 if dt == torch.float32 else _esize(m.dtype_))
            else:
                total += self.ctx * (2 * m.hd + m.indexer.dim) * _esize(m.dtype_)
        return total

    def ensure(self, n_slots: int) -> None:
        """Grow to ``n_slots`` slots (eager code only: a prefill pass sees a slot before any decode step does)."""
        if n_slots <= self.slots:
            return
        def grown(old: Optional[torch.Tensor], per_slot: int, shape, dtype) -> torch.Tensor:
            new = torch.zeros((n_slots * per_slot,) + tuple(shape), dtype=dtype, device=self.device)
            if old is not None:
                new[: old.shape[0]] = old
            return new
        for i in self.model.block_ids:
            m = self.model.blocks[str(i)].mixer
            if isinstance(m, GDPMixer):
                c = m.wq.shape[0] + m.wk.shape[0] + m.wv.shape[0]
                self.S[i] = grown(self.S.get(i), 1, (m.h, m.vd, m.kd), torch.float32)
                self.conv[i] = grown(self.conv.get(i), 1, (m.q_conv1d.shape[1] - 1, c), m.dtype_)
                if self.spec_w:
                    old = self.spec.get(i, {})
                    self.spec[i] = {n: grown(old.get(n), 1, shape, dt)
                                    for n, (shape, dt) in m.spec_shapes(self.spec_w, self.fused).items()}
            else:
                self.KV[i] = grown(self.KV.get(i), self.ctx, (2 * m.hd,), m.dtype_)
                self.IK[i] = grown(self.IK.get(i), self.ctx, (m.indexer.dim,), m.dtype_)
        self.lens = grown(self.lens if self.slots else None, 1, (), torch.int64)
        self.par = grown(self.par if self.slots else None, 1, (), torch.int64)
        self.slots = n_slots

    def flip(self, slots: torch.Tensor) -> None:
        """After a verify pass of ``slots``: this pass's half of the pair buffers becomes "the pass before"."""
        if self.fused:
            self.par.index_copy_(0, slots, 1 - self.par.index_select(0, slots))

    def reset(self, slot: int) -> None:
        for i in self.S:
            self.S[i][slot].zero_()
            self.conv[i][slot].zero_()
        for sp in self.spec.values():
            for t in sp.values():
                t[slot].zero_()
        self.lens[slot] = 0

    def dicts(self, slot: int) -> List[Dict[str, torch.Tensor]]:
        """The slot's state as the sequence form reads it (one dict per block)."""
        n = int(self.lens[slot])
        out: List[Dict[str, torch.Tensor]] = [dict() for _ in self.model.config.blocks]
        if n == 0:
            return out
        a = slot * self.ctx
        for i in self.S:
            out[i] = {"S": self.S[i][slot].clone(), "conv": self.conv[i][slot].clone()}
        for i in self.KV:
            out[i] = {"KV": self.KV[i][a: a + n], "IK": self.IK[i][a: a + n]}
        return out

    def store(self, slot: int, state: List[Dict[str, torch.Tensor]], n_new: int) -> None:
        n0 = int(self.lens[slot])
        if n0 + n_new > self.ctx:
            raise RuntimeError(f"SlotState: slot {slot} would hold {n0 + n_new} tokens, the static state has {self.ctx} rows a slot")
        a = slot * self.ctx
        for i in self.S:
            self.S[i][slot].copy_(state[i]["S"])
            self.conv[i][slot].copy_(state[i]["conv"])
        for i in self.KV:
            self.KV[i][a + n0: a + n0 + n_new].copy_(state[i]["KV"][n0: n0 + n_new])
            self.IK[i][a + n0: a + n0 + n_new].copy_(state[i]["IK"][n0: n0 + n_new])
        self.lens[slot] = n0 + n_new


def _tier_experts_via_loader() -> bool:
    """nemochonk-1220 (v100 S1): does the model loader put this rank's routed experts into its tier modules? True on the Marlin cards (and outside Form
    B); False where the card profile's own library reads them from the checkpoint after ``load_model`` (``CardProfile.experts_via_model_loader``:
    kernel_lib 1cat, the V100 world member -- the same veto ``formhp_construct.routed_expert_needed`` is for the Qwen names)."""
    try:
        from flliper.srt.formhp_construct import process_profile
    except Exception:  # noqa: BLE001 -- a tree without Form B
        return True
    prof = process_profile()
    return prof is None or bool(prof.experts_via_model_loader())


def _formb_role() -> Optional[str]:
    """This process's Form B role ("host", "peer1", ...); None outside Form B (no ``--formhp`` boot plan in this process)."""
    try:
        from flliper.srt.formhp_worker_forward import formhp_active

        if not formhp_active():
            return None
        from flliper.srt.formhp_construct import role_of_current_process

        return role_of_current_process()
    except Exception:  # noqa: BLE001 -- a tree without Form B
        return None


_TIER_FIELD = {"experts_w1_packed": "w13_weight_packed", "experts_w1_scale": "w13_weight_scale",
               "experts_w2_packed": "w2_weight_packed", "experts_w2_scale": "w2_weight_scale"}


# ----------------------------------------------------------------------------------------------------------------------
# vision (nemochonk-1219, f2)
# ----------------------------------------------------------------------------------------------------------------------
class MistralLarge5Vision(nn.Module):
    """The checkpoint's Pixtral tower: encoder (30 layers x 2048, 2-D rope), pre-projector RMSNorm, 2 x 2 patch merger and
    the two-layer GELU adapter into the text width -- under the checkpoint's top-level names (``vision_encoder.*``,
    ``pre_mm_projector_norm.*``, ``patch_merger.*``, ``vision_language_adapter.*``), so a tensor's name IS its parameter's.

    The module arithmetic is the tree's own Pixtral (``models/pixtral``: VisionTransformer, PatchMerger,
    VisionLanguageAdapter); the composition follows ``MistralLarge5Vision`` of SGLang PR #59290 (Apache-2.0). It is never
    resident beside the experts (3.1 GiB BF16): Form B's in-rank vision stage builds it on meta, lends it rows of the host's
    expert arena, reads the checkpoint into them, encodes ONE image a call and gives the rows back
    (``pdflip/vision_rank_runner`` -- the stage calls ``module(pixel, grid_thw=...)`` and reads ``dtype`` /
    ``out_hidden_size``, the contract of the Qwen tower it was built for)."""

    def __init__(self, vision_config: Any, text_hidden: int):
        super().__init__()
        from dataclasses import fields

        from flliper.srt.layers.layernorm import RMSNorm
        from flliper.srt.models.pixtral import (PATCH_MERGE, PatchMerger, VisionEncoderArgs, VisionLanguageAdapter,
                                                VisionTransformer)

        names = {f.name for f in fields(VisionEncoderArgs)}
        self.args = VisionEncoderArgs(**{k: v for k, v in vision_config.to_dict().items() if k in names})
        if self.args.mm_projector_id != PATCH_MERGE or not self.args.add_pre_mm_projector_layer_norm:
            raise NotImplementedError(f"Mistral Large 5 vision projector {self.args.mm_projector_id!r} (pre-norm "
                                      f"{self.args.add_pre_mm_projector_layer_norm}): only patch_merge behind an RMSNorm is built")
        self.vision_encoder = VisionTransformer(self.args)
        self.pre_mm_projector_norm = RMSNorm(self.args.hidden_size, eps=1e-5)
        self.patch_merger = PatchMerger(vision_encoder_dim=self.args.hidden_size,
                                        spatial_merge_size=self.args.spatial_merge_size, use_mlp_bias=False)
        tanh = bool(getattr(vision_config, "projector_gelu_tanh_approximate", False))
        self.vision_language_adapter = VisionLanguageAdapter(self.args, dim=int(text_hidden),
                                                             gelu_approximate="tanh" if tanh else "none")
        self.out_hidden_size = int(text_hidden)

    @property
    def dtype(self) -> torch.dtype:
        return self.vision_encoder.patch_conv.weight.dtype

    def forward(self, pixel_values: torch.Tensor, grid_thw: Optional[torch.Tensor] = None) -> torch.Tensor:
        """ONE image [3, H, W] or [1, 3, H, W] (H and W multiples of patch x merge) -> its rows [H/28 x W/28, text width].
        ``grid_thw`` is what the item says about it ([[1, H/14, W/14]]); it must agree with the pixels."""
        img = pixel_values if pixel_values.dim() == 4 else pixel_values[None]
        patch = self.args.patch_size
        grid = (int(img.shape[-2]) // patch, int(img.shape[-1]) // patch)
        if grid_thw is not None:
            said = [int(v) for v in torch.as_tensor(grid_thw).reshape(-1).tolist()]
            if said[-2:] != list(grid):
                raise ValueError(f"Mistral Large 5 vision: the item's grid {said} is not the pixels' {grid} patches")
        feats = self.vision_encoder([img])
        feats = self.pre_mm_projector_norm(feats.reshape(-1, feats.shape[-1]))
        feats = self.patch_merger(feats, image_sizes=[grid] * int(img.shape[0]))
        return self.vision_language_adapter(feats)


def draft_embed_ids(input_ids: torch.Tensor, table_rows: int, image_token_id: Optional[int]) -> torch.Tensor:
    """The ids the MTP head looks its embeddings up with: an image position holds its image's pad value (a content hash, past
    the vocabulary) -- the draft row there is built on the [IMG] token's embedding (SGLang PR #59290 does the same), never an
    index outside the table. A model without images: the ids as they are."""
    if image_token_id is None:
        return input_ids
    return torch.where(input_ids >= int(table_rows), int(image_token_id), input_ids)


class _EmbedOnly:
    """What ``mm_utils.general_mm_embed_routine`` takes for a language model: the embedding table as a callable with
    ``num_embeddings`` (image positions hold the items' pad values: the routine clamps them, then scatters the image rows
    over them), and a call that hands the combined embeddings back -- the blocks run in the model's own forward."""

    class _Table:
        def __init__(self, table: torch.Tensor):
            self.weight = table
            self.num_embeddings = int(table.shape[0])

        def __call__(self, ids: torch.Tensor) -> torch.Tensor:
            return self.weight[ids]

    def __init__(self, table: torch.Tensor):
        self._table = self._Table(table)

    def get_input_embeddings(self):
        return self._table

    def __call__(self, input_ids=None, forward_batch=None, input_embeds=None, **kwargs):
        return input_embeds


class _FormbMlpView:
    """What the Form B construction walks of a MoE block (``form_a_moe_blocks``: ``layer.mlp.experts``)."""

    def __init__(self, moe: nn.Module, experts: nn.Module):
        self.moe, self.experts = moe, experts


class _FormbLayerView:
    """One MoE ordinal as a decoder layer of the Form B host: ``mlp.experts`` for the construction, and for the prefill helpers
    that read a layer's dense weights (FORMHP-L2PF: "the next layer's dense weights in the order the layer reads them") the
    blocks that run from the previous MoE window to this one -- every block after the previous MoE block up to and including
    this ordinal's own (nemochonk-1219 p1)."""

    def __init__(self, mlp: _FormbMlpView, span: Sequence[Tuple[int, nn.Module]] = ()):
        self.mlp = mlp
        self.span = tuple(span)                       # (block index, block) in the order the pass runs them

    def named_parameters(self):
        for i, block in self.span:
            for n, p in block.named_parameters():
                yield f"blocks.{i}.{n}", p

    def l2pf_reading(self, before: Optional["_FormbLayerView"]) -> List[Tuple[str, torch.Tensor]]:
        """nemochonk-422b-1224 (FORMHP-L2PF): what the card reads behind the wait in front of this ordinal, in that order (``before`` = the ordinal whose window waits): the way back of the window that
        waited, then this ordinal's blocks as they were registered -- where a MoE block's window is forked (formhp_window_fork) its router and its way down in front of its mixer: the partners' and the
        CPU's request hangs on those two, the mixer runs beside the experts. An ordinal's own way back is read behind its own wait."""
        from flliper.srt import formhp_window_fork as fork

        back = "moe.up_proj"
        out = [(f"blocks.{i}.{n}", p.data) for i, block in (before.span[-1:] if before is not None else ()) for n, p in block.named_parameters() if n.startswith(back)]
        forked = fork.on()
        for i, block in self.span:
            own = [(n, p.data) for n, p in block.named_parameters() if not n.startswith(back)]
            if forked:
                own.sort(key=lambda e: not e[0].startswith(("moe.gate", "moe.down_proj")))         # (stable: the rest as it is registered)
            out += [(f"blocks.{i}.{n}", t) for n, t in own]
        return out


def formb_layer_views(model: "MistralLarge5TextModel", moe_blocks: Sequence[int], tiers: Sequence[nn.Module]) -> List[_FormbLayerView]:
    """The Form B views of ``model`` (one per MoE ordinal, see :class:`_FormbLayerView`), published on the model the way the
    construction and the helpers read them: ``layers`` / ``start_layer`` (MoE ordinals) and ``decoder_layers`` (the blocks
    themselves: what FORMHP-PFDENSE hooks)."""
    views, prev = [], None
    for b, t in zip(moe_blocks, tiers):
        span = [(i, model.blocks[str(i)]) for i in model.block_ids if (prev is None or i > prev) and i <= b]
        views.append(_FormbLayerView(_FormbMlpView(model.blocks[str(b)].moe, t), span))
        prev = b
    model.layers, model.start_layer = views, 0
    model.decoder_layers = [model.blocks[str(i)] for i in model.block_ids]
    return views


class MistralLarge5ForCausalLM(nn.Module):
    PROJECTION_TAP = "sublayer_output_v1"                  # FORMHP-PROJECTION: MistralLarge5Block.projected applies it

    def projection_weights(self) -> Tuple[Dict[Tuple[int, str], Dict[str, Tuple[int, Any]]], int, int, torch.device, torch.dtype]:
        """What writes into the streams, per (block, site): name -> (columns, the weight's own product); then hidden size, blocks, device, dtype."""
        out: Dict[Tuple[int, str], Dict[str, Tuple[int, Any]]] = {}
        body = self.model

        def of(mod: Any, name: str) -> Tuple[int, Any]:
            return int(getattr(mod, name).shape[1]), lambda x, m=mod, n=name: F.linear(x, getattr(m, n))

        blocks = [body.blocks[str(i)] for i in body.block_ids]
        for b in (blocks if blocks and not blocks[0].input_norm.is_meta else ()):      # a Form B peer keeps the trunk on the meta device: nothing here
            out[(b.spec.idx, "mixer")] = {"wo": of(b.mixer, "wo")}
            if b.spec.ffn == FFN_DENSE:
                out[(b.spec.idx, "ffn")] = {"w2": of(b.mlp, "w2")}
            elif b.spec.ffn == FFN_MOE:
                out[(b.spec.idx, "ffn")] = {"shared_w2": of(b.moe, "shared_w2"), "up_proj": of(b.moe, "up_proj")}
        n = blocks[0].input_norm if blocks else torch.empty(0, dtype=torch.float32)
        return out, int(self.config.hidden_size), len(blocks), n.device, n.dtype

    """Serving entry, first stage (19.12.2026): the module arithmetic behind the server's forward contract, ONE process.

    * trunk, embedding and head on the server's card; the routed experts of whole MoE blocks on the other visible cards
      and the rest here (``FLLIPER_ML5_EXPERT_BUDGETS`` "cuda:1=18756,cuda:2=18756,cuda:0=9800" in MiB, else from the
      cards' free memory), on the Marlin MXFP4 kernel;
    * the sequence state (GDP states, conv tails, K/V and indexer rows) is kept HERE per request slot, not in the runtime's
      pools: the K/V pool is allocated and unused, a prefix is never taken from another request -- start the server with
      ``--disable-radix-cache --disable-cuda-graph``. A request whose first row is not the slot's next position is
      refused by name (that is what a reused prefix would look like);
    * logits come from the logits processor on the bfloat16 head (the reference computes them in float32).
    Not here yet: state in the mamba / K/V pools (prefix reuse), MTP, vision, Form B, PF2b."""

    def __init__(self, config: MistralLarge5Config, quant_config=None, prefix: str = ""):
        super().__init__()
        import os

        from flliper.srt.layers.logits_processor import LogitsProcessor

        self.config = config
        home = torch.empty(0).device                      # the loader builds the model under ``with target_device``
        if home.type != "cuda":
            raise RuntimeError(f"MistralLarge5ForCausalLM needs a CUDA device, got {home}")
        home = torch.device("cuda", torch.cuda.current_device() if home.index is None else home.index)
        with torch.device("meta"):
            self.model = MistralLarge5TextModel(config, torch.bfloat16)
        #: the sequence state lives in the runtime's pools (K/V + indexer rows in the hybrid K/V pool, the GDP state in the state
        #: pool) and every pass goes through the runtime's hybrid attention backend (FLLIPER_ML5_STATE=pool)
        self.pool_state = state_mode() == "pool"
        self.formb_role = _formb_role()
        #: the Form B host's prefill graph (formhp_pfgraph.pfgraph_blocker): the body is ``self.model.forward`` and every reader
        #: of live state in it is a break -- true on the runtime's pools only (the model's own buffers have no such seams)
        self.formhp_pfgraph_seams = self.pool_state
        if self.pool_state:
            self.model.forward = self.model.pool_body      # the layer model's forward = the pool path's body
        if self.formb_role is not None:
            self._init_formb(config, home)
            return
        spec = os.environ.get("FLLIPER_ML5_EXPERT_BUDGETS", "").strip()
        if spec:
            budgets = {k.strip(): float(v) for k, v in (x.split("=") for x in spec.split(","))}
        else:
            budgets = {}
            for i in range(torch.cuda.device_count()):
                if i != home.index:
                    budgets[f"cuda:{i}"] = torch.cuda.mem_get_info(i)[0] / 2 ** 20 - 1300.0
            budgets[str(home)] = float("inf")
        self.expert_plan = plan_expert_devices(config, budgets)
        where = {}
        for b, dev in self.expert_plan.items():
            moe = self.model.blocks[str(b)].moe
            for n in ("experts_w1_packed", "experts_w1_scale", "experts_w2_packed", "experts_w2_scale"):
                where[id(getattr(moe, n))] = torch.device(dev)
        materialize_gdp_fused(self.model, home)            # the GDP mixers' fused storage first (views, no byte twice)
        for mod in self.model.modules():                   # every meta parameter gets its storage on its own card
            for n, p in list(mod._parameters.items()):
                if p is not None and p.device.type == "meta":
                    mod._parameters[n] = nn.Parameter(torch.empty(p.shape, dtype=p.dtype, device=where.get(id(p), home)),
                                                      requires_grad=False)
        mx_bind(self.model)                                # nemochonk-1220: the MXFP8 projections' views (after the new parameters)
        self.home = home
        self.experts_impl = os.environ.get("FLLIPER_ML5_EXPERTS", "fused").strip().lower()
        if self.experts_impl not in ("fused", "marlin"):
            raise ValueError(f"FLLIPER_ML5_EXPERTS={self.experts_impl!r}: 'fused' (FusedMoE + Marlin runner) or 'marlin' (direct kernel call)")
        if self.experts_impl == "fused":
            for b in sorted(self.expert_plan):
                self.model.blocks[str(b)].moe.attach_fused(b, config.num_experts_per_tok, config.moe_latent_size,
                                                           config.moe_intermediate_size)
        self.lm_head = _HeadWeight(self.model.lm_head)
        self.logits_processor = LogitsProcessor(config)
        self._states: Dict[int, List[Dict[str, torch.Tensor]]] = {}
        self._rows: Dict[int, int] = {}
        per_dev: Dict[str, int] = {}
        for dev in self.expert_plan.values():
            per_dev[str(dev)] = per_dev.get(str(dev), 0) + 1
        logger.info("ML5 serving entry: trunk on %s, MoE blocks per card %s", home, per_dev)

    # ---- Form B (nemochonk-1219, stage 2): one process per card ----------------------------------------------------------------
    def _init_formb(self, config: MistralLarge5Config, home: torch.device) -> None:
        """This rank's part of the model under ``--formhp``: the HOST holds the whole trunk and, per MoE block, a tier module with
        the experts the boot plan placed on it; a PEER holds only its tier modules (the trunk stays on the meta device). A tier
        module is flliper's FusedMoE built inside ``tier_module_scope`` with ``local_expert_count`` experts -- the same seams
        ``Qwen2MoeSparseMoeBlock`` uses; Form B's layer is the MoE ORDINAL."""
        from flliper.srt.formhp_construct import tier_module_scope
        from flliper.srt.layers.logits_processor import LogitsProcessor
        from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        host = self.formb_role == "host"
        self.home = home
        self.moe_blocks = [int(i) for i in self.model.block_ids if self.model.blocks[str(i)].spec.ffn == FFN_MOE]
        self.ordinal_of_block = {b: o for o, b in enumerate(self.moe_blocks)}
        tiers = []
        rows = {o: formb_tier_rows(o, int(config.n_routed_experts), host, config) for o in range(len(self.moe_blocks))}
        views = _formhp_lend_vmm_views(config, home, rows) if host else None   # k48 way B (None = no VMM headroom: H = 0 below)
        for o, b in enumerate(self.moe_blocks):
            moe = self.model.blocks[str(b)].moe
            n, h, qcfg = rows[o]
            if views is None and h and _formhp_lend_backend() == "vmm":
                h = 0    # the VMM arena could not be opened: born as booked, never a module with unbacked headroom
            from flliper.srt import formhp_lend_vmm as _flv

            with torch.device(home), tier_module_scope(), _formhp_va_scope(h), _flv.views_scope(views.get(o) if views else None):
                tiers.append(FusedMoE(
                    num_experts=n + h, hidden_size=config.moe_latent_size, intermediate_size=config.moe_intermediate_size, layer_id=o,
                    top_k=config.num_experts_per_tok, params_dtype=torch.bfloat16, reduce_results=False,
                    quant_config=qcfg, prefix=f"model.layers.{o}.mlp.experts", activation="clamped_relu2",
                    inplace=False, gemm1_clamp_limit=float(moe.cfg_clamp), is_gated=False))
            moe.formb_ordinal = o if host else None
        self.tiers = nn.ModuleList(tiers)
        # the construction walks the INNER model (model_runner.model.model): the same view there
        self.layers = formb_layer_views(self.model, self.moe_blocks, tiers)
        self.start_layer = 0
        self.decoder_layers = self.model.decoder_layers    # the runner's layer census reads the stack off the model it finds `layers` on
        if host:
            materialize_gdp_fused(self.model, home)        # the GDP mixers' fused storage first (views, no byte twice)
            emb = self.model._parameters.get("embed_tokens")
            if emb is not None and embed_host_on():
                # nemochonk-1220: the token embedding lives in pinned host RAM (never on the card, not even while loading: the loader
                # fills the table in place); the plan books it off the card by the same decision (embed_host_on)
                del self.model._parameters["embed_tokens"]
                self.model.__dict__["embed_tokens"] = HostTable(int(emb.shape[0]), int(emb.shape[1]), self.model.dtype_)
        for mod in self.model.modules():
            for n, par in list(mod._parameters.items()):
                if par is None or par.device.type != "meta":
                    continue
                if n in _TIER_FIELD:              # the routed experts live in the tier modules
                    mod._parameters[n] = nn.Parameter(torch.empty(0, dtype=par.dtype, device=home), requires_grad=False)
                elif host:
                    mod._parameters[n] = nn.Parameter(torch.empty(par.shape, dtype=par.dtype, device=home), requires_grad=False)
        if host:
            nmx = mx_bind(self.model)                      # nemochonk-1220: the MXFP8 projections' views (after the new parameters)
            emb = self.model.__dict__.get("embed_tokens")
            logger.info("ML5-MXFP8 host: %d projections MXFP8 (%s; FLLIPER_ML5_MXFP8=%s; %s; "
                        "declared %s), embedding %s", nmx, _mx_product_text(), "1" if _mx.on() else "0", _mx.parts_line(),
                        " ".join(f"{k}:{v}" for k, v in mx_part_counts(self.model).items()),
                        f"in pinned host RAM {emb.numel() * emb.element_size() / 2**30:.3f} GiB (FLLIPER_ML5_EMBED_HOST)"
                        if isinstance(emb, HostTable) else "on the card")
        self.experts_impl = "formb"
        self.expert_plan = {}
        self.lm_head = _HeadWeight(self.model.lm_head)
        self.logits_processor = LogitsProcessor(config)
        self._states: Dict[int, List[Dict[str, torch.Tensor]]] = {}
        self._rows: Dict[int, int] = {}
        logger.info("ML5 Form B: role %s on %s, %d MoE blocks, tier experts per block %d..%d", self.formb_role, home, len(tiers),
                    min(int(t.num_local_experts) for t in tiers), max(int(t.num_local_experts) for t in tiers))

    def _formb_assignment(self, name: str):
        """(kind, block or None, expert or None, target) of a checkpoint tensor name; kind None = not a tensor of this model."""
        cfg = self.config
        if not hasattr(self, "_sub_index"):
            self._sub_index = sublayer_index(cfg.blocks)
        try:
            packed = _x3.split_target(name) if getattr(cfg, "experts_format", None) == "exl3" else None
            if packed is not None and packed[1] is not None and not _EXL3_EXPERT.search(name):
                name = packed[0]                   # formhp-422b-1222: a part of a packed dense projection is that projection's tensor
            a = map_checkpoint_name(name, cfg.blocks, self._sub_index)
        except Exception:  # noqa: BLE001 -- a name the plan does not know: the load itself names it
            return None
        return a

    def _exl3_expert(self, name: str):
        """formhp-422b-1222: (kind, MoE ordinal, expert, "up" | "down", part) of a routed expert's EXL3 tensor, else None."""
        from flliper.srt.model_loader.exl3_dense import match_expert

        if not hasattr(self, "_exl3_ordinals"):
            self._exl3_ordinals = {int(self.model.blocks[str(b)].spec.mixer_sublayer): o for b, o in self.ordinal_of_block.items()}
        return match_expert(name, self._exl3_ordinals)

    def weight_name_needed(self, name: str) -> bool:
        """Loader seam (before a tensor is read): under Form B a rank reads its own tier's experts, the host also the trunk."""
        if getattr(self, "formb_role", None) is None:
            return True
        if getattr(getattr(self, "config", None), "experts_format", None) == "exl3":
            packed = _x3.split_target(name)
            if packed is not None and packed[1] is None:
                return False                       # the codebook marker: no data
            hit = self._exl3_expert(name)
            if hit is not None:
                from flliper.srt.formhp_construct import expert_slot_for_load

                return _tier_experts_via_loader() and expert_slot_for_load(hit[1], hit[2]) is not None
        a = self._formb_assignment(name)
        if a is None:
            return True
        if a.kind == KIND_FP8_SCALE and _mx.part_on("qat"):
            # nemochonk-1220: the MXFP8 projections are packed under the release's scales; mx3: the text model's release projections
            # are the "qat" part -- switched off, their scales are not read (as before MXFP8)
            return self.formb_role == "host"
        if a.kind != KIND_PARAM:
            return False                           # MTP / vision / QAT scales: nothing of this stage reads them
        if a.expert is None or a.target.rsplit(".", 1)[-1] not in _TIER_FIELD:
            return self.formb_role == "host"
        if not _tier_experts_via_loader():
            return False                           # a 1cat card (V100): its library reads this tier's experts itself (formhp_construct.finish_tier_modules)
        from flliper.srt.formhp_construct import expert_slot_for_load

        block = int(a.target.split(".")[1])
        return expert_slot_for_load(self.ordinal_of_block[block], int(a.expert)) is not None

    def _load_weights_formb(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> None:
        from flliper.srt.formhp_construct import expert_places_for_load, expert_slot_for_load

        host = self.formb_role == "host"
        placed = 0
        # nemochonk-1220 (v100 S1): on a card whose profile reads its experts through its own library (kernel_lib 1cat: the V100 world member) the tier modules
        # have NO expert fields (OneCatTierMoEMethod) -- the loader places nothing there, the library loads them after load_model (finish_tier_modules)
        via_loader = _tier_experts_via_loader()
        exl3 = getattr(self.config, "experts_format", None) == "exl3"
        from flliper.srt.layers.quantization.exl3 import load_expert_tensor

        per_expert = 6 if exl3 else 4                       # two matrices x (trellis, suh, svh) | (codes, scales)

        def dense():
            nonlocal placed
            for name, t in weights:
                hit = self._exl3_expert(name) if exl3 else None
                if hit is not None:
                    slot = expert_slot_for_load(hit[1], hit[2]) if via_loader else None
                    if slot is not None:
                        load_expert_tensor(getattr(self.tiers[hit[1]], ("w13_" if hit[3] == "up" else "w2_") + hit[4]), t, name,
                                           "w1" if hit[3] == "up" else "w2", int(slot))
                        placed += 1
                    continue
                a = self._formb_assignment(name)
                field = a.target.rsplit(".", 1)[-1] if (a is not None and a.kind == KIND_PARAM and a.expert is not None) else None
                if field not in _TIER_FIELD:
                    if host:
                        yield name, t
                    continue
                if not via_loader:
                    continue
                o = self.ordinal_of_block[int(a.target.split(".")[1])]
                slot = expert_slot_for_load(o, int(a.expert))
                if slot is None:
                    continue
                dst = getattr(self.tiers[o], _TIER_FIELD[field]).data[int(slot)]
                if tuple(t.shape) != tuple(dst.shape) or t.dtype != dst.dtype:
                    raise ValueError(f"{name} -> tier {o} slot {slot} {_TIER_FIELD[field]}: {tuple(t.shape)} {t.dtype} against "
                                     f"{tuple(dst.shape)} {dst.dtype}")
                dst.copy_(t)
                placed += 1

        counts = load_checkpoint(self.model, dense(), strict=False)
        # the plan's PLACES of this rank (nemochonk-1219 (e11): a tier module may hold one row more per layer -- the buffer swap's
        # buffer row, which nobody loads)
        want = per_expert * sum(expert_places_for_load(o, int(t.num_local_experts)) for o, t in enumerate(self.tiers)) if via_loader else 0
        if placed != want:
            raise ValueError(f"ML5 Form B {self.formb_role}: {placed} expert tensors placed, the plan gave the tier modules {want} "
                             f"({per_expert * sum(int(t.num_local_experts) for t in self.tiers)} with their unloaded rows)")
        if host:
            missing = [n for n, par in self.model.named_parameters() if par.device.type == "meta"]
            if missing:
                raise ValueError(f"ML5 Form B host: {len(missing)} trunk parameter(s) still on meta, first: {missing[:4]}")
        logger.info("ML5 Form B %s checkpoint: trunk %s, expert tensors placed %d", self.formb_role, counts, placed)
        if host and _mx.on():
            self._mx_selftest()
        elif host:
            logger.info("ML5-MXFP8 SELFTEST off (FLLIPER_ML5_MXFP8=0, %s)", _mx.parts_line())
        if host and self.home.type == "cuda":
            _glue_boot_check(lambda: glue_selftest(self.home, model=self.model))
            if SDSA_TOPK and INDEX_KERNEL not in ("0", "fast"):
                # nemochonk-1221 (d): the indexer's fused top-k against its exact reference before a request is served (a difference stops)
                from flliper.kernels.ops.elementwise import sdsa_topk as _sdsa

                logger.info("SDSA-TOPK SELFTEST OK %s; %s", _sdsa.selftest(self.home), _sdsa.SELECTION_NOTE)
            mixer = next((b.mixer for b in self.model.blocks.values() if isinstance(getattr(b, "mixer", None), SparseMQAMixer)), None)
            if mixer is not None:
                # v100 mixer: the split rows attention and the persistent indexer scores against their one-program / tile
                # launches on THIS card, at the model's geometry, before a request is served (a difference turns them off, named). Their bytes are
                # booked BEFORE they allocate (the distributor's scope; the two run one after the other: the larger of the two)
                from flliper.kernels.ops.attention import dsa_index_score as _dsi
                from flliper.srt import formhp_vram_ledger as _fvl
                from flliper.srt.layers.attention.qsa import sparse_attn as _qsa_sa
                from flliper.srt.mem_cache import sparse_mqa_kv_pool as _smqa

                idx_on = bool(SDSA_TOPK and INDEX_KERNEL not in ("0", "fast"))
                sms = int(torch.cuda.get_device_properties(self.home).multi_processor_count)
                topk, fp8 = int(mixer.indexer.topk), bool(_smqa.index_fp8_on())
                need = max(_qsa_sa.split_attend_selftest_bytes(int(mixer.heads), int(mixer.hd), topk, _smqa.KV_ROW_ALIGN, sms),
                           _dsi.persistent_selftest_bytes(int(mixer.indexer.heads), int(mixer.indexer.dim), fp8, topk, sms) if idx_on else 0)
                gdp = next((b.mixer for b in self.model.blocks.values() if isinstance(getattr(b, "mixer", None), GDPMixer)), None)
                if gdp is not None:
                    # v100 (7a): the GDP delta kernel in Basalt's tile (a warp a value row) against fla's tile at the model's geometry
                    from flliper.kernels.ops.mamba import gdp_step as _gs

                    with _fvl.scope("GDP delta tiles selftest (two tiles, decode + verify states)", 48.0):
                        _dt_txt = _gs.delta_tiles_selftest(self.home, int(gdp.h), int(gdp.kd), int(gdp.vd), int(gdp.r))
                        (logger.error if _gs._OFF else logger.info)("GDP-DELTA-TILES SELFTEST %s %s", "FAILED" if _gs._OFF else "OK", _dt_txt)
                    if gdp.x3_in is not None and GDP_FUSED:
                        # v100-1224: the packed mixers' decode step through the three kernels, against float64 and beside the chain
                        if gdp_packed_on():
                            with _fvl.scope("GDP packed step selftest (8 rows, both forms and float64)", 96.0):
                                # the one launch's tables of every mixer: before anything is recorded
                                _one_n = sum(int(b.mixer.x3_in.prepare()) for b in self.model.blocks.values() if getattr(getattr(b, "mixer", None), "x3_in", None) is not None)
                                _one_txt = _x3.one_start_check(gdp.x3_in)
                                _pk_txt = gdp_packed_selftest(gdp, self.home)
                            if _x3._ONE_OFF[0] is not None:
                                logger.error("GDP-PACKED ONE-START SELFTEST FAILED %s: a launch each", _one_txt)
                            else:
                                logger.info("GDP-PACKED ONE-START %s %s; %d mixers", "SELFTEST OK" if _one_n else "off:", _one_txt, _one_n)
                            logger.info("GDP-PACKED %s %s", "SELFTEST OK" if gdp_packed_on() else "OFF (the chain of single operations)", _pk_txt)
                        else:
                            logger.info("GDP-PACKED off: FLLIPER_ML5_GDP_PACKED=0 (the chain of single operations between a packed mixer's products)")
                    # v100 2a: the prefill's fused in-projection against the six products on the card (512 rows: ~40 MiB, booked)
                    with _fvl.scope("GDP fused in-projection selftest (512 rows, both forms)", 48.0):
                        _boot_check("GDP-IN-FUSED", lambda: gdp_in_fused_selftest(gdp, self.home), "a prefill's in-projection stays the six products (as FLLIPER_ML5_GDP_IN_FUSED=0)")
                    # v100 2b: Basalt's prompt kernels (built here: the JIT module of the card's architecture) against the FP32 step
                    # rule and today's expansion + fla at the model's geometry (384 rows: ~40 MiB with fla's chunks, booked)
                    from flliper.srt import formhp_pf_overlap as _pfo_t

                    _pfo_t.turn_cut_off("the snapshot's self-test did not run on this boot's GDP kernels")      # until it did, below
                    why = gdp_prompt_checks(gdp, self.home)
                    if why is not None:
                        logger.info("GDP-PROMPT-SCAN off: %s (the prefill keeps the expansion + fla)", why)
                with _fvl.scope("ML5 mixer selftest (split attend + persistent index scores)", need / float(1 << 20)):
                    _boot_check("ML5-SPLIT-ATTEND", lambda: _qsa_sa.split_attend_selftest(
                        self.home, int(mixer.heads), int(mixer.hd), topk, _smqa.KV_ROW_ALIGN), "a row's keys stay with one program, as in every wide prefill", off=_qsa_sa.split_off)
                    if idx_on:
                        _ps_txt = _dsi.persistent_selftest(self.home, int(mixer.indexer.heads), int(mixer.indexer.dim), fp8, topk=topk)
                        if _dsi.persistent_off_why() is None:
                            logger.info("ML5-INDEX-PERSIST SELFTEST OK %s; booked %.1f MiB", _ps_txt, need / float(1 << 20))
                        else:
                            logger.error("ML5-INDEX-PERSIST SELFTEST FAILED %s -- the decode scores with the tile launch (neither this one nor the shared key tile, "
                                         "FLLIPER_ML5_INDEX_ROWS), the boot goes on", _ps_txt)
                if idx_on and _dsi.rows_kernel_on():
                    # nemochonk-1222: a request's rows share their key tiles in the decode's score launch (Basalt's idx_scores_decode_stage); judged here, before
                    # the first recording takes it
                    rb = _dsi.rows_selftest_bytes(int(mixer.indexer.dim), fp8, topk)
                    with _fvl.scope("ML5 index rows selftest (keys of 430k positions, two launches)", rb / float(1 << 20)):
                        _rows_txt = _dsi.rows_selftest(self.home, int(mixer.indexer.heads), int(mixer.indexer.dim), fp8, topk=topk)
                    if _dsi.rows_kernel_on():
                        logger.info("ML5-INDEX-ROWS SELFTEST OK %s; booked %.1f MiB", _rows_txt, rb / float(1 << 20))
                    else:
                        logger.error("ML5-INDEX-ROWS SELFTEST FAILED %s: the decode keeps today's score launch (a key tile a row)", _rows_txt)
                tile_why = None if INDEX_KERNEL not in ("0", "fast") else f"index kernel {INDEX_KERNEL!r}"
                if tile_why is None and not fp8:
                    tile_why = "bf16 index keys"
                if tile_why is None and not _dsi.score_tile_on(self.home):
                    tile_why = "FLLIPER_ML5_INDEX_TILE=0 or no FP8 MMA on this card"
                if tile_why is None:
                    # v100 (2): the prefill's FP8 score tile (Basalt's idx_prepare + idx_scores) against its exact rule; the moved top-k
                    # picks against today's bf16 queries named
                    tb = _dsi.tile_selftest_bytes(int(mixer.indexer.heads), int(mixer.indexer.dim))
                    with _fvl.scope("ML5 index tile selftest (FP8 queries x FP8 keys, 32 rows x 128 keys)", tb / float(1 << 20)):
                        if not _boot_check("ML5-INDEX-TILE", lambda: _dsi.tile_selftest(self.home, int(mixer.indexer.heads), int(mixer.indexer.dim), topk=topk),
                                           "the prefill scores with bf16 queries (dsa_index_scores, as FLLIPER_ML5_INDEX_TILE=0), checked with the steps below",
                                           off=_dsi.tile_off, tail=f"; booked {tb / float(1 << 20):.1f} MiB"):
                            tile_why = "its self-test failed"
                else:
                    logger.info("ML5-INDEX-TILE off: %s (the prefill scores with bf16 queries, dsa_index_scores)", tile_why)
                # nemochonk-1222 (v100 d1): the prefill indexer's persistent score buffer. The planner books it as a named host item at load
                # (dsa_index_score.INDEX_SCORE_ITEM) and it is made HERE,
                # at load. Then the card checks that its step size moves no pick against 128-row steps: a moved pick is allowed only at a
                # k-th-score tie of the tolerance contract, anything else turns the buffer off, named.
                sc_mib, wk_mib, sc_why = _dsi.index_score_buffer_split()
                if sc_mib > 0 and idx_on:
                    index_score_buffer_make(self.home, sc_mib)
                    sb = _dsi.step_selftest_bytes(int(mixer.indexer.heads), int(mixer.indexer.dim), topk)
                    sbuf = index_score_buffer_acquire(self.home)      # held like a prefill holds it: the first one after waits for the check
                    try:
                        with _fvl.scope("ML5 index step selftest (the persistent score buffer against 128-row steps)", sb / float(1 << 20)):
                            _st_txt = _dsi.step_selftest(self.home, int(mixer.indexer.heads), int(mixer.indexer.dim), topk, sbuf, tile=tile_why is None, fp8=fp8)
                    finally:
                        index_score_buffer_release(self.home)
                    del sbuf
                    if _dsi.step_off_why() is None:
                        logger.info("ML5-INDEX-STEP SELFTEST OK %s; the buffer is the named host item '%s' (%d MiB, phase %s); booked %.1f MiB for the check",
                                    _st_txt, _dsi.INDEX_SCORE_ITEM, sc_mib, _dsi.INDEX_SCORE_PHASE, sb / float(1 << 20))
                    else:
                        index_score_buffer_drop(self.home)
                        logger.error("ML5-INDEX-STEP SELFTEST FAILED %s -- the prefill steps allocate their scores as before (at most %d rows a step, as "
                                     "FLLIPER_ML5_INDEX_SCORE_MIB=0), the buffer of %d MiB is given back, the boot goes on", _st_txt, _dsi.STEP_BEFORE_ROWS, sc_mib)
                else:
                    logger.info("ML5-INDEX-STEP off: %s (the prefill steps allocate their scores, %d rows a step)",
                                sc_why if sc_mib <= 0 else "no score kernel with the SDSA top-k", int(mixer.query_chunk))
                # nemochonk-1223 (v100): flashinfer's finished top-k kernels -- CUB for the recorded passes, the radix kernel for the prefill's steps. Their buffers are
                # part of the same booked item; they are made and checked here, before the first recording takes a kernel, in the score buffer (or in one of the check's own)
                if idx_on and wk_mib > 0:
                    from flliper.kernels.ops.elementwise import topk_flashinfer as _tfi

                    wide = 1 << 20                                             # the model's context length: the page table's width a recorded pass scores
                    fl_n, tbuf = _tfi.selftest_floats(wide), index_score_buffer_acquire(self.home)
                    own = tbuf is None or int(tbuf.numel()) < fl_n
                    with _fvl.scope("ML5 flashinfer top-k selftest (radix steps, CUB recorded over the table's width)",
                                    (_tfi.selftest_bytes(topk) + (4 * fl_n if own else 0)) / float(1 << 20)):
                        try:
                            tbuf = torch.empty(fl_n, dtype=torch.float32, device=self.home) if own else tbuf
                            _boot_check(_tfi.NAME, lambda: _tfi.arm(self.home, tbuf, wide, topk), "the SDSA kernel takes every top-k (as FLLIPER_ML5_TOPK_FLASHINFER=0)", off=_tfi.off)
                        finally:
                            index_score_buffer_release(self.home)
                    del tbuf
                else:
                    logger.info("ML5-TOPK-FLASHINFER off: %s", "FLLIPER_ML5_TOPK_FLASHINFER=0" if idx_on else "no score kernel with the SDSA top-k")

    def _mx_selftest(self) -> None:
        """nemochonk-1220: the card's MXFP8 product of five representative projections (head, the GDP input projection, SDSA q, a dense
        w1, a shared expert w2) against the arithmetic their activations name (ml5_mxfp8.selftest: W8A16 -- the decided BF16 activations --
        against the BF16 rows x the dequantised weight; W8A8 under the named switch against Basalt's) -- one line.
        nemochonk-1222 (v100 W8A16): first the prefill's unpack scratch is made -- the named host item the planner booked
        (ml5_mxfp8.W16_SCRATCH_ITEM, phase load; formhp_construct.ml5_w16_scratch_item) by the same rule from the same declared projections
        (ml5_mxfp8.w16_scratch_bytes over every MXFP8 projection but the head) -- before the selftest measures what IT leaves."""
        views, names, shapes, w16_all = [], set(), [], []
        for n, p in self.model.named_parameters():
            v = getattr(p, "mx", None)
            key = n.rsplit(".", 1)[-1]
            if v is not None and key != "lm_head":
                shapes.append((int(v.n), int(v.k)))
            if v is not None and v.act != "e4m3":
                w16_all.append((int(v.n), int(v.k)))
            if v is None or key in names or key not in ("lm_head", "wq", "w1", "shared_w2"):
                continue
            names.add(key)
            views.append(v)
        g = next((b.mixer for b in self.model.blocks.values() if isinstance(getattr(b.mixer, "w_in", None), _mx.MxCat)), None)
        if g is not None:
            views.append(g.w_in.mx)
        if not views:
            logger.info("ML5-MXFP8 SELFTEST none (no MXFP8 projection on the host; %s)", _mx.parts_line())
            return
        dev = views[0].codes.device
        w16_b, w16_why = _mx.w16_scratch_bytes(shapes)
        if w16_b > 0:
            _mx.w16_scratch_make(dev, w16_b)
            logger.info("ML5-W8A16 SCRATCH made %d MiB on %s: the named host item '%s' (phase %s); %s", w16_b >> 20, dev,
                        _mx.W16_SCRATCH_ITEM, _mx.W16_SCRATCH_PHASE, w16_why)
        else:
            logger.info("ML5-W8A16 SCRATCH none: %s", w16_why)
        if w16_all and _mx.decode_kernel() == "gemv":
            # nemochonk-1222 (main): the decode GEMV's split-K workspaces -- the named host
            # item the planner booked (ml5_mxfp8.W16_SK_ITEM; formhp_construct.ml5_w16_sk_item, the same rule over the same declared shapes)
            from flliper.kernels.ops.gemm import ml5_w8a16 as _w16

            made = _w16.sk_make(dev, w16_all)
            logger.info("ML5-W8A16 GEMV WORKSPACES made %.2f MiB on %s (%d split-K keys): the named host item '%s' (phase %s)", made / 2**20,
                        dev, len(_w16.sk_keys(w16_all)), _mx.W16_SK_ITEM, _mx.W16_SCRATCH_PHASE)
        before = _card_footprint(dev)
        res = _mx.selftest(views)
        after = _card_footprint(dev)
        logger.info("ML5-MXFP8 SELFTEST OK %s %s%s%s", _mx.parts_line(), _mx.selftest_text(res),
                    _card_footprint_text(before, after), _note_selftest_workspace(before, after))
        if dev.type == "cuda" and _mx.any_act("bf16"):
            # nemochonk-1222 (main): every tile configuration the decode window launches, built here
            every = [p.mx for p in self.model.parameters() if getattr(p, "mx", None) is not None] + [v for v in views if v not in
                                                                                                    [p.mx for p in self.model.parameters()
                                                                                                     if getattr(p, "mx", None) is not None]]
            logger.info("ML5-W8A16 COMPILE PROBE OK %s", _mx.compile_probe(every))
            # nemochonk-1222 (condition 3): what an FP16 partial sum of the prefill can reach, projection by projection
            logger.info("ML5-F16 PREFILL %s", _mx.f16_boot_text(every))

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        if getattr(self, "formb_role", None) is not None:
            return self._load_weights_formb(weights)
        counts = load_checkpoint(self.model, weights)
        logger.info("ML5 checkpoint: %s", counts)
        for b in sorted(self.expert_plan):
            moe = self.model.blocks[str(b)].moe
            staging = self.home if moe.experts_w1_packed.device != self.home else None
            (moe.prepare_fused if self.experts_impl == "fused" else moe.prepare_marlin)(staging=staging)
        logger.info("ML5 routed experts: %s", self.experts_impl)
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            logger.info("ML5 cuda:%d after the load: allocated %d MiB, free %d of %d MiB", i,
                        torch.cuda.memory_allocated(i) >> 20, free >> 20, total >> 20)

    @property
    def runtime_kv_layers(self) -> Optional[int]:
        """Layers the runtime's K/V pool keeps for this model (model_runner). With the state in the model's own buffers it reads
        nothing from that pool: ONE layer (the allocator's token slots stay: the scheduler counts in them). Under the pool path
        (None) the runtime sizes its pools itself: they hold the state."""
        return None if getattr(self, "pool_state", False) else 1

    def get_embed_and_head(self):
        """(embedding table, head weight): the MTP drafter shares both (``EagleDraftWorker.init_lm_head``)."""
        return self.model.embed_tokens, self.lm_head.weight

    # -- images (nemochonk-1219, f2) -------------------------------------------------------------------------------------
    def pad_input_ids(self, input_ids: List[int], mm_inputs):
        """The [IMG] positions of every image carry that image's pad value (its content hash): the prefix tree tells two
        images apart, the same image twice shares its rows."""
        from flliper.srt.managers.mm_utils import MultiModalityDataPaddingPatternMultimodalTokens

        return MultiModalityDataPaddingPatternMultimodalTokens().pad_input_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items):
        """No tower is resident: an image's rows come from the Form B vision lease (``precomputed_embeddings``, attached
        before the admission). Reached only when a request got here without them -- named, never a silent zero image."""
        raise RuntimeError(
            "MistralLarge5ForCausalLM: an image reached the forward without its rows -- this model keeps no vision tower on "
            "the card; the Form B vision lease (FLLIPER_FORMHP_VISION=lease) encodes an image before the request is admitted")

    def _image_embeds(self, input_ids: torch.Tensor, forward_batch) -> Optional[torch.Tensor]:
        """The embedding rows [T, D] of a pass that carries images: the token embeddings with the images' rows at their [IMG]
        positions (``mm_utils.general_mm_embed_routine``: the runtime's own routine, chunked prefill included). None for a
        pass without images -- the body then looks its tokens up itself, the form a prefill graph captured."""
        contains = getattr(forward_batch, "contains_mm_inputs", None)
        if contains is None or not contains():
            return None
        from flliper.srt.managers.mm_utils import general_mm_embed_routine

        # NOTE: the routine clamps ``input_ids`` IN PLACE to the vocabulary (the pad values at the image positions become
        # the last id) -- wanted: the logits processor reads the same tensor after this, and a pad value must never
        # index the vocabulary there (input-token logprobs).

        if getattr(self, "_embed_only", None) is None:
            self._embed_only = _EmbedOnly(self.model.embed_tokens)
        return general_mm_embed_routine(input_ids=input_ids, forward_batch=forward_batch, language_model=self._embed_only,
                                        multimodal_model=self)

    def _slot_state(self, forward_batch=None) -> Optional[SlotState]:
        """The static state (default), or None = the per-slot dict state (``FLLIPER_ML5_STATE=dict``, the comparison path).
        The buffers are allocated ONCE for every request slot of the runtime's pool: a captured graph holds their addresses."""
        st = getattr(self, "_static", False)
        if st is not False:
            return st
        mode = state_mode()
        if mode not in ("static", "dict"):
            raise ValueError(f"FLLIPER_ML5_STATE={mode!r}: the model's own state is 'static' or 'dict'")
        st = None
        if mode == "static":
            ctx = state_ctx_rows(self.config)
            st = SlotState(self.model, ctx, self.home, _spec_width())
            per = st.bytes_per_slot() >> 20
            if per > STATIC_STATE_MAX_MIB:
                logger.warning("ML5 state: static buffers would take %d MiB a slot at context %d -- keeping the dict state "
                               "(K/V in the runtime's pools is the form for this context)", per, ctx)
                st = None
            else:
                n_slots = _request_slots(forward_batch)
                st.ensure(n_slots)
                logger.info("ML5 state: static buffers, context %d rows a slot, %d MiB a slot, %d slots (allocated once), verify "
                            "pass %d tokens, GDP mixers %s", ctx, per, n_slots, st.spec_w,
                            "FUSED (3 kernels a block, FLLIPER_ML5_GDP_FUSED)" if st.fused else "torch path")
        self._static = st
        return st

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, forward_batch, inputs_embeds=None, **kwargs):
        if self.pool_state:
            # every mode (prefill, decode, verify) and any number of requests: the rows of the pass through the blocks, the
            # sequence state read and written in the runtime's pools by the hybrid attention backend
            from flliper.srt.model_executor.forward_context import get_attn_backend

            backend = get_attn_backend()
            if not getattr(self, "_pool_backend_ok", False):
                full = getattr(backend, "full_attn_backend", None)
                if getattr(backend, "linear_attn_backend", None) is None or not hasattr(full, "_streamed"):
                    raise RuntimeError(
                        "MistralLarge5ForCausalLM (FLLIPER_ML5_STATE=pool): the runtime's attention backend is "
                        f"{type(backend).__name__} over {type(full).__name__} -- the pool path needs the hybrid backend of the GDP "
                        "state backend and the sparse-MQA backend: start with --attention-backend sparse_mqa (or "
                        "FLLIPER_ML5_STATE=static for the model's own buffers)")
                self._pool_backend_ok = True
            _mm = getattr(forward_batch, "contains_mm_inputs", None)
            if _mm is None or not _mm():
                # the body through the layer model's forward: a prefill-graph replay puts the captured body in its place
                hidden = self.model.forward(input_ids, positions, forward_batch, None)
            else:
                # a pass that carries images hands the body its embedding rows (token rows + the images' rows), composed
                # inside the body's own scope; such a pass never replays a graph (the prefill runner's rule: mm inputs ->
                # eager), so the captured body stays the text body
                hidden = self.model.forward(input_ids, positions, forward_batch,
                                            lambda: self._image_embeds(input_ids, forward_batch))
            if os.environ.get("FLLIPER_ML5_LOGIT_TAP", "0") not in ("", "0"):
                from flliper.srt import ml5_logit_tap as _tapf          # a measuring mode (nemochonk-1222), only for the rids it names

                _tapf.take(hidden, positions, forward_batch)
            _answers.rows(hidden, forward_batch)     # FORMHP-WRONG-READ: every row of the pass, in front of the logits
            return self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)
        _mm = getattr(forward_batch, "contains_mm_inputs", None)
        if _mm is not None and _mm():
            raise RuntimeError("MistralLarge5ForCausalLM: images are served on the pool path (FLLIPER_ML5_STATE=pool, the "
                               "default); the model's own buffers (static / dict) are the text comparison path")
        st = self._slot_state(forward_batch)
        if forward_batch.forward_mode.is_target_verify():
            # W speculative tokens of each request (a draft chain: the last verified token + the drafts). How many of the
            # slot's PREVIOUS pass were accepted is read off the positions: this pass starts where the accepted ones end.
            if st is None or not st.spec_w:
                raise RuntimeError("MistralLarge5ForCausalLM: a verify pass needs the static state with a verify width "
                                   "(FLLIPER_ML5_STATE=static and --speculative-num-draft-tokens)")
            slots_t = forward_batch.req_pool_indices.to(torch.int64)
            b_n = slots_t.shape[0]
            w = input_ids.shape[0] // b_n
            if w * b_n != input_ids.shape[0] or w > st.spec_w:
                raise RuntimeError(f"MistralLarge5ForCausalLM: verify pass of {input_ids.shape[0]} rows for {b_n} requests, the "
                                   f"state was allocated for {st.spec_w} tokens a pass")
            pos = positions.to(torch.int64).reshape(b_n, w)
            acc = (pos[:, 0] - st.lens.index_select(0, slots_t)).clamp(0, st.spec_w)
            st.lens.index_copy_(0, slots_t, pos[:, 0])
            verify = (acc, w, slots_t.repeat_interleave(w), pos.reshape(-1))
            streams = self.model.embed(input_ids)
            for i in self.model.block_ids:
                streams = self.model.blocks[str(i)](streams, slot_state=st, slots=slots_t, block=i, verify=verify)
            st.flip(slots_t)
            return self.logits_processor(input_ids, self.model.final_hidden(streams), self.lm_head, forward_batch)
        if forward_batch.forward_mode.is_decode() and st is not None:
            # ONE token of each request, the states by index in the static buffers: no value becomes a Python number here
            slots_t = forward_batch.req_pool_indices.to(torch.int64)
            streams = self.model.embed(input_ids)
            for i in self.model.block_ids:
                streams = self.model.blocks[str(i)](streams, slot_state=st, slots=slots_t, block=i)
            st.lens.index_add_(0, slots_t, torch.ones_like(slots_t))
            return self.logits_processor(input_ids, self.model.final_hidden(streams), self.lm_head, forward_batch)
        slots = [int(x) for x in forward_batch.req_pool_indices.tolist()]
        if forward_batch.forward_mode.is_decode():
            lens, fresh = [1] * len(slots), [False] * len(slots)
        else:
            lens = [int(x) for x in forward_batch.extend_seq_lens.tolist()]
            prefix = getattr(forward_batch, "extend_prefix_lens_cpu", None)
            if prefix is None:
                prefix = forward_batch.extend_prefix_lens.tolist()
            fresh = [int(x) == 0 for x in prefix]
        if st is not None and max(slots) >= st.slots:
            raise RuntimeError(f"MistralLarge5ForCausalLM: request slot {max(slots)} outside the {st.slots} slots the static state "
                               "was allocated for (the runtime's request pool is larger than it reported)")
        hidden, off = [], 0
        for slot, n, new in zip(slots, lens, fresh):
            first = int(positions[off])
            if st is not None:
                if new:
                    st.reset(slot)
                have = int(st.lens[slot])
                state = st.dicts(slot)
            else:
                if new:
                    self._states[slot], self._rows[slot] = self.model.new_state(), 0
                state, have = self._states.get(slot), self._rows.get(slot)
            if state is None or first != have:
                raise RuntimeError(
                    f"MistralLarge5ForCausalLM: request slot {slot} continues at position {first}, the state kept here holds "
                    f"{have} rows -- a prefix was taken from the runtime's cache (this stage keeps its own "
                    "state: start with --disable-radix-cache)")
            streams = self.model.run_blocks(self.model.embed(input_ids[off:off + n]), state)
            hidden.append(self.model.final_hidden(streams))
            if st is not None:
                st.store(slot, state, n)
            else:
                self._rows[slot] += n
            off += n
        return self.logits_processor(input_ids, hidden[0] if len(hidden) == 1 else torch.cat(hidden, 0), self.lm_head,
                                     forward_batch)


def ring_mix(mixer: "SparseMQAMixer", x: torch.Tensor, positions: torch.Tensor, forward_batch: Any, ring_mod: Any) -> torch.Tensor:
    """nemochonk-1220 (k33): the MTP block's attention on the drafter's ring (``speculative.formhp_mtp_ring.attend``): the block's own
    projections -- q = x wq [T, H x hd], k = x wk, v = x wv [T, hd] (one K/V head; Mistral's sparse MQA has no positions, nothing
    rotates) -- the ring writes the K/V cells of the rows' (seat, position) and attends densely over the window, scale hd^-0.5; out wo."""
    q = F.linear(x, mixer.wq)
    k = F.linear(x, mixer.wk)
    v = F.linear(x, mixer.wv)
    o = ring_mod.attend(q, k, v, positions, forward_batch, int(mixer.heads), 1, int(mixer.hd), float(mixer.hd) ** -0.5)
    return F.linear(o.to(x.dtype), mixer.wo)


#: nemochonk-422b-1225: a file of the MTP head's routed experts in EXL3 (werkzeug/mtp_quantisieren.py: ``experts.<e>.w1|w2.trellis|suh|svh``, metadata ``codebook``), instead of the checkpoint's MXFP4
MTP_EXL3_ENV = "FLLIPER_ML5_MTP_EXL3"


def mtp_experts_from_exl3(moe: LatentShortcutMoE, path: str, home: torch.device) -> int:
    """The head's routed experts out of ``path`` as an arena block on ``home``; the checkpoint's leave the host. The file may hold a part of them: ``x3_slot`` [E] names an expert's slot, -1 = none. The target
    checks every proposal, so a missing or coarser expert costs acceptance, never a token. -> experts held."""
    from safetensors import safe_open

    from flliper.srt import formhp_mtp_cache as _mc
    from flliper.srt.expfmt.kernel_impl import exl3_arena as _xa

    with safe_open(path, "pt", device="cpu") as f:
        cb = (f.metadata() or {}).get("codebook", "mul1")
        have = sorted({int(k.split(".")[1]) for k in f.keys() if k.startswith("experts.")})
        if not have or have[-1] >= int(moe.num_experts):
            raise ValueError(f"{path}: experts {have[:1]}..{have[-1:]} for a head of {moe.num_experts}")
        in_file, use = have, _mc.saved_ranking(int(moe.num_experts))
        have = _mc.choose(in_file, _mc.keep_of(len(in_file)), use)
        get = lambda e, m, x: f.get_tensor(f"experts.{e}.{m}.{x}")  # noqa: E731
        t1, t2, s1 = get(have[0], "w1", "trellis"), get(have[0], "w2", "trellis"), get(have[0], "w1", "svh")
        block = _xa.empty_block(len(have), int(t2.shape[1]) * 16, int(s1.shape[0]), _xa.rate_of(t1.shape[-1]), _xa.rate_of(t2.shape[-1]), cb, device=home, shards=1)
        for i, e in enumerate(have):
            for dst, m, x in ((block.w13[i, 0], "w1", "trellis"), (block.su13[i, 0], "w1", "suh"), (block.sv13[i, 0], "w1", "svh"), (block.w2[i], "w2", "trellis"), (block.su2[i], "w2", "suh"),
                              (block.sv2[i], "w2", "svh")):
                src = get(e, m, x)
                if tuple(src.shape) != tuple(dst.shape) or src.dtype != dst.dtype:
                    raise ValueError(f"{path}: experts.{e}.{m}.{x} {tuple(src.shape)} {src.dtype} against {tuple(dst.shape)} {dst.dtype}")
                dst.copy_(src)
    if (block.hidden, block.inter) != (int(moe.experts_w2_packed.shape[1]), int(moe.experts_w1_packed.shape[1])):
        raise ValueError(f"{path}: experts {block.hidden} -> {block.inter}")
    for n in ("experts_w1_packed", "experts_w2_packed", "experts_w1_scale", "experts_w2_scale"):
        setattr(moe, n, nn.Parameter(torch.empty(0, dtype=torch.uint8), requires_grad=False))
    moe.marlin, moe.experts_x3 = None, block
    if len(have) < int(moe.num_experts):
        slot = torch.full((int(moe.num_experts),), -1, dtype=torch.int64)
        slot[torch.tensor(have, dtype=torch.int64)] = torch.arange(len(have), dtype=torch.int64)
        moe.__dict__["x3_slot"] = slot.to(home)
        if len(have) < len(in_file):
            fields = (("w1", "trellis"), ("w1", "suh"), ("w1", "svh"), ("w2", "trellis"), ("w2", "suh"), ("w2", "svh"))

            def read(e: int) -> list:
                with safe_open(path, "pt", device="cpu") as fh:
                    got = [fh.get_tensor(f"experts.{e}.{m}.{x}") for m, x in fields]
                return [_mc.on_host(t, home.type == "cuda") for t in got]

            def write(i: int, ts: list) -> None:
                for dst, src in zip((block.w13[i, 0], block.su13[i, 0], block.sv13[i, 0], block.w2[i], block.su2[i], block.sv2[i]), ts):
                    dst.copy_(src, non_blocking=True)

            moe.__dict__["x3_cache"] = _mc.MtpCache(int(moe.num_experts), have, in_file, moe.__dict__["x3_slot"], read, write, use)
    logger.info("ML5 MTP EXPERTS EXL3 %s: %d of %d experts at %s / %s bits, %.0f MiB on %s (%s unset = the checkpoint's MXFP4)", path, len(have), int(moe.num_experts), block.k13, block.k2,
                block.nbytes() / 2**20, home, MTP_EXL3_ENV)
    return len(have)


class MistralLarge5MTP(nn.Module):
    """Serving entry of the MTP drafter (``--speculative-algorithm NEXTN``, chain, top-k 1; ``EAGLEWorkerV2``): the checkpoint's
    :class:`MistralLarge5MTPHead` with the target's embedding and lm_head, on the server's card (a draft-solo SHADOW rank
    builds it on ``meta``, loads nothing and never runs it).

    Rows. The head's K/V and indexer rows live here, per request slot, addressed by the row's POSITION (``KV`` [slots * ctx,
    2 hd], ``IK`` [slots * ctx, index dim]); row p of a sequence is (hidden of position p, embedding of token p + 1):
    * EXTEND (after the target's prefill): the request's rows [prefix, prefix + n) with the target's hidden states, the
      sequence form;
    * DRAFT_EXTEND_V2 (after a verify pass): W rows a request from the pass's first position with the target's verify hidden
      states -- the rows of the accepted tokens become final, the others are overwritten by the next pass;
    * DECODE (the chain's further steps): one row a request at ``positions`` with the previous step's output as the hidden --
      a speculative row the next draft extend overwrites.
    The two decode-shaped modes read / write by index with fixed shapes (CUDA graphs)."""

    @property
    def runtime_kv_layers(self) -> Optional[int]:
        """1 = the drafter's rows live here, not in the runtime's draft K/V pool; None (the pool path) = they live there."""
        return None if getattr(self, "pool_state", False) else 1

    def __init__(self, config: MistralLarge5Config, quant_config=None, prefix: str = ""):
        super().__init__()
        from flliper.srt.layers.logits_processor import LogitsProcessor

        self.config = config
        home = torch.empty(0).device                      # the loader builds the model under ``with target_device``
        self.shadow = home.type != "cuda"
        #: the head's K/V + indexer rows live in the runtime's draft K/V pool (one attention layer, the target's slots)
        self.pool_state = state_mode() == "pool"
        with torch.device("meta"):
            self.head = MistralLarge5MTPHead(config, torch.bfloat16)
        self.head.mixer.layer_id = 0                      # the draft runner's one attention layer
        if not self.pool_state:
            # the C++ round engine looks for these names on a drafter that keeps its rows itself (formhp_mtp_cxx_tail._own_rows)
            self.round_rows, self.round_row_views, self.round_buffers = self._round_rows, self._round_row_views, self._round_buffers
        if not self.shadow:
            home = torch.device("cuda", torch.cuda.current_device() if home.index is None else home.index)
            for mod in self.head.modules():
                for n, p in list(mod._parameters.items()):
                    if p is not None and p.device.type == "meta":
                        # the routed experts' checkpoint layout stays on the CPU until the repack (prepare_marlin_from_cpu)
                        dev = torch.device("cpu") if n in _TIER_FIELD else home
                        mod._parameters[n] = nn.Parameter(torch.empty(p.shape, dtype=p.dtype, device=dev), requires_grad=False)
            mx_bind(self.head, "mtp")                     # nemochonk-1220: the MTP head's MXFP8 projections (mtp_linear, SDSA, shared)
            mtp16 = [(int(p.mx.n), int(p.mx.k)) for p in self.head.parameters()
                     if getattr(p, "mx", None) is not None and p.mx.act != "e4m3"]
            if mtp16 and _mx.decode_kernel() == "gemv":
                # nemochonk-1222 (v100 W8A16): the GEMV's split-K workspaces of the MTP head's shapes not made by the host's selftest block
                # (the same booked item: the planner counts the text model's and the MTP head's declared shapes)
                from flliper.kernels.ops.gemm import ml5_w8a16 as _w16

                made = _w16.sk_make(home, mtp16)
                logger.info("ML5-W8A16 GEMV WORKSPACES (MTP head) made %.2f MiB on %s beyond the host's; the named host item '%s'",
                            made / 2**20, home, _mx.W16_SK_ITEM)
        self.home = home
        self.embed_tokens: Optional[torch.Tensor] = None
        self.lm_head: Any = None
        self.logits_processor = LogitsProcessor(config)
        self._kv: Optional[Tuple[torch.Tensor, torch.Tensor, int, int]] = None

    def weight_name_needed(self, name: str) -> bool:
        # nemochonk-1220 (MXFP8): the QAT scales are read when the head's projections are packed under them
        return name.startswith("mtp_") and (_mx.part_on("mtp") or not name.endswith(".qscale_weight")) and not self.shadow

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]], is_mtp: bool = False):
        if self.shadow:
            return
        counts = load_mtp_checkpoint(self.head, ((n, t) for n, t in weights if self.weight_name_needed(n)))
        x3_file = str(os.environ.get(MTP_EXL3_ENV, "") or "").strip()
        if x3_file:
            mtp_experts_from_exl3(self.head.moe, x3_file, self.home)
        else:
            self.head.moe.prepare_marlin_from_cpu(self.home)
        from flliper.srt import formhp_mtp_probe as _mpr

        if _mpr.on() and self.home.type == "cuda":
            self.head.moe.__dict__["probe"] = _mpr.Probe(self.head.moe.num_experts, self.home)
        size = sum(p.numel() * p.element_size() for p in self.head.parameters())
        size += sum(t.numel() * t.element_size() for t in self.head.moe.marlin.values()) if self.head.moe.marlin is not None else self.head.moe.experts_x3.nbytes()
        logger.info("ML5 MTP head on %s: %s, %d MiB (routed experts on the Marlin kernel, repacked from the CPU in chunks); MXFP8 %s, "
                    "declared mtp:%d", self.home, counts, size >> 20, _mx.parts_line(), mx_part_counts(self.head)["mtp"])
        mtp16 = [p.mx for p in self.head.parameters() if getattr(p, "mx", None) is not None]
        if mtp16 and self.home.type == "cuda":
            logger.info("ML5-F16 PREFILL (MTP head) %s", _mx.f16_boot_text(mtp16))

    # the vocabulary is the target's (EagleDraftWorker.init_lm_head): tensors, or the target's modules
    def get_embed_and_head(self):
        return self.embed_tokens, getattr(self.lm_head, "weight", None)

    def set_embed_and_head(self, embed, head) -> None:
        self.embed_tokens, self.lm_head = embed, _HeadWeight(head)

    def set_embed_and_head_modules(self, embed_module, lm_head_module) -> None:
        self.embed_tokens, self.lm_head = getattr(embed_module, "weight", embed_module), lm_head_module

    def set_lm_head_from_target(self, target_lm_head) -> None:
        self.lm_head = target_lm_head

    # ---- the C++ round engine's view of the rows (speculative/formhp_mtp_cxx_tail: self-test shadow, compare, fingerprint) ------------
    def _round_rows(self, seats: List[int], seq_lens: List[int], width: int) -> List[int]:
        """Rows of the row buffers a draft extend of ``width`` rows from each request's length writes (``seat * ctx + pos`` for
        pos in [seq_len, seq_len + width)), host-checked: a seat or position outside the buffers is dropped."""
        if self._kv is None:
            return []
        _kv, _ik, ctx, n_slots = self._kv
        out: List[int] = []
        for s, sl in zip(seats, seq_lens):
            if not (0 <= int(s) < n_slots) or int(sl) < 0:
                continue
            out.extend(int(s) * ctx + int(sl) + j for j in range(int(width)) if int(sl) + j < ctx)
        return out

    def _round_row_views(self, rows: List[int]) -> List[torch.Tensor]:
        """Row views (no gather) of the K/V and the indexer rows at ``rows``."""
        if self._kv is None:
            return []
        kv, ik = self._kv[0], self._kv[1]
        n = int(kv.shape[0])
        return [kv[r] for r in rows if 0 <= int(r) < n] + [ik[r] for r in rows if 0 <= int(r) < n]

    def _round_buffers(self) -> Dict[str, torch.Tensor]:
        """The persistent row buffers by name (a recording holds their addresses: a move makes it stale)."""
        return {} if self._kv is None else {"kv": self._kv[0], "ik": self._kv[1]}

    def _rows(self, forward_batch) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        if self._kv is None:
            ctx = state_ctx_rows(self.config)
            n_slots = _request_slots(forward_batch)
            m = self.head.mixer
            kv = torch.zeros(n_slots * ctx, 2 * m.hd, dtype=m.dtype_, device=self.home)
            ik = torch.zeros(n_slots * ctx, m.indexer.dim, dtype=m.dtype_, device=self.home)
            self._kv = (kv, ik, ctx, n_slots)
            logger.info("ML5 MTP rows: %d slots x %d rows, %d MiB (allocated once)", n_slots, ctx,
                        (kv.numel() * kv.element_size() + ik.numel() * ik.element_size()) >> 20)
        return self._kv

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, forward_batch, input_embeds=None, **kwargs):
        if self.lm_head is None or self.embed_tokens is None:
            raise RuntimeError("MistralLarge5MTP: the target's embedding and lm_head were not shared in (EagleDraftWorker.init_lm_head)")
        mode = forward_batch.forward_mode
        head = self.head
        from flliper.srt import formhp_pfpool as _pfp
        from flliper.srt.speculative import formhp_mtp_ring as _mring

        if self.pool_state and mode.is_extend_without_speculative() and not mode.is_dllm_extend() and _mring.active() is not None:
            # nemochonk-422b-1224: behind a prefill pass the drafter's rows go through its freed pool, not 590 MiB of new segments beside it; the picked rows and the logits are made outside
            if input_embeds is None:
                input_ids = draft_embed_ids(input_ids, int(self.embed_tokens.shape[0]), getattr(self.config, "image_token_id", None))
            with _pfp.tail_scope(int(input_ids.shape[0])):
                embeds = self.embed_tokens[input_ids] if input_embeds is None else input_embeds
                x0 = head.fuse(embeds, forward_batch.spec_info.hidden_states.to(embeds.dtype))
                if getattr(getattr(head, "moe", None), "x3_cache", None) is not None:
                    head.__dict__["cache_pass"] = True
                if getattr(getattr(head, "moe", None), "probe", None) is not None:
                    head.__dict__["probe_pass"] = (input_ids, list(getattr(forward_batch, "extend_seq_lens_cpu", None) or [int(input_ids.shape[0])]))
                out = head.layer(x0, lambda x: ring_mix(head.mixer, x, positions, forward_batch, _mring))
            del embeds, x0
            return self.logits_processor(input_ids, out, self.lm_head, forward_batch)
        if input_embeds is None:
            # the ids of the pass from here on (the logits processor reads them too): never a pad value past the vocabulary
            input_ids = draft_embed_ids(input_ids, int(self.embed_tokens.shape[0]), getattr(self.config, "image_token_id", None))
            embeds = self.embed_tokens[input_ids]
        else:
            embeds = input_embeds
        hidden = forward_batch.spec_info.hidden_states
        x0 = head.fuse(embeds, hidden.to(embeds.dtype))
        if self.pool_state:
            # the rows of the pass in the runtime's draft K/V pool, through the draft runner's attention backend (any mode)
            from flliper.srt.model_executor.forward_context import get_attn_backend

            backend = get_attn_backend()
            if mode.is_idle():
                out = head.layer(x0, torch.zeros_like)
            elif _mring.active() is not None:
                # nemochonk-1220 (k33) FORMHP-MTP-RING: the MTP block's K/V go to the drafter's ring (bf16 cells, the main K/V format),
                # its attention is dense over the ring's window -- no draft K/V pool (a stub), no indexer (Basalt mtp.hpp:14-16;
                # Qwen's Form B drafter, models/qwen4_exp.py _self_attention_mtp_ring). Draft numerics only: the verify decides.
                out = head.layer(x0, lambda x: ring_mix(head.mixer, x, positions, forward_batch, _mring))
            else:
                out = head.layer(x0, lambda x: backend.forward(q=x, k=None, v=None, layer=head.mixer, forward_batch=forward_batch))
            return self.logits_processor(input_ids, out, self.lm_head, forward_batch)
        kv, ik, ctx, n_slots = self._rows(forward_batch)
        if mode.is_decode() or mode.is_draft_extend_v2():
            slots = forward_batch.req_pool_indices.to(torch.int64)
            w = input_ids.shape[0] // slots.shape[0]
            slots_t = slots.repeat_interleave(w) if w > 1 else slots
            pos_t = positions.to(torch.int64).reshape(-1)
            out = head.layer(x0, lambda x: head.mixer.decode_step(x, kv, ik, pos_t, slots_t, ctx))
            return self.logits_processor(input_ids, out, self.lm_head, forward_batch)
        slots = [int(v) for v in forward_batch.req_pool_indices.tolist()]
        lens = [int(v) for v in forward_batch.extend_seq_lens.tolist()]
        prefix = getattr(forward_batch, "extend_prefix_lens_cpu", None)
        if prefix is None:
            prefix = forward_batch.extend_prefix_lens.tolist()
        outs, off = [], 0
        for slot, n, pre in zip(slots, lens, (int(v) for v in prefix)):
            if slot >= n_slots or pre + n > ctx:
                raise RuntimeError(f"MistralLarge5MTP: request slot {slot} rows [{pre}, {pre + n}) outside the {n_slots} slots x "
                                   f"{ctx} rows the draft rows were allocated for")
            a = slot * ctx
            state = {"KV": kv[a: a + pre], "IK": ik[a: a + pre]} if pre else {}
            outs.append(head.layer(x0[off: off + n], lambda x: head.mixer(x, state)))
            kv[a + pre: a + pre + n].copy_(state["KV"][pre: pre + n])
            ik[a + pre: a + pre + n].copy_(state["IK"][pre: pre + n])
            off += n
        return self.logits_processor(input_ids, outs[0] if len(outs) == 1 else torch.cat(outs, 0), self.lm_head, forward_batch)


EntryClass = [MistralLarge5ForCausalLM, MistralLarge5MTP]
