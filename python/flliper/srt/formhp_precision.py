# SPDX-License-Identifier: Apache-2.0
"""formhp-int8g32-1030: ONE ``FORMHP-PRECISION`` line per Form B rank -- the precision of every part, read from what
the process really holds (loaded tensors, linear methods, expert kernels after their self-tests), not from the config.

    FORMHP-PRECISION rank=<r> role=<host|peer> card=<5090|3080|?> shared=<..> hc=<..> embed=<..> head=<..> dense=<..>
        experts=<card>:decode=<arith>/<kernel>,prefill=<arith>/<kernel>[,arena_prefill=..][,cold_ring=<arith>/<kernel>]
        cpu=<..> draft=<..>

A part's value is ``<label>[<modules>]`` per label present, joined with ``+`` (e.g. ``dense=int8g32[96]+bf16[36]``:
96 dense modules on the int8g32 method, 36 kept BF16 by the policy -- the tiny GDN ``in_proj_ba``); ``none`` = this
rank holds no such module (a peer's dense set), ``absent`` = the module is a placeholder. Labels:
``int8g32`` (FormhpDenseInt8G32LinearMethod, Marlin-packed), ``fp8(w8a16 decode, w8a16|w8a8 prefill)`` (the online-FP8 method
and its lanes, formhp-a16-1030), ``fp8`` (another e4m3 weight), ``bf16`` / ``fp16`` / ``fp32``
(the weight dtype), else the linear method's class name. Experts: this rank's card, per phase, the arithmetic and
kernel ``formhp_exprec.attach_card`` put in force after its self-tests (``pending`` before the runtime is built); on the 5090 also
``arena_prefill`` (the arena switch) and ``cold_ring`` (:func:`cold_ring_label`: what the cold ring really runs).

Emitted by ``formhp_detach.detach_after_scheduler_init`` (target + draft loaded, runtime constructed when detaching);
``FLLIPER_FORMHP_PRECISION_LINE=0`` silences it. An instrument: it never raises into the boot.
"""

from __future__ import annotations

import logging
import os
from collections import Counter
from typing import Any, Dict, Iterable, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-PRECISION"
#: the leaf names of the dense set's attention + GDN modules (Qwen4-Exp drops ``.self_attn``; both spellings)
_DENSE_LEAVES = {"qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj", "index_qk_proj", "in_proj_qkvz", "in_proj_ba",
                 "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"}
_FOREIGN = ("visual.", "vision_tower", "vision_model", "mtp.")
_DTYPE_LABEL = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}


def module_label(mod: Any) -> str:
    """The precision label of ONE module from what it holds (module docstring)."""
    if getattr(mod, "_formhp_dense_int8g32", False):
        return "int8g32" if getattr(mod, "_formhp_int8g32_packed", False) else "int8g32-unpacked"
    # compressed-tensors schemes without a ``weight`` tensor (pack-quantized: ``weight_packed``) name themselves
    # (desk/wna16-nbit-native-1030: "w6a16-native(dense,g64,fp16)" vs "w8a16-marlin(widened from 6)")
    sch = getattr(mod, "scheme", None)
    pl = getattr(sch, "precision_label", None)
    if callable(pl) and getattr(mod, "weight", None) is None:
        try:
            return str(pl(mod))
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    w = getattr(mod, "weight", None)
    if w is None or not isinstance(w, torch.Tensor):
        # formhp-awqint4-boot-1031: a compressed-tensors pack-quantized module (``weight_packed`` int32 + ``weight_scale``, no
        # ``weight``) -- the Minachist int4 / int6 / int8 set -- is NOT a placeholder; it read "absent" on every such module
        packed = _packed_label(mod)
        return packed if packed is not None else "absent"
    if w.dtype == torch.float8_e4m3fn:
        # formhp-a16-1030: the online-FP8 method names its lanes -- "fp8(w8a16 decode, w8a16 prefill)" (a16, default) or
        # "fp8(w8a16 decode, w8a8 prefill)" (FLLIPER_FORMHP_DENSE_PREFILL_ACT=a8)
        pl = getattr(getattr(mod, "quant_method", None), "precision_label", None)
        if callable(pl):
            try:
                return str(pl())
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        return "fp8"
    if w.dtype in _DTYPE_LABEL:
        return _DTYPE_LABEL[w.dtype]
    qm = getattr(mod, "quant_method", None)
    return type(qm).__name__ if qm is not None else str(w.dtype).replace("torch.", "")


def _packed_label(mod: Any) -> Optional[str]:
    """``int<bits>g<group>[+zp]`` of a pack-quantized module from its scheme (linear) or its method (packed embedding); a scheme that
    runs a WIDER kernel than the checkpoint's code width says so (``int6g64->int8``: Minachist's dense int6, widened losslessly at
    load until the native int6 kernel lands -- a named deviation, never "as shipped"). None = not a pack-quantized module."""
    wp = getattr(mod, "weight_packed", None)
    if not isinstance(wp, torch.Tensor):
        return None
    sch = getattr(mod, "scheme", None)
    qm = getattr(mod, "quant_method", None)
    try:
        src = int(getattr(sch, "src_num_bits", 0) or getattr(qm, "num_bits", 0) or 0)
        qt = getattr(sch, "quant_type", None)
        eff = int(getattr(qt, "size_bits", 0) or src)
        g = int(getattr(sch, "group_size", 0) or getattr(qm, "group_size", 0) or 0)
        zp = getattr(sch, "symmetric", True) is False
    except (TypeError, ValueError):
        return "packed"
    if src <= 0:
        return "packed"
    lab = f"int{src}" + (f"g{g}" if g > 0 else "ch") + ("+zp" if zp else "")
    return lab + (f"->int{eff}" if eff != src else "")


def part_of(name: str) -> Optional[str]:
    """shared | hc | embed | head | dense | None (not one of the reported parts) for a module path of the target."""
    if any(f in name for f in _FOREIGN) or ".experts" in name:
        return None
    leaf = name.rsplit(".", 1)[-1]
    if ".shared_expert." in name and leaf != "shared_expert_gate":
        return "shared"
    if leaf.startswith("input_mix_weight_"):
        return "hc"
    if leaf == "embed_tokens":
        return "embed"
    if leaf == "lm_head":
        return "head"
    if leaf in _DENSE_LEAVES and ".layers." in f".{name}":
        return "dense"
    return None


def _join(c: Counter) -> str:
    if not c:
        return "none"
    return "+".join(f"{k}[{v}]" for k, v in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))


def _is_leaf_weight_module(mod: Any) -> bool:
    return hasattr(mod, "quant_method") or isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)) or \
        type(mod).__name__ == "HostOnlyModule"


def parts_of_model(model: Any) -> Tuple[Dict[str, Counter], set]:
    """{part: Counter(label)} over the target's modules, and the ids of the modules seen (the draft dedupes by them)."""
    parts: Dict[str, Counter] = {p: Counter() for p in ("shared", "hc", "embed", "head", "dense")}
    seen: set = set()
    if model is None:
        return parts, seen
    for name, mod in model.named_modules():
        if not _is_leaf_weight_module(mod):
            continue
        seen.add(id(mod))
        p = part_of(name)
        if p is not None:
            parts[p][module_label(mod)] += 1
    return parts, seen


def draft_model_of(draft_worker: Any, target_model: Any = None) -> Any:
    """The draft's nn.Module, whatever worker class holds it (DFlash v2 ``draft_model`` / ``draft_model_runner.model``,
    EAGLE/NEXTN ``model_runner.model``); None when there is none or it is the target itself."""
    if draft_worker is None:
        return None
    for path in (("draft_model",), ("draft_model_runner", "model"), ("model_runner", "model")):
        obj = draft_worker
        for a in path:
            obj = getattr(obj, a, None)
            if obj is None:
                break
        if isinstance(obj, torch.nn.Module) and obj is not target_model:
            return obj
    return None


def draft_part(draft_model: Any, target_ids: set, drafter: str) -> str:
    """``<drafter>:<labels>`` of the draft's own linear/embedding modules; modules shared with the target are
    ``target[<n>]`` (the DFlash2 draft borrows the target lm_head)."""
    if draft_model is None:
        return "none"
    c: Counter = Counter()
    for _name, mod in draft_model.named_modules():
        if not _is_leaf_weight_module(mod):
            continue
        c["target" if id(mod) in target_ids else module_label(mod)] += 1
    return f"{drafter}:{_join(c)}"


def experts_part(device: Any = None) -> Tuple[str, str]:
    """(card, ``<card>:decode=<arith>/<kernel>,prefill=<arith>/<kernel>[,arena=..][,cold=..]``) of this rank."""
    try:
        from flliper.srt.layers.moe import formhp_exprec as xp
    except Exception as exc:  # noqa: BLE001
        return "?", f"unknown({type(exc).__name__})"
    card = "?"
    try:
        dev = torch.device(device) if device is not None else (
            torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None)
        if dev is not None:
            card = xp.card_of(dev) or "?"
    except Exception:  # noqa: BLE001
        dev = None
    got = xp.in_force(dev) if dev is not None else None
    if got is None:
        return card, f"{card}:pending(runtime not built)"
    phases = ",".join(f"{p}={got[p][0]}/{got[p][1]}" for p in xp.PHASES if p in got)
    extra = ""
    try:
        if card == xp.CARD_5090:
            arena = xp.arena_prefill_5090()
            if arena:
                extra += f",arena_prefill={arena}"
            extra += f",cold_ring={cold_ring_label(dev, got)}"
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    return card, f"{card}:{phases}{extra}"


def cold_ring_label(dev: Any, got: Dict[str, Tuple[str, str]]) -> str:
    """desk/formhp-prefill-w4a16-1030: the 5090 cold ring's arithmetic as it RUNS, ``<arith>/<kernel>`` like the phase fields --
    read from what ``formhp_pffp4.attach_pffp4`` put in force (self-test, runtime FALLBACK), not from the switches (the old
    field derived ``pffp4/w4a4`` from FLLIPER_FORMHP_EXP_PREFILL_5090 + FLLIPER_FORMHP_PFFP4 alone):

    * ``w4a4/pffp4`` -- the waves run on the FP4 tensor cores with NVFP4 activations (only under EXP_PREFILL_5090=w4a4);
    * ``<arith>/convert+<kernel>`` -- ggml->Marlin conversion, then the arena's tier call (``formhp_exprec.decide``: the card's
      prefill arena switch, i.e. the in-force prefill entry of this rank, default ``w4a16/convert+marlin``);
    * ``none`` -- no cold stream on this card (attach never ran here)."""
    from flliper.srt.layers.moe import formhp_pffp4 as pf

    st = pf.cold_ring_state(dev)
    if st is None:
        return "none"
    if st[0] == "pffp4":
        return "w4a4/pffp4"
    arith, kern = got.get("prefill", ("?", "?"))
    return f"{arith}/convert+{kern}"


def cpu_part() -> str:
    """The CPU tier's arithmetic in this process: decided (after its self-test) or what the env requests (undecided)."""
    try:
        from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as cpu
    except Exception as exc:  # noqa: BLE001
        return f"unknown({type(exc).__name__})"
    k = getattr(cpu, "_TIER_KERNEL", None)
    if k is not None:
        # formhp-int4gil-1031: every W*A16 kernel is "w4a16" -- the INT4 tier kernel (KERNEL_W4A16_I4, "i4 selftest=PASSED ... compute
        # W4A16 on ggml-i4 blocks (kernel 3, fp32 activations)") was printed as ``q8(kernel 3)`` (boot dkrnfint4bbar1sw310312039);
        # the grouped formats' external kernel is W*A16 too, GGUF's own row kernel carries its arithmetic word in the tier's why
        if k in cpu.W4A16_KERNELS:
            return "w4a16"
        if k == cpu.KERNEL_EXT:
            why = str(cpu.tier_kernel_why() or "")
            return "w4a16(grouped)" if why.startswith("grouped") else f"ext({why[:60]})"
        return f"q8(kernel {k})"
    try:
        arith, _src = cpu.requested_arith()
    except Exception as exc:  # noqa: BLE001
        return f"invalid({exc})"
    return f"{arith}(requested,undecided)"


def precision_line(model_runner: Any, draft_worker: Any = None, role: str = "?") -> str:
    model = getattr(model_runner, "model", None)
    parts, seen = parts_of_model(model)
    dev = None
    try:
        p = next(iter(model.parameters())) if model is not None else None
        dev = p.device if p is not None and p.device.type == "cuda" else None
    except Exception:  # noqa: BLE001
        dev = None
    card, experts = experts_part(dev)
    drafter = os.environ.get("FLLIPER_FORMHP_DRAFTER", "") or "draft"
    draft = draft_part(draft_model_of(draft_worker, model), seen, drafter)
    return (f"{MARK} rank={getattr(model_runner, 'tp_rank', '?')} role={role} card={card} "
            f"shared={_join(parts['shared'])} hc={_join(parts['hc'])} embed={_join(parts['embed'])} "
            f"head={_join(parts['head'])} dense={_join(parts['dense'])} "
            f"experts={experts} cpu={cpu_part() if role == 'host' else 'none'} draft={draft}")


def log_precision_line(model_runner: Any, draft_worker: Any = None, role: str = "?") -> Optional[str]:
    """Emit the line (an instrument: never raises). None when switched off or Form B is off."""
    try:
        from flliper.srt.environ import envs

        if not (bool(envs.FLLIPER_FORMHP.get()) and bool(envs.FLLIPER_FORMHP_PRECISION_LINE.get())):
            return None
        line = precision_line(model_runner, draft_worker, role)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("%s unavailable: %s: %s", MARK, type(exc).__name__, exc)
        return None
    logger.info("%s", line)
    return line
