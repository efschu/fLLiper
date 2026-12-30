# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-1030: the LOAD-ADAPTER registry (checkpoint convention -> canonical record) and the KERNEL library (per stage
x card x descriptor; the format-specific part of a kernel is only its repack into the kernel's layout). A stage without a kernel
for a descriptor refuses the format by name (FormatStageRefused) -- nothing is ever requantised.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Tuple

from flliper.srt.expfmt.descriptor import ExpertFormatError, FormatDescriptor, FormatStageRefused

__all__ = ["LoadAdapter", "KernelEntry", "STAGES", "register_adapter", "register_kernel", "kernels_for", "select_kernel",
           "detect_descriptor", "expert_base_name", "adapters", "kernels", "register_refusal", "stage_matrix", "slot_layout",
           "check_slot_stride", "ExpertKind", "ACT_SILU", "ACT_CLAMPED_RELU2"]

#: gated SwiGLU: ``down(silu(gate x) * (up x))`` -- two matrices in the first GEMM (every format before nemochonk-1219); with a clamp c > 0
#: (DeepSeek V4 / V4.1 ``swiglu_limit``) ``down(silu(min(gate x, c)) * clip(up x, -c, c))``
ACT_SILU = "silu"
#: ``down(relu(c * tanh(up x / c))^2)`` -- ONE matrix in the first GEMM; the clamped value is rounded to bf16 before the square and the
#: square again (the model's own definition, ``models/mistral_large_5.clamped_relu2(..., round_before_square=True)`` in bf16)
ACT_CLAMPED_RELU2 = "clamped_relu2"


@dataclass(frozen=True)
class ExpertKind:
    """nemochonk-1219 (e1): what ONE routed expert computes beyond the number format of its weights -- the count of matrices in
    the first GEMM and the activation between the two GEMMs. Every stage that COMPUTES an expert off the Marlin arena (the CPU
    tier's row kernel, the grouped-blk GPU row kernel of the cold ring / the zero-copy assist, the dense oracle) reads it; the
    stages that only MOVE bytes read the matrix count off the shapes (rows of the first GEMM / the second GEMM's columns).

    ``shards`` 2 = gate + up (rows ``[gate; up]``), 1 = one first matrix (``gate`` is None in every record / native expert, the
    CPU rows hold the ``up`` rows only). ``activation`` names the function, ``clamp`` its scale (0.0 = none)."""

    shards: int = 2
    activation: str = ACT_SILU
    clamp: float = 0.0

    def __post_init__(self):
        if int(self.shards) not in (1, 2):
            raise ExpertFormatError(f"expert kind: {self.shards} matrices in the first GEMM (1 or 2)")
        if (int(self.shards), str(self.activation)) not in ((2, ACT_SILU), (1, ACT_CLAMPED_RELU2)):
            raise ExpertFormatError(f"expert kind: {self.shards} first matrices with activation {self.activation!r} has no kernel "
                                    f"(2 + {ACT_SILU} | 1 + {ACT_CLAMPED_RELU2})")
        if not 0.0 <= float(self.clamp) < float("inf"):
            raise ExpertFormatError(f"expert kind {self.activation}: the clamp must be finite and >= 0 (0 = none), got {self.clamp}")
        if str(self.activation) == ACT_CLAMPED_RELU2 and not float(self.clamp) > 0.0:
            raise ExpertFormatError(f"expert kind {ACT_CLAMPED_RELU2}: the clamp scale must be > 0, got {self.clamp}")

    @property
    def gated(self) -> bool:
        return int(self.shards) == 2

    @property
    def key(self) -> str:
        if self.gated and not float(self.clamp) > 0.0:
            return "swiglu"
        return f"{'swiglu' if self.gated else self.activation}:{float(self.clamp):g}"


@dataclass(frozen=True)
class LoadAdapter:
    """A checkpoint convention -> the canonical record. ``detect(model_dir, cfg, hf_quant)`` -> (FormatDescriptor, evidence) or
    None; ``read(model_dir, layer, expert, proj, descriptor)`` -> :class:`Projection` (values unchanged); ``format_name`` = the
    ExpertFormat entry whose stages compute this descriptor."""

    name: str
    format_name: str
    detect: Callable[..., Optional[Tuple[FormatDescriptor, str]]]
    #: the tensors of ONE projection (``<base>.<suffix>``; the first one marks the projection's presence) ...
    suffixes: Tuple[str, ...]
    #: ... and how they become the canonical Projection (values unchanged): ``from_tensors({suffix: tensor}, name)``
    from_tensors: Callable[..., Any]
    #: nemochonk-1219: matrices stacked in the first GEMM (Marlin w13): 2 = gate + up (gated SwiGLU experts, every format before),
    #: 1 = one first matrix (two-matrix experts: Mistral Large 5 ``w1`` / ``w2``; ``read(..., 'gate_proj')`` is then None)
    w13_shards: int = 2

    def kernel_words(self) -> dict:
        """nemochonk-1219: keyword arguments the expert KIND adds to the GPU kernel call (``fused_marlin_moe``: ``is_gated``,
        ``activation``, ``clamp_limit``); empty = gated SwiGLU, the call's defaults."""
        return {}

    def expert_kind(self) -> ExpertKind:
        """nemochonk-1219 (e1): the expert KIND of this convention, from the same two facts the GPU arena reads (``w13_shards``
        and ``kernel_words``) -- ONE source for the Marlin call and for every stage that computes off the arena."""
        kw = self.kernel_words()
        if int(self.w13_shards) == 2 and not kw:
            return ExpertKind()
        return ExpertKind(shards=int(self.w13_shards), activation=str(kw.get("activation", ACT_SILU)),
                          clamp=float(kw.get("clamp_limit") or 0.0))

    def read(self, model_dir: str, layer: int, expert: int, proj: str):
        """ONE projection from the checkpoint (shard handles opened per call; ThreadShardSource keeps its own per thread)."""
        from safetensors import safe_open

        from flliper.srt.layers.moe.formhp_cpu_nvfp4 import checkpoint_weight_map

        if proj not in ("gate_proj", "up_proj", "down_proj"):
            raise ValueError(f"unknown expert projection {proj!r}")
        wm = checkpoint_weight_map(model_dir)
        base = expert_base_name(wm, layer, expert, proj, self.suffixes[0])
        got = {}
        for suffix in self.suffixes:
            key = f"{base}.{suffix}"
            if key not in wm:
                continue
            with safe_open(os.path.join(model_dir, wm[key]), framework="pt") as fh:
                got[suffix] = fh.get_tensor(key)
        return self.from_tensors(got, base)


def expert_base_name(wm: Mapping[str, str], layer: int, expert: int, proj: str, marker: str) -> str:
    """The checkpoint's name prefix of one expert projection (multimodal Qwen nests under model.language_model; the candidate
    walk of PR #2176's loader)."""
    for cand in (f"model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}",
                 f"model.layers.{layer}.mlp.experts.{expert}.{proj}",
                 f"language_model.model.layers.{layer}.mlp.experts.{expert}.{proj}"):
        if f"{cand}.{marker}" in wm:
            return cand
    raise KeyError(f"no expert tensors '<base>.{marker}' for layer={layer} expert={expert} proj={proj}")


@dataclass(frozen=True)
class KernelEntry:
    """One kernel of the library: ``stage`` (gpu_arena | cpu | zc | cold), ``cards`` (compute capabilities it is built for, empty =
    any / CPU), ``supports(descriptor)`` and the format-specific part ``repack`` = the record -> this kernel's layout (or None
    when the stage's own converter of the format entry does it)."""

    name: str
    stage: str
    supports: Callable[[FormatDescriptor], bool]
    cards: Tuple[int, ...] = ()
    repack: Optional[Callable[..., Any]] = None
    note: str = ""
    #: an EXPLICIT refusal: the stage does not compute descriptors this entry supports (``note`` = why); select_kernel raises
    refuses: bool = False
    #: this kernel computes an activation limit (:class:`ExpertKind` ``clamp`` with SwiGLU). Asked of the formats whose kernels were written without one: ``entry.check_limit``
    limit: bool = False


STAGES = ("gpu_arena", "cpu", "zc", "cold")
_ADAPTERS: "dict[str, LoadAdapter]" = {}
_KERNELS: "list[KernelEntry]" = []


def register_adapter(adapter: LoadAdapter, *, replace: bool = False) -> None:
    if adapter.name in _ADAPTERS and not replace:
        raise ExpertFormatError(f"load adapter {adapter.name!r} already registered")
    _ADAPTERS[adapter.name] = adapter


def register_kernel(entry: KernelEntry) -> None:
    if entry.stage not in STAGES:
        raise ExpertFormatError(f"kernel {entry.name}: stage {entry.stage!r} not in {STAGES}")
    _KERNELS[:] = [k for k in _KERNELS if not (k.name == entry.name and k.stage == entry.stage)] + [entry]


def kernels_for(stage: str, descriptor: FormatDescriptor, card_cc: Optional[int] = None) -> Tuple[KernelEntry, ...]:
    """Every registered kernel of ``stage`` that computes ``descriptor`` on a card of compute capability ``card_cc`` (x10, e.g.
    86 / 120; None = any card / the CPU), in registration order."""
    out = []
    for k in _KERNELS:
        if k.stage != stage or not k.supports(descriptor):
            continue
        if card_cc is not None and k.cards and int(card_cc) not in k.cards:
            continue
        out.append(k)
    return tuple(out)


def select_kernel(stage: str, descriptor: FormatDescriptor, card_cc: Optional[int] = None) -> KernelEntry:
    """The kernel of ``stage`` for ``descriptor`` (the first registered that fits); none -> :class:`FormatStageRefused` naming the
    stage, the card and the descriptor (rule 5: the stage refuses the format, it is never requantised)."""
    got = kernels_for(stage, descriptor, card_cc)
    if got and got[0].refuses:
        raise FormatStageRefused(f"stage {stage} refuses {descriptor.key}: {got[0].note or got[0].name}")
    if not got:
        raise FormatStageRefused(f"stage {stage} has no kernel for {descriptor.key}"
                                 + (f" on sm_{card_cc}" if card_cc is not None else "")
                                 + " -- this stage refuses the format (no requantisation)")
    return got[0]


def detect_descriptor(model_dir: str) -> Tuple[LoadAdapter, FormatDescriptor, str]:
    """Ask every registered load adapter (registration order); the first that recognises the checkpoint wins."""
    cfg, hq = _read_cfg(model_dir)
    for ad in _ADAPTERS.values():
        got = ad.detect(model_dir, cfg, hq)
        if got:
            return ad, got[0], got[1]
    raise ExpertFormatError(f"{model_dir}: no load adapter ({', '.join(_ADAPTERS)}) recognises the routed experts")


def _read_cfg(model_dir: str):
    cfg, hq = {}, None
    try:
        with open(os.path.join(model_dir, "config.json")) as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        cfg = {}
    p = os.path.join(model_dir, "hf_quant_config.json")
    if os.path.exists(p):
        try:
            with open(p) as fh:
                hq = json.load(fh)
        except (OSError, ValueError):
            hq = None
    return cfg, hq


def adapters() -> Tuple[LoadAdapter, ...]:
    return tuple(_ADAPTERS.values())


def kernels() -> Tuple[KernelEntry, ...]:
    return tuple(_KERNELS)



def register_refusal(stage: str, supports: Callable[[FormatDescriptor], bool], why: str, name: str = "") -> None:
    """An explicit 'this stage does not compute these descriptors' (e.g. no CPU placement for a format without a CPU kernel):
    select_kernel raises FormatStageRefused with ``why``; the registry-completeness check counts it as an answer."""
    register_kernel(KernelEntry(name or f"refuse-{stage}-{len(_KERNELS)}", stage, supports, note=why, refuses=True))


def stage_matrix(descriptors: Mapping[str, FormatDescriptor]) -> "dict[str, dict[str, str]]":
    """{format: {stage: kernel name | 'refused: why' | 'MISSING'}} -- every registered format must answer every stage."""
    out = {}
    for name, d in descriptors.items():
        row = {}
        for st in STAGES:
            got = kernels_for(st, d)
            row[st] = "MISSING" if not got else (f"refused: {got[0].note}" if got[0].refuses else got[0].name)
        out[name] = row
    return out


def _lcm(a: int, b: int) -> int:
    import math

    return a * b // math.gcd(a, b)


def slot_layout(parts: "list[Tuple[str, int, int]]") -> Tuple["dict[str, int]", int]:
    """The byte layout of ONE expert slot whose parts have different block sizes (Strata PR #3788, measured: a kernel that
    addresses experts as ``w + z * (expert_bytes / type_bytes)`` needs a slot stride that is a whole multiple of the block size
    of EVERY part -- a 256-byte rounding turned the Q6_K stride 2041200 into 2041344: NaN, then an illegal memory access).
    ``parts`` = (role, bytes, block_bytes) in slot order -> ({role: offset}, stride): every offset and the stride are multiples
    of lcm(block sizes) -- never a blanket power-of-two rounding."""
    m = 1
    for _r, _n, bb in parts:
        m = _lcm(m, max(1, int(bb)))
    offs, off = {}, 0
    for role, n, bb in parts:
        if int(n) % max(1, int(bb)):
            raise FormatStageRefused(f"slot part {role}: {n} B is not a whole number of {bb}-byte blocks")
        offs[role] = off
        off += -(-int(n) // m) * m
    return offs, int(off)


def check_slot_stride(layer: int, role: str, slot_stride: int, kernel_step: int) -> None:
    """Start-up check per layer and role: the arena's measured slot distance must equal the step the kernel walks with --
    else FormatStageRefused naming the layer, the role and both numbers (never a silent misaddressing)."""
    if int(slot_stride) != int(kernel_step):
        raise FormatStageRefused(f"layer {layer} role {role}: slot stride {int(slot_stride)} B != kernel step {int(kernel_step)} B "
                                 "(a stride that is not the kernel's step misaddresses every expert after the first)")
