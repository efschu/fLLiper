# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (2): the ARENA of the expert format ``exl3`` -- S routed experts of one layer in the checkpoint's own bytes.

One row form on every tier (card arena, CPU rows, swap payload, store): the three projections' trellis / suh / svh exactly as the
checkpoint ships them, in six fields with one slot per expert:

    w13   int16 [S, 2, H/16, I/16, 16 K13]   gate (index 0) and up (index 1) trellis      su13  fp16 [S, 2, H]    sv13  fp16 [S, 2, I]
    w2    int16 [S, I/16, H/16, 16 K2]       down trellis                                 su2   fp16 [S, I]       sv2   fp16 [S, H]

formhp-422b-1222: G = the matrices of the first GEMM. A gated expert (above) has G = 2; a ONE-MATRIX expert (NemoChonk: ``w1`` / ``w2``, ff =
(c tanh(relu(up x) / c))^2) has G = 1, the field's one matrix is ``up`` and the gate projection is None in every record -- the expert KIND of
the boot (``expfmt.entry.current_kind``) decides where no tensor says it, a tensor's own shape everywhere else.

Nothing is repacked between the checkpoint and any kernel: ExLlamaV3's fused kernel (sm_86 / sm_120) addresses the fields through
pointer tables (kernel_impl/exl3_cuda), the sm_70 library walks the same rows, the CPU reference below decodes them with the codec.

The canonical projection of this format (expfmt.record.Projection): ``codes`` = the trellis int16 [in/16, out/16, 16 K], ``scales`` =
suh followed by svh (fp16 [in + out]), ``factor`` 1.0, ``extra`` = the codebook id (exl3_codec.CODEBOOKS).

The tier call on a CPU tensor is the REFERENCE (tests, checks): every referenced slot is unpacked to its weight matrices through the
codec and the gated MLP is computed in float64 -- correct by construction, never a serving path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from flliper.srt.expfmt import exl3_codec as codec
from flliper.srt.expfmt.record import Projection

__all__ = ["FIELDS", "Exl3ArenaError", "Exl3ArenaBlock", "field_shapes", "slot_bytes", "projection", "projection_parts", "codebook_name",
           "block_from_projections", "empty_block", "slot_projections", "write_slot", "check_block", "payload_to_projections",
           "slot_weights", "masked_moe", "copy_block"]

#: the arena's fields in payload order
FIELDS = ("w13", "w2", "su13", "sv13", "su2", "sv2")
_CB_NAME = {v: k for k, v in codec.CODEBOOKS.items()}


class Exl3ArenaError(ValueError):
    """An EXL3 arena / projection that is not what the format holds -- named."""


def codebook_name(cb: Any) -> str:
    """The codebook's name from a name or an id (a projection's ``extra``)."""
    if isinstance(cb, str):
        if cb not in codec.CODEBOOKS:
            raise Exl3ArenaError(f"EXL3 codebook {cb!r} not in {tuple(codec.CODEBOOKS)}")
        return cb
    try:
        return _CB_NAME[int(cb)]
    except (KeyError, TypeError, ValueError):
        raise Exl3ArenaError(f"EXL3 codebook id {cb!r} not in {sorted(_CB_NAME)}") from None


def boot_shards() -> int:
    """Matrices in the first GEMM of the boot's experts (2 before a boot)."""
    from flliper.srt.expfmt.entry import current_w13_shards

    return current_w13_shards()


def rate_of(words: int) -> Any:
    """Bits a weight of a trellis with ``words`` int16 a tile of 16 x 16: an int, or K + 0.5 for the half steps of EXL3 (nemochonk-422b-1225; the kernels take the rate as a float)."""
    n = int(words)
    return n // 16 if n % 16 == 0 else n / 16.0


def field_shapes(hidden: int, inter: int, k13: int, k2: int, shards: Optional[int] = None) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
    """{field: (shape of ONE slot, dtype)}; ``shards`` = matrices in the first GEMM (None = the boot's expert kind)."""
    h, i = int(hidden), int(inter)
    g = boot_shards() if shards is None else int(shards)
    if g not in (1, 2):
        raise Exl3ArenaError(f"EXL3 experts with {g} matrices in the first GEMM (1 or 2)")
    if h % codec.HAD or i % codec.HAD:
        raise Exl3ArenaError(f"EXL3 experts {h} -> {i}: both widths must be multiples of {codec.HAD} (the Hadamard blocks)")
    return {"w13": ((g, h // 16, i // 16, int(round(16 * float(k13)))), torch.int16), "w2": ((i // 16, h // 16, int(round(16 * float(k2)))), torch.int16),
            "su13": ((g, h), torch.float16), "sv13": ((g, i), torch.float16), "su2": ((i,), torch.float16), "sv2": ((h,), torch.float16)}


def slot_bytes(hidden: int, inter: int, k13: int, k2: int, shards: Optional[int] = None) -> int:
    """Bytes of ONE expert in any tier (2 476 800 for 2560 -> 640 at K 4 / 4)."""
    return int(sum(int(np.prod(s)) * torch.empty(0, dtype=d).element_size() for s, d in field_shapes(hidden, inter, k13, k2, shards).values()))


@dataclass
class Exl3ArenaBlock:
    """S experts of one layer (module doc). ``codebook`` is the checkpoint's (one per checkpoint)."""

    w13: torch.Tensor
    w2: torch.Tensor
    su13: torch.Tensor
    sv13: torch.Tensor
    su2: torch.Tensor
    sv2: torch.Tensor
    codebook: str = "mul1"
    fmt: str = "exl3"
    #: duck-typing of the Marlin block for the swap's payload helpers (an EXL3 arena has no global scales)
    gs13_f32 = None
    gs2_f32 = None

    @property
    def num_experts(self) -> int:
        return int(self.w13.shape[0])

    @property
    def shards(self) -> int:
        """Matrices in the first GEMM, read off the field (2 = gate, up; 1 = up alone)."""
        return int(self.w13.shape[1])

    @property
    def hidden(self) -> int:
        return int(self.su13.shape[-1])

    @property
    def inter(self) -> int:
        return int(self.sv13.shape[-1])

    @property
    def k13(self) -> int:
        return rate_of(self.w13.shape[-1])

    @property
    def k2(self) -> int:
        return rate_of(self.w2.shape[-1])

    def fields(self) -> Tuple[str, ...]:
        return FIELDS

    def tensors(self) -> Tuple[torch.Tensor, ...]:
        return tuple(getattr(self, f) for f in FIELDS)

    def nbytes(self) -> int:
        """A METHOD, as on every arena block (``MarlinExpertBlock.nbytes()``): generic code calls it. FINDING boots X3A9 / X3A11 / X3A12
        (21.11.): as a property it made the cold stream's convert cache raise ``TypeError: 'int' object is not callable``, the window
        fell back to the CPU engine, and the host stood there beyond the peers' deadline -- three dead boots."""
        return int(sum(t.numel() * t.element_size() for t in self.tensors()))


def check_block(block, hidden: int) -> Optional[str]:
    """None when ``block`` is a well-formed EXL3 arena for ``hidden``, else the reason."""
    if not isinstance(block, Exl3ArenaBlock):
        return f"not an EXL3 arena block: {type(block).__name__}"
    for f in FIELDS:
        if not isinstance(getattr(block, f, None), torch.Tensor):
            return f"arena.{f} missing"
    if block.codebook not in codec.CODEBOOKS:
        return f"arena codebook {block.codebook!r} not in {tuple(codec.CODEBOOKS)}"
    s, h, i = block.num_experts, int(hidden), block.inter
    if block.hidden != h:
        return f"arena hidden {block.hidden} != hidden_states {h}"
    if int(block.w13.shape[-1]) % 16 or int(block.w2.shape[-1]) % 16:
        # the half steps 1.5 / 2.5 / 3.5 exist with the mul1 codebook only
        if int(block.w13.shape[-1]) % 8 or int(block.w2.shape[-1]) % 8 or block.codebook != "mul1":
            return (f"arena trellis with {int(block.w13.shape[-1])} / {int(block.w2.shape[-1])} int16 per tile: a half-integer bit rate "
                    "is computed in half steps and with the mul1 codebook only")
    try:
        want = field_shapes(h, i, block.k13, block.k2, block.shards)
    except Exl3ArenaError as exc:
        return str(exc)
    for name, (shape, dtype) in want.items():
        t = getattr(block, name)
        if tuple(t.shape) != (s,) + shape:
            return f"arena.{name} shape {tuple(t.shape)} != {(s,) + shape} (S={s} H={h} I={i})"
        if t.dtype != dtype:
            return f"arena.{name} must be {dtype}, got {t.dtype}"
    devs = {str(t.device) for t in block.tensors()}
    if len(devs) != 1:
        return f"arena fields on several devices: {sorted(devs)}"
    return None


# ------------------------------------------------------------------------------------------------------------------ projections
def projection(trellis: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor, codebook: Any) -> Projection:
    """The canonical record of one projection from its three checkpoint tensors (values unchanged)."""
    if trellis.dtype != torch.int16 or trellis.dim() != 3:
        raise Exl3ArenaError(f"EXL3 trellis must be int16 [in/16, out/16, 16 K], got {trellis.dtype} {tuple(trellis.shape)}")
    k_in, n_out = int(trellis.shape[0]) * 16, int(trellis.shape[1]) * 16
    if tuple(suh.shape) != (k_in,) or tuple(svh.shape) != (n_out,) or suh.dtype != torch.float16 or svh.dtype != torch.float16:
        raise Exl3ArenaError(f"EXL3 projection {k_in} -> {n_out}: suh {suh.dtype} {tuple(suh.shape)} / svh {svh.dtype} {tuple(svh.shape)}")
    return Projection(trellis, torch.cat([suh, svh]), 1.0, None, None, int(codec.CODEBOOKS[codebook_name(codebook)]))


def projection_parts(p) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """(trellis, suh, svh, codebook name) of a canonical projection."""
    tr, sc = p[0], p[1]
    k_in, n_out = int(tr.shape[0]) * 16, int(tr.shape[1]) * 16
    if tr.dtype != torch.int16 or tuple(sc.shape) != (k_in + n_out,):
        raise Exl3ArenaError(f"not an EXL3 projection: codes {tr.dtype} {tuple(tr.shape)}, scales {tuple(sc.shape)}")
    return tr, sc[:k_in], sc[k_in:], codebook_name(p[5] if len(p) > 5 and p[5] is not None else 0)


def _expert_fields(gate, up, down) -> Tuple[Dict[str, torch.Tensor], str]:
    if gate is None:                                       # a one-matrix expert
        ut, usu, usv, cb = projection_parts(up)
        dt, dsu, dsv, cbd = projection_parts(down)
        if cb != cbd:
            raise Exl3ArenaError(f"one expert with two codebooks: {cb} / {cbd}")
        if int(dt.shape[0]) != int(ut.shape[1]) or int(dt.shape[1]) != int(ut.shape[0]):
            raise Exl3ArenaError(f"down trellis {tuple(dt.shape)} does not close up {tuple(ut.shape)}")
        return {"w13": ut[None], "w2": dt, "su13": usu[None], "sv13": usv[None], "su2": dsu, "sv2": dsv}, cb
    gt, gsu, gsv, cb = projection_parts(gate)
    ut, usu, usv, cbu = projection_parts(up)
    dt, dsu, dsv, cbd = projection_parts(down)
    if not (cb == cbu == cbd):
        raise Exl3ArenaError(f"one expert with three codebooks: {cb} / {cbu} / {cbd}")
    if tuple(gt.shape) != tuple(ut.shape):
        raise Exl3ArenaError(f"gate trellis {tuple(gt.shape)} != up trellis {tuple(ut.shape)}: gate and up share one row field (one bit rate)")
    if int(dt.shape[0]) != int(gt.shape[1]) or int(dt.shape[1]) != int(gt.shape[0]):
        raise Exl3ArenaError(f"down trellis {tuple(dt.shape)} does not close gate {tuple(gt.shape)}")
    return {"w13": torch.stack([gt, ut]), "w2": dt, "su13": torch.stack([gsu, usu]), "sv13": torch.stack([gsv, usv]), "su2": dsu,
            "sv2": dsv}, cb


def block_from_projections(experts: Sequence, device=None) -> Exl3ArenaBlock:
    """``experts`` = [(gate, up, down) canonical projections] -> the arena block holding them in that order (a copy; the bytes are
    the projections')."""
    if not len(experts):
        raise Exl3ArenaError("an EXL3 arena block needs at least one expert (empty_block builds an empty one)")
    rows: Dict[str, List[torch.Tensor]] = {f: [] for f in FIELDS}
    cbs = set()
    for gate, up, down in experts:
        f, cb = _expert_fields(gate, up, down)
        cbs.add(cb)
        for n in FIELDS:
            rows[n].append(f[n])
    if len(cbs) != 1:
        raise Exl3ArenaError(f"experts of several codebooks in one arena: {sorted(cbs)}")
    kw = {n: torch.stack(v).contiguous() for n, v in rows.items()}
    if device is not None:
        kw = {n: t.to(device) for n, t in kw.items()}
    return Exl3ArenaBlock(codebook=cbs.pop(), **kw)


def empty_block(slots: int, hidden: int, inter: int, k13: int, k2: int, codebook: str, device=None, shards: Optional[int] = None) -> Exl3ArenaBlock:
    """``slots`` zeroed slots (a zero trellis decodes to the codebook's value of state 0; a zero suh / svh makes the weight exactly 0)."""
    kw = {n: torch.zeros((int(slots),) + s, dtype=d, device=device) for n, (s, d) in field_shapes(hidden, inter, k13, k2, shards).items()}
    return Exl3ArenaBlock(codebook=codebook_name(codebook), **kw)


def copy_block(block: Exl3ArenaBlock, device=None) -> Exl3ArenaBlock:
    """A contiguous copy of ``block`` (on ``device`` when given)."""
    kw = {n: (getattr(block, n).to(device) if device is not None else getattr(block, n)).contiguous().clone() for n in FIELDS}
    return Exl3ArenaBlock(codebook=block.codebook, **kw)


def slot_projections(block: Exl3ArenaBlock, slot: int):
    """(gate, up, down) canonical projections of slot ``slot`` on the CPU (copies of the slot's bytes)."""
    s = int(slot)
    if not 0 <= s < block.num_experts:
        raise Exl3ArenaError(f"slot {s} outside the arena's {block.num_experts} slots")
    c = lambda t: t.detach().to("cpu").contiguous().clone()   # noqa: E731
    first = [projection(c(block.w13[s, g]), c(block.su13[s, g]), c(block.sv13[s, g]), block.codebook) for g in range(block.shards)]
    return ((first[0] if block.shards == 2 else None), first[-1],
            projection(c(block.w2[s]), c(block.su2[s]), c(block.sv2[s]), block.codebook))


def write_slot(block: Exl3ArenaBlock, slot: int, gate, up, down) -> None:
    """Put one expert into slot ``slot`` (the projections' bytes)."""
    f, cb = _expert_fields(gate, up, down)
    if cb != block.codebook:
        raise Exl3ArenaError(f"an expert of codebook {cb} into an arena of codebook {block.codebook}")
    for n in FIELDS:
        dst = getattr(block, n)[int(slot)]
        if tuple(dst.shape) != tuple(f[n].shape):
            raise Exl3ArenaError(f"arena.{n} slot shape {tuple(dst.shape)} != the expert's {tuple(f[n].shape)}")
        dst.copy_(f[n])


def payload_to_projections(fields, codebook: Any):
    """A swap payload of ONE slot (``{field: [1, ...] or [...]}``, the block's six fields) -> (gate, up, down) canonical projections
    on the CPU -- the same bytes. The codebook is the checkpoint's (a payload carries none)."""
    cb = codebook_name(codebook)

    def one(name: str, lead: int) -> torch.Tensor:
        t = fields[name].detach().to("cpu")
        want = t.dim() - lead
        if want == 0 and name in ("w13", "su13", "sv13"):
            return t                                       # (one slot without its leading axis)
        return t.reshape(t.shape[want:]) if want > 0 and int(np.prod(t.shape[:want])) == 1 else t

    w13, su13, sv13 = one("w13", 4), one("su13", 2), one("sv13", 2)
    w2, su2, sv2 = one("w2", 3), one("su2", 1), one("sv2", 1)
    g = int(w13.shape[0])
    first = [projection(w13[j].contiguous(), su13[j].contiguous(), sv13[j].contiguous(), cb) for j in range(g)]
    return ((first[0] if g == 2 else None), first[-1],
            projection(w2.contiguous(), su2.contiguous(), sv2.contiguous(), cb))


# ------------------------------------------------------------------------------------------------------------------ the tier call
def slot_weights(block: Exl3ArenaBlock, slot: int) -> Tuple[Optional[np.ndarray], np.ndarray, np.ndarray]:
    """float64 (W gate [H, I] | None, W up [H, I], W down [I, H]) of one slot -- ``y = x @ W``."""
    s, cb = int(slot), block.codebook
    n = lambda t: t.detach().to("cpu").numpy()   # noqa: E731
    first = [codec.reconstruct_weight(n(block.w13[s, g]), n(block.su13[s, g]), n(block.sv13[s, g]), cb).astype(np.float64) for g in range(block.shards)]
    return ((first[0] if block.shards == 2 else None), first[-1],
            codec.reconstruct_weight(n(block.w2[s]), n(block.su2[s]), n(block.sv2[s]), cb).astype(np.float64))


def activation_f64(shards: int, clamp: Optional[float] = None):
    """The middle of ONE expert in float64: ``f(gate values | None, up values)``. One matrix: ``(c tanh(relu(u) / c))^2`` with the clamp of the
    boot's expert kind (or ``clamp``); gated: ``silu(min(g, c)) * clip(u, -c, c)``, c = 0 for none -- ExLlamaV3 1.7.5 ``MOE_ACT_CLAMPED_RELU2_NOGATE``, no rounding point in between."""
    if clamp is None:
        from flliper.srt.expfmt.entry import current_kind

        clamp = float(current_kind().clamp)
    if int(shards) == 2:
        c = float(clamp) if float(clamp) > 0.0 else float("inf")

        def gated(g, u):
            g = np.minimum(g, c)
            return g / (1.0 + np.exp(-g)) * np.clip(u, -c, c)

        return gated
    if not float(clamp) > 0.0:
        raise Exl3ArenaError("a one-matrix EXL3 expert needs the activation clamp (the boot's expert kind has none)")
    return lambda g, u: (float(clamp) * np.tanh(np.maximum(u, 0.0) / float(clamp))) ** 2


def _reference(hidden_states: torch.Tensor, arena: Exl3ArenaBlock, ids_local: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
    """float64 [T, H]: sum over lanes with id >= 0 of ``w * down(act(gate(x), up(x)))`` from the unpacked weights."""
    mid = activation_f64(arena.shards)
    x = hidden_states.detach().to("cpu").to(torch.float64).numpy()
    ids = ids_local.detach().to("cpu").numpy()
    w = topk_weights.detach().to("cpu").to(torch.float64).numpy()
    out = np.zeros((x.shape[0], arena.hidden), dtype=np.float64)
    cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for t in range(x.shape[0]):
        for j in range(ids.shape[1]):
            e = int(ids[t, j])
            if e < 0:
                continue
            if e >= arena.num_experts:
                raise Exl3ArenaError(f"local expert id {e} outside the arena's {arena.num_experts} slots")
            wg, wu, wd = cache.get(e) or cache.setdefault(e, slot_weights(arena, e))
            out[t] += w[t, j] * (mid(None if wg is None else x[t] @ wg, x[t] @ wu) @ wd)
    return torch.from_numpy(out)


def masked_moe(hidden_states: torch.Tensor, arena: Exl3ArenaBlock, ids_local: torch.Tensor, topk_weights: torch.Tensor,
               mode: Optional[str] = None, workspace: Optional[torch.Tensor] = None, inplace: bool = False,
               routed_scaling_factor: Optional[float] = None, *, masked_weights: bool = False, out_fp32: bool = False,
               add=None) -> torch.Tensor:
    """Partial MoE output of ONE tier over an EXL3 arena -- the contract of ``formhp_marlin_grouped.marlin_masked_moe``: lanes with id
    -1 contribute exactly 0; [T, H] in the input's dtype, or fp32 with ``out_fp32`` plus ``add`` (a tensor or a thunk evaluated AFTER
    the experts). On a CUDA tensor: ExLlamaV3's fused kernel (kernel_impl/exl3_cuda). On a CPU tensor: the reference above."""
    why = check_block(arena, int(hidden_states.shape[-1]))
    if why is not None:
        raise Exl3ArenaError(f"EXL3 tier call: {why}")
    if hidden_states.is_cuda:
        from flliper.srt.expfmt.kernel_impl import exl3_cuda

        return exl3_cuda.masked_moe(hidden_states, arena, ids_local, topk_weights, mode=mode, workspace=workspace, inplace=inplace,
                                    routed_scaling_factor=routed_scaling_factor, masked_weights=masked_weights, out_fp32=out_fp32,
                                    add=add)
    if add is not None and not out_fp32:
        raise ValueError("an add needs out_fp32 (the host total)")
    res = _reference(hidden_states, arena, ids_local, topk_weights)
    if routed_scaling_factor is not None:
        res = res * float(routed_scaling_factor)
    if out_fp32:
        res = res.to(torch.float32)
        if add is not None:
            a = add() if callable(add) else add
            res = res if a is None else res + a.to(torch.float32)
        return res
    return res.to(hidden_states.dtype)
