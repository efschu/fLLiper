# SPDX-License-Identifier: Apache-2.0
"""formhp_v100_experts_tm -- FP8 (block-128) and MXFP4 routed experts on a Tesla V100 (sm_70) over the 1Cat-vLLM TurboMind grouped stages
(formhp-v100-formats-1107), the NVFP4-grouped pattern (formhp_v100_experts.V100ExpertsGrouped) with the format as a strategy.

STANDALONE like the other V100 modules (torch + safetensors + 1Cat ``_C.abi3.so``/``_moe_C.abi3.so``; loaded by file path by the peer).

Weights as in the checkpoint, NO value is changed:

  FP8   codes = the checkpoint's e4m3 bytes, scales = the checkpoint's fp32 scales. ``fp8_sm70_prepare(codes [K,N], scales [K/128,N] fp32, 128)``
        re-arranges them into the TurboMind layout; the per-slot LOAD CHECK proves that it only permuted (byte histogram of the codes and the
        sorted multiset of the scales, compared with the input -- a rounded / converted scale would show). The checkpoint's scale layout
        (block [bn,128] | per row group | per channel | per tensor) is expanded to [K/128, N] by REPLICATION (exact) and shipped back as it was.
  MXFP4 codes = the checkpoint's e2m1 nibbles, scales = the checkpoint's e8m0 bytes 2^(e-127). Not through ``mxfp4_sm70_prepare`` (its 5-bit
        scale code is exact only for e8m0 112..142): the SAME TurboMind stages as NVFP4 are used with group 16 and an fp16 scale per 16 values
        (the 32-group's scale twice) -- ``nvfp4_sm70_prepare`` / ``nvfp4_moe_dense_stage_sm70_out`` take ANY fp16 scale. The STORED scale 2^(e-127) is
        an fp16 number for e in 103..142 (2^-24 .. 2^15, subnormals included); a checkpoint with an e8m0 outside that range is refused BY NAME at
        load (fp16 cannot hold the scale; a GGUF MXFP4 tensor runs through the ggml path without that limit). The PRODUCT code x scale (code up to 6) is
        exact in fp16 only for about e 104..140: toward both ends fp16 arithmetic rounds the product -- compute rounding, like every fp16 matmul, the
        stored weights and scales are the checkpoint's.

Activations fp16 (V100: no bf16), accumulation inside the TurboMind stages, SwiGLU in fp32, fp32 weighted sum over the K lanes.

EXPORT (the swap's PREPARE): the TurboMind layout is a permutation of the checkpoint values; its inverse is MEASURED from ``prepare`` itself with
index-coded inputs (never assumed), once, on the first export / at ``warm``. If ``prepare`` turns out to be no pure permutation for a format
(a value transform), export is unavailable and says so by name (``export_error``): the V100 then still serves LANDed experts, a PREPARE of one
is NACKed by name (V100RawIngest), nothing else changes.

Fremdprojekte: 1Cat-vLLM sm70 TurboMind ops (Apache-2.0); OCP Microscaling spec v1.0 (e8m0 = 2^(e-127)); DeepSeek-V3 / Qwen3 FP8 block scale
convention (weight_scale_inv); gpt-oss / compressed-tensors mxfp4 tensor layout (as read by the host's expfmt loaders/mxfp4.py).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple


def _norm_spare(spare: Any) -> Any:
    """formhp-z2r4-1116: ``spare`` = free local slots per layer beyond its experts -- an int (the same on every layer) or a ``{layer: n}`` mapping (the layer-wise peer headroom: each layer's bought
    slots less ITS OWN experts, not less the fullest layer's)."""
    if isinstance(spare, Mapping):
        return {int(k): max(0, int(v)) for k, v in spare.items()}
    return max(0, int(spare))


def _sp(spare: Any, L: int) -> int:
    """the spare of layer ``L`` (see :func:`_norm_spare`; a layer a mapping does not name has none)."""
    return int(spare.get(int(L), 0)) if isinstance(spare, Mapping) else int(spare)


def _spare_text(spare: Any) -> str:
    if isinstance(spare, Mapping):
        v = [int(x) for x in spare.values()] or [0]
        return f"layer-wise {min(v)}..{max(v)}, {sum(v)} in all"
    return str(int(spare))

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
from flliper.srt import formhp_v100_home  # noqa: E402
from flliper.srt.formhp_vram_haus import PLAN_FREE_MIB  # noqa: E402,F401 -- THE planning corridor (warn below, never refuse because of it): the main distributor's one definition (einecode S2 L1)

DEFAULT_SO_DIR = formhp_v100_home.onecat_dir()
E8M0_MIN, E8M0_MAX = 103, 142        # 2^-24 .. 2^15: the e8m0 codes whose 2^(e-127) is an fp16 number (subnormals included)
PROJ = ("gate_proj", "up_proj", "down_proj")
EXPERT_PREFIXES = ("model.language_model.layers.{L}.mlp.experts.{e}.", "model.layers.{L}.mlp.experts.{e}.",
                   "language_model.model.layers.{L}.mlp.experts.{e}.")
LAYER_PREFIXES = ("model.language_model.layers.{L}.mlp.experts.", "model.layers.{L}.mlp.experts.", "language_model.model.layers.{L}.mlp.experts.")


def _local_slots(g2l_row, ids):
    """Local slot of every routed id (flat int64 view of ``ids``), -1 = foreign. v100-g2l-neg-1109: an id < 0 (adaptive-K masked verify rows arrive as
    -1) is FOREIGN: ``index_select`` raises on a negative index (CPU IndexError, CUDA device assert), so the mask comes before the index."""
    i = ids.reshape(-1).long()
    return torch.where(i >= 0, g2l_row.index_select(0, i.clamp(min=0)), -1)


class V100ExpertsError(RuntimeError):
    pass


def _sibling(name: str):
    """A sibling module of the tree, the normal import (ONE module object per process; einecode S2: was a load by file path)."""
    return importlib.import_module("flliper.srt.layers.moe." + name)


def load_forms():
    return _sibling("formhp_v100_forms")


#: largest T of a decode work (a captured decode bucket): ONE source, formhp_rows.DOOR_ADAPTER_MAX_ROWS (formhp-v100bs32-1109; was a literal 64 here)
DECODE_WORK_MAX_TOKENS = load_forms().decode_rows_cap()


def load_vmm():
    """formhp_arena_vmm (the big fields on a fixed VMM reservation, v100lend-peer-1110): the host's own instance, else the sibling file by path."""
    m = sys.modules.get("flliper.srt.layers.moe.formhp_arena_vmm")   # the host's own instance; never an import (python -I peers)
    return m if m is not None else _sibling("formhp_arena_vmm")


def load_route():
    """formhp_v100_route (torch + triton: routing / swiglu / combine in a fixed small number of starts, formhp-v100-launches-1107)."""
    return _sibling("formhp_v100_route")


# ------------------------------------------------------------------------------------------------------------------------------------
# the 1Cat ops behind one small interface (the CPU tests plug a layout-scrambling emulation in)
# ------------------------------------------------------------------------------------------------------------------------------------
class TmOps:
    name = "1cat-turbomind"
    needs_sm70 = True

    def __init__(self, so_dir: str = DEFAULT_SO_DIR):
        try:   # formhp-einecode LA12d
            from flliper.srt.layers.moe.formhp_v100_extload import load_ext_library
        except ImportError:   # a lean hull without the package (python -I peer): the plain load, as before
            def load_ext_library(path, namespace=None):
                torch.ops.load_library(path)

        for lib in ("_C.abi3.so", "_moe_C.abi3.so"):
            load_ext_library(os.path.join(so_dir, lib), lib.split(".")[0])
        miss = [n for n in ("fp8_sm70_prepare", "fp8_moe_dense_stage_sm70_out", "nvfp4_sm70_prepare", "nvfp4_moe_dense_stage_sm70_out",
                            "awq_moe_build_strided_ptrs") if not hasattr(torch.ops._C, n)]
        if miss:
            raise V100ExpertsError(f"1Cat extension in {so_dir} lacks {miss}")
        self._c = torch.ops._C

    def prepare(self, kind: str, codes: torch.Tensor, scales: torch.Tensor, group: int):
        if kind == "fp8":
            return self._c.fp8_sm70_prepare(codes, scales, int(group), False)
        return self._c.nvfp4_sm70_prepare(codes, scales, 16, False)

    def build_ptrs(self, w: torch.Tensor, s: torch.Tensor, k_ld: int, q_ld: int, n: int):
        return self._c.awq_moe_build_strided_ptrs(w, s, int(k_ld), int(q_ld), int(n))

    def stage(self, kind: str, out, x, offs, dense_ids, pw, ps, c: int, k: int, n: int, group: int) -> None:
        if kind == "fp8":
            self._c.fp8_moe_dense_stage_sm70_out(out, x, offs, dense_ids, pw, ps, int(c), int(k), int(n), int(group))
        else:
            self._c.nvfp4_moe_dense_stage_sm70_out(out, x, offs, dense_ids, pw, ps, int(c), int(k), int(n), 16)


# ------------------------------------------------------------------------------------------------------------------------------------
# format strategies
# ------------------------------------------------------------------------------------------------------------------------------------
def _flat_bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8).reshape(-1)


class Fp8Spec:
    fmt = "fp8"
    kernel = "fp8"
    group = 128
    code_unit_bits = 8
    prep_scale_dtype = torch.float32
    gated = True          # nemochonk-1220: gate + up + down (the one-matrix kind is MXFP4 only, formhp_v100_forms.select)
    proj = PROJ

    def __init__(self, ckpt: str, H: int, I: int):
        if H % 128 or I % 128:
            raise V100ExpertsError(f"FP8 block-128: hidden {H} and inter {I} must both be multiples of 128 (the scale groups run along K)")
        self.ckpt, self.H, self.I = ckpt, H, I
        self.scale_form, self.scale_names = self._probe(ckpt, H, I)

    @staticmethod
    def _probe(ckpt: str, H: int, I: int):
        """(form, tensor name suffix) of the checkpoint's FP8 scales from the first expert's gate_proj header: block | row | channel | tensor."""
        from safetensors import safe_open

        wm = _weight_map(ckpt)
        for c in EXPERT_PREFIXES:
            for L in range(0, 8):
                pre = c.format(L=L, e=0) + "gate_proj."
                for nm in ("weight_scale_inv", "weight_scale"):
                    if pre + nm in wm and pre + "weight" in wm:
                        with safe_open(os.path.join(ckpt, wm[pre + nm]), framework="pt") as f:
                            shp = tuple(f.get_slice(pre + nm).get_shape())
                        n, k = Fp8Spec_expected_nk(H, I, "gate_proj")
                        if shp in ((), (1,), (1, 1)):
                            return "tensor", nm
                        if shp in ((n,), (n, 1)):
                            return "channel", nm
                        if shp == (n, k // 128):
                            return "row", nm
                        if shp == (-(-n // 128), k // 128):
                            return "block", nm
                        raise V100ExpertsError(f"FP8 scale tensor {pre + nm} has shape {shp} for a [{n}, {k}] projection: not block-128 / per row group / "
                                               "per channel / per tensor -- the 1Cat fp8 stage takes group 128 only")
        raise V100ExpertsError(f"{ckpt}: no FP8 routed-expert tensors (weight + weight_scale_inv / weight_scale)")

    # raw record of one projection: (weight uint8 bytes [N, K], scale as shipped fp32)
    def shapes(self, proj: str) -> Tuple[Tuple[int, int], Tuple[int, ...]]:
        n, k = Fp8Spec_expected_nk(self.H, self.I, proj)
        sh = {"tensor": (1,), "channel": (n, 1), "row": (n, k // 128), "block": (-(-n // 128), k // 128)}[self.scale_form]
        return (n, k), sh

    def to_kernel(self, proj: str, w: torch.Tensor, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        (n, k), sh = self.shapes(proj)
        if tuple(w.shape) != (n, k) or w.element_size() != 1:
            raise V100ExpertsError(f"FP8 {proj}: weight {w.dtype} {tuple(w.shape)}, expected 1-byte [{n}, {k}]")
        s = s.to(torch.float32).reshape(sh)
        if self.scale_form == "tensor":
            full = s.reshape(1, 1).expand(k // 128, n)
        elif self.scale_form == "channel":
            full = s.reshape(1, n).expand(k // 128, n)
        elif self.scale_form == "row":
            full = s.t()
        else:
            full = s.repeat_interleave(128, 0)[:n].t()
        return w.contiguous().view(torch.uint8).view(torch.float8_e4m3fn).t().contiguous(), full.contiguous()

    def from_kernel(self, proj: str, codes_kn: torch.Tensor, scales_kn: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        (n, k), sh = self.shapes(proj)
        w = codes_kn.view(torch.uint8).t().contiguous()
        sf = scales_kn.float()
        if self.scale_form == "tensor":
            s = sf[0:1, 0:1].reshape(1)
        elif self.scale_form == "channel":
            s = sf[0].reshape(n, 1)
        elif self.scale_form == "row":
            s = sf.t().contiguous()
        else:
            s = sf.t()[::128].contiguous()
        return w, s.reshape(sh)

    def checks(self, codes_kn, scales_kn, prep_w, prep_s) -> torch.Tensor:
        """bool [2] on the card: (code bytes are not a permutation of the input's, scale values are not a permutation of the input's)."""
        a = torch.bincount(_flat_bytes(codes_kn).long(), minlength=256)
        b = torch.bincount(_flat_bytes(prep_w).long(), minlength=256)
        sa = torch.sort(scales_kn.float().reshape(-1)).values
        sb = torch.sort(prep_s.float().reshape(-1)).values
        same_n = prep_s.numel() == scales_kn.numel() and prep_w.numel() * prep_w.element_size() == codes_kn.numel()
        t = torch.tensor(True, device=a.device)
        return torch.stack([~((a == b).all()) if same_n else t, (sa != sb).any() if same_n else t])

    check_names = ("code bytes after prepare are no permutation of the checkpoint's", "scales after prepare are not the checkpoint's values")

    # --- checkpoint reading (CPU) ---
    def load_experts(self, layer: int, experts: Sequence[int]) -> Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]]:
        from safetensors import safe_open

        wm = _weight_map(self.ckpt)
        want: Dict[str, list] = {}
        for e in experts:
            pre = next((c.format(L=int(layer), e=int(e)) for c in EXPERT_PREFIXES if c.format(L=int(layer), e=int(e)) + "gate_proj.weight" in wm), None)
            if pre is None:
                raise V100ExpertsError(f"layer {layer} expert {e}: no gate_proj.weight under {EXPERT_PREFIXES}")
            for p in PROJ:
                for nm in ("weight", self.scale_names):
                    want.setdefault(wm[f"{pre}{p}.{nm}"], []).append((e, p, nm, f"{pre}{p}.{nm}"))
        got: Dict[int, Dict[str, Dict[str, torch.Tensor]]] = {e: {p: {} for p in PROJ} for e in experts}
        for fn, items in want.items():
            with safe_open(os.path.join(self.ckpt, fn), framework="pt") as f:
                for e, p, nm, k in items:
                    got[e][p][nm] = f.get_tensor(k)
        return {e: {p: (got[e][p]["weight"].view(torch.uint8), got[e][p][self.scale_names]) for p in PROJ} for e in experts}

    # --- payload fields (the raw record) ---
    def payload_shapes(self) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
        out = {}
        for p in PROJ:
            (n, k), sh = self.shapes(p)
            out[f"{p[:-5]}_w"] = ((n, k), torch.uint8)
            out[f"{p[:-5]}_s"] = (sh, torch.float32)
        return out


def Fp8Spec_expected_nk(H: int, I: int, proj: str) -> Tuple[int, int]:
    return (H, I) if proj == "down_proj" else (I, H)


#: nemochonk-1220: the projections of the one-matrix kind (Mistral Large 5: ``w1`` = up_proj [I, H], ``w2`` = down_proj [H, I]; no gate)
PROJ_ONE = ("up_proj", "down_proj")
#: |e2m1| of the 16 codes (OCP Microscaling: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives)
_E2M1_ABS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] * 2, dtype=torch.float32)


class Mxfp4Spec:
    fmt = "mxfp4"
    kernel = "mxfp4"
    group = 16
    code_unit_bits = 4
    prep_scale_dtype = torch.float16

    def __init__(self, ckpt: str, H: int, I: int):
        if H % 32 or I % 32:   # the e8m0 groups are 32 values along K; whether the stage takes K = 2880 (gpt-oss) is MEASURED at load (stage selfcheck)
            raise V100ExpertsError(f"MXFP4 on the TurboMind stages: hidden {H} and inter {I} must be multiples of 32 (the e8m0 scale groups)")
        self.ckpt, self.H, self.I = ckpt, H, I
        self.convention = self._probe(ckpt)
        #: nemochonk-1220: the Mistral checkpoint (convention "ml5") is the ONE-MATRIX kind: ``w1`` -> up_proj, ``w2`` -> down_proj, no gate
        self.gated = self.convention != "ml5"
        self.proj = PROJ if self.gated else PROJ_ONE
        self.subs: Tuple[int, ...] = load_forms().ml5_moe_sublayers(load_forms().read_ml5_params(ckpt) or {}) if not self.gated else ()

    @staticmethod
    def _probe(ckpt: str) -> str:
        wm = _weight_map(ckpt)
        for L in range(0, 8):
            for c in EXPERT_PREFIXES:
                if c.format(L=L, e=0) + "gate_proj.weight_packed" in wm:
                    return "ct"
            for c in LAYER_PREFIXES:
                if c.format(L=L) + "gate_up_proj_blocks" in wm:
                    return "gpt-oss"
        # nemochonk-1220: the Mistral format (params.json + consolidated index): layers.<mixer sublayer of MoE ordinal 0>.experts.0.w1.weight
        F = load_forms()
        p = F.read_ml5_params(ckpt)
        subs = F.ml5_moe_sublayers(p) if p is not None else ()
        if subs and f"layers.{subs[0]}.experts.0.w1.weight" in wm and f"layers.{subs[0]}.experts.0.w1.weight_scale" in wm:
            return "ml5"
        raise V100ExpertsError(f"{ckpt}: no MXFP4 routed-expert tensors (weight_packed + weight_scale, or gate_up_proj_blocks / _scales, or the Mistral "
                               "layers.<n>.experts.<e>.w1 / w2 weight + weight_scale)")

    def shapes(self, proj: str):
        n, k = Fp8Spec_expected_nk(self.H, self.I, proj)
        return (n, k // 2), (n, k // 32)

    def admit(self, rec: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
        """nemochonk-1219 (e17): the scale codes BELOW the fp16 range (< E8M0_MIN) of one expert's raw record that may be held as an exact 0 --
        only where that provably changes NO output value, checked on the record itself, never assumed:

          * a first-GEMM projection (gate / up; rows = hidden units): a unit with such a scale must be DEAD -- its column of the down matrix is
            exactly zero (every code 0 or -0), so its contribution to the output is exactly 0 with any scale;
          * the down projection: all 32 codes of the group of such a scale must be zero.

        Returns ``{proj: bool mask [N, K/32] of the admitted scales}`` (empty: every scale is in range); any other scale below the range is the
        named refusal of before. A code above E8M0_MAX is never admitted (:meth:`to_kernel`).

        Mistral Large 5 (the first checkpoint with such scales; counted over all of it 19./20.12.2026): 17 798 259 of 1 409 286 144 w1 scales lie
        below code 103, down to 61 = 2^-66, in 6865 of 14336 experts -- hidden units whose w2 column is exactly zero (72 experts read, the 16
        with the most among them: 49739 of 49746 affected units; the float64 oracle's output with those scales as 0 is bit-equal, 0 of 14 155 776
        values differ). The one expert whose w1 rows AND w2 columns are both ~1e-7 (w2 scales below the range on non-zero codes) is NOT dead in
        this sense and stays refused: it must not be placed on this card."""
        out: Dict[str, torch.Tensor] = {}
        if rec.get("down_proj") is None:
            return out
        dw = rec["down_proj"][0].contiguous().view(torch.uint8)                  # [H, I/2]: two 4-bit codes a byte, the low nibble first
        ds = rec["down_proj"][1].contiguous().view(torch.uint8)                  # [H, I/32]
        col_zero: Optional[torch.Tensor] = None
        for p in ("gate_proj", "up_proj"):
            if rec.get(p) is None:
                continue
            e = rec[p][1].contiguous().view(torch.uint8)                         # [I, H/32]: a row = one hidden unit
            low = e < E8M0_MIN
            if not bool(low.any()):
                continue
            if col_zero is None:                                                 # [I]: the unit's column of the down matrix is exactly zero
                col_zero = torch.stack([((dw & 7) == 0).all(0), (((dw >> 4) & 7) == 0).all(0)], -1).reshape(-1)
            unit = low.any(1)
            if tuple(unit.shape) != tuple(col_zero.shape):
                raise V100ExpertsError(f"MXFP4 {p}: {int(unit.shape[0])} hidden units against {int(col_zero.shape[0])} columns of the down matrix")
            live = unit & ~col_zero.to(unit.device)
            if bool(live.any()):
                raise V100ExpertsError(
                    f"MXFP4 {p}: e8m0 scale codes {int(e.min())}..{int(e.max())} outside {E8M0_MIN}..{E8M0_MAX} (2^-24 .. 2^15) in {int(live.sum())} LIVE hidden "
                    f"unit(s) (first {torch.nonzero(live).flatten()[:4].tolist()}; {int(unit.sum())} units carry such a scale, {int((unit & ~live).sum())} of them "
                    "are dead: their column of the down matrix is exactly zero): the fp16 arithmetic of the V100 cannot hold such a scale exactly, and "
                    "a scale of a live unit is never rounded")
            out[p] = low
        low_d = ds < E8M0_MIN
        if bool(low_d.any()):
            z = ((dw & 7) == 0) & (((dw >> 4) & 7) == 0)                         # [H, I/2]: both codes of the byte are zero
            inert = z.reshape(z.shape[0], -1, 16).all(2)                         # [H, I/32]: all 32 codes of the scale's group
            live_d = low_d & ~inert
            if bool(live_d.any()):
                raise V100ExpertsError(
                    f"MXFP4 down_proj: e8m0 scale codes {int(ds.min())}..{int(ds.max())} outside {E8M0_MIN}..{E8M0_MAX} (2^-24 .. 2^15) on {int(live_d.sum())} "
                    f"group(s) with non-zero codes ({int(low_d.sum())} groups carry such a scale): the fp16 arithmetic of the V100 cannot hold such a "
                    "scale exactly, and a scale that scales a non-zero code is never rounded")
            out["down_proj"] = low_d
        return out

    def to_kernel(self, proj: str, w: torch.Tensor, s: torch.Tensor, low_ok: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """packed uint8 [N, K/2] + e8m0 bytes [N, K/32] -> codes [K, N] uint8 (0..15) + fp16 scales [K/16, N] (the 32-group's scale twice).
        ``low_ok`` (e17, :meth:`admit`): the scales below the fp16 range that are held as an exact 0 (a dead unit / a group of zero codes)."""
        (wn, wk), (sn, sk) = self.shapes(proj)
        if tuple(w.shape) != (wn, wk) or tuple(s.shape) != (sn, sk):
            raise V100ExpertsError(f"MXFP4 {proj}: weight {tuple(w.shape)} / scale {tuple(s.shape)}, expected {(wn, wk)} / {(sn, sk)}")
        e = s.contiguous().view(torch.uint8).to(torch.int32)
        low = e < E8M0_MIN
        bad = low if low_ok is None else (low & ~low_ok.to(low.device))
        if bool((bad | (e > E8M0_MAX)).any()):
            lo, hi = int(e.min()), int(e.max())
            raise V100ExpertsError(f"MXFP4 {proj}: e8m0 scale codes {lo}..{hi} outside {E8M0_MIN}..{E8M0_MAX} (2^-24 .. 2^15): the fp16 arithmetic of the "
                                   "V100 cannot hold such a scale exactly; this path never rounds a checkpoint scale")
        v = torch.exp2((e - 127).to(torch.float32)).to(torch.float16)           # exact: powers of two within the fp16 range
        if low_ok is not None and bool(low.any()):
            v = torch.where(low, torch.zeros((), dtype=v.dtype, device=v.device), v)   # an admitted scale: exactly 0 (never a rounded subnormal)
        sc16 = v.repeat_interleave(2, 1).t().contiguous()                        # [K/16, N]
        wb = w.contiguous()
        codes = torch.stack([wb & 15, wb >> 4], -1).reshape(wb.shape[0], -1).t().contiguous()   # [K, N]
        return codes, sc16

    def from_kernel(self, proj: str, codes_kn: torch.Tensor, scales_kn: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c = codes_kn.t().contiguous()
        w = (c[:, 0::2] | (c[:, 1::2] << 4)).contiguous()
        sf = scales_kn.float().t().contiguous()                                  # [N, K/16]
        if not torch.equal(sf[:, 0::2], sf[:, 1::2]):
            raise V100ExpertsError(f"MXFP4 {proj}: the two 16-groups of a 32-group carry different scales: not an MXFP4 slot")
        m, ex = torch.frexp(sf[:, 0::2])                                         # 2^(e-127) = 0.5 * 2^ex  ->  e = ex - 1 + 127
        if not bool((m == 0.5).all()):
            raise V100ExpertsError(f"MXFP4 {proj}: a stored scale is not a power of two" + (
                " (a scale held as 0: a dead unit's scale below the fp16 range was admitted at the load, Mxfp4Spec.admit -- this slot's record is the "
                "checkpoint's, it cannot be rebuilt from the arena)" if bool((sf == 0).any()) else ""))
        return w, (ex.to(torch.int32) - 1 + 127).to(torch.uint8).contiguous()

    def checks(self, codes_kn, scales_kn, prep_w, prep_s) -> torch.Tensor:
        a = torch.bincount(codes_kn.reshape(-1).long(), minlength=16)
        b8 = _flat_bytes(prep_w)
        b = torch.bincount(torch.stack([b8 & 15, b8 >> 4], -1).reshape(-1).long(), minlength=16)
        sa = torch.sort(scales_kn.float().reshape(-1)).values
        sb = torch.sort(prep_s.float().reshape(-1)).values
        same_n = prep_s.numel() == scales_kn.numel() and b8.numel() * 2 == codes_kn.numel()
        t = torch.tensor(True, device=a.device)
        return torch.stack([~((a == b).all()) if same_n else t, (sa != sb).any() if same_n else t])

    check_names = ("e2m1 nibbles after prepare are no permutation of the checkpoint's", "scales after prepare are not the checkpoint's 2^(e-127)")

    def _tensor_names(self, layer: int, e: int, proj: str) -> Optional[Tuple[str, str]]:
        """(codes, scales) tensor names of one projection of a per-expert convention (``ml5`` / ``ct``); None = the convention stores layers fused (gpt-oss)."""
        if self.convention == "ml5":
            return tuple(f"layers.{self.subs[int(layer)]}.experts.{int(e)}.{'w1' if proj == 'up_proj' else 'w2'}.{nm}" for nm in ("weight", "weight_scale"))  # type: ignore[return-value]
        if self.convention == "ct":
            wm = _weight_map(self.ckpt)
            pre = next((c.format(L=int(layer), e=int(e)) for c in EXPERT_PREFIXES if c.format(L=int(layer), e=int(e)) + "gate_proj.weight_packed" in wm), None)
            if pre is None:
                raise V100ExpertsError(f"layer {layer} expert {e}: no gate_proj.weight_packed under {EXPERT_PREFIXES}")
            return f"{pre}{proj}.weight_packed", f"{pre}{proj}.weight_scale"
        return None

    def refused_experts(self, layer: int, experts: Sequence[int]) -> List[Tuple[int, str]]:
        """nemochonk-1220 (v100 S1): the experts of ``layer`` whose record :meth:`admit` REFUSES -- the same function the load runs (``write_slot``), never a
        second rule: ``[(expert, the refusal's text)]``. Reads only what ``admit`` reads -- the first matrices' scales, the down matrix's scales, and the
        down matrix's codes of an expert that has a scale below the fp16 range (the first matrices' codes never); ONE ``safe_open`` per shard and call.
        A fused convention (gpt-oss) reads the whole records."""
        from safetensors import safe_open

        experts = [int(e) for e in experts]
        if not experts:
            return []
        if self._tensor_names(int(layer), experts[0], "down_proj") is None:
            recs = self.load_experts(int(layer), experts)
            out = []
            for e in experts:
                try:
                    self.admit(recs[e])
                except V100ExpertsError as exc:
                    out.append((e, str(exc)))
            return out
        wm = _weight_map(self.ckpt)
        first = [p for p in self.proj if p != "down_proj"]
        names = {e: {p: self._tensor_names(int(layer), e, p) for p in self.proj} for e in experts}
        handles: Dict[str, Any] = {}

        def get(name: str) -> torch.Tensor:
            fn = wm[name]
            f = handles.get(fn)
            if f is None:
                f = handles[fn] = safe_open(os.path.join(self.ckpt, fn), framework="pt").__enter__()
            return f.get_tensor(name).contiguous().view(torch.uint8)

        out: List[Tuple[int, str]] = []
        try:
            for e in experts:
                sc = {p: get(names[e][p][1]) for p in self.proj}
                if not any(bool((sc[p] < E8M0_MIN).any()) or bool((sc[p] > E8M0_MAX).any()) for p in self.proj):
                    continue                                                          # every scale in range: admit has nothing to decide
                rec: Dict[str, Any] = {p: (None, sc[p]) for p in first}
                rec["down_proj"] = (get(names[e]["down_proj"][0]), sc["down_proj"])
                try:
                    self.admit(rec)
                except V100ExpertsError as exc:
                    out.append((e, str(exc)))
                    continue
                hi = [p for p in self.proj if bool((sc[p] > E8M0_MAX).any())]
                if hi:                                                                # never admitted (to_kernel refuses a code above the range)
                    out.append((e, f"MXFP4 {hi[0]}: e8m0 scale codes above {E8M0_MAX} (2^15): the fp16 arithmetic of the V100 cannot hold such a scale"))
        finally:
            for f in handles.values():
                try:
                    f.__exit__(None, None, None)
                except Exception:  # noqa: BLE001
                    pass
        return out

    def load_experts(self, layer: int, experts: Sequence[int]) -> Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]]:
        from safetensors import safe_open

        wm = _weight_map(self.ckpt)
        out: Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}
        if self.convention == "ml5":
            # nemochonk-1220: ``layer`` = the MoE ORDINAL; the checkpoint files the block's experts under its mixer's sublayer. ONE safe_open per shard and call
            # (every open parses the shard's whole JSON header, 1.9-2.5 MB on these shards -- e12: one open per tensor cost ~114 ms an expert)
            if not 0 <= int(layer) < len(self.subs):
                raise V100ExpertsError(f"MoE ordinal {layer} outside 0..{len(self.subs) - 1} ({self.ckpt}/params.json)")
            want: Dict[str, list] = {}
            for e in experts:
                for p, m in (("up_proj", "w1"), ("down_proj", "w2")):
                    for nm in ("weight", "weight_scale"):
                        k = f"layers.{self.subs[int(layer)]}.experts.{int(e)}.{m}.{nm}"
                        if k not in wm:
                            raise V100ExpertsError(f"MoE ordinal {layer} expert {e}: no tensor {k!r} in {self.ckpt}")
                        want.setdefault(wm[k], []).append((int(e), p, nm, k))
            got: Dict[int, Dict[str, Dict[str, torch.Tensor]]] = {int(e): {p: {} for p in PROJ_ONE} for e in experts}
            if shard_offsets_on():
                # nemochonk-1221 (k48): every shard's header is parsed ONCE
                # (its tensor offsets kept), a tensor is ONE positioned read of its bytes -- before: a safe_open per shard and call, i.e. the
                # 1.9-2.5 MB JSON header parsed again for every expert a V100 lands (~25-30 ms a load on the lane thread)
                for fn, items in want.items():
                    path = os.path.join(self.ckpt, fn)
                    for e, p, nm, k in items:
                        got[e][p][nm] = read_raw_u8(path, k)
                for e in experts:
                    out[int(e)] = {p: (got[int(e)][p]["weight"], got[int(e)][p]["weight_scale"]) for p in PROJ_ONE}
                return out
            for fn, items in want.items():
                with safe_open(os.path.join(self.ckpt, fn), framework="pt") as f:
                    for e, p, nm, k in items:
                        got[e][p][nm] = f.get_tensor(k)
            for e in experts:
                out[int(e)] = {p: (got[int(e)][p]["weight"].contiguous().view(torch.uint8), got[int(e)][p]["weight_scale"].contiguous().view(torch.uint8))
                               for p in PROJ_ONE}
            return out
        if self.convention == "ct":
            for e in experts:
                pre = next(c.format(L=int(layer), e=int(e)) for c in EXPERT_PREFIXES
                           if c.format(L=int(layer), e=int(e)) + "gate_proj.weight_packed" in wm)
                out[e] = {}
                for p in PROJ:
                    t = {}
                    for nm in ("weight_packed", "weight_scale"):
                        k = f"{pre}{p}.{nm}"
                        with safe_open(os.path.join(self.ckpt, wm[k]), framework="pt") as f:
                            t[nm] = f.get_tensor(k)
                    out[e][p] = (t["weight_packed"].view(torch.uint8), t["weight_scale"].view(torch.uint8))
            return out
        # gpt-oss: per-layer fused tensors, gate / up rows interleaved (row 2i = gate i, 2i+1 = up i); expert biases must be zero
        pre = next(c.format(L=int(layer)) for c in LAYER_PREFIXES if c.format(L=int(layer)) + "gate_up_proj_blocks" in wm)
        T: Dict[str, Dict[int, torch.Tensor]] = {}
        for nm in ("gate_up_proj_blocks", "gate_up_proj_scales", "down_proj_blocks", "down_proj_scales", "gate_up_proj_bias", "down_proj_bias"):
            k = pre + nm
            if k in wm:
                with safe_open(os.path.join(self.ckpt, wm[k]), framework="pt") as f:
                    sl = f.get_slice(k)
                    T[nm] = {e: sl[e:e + 1][0] for e in experts}          # one expert's rows at a time (the fused tensor is ~800 MB per layer)
        for b in ("gate_up_proj_bias", "down_proj_bias"):
            if b in T and any(bool((T[b][e] != 0).any()) for e in experts):
                raise V100ExpertsError(f"layer {layer}: {b} is non-zero -- the V100 expert has no bias term; computing without it would be another model")
        for e in experts:
            gub, gus = T["gate_up_proj_blocks"][e], T["gate_up_proj_scales"][e]
            gub = gub.reshape(gub.shape[0], -1)
            out[e] = {"gate_proj": (gub[0::2].contiguous().view(torch.uint8), gus[0::2].contiguous().view(torch.uint8)),
                      "up_proj": (gub[1::2].contiguous().view(torch.uint8), gus[1::2].contiguous().view(torch.uint8)),
                      "down_proj": (T["down_proj_blocks"][e].reshape(self.H, -1).contiguous().view(torch.uint8),
                                    T["down_proj_scales"][e].contiguous().view(torch.uint8))}
        return out

    def payload_shapes(self) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
        out = {}
        for p in self.proj:      # nemochonk-1220: the one-matrix kind carries up (w1) + down (w2) only
            (wn, wk), (sn, sk) = self.shapes(p)
            out[f"{p[:-5]}_w"] = ((wn, wk), torch.uint8)
            out[f"{p[:-5]}_s"] = ((sn, sk), torch.uint8)
        return out


_WM: Dict[str, dict] = {}
#: the weight-map files of a checkpoint, in the order they are tried (nemochonk-1220: the Mistral format ships consolidated.safetensors.index.json)
_INDEX_FILES = ("model.safetensors.index.json", "consolidated.safetensors.index.json")


def _weight_map(ckpt: str) -> dict:
    wm = _WM.get(ckpt)
    if wm is None:
        for fn in _INDEX_FILES:
            path = os.path.join(ckpt, fn)
            if os.path.exists(path):
                with open(path) as f:
                    wm = json.load(f)["weight_map"]
                break
        else:   # neither: the error of before (FileNotFoundError of the first name)
            with open(os.path.join(ckpt, _INDEX_FILES[0])) as f:
                wm = json.load(f)["weight_map"]
        _WM.clear()
        _WM[ckpt] = wm
    return wm


#: nemochonk-1221 (k48): the safetensors dtypes' item sizes (a raw read returns the bytes as uint8, the last dimension x the item size -- what
#: ``.contiguous().view(torch.uint8)`` of the loaded tensor gave)
_ST_ITEM = {"U8": 1, "I8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "F8_E4M3FN": 1, "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
            "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8}
#: shard path -> (data start, {tensor: (dtype, shape, begin, end)}, file descriptor)
_SHARDS: Dict[str, Tuple[int, Dict[str, Tuple[str, Tuple[int, ...], int, int]], int]] = {}


def shard_offsets_on() -> bool:
    """``FLLIPER_FORMHP_V100_SHARD_OFFSETS`` (default ON): a V100 member reads checkpoint tensors by their cached offsets; 0 = a safe_open per shard and call."""
    return str(os.environ.get("FLLIPER_FORMHP_V100_SHARD_OFFSETS", "1")).strip().lower() not in ("0", "false", "off", "no", "")


def _shard(path: str) -> Tuple[int, Dict[str, Tuple[str, Tuple[int, ...], int, int]], int]:
    got = _SHARDS.get(path)
    if got is None:
        fd = os.open(path, os.O_RDONLY)
        head = os.pread(fd, 8, 0)
        n = int.from_bytes(head, "little")
        hdr = json.loads(os.pread(fd, n, 8))
        tab = {k: (str(v["dtype"]), tuple(int(d) for d in v["shape"]), int(v["data_offsets"][0]), int(v["data_offsets"][1]))
               for k, v in hdr.items() if k != "__metadata__"}
        got = _SHARDS[path] = (8 + n, tab, fd)
    return got


def read_raw_u8(path: str, name: str) -> torch.Tensor:
    """One checkpoint tensor's bytes as uint8 [*shape[:-1], shape[-1] x item size] by ONE positioned read (the shard's header parsed once)."""
    start, tab, fd = _shard(path)
    dt, shape, b, e = tab[name]
    buf = os.pread(fd, e - b, start + b)
    if len(buf) != e - b:
        raise V100ExpertsError(f"{path}: short read of {name} ({len(buf)} of {e - b} bytes)")
    item = _ST_ITEM.get(dt)
    if item is None:
        raise V100ExpertsError(f"{path}: tensor {name} has the unknown safetensors dtype {dt}")
    t = torch.frombuffer(bytearray(buf), dtype=torch.uint8)
    return t.view(*(tuple(shape[:-1]) + (int(shape[-1]) * item,))) if shape else t


def spec_for(fmt: str, ckpt: str, H: int, I: int):
    return {"fp8": Fp8Spec, "mxfp4": Mxfp4Spec}[fmt](ckpt, H, I)


#: nemochonk-1220 (v100 S1): the boot's count of the cells an sm70 card cannot hold (``sm70_refused_cells``) -- the line the host writes
SM70_MARK = "FORMHP-V100-ADMIT"


def sm70_refused_cells(model_dir: str, *, threads: int = 8, log: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """nemochonk-1220 (v100 S1): every (layer, expert) cell of the checkpoint a V100 (sm_70, fp16 arithmetic) can NOT hold without
    changing a value -- :meth:`Mxfp4Spec.admit` (the load's own check, e17) over EVERY expert of an MXFP4 checkpoint, counted at the boot (the host;
    the ranks get the list through the plan's gather). No special case: whatever admit refuses (Mistral Large 5, 20.12.: one cell, MoE ordinal 0
    expert 74, w1 / w2 ~1e-7 on live units). Other formats: no such scale, the list is empty. -> ``{"cells": [(layer, expert), ...], "why": {cell: text},
    "experts": n, "s": seconds, "format": fmt, "line": the FORMHP-V100-ADMIT line}``. Raises only on an unreadable checkpoint of the format."""
    import concurrent.futures as cf

    t0 = time.time()
    F = load_forms()
    if not F.readable(model_dir):
        return {"cells": [], "why": {}, "experts": 0, "s": 0.0, "format": "-",
                "line": f"{SM70_MARK} {model_dir!r} has no readable config.json / params.json / .gguf: nothing to count (the V100 kernel selection names it)"}
    try:
        sel = F.select_for_checkpoint(model_dir)
    except F.V100FormRefused as exc:   # no V100 kernel for this checkpoint at all: the plan's V100 cap refuses it by name (formhp_construct._v100_cap)
        return {"cells": [], "why": {}, "experts": 0, "s": 0.0, "format": "-", "line": f"{SM70_MARK} nothing to count: {exc}"}
    res: Dict[str, Any] = {"cells": [], "why": {}, "experts": 0, "s": 0.0, "format": sel.format}
    if sel.format != "mxfp4":
        res["line"] = f"{SM70_MARK} format={sel.format}: no scale outside the fp16 range is possible here -- nothing to count, every cell is admitted"
        return res
    g = sel.geometry
    spec = Mxfp4Spec(model_dir, int(g.hidden), int(g.inter))
    n_layers, n_exp = int(g.n_layers), int(g.n_experts)

    def one(L: int) -> List[Tuple[int, int, str]]:
        return [(L, e, why) for e, why in spec.refused_experts(L, range(n_exp))]

    found: List[Tuple[int, int, str]] = []
    with cf.ThreadPoolExecutor(max_workers=max(1, int(threads)), thread_name_prefix="v100-admit") as pool:
        for part in pool.map(one, range(n_layers)):
            found.extend(part)
    found.sort()
    res["cells"] = [(int(L), int(e)) for L, e, _w in found]
    res["why"] = {(int(L), int(e)): w for L, e, w in found}
    res["experts"] = n_layers * n_exp
    res["s"] = round(time.time() - t0, 2)
    res["line"] = (f"{SM70_MARK} format=mxfp4 kind={getattr(sel, 'kind', '?')} counted {n_layers * n_exp} experts ({n_layers} layers x {n_exp}) in {res['s']} s with "
                   f"Mxfp4Spec.admit (the load's own check): {len(found)} cell(s) NOT admitted on an sm70 card"
                   + (": " + "; ".join(f"layer {L} expert {e} ({w[:160]})" for L, e, w in found[:4]) + (" ..." if len(found) > 4 else "") if found else ""))
    if log is not None:
        log(res["line"])
    return res


# ------------------------------------------------------------------------------------------------------------------------------------
class TmWork:
    def __init__(self, T: int, H: int, dev):
        if not 1 <= T <= DECODE_WORK_MAX_TOKENS:
            raise V100ExpertsError(f"TmWork: T={T} outside 1..{DECODE_WORK_MAX_TOKENS}")
        self.T = T
        self.out = torch.zeros(T, H, dtype=torch.float32, device=dev)


class V100ExpertsTm:
    """FP8 / MXFP4 experts (``form`` grouped: TurboMind stages over a prepared arena). Surface = the other V100 expert classes."""

    form = "grouped"

    def __init__(self, ckpt: str, assignment: Mapping[int, Sequence[int]], device, *, selection=None, prefill_slab_tokens: int = 2048,
                 so_dir: str = DEFAULT_SO_DIR, log: Optional[Callable[[str], None]] = print, negative_control: bool = True,
                 spare: int = 0, interleaved: bool = False, ops: Any = None, spare_booked: Any = None,
                 prefill_ladder: Optional[Sequence[int]] = None, prefill_graph: bool = True, grouped: Any = "auto"):
        F = load_forms()
        self.F = F
        if selection is None:
            selection = F.select_for_checkpoint(ckpt)
        if selection.format not in ("fp8", "mxfp4"):
            raise V100ExpertsError(f"V100ExpertsTm computes fp8 / mxfp4; got {selection.on_line()}")
        if interleaved:
            raise V100ExpertsError("interleaved W13 is an NVFP4 fast-form option only")
        self.selection, self.act, self.fmt = selection, selection.act, selection.format
        self.log = log or (lambda s: None)
        g = self.geom = selection.geometry
        self.H, self.I, self.E, self.K = int(g.hidden), int(g.inter), int(g.n_experts), int(g.top_k)
        self.spec = spec_for(self.fmt, ckpt, self.H, self.I)
        self.group = self.spec.group
        # nemochonk-1220 (v100 S1): the expert KIND -- gated SwiGLU (gate | up in the first stage, 2I wide) or ONE first matrix (w1, I wide) with the clamped
        # ReLU^2 (formhp_v100_forms.Selection.kind). The selection (host and card agree on it) and the checkpoint's own tensors must say the same.
        self.gated = bool(getattr(selection, "gated", True))
        self.clamp = float(getattr(selection, "clamp", 0.0) or 0.0)
        if self.gated != bool(getattr(self.spec, "gated", True)):
            raise V100ExpertsError(f"the selection's expert kind ({getattr(selection, 'kind', '?')}) and the checkpoint's tensors "
                                   f"({getattr(self.spec, 'convention', self.fmt)}: {'gate + up + down' if getattr(self.spec, 'gated', True) else 'w1 + w2, no gate'}) disagree")
        self.n1 = 2 * self.I if self.gated else self.I     # width of the first stage's output: gate | up, or w1 alone
        #: the member contract's prefill words (formhp_onecat_tier.build_onecat_experts): the TurboMind form has no prefill PIECE graph -- a prefill window runs
        #: through ``_prefill`` (the slabs of ``partial``); kept for the log, nothing is built from them
        self.prefill_ladder = tuple(int(b) for b in prefill_ladder) if prefill_ladder else None
        self.prefill_graph = bool(prefill_graph)
        self.ops = ops if ops is not None else TmOps(so_dir)
        self.dev = dev = torch.device(device)
        self.card = str(dev)
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
            p = torch.cuda.get_device_properties(dev)
            if getattr(self.ops, "needs_sm70", True) and (p.major, p.minor) != (7, 0):
                raise V100ExpertsError(f"{dev} is {p.name} cc{p.major}.{p.minor}; these kernels are sm_70 only")
            self.card = p.name
        self.ckpt, self.slab, self.spare = ckpt, int(prefill_slab_tokens), _norm_spare(spare)
        self.layers = sorted(int(L) for L in assignment)
        self.experts: Dict[int, List[int]] = {}
        for L in self.layers:
            ex = [int(e) for e in assignment[L]]
            if len(set(ex)) != len(ex) or any(not 0 <= e < self.E for e in ex):
                raise V100ExpertsError(f"layer {L}: expert ids must be distinct in [0, {self.E})")
            if len(ex) > selection.max_experts_per_layer:
                raise V100ExpertsError(f"layer {L}: {len(ex)} experts > {selection.max_experts_per_layer} ({selection.on_line()})")
            self.experts[L] = ex
        self.li = {L: i for i, L in enumerate(self.layers)}
        self.cap = {L: min(self.E, len(self.experts[L]) + _sp(self.spare, L)) for L in self.layers}
        H, I, n1 = self.H, self.I, self.n1
        probe = self._probe_shapes()
        self.probe = probe
        self.stage_check = self._stage_selfcheck()
        # nemochonk-1220 (v100, device 20.12.: compute_layer_us 429 against Qwen's 28.7): ONE start per stage over all local experts
        # (formhp_v100_tm_grouped) instead of 1Cat's loop of one start per expert -- checked here, before the arena; a failure is the named loop
        self._grouped: Any = None
        self.grouped_note = self._setup_grouped(grouped)
        slot = sum(int(torch.empty((), dtype=v["wdtype"]).element_size()) * _numel(v["wshape"]) +
                   int(torch.empty((), dtype=v["sdtype"]).element_size()) * _numel(v["sshape"]) for v in probe.values())
        S = self.slab
        R = S * self.K
        slab = S * H * 2 + R * n1 * 2 + R * I * 2 + R * H * 2 + S * H * 4 + R * H * 4
        # formhp-central-1118 ll (the member contract): ``spare_booked`` = the homes the host BOOKS per layer while ``spare`` is the VA rows the arena is born with
        # (free rows cost nothing until an expert lands on the demand-committed VMM arena): the plan prices the booked ones
        priced = self.cap if spare_booked is None else {L: min(self.E, len(self.experts[L]) + _sp(_norm_spare(spare_booked), L)) for L in self.layers}
        slots = sum(priced.values())
        # the measured inverse of prepare (export / PREPARE): per projection kind int64 src [k*n] + int64 scale src [kg*n] stay for the life of the process;
        # while measuring, units() keeps ~6 int64 [k*n] temporaries (code planes, the value map lookups, the sort) -> peak
        kn = {key: (k * n, (k // self.group) * n) for key, (k, n) in (("13", (H, n1)), ("2", (I, H)))}
        inv_keep = sum(8 * (a + b) for a, b in kn.values())
        inv_peak = 8 * 6 * max(a for a, _b in kn.values())
        self.plan = dict(slots=slots, slot_bytes=slot, arena=slots * slot, prefill=slab, decode=0, tables=0, inverse=inv_keep, inverse_peak=inv_peak,
                         total=slots * slot + slab + inv_keep)
        if dev.type == "cuda":
            free, _t = torch.cuda.mem_get_info(dev)
            margin = (free - self.plan["total"] - self.plan["inverse_peak"]) >> 20
            self.log(f"[v100x] VRAM plan {dev} ({self.card}) {self.fmt.upper()} TurboMind grouped H{H} I{I} E{self.E} top{self.K}"
                     f"{'' if self.gated else ' kind ' + str(getattr(selection, 'kind', '?'))}: arena {slots} slots x {slot} B = "
                     f"{self.plan['arena'] >> 20} MiB, slab {S} tok = {slab >> 20} MiB, measured inverse {inv_keep >> 20} MiB (+ {inv_peak >> 20} MiB peak while "
                     f"measuring) -> total {self.plan['total'] >> 20} MiB of {free >> 20} MiB free: margin {margin} MiB")
            if self.plan["total"] + self.plan["inverse_peak"] > free:
                raise V100ExpertsError(f"{dev}: the {self.fmt} plan needs {(self.plan['total'] + self.plan['inverse_peak']) >> 20} MiB, only {free >> 20} MiB free")
            if margin < PLAN_FREE_MIB:
                self.log(f"[v100x] WARNING margin {margin} MiB < planning target {PLAN_FREE_MIB} MiB (soft line, continuing)")
        n = {L: max(1, self.cap[L]) for L in self.layers}
        p13, p2 = probe["13"], probe["2"]
        # v100lend-peer-1110 (contract v2, variant b): every field is ONE fixed VMM region, the layers back to back; an episode un-maps the lent tails, no address moves.
        # No VMM (a CPU device, a driver without it, a refused boot commit): the old plain allocation below, ``vmm_why`` names it, the Join says geometry.backend=none.
        self.vmm, _vt, self.vmm_why = (None, None, "cpu device") if dev.type != "cuda" else load_vmm().alloc_layer_fields(
            dev, {"w13": (p13["wshape"], p13["wdtype"], 0), "s13": (p13["sshape"], p13["sdtype"], 0), "w2": (p2["wshape"], p2["wdtype"], 0),
                  "s2": (p2["sshape"], p2["sdtype"], 0)}, n, self.layers, self.log)
        if self.vmm is not None:
            self.w13, self.s13, self.w2, self.s2 = _vt["w13"], _vt["s13"], _vt["w2"], _vt["s2"]
        else:
            self.w13 = {L: torch.zeros((n[L],) + p13["wshape"], dtype=p13["wdtype"], device=dev) for L in self.layers}
            self.s13 = {L: torch.zeros((n[L],) + p13["sshape"], dtype=p13["sdtype"], device=dev) for L in self.layers}
            self.w2 = {L: torch.zeros((n[L],) + p2["wshape"], dtype=p2["wdtype"], device=dev) for L in self.layers}
            self.s2 = {L: torch.zeros((n[L],) + p2["sshape"], dtype=p2["sdtype"], device=dev) for L in self.layers}
        self.g2l = torch.full((len(self.layers), self.E), -1, dtype=torch.int32, device=dev)
        for L in self.layers:
            if self.experts[L]:
                self.g2l[self.li[L], torch.tensor(self.experts[L], device=dev)] = torch.arange(len(self.experts[L]), dtype=torch.int32, device=dev)
        mx = max([self.cap[L] for L in self.layers] or [1])
        self.dense_ids = torch.arange(max(self.E, mx), dtype=torch.int32, device=dev)
        self.ar64 = torch.arange(mx + 1, dtype=torch.int64, device=dev)
        self.ptrs: Dict[int, Optional[tuple]] = {}
        self.work: Dict[int, TmWork] = {}
        self.load_report: Dict[int, dict] = {}
        self._inv: Optional[dict] = None
        self.export_error: Optional[str] = None
        t_all = time.time()
        for L in self.layers:
            self._load_layer(L)
            self.log(f"[v100x] layer {L:2d}: {len(self.experts[L])} experts ({self.fmt}), checks {self.load_report[L]}")
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        self.load_s = time.time() - t_all
        self.log(f"[v100x] loaded {len(self.layers)} layers ({self.fmt}) in {self.load_s:.1f}s"
                 + (f"; allocated {torch.cuda.memory_allocated(dev) >> 20} MiB, free {torch.cuda.mem_get_info(dev)[0] >> 20} MiB" if dev.type == "cuda" else ""))
        _yb = self.y_bound_line()          # nemochonk-1220: the one-matrix kind's fp16 range of the second stage (an instrument)
        if _yb:
            self.log(_yb)
        self.log(selection.on_line("peer-lib", device=str(dev), experts_loaded=sum(len(v) for v in self.experts.values()), ops=self.ops.name))

        if not self.gated:   # nemochonk-1220: the one-matrix kind's activation kernel is checked against its definition NOW, at load
            self._act_check()
        _gt = self._grouped_timing()   # nemochonk-1220: the instrument of the grouped stage (eager, one layer, both ways) -- and the TurboMind tuning of its decode key
        if _gt:
            self.log(_gt)
        _lc = self._live_check()        # nemochonk-1220 (v10): the live slab of the prefill pieces against the host-read slab, at load (verifies the route first)
        if _lc:
            self.log(_lc)
        # formhp-v100-launches-1107: the route check (verify: Triton JIT + kernels on the card) and the scratch happen NOW, at load, never between two rounds
        if self._route_mod() is not None and hasattr(self, "_route_work"):
            self._route_work()
    def _probe_shapes(self) -> Dict[str, dict]:
        """Shapes of the prepared arena from ONE prepare call per projection kind (the layout belongs to the op, not to this file). A build whose
        prepare refuses this (k, n) is a NAMED, measured refusal."""
        H, I, dev = self.H, self.I, self.dev
        probe = {}
        for key, (k, n) in (("13", (H, self.n1)), ("2", (I, H))):   # nemochonk-1220: the first stage is n1 wide (gate | up = 2I, or w1 = I)
            codes = torch.zeros(k, n, dtype=torch.float8_e4m3fn if self.fmt == "fp8" else torch.uint8, device=dev)
            sc = torch.ones(k // self.group, n, dtype=self.spec.prep_scale_dtype, device=dev)
            try:
                r = self.ops.prepare(self.spec.kernel, codes, sc, self.group)
                probe[key] = dict(wshape=tuple(r[0].shape), wdtype=r[0].dtype, sshape=tuple(r[1].shape), sdtype=r[1].dtype, meta=(int(r[2][0]), int(r[2][1])))
            except Exception as exc:  # noqa: BLE001
                raise V100ExpertsError(f"{self.fmt} prepare [k={k}, n={n}, group {self.group}] does not run on this build: {type(exc).__name__}: "
                                       f"{str(exc).splitlines()[0][:140] if str(exc) else ''} -- measured at load") from exc
        return probe

    # ------------------------------------------------------------------------------------------------ stage selfcheck (measured, not assumed)
    def _stage_selfcheck(self) -> str:
        """Before anything is loaded: the TurboMind stage computes THIS checkpoint's shapes (k, n) correctly on this card. Two small experts with random
        codes / scales go through prepare -> strided pointers -> stage and are compared with the fp32 product of the same kernel-form values. A shape
        the build does not take (a K that is no multiple of the kernel's tile, e.g. gpt-oss hidden 2880) is then a NAMED, MEASURED refusal -- never a
        rule written down from a guess, never padding of the weights."""
        spec, dev, ops, g = self.spec, self.dev, self.ops, self.group
        gen = torch.Generator().manual_seed(77)
        res = []
        for key, (k, n) in (("13", (self.H, self.n1)), ("2", (self.I, self.H))):
            kg = k // g
            ws, ss, refs = [], [], []
            for e in range(2):
                if self.fmt == "fp8":
                    codes = (torch.randn(k, n, generator=gen) * 0.5).clamp(-400, 400).to(torch.float8_e4m3fn)
                    val = codes.float()
                    sc = (torch.rand(kg, n, generator=gen) * 0.05 + 0.005)
                else:
                    codes = torch.randint(0, 16, (k, n), generator=gen, dtype=torch.uint8)
                    val = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])[codes.long()]
                    sc = torch.exp2(torch.randint(-9, -3, (kg, n), generator=gen).float()).to(torch.float16)
                r = ops.prepare(spec.kernel, codes.to(dev), sc.to(spec.prep_scale_dtype).to(dev), g)
                ws.append(r[0])
                ss.append(r[1])
                refs.append(val * sc.float().repeat_interleave(g, 0))
            m = self.probe[key]["meta"]
            # nemochonk-1221 (tmuaf): the pointer tables point INTO these two stacks -- held until the stage ran and synced (a
            # temporary freed after build_ptrs let x / out of the check take its memory: "computes wrong ... rel 1" / rel 3.6e3 on a healthy card)
            w_all, s_all = torch.stack(ws), torch.stack(ss)
            ptrs = ops.build_ptrs(w_all, s_all, m[0], m[1], 2)
            x = (torch.randn(4, k, generator=gen) * 0.5).half()
            offs = torch.tensor([0, 2, 4], dtype=torch.int32, device=dev)
            out = torch.zeros(4, n, dtype=torch.float16, device=dev)
            try:
                ops.stage(spec.kernel, out, x.to(dev), offs, torch.arange(2, dtype=torch.int32, device=dev), ptrs[0], ptrs[1], 2, k, n, g)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
            except Exception as exc:  # noqa: BLE001 -- the op refuses this (k, n)
                raise V100ExpertsError(f"{self.fmt} stage [k={k}, n={n}, group {g}] does not run on this build: {type(exc).__name__}: "
                                       f"{str(exc).splitlines()[0][:140] if str(exc) else ''} -- measured at load (V100-KERNEL selfcheck)") from exc
            del w_all, s_all, ptrs                                 # the stage ran and synced: the tables are no longer read
            want = torch.cat([x[:2].float() @ refs[0], x[2:].float() @ refs[1]])
            rel = float((out.float().cpu() - want).norm() / (want.norm() + 1e-9))
            if not rel < 2e-2:
                raise V100ExpertsError(f"{self.fmt} stage [k={k}, n={n}, group {g}] computes wrong on this build (rel {rel:.3g} against the fp32 product of the "
                                       "same values) -- measured at load (V100-KERNEL selfcheck); the shape is not served, nothing was padded")
            res.append(f"{key}:k{k}xn{n} rel {rel:.1e}")
        return "stage selfcheck " + ", ".join(res)

    # ------------------------------------------------------------------------------------------------ the grouped stage (nemochonk-1220, line v100)
    def _setup_grouped(self, grouped: Any) -> str:
        """``grouped`` = "auto" (the real one on a CUDA card with 1Cat's ops: formhp_v100_tm_grouped.open_grouped), None (the loop), or an object with
        ``stage`` (the CPU tests' emulation). Whatever it is, it computes only after :meth:`_grouped_selfcheck` passed; otherwise the 1Cat loop, by name."""
        TG = _sibling("formhp_v100_tm_grouped")
        if grouped is None:
            return "off (none given)"
        if not TG.enabled():
            self.log(f"[v100x] {TG.MARK} OFF ({TG.ENV}=0): 1Cat's loop, one start per local expert and stage -- bisect only")
            return "off (switch)"
        if self.spec.kernel == "fp8":
            return "fp8: 1Cat's own op"
        try:
            if isinstance(grouped, str):
                if self.dev.type != "cuda" or not isinstance(self.ops, TmOps):
                    return "off (no 1Cat ops on a CUDA card)"
                grouped = TG.open_grouped(self.log)
            note = self._grouped_selfcheck(grouped)
        except Exception as exc:  # noqa: BLE001 -- a build / symbol / check failure keeps the loop: a slow layer, never a dead rank
            why = f"{type(exc).__name__}: {str(exc).splitlines()[0][:240] if str(exc) else ''}"
            self.log(f"[v100x] {TG.MARK} FALLBACK to 1Cat's loop (one start per local expert and stage): {why}")
            return "fallback: " + why
        self._grouped = grouped
        self.log(f"[v100x] {TG.MARK} ON: one start per stage over all local experts of a layer ({getattr(grouped, 'name', '?')}, "
                 f"{getattr(grouped, 'lib_path', '-')}); {note}")
        return "on"

    def _grouped_selfcheck(self, grouped: Any) -> str:
        """Three experts with random kernel-form values per stage shape, ONE call: group 0 = 3 rows on slot 2, group 1 EMPTY, group 2 = 2 rows on slot 1,
        rows 5..6 in no group. Against the fp32 product of the same values (the tolerance of :meth:`_stage_selfcheck`), and rows outside every group
        keep their sentinel bit for bit."""
        spec, dev, ops, g = self.spec, self.dev, self.ops, self.group
        gen = torch.Generator().manual_seed(1220)
        res = []
        for key, (k, n) in (("13", (self.H, self.n1)), ("2", (self.I, self.H))):
            kg = k // g
            ws, ss, refs = [], [], []
            for _e in range(3):
                codes = torch.randint(0, 16, (k, n), generator=gen, dtype=torch.uint8)
                val = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])[codes.long()]
                sc = torch.exp2(torch.randint(-9, -3, (kg, n), generator=gen).float()).to(torch.float16)
                r = ops.prepare(spec.kernel, codes.to(dev), sc.to(spec.prep_scale_dtype).to(dev), g)
                ws.append(r[0])
                ss.append(r[1])
                refs.append(val * sc.float().repeat_interleave(g, 0))
            m = self.probe[key]["meta"]
            w_all, s_all = torch.stack(ws), torch.stack(ss)      # tmuaf: held until the stage ran and synced (the tables point into them)
            ptrs = ops.build_ptrs(w_all, s_all, m[0], m[1], 3)
            x = (torch.randn(7, k, generator=gen) * 0.5).half()
            offs = torch.tensor([0, 3, 3, 5], dtype=torch.int32, device=dev)
            ids = torch.tensor([2, 0, 1], dtype=torch.int32, device=dev)
            out = torch.full((7, n), 7.0, dtype=torch.float16, device=dev)
            grouped.stage(spec.kernel, out, x.to(dev), offs, ids, ptrs[0], ptrs[1], 3, k, n, g)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            del w_all, s_all, ptrs                                 # synced: the tables are no longer read
            o = out.float().cpu()
            want = torch.cat([x[0:3].float() @ refs[2], x[3:5].float() @ refs[1]])
            rel = float((o[:5] - want).norm() / (want.norm() + 1e-9))
            if not rel < 2e-2:
                raise V100ExpertsError(f"grouped stage [k={k}, n={n}] computes wrong (rel {rel:.3g} against the fp32 product of the same values, an empty group "
                                       "and a group -> slot map in the call)")
            if not bool((o[5:] == 7.0).all()):
                raise V100ExpertsError(f"grouped stage [k={k}, n={n}] wrote rows outside every group (rows 5..6 lost their sentinel)")
            res.append(f"{key}:k{k}xn{n} rel {rel:.1e}")
        return "grouped selfcheck " + ", ".join(res) + " (an empty group, slot map 2,0,1, rows outside every group untouched)"

    def _stage(self, kind: str, out, x, offs, ids, pw, ps, c: int, k: int, n: int, grp: int) -> None:
        """One TurboMind stage of a layer: the grouped call (ONE start over all ``c`` groups) when it passed its check, else 1Cat's op (its loop)."""
        gs = self._grouped
        if gs is not None and kind != "fp8":
            gs.stage(kind, out, x, offs, ids, pw, ps, c, k, n, grp)
        else:
            self.ops.stage(kind, out, x, offs, ids, pw, ps, c, k, n, grp)

    def _grouped_timing(self, rows: int = 4, reps: int = 10) -> Optional[str]:
        """The instrument of the grouped stage: one layer (the fullest), ``rows`` decode rows routed at random over ALL experts (most lanes foreign, as in
        a round), eager, both ways, CUDA events -- and the first eager call of the decode key tunes TurboMind's dispatch outside any capture.
        None without the grouped stage or off a CUDA card."""
        if self._grouped is None or self.dev.type != "cuda" or not self.layers:
            return None
        try:
            L = max(self.layers, key=lambda l_: self.cap[l_])
            if self.cap[L] == 0 or self.ptrs.get(L) is None:
                return None
            gen = torch.Generator().manual_seed(4242)
            h = (torch.randn(rows, self.H, generator=gen) * 0.5).to(torch.bfloat16).to(self.dev)
            ids = torch.stack([torch.randperm(self.E, generator=gen)[:self.K] for _ in range(rows)]).to(torch.int32).to(self.dev)
            w = torch.full((rows, self.K), 1.0 / self.K, dtype=torch.float32, device=self.dev)
            outs = {}
            us = {}
            keep = self._grouped
            for way, gs in (("loop", None), ("grouped", keep)):
                self._grouped = gs
                out = torch.zeros(rows, self.H, dtype=torch.float32, device=self.dev)
                self._moe(L, h, ids, w, out)   # warm (and the grouped decode key's TurboMind tuning, outside any capture)
                torch.cuda.synchronize(self.dev)
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(reps):
                    self._moe(L, h, ids, w, out)
                b.record()
                torch.cuda.synchronize(self.dev)
                us[way] = a.elapsed_time(b) * 1000.0 / reps
                outs[way] = out.clone()
            self._grouped = keep
            ref = outs["loop"]
            rel = float((outs["grouped"] - ref).norm() / (ref.norm() + 1e-9))
            hits = int((self.g2l[self.li[L]][ids.long().reshape(-1)] >= 0).sum())
            TG = _sibling("formhp_v100_tm_grouped")
            return (f"[v100x] {TG.MARK} timing layer {L} c={self.cap[L]} rows={rows} lanes={rows * self.K} (on this card {hits}), eager incl. route / act / "
                    f"combine: loop {us['loop']:.1f} us -> grouped {us['grouped']:.1f} us per layer; grouped vs loop rel {rel:.1e} (the graph's time is "
                    "FORMHP-CARDLOAD compute_layer_us)")
        except Exception as exc:  # noqa: BLE001 -- an instrument, never a dead rank
            return f"[v100x] {_sibling('formhp_v100_tm_grouped').MARK} timing not measured: {type(exc).__name__}: {str(exc)[:200]}"

    def _live_check(self, rows: Optional[int] = None) -> Optional[str]:
        """nemochonk-1220 (v10): the live slab (:meth:`_moe_live`, what every prefill piece computes) against the HOST-READ slab (v7's eager slab: the lane
        count read on the host, the buffers sized to it) on the fullest layer, eager, at load, at a width no routing program sorts (more than
        ``ROUTE_MAX_LANES`` lanes; ``rows`` = the rows, default the first multiple of 16 beyond it). The same stages: the rows must agree within the
        tolerance rule, and a slab without a lane on this card must be exactly 0. A failure is NAMED and the slabs keep the previous paths
        (``_live_ok`` False: the chain under capture, the host-read slab eager). None without the route kernels or without an expert held here."""
        if self.dev.type != "cuda" and rows is None:   # at load only on the card (the CPU tests call it with their rows)
            return None
        RT = self._route_mod()
        if RT is None or not self.layers:
            return None
        # the layer holding the most experts (with headroom every layer has the same slot count): at load, a host read per layer is fine
        L = max(self.layers, key=lambda l_: (int((self.g2l[self.li[l_]] >= 0).sum()), self.cap[l_]))
        c = int(self.cap[L])
        if c == 0 or self.ptrs.get(L) is None or int((self.g2l[self.li[L]] >= 0).sum()) == 0:
            return None
        why: Optional[str] = None
        said = (getattr(self, "_compact_said", False), getattr(self, "_compact_live_said", False))
        try:
            from flliper.srt.layers.formhp_tolerance import tol_pair

            K, H, dev = self.K, self.H, self.dev
            S = int(rows) if rows is not None else 16 * ((int(RT.ROUTE_MAX_LANES) // K) // 16 + 1)
            R = S * K
            row = self.g2l[self.li[L]]
            held = torch.nonzero(row >= 0).flatten().cpu()
            foreign = torch.nonzero(row < 0).flatten().cpu()
            gen = torch.Generator().manual_seed(1221)
            ids = torch.stack([torch.randperm(self.E, generator=gen)[:K] for _ in range(S)])
            ids[:, 0] = held[torch.randint(int(held.numel()), (S,), generator=gen)]        # every row has a lane here; the others mostly foreign
            ids = ids.to(torch.int32).to(dev)
            h = (torch.randn(S, H, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
            w = torch.softmax(torch.randn(S, K, generator=gen), 1).to(dev)
            self._compact_said = self._compact_live_said = True                          # the once-lines belong to the first REAL call
            ref = torch.zeros(S, H, dtype=torch.float32, device=dev)
            got = torch.zeros(S, H, dtype=torch.float32, device=dev)
            self._live_ok = False
            try:
                self._moe(L, h, ids, w, ref)                                              # the host-read slab (eager)
            finally:
                self._live_ok = True
            self._moe(L, h, ids, w, got)                                                  # the live slab
            nv = int((row[ids.long().reshape(-1)] >= 0).sum())
            none = foreign[torch.stack([torch.randperm(int(foreign.numel()), generator=gen)[:K] for _ in range(S)])].to(torch.int32).to(dev)
            z = torch.full((S, H), 7.0, dtype=torch.float32, device=dev)
            self._moe(L, h, none, w, z)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            ok, msg, _worst = tol_pair(ref.bfloat16(), got.bfloat16())
            if not bool(torch.isfinite(got).all()):
                why = "the live slab gave a non-finite row"
            elif not ok:
                why = f"the live slab differs from the host-read slab: {msg}"
            elif not bool((z == 0).all()):
                why = "a slab without a lane on this card is not exactly 0"
        except Exception as exc:  # noqa: BLE001 -- a kernel this card / Triton cannot lower keeps the previous paths, named; never a dead rank
            why = f"{type(exc).__name__}: {str(exc)[:240]}"
        finally:
            self._compact_said, self._compact_live_said = said
        self._live_ok = why is None
        if why is None:
            return (f"[v100x] FORMHP-V100-COMPACT live check ON layer {L} c={c} rows={S} lanes={R} (on this card {nv}): the live slab (no host read, only "
                    f"this card's lanes gathered / activated / summed) equals the host-read slab within the tolerance rule; a slab without a lane here is "
                    f"exactly 0 (v10)")
        return f"[v100x] FORMHP-V100-COMPACT live check FAILED layer {L} c={c}: {why} -- the slabs keep the chain (capture) / the host-read slab (eager)"

    # ------------------------------------------------------------------------------------------------ slots
    def slot(self, L: int, l: int) -> int:
        if not 0 <= int(l) < self.cap[L]:
            raise V100ExpertsError(f"layer {L}: local slot {l} outside 0..{self.cap[L] - 1}")
        return int(l)

    #: the largest number fp16 holds -- the TurboMind stages write their output in fp16
    FP16_MAX = 65504.0

    def _note_y_bound(self, cd: torch.Tensor, sd: torch.Tensor) -> None:
        """nemochonk-1220 (v100 S1), an INSTRUMENT of the one-matrix kind: the bound of the second stage's fp16 output at the activation's maximum
        (clamp^2: relu(clamp tanh(.))^2 <= clamp^2) -- ``|y_j| <= clamp^2 * sum_k |w2[j, k]|`` from the expert's own kernel-form codes / scales. A bound at
        or above 65504 COULD overflow the stage's fp16 output (never seen: 85 real experts of Mistral Large 5, 20.12.2026, largest bound 45032,
        karte/v100/fp16_bereich_*.txt). Accumulated on the device (no host read per expert), said once after the load."""
        lut = getattr(self, "_abs_lut", None)
        if lut is None or lut.device != cd.device:
            lut = self._abs_lut = _E2M1_ABS.to(cd.device)
        b = (lut[cd.long()] * sd.float().repeat_interleave(self.group, 0)).sum(0).max() * float(self.clamp) ** 2
        prev = getattr(self, "_ybound", None)
        self._ybound = b if prev is None else torch.maximum(prev, b)
        over = (b >= self.FP16_MAX).to(torch.int32)
        self._ybound_over = over if getattr(self, "_ybound_over", None) is None else self._ybound_over + over
        self._ybound_n = int(getattr(self, "_ybound_n", 0)) + 1

    def y_bound_line(self) -> Optional[str]:
        """The FORMHP-V100-ACT range line of the experts written so far (None for the gated kind / nothing written)."""
        if getattr(self, "_ybound", None) is None:
            return None
        b, over, n = float(self._ybound), int(self._ybound_over), int(getattr(self, "_ybound_n", 0))
        return (f"[v100x] FORMHP-V100-ACT range kind={getattr(self.selection, 'kind', '?')}: the second stage's fp16 output at the activation's maximum is "
                f"bounded by {b:.0f} over {n} experts (fp16 max {self.FP16_MAX:.0f}): " + ("no overflow possible" if over == 0 else
                f"WARNING {over} expert(s) at or above it COULD overflow the stage's fp16 output at an extreme input (an instrument: nothing refused)"))

    def _prep_one(self, proj: str, w: torch.Tensor, s: torch.Tensor, low_ok: Optional[torch.Tensor] = None):
        if low_ok is None:
            codes, sc = self.spec.to_kernel(proj, w.to(self.dev), s.to(self.dev))
        else:   # e17: scales of provably dead units, held as an exact 0 (Mxfp4Spec.admit)
            codes, sc = self.spec.to_kernel(proj, w.to(self.dev), s.to(self.dev), low_ok=low_ok.to(self.dev))
        return codes, sc

    def write_slot(self, L: int, l: int, rec: Mapping[str, Tuple[torch.Tensor, torch.Tensor]], where: str = "") -> torch.Tensor:
        """Write one expert (raw record {proj: (weight bytes, scale as shipped)}) into local slot ``l``; returns the bool check flags [4] on the card
        (not synchronised: the caller reads a batch of them)."""
        where = where or f"layer {L} slot {l}"
        s = self.slot(L, l)
        I = self.I
        _admit = getattr(self.spec, "admit", None)       # e17: MXFP4 scales below the fp16 range, admitted only for provably dead units
        ok = _admit(rec) if _admit is not None else {}
        if ok:
            self.dead_scales = int(getattr(self, "dead_scales", 0)) + sum(int(m.sum()) for m in ok.values())
            self.dead_scale_experts = int(getattr(self, "dead_scale_experts", 0)) + 1
        if not self.gated and rec.get("gate_proj") is not None:
            raise V100ExpertsError(f"{where}: a gate projection in a record of the one-matrix kind ({getattr(self.selection, 'kind', '?')})")
        cg, sg = self._prep_one("gate_proj", *rec["gate_proj"], low_ok=ok.get("gate_proj")) if self.gated else (None, None)
        cu, su = self._prep_one("up_proj", *rec["up_proj"], low_ok=ok.get("up_proj"))
        cd, sd = self._prep_one("down_proj", *rec["down_proj"], low_ok=ok.get("down_proj"))
        if self.gated:
            c13, s13 = torch.cat([cg, cu], 1).contiguous(), torch.cat([sg, su], 1).contiguous()    # [K, 2I] / [K/g, 2I]: gate first
        else:
            c13, s13 = cu, su                                                                         # nemochonk-1220: w1 alone, [K, I] / [K/g, I]
            self._note_y_bound(cd, sd)
        flags = []
        for key, codes, sc, wa, sa in (("13", c13, s13, self.w13[L], self.s13[L]), ("2", cd, sd, self.w2[L], self.s2[L])):
            r = self.ops.prepare(self.spec.kernel, codes, sc.to(self.spec.prep_scale_dtype), self.group)
            pr = self.probe[key]
            if tuple(r[0].shape) != pr["wshape"] or tuple(r[1].shape) != pr["sshape"] or (int(r[2][0]), int(r[2][1])) != pr["meta"]:
                raise V100ExpertsError(f"{where}: prepare returned {tuple(r[0].shape)}/{tuple(r[1].shape)}/{[int(x) for x in r[2]]}, the arena holds "
                                       f"{pr['wshape']}/{pr['sshape']}/{list(pr['meta'])}")
            wa[s].copy_(r[0])
            sa[s].copy_(r[1])
            flags.append(self.spec.checks(codes, sc, r[0], r[1]))
        return torch.cat(flags)

    def flags_error(self, flags: torch.Tensor) -> Optional[str]:
        """The named reason when the check flags returned by :meth:`write_slot` (one host read) say prepare did more than permute."""
        fl = flags.reshape(2, 2).cpu()
        if not bool(fl.any()):
            return None
        return "; ".join(n for n, x in zip(self.spec.check_names * 2, fl.flatten().tolist()) if x)

    def _vmm_tensors(self) -> Dict[str, Dict[int, torch.Tensor]]:
        return {"w13": self.w13, "s13": self.s13, "w2": self.w2, "s2": self.s2}

    # -- v3 (S5b): memory follows the occupant (formhp_arena_vmm.ChunkLedger). No-ops while the arena is not on demand-committed VMM.
    def claim_slot(self, L: int, slot: int) -> int:
        vm = getattr(self, "vmm", None)
        if vm is None or not getattr(vm, "demand", False):
            return 0
        return load_vmm().claim_slot(vm, self.field_rows(L), int(slot), layer=int(L))

    def release_slots(self, L: int, slots: Sequence[int], fence: Any = None) -> int:
        vm = getattr(self, "vmm", None)
        if vm is None or not getattr(vm, "demand", False):
            return 0
        return load_vmm().release_slots(vm, self.field_rows(L), [int(s) for s in slots], fence, layer=int(L))

    def release_slot(self, L: int, slot: int) -> int:
        vm = getattr(self, "vmm", None)
        if vm is None or not getattr(vm, "demand", False):
            return 0
        return load_vmm().release_slot(vm, self.field_rows(L), int(slot), layer=int(L))

    def field_rows(self, L: int) -> Optional[Dict[str, Tuple[int, int, int]]]:
        """v100lend-peer-1110: {field: (ptr of the layer's first slot, bytes of ONE expert, cap)}; None = plain torch memory (nothing to lend)."""
        return None if getattr(self, "vmm", None) is None else load_vmm().layer_form_rows(self._vmm_tensors(), L, self.cap[L])

    def vmm_geometry(self) -> dict:
        return load_vmm().layer_form_geometry(getattr(self, "vmm", None), getattr(self, "vmm_why", "not built"),
                                               {} if getattr(self, "vmm", None) is None else self._vmm_tensors(), self.layers, self.cap)

    def _build_ptrs(self, L: int) -> None:
        c = self.cap[L]
        if c == 0:
            self.ptrs[L] = None
            return
        m13, m2 = self.probe["13"]["meta"], self.probe["2"]["meta"]
        self.ptrs[L] = (self.ops.build_ptrs(self.w13[L][:c], self.s13[L][:c], m13[0], m13[1], c),
                        self.ops.build_ptrs(self.w2[L][:c], self.s2[L][:c], m2[0], m2[1], c))

    def _load_layer(self, L: int) -> None:
        t0 = time.time()
        ex = self.experts[L]
        flags = []
        t_read = 0.0
        if ex:
            recs = self.spec.load_experts(L, ex)
            t_read = time.time() - t0
            for l, e in enumerate(ex):
                self.claim_slot(L, l)      # v3: backed when placed
                flags.append(self.write_slot(L, l, recs[e], where=f"layer {L} expert {e}").reshape(2, 2))
            del recs
        if flags:
            fl = torch.stack(flags).cpu()
            if bool(fl.any()):
                bad = torch.nonzero(fl.any((1, 2))).flatten().tolist()
                what = [n for n, x in zip(self.spec.check_names * 2, fl.any(0).flatten().tolist()) if x]
                raise V100ExpertsError(f"layer {L} experts {[ex[b] for b in bad[:8]]}: {'; '.join(what)}")
        self._build_ptrs(L)
        self.load_report[L] = dict(prepared_is_permutation=True, load_s=round(time.time() - t0, 3), read_s=round(t_read, 3),
                                   # e17: scales below the fp16 range held as 0 so far (dead units only; running totals of this card)
                                   dead_unit_scales=int(getattr(self, "dead_scales", 0)), dead_unit_experts=int(getattr(self, "dead_scale_experts", 0)))

    # ------------------------------------------------------------------------------------------------ export (measured inverse of prepare)
    def _measure_inverse(self) -> dict:
        """For (13, 2): src_w (position in the prepared code stream -> flat index of the [K, N] code input, in units of 4 / 8 bits), the value map
        inverse, and src_s (position in the prepared scale tensor -> flat index of the [K/g, N] scale input). From prepare() itself."""
        if self._inv is not None:
            return self._inv
        dev, ops, spec = self.dev, self.ops, self.spec
        out = {}
        bits = spec.code_unit_bits
        base = 1 << bits
        for key, (k, n) in (("13", (self.H, self.n1)), ("2", (self.I, self.H))):
            kg = k // self.group
            one_sc = torch.ones(kg, n, dtype=spec.prep_scale_dtype, device=dev)
            cdt = torch.float8_e4m3fn if self.fmt == "fp8" else torch.uint8

            def units(codes_u8):
                r = ops.prepare(spec.kernel, codes_u8.view(cdt) if self.fmt == "fp8" else codes_u8, one_sc, self.group)
                b = _flat_bytes(r[0])
                if bits == 4:
                    return torch.stack([b & 15, b >> 4], -1).reshape(-1).long()
                return b.long()

            fmap = torch.empty(base, dtype=torch.long)
            for v in range(base):
                got = units(torch.full((k, n), v, dtype=torch.uint8, device=dev))
                u = torch.unique(got)
                if u.numel() != 1 or got.numel() != k * n:
                    raise V100ExpertsError(f"{spec.kernel}_sm70_prepare [{k}, {n}]: code {v} does not map to one value ({u.tolist()[:4]}, {got.numel()} units)")
                fmap[v] = int(u)
            if sorted(fmap.tolist()) != list(range(base)):
                raise V100ExpertsError(f"{spec.kernel}_sm70_prepare: the code value map is not a bijection (a value transform, not a re-layout)")
            finv = torch.empty(base, dtype=torch.long)
            finv[fmap] = torch.arange(base)
            finv = finv.to(dev)
            idx = torch.arange(k * n, dtype=torch.long, device=dev)
            src = torch.zeros(k * n, dtype=torch.long, device=dev)
            d = 0
            while (1 << (bits * d)) < k * n:
                src |= finv[units(((idx >> (bits * d)) & (base - 1)).to(torch.uint8).view(k, n))] << (bits * d)
                d += 1
            if not torch.equal(torch.sort(src).values, idx):
                raise V100ExpertsError(f"{spec.kernel}_sm70_prepare [{k}, {n}] is not a permutation of its code input")
            # scales: base-64 planes, as many as kg * n needs (each value 1..64: exact in fp16 and fp32)
            n_planes = max(1, -(-(kg * n - 1).bit_length() // 6))
            sdig = []
            for pl in range(n_planes):
                row = torch.arange(kg, device=dev)[:, None].expand(kg, n)
                col = torch.arange(n, device=dev)[None, :].expand(kg, n)
                flat = row * n + col
                v = ((flat >> (6 * pl)) & 63) + 1
                zc = torch.zeros(k, n, dtype=cdt if self.fmt == "fp8" else torch.uint8, device=dev)
                r = ops.prepare(spec.kernel, zc, v.to(spec.prep_scale_dtype).contiguous(), self.group)
                sdig.append(r[1].reshape(-1).float().long() - 1)
            src_s = torch.zeros_like(sdig[0])
            for pl, dg in enumerate(sdig):
                src_s |= dg << (6 * pl)
            if not torch.equal(torch.sort(src_s).values, torch.arange(kg * n, device=dev)):
                raise V100ExpertsError(f"{spec.kernel}_sm70_prepare [{k}, {n}]: the scales are not a permutation of the input scales")
            out[key] = (src, finv, src_s)
        self._inv = out
        return out

    def warm_export(self) -> Optional[str]:
        """Measure the inverse now (before serving). Returns None, or the named reason export is unavailable."""
        try:
            self._measure_inverse()
            self.export_error = None
        except Exception as exc:  # noqa: BLE001
            self.export_error = f"{type(exc).__name__}: {exc}"
        return self.export_error

    @property
    def can_export(self) -> bool:
        if self._inv is None and self.export_error is None:
            self.warm_export()
        return self.export_error is None

    def read_slot(self, L: int, l: int) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """The raw record {proj: (weight bytes, scale as shipped)} of local slot ``l``, rebuilt through the measured inverse (values unchanged)."""
        if not self.can_export:
            raise V100ExpertsError(f"export of {self.fmt} experts unavailable: {self.export_error}")
        inv = self._measure_inverse()
        s = self.slot(L, l)
        H, I = self.H, self.I
        out = {}
        parts = {}
        for key, (k, n), wa, sa in (("13", (H, self.n1), self.w13[L], self.s13[L]), ("2", (I, H), self.w2[L], self.s2[L])):
            src, finv, src_s = inv[key]
            b = _flat_bytes(wa[s])
            if self.spec.code_unit_bits == 4:
                u = torch.stack([b & 15, b >> 4], -1).reshape(-1).long()
            else:
                u = b.long()
            codes = torch.empty(k * n, dtype=torch.long, device=self.dev)
            codes[src] = finv[u]
            codes = codes.view(k, n).to(torch.uint8)
            sc = torch.empty(k // self.group * n, dtype=sa.dtype, device=self.dev)
            sc[src_s] = sa[s].reshape(-1)
            parts[key] = (codes, sc.view(k // self.group, n))
        c13, s13 = parts["13"]
        if self.gated:
            out["gate_proj"] = self.spec.from_kernel("gate_proj", c13[:, :I].contiguous(), s13[:, :I].contiguous())
            out["up_proj"] = self.spec.from_kernel("up_proj", c13[:, I:].contiguous(), s13[:, I:].contiguous())
        else:   # nemochonk-1220: the one-matrix kind's first stage is w1 alone
            out["up_proj"] = self.spec.from_kernel("up_proj", c13.contiguous(), s13.contiguous())
        out["down_proj"] = self.spec.from_kernel("down_proj", parts["2"][0], parts["2"][1])
        return out

    def dequant_expert(self, L: int, l: int) -> Tuple[torch.Tensor, ...]:
        """fp32 weights (gate [I, H], up [I, H], down [H, I]) of local slot ``l`` -- the reference of the GPU test / CPU tests. nemochonk-1220: the one-matrix
        kind returns (up = w1 [I, H], down = w2 [H, I])."""
        rec = self.read_slot(L, l)
        return tuple(dequant_record(self.fmt, self.spec, p, *rec[p]) for p in getattr(self.spec, "proj", PROJ))  # type: ignore[return-value]

    # ------------------------------------------------------------------------------------------------ compute
    def holds(self, L: int) -> Sequence[int]:
        return self.experts[L]

    def work_for(self, T: int) -> TmWork:
        wk = self.work.get(T)
        if wk is None:
            wk = self.work[T] = TmWork(T, self.H, self.dev)
        return wk

    def partial(self, layer: int, h: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        T = int(h.shape[0])
        out = torch.zeros(T, self.H, dtype=torch.float32, device=self.dev)
        for t0 in range(0, T, self.slab):
            S = min(self.slab, T - t0)
            self._moe(layer, h[t0:t0 + S], topk_ids[t0:t0 + S], topk_w[t0:t0 + S], out[t0:t0 + S])
        return out

    def partial_bf16(self, layer, h, topk_ids, topk_w) -> torch.Tensor:
        return self.partial(layer, h, topk_ids, topk_w).to(torch.bfloat16)

    #: nemochonk-1220 (v100 S1, the member contract of formhp_onecat_tier.OneCatTierExperts): every row count up to the decode work cap takes
    #: ``decode_into`` (a static fp32 out per T: capturable), more rows ``_prefill``
    DECODE_MAX_TOKENS = DECODE_WORK_MAX_TOKENS

    def _prefill(self, layer: int, h: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        """nemochonk-1220 (v100 S1): the member's prefill call (``OneCatTierExperts._run`` for T > :attr:`DECODE_MAX_TOKENS`) = :meth:`partial` (the slabs of
        ``prefill_slab_tokens``; fp32 [T, H], a fresh tensor). The TurboMind form has no prefill piece graph."""
        return self.partial(layer, h, topk_ids, topk_w)

    def decode_into(self, wk: TmWork, layer: int, h: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        self._moe(layer, h[:wk.T], topk_ids[:wk.T], topk_w[:wk.T], wk.out)
        return wk.out

    # nemochonk-1220 (v100 S1): the activation of the ONE-MATRIX kind between the two stages -- on the first stage's fp16 rows, the model's definition with its bf16
    # roundings (expfmt grouped_common.clamped_relu2_f32: bf16 before and after the square). The card kernel is expfmt grouped_gpu.clamped_relu2_rows (the chain
    # of the cold ring's _u_kernel op for op), checked at load against the definition; a failed check is the named torch chain (the definition itself)
    def _act_check(self) -> Optional[str]:
        why: Optional[str] = None
        try:
            from flliper.srt.expfmt.kernel_impl import grouped_gpu as GG
            from flliper.srt.expfmt.loaders import grouped_common as GC
            from flliper.srt.layers.formhp_tolerance import tol_pair

            gen = torch.Generator().manual_seed(1220)
            g = (torch.randn(80, 96, generator=gen) * 24.0)
            g[0, :8] = torch.tensor([0.0, -0.0, 1e-4, -1e-4, 70000.0, -70000.0, 16.0, 3.0])
            g = g.half().to(self.dev)
            nv = torch.tensor([71], dtype=torch.int32, device=self.dev)
            got = GG.clamped_relu2_rows(g.contiguous(), self.clamp, nvalid=nv)
            ref = GC.clamped_relu2_f32(g.float(), self.clamp).to(torch.float16)
            ok, w, worst = tol_pair(ref[:71].bfloat16(), got[:71].bfloat16())
            if not ok:
                why = f"clamped_relu2_rows differs from grouped_common.clamped_relu2_f32: {w}"
            elif not bool((got[71:] == 0).all()):
                why = "clamped_relu2_rows wrote rows beyond nvalid"
        except Exception as exc:  # noqa: BLE001 -- a kernel this card / Triton cannot lower is the named torch chain, never a dead rank
            why = f"{type(exc).__name__}: {str(exc)[:240]}"
        self._act_kernel = why is None
        self.log(f"[v100x] FORMHP-V100-ACT kind={getattr(self.selection, 'kind', '?')} " + (
            "kernel grouped_gpu.clamped_relu2_rows ON (checked at load against grouped_common.clamped_relu2_f32: the model's bf16 roundings)" if why is None
            else f"FALLBACK to the torch chain grouped_common.clamped_relu2_f32: {why}"))
        return why

    def _act_one(self, gu: torch.Tensor, nvalid: Optional[torch.Tensor], live_only: bool = False) -> torch.Tensor:
        """fp16 [R, I] = bf16(relu(bf16(clamp * tanh(gu / clamp)))^2) (bf16 values, held exactly in fp16's normal range); rows the stage left 0 stay 0.
        ``live_only`` (v10): the kernel computes and writes the rows < ``nvalid`` only (the definition's torch chain computes every row: rows nobody reads)."""
        if getattr(self, "_act_kernel", None) is None:
            self._act_check()
        if self._act_kernel:
            from flliper.srt.expfmt.kernel_impl import grouped_gpu as GG

            return GG.clamped_relu2_rows(gu, self.clamp, nvalid=nvalid, live_only=live_only)
        from flliper.srt.expfmt.loaders import grouped_common as GC

        return GC.clamped_relu2_f32(gu.float(), self.clamp).to(torch.float16).contiguous()

    # formhp-v100-launches-1107: routing / SwiGLU / combine in a few Triton starts (formhp_v100_route); the torch chain is only the automatic, named fallback
    def _route_mod(self):
        m = getattr(self, "_rt_mod", False)
        if m is False:
            rt = load_route()
            m = rt if rt.usable(self.dev) else None
            if m is not None:  # checked once per device against the torch chains it replaces; a named fallback, never a dead peer
                lg = getattr(self, "log", None) or (lambda s: None)
                if m.verify(self.dev, lg) is not None:
                    m = None
                else:
                    lg(rt.on_line("fp8/mxfp4-turbomind", 8, 35))
            self._rt_mod = m
        return m

    def _route_work(self):
        w = getattr(self, "_rt_work", None)
        if w is None:
            w = self._rt_work = self._route_mod().RouteWork(max(DECODE_WORK_MAX_TOKENS * self.K, self._route_mod().ROUTE_MAX_LANES), max(self.cap.values()), self.dev)  # fits() lets up to ROUTE_MAX_LANES lanes in: a prefill slab with 64*K < R <= 1024 too
        return w

    #: starts per layer counted as the host sees them (every 1Cat stage op = 1): route + gather + zeros + stage + swiglu + zeros + stage + combine
    def launch_starts(self, rows: int):
        rt = getattr(self, "_rt_mod", None)   # armed at the end of __init__; reading it never verifies or compiles between two rounds
        return 8 if rt and rt.fits(int(rows) * self.K, max(self.cap.values())) else None

    launch_target_us = "-"

    def launch_ref_us(self, rows: int):
        """The MEASURED us per layer (V100 07.11. 14:52) of the current variant (route kernels / torch chain) at this bucket, None where nothing was measured."""
        rt = getattr(self, "_rt_mod", None)
        v = (rt if rt else load_route()).measured_us("fp8/mxfp4-turbomind", "route" if rt else "chain", rows)
        return None if v is None else f"{v:g}"

    def _moe(self, L: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        c = self.cap[L]
        if c == 0 or self.ptrs.get(L) is None:
            out.zero_()
            return
        H, I, K = self.H, self.I, self.K
        S = int(h.shape[0])
        R = S * K
        dev = self.dev
        p13, p2 = self.ptrs[L]
        RT = self._route_mod()
        if RT is not None and RT.fits(R, c):
            # formhp-v100-launches-1107: route + gather + SwiGLU + combine in 4 starts (was ~35 torch kernels around the 2 stages)
            sidx, inv, offs = RT.route_sort(ids.reshape(-1).contiguous(), self.g2l[self.li[L]], c, self._route_work())
            nv = offs[c:]
            xs = RT.gather_rows(h, sidx, nv, K)
            kind, grp, n1 = self.spec.kernel, self.group, self.n1
            gu = torch.zeros(R, n1, dtype=torch.float16, device=dev)
            self._stage(kind, gu, xs, offs, self.dense_ids[:c], p13[0], p13[1], c, H, n1, grp)
            # fp32 SwiGLU / the one-matrix kind's clamped ReLU^2 (nemochonk-1220), zeros beyond the live rows
            inter = RT.swiglu(gu, nv, I) if self.gated else self._act_one(gu, nv)
            y = torch.zeros(R, H, dtype=torch.float16, device=dev)
            self._stage(kind, y, inter, offs, self.dense_ids[:c], p2[0], p2[1], c, I, H, grp)
            RT.combine_sorted(y, inv, w.float().contiguous(), nv, out, K)
            return
        live = RT is not None and getattr(self, "_live_ok", True)
        if RT is not None and not live:
            RT.say_chain(self, R, c)
        local = _local_slots(self.g2l[self.li[L]], ids)
        valid = local >= 0
        key = torch.where(valid, local.long(), torch.full_like(local.long(), c))
        skey, sidx = torch.sort(key, stable=True)
        offs = torch.searchsorted(skey, self.ar64[:c + 1]).to(torch.int32)
        kind, grp, n1 = self.spec.kernel, self.group, self.n1
        if live:
            # nemochonk-1220 (v10): wider than one routing program (a prefill slab) -- captured (the prefill pieces) and eager (their DRY warm-up, which
            # compiles these kernels before any capture) alike: only this card's lanes, no host read
            self._moe_live(RT, L, h, sidx, offs, w, out, c, R)
            return
        if not self._capturing():
            # nemochonk-1220 (v100, device: a prefill round of 3891 tokens waited "collect_ms=131" for the V100s' "mid_ms=164" against the 3080s' 52): an
            # EAGER slab (a prefill window: R = rows x K lanes > the route kernels' lanes) gives the stages, the activation and their buffers only THIS card's
            # lanes -- the chain below sized every buffer for all R lanes (a 2048-row slab: gu / inter [20480, 4096] fp16 = 168 MB each, ~88 % of them foreign
            # lanes of zeros). One host read of the lane count per slab and layer (eager only; a capture keeps the chain below). Same stages, same rows.
            nv = int(offs[c])
            if not getattr(self, "_compact_said", False):   # the instrument (once): the chain line above names the call's lanes, this one what is computed
                self._compact_said = True
                self.log(f"[v100x] FORMHP-V100-COMPACT eager call of {R} lanes / {c} slots: the stages, the activation and their buffers take only this card's "
                         f"{nv} lane(s) (first call; the capture keeps the chain, the decode buckets the route kernels)")
            if nv == 0:
                out.zero_()
                return
            lanes = sidx[:nv]
            xs = h.to(torch.float16).index_select(0, lanes // K)
            gu = torch.empty(nv, n1, dtype=torch.float16, device=dev)     # the groups cover rows [0, nv): every row is written
            self._stage(kind, gu, xs, offs, self.dense_ids[:c], p13[0], p13[1], c, H, n1, grp)
            if self.gated:
                inter = (torch.nn.functional.silu(gu[:, :I].float()) * gu[:, I:].float()).to(torch.float16).contiguous()   # fp32 SwiGLU
            else:
                inter = self._act_one(gu, None)
            y = torch.empty(nv, H, dtype=torch.float16, device=dev)
            self._stage(kind, y, inter, offs, self.dense_ids[:c], p2[0], p2[1], c, I, H, grp)
            yl = torch.zeros(R, H, dtype=torch.float32, device=dev)
            yl.index_copy_(0, lanes, y.float())                             # lane order (token-major): the sum over K below in the order of before
            wv = torch.where(valid.reshape(S, K), w.float(), torch.zeros((), dtype=torch.float32, device=dev))
            out.copy_(yl.reshape(S, K, H).mul(wv[..., None]).sum(1))
            return
        xs = h.to(torch.float16).index_select(0, sidx // K)
        gu = torch.zeros(R, n1, dtype=torch.float16, device=dev)
        self._stage(kind, gu, xs, offs, self.dense_ids[:c], p13[0], p13[1], c, H, n1, grp)
        if self.gated:
            inter = (torch.nn.functional.silu(gu[:, :I].float()) * gu[:, I:].float()).to(torch.float16).contiguous()   # fp32 SwiGLU
        else:   # nemochonk-1220: the rows beyond the live ones are 0 in gu (the stage writes the live rows only): their activation is 0
            inter = self._act_one(gu, None)
        y = torch.zeros(R, H, dtype=torch.float16, device=dev)
        self._stage(kind, y, inter, offs, self.dense_ids[:c], p2[0], p2[1], c, I, H, grp)
        inv = torch.empty(R, dtype=torch.int64, device=dev)
        inv.scatter_(0, sidx, torch.arange(R, dtype=torch.int64, device=dev))
        yl = y.float().index_select(0, inv).reshape(S, K, H)
        wv = torch.where(valid.reshape(S, K), w.float(), torch.zeros((), dtype=torch.float32, device=dev))
        out.copy_(torch.where(valid.reshape(S, K, 1), yl, torch.zeros((), dtype=torch.float32, device=dev)).mul(wv[..., None]).sum(1))


    def _capturing(self) -> bool:
        """True while a CUDA graph is being captured on this card's stream (the prefill PIECES, ``formhp_peer_pfpieces``): no host read is allowed."""
        return self.dev.type == "cuda" and torch.cuda.is_current_stream_capturing()

    def _moe_live(self, RT: Any, L: int, h: torch.Tensor, sidx: torch.Tensor, offs: torch.Tensor, w: torch.Tensor, out: torch.Tensor, c: int, R: int) -> None:
        """nemochonk-1220 (v10): a slab wider than one routing program -- the prefill pieces of every V100 window (captured) and their DRY
        warm-up (eager, the same code: it compiles these kernels before the capture) -- computes only this card's lanes, with no host read: the lane count
        stays a device scalar (``offs[c]``) and every kernel after the sort stops at it.

        Device 20.12.2026 (c20bfdd17a): ``FORMHP-PEER-PFTIME rank=4 seat=3 ... bucket=2048 ... recv_ms=0.7 mid_ms=161.5 ... us_per_piece=...,
        mid:2884`` with 1-2 experts a layer (``FORMHP-PFSEAT ... seat3[...slowlink]=rows:152/96852``), the x16 ``mid:3195`` with 60 -- the expert pass cost
        the same at 3 lanes and at 2400: the chain below the eager branch (v7 made only the EAGER slab compact, "the capture keeps the chain") cleared,
        activated (fp64 tanh), gathered and summed ALL R = 2048 x 10 lanes of the bucket (gu / inter [20480, 4096] fp16 = 168 MB each, y and the fp32
        lane sum [20480, 768]). Here: the same sort; ``gather_rows`` / the activation / ``swiglu`` with ``live_only`` (rows >= nvalid are neither read
        nor written); the stages read and write the groups' rows only (the grouped self-check: "rows outside every group untouched"); ``combine_sorted``
        reads a lane's row only when it is on this card (the decode buckets' combine). Buffers are ``empty`` -- nothing reads them beyond the live rows.
        The same stages, the same rows, the sum over K in lane order in fp32 as the route kernels do."""
        H, I, K = self.H, self.I, self.K
        dev = self.dev
        kind, grp, n1 = self.spec.kernel, self.group, self.n1
        p13, p2 = self.ptrs[L]
        if not getattr(self, "_compact_live_said", False):   # the instrument (once): what a prefill piece computes
            self._compact_live_said = True
            self.log(f"[v100x] FORMHP-V100-COMPACT live slab of {R} lanes / {c} slots (captured pieces and their warm-up alike): sort + live-only gather / "
                     f"activation / combine, the lane count stays on the card (no host read) -- the stages and the activation compute only this card's "
                     f"lanes; no buffer of {R} lanes is cleared, activated or summed beyond them (v10)")
        nv = offs[c:]                                                     # device scalar: this card's lanes (sorted first)
        xs = RT.gather_rows(h, sidx, nv, K, live_only=True)
        gu = torch.empty(R, n1, dtype=torch.float16, device=dev)
        self._stage(kind, gu, xs, offs, self.dense_ids[:c], p13[0], p13[1], c, H, n1, grp)
        inter = RT.swiglu(gu, nv, I, live_only=True) if self.gated else self._act_one(gu, nv, live_only=True)
        y = torch.empty(R, H, dtype=torch.float16, device=dev)
        self._stage(kind, y, inter, offs, self.dense_ids[:c], p2[0], p2[1], c, I, H, grp)
        inv = torch.empty(R, dtype=torch.int64, device=dev)
        inv.scatter_(0, sidx, torch.arange(R, dtype=torch.int64, device=dev))
        RT.combine_sorted(y, inv, w.float().contiguous(), nv, out, K)


def _numel(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def dequant_record(fmt: str, spec: Any, proj: str, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """fp32 [N, K] of one raw projection (the independent reference: straight from the shipped values)."""
    n, k = Fp8Spec_expected_nk(spec.H, spec.I, proj)
    if fmt == "fp8":
        wf = w.contiguous().view(torch.float8_e4m3fn).float()
        _c, full = spec.to_kernel(proj, w, s)                      # [K/128, N] fp32 (replication of the shipped scales)
        return wf * full.t().repeat_interleave(128, 1)
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)
    wb = w.cpu().contiguous()
    codes = torch.stack([wb & 15, wb >> 4], -1).reshape(n, k)
    sc = torch.exp2(s.cpu().contiguous().view(torch.uint8).float() - 127.0).repeat_interleave(32, 1)
    return (lut[codes.long()] * sc).to(w.device)


def make_experts(ckpt: str, assignment: Mapping[int, Sequence[int]], device, *, selection=None, **kw):
    return V100ExpertsTm(ckpt, assignment, device, selection=selection, **kw)
