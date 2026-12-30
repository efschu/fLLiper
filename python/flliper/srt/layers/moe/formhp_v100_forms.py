# SPDX-License-Identifier: Apache-2.0
"""formhp_v100_forms -- WHICH kernel a V100 (sm_70) partner card computes a checkpoint's routed experts with, from the checkpoint.

Stdlib only, no torch: the V100 peer (``nvv``, /opt/flliper/v100, the same tree under v100_rank.py), its experts library
and the HOST (formhp_v100_host / formhp_construct, plan + handshake) all import and ask THIS module, so host and peer agree on the geometry,
the kernel form, the activation precision and the per-layer expert limit without a second source.

 The geometry comes from the checkpoint (config.json; the tensors confirm it at load), the kernel from the format:

  format   kernel provider (1Cat-vLLM v1.5.2 sm70 ops, Apache-2.0)                                   forms        act (default)
  nvfp4    fast:    nvfp4_moe_qpn_raw_* + TurboMind indexed stage (hard-wired to the Qwen3.8 TP4 shard)  fast|grouped fp16
           grouped: nvfp4_sm70_prepare + nvfp4_moe_dense_stage_sm70_out (k / n / experts as parameters)
  gguf     llama.cpp ggml-cuda (mmvq / mmq of the 1Cat ``_C_gguf`` build, 50 sm_70 cubins) on the checkpoint's  raw          q8_1 | fp16
           own ggml blocks, ANY ggml type the ops admit (probed at load); q8_1 = llama.cpp's activations
  int4     vLLM ``moe_wna16_gemm`` (1Cat ``_moe_C``, sm_70 cubin) on the checkpoint's own int4 codes, group  raw          fp16
           scales (g32 / 64 / 128; per channel and g256 by exact replication) and zero points (AWQ / GPTQ /
           compressed-tensors / AutoRound); NOT TurboMind uint4_sm70_prepare:
           it STORES fp16(-scale x zero) (measured 06.11.) = a rounded product = format change
  mxfp4    the NVFP4 stages with group 16 and an fp16 scale per 16 values (e8m0 2^(e-127) twice; stored exact   grouped      fp16
           for e8m0 103..142, products exact only ~104..140 = compute rounding); NOT mxfp4_sm70_prepare (5-bit code)
  fp8      fp8_sm70_prepare + fp8_moe_dense_stage_sm70_out (block 128, fp32 scales as shipped)             grouped      fp16

A format whose provider does not exist is REFUSED BY NAME (format, the kernel that exists, what is missing) at the host's plan /
handshake and at the peer -- never silently, never a crash.

nemochonk-1220 (v100 S1): a checkpoint in the MISTRAL format (``params.json`` + ``consolidated.safetensors.index.json``, no config.json:
Mistral Large 5 / NemoChonk) is read here too -- stdlib, because the V100 rank's lean hull refuses ``transformers`` (the server's reader
``configs/mistral_large_5`` imports it). Its routed experts are another KIND: ONE first matrix ``w1`` [I, H] (H = the MoE latent), the
activation ``relu(clamp * tanh(x / clamp))^2`` rounded to bf16 before and after the square, then ``w2`` [H, I] -- ``Selection.kind``
(:data:`KIND_SWIGLU` for every checkpoint before; the key is ``expfmt.registry.ExpertKind.key``, a test pins the two). Only the MXFP4
TurboMind form computes the one-matrix kind; any other format with it is refused by name. The activation precision is a SWITCH per format AND card class
(``FLLIPER_FORMHP_ACT_PRECISION`` = ``fp16`` | ``q8_1`` | ``gguf=q8_1,nvfp4=fp16`` | ``v100:gguf=fp16``; the old name
``FLLIPER_FORMHP_V100_ACT`` still counts):
the default per format above, a value the provider's kernel does not compute is refused by name. The V100 has no bf16 (sm_70): its
choices are fp16 and (GGUF) q8_1.

ON line (design rules §3b), host and peer, per boot: ``V100-KERNEL format=... form=fast|grouped act=... max_per_layer=...``.
"""
from __future__ import annotations

import contextlib
import glob
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Tuple

#: qwen-uebertrag-1223: 1 (default) = the V100s of one host load their experts one after the other -- never both computing at once
ENV_TURN = "FLLIPER_FORMHP_V100_TURN"
#: a turn that does not come within this many seconds is taken anyway, named: a stuck neighbour must not keep this card from booting (a load takes 13-22 s, measured 18.12.2026)
TURN_WAIT_S = 180.0


@contextlib.contextmanager
def card_turn(log: Optional[Callable[[str], None]] = None, wait_s: float = TURN_WAIT_S) -> Iterator[bool]:
    """qwen-uebertrag-1223: this V100 computes alone while the body runs (a file lock in the shared FORMHP directory; the kernel drops it when its holder dies). On 22.12.2026
    both V100s fell off the bus (Xid 79) in the moment the second began to compute beside the first -- they share one supply; the rule since: never both starting up at once. A
    Form B boot loaded both at once for 13 s (upload, repack, four bit checks a layer). -> True: the turn was ours; False: not asked for, no shared directory, or taken after ``wait_s``."""
    if str(os.environ.get(ENV_TURN, "1") or "1").strip().lower() in ("0", "off", "false", "no"):
        yield False
        return
    import fcntl

    say = log or (lambda s: None)
    try:
        fd = os.open(os.path.join(os.environ.get("FLLIPER_FORMHP_SHM_DIR") or "/dev/shm/flliper-formhp", "v100-turn.lock"), os.O_RDWR | os.O_CREAT, 0o666)
    except OSError as exc:
        say(f"[v100x] CARD-TURN off: {exc} -- this card loads without waiting for the other V100")
        yield False
        return
    try:
        t0, mine = time.monotonic(), False
        while not mine:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                mine = True
            except OSError:
                if time.monotonic() - t0 > wait_s:
                    say(f"[v100x] WARNING CARD-TURN: the other V100 kept its turn for {wait_s:.0f} s -- this card goes on beside it")
                    break
                time.sleep(0.01)
        t1 = time.monotonic()
        if mine:
            say(f"[v100x] CARD-TURN begin: this card loads alone now (waited {t1 - t0:.1f} s for the other V100)")
        yield mine
        if mine:
            say(f"[v100x] CARD-TURN end: held {time.monotonic() - t1:.1f} s, the other V100 may load")
    finally:
        os.close(fd)                                    # (the lock goes with it)


MARK = "V100-KERNEL"

#: the 1Cat Qwen3.8 fast ops' shape contract (K 2560 / N 2x160 per shard, 512-sub-slot view, top 10)
FAST_HIDDEN, FAST_INTER, FAST_TOPK, FAST_SHARD_INTER, FAST_VIEW = 2560, 640, 10, 160, 512
#: the decode round graphs' pool at the widest rung (64 buckets = rows 1..64): MEASURED 7xc3 "V100-GRAPH-POOL ... 64 buckets cost 70.0 MiB" (r3) and "76.0 MiB" (r4): the
#: maximum 76 rounded up to 80 (the 2 MiB page granularity of the driver makes 70 / 76 the same thing). Per bucket 80 / 64 MiB, linear in the bucket count. THE definition
#: (einecode S2): the V100 experts' plan and the host's seat line (``formhp_v100_host.GRAPH_POOL_EST_MAX_MIB``) both import it.
DECODE_GRAPH_POOL_MIB_AT_64 = 80.0


def decode_work_bytes(T: int) -> int:
    """formhp-v100eager-1109 (b1): the bytes of ONE DecodeWork of ``T`` rows (G = 4T virtual tokens: ids + weights, activations, group meta, intermediate, partial rows,
    fp32 result) -- 64328 B per row, linear in T. THE formula (einecode S2): the experts' allocation check and the host's seat plan call it. Pinned against the
    allocation by a test."""
    nsh = FAST_INTER // FAST_SHARD_INTER
    G = nsh * int(T)
    return (G * FAST_TOPK * 4 * 2 + G * FAST_HIDDEN * 2 + int(T) * 2 * 4 + G * FAST_TOPK * FAST_SHARD_INTER * 2 + G * FAST_HIDDEN * 2
            + int(T) * FAST_HIDDEN * 4)


#: activation precisions a kernel can compute (fp16: 16-bit activations, V100 has no bf16; q8_1: llama.cpp's int8 blocks of 32)
ACTS = ("fp16", "q8_1")
DEFAULT_ACT = {"nvfp4": "fp16", "int4": "fp16", "mxfp4": "fp16", "fp8": "fp16", "gguf": "q8_1", "exl3": "fp16"}
ACT_ENV = "FLLIPER_FORMHP_ACT_PRECISION"
ACT_ENV_OLD = "FLLIPER_FORMHP_V100_ACT"
#: card class this module serves (the switch may name another class: ``v100:gguf=fp16`` / ``rtx3080:gguf=q8_1`` -- only this class's entries count here)
CARD_CLASS = "v100"
FORM_ENV = "FLLIPER_FORMHP_V100_FORM"  # auto (default) | grouped (force the generic form, e.g. to compare) -- never forces "fast"


def rows_lib():
    """formhp-v100bs32-1109 (ONE code): ``formhp_rows`` (stdlib only: the row caps and THE decode ladder), the tree's one module object (the normal import; einecode S2:
    was a second instance loaded by file path). The caps of the V100 side -- the experts' ``DECODE_WORK_MAX_TOKENS``, the peer's / the host's ``MAX_DECODE_BUCKET``,
    the route's lane cap -- are DERIVED from ``rows_lib().DOOR_ADAPTER_MAX_ROWS`` (:func:`decode_rows_cap`)."""
    import importlib

    return importlib.import_module("flliper.srt.formhp_rows")


def decode_rows_cap() -> int:
    """The most rows one decode window / one V100 decode bucket carries: ``formhp_rows.DOOR_ADAPTER_MAX_ROWS`` (256 = 32 seats x block 8)."""
    return int(rows_lib().DOOR_ADAPTER_MAX_ROWS)


class V100FormRefused(RuntimeError):
    """The V100 cannot compute this checkpoint's experts (yet): names the format, the kernel and what is missing."""


#: nemochonk-1220: the expert KIND of every checkpoint before Mistral Large 5 -- gate + up + down, SwiGLU (``expfmt.registry.ExpertKind().key``)
KIND_SWIGLU = "swiglu"
#: the one-matrix kind's activation name (``expfmt.registry.ACT_CLAMPED_RELU2``)
ACT_CLAMPED_RELU2 = "clamped_relu2"


def kind_key(gated: bool, clamp: float = 0.0) -> str:
    """The kind's key, spelled as ``expfmt.registry.ExpertKind.key``: ``swiglu`` | ``clamped_relu2:<clamp>`` (``%g``)."""
    if gated:
        return KIND_SWIGLU
    if not float(clamp) > 0.0:
        raise V100FormRefused(f"{MARK}: expert kind {ACT_CLAMPED_RELU2}: the clamp scale must be > 0, got {clamp}")
    return f"{ACT_CLAMPED_RELU2}:{float(clamp):g}"


def parse_kind(key: str) -> Tuple[bool, float]:
    """``(gated, clamp)`` of a kind key; anything else is refused by name."""
    k = str(key or KIND_SWIGLU)
    if k == KIND_SWIGLU:
        return True, 0.0
    name, _, val = k.partition(":")
    try:
        clamp = float(val)
    except ValueError:
        clamp = 0.0
    if name != ACT_CLAMPED_RELU2 or not clamp > 0.0:
        raise V100FormRefused(f"{MARK}: expert kind {k!r}: known are {KIND_SWIGLU!r} and '{ACT_CLAMPED_RELU2}:<clamp > 0>'")
    return False, clamp


@dataclass(frozen=True)
class Geometry:
    """The routed-expert geometry of a checkpoint (config.json; the loader confirms it with the tensor shapes)."""

    hidden: int
    inter: int
    n_experts: int
    top_k: int
    n_layers: int
    source: str = "config.json"


@dataclass(frozen=True)
class Provider:
    """One format's V100 kernel provider: the 1Cat ops it uses, its forms, the activations it computes, whether it is built."""

    format: str
    kernels: Tuple[str, ...]
    acts: Tuple[str, ...]
    built: bool
    note: str = ""


PROVIDERS: Dict[str, Provider] = {
    "nvfp4": Provider("nvfp4", ("nvfp4_sm70_prepare", "nvfp4_moe_qpn_raw_w13_swiglu_batch_sm70_out", "nvfp4_moe_qpn_raw_w2_reduce_sm70_out",
                                "nvfp4_moe_indexed_dense_stage_sm70_out", "nvfp4_moe_dense_stage_sm70_out"), ("fp16",), True,
                      "fast = the Qwen3.8 TP4 shard ops (hidden 2560, inter 640, top 10); grouped = dense stages with k/n parameters"),
    "int4": Provider("int4", ("moe_wna16_gemm", "moe_align_block_size"), ("fp16",), True,
                     "raw = vLLM moe_wna16_gemm on the checkpoint's int4 codes + group scales + zero points (no repack of values); TurboMind "
                     "uint4_sm70_prepare excluded: it stores fp16(-scale x zero), a rounded product (measured 06.11.)"),
    "mxfp4": Provider("mxfp4", ("nvfp4_sm70_prepare", "nvfp4_moe_dense_stage_sm70_out"), ("fp16",), True,
                      "TurboMind NVFP4 stages with group 16 over an fp16 scale per 16 values = the e8m0 scale 2^(e-127) twice. The STORED scale is exact for "
                      "e8m0 103..142 (2^-24..2^15, an fp16 number); the products code x scale are exact in fp16 only for about 104..140 -- outside that "
                      "fp16 arithmetic rounds the product (compute rounding, the weights are untouched); e8m0 outside 103..142 cannot be stored in fp16 at all "
                      "and is refused by name. mxfp4_sm70_prepare (5-bit scale code, exact 112..142 only) is not used"),
    "fp8": Provider("fp8", ("fp8_sm70_prepare", "fp8_moe_dense_stage_sm70_out"), ("fp16",), True,
                    "TurboMind fp8 stages, group 128: the checkpoint's e4m3 bytes + fp32 block scales re-laid by prepare (checked per slot to be a pure "
                    "permutation); block-128 / per-row-group / per-channel / per-tensor scales"),
    "gguf": Provider("gguf", ("ggml_moe_mmvq", "ggml_moe_mmq", "ggml_moe_upstream", "ggml_dequantize_upstream"), ("q8_1", "fp16"), True,
                     "raw = llama.cpp ggml-cuda ops of the 1Cat _C_gguf build on the checkpoint's own ggml blocks (q8_1 activations like "
                     "llama.cpp; fp16 = the dequantise-and-GEMM reference path)"),
    # formhp-exl3-1121: ExLlamaV3 trellis experts. The kernels are the tree's own sm_70 library (formhp_csrc/formhp_v100_exl3.cu: 1Cat-vLLM's
    # exl3_moe_sm70 bodies, Apache-2.0, with the mul1 codebook, the local-expert mask and the checkpoint's own tile order), not a 1Cat op.
    "exl3": Provider("exl3", ("formhp_v100_exl3_pre", "formhp_v100_exl3_gemv", "formhp_v100_exl3_mid", "formhp_v100_exl3_post"), ("fp16",), True,
                     "raw = the checkpoint's own trellis / suh / svh rows in the arena (the SAME bytes as on every other card and on the CPU), decoded "
                     "on the fly and multiplied with mma.m8n8k4; K 2..5 whole bits, codebooks mcg / mul1"),
}
#: forms: fast / grouped = TurboMind stages over a prepared (repacked) arena; raw = the checkpoint's own blocks in the arena, a vendor kernel
FORMS = ("fast", "grouped", "raw")


@dataclass(frozen=True)
class Selection:
    """What the V100 computes this checkpoint with (host and peer derive the same from the same checkpoint)."""

    format: str
    form: str                    # "fast" | "grouped"
    act: str                     # ACTS
    max_experts_per_layer: int   # the kernel form's limit (fast: 512-sub-slot view / shards; grouped: the model's expert count)
    geometry: Geometry
    shards: int = 1              # fast: sub-experts per expert (inter / 160); grouped: 1
    why: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)
    #: nemochonk-1220: the expert KIND (:func:`kind_key`): ``swiglu`` (gate + up + down) or ``clamped_relu2:<clamp>`` (one first matrix)
    kind: str = KIND_SWIGLU

    @property
    def gated(self) -> bool:
        return parse_kind(self.kind)[0]

    @property
    def clamp(self) -> float:
        return parse_kind(self.kind)[1]

    def on_line(self, side: str = "", **kw: Any) -> str:
        g = self.geometry
        parts = [MARK] + ([f"side={side}"] if side else []) + [
            f"format={self.format}", f"form={self.form}", f"kernel={self.kernel_label()}", f"act={self.act}",
            f"max_per_layer={self.max_experts_per_layer}",
            f"hidden={g.hidden}", f"inter={g.inter}", f"experts={g.n_experts}", f"top_k={g.top_k}", f"layers={g.n_layers}"]
        if self.kind != KIND_SWIGLU:
            parts.append(f"kind={self.kind}")
        parts += [f"{k}={v}" for k, v in kw.items()]
        return " ".join(parts) + (f" ({self.why})" if self.why else "")

    def kernel_label(self) -> str:
        """The kernel family of this selection as one token (ON line / FORMHP-PEER-ROUNDCLOCK ``kernel=``)."""
        return {("nvfp4", "fast"): "1cat-nvfp4-qpn-raw", ("nvfp4", "grouped"): "1cat-nvfp4-dense-stage",
                ("gguf", "raw"): "ggml-cuda-mmvq-mmq" if self.act == "q8_1" else "ggml-dequant-fp16-gemm",
                ("fp8", "grouped"): "1cat-fp8-dense-stage-g128", ("mxfp4", "grouped"): "1cat-nvfp4-stage-g16-fp16scales",
                ("int4", "raw"): "vllm-moe-wna16", ("exl3", "raw"): "exl3-trellis-m8n8k4"}.get((self.format, self.form), f"{self.format}-{self.form}")

    def handshake(self) -> Dict[str, Any]:
        """The handshake's optional 'kernel' section (formhp_v100_host writes it unless it equals :data:`V1_KERNEL`). nemochonk-1220: ``kind``
        only for a kind other than SwiGLU (every handshake of before stays byte for byte)."""
        out = {"format": self.format, "form": self.form, "act": self.act, "n_experts": int(self.geometry.n_experts),
               "max_experts_per_layer": int(self.max_experts_per_layer)}
        if self.kind != KIND_SWIGLU:
            out["kind"] = self.kind
        return out


#: the v1 handshake's implicit kernel (Qwen3.8-Flash-Next NVFP4 on the fast ops): absent 'kernel' section = this, byte for byte
V1_KERNEL = {"format": "nvfp4", "form": "fast", "act": "fp16", "n_experts": 512, "max_experts_per_layer": 128}


# ------------------------------------------------------------------------------------------------------------------------------------
# checkpoint -> geometry, format
# ------------------------------------------------------------------------------------------------------------------------------------
def _text_cfg(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    tc = cfg.get("text_config")
    return tc if isinstance(tc, Mapping) and "hidden_size" in tc else cfg


def read_config(model_dir: str) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    cfg: Dict[str, Any] = {}
    try:
        with open(os.path.join(model_dir, "config.json")) as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        cfg = {}
    hq = None
    p = os.path.join(model_dir, "hf_quant_config.json")
    if os.path.exists(p):
        try:
            with open(p) as f:
                hq = json.load(f)
        except (OSError, ValueError):
            hq = None
    return cfg, hq


# ---- nemochonk-1220 (v100 S1): the Mistral checkpoint format (params.json), stdlib ----------------------------------------------------
ML5_PARAMS = "params.json"
ML5_INDEX = "consolidated.safetensors.index.json"


def read_ml5_params(model_dir: str) -> Optional[Dict[str, Any]]:
    """``params.json`` of a Mistral Large 5 family checkpoint (it has ``gdp`` and ``hybrid_layer_pattern`` -- the test of
    ``configs.mistral_large_5.is_mistral_large_5_params``), else None (no file, unreadable, another architecture)."""
    if not model_dir or os.path.isfile(model_dir):
        return None
    try:
        with open(os.path.join(model_dir, ML5_PARAMS)) as f:
            p = json.load(f)
    except (OSError, ValueError):
        return None
    return p if isinstance(p, dict) and bool(p.get("gdp")) and bool(p.get("hybrid_layer_pattern")) else None


def ml5_moe_sublayers(params: Mapping[str, Any]) -> Tuple[int, ...]:
    """The checkpoint sublayer (``layers.<n>.``) of every MoE block's tensors, by MoE ORDINAL (Form B's layer): the hybrid pattern's grammar of
    ``configs.mistral_large_5.parse_hybrid_layer_pattern`` -- ``M`` / ``*`` open a block at their position (the MIXER's sublayer, under which the
    checkpoint files the block's experts), ``-`` / ``E`` give the block before them its feed-forward (at most one); ``E`` = MoE."""
    pattern = str(params.get("hybrid_layer_pattern") or "")
    out, open_pos, has_ffn = [], None, False
    for pos, sym in enumerate(pattern):
        if sym in "M*":
            open_pos, has_ffn = pos, False
        elif sym in "-E" and open_pos is not None and not has_ffn:
            has_ffn = True
            if sym == "E":
                out.append(open_pos)
        else:
            raise V100FormRefused(f"{MARK}: params.json hybrid_layer_pattern {pattern!r}: unexpected {sym!r} at position {pos} (a block is a mixer M / * "
                                  "and at most one feed-forward - / E)")
    return tuple(out)


def ml5_geometry(params: Mapping[str, Any], source: str = ML5_PARAMS) -> Geometry:
    """The routed-expert geometry of a Mistral Large 5 checkpoint: the rows the experts read = the MoE LATENT (``moe.expert_latent_dim``),
    ``moe.expert_hidden_dim`` hidden units, the MoE blocks as layers (``formhp_model_geometry.from_ml5_params`` gives the host the same)."""
    moe = params.get("moe") or {}
    hidden = _first(moe, "expert_latent_dim")
    inter = _first(moe, "expert_hidden_dim")
    n_exp = _first(moe, "num_experts")
    top_k = _first(moe, "num_experts_per_tok")
    miss = [n for n, v in (("moe.expert_latent_dim", hidden), ("moe.expert_hidden_dim", inter), ("moe.num_experts", n_exp),
                           ("moe.num_experts_per_tok", top_k)) if v is None]
    if miss:
        raise V100FormRefused(f"{MARK}: {source} lacks {miss}: no routed-expert geometry")
    return Geometry(int(hidden), int(inter), int(n_exp), int(top_k), len(ml5_moe_sublayers(params)),
                    f"{source} (Mistral Large 5: MoE blocks as layers, expert rows = MoE latent)")


def ml5_format(params: Mapping[str, Any]) -> Tuple[str, str]:
    """(format, evidence): ``converted.PackMxfp4RoutedExperts`` = the experts are MXFP4-packed (``configs.mistral_large_5``: experts_format), else
    the bf16 experts no V100 kernel computes (named)."""
    if bool((params.get("converted") or {}).get("PackMxfp4RoutedExperts")):
        return "mxfp4", "params.json converted.PackMxfp4RoutedExperts (Mistral Large 5 routed experts w1 / w2, e2m1 + e8m0 g32)"
    return "unknown", f"params.json experts not MXFP4-packed (moe.experts_fake_quant={((params.get('moe') or {}).get('experts_fake_quant'))!r})"


def ml5_kind(params: Mapping[str, Any]) -> str:
    """The expert kind of the checkpoint: ``ffn_type`` squared_relu with ``squared_relu_tanh_clamp_scale`` = the one-matrix clamped ReLU^2."""
    if params.get("ffn_type") != "squared_relu":
        raise V100FormRefused(f"{MARK}: params.json ffn_type={params.get('ffn_type')!r}: the V100 computes the Mistral experts of ffn_type 'squared_relu' only")
    try:
        clamp = float(params["squared_relu_tanh_clamp_scale"])
    except (KeyError, TypeError, ValueError):
        raise V100FormRefused(f"{MARK}: params.json has no squared_relu_tanh_clamp_scale: the clamp of the experts' activation is unknown") from None
    return kind_key(False, clamp)


def kind_from_checkpoint(model_dir: str) -> str:
    """The expert kind of ``model_dir``: the Mistral one-matrix kind for a params.json checkpoint, else SwiGLU (every config.json / GGUF checkpoint)."""
    p = read_ml5_params(model_dir)          # (formhp-422b-1222: an EXL3 export of the family ships a config.json too)
    return ml5_kind(p) if p is not None else KIND_SWIGLU


def _first(d: Mapping[str, Any], *keys: str) -> Optional[int]:
    for k in keys:
        v = d.get(k)
        if isinstance(v, int) and not isinstance(v, bool):
            return int(v)
    return None


def geometry_from_config(cfg: Mapping[str, Any], source: str = "config.json") -> Geometry:
    """hidden / moe_intermediate / experts / top_k / layers of the text model (Qwen3-MoE / Qwen3.8 / Mixtral / DeepSeek names)."""
    tc = _text_cfg(cfg)
    hidden = _first(tc, "hidden_size")
    inter = _first(tc, "moe_intermediate_size", "intermediate_size")
    n_exp = _first(tc, "num_experts", "n_routed_experts", "num_local_experts")
    top_k = _first(tc, "num_experts_per_tok", "moe_top_k", "top_k")
    layers = _first(tc, "num_hidden_layers")
    miss = [n for n, v in (("hidden_size", hidden), ("moe_intermediate_size", inter), ("num_experts", n_exp),
                           ("num_experts_per_tok", top_k), ("num_hidden_layers", layers)) if v is None]
    if miss:
        raise V100FormRefused(f"{MARK}: {source} lacks {miss}: no routed-expert geometry")
    return Geometry(int(hidden), int(inter), int(n_exp), int(top_k), int(layers), source)


def _gguf_mod():
    """formhp_v100_gguf (stdlib + numpy) next to this file: the tree's one module object (the normal import)."""
    import importlib

    return importlib.import_module("flliper.srt.layers.moe.formhp_v100_gguf")


def has_gguf(model_dir: str) -> bool:
    """A .gguf file in ``model_dir`` itself (not in its subdirectories: a safetensors checkpoint with a gguf folder inside is no GGUF checkpoint), a
    path that is a .gguf file; ``mmproj*`` alone does not count."""
    if os.path.isfile(model_dir):
        return model_dir.lower().endswith(".gguf")
    return any(not os.path.basename(f).lower().startswith("mmproj") for f in glob.glob(os.path.join(model_dir, "*.gguf")))


def readable(model_dir: str) -> bool:
    """True when ``model_dir`` is a checkpoint this module can derive a kernel selection from (config.json, GGUF files, or -- nemochonk-1220 -- a
    Mistral Large 5 params.json)."""
    return bool(model_dir) and (os.path.exists(os.path.join(model_dir, "config.json")) or has_gguf(model_dir) or read_ml5_params(model_dir) is not None)


def geometry_from_checkpoint(model_dir: str) -> Geometry:
    cfg, _hq = read_config(model_dir)
    if not has_gguf(model_dir):
        p = read_ml5_params(model_dir)
        if p is not None:   # nemochonk-1220: the Mistral format (params.json, no config.json)
            return ml5_geometry(p, os.path.join(model_dir, ML5_PARAMS))
    if has_gguf(model_dir):
        # the GGUF tensors are the truth for hidden / inter / experts; top_k and layers come from the metadata, else from a config.json copy
        try:
            tc = _text_cfg(cfg) if cfg else {}
            gf = _gguf_mod().geometry_fields(model_dir, _first(tc, "num_experts_per_tok", "moe_top_k", "top_k"), _first(tc, "num_hidden_layers"))
        except Exception as exc:  # noqa: BLE001 -- GgufError and friends: named as a form refusal
            raise V100FormRefused(f"{MARK}: {model_dir}: GGUF geometry unreadable: {exc}") from exc
        return Geometry(gf["hidden"], gf["inter"], gf["n_experts"], gf["top_k"], gf["n_layers"], f"{model_dir} (gguf header)")
    if not cfg:
        raise V100FormRefused(f"{MARK}: {model_dir}/config.json unreadable: no routed-expert geometry")
    return geometry_from_config(cfg, f"{model_dir}/config.json")


def format_from_config(cfg: Mapping[str, Any], hq: Optional[Mapping[str, Any]] = None, files: Tuple[str, ...] = ()) -> Tuple[str, str]:
    """(format, evidence) -- the checkpoint conventions of the host's expfmt load adapters (names only)."""
    if any(f.endswith(".gguf") for f in files):
        return "gguf", "a .gguf file"
    if isinstance(hq, Mapping):
        algo = str((hq.get("quantization") or {}).get("quant_algo") or "").upper()
        if algo == "NVFP4":
            return "nvfp4", "hf_quant_config.json quant_algo NVFP4"
    q = cfg.get("quantization_config")
    if not isinstance(q, Mapping) and isinstance(cfg.get("text_config"), Mapping):
        q = cfg["text_config"].get("quantization_config")
    if not isinstance(q, Mapping):
        return "unknown", "no quantization_config"
    meth = str(q.get("quant_method") or "").lower()
    if meth in ("modelopt", "modelopt_fp4") or str(q.get("quant_algo") or "").upper() == "NVFP4":
        # ModelOpt (expfmt loaders/modelopt._detect_modelopt): MIXED_PRECISION names the routed experts' algo per module
        ql = q.get("quantized_layers")
        algos = sorted({str((v or {}).get("quant_algo") or "").upper() for k, v in (ql or {}).items()
                        if isinstance(v, Mapping) and k.endswith("mlp.experts") and not k.startswith("mtp")})
        if algos and algos != ["NVFP4"]:
            return ("fp8" if algos == ["FP8"] else "unknown"), f"modelopt routed experts {algos}"
        return "nvfp4", f"quantization_config {meth} {q.get('quant_algo')}" + (f" (routed experts {algos})" if algos else "")
    if meth == "exl3":   # formhp-exl3-1121: ExLlamaV3 (the routed experts' bit rate is per layer, read from the shard headers)
        return "exl3", f"quantization_config exl3 {q.get('bits')} bpw codebook {q.get('codebook') or '3inst'}"
    if meth == "mxfp4":
        return "mxfp4", "quantization_config mxfp4"
    if meth == "fp8":
        return "fp8", "quantization_config fp8"
    if meth in ("awq", "gptq", "auto-round", "autoround"):
        return ("int4", f"quantization_config {meth} {q.get('bits')} bit") if int(q.get("bits") or 4) == 4 else \
            ("unknown", f"{meth} {q.get('bits')} bit")
    if meth == "compressed-tensors":
        fmt = str(q.get("format") or "")
        for grp in (q.get("config_groups") or {}).values():
            w = (grp or {}).get("weights") or {}
            nb, typ = int(w.get("num_bits") or 0), str(w.get("type") or "")
            gfmt = str((grp or {}).get("format") or fmt)
            if "nvfp4" in gfmt:
                return "nvfp4-ct", f"compressed-tensors {gfmt}"
            if "mxfp4" in gfmt:
                return "mxfp4", f"compressed-tensors {gfmt}"
            if typ == "int" and nb == 4:
                return "int4", f"compressed-tensors int4 {gfmt} group {w.get('group_size')} symmetric={w.get('symmetric')}"
            if typ == "float" and nb == 8:
                return "fp8", f"compressed-tensors float8 {gfmt}"
        return "unknown", f"compressed-tensors {fmt}"
    return "unknown", f"quant_method {meth!r}"


def format_from_checkpoint(model_dir: str) -> Tuple[str, str]:
    from flliper.srt.layers.moe.gguf_layout import experts_source

    cfg, hq = read_config(model_dir)
    if experts_source(model_dir) != model_dir:
        return "gguf", f"a .gguf file (the experts' own folder {experts_source(model_dir)})"
    if os.path.isfile(model_dir):
        files = (os.path.basename(model_dir),) if model_dir.lower().endswith(".gguf") else ()
    else:
        files = tuple(os.path.basename(p) for p in glob.glob(os.path.join(model_dir, "*.gguf")) if not os.path.basename(p).lower().startswith("mmproj"))
    if not cfg and not files:
        p = read_ml5_params(model_dir)
        if p is not None:   # nemochonk-1220: the Mistral format (params.json, no config.json)
            return ml5_format(p)
    return format_from_config(cfg, hq, files)


# ------------------------------------------------------------------------------------------------------------------------------------
# selection
# ------------------------------------------------------------------------------------------------------------------------------------
def act_for(fmt: str, env: Optional[Mapping[str, str]] = None, card: str = CARD_CLASS) -> str:
    """The activation precision of ``fmt`` on a card of class ``card``: ``FLLIPER_FORMHP_ACT_PRECISION`` (the old ``FLLIPER_FORMHP_V100_ACT``
    when that is unset) -- one value for everything (``fp16``), ``fmt=act`` pairs (``gguf=q8_1,nvfp4=fp16``), either optionally prefixed by a
    card class (``v100:gguf=fp16``; an entry of another class is not this card's) -- else the format's default."""
    env = os.environ if env is None else env
    raw = str(env.get(ACT_ENV, "") or env.get(ACT_ENV_OLD, "") or "").strip()
    act = DEFAULT_ACT.get(fmt, "fp16")
    for part in [p.strip() for p in raw.split(",") if p.strip()]:
        scope, _, rest = part.partition(":") if ":" in part.split("=")[0] else ("", "", part)
        if scope and scope.strip().lower() != card:
            continue
        k, eq, v = rest.partition("=")
        if eq:
            if k.strip() == fmt and v.strip():
                act = v.strip()
        elif k.strip():
            act = k.strip()
    if act not in ACTS:
        raise V100FormRefused(f"{MARK}: {ACT_ENV}={raw!r}: activation precision {act!r} not in {ACTS} (the V100 has no bf16)")
    return act


def fast_fits(g: Geometry) -> bool:
    """The 1Cat Qwen3.8 fast ops carry exactly this shard geometry (K 2560, inter 640 as 4 x 160, top 10)."""
    return (g.hidden, g.inter, g.top_k) == (FAST_HIDDEN, FAST_INTER, FAST_TOPK)


def select(fmt: str, g: Geometry, *, env: Optional[Mapping[str, str]] = None, card: str = CARD_CLASS, kind: str = KIND_SWIGLU) -> Selection:
    """The kernel form for ``fmt`` x ``g``; a format whose provider is not built is refused by name (format, kernels, what lacks).
    nemochonk-1220: ``kind`` (:func:`kind_key`) -- the one-matrix kind is computed by the MXFP4 TurboMind form and the EXL3 kernels (named refusal otherwise)."""
    env = os.environ if env is None else env
    gated, _clamp = parse_kind(kind)
    prov = PROVIDERS.get(fmt)
    if prov is None:
        raise V100FormRefused(f"{MARK}: format {fmt!r} has no V100 kernel provider (known: {sorted(PROVIDERS)}); the V100 seat "
                              "cannot hold these experts")
    if not gated and fmt not in ("mxfp4", "exl3"):
        raise V100FormRefused(f"{MARK}: format {fmt} with the expert kind {kind}: only the MXFP4 TurboMind form (formhp_v100_experts_tm) and the EXL3 "
                              "kernels (formhp_v100_exl3, formhp-422b-1222) compute an expert with ONE first matrix and the clamped ReLU^2; this format's V100 kernels are gate + up + down with SwiGLU")
    act = act_for(fmt, env, card)
    if act not in prov.acts:
        raise V100FormRefused(f"{MARK}: format {fmt} act={act}: the provider's kernels ({', '.join(prov.kernels[:2])}...) compute "
                              f"activations in {list(prov.acts)} only ({ACT_ENV})")
    if not prov.built:
        raise V100FormRefused(f"{MARK}: format {fmt} act={act}: sm_70 kernels exist ({', '.join(prov.kernels)}) but {prov.note}")
    if fmt in ("nvfp4", "fp8") and (g.hidden % 128 or g.inter % 32 or g.top_k < 1 or g.n_experts < 1):
        raise V100FormRefused(f"{MARK}: format {fmt}: geometry hidden {g.hidden} inter {g.inter} experts {g.n_experts} top_k "
                              f"{g.top_k}: the TurboMind sm70 stages need hidden % 128 == 0 and inter % 32 == 0")
    if fmt == "mxfp4" and (g.hidden % 32 or g.inter % 32):
        # the scale groups of MXFP4 are 32 values along K (hidden for gate / up, inter for down); the stage's own acceptance of K = 2880 (gpt-oss) is
        # MEASURED at load (formhp_v100_experts_tm: a stage selfcheck on the real k / n), not assumed from a 128 rule
        raise V100FormRefused(f"{MARK}: format mxfp4: geometry hidden {g.hidden} inter {g.inter}: the e8m0 scale groups are 32 values along K, "
                              "hidden and inter must be multiples of 32")
    if g.top_k < 1 or g.n_experts < 1:
        raise V100FormRefused(f"{MARK}: format {fmt}: geometry experts {g.n_experts} top_k {g.top_k}")
    want = str(env.get(FORM_ENV, "auto") or "auto").strip()
    if want not in ("auto", "grouped"):
        raise V100FormRefused(f"{MARK}: {FORM_ENV}={want!r}: 'auto' or 'grouped'")
    if fmt == "exl3":
        # the Hadamard blocks are 128 wide; the gemv kernel walks k in 4 warps of 16-row tiles and n in 32-column strips
        if g.hidden % 128 or g.inter % 128:
            raise V100FormRefused(f"{MARK}: format exl3: geometry hidden {g.hidden} inter {g.inter}: both widths must be multiples of 128 "
                                  "(the Hadamard blocks of the trellis)")
        return Selection(fmt, "raw", act, int(g.n_experts), g, shards=1, kind=kind_key(gated, _clamp),
                         why="the checkpoint's own trellis rows, decoded on the fly" + (f" ({FORM_ENV}={want} has no meaning here)" if want != "auto" else ""))
    if fmt in ("gguf", "int4"):  # the checkpoint's own blocks in the arena, a vendor kernel: one form, every geometry
        return Selection(fmt, "raw", act, int(g.n_experts), g, shards=1,
                         why="the checkpoint's own blocks, vendor kernel" + (f" ({FORM_ENV}={want} has no meaning here)" if want != "auto" else ""))
    if fmt == "nvfp4" and fast_fits(g) and want == "auto":
        nsh = FAST_INTER // FAST_SHARD_INTER
        return Selection(fmt, "fast", act, FAST_VIEW // nsh, g, shards=nsh, why="1Cat Qwen3.8 TP4 shard ops (fits)")
    why = ("forced by " + FORM_ENV) if want == "grouped" else (
        f"shape (hidden {g.hidden}, inter {g.inter}, top {g.top_k}) is not the fast ops' (2560, 640, 10)" if fmt == "nvfp4" else "")
    if not gated:
        why = (why + "; " if why else "") + f"one first matrix (w1) + {ACT_CLAMPED_RELU2} with the bf16 roundings of the model, then w2"
    return Selection(fmt, "grouped", act, int(g.n_experts), g, shards=1, why=why, kind=kind_key(gated, _clamp))


class MemberCalls:
    """What a V100 that is a rank of the world asks of its library beside ``partial`` and ``decode_into`` (``formhp_onecat_tier``: build_onecat_experts, OneCatTierExperts), for the forms that compute a prompt in slabs:
    GGUF, int4 and NVFP4 grouped. The fast NVFP4 form, EXL3 and TurboMind's have their own."""

    #: the row counts of the recorded decode rounds and of a prompt's windows, as the start says them (``formhp_v100_experts.make_experts`` puts them here)
    decode_ladder: Optional[Tuple[int, ...]] = None
    prefill_ladder: Optional[Tuple[int, ...]] = None
    #: why a prompt's window is not recorded with this form ("" = it can be): asked before room is made for the recordings (``formhp_peer_pfgraph``)
    pieces_off = ""

    @property
    def DECODE_MAX_TOKENS(self) -> int:
        """So many rows are a decode round's and take ``decode_into``; more are a prompt's."""
        return max(self.decode_ladder or (16,))

    def _prefill(self, layer: int, h: Any, topk_ids: Any, topk_w: Any) -> Any:
        return self.partial(layer, h, topk_ids, topk_w)


#: gguf-v100-1229: the formats whose V100 kernels bound gate and up where the model says so (``ExpertKind.clamp`` of a gated expert)
LIMIT_FORMATS = ("exl3", "gguf")


def select_for_checkpoint(model_dir: str, *, env: Optional[Mapping[str, str]] = None) -> Selection:
    fmt, ev = format_from_checkpoint(model_dir)
    g = geometry_from_checkpoint(model_dir)
    from flliper.srt.expfmt.entry import current_kind

    lim = float(current_kind().clamp) if current_kind().gated else 0.0
    if lim > 0.0 and fmt not in LIMIT_FORMATS:
        raise V100FormRefused(f"{MARK}: format {fmt}: this model's experts have an activation limit of {lim:g} (down(silu(min(gate x, c)) * clip(up x, -c, c))); the V100 kernels of {', '.join(LIMIT_FORMATS)} compute one, this format's do not")
    sel = select(fmt, g, env=env, kind=kind_from_checkpoint(model_dir))
    sel.extra["evidence"] = ev
    return sel


def matrix() -> Dict[str, str]:
    """format -> one line (the report's / the boot log's format matrix)."""
    return {f: (f"BUILT kernels {','.join(p.kernels)} act {list(p.acts)}" if p.built else f"named refusal: {p.note}")
            for f, p in PROVIDERS.items()}


# ------------------------------------------------------------------------------------------------------------------------------------
# bytes and physics (design rules §3b: the FEATURE-EFFECT's Nutzenmass = this card's expert work per round against the HBM floor)
# ------------------------------------------------------------------------------------------------------------------------------------
BW_ENV = "FLLIPER_FORMHP_V100_BW_GBS"
V100_HBM2_GBS = 900.0   # Tesla V100 SXM2 16 GB HBM2 datasheet; the floor is the DATASHEET time, not a measured best


_ZP_CACHE: Dict[str, bool] = {}


def int4_has_zero_tensors(model_dir: str) -> Optional[bool]:
    """Does the checkpoint SHIP zero points for its routed experts (``weight_zero_point`` / ``qzeros`` tensors in the index)? None = no index to ask.
    The tensors, not the config, are the truth: a symmetric GPTQ ships constant qzeros, a compressed-tensors symmetric checkpoint ships none."""
    if model_dir in _ZP_CACHE:
        return _ZP_CACHE[model_dir]
    try:
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            wm = json.load(f)["weight_map"]
    except (OSError, ValueError, KeyError):
        return None
    has = any(".experts." in k and (k.endswith(".weight_zero_point") or k.endswith(".qzeros")) for k in wm)
    _ZP_CACHE[model_dir] = has
    return has


def int4_group_size(model_dir: str) -> Tuple[int, bool]:
    """(group_size, has zero points) of an int4 checkpoint: -1 = per output channel (compressed-tensors ``strategy: channel`` / group_size -1 / 0), default
    128; zero points from the tensor index (:func:`int4_has_zero_tensors`), else from the config's sym flag."""
    cfg, _hq = read_config(model_dir)
    q = cfg.get("quantization_config")
    if not isinstance(q, Mapping) and isinstance(cfg.get("text_config"), Mapping):
        q = cfg["text_config"].get("quantization_config")
    g, zp = 128, False
    if isinstance(q, Mapping):
        gs = q.get("group_size")
        g = int(gs) if gs not in (None, 0) else g
        if "sym" in q:
            zp = not bool(q["sym"])
        if q.get("zero_point") is not None:
            zp = bool(q["zero_point"])
        for grp in (q.get("config_groups") or {}).values():
            w = (grp or {}).get("weights") or {}
            if str(w.get("strategy") or "").lower() == "channel":
                g = -1
            elif w.get("group_size"):
                g = int(w["group_size"])
            if "symmetric" in w:
                zp = not bool(w["symmetric"])
    has = int4_has_zero_tensors(model_dir)
    return g, (zp if has is None else bool(has))


def expert_bytes(sel: Selection, model_dir: str = "", layer: Optional[int] = None) -> int:
    """Bytes ONE expert of the checkpoint occupies on the card (codes + scales [+ zero points]) -- the unit the HBM floor reads."""
    g = sel.geometry
    H, I = g.hidden, g.inter
    if sel.format == "nvfp4":
        return H * 2 * I // 2 + I * H // 2 + (H // 16) * 2 * I + (I // 16) * H + 12
    if sel.format == "gguf":
        G = _gguf_mod()
        ck = G.GgufCheckpoint(model_dir)
        tt = ck.type_table()
        Ls = [layer] if layer is not None else sorted(tt)
        return int(sum(I * (G.row_bytes(tg, H) + G.row_bytes(tu, H)) + H * G.row_bytes(td, I) for tg, tu, td in (tt[L] for L in Ls)) / len(Ls))
    if sel.format == "fp8":     # e4m3 bytes + fp32 block-128 scales (block form; channel / tensor forms are smaller)
        return 3 * I * H + (2 * ((I + 127) // 128) * (H // 128) + ((H + 127) // 128) * (I // 128)) * 4
    if sel.format == "mxfp4":   # e2m1 nibbles + one e8m0 byte per 32 values; nemochonk-1220: the one-matrix kind has two matrices (w1, w2), not three
        m = 3 if getattr(sel, "gated", True) else 2
        return (m * I * H) // 2 + (m * I * H) // 32
    if sel.format == "int4":
        gs, zp = int4_group_size(model_dir) if model_dir else (128, False)
        gk = gs if gs in (32, 64, 128) else 128      # the ARENA holds scales per KERNEL group (a coarser shipped group is replicated over 128)
        ng13, ng2 = H // gk, I // gk
        codes = (2 * I * H + H * I) // 2
        scales = (2 * I * ng13 + H * ng2) * 2
        zeros = ((2 * I * ng13 + H * ng2) // 2) if zp else 0
        return codes + scales + zeros
    if sel.format == "exl3":    # trellis (K bits per weight, K per layer) + fp16 suh / svh of the three projections
        if model_dir:
            from flliper.srt.model_loader import exl3_dense as _xd

            tab = {k[1]: v for k, v in _xd.expert_bits(model_dir).items() if k[0] == "lm"}
            Ls = [layer] if layer is not None else sorted(tab)
            return int(sum((2 * H * I * tab[L][0] + I * H * tab[L][2]) // 8 + 6 * (H + I) for L in Ls) / max(1, len(Ls)))
        return (3 * H * I * 4) // 8 + 6 * (H + I)
    raise V100FormRefused(f"{MARK}: no byte count for format {sel.format}")


def arena_expert_bytes(sel: Selection) -> Optional[int]:
    """nemochonk-1220 (v100 S1): bytes ONE expert occupies in the V100 ARENA of a TurboMind grouped form -- the codes as shipped plus the stage's scale
    field: MXFP4 an fp16 scale per 16 values along K (the e8m0 byte of a 32-group held twice as fp16: 2 B per 16 values), FP8 an fp32 scale per 128
    along K. The library measures its slot from ``prepare`` (``V100ExpertsTm.plan['slot_bytes']``; a test pins the two). The boot plan buys an sm70
    card's slots at these bytes (``FormHPCard.slot_scale``). None = another form (its arena slot is the plan's)."""
    if sel.form != "grouped" or sel.format not in ("mxfp4", "fp8"):
        return None
    g = sel.geometry
    n = (3 if getattr(sel, "gated", True) else 2) * int(g.inter) * int(g.hidden)
    if sel.format == "mxfp4":
        return n // 2 + (n // 16) * 2
    return n + (n // 128) * 4


def expected_touched(held: int, n_experts: int, top_k: int, rows: int) -> float:
    """Expected number of DISTINCT held experts of a layer that ``rows`` tokens with ``top_k`` uniform-random picks out of ``n_experts`` touch:
    held x (1 - (1 - K/E)^rows). (Real routing is skewed: this is the floor under the uniform assumption, named as such in the line.)"""
    if held <= 0 or n_experts <= 0 or rows <= 0:
        return 0.0
    return float(held) * (1.0 - (1.0 - min(1.0, top_k / n_experts)) ** rows)


def physics_floor_ms(sel: Selection, model_dir: str, held_per_layer: float, rows: int, layers: int, bw_gbs: Optional[float] = None,
                     env: Optional[Mapping[str, str]] = None) -> float:
    """HBM floor (ms) of one round on this card: layers x touched experts x bytes / bandwidth. Weights are read once per round and layer
    (decode, rows <= 64); this is the time the datasheet bandwidth allows -- the card's measured ``compute_ms`` over it is the kernel's
    distance from the physics."""
    env = os.environ if env is None else env
    bw = float(bw_gbs if bw_gbs is not None else (env.get(BW_ENV) or V100_HBM2_GBS))
    g = sel.geometry
    nbytes = expected_touched(held_per_layer, g.n_experts, g.top_k, rows) * expert_bytes(sel, model_dir) * int(layers)
    return nbytes / (bw * 1e9) * 1e3
