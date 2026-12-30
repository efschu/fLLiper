# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (4): the quantization method ``exl3`` (ExLlamaV3 trellis checkpoints) of the model loader.


What the method does, per module kind:
  * a LINEAR of the language model (attention, GDN, shared expert, indexer): it stays EXL3 on the card (nothing of the
    checkpoint is unpacked). :class:`Exl3LinearMethod` gives the module the
    checkpoint's own rows per part (``exl3_trellis_<i>`` int16 [in/16, out/16, 16 K], ``exl3_suh_<i>`` / ``exl3_svh_<i>`` fp16) -- read
    straight from the shards when the module is built, a fused module of the model (``in_proj_qkvz``, ``qkv_proj``, ``gate_up_proj``)
    holds the checkpoint's separate linears as its parts -- and computes ``x -> y`` with ExLlamaV3's ``exl3_gemm`` (fp16 activations,
    its own arithmetic), one launch per part. The HEAD (``lm_head``, a vocabulary module) is packed the same way and hands out fp32
    logits; the logits processor and the DFlash2 selector reach it through ``should_apply_lm_head_quant_method``. Still handed over
    as a bf16 ``weight`` (model_loader/exl3_dense, by name): the vision tower. ``FLLIPER_EXL3_DENSE_PACKED=0`` = every dense linear
    from the bf16 cache (measurement arm).
  * the ROUTED EXPERTS (FusedMoE): they stay EXL3 on the card. The module gets the six row fields of the expert format ``exl3``
    (``w13_trellis`` int16 [S, 2, H/16, I/16, 16 K] gate / up, ``w2_trellis`` int16 [S, I/16, H/16, 16 K], ``w13_suh`` fp16 [S, 2, H],
    ``w13_svh`` fp16 [S, 2, I], ``w2_suh`` fp16 [S, I], ``w2_svh`` fp16 [S, H]) -- the checkpoint's bytes, one slot per local expert --
    and the loader writes each checkpoint tensor into its slot (``experts.{e}.{gate|up|down}_proj.{trellis|suh|svh}`` arrive as
    ``experts.w13_* / w2_*`` with the slot of this rank's tier). Nothing is repacked after loading. A Form B tier module is then
    read through the format layer (``ExpertFormatOps.marlin_block_from_layer`` -> the tier call); a module that holds every expert
    (the drafter) computes through :meth:`Exl3MoEMethod.apply`, the same arena call with every lane local.

The bit rate K of a layer's experts comes from the checkpoint's shard headers (exl3_dense.expert_bits), never from the config's average.

Fremdprojekte: ExLlamaV3 (turboderp-org, MIT) -- the format and the card kernels; sglang-exl3 (vcruz305, Apache-2.0) -- the same split
of roles for stock SGLang (EXL3Config / EXL3MoEMethod; parameter names ``w13_trellis`` ... follow it); no code copied.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch

from flliper.srt.layers.quantization.base_config import FusedMoEMethodBase, QuantizationConfig, QuantizeMethodBase
from flliper.srt.utils import set_weight_attrs

logger = logging.getLogger(__name__)

__all__ = ["Exl3Config", "Exl3MoEMethod", "Exl3LinearMethod", "Exl3LoadError", "FIELDS", "FUSED_PARTS", "linear_parts"]

#: (module parameter, shard handling, dtype) of the routed experts; = ExpertFormat("exl3").layer_params' right-hand sides
FIELDS = ("w13_trellis", "w2_trellis", "w13_suh", "w13_svh", "w2_suh", "w2_svh")
#: module parameter -> the arena block's field (expfmt.kernel_impl.exl3_arena.FIELDS)
VIEW_OF = {"w13_trellis": "w13", "w2_trellis": "w2", "w13_suh": "su13", "w13_svh": "sv13", "w2_suh": "su2", "w2_svh": "sv2"}


class Exl3LoadError(ValueError):
    """A checkpoint tensor that does not fit the slot it is loaded into -- named, never truncated or broadcast."""


#: a fused module of the model <- the checkpoint's separate linears, in output order (the models' own stacked-parameter mappings)
FUSED_PARTS = {"in_proj_qkvz": ("in_proj_qkv", "in_proj_z"), "qkv_proj": ("q_proj", "k_proj", "v_proj"),
               "gate_up_proj": ("gate_proj", "up_proj")}
_NAME_HEADS = ("model.language_model.", "language_model.", "model.")


def _norm(name: str) -> str:
    """A module prefix / a checkpoint base without the wrapper prefixes the two sides differ in."""
    for h in _NAME_HEADS:
        if name.startswith(h):
            return name[len(h):]
    return name


def linear_parts(model_dir: str, prefix: str) -> Optional[List[tuple]]:
    """The checkpoint's packed linears behind the model module ``prefix``, in output order: ``[(checkpoint weight name, parts, in, out,
    K, codebook)]`` -- one entry, or the separate linears of a fused module (:data:`FUSED_PARTS`). None = not a linear that stays
    packed (plain in the checkpoint, the head, the vision tower, the switch off). A fused module of which only SOME parts are packed
    is refused by name."""
    from flliper.srt.model_loader import exl3_dense as xd

    packed = xd.packed_linears(model_dir)
    if not packed:
        return None
    index = getattr(linear_parts, "_index", None)
    if index is None or index[0] is not packed:
        index = (packed, {_norm(n[: -len(".weight")]): n for n in packed})
        linear_parts._index = index
    stem, _, leaf = _norm(prefix).rpartition(".")
    names = FUSED_PARTS.get(leaf, (leaf,))
    hits = [index[1].get(f"{stem}.{n}" if stem else n) for n in names]
    if not any(hits):
        return None
    if not all(hits):
        raise Exl3LoadError(f"EXL3 module {prefix}: of its checkpoint linears {list(names)} only "
                            f"{[n for n, h in zip(names, hits) if h]} are packed linears of {model_dir}")
    return [(h,) + tuple(packed[h]) for h in hits]


class Exl3Config(QuantizationConfig):
    """``quantization_config.quant_method == "exl3"`` of a checkpoint's config.json."""

    def __init__(self, bits: Optional[float] = None, head_bits: Optional[float] = None, codebook: str = "3inst",
                 mtp_bits: Optional[float] = None, version: Optional[str] = None, model_dir: Optional[str] = None) -> None:
        super().__init__()
        self.bits, self.head_bits, self.mtp_bits = bits, head_bits, mtp_bits
        self.codebook = str(codebook or "3inst").lower()
        self.version = version
        self.model_dir = model_dir

    def __repr__(self) -> str:
        return f"Exl3Config(bits={self.bits}, head_bits={self.head_bits}, mtp_bits={self.mtp_bits}, codebook={self.codebook}, version={self.version})"

    def get_name(self) -> str:
        return "exl3"

    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    @staticmethod
    def get_config_filenames() -> List[str]:
        return []

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "Exl3Config":
        from flliper.srt.expfmt import exl3_codec

        cb = str(config.get("codebook") or "3inst").lower()
        if cb not in exl3_codec.CODEBOOKS:
            raise ValueError(f"EXL3 checkpoint with codebook {cb!r}; known: {tuple(exl3_codec.CODEBOOKS)}")
        return cls(bits=config.get("bits"), head_bits=config.get("head_bits"), codebook=cb, mtp_bits=config.get("mtp_bits"),
                   version=config.get("version"))

    def get_scaled_act_names(self) -> List[str]:
        return []

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> Optional[QuantizeMethodBase]:
        from flliper.srt.layers.linear import LinearBase
        from flliper.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        if isinstance(layer, FusedMoE):
            return Exl3MoEMethod(self, prefix=prefix)
        if isinstance(layer, LinearBase) or type(layer).__name__ == "ParallelLMHead":
            try:
                parts = linear_parts(self.checkpoint_dir(), prefix)
            except Exl3LoadError:
                raise
            except Exception as exc:  # noqa: BLE001 -- no server args / no checkpoint on this process (a unit test's bare module)
                logger.debug("EXL3 linear %s: no checkpoint to resolve it against (%s: %s) -- unquantized", prefix, type(exc).__name__, exc)
                parts = None
            if not isinstance(layer, LinearBase):          # the head (a vocabulary module): packed, or the stock embedding method
                return Exl3LinearMethod(self, prefix, parts, fp32_out=True) if parts else None
            return Exl3LinearMethod(self, prefix, parts) if parts else UnquantizedLinearMethod()
        return None

    def checkpoint_dir(self) -> str:
        if self.model_dir:
            return self.model_dir
        from flliper.srt.runtime_context import get_server_args

        return str(get_server_args().model_path)


def expert_row_shapes(slots: int, hidden: int, inter: int, k13: int, k2: int, shards: Optional[int] = None) -> Dict[str, tuple]:
    """{module parameter: (shape, dtype)} of ``slots`` routed experts ``hidden -> inter -> hidden`` at K13 (gate, up) / K2 (down)."""
    if hidden % 128 or inter % 128:
        raise Exl3LoadError(f"EXL3 experts {hidden} -> {inter}: both widths must be multiples of 128 (the Hadamard blocks)")
    if shards is None:                                    # formhp-422b-1222: the boot's expert kind (2 = gate, up; 1 = one matrix)
        from flliper.srt.expfmt.entry import current_w13_shards

        shards = current_w13_shards()
    g = int(shards)
    return {"w13_trellis": ((slots, g, hidden // 16, inter // 16, int(16 * k13)), torch.int16),
            "w2_trellis": ((slots, inter // 16, hidden // 16, int(16 * k2)), torch.int16),
            "w13_suh": ((slots, g, hidden), torch.float16), "w13_svh": ((slots, g, inter), torch.float16),
            "w2_suh": ((slots, inter), torch.float16), "w2_svh": ((slots, hidden), torch.float16)}


def load_expert_tensor(param: torch.nn.Parameter, loaded_weight: torch.Tensor, weight_name: str, shard_id: str, expert_id: int) -> None:
    """The loader's write of ONE checkpoint tensor of one routed expert into its slot: ``w1`` (gate) -> index 0 of a ``w13_*`` field,
    ``w3`` (up) -> index 1, ``w2`` (down) -> the ``w2_*`` field. The bytes are the checkpoint's."""
    dst = param.data
    if not 0 <= int(expert_id) < int(dst.shape[0]):
        raise Exl3LoadError(f"{weight_name}: slot {expert_id} outside the module's {int(dst.shape[0])} slots")
    if shard_id == "w2":
        row = dst[int(expert_id)]
    elif shard_id in ("w1", "w3"):
        # (a one-matrix expert has one index: its loader hands w1 = the up matrix)
        row = dst[int(expert_id), min(0 if shard_id == "w1" else 1, int(dst.shape[1]) - 1)]
    else:
        raise Exl3LoadError(f"{weight_name}: shard {shard_id!r} is not w1 / w3 / w2")
    if tuple(loaded_weight.shape) != tuple(row.shape) or loaded_weight.dtype != row.dtype:
        raise Exl3LoadError(f"{weight_name} (shard {shard_id}): checkpoint tensor {tuple(loaded_weight.shape)} {loaded_weight.dtype} does not "
                            f"fit the slot row {tuple(row.shape)} {row.dtype}")
    row.copy_(loaded_weight)


class Exl3MoEMethod(FusedMoEMethodBase):
    """The routed experts of one layer as EXL3 rows (module docstring)."""

    def __init__(self, quant_config: Exl3Config, prefix: str = "") -> None:
        self.quant_config = quant_config
        self.prefix = prefix
        self.fused_experts = None

    # -- which layer of the checkpoint this module is ------------------------------------------------------------------------------
    def _bits(self, layer: torch.nn.Module, hidden: int, inter: int):
        import re

        from flliper.srt.model_loader import exl3_dense

        table = exl3_dense.expert_bits(self.quant_config.checkpoint_dir())
        kind = "mtp" if (self.prefix.startswith("mtp.") or ".mtp." in f".{self.prefix}") else "lm"
        m = re.search(r"layers\.(\d+)\.", self.prefix + ".")
        idx = int(m.group(1)) if m is not None else int(getattr(layer, "layer_id", -1))
        got = table.get((kind, idx))
        if got is None:
            raise Exl3LoadError(f"EXL3 experts of module {self.prefix!r} ({kind} layer {idx}): the checkpoint has no such layer "
                                f"(layers: {sorted(k[1] for k in table if k[0] == kind)[:4]}...)")
        k13, _ku, k2, h, i = got
        if (h, i) != (int(hidden), int(inter)):
            raise Exl3LoadError(f"EXL3 experts of {kind} layer {idx}: checkpoint {h} -> {i}, module {hidden} -> {inter}")
        return k13, k2

    def create_weights(self, layer: torch.nn.Module, num_experts: int, hidden_size: int, intermediate_size_per_partition: int,
                       params_dtype: torch.dtype, **extra_weight_attrs):
        k13, k2 = self._bits(layer, hidden_size, intermediate_size_per_partition)
        slots = int(getattr(layer, "num_local_experts", num_experts))
        layer.intermediate_size_per_partition = intermediate_size_per_partition
        layer.params_dtype = params_dtype
        layer.quant_config = self.quant_config
        layer._exl3_bits = (k13, k2)
        layer._exl3_codebook = self.quant_config.codebook
        attrs = dict(extra_weight_attrs)
        attrs["weight_loader"] = load_expert_tensor
        born = None
        va_rows = int(getattr(layer, "_formhp_va_rows", 0) or 0)
        if va_rows > 0:                                   # nemochonk-422b-1222: the host's tier module on the lend arena (slots + H rows, the tail never backed)
            from flliper.srt import formhp_lend_vmm as _flv

            born = _flv.current_views()
        else:                                             # nemochonk-422b-1223: a 3080's tier module -- one exportable allocation (the other cards read / write it)
            from flliper.srt.layers.moe import formhp_swap_direct as _fsd

            shapes = expert_row_shapes(slots, hidden_size, intermediate_size_per_partition, k13, k2)
            born = _fsd.born_for_create(layer, [(VIEW_OF[n_], tuple(s_), d_) for n_, (s_, d_) in shapes.items()])
        for name, (shape, dtype) in expert_row_shapes(slots, hidden_size, intermediate_size_per_partition, k13, k2).items():
            if born is not None:
                v = born[VIEW_OF[name]]
                if tuple(v.shape) != tuple(shape) or v.dtype != dtype:
                    raise Exl3LoadError(f"FORMHP-LEND-VMM: view {name} is {tuple(v.shape)} {v.dtype}, the module needs {tuple(shape)} {dtype}")
                p = torch.nn.Parameter(v, requires_grad=False)
            else:
                p = torch.nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
            set_weight_attrs(p, attrs)
            layer.register_parameter(name, p)
        if va_rows > 0:
            from flliper.srt import formhp_va_head as _fva

            if born is not None:
                layer._formhp_lend_vmm = True
                _fva._TAIL_BY_PTR[int(layer.w13_trellis.data.data_ptr())] = va_rows
            else:
                _fva.disarm("EXL3 tier module born with headroom rows but without the lend arena's views")

    def create_moe_runner(self, layer: torch.nn.Module, moe_runner_config: Any):
        self.moe_runner_config = moe_runner_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Nothing is repacked: the rows are the checkpoint's bytes and every kernel reads them as they are."""
        return None

    def apply(self, layer: torch.nn.Module, dispatch_output: Any) -> Any:
        """The whole MoE of a module that holds EVERY expert (the drafter): the arena call of the expert format with every lane local."""
        from flliper.srt.expfmt import entry as _fx
        from flliper.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        topk_weights, topk_ids, _ = dispatch_output.topk_output
        fmt = _fx.entry_named("exl3")
        block = fmt.ops.marlin_block_from_layer(layer)
        out = fmt.ops.masked_moe(x, block, topk_ids.to(torch.int32), topk_weights.to(torch.float32))
        return StandardCombineInput(hidden_states=out)


ENV_GEMM_AUTOTUNE = "FLLIPER_EXL3_GEMM_AUTOTUNE"
_SMS: Dict[int, int] = {}


#: a part narrower than this WOULD run faster on ``n_out / 16`` SMs than on all of them. Measured on the 5090 (gap X3A19, 21.11.,
#: recorded graphs, 8 rows): k_proj / v_proj 2560->512 on all 170 SMs 37.1 us, on 32 SMs 14.4 us (the tuner's own choice 12.4 us);
#: the wide parts want every SM (q_proj 12288: 20.3 us on 170, 32.9 us on 64; in_proj 6144: 16.5 / 20.6 us).
NARROW_PART = 2048
ENV_NARROW_SMS = "FLLIPER_EXL3_DENSE_NARROW_SMS"


def part_force_sms(device: torch.device, n_out: int) -> int:
    """The fixed launch of ONE part: EVERY SM of the card, whatever its width (0 = the kernel's tuner: the measurement switch of
    :func:`gemm_force_sms`). ``FLLIPER_EXL3_DENSE_NARROW_SMS=1`` = a narrow part on ``n_out / 16`` SMs (at least 8) -- a
    measurement arm for ONE stream, never a server.

    FINDING boots X3A20 / X3A21 / X3A23 (21.11.; all dead, the host silent inside a decode round -- round
    21 / 13 / 3 -- with the sliced bundle and without it): what the three had in common was the launch of narrow parts on fewer SMs.
    ExLlamaV3's kernels order their partial sums on words of the card's ONE lock buffer (exl3_devctx ``get_locks``;
    exl3_gemm_inner.cuh ``locks[slice_m * blocks_n + slice2_n]``, the z-group barriers behind them). A launch on every SM cannot run
    beside another one; two launches of 40 SMs can -- and the server replays its round graphs on side streams while the scheduler
    thread computes on its own. PROVEN in the gap of X3A23 (22.11., 5090, test_two_streams_at_once_...): two modules of narrow
    parts on two streams DID NOT END within 120 s; the same two with every launch on all SMs: 2000 graph replays beside 1048 eager
    calls in 1.6 s. The boot with every launch on all SMs came up and decodes (X3A23). ExLlamaV3 itself has one stream."""
    n = gemm_force_sms(device)
    if n <= 0 or int(n_out) >= NARROW_PART or str(os.environ.get(ENV_NARROW_SMS, "0")).strip().lower() not in ("1", "true", "on", "yes"):
        return n
    return max(8, min(n, int(n_out) // 16))


ENV_BUNDLE = "FLLIPER_EXL3_DENSE_BUNDLE"
#: rows up to which a module of several parts runs as ONE ``exl3_mgemm`` in sliced mode -- ExLlamaV3's own bound for its sliced
#: Q/K/V bundle (modules/sliding_attn.py project_qkv_sliced: m <= 32); one row keeps the in-place launch per part (measured equal
#: or faster there), more rows the launch per part
BUNDLE_MAX_ROWS = 32
#: the narrowest column slice of a bundle (ExLlamaV3 SlicedMultiLinear.min_width); the slice width is the gcd of the parts' widths
BUNDLE_MIN_WIDTH = 256
ENV_BUNDLE_CHUNKS = "FLLIPER_EXL3_DENSE_BUNDLE_CHUNKS"


def bundle_chunks_on() -> bool:
    """More than ``BUNDLE_MAX_ROWS`` rows (below the transient unpack's bound) run the bundle in equal pieces of at most that many rows
    (default ON; 0 = the launch per part above 32 rows, as before -- a measurement arm).

    FINDING boot X3A35 (22.11., FORMHP-DENSECLOCK-FINE by decode rows; for the round times by batch size):
    q | k | v costs an attention layer 68 us at 8 rows, 73 at 16, 124 at 32 -- and 393 at 40, 515 at 64; in_proj 42 / 36 / 60 -- 115 /
    147. Above 32 rows the bundle stopped and the parts ran as launches of their own (each forced onto every SM). The NVFP4 boots'
    one bf16 product stays at 38-40 us whatever the rows; the round at eight seats is 53-54 ms against 38-41 (FORMHP-ANLAUF), the
    fixed layers 19.5-24 ms of it against 11-13. Two bundles of 32 rows are 2 x 124 us instead of 515."""
    return str(os.environ.get(ENV_BUNDLE_CHUNKS, "1")).strip().lower() not in ("0", "false", "off", "no")


def bundle_chunk_rows(rows: int) -> List[int]:
    """The pieces a call of ``rows`` > ``BUNDLE_MAX_ROWS`` rows is cut into: the fewest pieces of at most ``BUNDLE_MAX_ROWS`` rows, as
    equal as they go (40 -> 20 + 20, 64 -> 32 + 32, 65 -> 22 + 22 + 21) -- never a piece of one row (the bundle's buffers start at 2)."""
    rows = int(rows)
    n = -(-rows // BUNDLE_MAX_ROWS)
    base, extra = divmod(rows, n)
    return [base + (1 if i < extra else 0) for i in range(n)]
#: a module whose parts are all EQUALLY wide is no sliced bundle (default; 1 = a measurement arm for the device test only).
#: FINDING boot X3A20 (21.11., boot dead): the first eager round after the captures never came back from the card -- the
#: host silent for 10 s in a GPU sync (LOOP-ITER-SLOW-STACK ... formhp_sampler_parity.run_selftest ``.cpu()``), every peer in its
#: arrival deadline. Of the three multi-part modules q | k | v (slices of 512) and in_proj qkv | z (2048) had run on the card in the
#: gap before that boot, eagerly and recorded; the shared expert's gate | up (640 | 640 = two slices of 640, one per part) had not.
#: ExLlamaV3 itself slices only bundles of UNEQUAL widths ("a wide Q can't leave the K/V groups idle"); nothing is gained by
#: slicing equal parts, their launch per part is the measured path of every boot up to X3A19.
ENV_BUNDLE_EQUAL = "FLLIPER_EXL3_DENSE_BUNDLE_EQUAL"
#: the bundles' shared work buffers per (card, input width, part widths, rows): the parts' outputs, their address table, the input
#: transform's slabs. Shared by every layer of the same shape (calls are sequential on the stream; the result is copied out at once)
_BUNDLE_BUF: Dict[tuple, dict] = {}


def bundle_on() -> bool:
    """A module of several parts (q | k | v, in_proj qkv | z, the shared expert's gate | up) as ONE kernel launch at decode row
    counts (default ON; 0 = one launch per part -- a measurement arm).

    FINDING boot X3A15 / gap X3A19 (21.11.): the decode's dense part was no faster than the NVFP4 boots' although it reads half the
    bytes -- q/k/v at 8 rows took three launches and 90 us against 20.6 us for one bf16 product. ExLlamaV3 runs these modules as one
    ``exl3_mgemm`` (SlicedMultiLinear: equal-width column slices of the parts, one input transform per part): measured 22.7 us for
    q/k/v and 27.0 us for in_proj at 8 rows, the numbers of the per-part launches within 6e-4.

    On every card (:func:`bundle_safe`): no launch of these kernels runs beside another one, because every single launch takes
    every SM (:func:`part_force_sms`) and a bundle more than half of them."""
    return str(os.environ.get(ENV_BUNDLE, "1")).strip().lower() not in ("0", "false", "off", "no")


ENV_BUNDLE_ANY_ARCH = "FLLIPER_EXL3_DENSE_BUNDLE_ANY_ARCH"
#: the newest compute capability on which ``exl3_mgemm`` keeps its group barriers LAUNCH-LOCAL (``grid.sync()``). Above it
#: (exl3_gemm_kernel.cuh: ``__CUDA_ARCH__ > 890`` -- Hopper, Blackwell: the 5090 is sm_120) the kernel synchronises its z-groups on
#: counters in the card's ONE lock buffer (``group_barrier(blockIdx.z, gridDim.x, locks + BARRIER_LOCKS_OFFSET)``).
BUNDLE_LOCAL_BARRIER_MAX_CC = (8, 9)
_CC: Dict[int, Tuple[int, int]] = {}


def bundle_safe(device: torch.device) -> bool:
    """Whether a sliced bundle may run on ``device`` in THIS server: every card (default), because NO launch of these kernels can
    run beside another one -- ``FLLIPER_EXL3_DENSE_BUNDLE_ANY_ARCH=0`` = only where the kernel's barrier is the launch's own
    (compute capability <= 8.9; a bisect switch).

    The kernels order their work on words of the card's ONE lock buffer (from sm_90 on also the bundle's group barriers), and the
    server computes on two streams at once (the QSA indexer beside q | k | v in every attention layer, graphs on side streams). What
    killed the boots X3A20 / X3A21 / X3A23 (21.11.) were launches on FEWER than all SMs: two of them fit the card side by side and
    meet in those words (:func:`part_force_sms`, proven on the card). Every single launch now takes every SM, and a bundle's fixed
    launch takes more than half of them whatever its slices (exl3_gemm.cu: ``num_sms = total / slices``, doubled for long tiles,
    ``concurrency = total / num_sms``: 168 of 170 blocks for q | k | v and for in_proj) -- cooperative launches, all blocks resident
    at once: none of them starts while another runs.
    PROVEN on the 5090 (gap X3A26, 22.11., test_two_streams_at_once_...[mix]): bundles and single launches mixed on two
    streams, 20 000 graph replays beside the eager rounds, ended; the boot with the bundle on the 5090 (X3A26 + this switch)
    decodes -- FORMHP-GRAPHCLOCK dense 8.51-8.60 ms a round against 9.58-9.83 with a launch per part (in_proj 51 -> 42 us,
    q | k | v 152 -> 118 us an attention layer; the NVFP4 boot: 8.2 ms)."""
    if device.type != "cuda":
        return True
    if str(os.environ.get(ENV_BUNDLE_ANY_ARCH, "1")).strip().lower() not in ("0", "false", "off", "no"):
        return True
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cc = _CC.get(idx)
    if cc is None:
        cc = _CC[idx] = tuple(int(v) for v in torch.cuda.get_device_capability(idx))
    return cc <= BUNDLE_LOCAL_BARRIER_MAX_CC


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def bundle_tables(layer: torch.nn.Module, ext: Any) -> Optional[dict]:
    """The address tables of a multi-part module for ``exl3_mgemm`` in sliced mode (ExLlamaV3 SlicedMultiLinear, field for field):
    one entry per column slice -- the trellis and svh addresses at the slice's first column, the slice width, the part's full width
    (the row stride), the part it belongs to -- and one suh address per part. Built once per module on its first call OUTSIDE a graph
    capture (the tables are copied to the card: a copy recorded into a graph would be replayed from freed host memory), rebuilt when
    the module's rows moved. None = not a bundle (one part, parts of different rates / codebooks, a slice width that is not whole
    128-blocks or below ``BUNDLE_MIN_WIDTH``, parts that are all equally wide (``ENV_BUNDLE_EQUAL``), a kernel module without
    ``exl3_mgemm``) or not built yet inside a capture."""
    import math

    b = getattr(layer, "_exl3_bundle", None)
    tr0 = layer.exl3_trellis_0
    if b is False or (b is not None and b["anchor"] == int(tr0.data_ptr())):
        return b or None
    parts = layer._exl3_parts
    widths = [int(n) for n, _k, _cb in parts]
    width = math.gcd(*widths) if len(widths) > 1 else 0
    equal = len(set(widths)) == 1 and str(os.environ.get(ENV_BUNDLE_EQUAL, "0")).strip().lower() not in ("1", "true", "on", "yes")
    if (len(parts) < 2 or equal or len({int(k) for _n, k, _cb in parts}) != 1 or len({cb for _n, _k, cb in parts}) != 1 or width % 128 != 0
            or width < BUNDLE_MIN_WIDTH or not callable(getattr(ext, "exl3_mgemm", None))):
        layer._exl3_bundle = False
        return None
    if tr0.is_cuda and _capturing():
        return None
    dev = tr0.device
    tr_ptrs, sv_ptrs, strides, srcs, tgt, su_ptrs = [], [], [], [], [], []
    for i, n in enumerate(widths):
        tr, su, sv = getattr(layer, f"exl3_trellis_{i}"), getattr(layer, f"exl3_suh_{i}"), getattr(layer, f"exl3_svh_{i}")
        if not (tr.is_contiguous() and su.is_contiguous() and sv.is_contiguous()) or tr.dim() != 3:
            layer._exl3_bundle = False
            return None
        su_ptrs.append(int(su.data_ptr()))
        for n0 in range(0, n, width):
            tr_ptrs.append(int(tr.data_ptr()) + (n0 // 16) * int(tr.shape[-1]) * tr.element_size())
            sv_ptrs.append(int(sv.data_ptr()) + n0 * sv.element_size())
            strides.append(n)
            srcs.append(i)
            tgt.append((i, n0))
    lng, i32 = torch.long, torch.int32
    b = {"anchor": int(tr0.data_ptr()), "width": width, "widths": tuple(widths), "tgt": tuple(tgt), "n_src": len(parts),
         "K": float(parts[0][1]), "mcg": parts[0][2] == "mcg", "mul1": parts[0][2] == "mul1",
         "tr": torch.tensor(tr_ptrs, dtype=lng, device=dev), "sv": torch.tensor(sv_ptrs, dtype=lng, device=dev),
         "su": torch.tensor(su_ptrs, dtype=lng, device=dev), "n_list": torch.full((len(tgt),), width, dtype=i32, device=dev),
         "strides": torch.tensor(strides, dtype=i32, device=dev), "srcs": torch.tensor(srcs, dtype=i32, device=dev),
         "carrier": torch.empty((1, 1, width), dtype=torch.float16, device=dev)}
    layer._exl3_bundle = b
    return b


def bundle_buffers(dev: torch.device, k_in: int, b: dict, rows: int) -> Optional[dict]:
    """The shared work buffers of a bundle shape at ``rows`` (module doc of ``_BUNDLE_BUF``); None for a row count outside
    2..``BUNDLE_MAX_ROWS`` and inside a capture before they exist (that call runs per part).

    The buffers of EVERY row count of the shape are made at the shape's first call outside a capture (22 MiB a shape, the plan
    post ``PLAN_BUNDLE_MIB``): whether a recorded graph holds the bundle then no longer hangs on whether an eager call of exactly
    its row count came first (boot X3A26 + bundle, 22.11.: q | k | v 118 us an attention layer; X3A27: 66.6 us -- the same
    code, another call history before the captures)."""
    key = (str(dev), int(k_in), b["widths"], int(rows))
    got = _BUNDLE_BUF.get(key)
    if got is None and not (dev.type == "cuda" and _capturing()) and (str(dev), int(k_in), b["widths"], 2) not in _BUNDLE_BUF:
        for r in range(2, BUNDLE_MAX_ROWS + 1):
            outs = [torch.empty((r, n), dtype=torch.float16, device=dev) for n in b["widths"]]
            c_ptrs = torch.tensor([int(outs[i].data_ptr()) + n0 * outs[i].element_size() for i, n0 in b["tgt"]], dtype=torch.long, device=dev)
            # one transformed-input slab PER PART (an undersized scratch is silent corruption: exl3_gemm.cu checks numel only)
            had = torch.empty((b["n_src"], r, int(k_in)), dtype=torch.float16, device=dev)
            _BUNDLE_BUF[(str(dev), int(k_in), b["widths"], r)] = {"outs": outs, "c_ptrs": c_ptrs, "had": had}
        got = _BUNDLE_BUF.get(key)
    return got


def bundle_prepare(layer: torch.nn.Module, ext: Any, dev: torch.device) -> Optional[dict]:
    """The module's tables and its shape's buffers, made at the module's FIRST call outside a capture -- whatever that call's row
    count (one decode row, a prefill chunk): -> the tables, or None (no bundle / inside a capture before they exist)."""
    bund = bundle_tables(layer, ext)
    if bund is not None:
        bundle_buffers(dev, int(layer._exl3_in), bund, 2)
    return bund


ENV_MLP_FUSED = "FLLIPER_EXL3_MLP_FUSED"
#: rows up to which a gated MLP (the shared expert: gate | up -> silu x up -> down) runs as ONE fused launch -- the decode ladder's top
#: (8 seats x 8 verify rows); more rows keep the linears' own paths (a launch per part, from 512 rows the transient unpack)
MLP_FUSED_MAX_ROWS = 64
#: ``MOE_COOP_ACT_SILU`` of exl3_moe_coop: silu(gate) * up
_MLP_ACT_SILU = 0
#: the fused MLP's work buffers per (card, in, inter, out): shared by every layer's shared expert (sequential on its stream)
_MLP_BUF: Dict[tuple, dict] = {}


def mlp_fused_on() -> bool:
    """A gated MLP of packed linears (the SHARED EXPERT: gate | up, silu, down) as ExLlamaV3's fused one-expert launch at decode row
    counts (default ON; 0 = the linears' own launches -- a measurement arm).

    FINDING boot X3A29 (22.11., FORMHP-GRAPHCLOCK): host_tier 6.2-7.7 ms a round = 130-160 us a layer although the 5090 computed
    only 14-20 routed experts a layer (the kernel alone: 20 us + 1.7 an expert + 0.56 a lookup = ~55 us). The rest is the shared
    expert, which runs BESIDE the routed experts on the window's side stream (formhp_graph_window FORMHP-SHARED-SIDE): gate and up
    640 wide as two ``exl3_gemm`` launches that must take every SM (35-37 us each at 8 rows; :func:`part_force_sms`), the down
    projection a third, plus the casts -- launches that exclude everything else on the card. ExLlamaV3 computes exactly this module
    as a one-expert launch of its fused MoE kernel (libtorch/blocksparse_mlp.cpp "Shared expert fused launch", ``sh_coop``;
    modules/block_sparse_mlp.py ``shared_coop_ok``): ``exl3_moe_coop`` with one-entry address tables, expert 0, weight 1, at the
    shared expert's own bit width. That kernel keeps its counters in the caller's scratch (no word of the card's lock buffer), so
    it runs beside the routed launch."""
    return str(os.environ.get(ENV_MLP_FUSED, "1")).strip().lower() not in ("0", "false", "off", "no")


def mlp_tables(gate_up: torch.nn.Module, down: torch.nn.Module, ext: Any) -> Optional[dict]:
    """The one-entry address tables of a gated MLP for ``exl3_moe_coop`` (gate, up, down: trellis / suh / svh) -- built once at the
    module's first call outside a capture, rebuilt when its rows moved. None = not this shape (``gate_up`` is not two packed parts
    of one width, bit rate and codebook; ``down`` is not one packed part fed by that width; a half-integer bit rate; a 3inst
    codebook; widths that are no whole 128-blocks; a kernel module without ``exl3_moe_coop``) or not built yet inside a capture."""
    t = getattr(gate_up, "_exl3_mlp", None)
    gp, dp = getattr(gate_up, "_exl3_parts", None), getattr(down, "_exl3_parts", None)
    if t is False or gp is None or dp is None:
        return None
    g_tr, d_tr = gate_up.exl3_trellis_0, down.exl3_trellis_0
    if t is not None and t["anchor"] == (int(g_tr.data_ptr()), int(d_tr.data_ptr())):
        return t
    k_in, inter, n_out = int(gate_up._exl3_in), int(gp[0][0]), int(down._exl3_out)
    ok = (len(gp) == 2 and len(dp) == 1 and int(gp[1][0]) == inter and int(down._exl3_in) == inter
          and len({int(k) for _n, k, _cb in gp}) == 1 and len({cb for _n, _k, cb in tuple(gp) + tuple(dp)}) == 1 and gp[0][2] in ("mul1", "mcg")
          and float(gp[0][1]) == int(gp[0][1]) and float(dp[0][1]) == int(dp[0][1]) and 1 <= int(gp[0][1]) <= 8 and 1 <= int(dp[0][1]) <= 8
          and k_in % 128 == 0 and inter % 128 == 0 and n_out % 128 == 0 and callable(getattr(ext, "exl3_moe_coop", None)))
    if not ok:
        gate_up._exl3_mlp = False
        return None
    if g_tr.is_cuda and _capturing():
        return None
    rows = [gate_up.exl3_trellis_0, gate_up.exl3_suh_0, gate_up.exl3_svh_0, gate_up.exl3_trellis_1, gate_up.exl3_suh_1, gate_up.exl3_svh_1,
            down.exl3_trellis_0, down.exl3_suh_0, down.exl3_svh_0]
    if not all(r.is_contiguous() for r in rows):
        gate_up._exl3_mlp = False
        return None
    dev = g_tr.device
    one = lambda r: torch.tensor([int(r.data_ptr())], dtype=torch.long, device=dev)   # noqa: E731
    names = ("g_tr", "g_su", "g_sv", "u_tr", "u_su", "u_sv", "d_tr", "d_su", "d_sv")
    t = {n: one(r) for n, r in zip(names, rows)}
    t.update(anchor=(int(g_tr.data_ptr()), int(d_tr.data_ptr())), k_in=k_in, inter=inter, n_out=n_out, k_gu=float(gp[0][1]), k_d=float(dp[0][1]),
             mcg=gp[0][2] == "mcg", mul1=gp[0][2] == "mul1")
    gate_up._exl3_mlp = t
    return t


def mlp_buffers(dev: torch.device, t: dict) -> Optional[dict]:
    """The fused MLP's work buffers for up to ``MLP_FUSED_MAX_ROWS`` rows (``_MLP_BUF``); None inside a capture before they exist.
    Sized as exl3_moe_coop.cu reads them: per slot the rotated inputs, the gate / up outputs, the activation, the down output; the
    counters (``exl3_moe_coop_ctr_len``); the result; expert 0 with weight 1 for every row."""
    key = (str(dev), t["k_in"], t["inter"], t["n_out"])
    got = _MLP_BUF.get(key)
    if got is None:
        if dev.type == "cuda" and _capturing():
            return None
        r, k_in, inter, n_out = MLP_FUSED_MAX_ROWS, t["k_in"], t["inter"], t["n_out"]
        f16, f32 = torch.float16, torch.float32
        ctr_len = r * (inter // 128) + r * (n_out // 128) + 2 + (r + 1) + r
        got = _MLP_BUF[key] = {
            "had_g": torch.zeros((r, k_in), dtype=f16, device=dev), "had_u": torch.zeros((r, k_in), dtype=f16, device=dev),
            "gu_g": torch.zeros((r, inter), dtype=f16, device=dev), "gu_u": torch.zeros((r, inter), dtype=f16, device=dev),
            "act": torch.zeros((r, inter), dtype=f16, device=dev), "d_out": torch.zeros((r, n_out), dtype=f32, device=dev),
            "ctr": torch.zeros((ctr_len,), dtype=torch.int32, device=dev), "out": torch.zeros((r, n_out), dtype=f32, device=dev),
            "sel": torch.zeros((r, 1), dtype=torch.long, device=dev), "rw": torch.ones((r, 1), dtype=f16, device=dev)}
    return got


def mlp_fused(gate_up: torch.nn.Module, down: torch.nn.Module, x: torch.Tensor) -> Optional[torch.Tensor]:
    """``down(silu(gate(x)) * up(x))`` of a gated MLP of packed linears in ``x``'s dtype through ExLlamaV3's fused one-expert launch
    (:func:`mlp_fused_on`) -- or None: not such a module, switched off, no rows, more than ``MLP_FUSED_MAX_ROWS`` rows, or a first
    call inside a capture (the caller computes the linears as before). The tables and buffers are made at the module's first call
    outside a capture, whatever its row count."""
    if getattr(gate_up, "_exl3_parts", None) is None or not mlp_fused_on():
        return None
    from flliper.srt.expfmt.kernel_impl import exl3_cuda

    try:
        ext = exl3_cuda.ext()
    except Exception:  # noqa: BLE001 -- no kernel module in this process: the linears' own (refusing) path names it
        return None
    t = mlp_tables(gate_up, down, ext)
    if t is None:
        return None
    b = mlp_buffers(x.device, t)
    lead = x.shape[:-1]
    rows = 1
    for d in lead:
        rows *= int(d)
    if b is None or not 1 <= rows <= MLP_FUSED_MAX_ROWS or int(x.shape[-1]) != t["k_in"]:
        return None
    a = x.reshape(rows, t["k_in"])
    a = (a if a.dtype == torch.float16 else a.to(torch.float16)).contiguous()
    out = b["out"][:rows]
    ext.exl3_moe_coop(a, b["sel"][:rows], b["rw"][:rows], 0, 1, t["k_in"], t["g_tr"], t["g_su"], t["g_sv"], t["u_tr"], t["u_su"], t["u_sv"],
                      t["d_tr"], t["d_su"], t["d_sv"], None, None, None, t["k_gu"], t["k_gu"], t["k_d"], t["mcg"], t["mul1"], _MLP_ACT_SILU, 0.0,
                      True, b["had_g"], b["had_u"], b["gu_g"], b["gu_u"], b["act"], b["d_out"], b["ctr"], out, None, None)
    y = out.to(x.dtype) if x.dtype != torch.float32 else out.clone()       # never a view of the shared scratch
    return y.reshape(*lead, t["n_out"])


#: the fused launch and the linears' own launches compute the same module with other rounding (measured on the reference codec: < 6e-3)
MLP_CHECK_REL = 2e-2
_MLP_CHECK = {"ok": 0, "bad": 0}


def mlp_check_due(gate_up: torch.nn.Module) -> bool:
    """The module's fused tables exist and its fused launch was not compared with its linears yet (once per module and table set, never
    inside a capture: the comparison reads the card)."""
    t = getattr(gate_up, "_exl3_mlp", None)
    if not isinstance(t, dict) or t.get("checked"):
        return False
    tr = getattr(gate_up, "exl3_trellis_0", None)
    return not (tr is not None and tr.is_cuda and _capturing())


def mlp_selfcheck(gate_up: torch.nn.Module, down: torch.nn.Module, x: torch.Tensor, reference: Any) -> bool:
    """formhp-exl3-1121 (shared 2): the first rows of the module's first call outside a capture through BOTH ways -- the fused one-expert
    launch and ``reference`` (the linears' own launches, the path of every boot up to X3A29) -- before a recorded graph ever carries the
    fused launch. Agreement within ``MLP_CHECK_REL``: the module is marked checked. Anything else (a difference, a non-finite number,
    an error of the launch): the fused way is switched OFF for this module (``_exl3_mlp = False``: the linears from here on), named as
    an ERROR with the numbers -- a boot never answers through a launch that disagrees with its reference. -> agreed."""
    import math

    t = getattr(gate_up, "_exl3_mlp", None)
    if not isinstance(t, dict):
        return True
    why = ""
    ok = False
    try:
        x8 = x.detach().reshape(-1, int(x.shape[-1]))[:8].contiguous()
        if int(x8.shape[0]) < 1:
            return True
        y_f = mlp_fused(gate_up, down, x8)
        if y_f is None:
            return True                                                # no fused launch for this call (buffers not made yet): asked again
        y_r = reference(x8)
        num = float((y_f.float() - y_r.float()).norm())
        den = float(y_r.float().norm())
        rel = num / max(den, 1e-6)
        ok = math.isfinite(num) and math.isfinite(den) and rel <= MLP_CHECK_REL
        why = f"rel err {rel:.2e} over {int(x8.shape[0])} rows (|ref| {den:.3f})"
    except Exception as exc:  # noqa: BLE001 -- a launch that throws is a launch that is not used
        why = f"{type(exc).__name__}: {str(exc)[:200]}"
    if ok:
        t["checked"] = True
        _MLP_CHECK["ok"] += 1
        if _MLP_CHECK["ok"] == 1:
            logger.info("EXL3 MLP-FUSED self-check ok (first module): the fused one-expert launch agrees with the linears' own launches, %s; "
                        "limit %.0e (every gated MLP of packed linears is checked once at its first call outside a capture)", why, MLP_CHECK_REL)
        return True
    gate_up._exl3_mlp = False
    _MLP_CHECK["bad"] += 1
    logger.error("EXL3 MLP-FUSED SELF-CHECK FAILED (%d module(s)): %s -- limit %.0e; this module keeps its linears' own launches (the path of "
                 "before), the fused launch is off for it", _MLP_CHECK["bad"], why, MLP_CHECK_REL)
    return False


def gemm_force_sms(device: torch.device) -> int:
    """The ``force_num_sms`` word of ``exl3_gemm`` for ``device``: the card's SM count = a FIXED launch, no autotuner.

    FINDING third boot (21.11., X3A5): ExLlamaV3's launch autotuner times its candidate kernel shapes on the FIRST call of every
    (linear geometry, row count) -- measured 0.1 to 2.5 s each on the 5090 -- and the model's eleven dense geometries tuned back to back
    inside one prefill pass: the host was silent for more than the peers' 10 s arrival deadline (FormhpPeerDeadline, boot dead). A fixed
    launch has no such first call (measured: the same time per call at decode row counts). ``FLLIPER_EXL3_GEMM_AUTOTUNE=1`` hands the
    choice back to the tuner (measurement only)."""
    if str(os.environ.get(ENV_GEMM_AUTOTUNE, "0")).strip().lower() in ("1", "true", "on", "yes"):
        return 0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    n = _SMS.get(idx)
    if n is None:
        n = _SMS[idx] = int(torch.cuda.get_device_properties(idx).multi_processor_count)
    return n


ENV_UNPACK_ROWS = "FLLIPER_EXL3_DENSE_UNPACK_ROWS"
UNPACK_ROWS = 512
#: from how many rows on this model's dense layers took less time through the unpacked weight on this card (written between two passes, formhp_stream_learn.settle_unpack); None = nobody knows yet
MEASURED_ROWS: List[Optional[int]] = [None]
#: columns unpacked at once (ExLlamaV3's MAX_RECONSTRUCT_SLICE_N): bounds the transient weight of one launch
UNPACK_SLICE_N = 32768
_UNPACK_BUF: Dict[int, torch.Tensor] = {}


def unpack_min_rows() -> int:
    """Rows from which a fixed layer is computed through a TRANSIENT unpacked weight (prefill and decode never run at the
    same time, the prefill takes the fastest way; ExLlamaV3 does the same above its reconstruct threshold): the layer's weight is
    unpacked into one reused scratch on the card, multiplied, and the next layer overwrites it -- nothing unpacked is kept. Below it
    (every decode round) the kernel computes straight from the packed rows. Measured on the 5090: the packed kernel is on par up to
    8 rows and 2 to 3.6 times slower than a plain fp16 product at 4096. 0 = never unpack (measurement arm).

    ds41-1227: a number in the environment (or the switch file) stands. Without one it is what the prompts of this model on this card have shown (:data:`MEASURED_ROWS`, formhp_stream_learn: some 150 rows for the
    DeepSeek-V4.1, 400 for the 422B), :data:`UNPACK_ROWS` until they have. ExLlamaV3 has one number for all, 144."""
    raw = str(os.environ.get(ENV_UNPACK_ROWS, "") or "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            return UNPACK_ROWS
    return MEASURED_ROWS[0] or UNPACK_ROWS


def _unpack_buffer(device: torch.device, numel: int) -> torch.Tensor:
    """The card's ONE scratch for a transient unpacked weight (fp16, grown to the largest slice seen, never shrunk)."""
    idx = device.index if device.index is not None else (torch.cuda.current_device() if device.type == "cuda" else -1)
    buf = _UNPACK_BUF.get(idx)
    if buf is None or int(buf.numel()) < int(numel):
        buf = _UNPACK_BUF[idx] = torch.empty((int(numel),), dtype=torch.float16, device=device)   # booked by the plan: exl3_cuda.PLAN_UNPACK_MIB
    return buf


ENV_DENSE_INT8 = "FLLIPER_EXL3_DENSE_INT8"
#: ExLlamaV3's EXL3_INT8_PREFILL_MAX_K: above it the weights' steps are finer than int8
DENSE_INT8_MAX_K = 5.0


def dense_int8_on(device: torch.device, bits: float, codebook: str) -> bool:
    """422b-1227: does a dense product of a prompt's pass run on the card's INT8 tensor cores (:func:`int8_product`)? ``FLLIPER_EXL3_DENSE_INT8`` = 1 (also in the switch file); default 0: the activations are
    rounded to 8 bits a row, and that is for the user to say. The WEIGHTS lose nothing: up to 5 bits every value of the mul1 codebook is a whole number of int8 steps. ExLlamaV3 does it by default
    (EXL3_INT8_PREFILL=1, "~1.5-2.3x long-chunk prefill"), on Ampere and later."""
    if str(os.environ.get(ENV_DENSE_INT8, "0") or "0").strip().lower() not in ("1", "true", "on", "yes") or codebook != "mul1" or float(bits) > DENSE_INT8_MAX_K:
        return False
    return device.type != "cuda" or int(torch.cuda.get_device_properties(device).major) >= 8


def int8_product(ext: Any, a: torch.Tensor, trellis: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor, bits: float, y: torch.Tensor, columns: int = UNPACK_SLICE_N) -> None:
    """fp16 rows ``a`` [M, K] times one packed mul1 weight into ``y`` [M, N] (fp16 / fp32, a view with its own row stride), ExLlamaV3's way (modules/quant/exl3.py reconstruct_igemm_quantized, v1.7.5, MIT):
    the rows are transformed and rounded to int8 with a scale each, the weight is unpacked to int8 with ONE scale (into the fp16 path's scratch, half of it), the product carries the output transform."""
    rows, k_in, n_out = int(a.shape[0]), int(a.shape[1]), int(y.shape[1])
    q, scales = torch.empty((rows, k_in), dtype=torch.int8, device=a.device), torch.empty((rows,), dtype=torch.float32, device=a.device)
    ext.had_r_128_quant_int8(a, q, scales, suh, 1.0)
    columns = min(int(columns), UNPACK_SLICE_N)
    for n0 in range(0, n_out, columns):
        n1 = min(n_out, n0 + columns)
        w = _unpack_buffer(a.device, (k_in * (n1 - n0) + 1) // 2).view(torch.int8)[: k_in * (n1 - n0)].view(n1 - n0, k_in)
        step = ext.reconstruct_int8_slice(w, trellis, float(bits), False, True, n0)
        ext.igemm_had_dequant(q, w, y[:, n0:n1], scales, svh[n0:n1], step)


class Exl3LinearMethod(QuantizeMethodBase):
    """A dense linear that stays EXL3 on the card (module doc). ``parts`` = :func:`linear_parts` of the module."""

    def __init__(self, quant_config: Exl3Config, prefix: str, parts: List[tuple], fp32_out: bool = False) -> None:
        self.quant_config = quant_config
        self.prefix = prefix
        self.parts = list(parts)
        #: the head: logits in fp32 straight from the kernel's sums (248 k classes side by side; the sampler takes float32 anyway)
        self.fp32_out = bool(fp32_out)

    def create_weights(self, layer: torch.nn.Module, input_size_per_partition: int, output_partition_sizes: List[int], input_size: int,
                       output_size: int, params_dtype: torch.dtype, **extra_weight_attrs) -> None:
        import numpy as np

        k_in = int(input_size_per_partition)
        if any(int(p[2]) != k_in for p in self.parts) or sum(int(p[3]) for p in self.parts) != sum(int(x) for x in output_partition_sizes):
            raise Exl3LoadError(f"EXL3 module {self.prefix}: {k_in} -> {list(output_partition_sizes)} against the checkpoint's "
                                f"{[(p[0], p[2], p[3]) for p in self.parts]}")
        model_dir = self.quant_config.checkpoint_dir()
        meta = []
        for i, (name, parts, _kin, n_out, k, cb) in enumerate(self.parts):
            for leaf, dt, npdt in (("trellis", torch.int16, np.int16), ("suh", torch.float16, np.float16), ("svh", torch.float16, np.float16)):
                fn, base, ent = parts[leaf]
                a0, b0 = (int(x) for x in ent["data_offsets"])
                shape = tuple(int(x) for x in ent["shape"])
                t = torch.empty(shape, dtype=dt)                      # on the build's device (the host card; "meta" for a probe)
                if not (t.is_meta or t.device.type == "meta"):
                    want = int(np.prod(shape)) * np.dtype(npdt).itemsize
                    if b0 - a0 != want:
                        raise Exl3LoadError(f"EXL3 linear {name[:-7]}.{leaf}: {b0 - a0} B in {fn}, shape {shape} holds {want} B")
                    with open(os.path.join(model_dir, fn), "rb") as fh:
                        raw = bytearray(want)
                        got = os.preadv(fh.fileno(), [raw], int(base) + a0)
                    if got != want:
                        raise Exl3LoadError(f"EXL3 linear {name[:-7]}.{leaf}: short read ({got} of {want} B) from {fn}")
                    t.copy_(torch.frombuffer(raw, dtype=dt).reshape(shape))
                layer.register_parameter(f"exl3_{leaf}_{i}", torch.nn.Parameter(t, requires_grad=False))
            meta.append((int(n_out), int(k), str(cb)))
        layer._exl3_parts = tuple(meta)
        layer._exl3_in = k_in
        layer._exl3_out = sum(m[0] for m in meta)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return None

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``y = x W`` from the packed rows: fp16 activations through ``exl3_gemm`` (the trellis decoded on the fly), one launch per
        part of a fused module, the outputs side by side; back in ``x``'s dtype."""
        from flliper.srt.expfmt.kernel_impl import exl3_cuda

        ext = exl3_cuda.ext()
        lead = x.shape[:-1]
        a = x.reshape(-1, x.shape[-1])
        a = (a if a.dtype == torch.float16 else a.to(torch.float16)).contiguous()
        rows = int(a.shape[0])
        ydt = torch.float32 if self.fp32_out else torch.float16
        y = torch.empty((rows, int(layer._exl3_out)), dtype=ydt, device=a.device)
        n_min = unpack_min_rows()
        bund = buf = None
        if rows and len(layer._exl3_parts) > 1 and not self.fp32_out and bundle_on() and bundle_safe(a.device):
            bund = bundle_prepare(layer, ext, a.device)
        if rows and n_min and rows >= n_min and not self.fp32_out and callable(getattr(ext, "reconstruct_had_slice", None)):
            # many rows (a prefill chunk): unpack the weight into the card's scratch, multiply, move on (module doc of unpack_min_rows)
            k_in, off = int(layer._exl3_in), 0
            for i, (n_out, k, cb) in enumerate(layer._exl3_parts):
                trellis, suh, svh = getattr(layer, f"exl3_trellis_{i}"), getattr(layer, f"exl3_suh_{i}"), getattr(layer, f"exl3_svh_{i}")
                for n0 in range(0, n_out, UNPACK_SLICE_N):
                    n1 = min(n_out, n0 + UNPACK_SLICE_N)
                    w = _unpack_buffer(a.device, k_in * (n1 - n0))[: k_in * (n1 - n0)].view(k_in, n1 - n0)
                    ext.reconstruct_had_slice(w, trellis, suh, svh[n0:], float(k), cb == "mcg", cb == "mul1", n0)
                    ext.hgemm_recon(a, w, y[:, off + n0:off + n1])
                off += n_out
        elif rows:
            fsms = (lambda n: part_force_sms(a.device, n)) if a.is_cuda else (lambda n: 0)
            if bund is not None and 2 <= rows <= BUNDLE_MAX_ROWS:
                buf = bundle_buffers(a.device, int(layer._exl3_in), bund, rows)
            pieces = None
            if bund is not None and buf is None and rows > BUNDLE_MAX_ROWS and bundle_chunks_on():
                # dense 11: more rows than one bundle takes -- the bundle in pieces (bundle_chunks_on); every piece's buffers must exist
                # (made at the module's first call outside a capture), else the launch per part as before
                pieces = [(r, bundle_buffers(a.device, int(layer._exl3_in), bund, r)) for r in bundle_chunk_rows(rows)]
                if any(pb is None for _r, pb in pieces):
                    pieces = None
            if pieces is not None:
                k_in_b = int(layer._exl3_in)
                y = torch.empty((rows, int(layer._exl3_out)), dtype=torch.float16, device=a.device)
                r0 = 0
                for r, pb in pieces:
                    ext.exl3_mgemm(a[r0:r0 + r].view(1, r, k_in_b), bund["tr"], bund["carrier"].expand(len(bund["tgt"]), r, bund["width"]),
                                   bund["su"], pb["had"], bund["sv"], None, None, bund["K"], -1, bund["mcg"], bund["mul1"], -1, -1,
                                   gemm_force_sms(a.device) if a.is_cuda else 0, 1, bund["n_list"], pb["c_ptrs"], bund["strides"], bund["srcs"],
                                   bund["n_src"])
                    # the pieces share the shape's buffers per row count: a piece's result is copied out before the next launch writes them
                    torch.cat(pb["outs"], dim=1, out=y[r0:r0 + r])
                    r0 += r
            elif buf is not None:
                # the whole module as ONE launch (bundle_on): equal-width column slices of the parts, written into the parts' shared
                # output buffers; a FIXED launch (no tuner: its first call is synchronous and not allowed under a graph capture)
                ext.exl3_mgemm(a.view(1, rows, int(layer._exl3_in)), bund["tr"], bund["carrier"].expand(len(bund["tgt"]), rows, bund["width"]),
                               bund["su"], buf["had"], bund["sv"], None, None, bund["K"], -1, bund["mcg"], bund["mul1"], -1, -1,
                               gemm_force_sms(a.device) if a.is_cuda else 0, 1, bund["n_list"], buf["c_ptrs"], bund["strides"], bund["srcs"],
                               bund["n_src"])
                y = torch.cat(buf["outs"], dim=1)
            elif len(layer._exl3_parts) == 1:
                scratch = torch.empty_like(a)
                n_out, _k, cb = layer._exl3_parts[0]
                ext.exl3_gemm(a, layer.exl3_trellis_0, y, layer.exl3_suh_0, scratch, layer.exl3_svh_0, -1, cb == "mcg", cb == "mul1", fsms(n_out))
            elif rows == 1:
                # one row: a part's columns of ``y`` ARE contiguous -- the kernel writes them in place (no part buffer, no copy)
                scratch = torch.empty_like(a)
                off = 0
                for i, (n_out, _k, cb) in enumerate(layer._exl3_parts):
                    ext.exl3_gemm(a, getattr(layer, f"exl3_trellis_{i}"), y[:, off:off + n_out], getattr(layer, f"exl3_suh_{i}"), scratch,
                                  getattr(layer, f"exl3_svh_{i}"), -1, cb == "mcg", cb == "mul1", fsms(n_out))
                    off += n_out
            else:
                scratch = torch.empty_like(a)
                # several rows: the kernel writes contiguous rows, so every part gets its own buffer; ONE concatenation puts them side
                # by side (FINDING X3A15, FORMHP-DENSECLOCK-FINE at 8 rows: q/k/v 197 us against 88 us for the one bf16 product of the
                # NVFP4 boots -- a copy launch per part on top of the part's own launch; the device test times the pieces)
                outs = []
                for i, (n_out, _k, cb) in enumerate(layer._exl3_parts):
                    part = torch.empty((rows, n_out), dtype=ydt, device=a.device)
                    ext.exl3_gemm(a, getattr(layer, f"exl3_trellis_{i}"), part, getattr(layer, f"exl3_suh_{i}"), scratch,
                                  getattr(layer, f"exl3_svh_{i}"), -1, cb == "mcg", cb == "mul1", fsms(n_out))
                    outs.append(part)
                y = torch.cat(outs, dim=1)
        out = (y if self.fp32_out else y.to(x.dtype)).reshape(*lead, int(layer._exl3_out))
        return out if bias is None else out + bias
