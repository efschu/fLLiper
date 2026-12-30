# SPDX-License-Identifier: Apache-2.0
"""FORMHP-MTP-FORMAT methods (D4-M1): the MTP drafter's projections in Q8_0 and its routed experts in Basalt Q2_0 (default ``q2q8``) or
NVFP4-W4A16 on the main experts' Marlin path (fallback ``nvfp4``). Chosen per module by ``formhp_mtp_basalt.linear_method`` /
``formhp_mtp_basalt.moe_method`` while the Form B host builds its MTP draft (``formhp_construct.draft_quant_load_scope``).

Kernels (Bestand first):
* Q8_0 projections: the tree's GGUF path, ``gguf.fused_mul_mat_gguf(x, qweight, 8)`` (MMVQ for small M, MMQ otherwise, from the
  pinned sgl wheel). Basalt's Q8_0 section is ggml's Q8_0 byte for byte (model_sections.py:387-398), so its bytes go in unchanged.
* Q2_0 routed experts: NO kernel in the tree (GGUF MoE knows Q2_K, not Basalt's Q2_0; Marlin has no 2-bit weight) -> the Triton grouped
  mat-vec of ``layers/moe/formhp_mtp_q2_moe.py`` (W2A16, fp32 accumulation), its torch reference on CPU.
* NVFP4: ``ModelOptNvFp4FusedMoEMethod`` on the Marlin backend (the main experts' W4A16 path) with the ``nvfp4_online`` load-time
  conversion; the converter is ``formhp_mtp_basalt.quantize_nvfp4`` (device-agnostic, bit-identical to the tier-numerics reference) instead
  of FlashInfer's CUDA quantiser.
"""

from __future__ import annotations

import logging
import threading
from typing import List, Optional, Sequence, Tuple

import torch
from torch.nn import Parameter

from flliper.srt import formhp_mtp_basalt as mb
from flliper.srt.layers.quantization.base_config import FusedMoEMethodBase, LinearMethodBase

logger = logging.getLogger(__name__)

GGUF_Q8_0 = 8
#: per-instance override of the GGUF kernel (a failed boot self-test falls back to the dequant + matmul reference, named)
_Q8_KERNEL_OK = {"gguf": True}


def q8_kernel_ok() -> bool:
    return bool(_Q8_KERNEL_OK["gguf"])


def set_q8_kernel_ok(ok: bool) -> None:
    _Q8_KERNEL_OK["gguf"] = bool(ok)


def q8_0_matmul(x: torch.Tensor, qweight: torch.Tensor, k: int, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """y = x @ W^T for a Q8_0 weight [N, K/32*34]. CUDA: the GGUF kernel; CPU (tests) or after a failed self-test: the reference."""
    lead = x.shape[:-1]
    x2 = x.reshape(-1, k)
    n = qweight.shape[0]
    if x2.is_cuda and q8_kernel_ok():
        from flliper.srt.layers.quantization.gguf import fused_mul_mat_gguf

        y = fused_mul_mat_gguf(x2.contiguous(), qweight, GGUF_Q8_0)
    else:
        w = mb.dequantize_q8_0(qweight, k)
        y = (x2.to(torch.float32) @ w.t())
    return y.to(out_dtype or x.dtype).reshape(*lead, n)


def check_q8_weight(w: torch.Tensor, n: int, k: int, what: str) -> None:
    """230cm (Xid 13 in ``dequantize_block<32,1,dequantize_q8_0>``, grid 12800 x 256 = the 2560 x 2560 ``fc_embedding`` / ``fc_hidden``): the
    Q8_0 weight the GGUF kernels read must be exactly [n, k/32*34] uint8, contiguous, and on the card whenever there is one -- else a named
    refusal instead of a kernel reading past (or beside) the bytes."""
    want = (int(n), int(k) // mb.Q8_BLOCK * mb.Q8_BYTES)
    if w.dtype != torch.uint8 or tuple(w.shape) != want or not w.is_contiguous():
        raise ValueError(f"{mb.MARK}: {what} Q8_0 weight {tuple(w.shape)} {w.dtype} contiguous={w.is_contiguous()} != {want} uint8 contiguous "
                         f"({n} rows x {k} in / 32 x 34 B)")
    if torch.cuda.is_available() and not w.is_cuda:
        raise ValueError(f"{mb.MARK}: {what} Q8_0 weight is on {w.device}, not on the card -- the GGUF kernels would read host memory")


def reserve_q8_dequant_workspace(n: int, k: int, dtype: torch.dtype, device) -> None:
    """230cm: the GGUF large-batch path (M > FLLIPER_GGUF_MMQ_MAX_TOKENS: the prefill draft extend, a captured draft extend at bs >= 3)
    dequantises the whole Q8_0 weight into the shared #63 workspace. The GGUF linear methods size that workspace at LOAD time
    (``gguf._reserve_dequant_workspace``); the MTP Q8_0 layers did not, so it grew at forward time -- a new buffer while a captured graph
    still points into the freed old one (the chunk room's empty_cache returns it to the driver: an MMU fault on the next replay). Reserved
    here, at load, for this layer's [n, k] target in the dtype the forward dequantises into."""
    if not (torch.cuda.is_available() and torch.device(device).type == "cuda"):
        return
    from flliper.srt.layers.quantization import gguf as _gguf

    _gguf._reserve_dequant_workspace(int(n) * int(k), dtype, torch.device(device))


def _shard_index(shard_id, n_shards: int) -> int:
    if shard_id is None:
        return 0
    if isinstance(shard_id, str):
        return {"q": 0, "k": 1, "v": 2}[shard_id]
    return int(shard_id)


def _q8_rows_from(source_short: str, loaded: torch.Tensor, device) -> torch.Tensor:
    """Q8_0 bytes of one shard: Basalt's section bytes when the armed dense source carries ``source_short``, else our own Q8_0 of ``loaded``."""
    hit = mb.basalt_dense_tensor(source_short)
    if hit is not None and hit[0] == "q8_0":
        q = hit[1]
        if q.shape[0] != loaded.shape[0] or q.shape[1] * mb.Q8_BLOCK != loaded.shape[1] * mb.Q8_BYTES:
            raise ValueError(f"{mb.MARK}: Basalt {source_short} {tuple(q.shape)} does not match the checkpoint shard {tuple(loaded.shape)}")
        return q.to(device)
    return mb.quantize_q8_0(loaded.to(device))


class FormhpMtpQ8_0LinearMethod(LinearMethodBase):
    """A ``LinearBase`` of the MTP drafter as Q8_0: one uint8 parameter ``weight`` [sum(out), in/32*34]; the loader quantises each incoming
    BF16 shard (or takes the armed Basalt section's bytes for it) into its row range. No bias (none of the set has one)."""

    def __init__(self, prefix: str, shards: Sequence[str]):
        self.prefix = prefix
        self.shards = tuple(shards)

    def create_weights(self, layer, input_size_per_partition: int, output_partition_sizes: List[int], input_size: int, output_size: int,
                       params_dtype: torch.dtype, **extra_weight_attrs):
        if input_size_per_partition % mb.Q8_BLOCK:
            raise ValueError(f"{mb.MARK}: {self.prefix} K={input_size_per_partition} is not a multiple of {mb.Q8_BLOCK}")
        n = int(sum(output_partition_sizes))
        k = int(input_size_per_partition)
        w = Parameter(torch.empty(n, k // mb.Q8_BLOCK * mb.Q8_BYTES, dtype=torch.uint8), requires_grad=False)
        sizes = [int(s) for s in output_partition_sizes]
        offsets = [sum(sizes[:i]) for i in range(len(sizes))]
        shards = self.shards if len(self.shards) == len(sizes) else tuple(self.shards[:1]) * len(sizes)

        def weight_loader(param, loaded_weight: torch.Tensor, loaded_shard_id=None, *args, **kwargs):
            i = _shard_index(loaded_shard_id, len(sizes))
            rows = sizes[i] if loaded_shard_id is not None else n
            off = offsets[i] if loaded_shard_id is not None else 0
            if loaded_weight.shape[0] != rows or loaded_weight.shape[-1] != k:
                raise ValueError(f"{mb.MARK}: {self.prefix} shard {loaded_shard_id}: {tuple(loaded_weight.shape)} != ({rows}, {k})")
            q = _q8_rows_from(shards[i] if loaded_shard_id is not None else shards[0], loaded_weight, param.device)
            check_q8_weight(q, rows, k, f"{self.prefix} shard {loaded_shard_id}")
            param.data[off:off + rows].copy_(q)
            layer._formhp_mtp_q8_loaded = getattr(layer, "_formhp_mtp_q8_loaded", 0) + rows

        w.weight_loader = weight_loader
        layer.register_parameter("weight", w)
        layer._formhp_mtp_q8_k = k
        layer._formhp_mtp_q8_rows = n
        layer._formhp_mtp_q8_dtype = params_dtype

    def apply(self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = q8_0_matmul(x, layer.weight, layer._formhp_mtp_q8_k)
        return y if bias is None else y + bias

    def process_weights_after_loading(self, layer) -> None:
        loaded = int(getattr(layer, "_formhp_mtp_q8_loaded", 0))
        if loaded != layer._formhp_mtp_q8_rows:
            raise RuntimeError(f"{mb.MARK}: {self.prefix} Q8_0 rows loaded {loaded} of {layer._formhp_mtp_q8_rows}")
        check_q8_weight(layer.weight, layer._formhp_mtp_q8_rows, layer._formhp_mtp_q8_k, self.prefix)
        reserve_q8_dequant_workspace(layer._formhp_mtp_q8_rows, layer._formhp_mtp_q8_k,
                                     getattr(layer, "_formhp_mtp_q8_dtype", None) or torch.get_default_dtype(), layer.weight.device)


class FormhpQ8_0Linear(torch.nn.Module):
    """``nn.Linear(in, out, bias=False)`` stand-in for the MTP fusion's plain ``fc_embedding`` / ``fc_hidden`` under q2q8: the parameter keeps
    the name ``weight`` (the MTP loader addresses ``fc_embedding.weight``) and carries its own quantising loader."""

    def __init__(self, in_features: int, out_features: int, source_short: str):
        super().__init__()
        self.in_features, self.out_features = int(in_features), int(out_features)
        self.source_short = source_short
        self.dequant_dtype = torch.get_default_dtype()   # the model dtype while the model is built (set_default_torch_dtype)
        self.weight = Parameter(torch.empty(out_features, in_features // mb.Q8_BLOCK * mb.Q8_BYTES, dtype=torch.uint8),
                                requires_grad=False)
        self._loaded = False

        def weight_loader(param, loaded_weight: torch.Tensor, *args, **kwargs):
            if tuple(loaded_weight.shape) != (self.out_features, self.in_features):
                raise ValueError(f"{mb.MARK}: {source_short} {tuple(loaded_weight.shape)} != ({self.out_features}, {self.in_features})")
            q = _q8_rows_from(source_short, loaded_weight, param.device)
            check_q8_weight(q, self.out_features, self.in_features, source_short)
            param.data.copy_(q)
            check_q8_weight(param.data, self.out_features, self.in_features, source_short)
            reserve_q8_dequant_workspace(self.out_features, self.in_features, self.dequant_dtype, param.device)
            self._loaded = True

        self.weight.weight_loader = weight_loader

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return q8_0_matmul(x, self.weight, self.in_features)


# ------------------------------------------------------------------------------------------------------------------- Q2_0 experts
class FormhpMtpQ2_0MoEMethod(FusedMoEMethodBase):
    """The MTP routed experts as Basalt Q2_0, planar: ``w13_weight`` uint8 codes [E, 2I, H/4] + ``w13_scale`` fp16 [E, 2I, H/64]
    (gate rows 0..I-1, up rows I..2I-1, our checkpoint order), ``w2_weight`` [E, H, I/4] + ``w2_scale`` [E, H, I/64]. The loader quantises
    each incoming BF16 expert shard with the bit-exact port of Basalt's q2_0 on the parameter's device."""

    def __init__(self, prefix: str, experts_path: Optional[str] = None):
        self.prefix = prefix
        self.experts_path = experts_path
        self.moe_runner_config = None
        self.fused_experts = None
        self._basalt_lock = threading.Lock()   # the loader feeds shards from several threads

    def create_weights(self, layer, num_experts: int, hidden_size: int, intermediate_size_per_partition: int,
                       params_dtype: torch.dtype, **extra_weight_attrs):
        e, h, i = int(num_experts), int(hidden_size), int(intermediate_size_per_partition)
        if h % mb.Q2_BLOCK or i % mb.Q2_BLOCK:
            raise ValueError(f"{mb.MARK}: Q2_0 needs H and I multiples of 64, got H={h} I={i}")
        layer.register_parameter("w13_weight", Parameter(torch.empty(e, 2 * i, h // 4, dtype=torch.uint8), requires_grad=False))
        layer.register_parameter("w13_scale", Parameter(torch.empty(e, 2 * i, h // mb.Q2_BLOCK, dtype=torch.float16), requires_grad=False))
        layer.register_parameter("w2_weight", Parameter(torch.empty(e, h, i // 4, dtype=torch.uint8), requires_grad=False))
        layer.register_parameter("w2_scale", Parameter(torch.empty(e, h, i // mb.Q2_BLOCK, dtype=torch.float16), requires_grad=False))
        layer._formhp_mtp_q2_seen = torch.zeros(e, 3, dtype=torch.int8)
        inter = i

        def weight_loader(param, loaded_weight: torch.Tensor, weight_name: str = "", shard_id: str = "w2", expert_id: int = 0,
                          *args, **kwargs):
            if expert_id is None or expert_id < 0 or expert_id >= e:
                return
            if self.experts_path is not None:
                # Basalt's section fills every expert -- NOW, inside load_weights, at the first checkpoint expert shard that reaches the
                # layer (boot 230ci: filled only in process_weights_after_loading, the scales were still torch.empty when the loader's
                # unloaded-draft check ran, and they were never reported as loaded). The checkpoint shard itself is ignored.
                layer._formhp_mtp_q2_ignored = getattr(layer, "_formhp_mtp_q2_ignored", 0) + 1
                self.ensure_basalt_loaded(layer)
                return
            if loaded_weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                raise ValueError(f"{mb.MARK}: {self.prefix}: FLLIPER_FORMHP_MTP_EXPERTS=own needs the BF16 MTP experts, the checkpoint "
                                 f"ships {loaded_weight.dtype} -- use the Basalt section (FLLIPER_FORMHP_MTP_EXPERTS=basalt)")
            dev = param.device
            blocks = mb.quantize_q2_0(loaded_weight.to(dev))
            codes, d = mb.q2_0_split(blocks)
            if shard_id == "w2":
                layer.w2_weight.data[expert_id].copy_(codes)
                layer.w2_scale.data[expert_id].copy_(d)
                layer._formhp_mtp_q2_seen[expert_id, 2] = 1
            else:
                off = 0 if shard_id == "w1" else inter
                layer.w13_weight.data[expert_id, off:off + inter].copy_(codes)
                layer.w13_scale.data[expert_id, off:off + inter].copy_(d)
                layer._formhp_mtp_q2_seen[expert_id, 0 if shard_id == "w1" else 1] = 1

        for name in ("w13_weight", "w2_weight", "w13_scale", "w2_scale"):
            getattr(layer, name).weight_loader = weight_loader

    def create_moe_runner(self, layer, moe_runner_config):
        self.moe_runner_config = moe_runner_config

    def load_basalt_experts(self, layer) -> None:
        """Fill every expert from Basalt's ``mtp/experts`` section (blob -> our planar row order, ``basalt_expert_blob_split``)."""
        e = layer.w13_weight.shape[0]
        for x in range(e):
            gu, dn = mb.read_basalt_expert(self.experts_path, x)
            c, d = mb.q2_0_split(torch.from_numpy(gu.copy()))
            layer.w13_weight.data[x].copy_(c)
            layer.w13_scale.data[x].copy_(d)
            c, d = mb.q2_0_split(torch.from_numpy(dn.copy()))
            layer.w2_weight.data[x].copy_(c)
            layer.w2_scale.data[x].copy_(d)
        layer._formhp_mtp_q2_seen.fill_(1)

    def ensure_basalt_loaded(self, layer) -> None:
        """Fill the layer from Basalt's section exactly once (thread-safe: the shard loader calls the weight loader from several
        threads)."""
        if bool(getattr(layer, "_formhp_mtp_q2_from_file", False)):
            return
        with self._basalt_lock:
            if not bool(getattr(layer, "_formhp_mtp_q2_from_file", False)):
                self.load_basalt_experts(layer)
                layer._formhp_mtp_q2_from_file = True

    def load_time_filled_param_names(self, layer) -> Tuple[str, ...]:
        """The parameters no checkpoint tensor names but this method FILLED during load_weights: the Q2_0 scales (written together
        with the codes -- from the BF16 shard on ``own``, from Basalt's section on ``basalt``). Reported to the loader's unloaded-draft
        check (``weight_utils.load_time_derived_param_names``) ONLY when every expert's shards are really in (``_formhp_mtp_q2_seen``
        complete); otherwise nothing, and the check names them."""
        seen = getattr(layer, "_formhp_mtp_q2_seen", None)
        if seen is None or int(seen.sum()) != seen.numel():
            return ()
        names = ("w13_scale", "w2_scale")
        if bool(getattr(layer, "_formhp_mtp_q2_from_file", False)):
            names += ("w13_weight", "w2_weight")    # Basalt's codes too: also filled when no checkpoint expert name reached them
        return names

    def process_weights_after_loading(self, layer) -> None:
        if self.experts_path is not None:
            self.ensure_basalt_loaded(layer)
        seen = layer._formhp_mtp_q2_seen
        if int(seen.sum()) != seen.numel():
            missing = int(seen.numel() - int(seen.sum()))
            raise RuntimeError(f"{mb.MARK}: {self.prefix} Q2_0 expert shards missing: {missing} of {seen.numel()}")

    def apply(self, layer, dispatch_output):
        from flliper.srt.layers.moe.formhp_mtp_q2_moe import q2_0_moe
        from flliper.srt.layers.moe.token_dispatcher import StandardCombineInput

        act = getattr(self.moe_runner_config, "activation", "silu")
        if act != "silu":
            raise NotImplementedError(f"{mb.MARK}: Q2_0 MoE supports SiLU only, got {act}")
        topk_weights, topk_ids, _ = dispatch_output.topk_output
        out = q2_0_moe(dispatch_output.hidden_states, layer.w13_weight, layer.w13_scale, layer.w2_weight, layer.w2_scale,
                       topk_weights, topk_ids)
        scale = getattr(self.moe_runner_config, "routed_scaling_factor", None)
        if scale is not None and float(scale) != 1.0:
            out = out * float(scale)
        return StandardCombineInput(hidden_states=out)


# ------------------------------------------------------------------------------------------------------------------- NVFP4 (fallback)
def make_nvfp4_marlin_moe_method(prefix: str):
    """The ModelOpt NVFP4 MoE method on the Marlin backend (W4A16, the main experts' path) whose weights are converted at load
    (``nvfp4_online`` loader: gate/up pairs share one tensor-global scale) by ``formhp_mtp_basalt.quantize_nvfp4``."""
    from flliper.srt.layers.moe.utils import MoeRunnerBackend
    from flliper.srt.layers.quantization.modelopt_quant import ModelOptNvFp4FusedMoEMethod
    from flliper.srt.layers.quantization.nvfp4_online import ModelOptNvFp4OnlineFusedMoEMethod, NvFp4OnlineConfig

    class FormhpMtpNvFp4OnlineConfig(NvFp4OnlineConfig):
        #: lets ModelOptNvFp4FusedMoEMethod.create_weights take the online loader on the Marlin backend (formhp-mtpfmt-1104)
        online_marlin = True

    class FormhpMtpNvFp4MarlinMoEMethod(ModelOptNvFp4OnlineFusedMoEMethod):
        def __init__(self, quant_config, layer_prefix: str):  # noqa: D401 -- the trtllm-only check of the parent is the one change
            self.quant_config = quant_config
            self._moe_runner_backend = MoeRunnerBackend.MARLIN
            self.use_marlin_fallback = True
            self.enable_flashinfer_trtllm_moe = False
            self._cache_permute_indices = {}
            self.layer_prefix = layer_prefix
            self.layer_log_name = layer_prefix

        @staticmethod
        def _quantize_weight_nvfp4(weight: torch.Tensor, weight_scale_2: Optional[torch.Tensor] = None):
            gs = None if weight_scale_2 is None else float(weight_scale_2.reshape(-1)[0].item())
            return mb.quantize_nvfp4(weight, gs)

        def create_weights(self, layer, *args, **kwargs):
            ModelOptNvFp4FusedMoEMethod.create_weights(self, layer, *args, **kwargs)
            # W4A16: the activation scales are never read by the Marlin path; defined values instead of torch.empty
            for name in ("w13_input_scale", "w2_input_scale"):
                p = getattr(layer, name, None)
                if p is not None:
                    p.data.fill_(1.0)

    return FormhpMtpNvFp4MarlinMoEMethod(FormhpMtpNvFp4OnlineConfig(), prefix)


# ------------------------------------------------------------------------------------------------------------------- census
def mtp_census(model) -> dict:
    """Bytes the MTP draft holds per group (experts / projections / rest), from its parameters (MiB)."""
    experts = projections = rest = 0
    for name, p in model.named_parameters():
        nb = p.numel() * p.element_size()
        if ".experts." in name or name.endswith(("w13_weight", "w2_weight", "w13_scale", "w2_scale")):
            experts += nb
        elif p.dtype == torch.uint8:
            projections += nb
        elif "lm_head" in name or "embed_tokens" in name:
            continue
        else:
            rest += nb
    mib = 1024.0 * 1024.0
    return {"experts_mib": experts / mib, "projections_mib": projections / mib, "rest_mib": rest / mib,
            "total_mib": (experts + projections + rest) / mib}
