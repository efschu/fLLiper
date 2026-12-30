"""Inference-only Qwen4-Exp (text + VL) on the Qwen3.5 backbone."""

import logging
import os
import re
import math
import contextlib
import functools
from contextlib import nullcontext
from typing import Any, Iterable, Optional, Sequence, Set, Tuple

import msgspec
import sympy
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

from flliper.srt import formhp_answer_guard as _answers
from flliper.srt import formhp_pfgraph as _pfgraph
from flliper.srt import formhp_qsacard as _qsacard
from flliper.srt import formhp_l2pf as _l2pf
from flliper.srt import projection as _projection
from flliper.srt.formhp_denseclock import dense_mark
from flliper.srt.formhp_graphclock import tail_mark
from flliper.srt.layers import dense_prompt
from flliper.srt.layers.attention.qsa import beside as _branch_beside
from flliper.srt.layers.elementwise import fused_sigmoid_mul
from flliper.srt.layers.rotary_embedding import window_rows
from flliper.srt.layers.fwd_timeline import (
    begin_if_timed,
    fwd_abort,
    fwd_end,
    fwd_mark,
    fwd_timing_on,
)
from flliper.srt.configs.qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig
from flliper.srt.distributed import get_tp_group, tensor_model_parallel_all_reduce
from flliper.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from flliper.srt.environ import envs
from flliper.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from flliper.srt.eplb.expert_location import ModelConfigForExpertLocation
from flliper.srt.layers.communicator import get_attn_tp_context
from flliper.srt.layers.dp_attention import (
    attn_tp_all_gather,
    attn_tp_all_reduce,
    dp_gather_replicate,
    dp_scatter,
    get_attention_dp_size,
    get_dp_global_num_tokens,
    get_global_dp_buffer,
    get_local_dp_buffer,
    is_allocation_symmetric,
    is_dp_attention_enabled,
)
from flliper.srt.layers.hyperconnection import (
    GatedResidual,
    HyperConnectionConfig,
)
from flliper.srt.layers.linear import ReplicatedLinear
from flliper.srt.layers.logits_processor import LogitsProcessorOutput
from flliper.srt.layers.moe import get_moe_a2a_backend, should_use_dp_reduce_scatterv
from flliper.srt.layers.moe.formhp_phase import host_prefill_phase_scope
from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from flliper.srt.layers.quantization.base_config import QuantizationConfig
from flliper.srt.layers.nan_guard import check as _nan_check
from flliper.srt.layers.nan_guard import nan_guard_on as _nan_guard_on
from flliper.srt.layers.ple_wait_span import ple_wait_scope, wait_for_ple_prefetch


def _layerfp_rows() -> frozenset:
    """``FLLIPER_FORMHP_PF2B_LAYER_FP_ROWS=41,63`` -- the row counts of the probe passes (a small pass of ONE request runs in a captured prefill graph,
    not in this loop: Z1B72 said no line for the 11-row probe; two or three probes sent at once make an eager pass of their summed rows)."""
    out = set()
    for tok in str(os.environ.get("FLLIPER_FORMHP_PF2B_LAYER_FP_ROWS", "") or "").replace(";", ",").split(","):
        try:
            if int(tok) > 0:
                out.add(int(tok))
        except ValueError:
            pass
    return frozenset(out)


#: formhp-pf2b-layerfp-1122 (50): rows of the probe pass whose per-layer fingerprint is logged (0 = off; read once at import)
_LAYERFP_ROWS = _layerfp_rows()
_LAYERFP_N = [0]


def _layerfp_note(acc: list, i: int, hidden_states, residual) -> None:
    """One layer's fingerprint: abs-mean of the whole stream / of its LAST row (the row the first output token comes from) / of the residual (``p`` = a
    deferred MLP combine is pending: it shows in the next layer's figure, ``-`` = none). Syncs the card -- a probe of a few rows only."""
    try:
        h = hidden_states.detach().float()
        r = residual
        rs = "-" if r is None else (f"{float(r.detach().float().abs().mean()):.5g}" if torch.is_tensor(r) else "p")
        acc.append(f"{i}:{float(h.abs().mean()):.5g}/{float(h[-1].abs().mean()):.5g}/{rs}")
    except Exception as exc:  # noqa: BLE001 -- an instrument
        acc.append(f"{i}:?{type(exc).__name__}")


def _layerfp_watch() -> frozenset:
    out = set()
    for tok in str(os.environ.get("FLLIPER_FORMHP_PF2B_LAYER_FP_WATCH", "27,30,31,35") or "").replace(";", ",").split(","):
        try:
            out.add(int(tok))
        except ValueError:
            pass
    return frozenset(out)


_LAYERFP_WATCH = _layerfp_watch()
_LAYERFP_STEPS = ("_prepare_qwen4_exp_attn", "linear_attn", "self_attention", "_prepare_qwen4_exp_mlp", "_run_qwen4_exp_mlp", "_postprocess_qwen4_exp_layer")


#: (50d) name parts of the tensors whose CONTENT is read: the attention side of a layer (fully mapped dense tensors). Everything else -- the MoE block
#: above all: its expert arenas are mapped only in part -- is named by address and shape alone. Z1B74 (0bf6302e8d): (50c) read a strided sample
#: of EVERY tensor of the watched layers at the first probe pass -> "Xid 13 ... MMU Fault" on the 5090, "Fatal Python error: Aborted".
_LAYERFP_READ = ("attn", "attention", "norm", "rope", "cos_sin", "hyper", "indexer", "q_proj", "k_proj", "v_proj", "o_proj", "qkv", "gate", "conv", "linear_attn")
_LAYERFP_SKIP = ("mlp", "moe", "expert", "arena", "ple")


def _layerfp_sig(t, name: str = "", read: bool = False) -> str:
    """address (low 9 hex digits) : shape [/ abs-sum over a strided sample of at most 65536 elements, for a tensor of the attention side up to 256 MiB] --
    a tensor that moved or changed shows in one of them."""
    try:
        sig = f"{int(t.data_ptr()) & 0xFFFFFFFFF:x}:{'x'.join(str(int(d)) for d in t.shape)}"
        low = str(name).lower()
        nbytes = int(t.numel()) * int(t.element_size())
        if (read and int(t.numel()) > 0 and nbytes <= (256 << 20) and any(k in low for k in _LAYERFP_READ)
                and not any(k in low for k in _LAYERFP_SKIP)):
            f = t.detach().reshape(-1)
            f = f[:: max(1, int(f.numel()) // 65536)]
            sig += f"/{float(f.float().abs().sum()):.6g}"
        return sig
    except Exception as exc:  # noqa: BLE001
        return f"?{type(exc).__name__}"


def _layerfp_first(r):
    while isinstance(r, (tuple, list)) and r:
        r = r[0]
    return r if torch.is_tensor(r) else None


def _layerfp_watch_begin(i: int, layer, forward_batch):
    """(50c) a watched layer of a probe pass: every tensor the layer's modules hold (parameters, buffers) and the layer's K/V / QSA pool buffers as
    address/sum signatures, and the abs-mean of every step's result (the methods are shadowed on the instance for this one call). -> (words, undo)."""
    words, steps, undo = [], [], []
    try:
        for name, t in list(layer.named_parameters()) + list(layer.named_buffers()):
            words.append(f"{name}={_layerfp_sig(t, name, read=True)}")
        kvp = getattr(forward_batch, "token_to_kv_pool", None)
        m = getattr(kvp, "full_attention_layer_id_mapping", None) or {}
        j = m.get(int(i))
        for attr in ("qsa_compressed_k_buffer_pool", "qsa_key_state_buffer_pool"):
            pool = getattr(kvp, attr, None)
            if pool and j is not None:
                words.append(f"POOL.{attr}[{j}]={_layerfp_sig(pool[j])}")     # address and shape only: a pool is mapped in part
        rp = getattr(kvp, "qsa_rope_position_buffer", None)
        if rp is not None and j is not None:
            words.append(f"POOL.qsa_rope_position_buffer={_layerfp_sig(rp)}")
        for name in _LAYERFP_STEPS:
            cur = getattr(layer, name, None)
            if cur is None or isinstance(cur, torch.nn.Module) or not callable(cur):
                continue

            def call(*a, _fn=cur, _name=name, **k):
                r = _fn(*a, **k)
                t = _layerfp_first(r)
                steps.append(f"{_name.replace('_qwen4_exp', '').strip('_')}:" + ("-" if t is None else f"{float(t.detach().float().abs().mean()):.5g}"))
                return r

            object.__setattr__(layer, name, call)
            undo.append(lambda _l=layer, _n=name: _l.__dict__.pop(_n, None))
    except Exception as exc:  # noqa: BLE001 -- an instrument
        words.append(f"?census {type(exc).__name__}: {str(exc)[:80]}")
    try:
        _layerfp_moe_split(steps, undo)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        steps.append(f"?moe-split {type(exc).__name__}: {str(exc)[:60]}")
    return words, steps, undo


def _layerfp_moe_split(steps: list, undo: list) -> None:
    """(50e) Z1B75 (d5e0a459ed): with equal inputs the MoE step of the layers an episode gave away answers smaller afterwards --
    layer 30 run_mlp 0.019758 -> 0.006991 (-65 %), 31 -36 %, 35 -34 %; layer 27 -0.18 %. For the watched layer's call: the shared expert's share
    (``shared:``), how the routed lanes fall on the tiers by the host's own table (``tiers:code=lanes,...``) and the window's result (``moe:``) --
    the host runtime's ``shared_fn`` / ``moe_forward`` and the graph runtime's ``moe_forward`` are shadowed for this one layer call."""
    from flliper.srt import formhp_worker_forward as _wf

    rt = _wf.get_formhp_host_runtime()

    def absmean(r):
        t = _layerfp_first(r)
        return "-" if t is None else f"{float(t.detach().float().abs().mean()):.5g}"

    sf = rt.shared_fn

    def shared(*a, **k):
        r = sf(*a, **k)
        steps.append(f"shared:{absmean(r)}")
        return r

    rt.shared_fn = shared
    undo.append(lambda: setattr(rt, "shared_fn", sf))

    def wrap(owner, tag):
        mf = owner.moe_forward

        def moe(layer, hidden_states, ids, w, *a, **k):
            try:
                tier_of = rt.tier_map.host_tables()[0]
                row = tier_of[int(layer)]
                row = row.cpu() if hasattr(row, "cpu") else torch.as_tensor(row)
                idc = ids.detach().reshape(-1).cpu().long()
                codes = row.long()[idc.clamp(min=0)]
                codes = codes[idc >= 0]
                hist = torch.bincount(codes - int(codes.min())) if int(codes.numel()) else codes
                base = int(codes.min()) if int(codes.numel()) else 0
                steps.append("tiers:" + ",".join(f"{base + i}={int(n)}" for i, n in enumerate(hist.tolist()) if int(n)))
                wsum = w.detach().float().reshape(-1).cpu()
                steps.append(f"wsum:{float(wsum.abs().sum()):.5g}")
            except Exception as exc:  # noqa: BLE001
                steps.append(f"tiers:?{type(exc).__name__}")
            r = mf(layer, hidden_states, ids, w, *a, **k)
            steps.append(f"{tag}:{absmean(r)}")
            return r

        owner.moe_forward = moe
        undo.append(lambda: owner.__dict__.pop("moe_forward", None))

    wrap(rt, "moe")
    g = getattr(rt, "graph", None)
    if g is not None and hasattr(g, "moe_forward"):
        wrap(g, "moe_graph")


def _layerfp_watch_end(i: int, rows: int, words: list, steps: list, undo: list) -> None:
    for u in reversed(undo):
        try:
            u()
        except Exception:  # noqa: BLE001
            pass
    logging.getLogger(__name__).info("FORMHP-PF2B-LAYERFP-W n=%d rows=%d layer=%d steps %s | tensors %s", _LAYERFP_N[0] + 1, int(rows), int(i),
                                     " ".join(steps) or "-", " ".join(words) or "-")


def _layerfp_say(acc: list, rows: int) -> None:
    _LAYERFP_N[0] += 1
    logging.getLogger(__name__).info(
        "FORMHP-PF2B-LAYERFP n=%d rows=%d layer:absmean(stream)/absmean(last row)/residual %s (formhp-pf2b-layerfp-1122: the same probe before and after "
        "a PF2b episode -- the first layer whose figures differ is where the server's values part; FLLIPER_FORMHP_PF2B_LAYER_FP_ROWS)",
        _LAYERFP_N[0], int(rows), " ".join(acc))


def _nan_discriminate(layer, mlp_in, mlp_out, forward_batch) -> None:
    """Task #49 (19.09.): when a layer's MoE output stops being finite, say
    WHICH of three things happened, on the spot: (1) the MoE input was already
    non-finite (the fault is upstream: attention / residual / norm); (2) the
    same input recomputed through the same MoE is finite again (TRANSIENT: a
    fetch/compute race or a slot read in flight); (3) it is non-finite again
    (PERSISTENT: corrupted device slot bytes or a deterministic kernel fault)
    -- then the offload cache's float buffers (scales) are scanned for
    non-finite slots. The recompute runs the same collectives on every rank,
    and every rank sees the same post-all-reduce NaN, so the group stays in
    lockstep. fn8g run 2 (19.09.): layer 0, TP0's partial NaN in 1648 rows,
    finite again on layer 1 -- this instrument names why."""
    try:
        import logging

        import torch

        log = logging.getLogger(__name__)
        lid = getattr(layer, "layer_id", "?")
        if mlp_in is None:
            return
        in_bad = ~torch.isfinite(mlp_in)
        in_rows_t = torch.nonzero(in_bad.reshape(mlp_in.shape[0], -1).any(dim=1)).reshape(-1)
        out_bad = ~torch.isfinite(mlp_out)
        out_rows_t = torch.nonzero(out_bad.reshape(mlp_out.shape[0], -1).any(dim=1)).reshape(-1)
        if in_rows_t.numel():
            log.error(
                "[nan-guard] DISCRIMINATE layer %s: MoE INPUT already non-finite in %d rows "
                "(first %s) -> upstream of the experts",
                lid, int(in_rows_t.numel()), in_rows_t[:8].tolist(),
            )
            return

        # Task #49 (20.09.): the second discriminator. 'TRANSIENT' is where the
        # three-way verdict below stops; this group says WHICH of the five
        # candidate classes produced it. Everything that has to be read BEFORE
        # the recompute (the recompute re-resolves and RE-FETCHES the slot) is
        # collected here; the group is emitted as one record afterwards, so the
        # before/after fingerprints sit side by side instead of in two lines a
        # boot log would separate. First hit of the process only.
        disc2 = None
        try:
            from flliper.srt.layers.moe import nan_disc2

            if nan_disc2.disc2_on() and nan_disc2.arm_once():
                experts_mod, cache = nan_disc2.find_cache(layer)
                if cache is not None:
                    n_rows = int(mlp_out.shape[0])
                    bad_set = set(out_rows_t.tolist())
                    good = [r for r in range(n_rows) if r not in bad_set][:512]
                    snap = nan_disc2.snapshot(
                        experts_mod, cache, out_rows_t.tolist(), good
                    )
                    if snap is not None:
                        disc2 = (experts_mod, cache, snap)
                else:
                    log.error(
                        "[nan-disc2] layer %s: no expert-offload cache on the MoE block "
                        "-- nothing to fingerprint", lid,
                    )
        except Exception as exc:  # noqa: BLE001
            log.error("[nan-disc2] pre-recompute collection failed: %r", exc)

        if formhp_active() and not getattr(layer, "is_nextn", False):
            # formhp-req1 (Form B): the MoE output came from the exchange window (host tier + two peers + CPU tier).
            # A recompute through ``layer.mlp`` would run the block's OWN experts module -- the host tier's slots only,
            # indexed with router ids 0..E-1 (out of range on the card: a device fault instead of a diagnosis) -- and a
            # second window cannot be issued either (the peers' cursor walks each layer once per round). Name the
            # bad rows and stop; FORMHP-ROUND / the tier instruments say which tier.
            log.error(
                "[nan-guard] DISCRIMINATE layer %s: input finite, output %d bad rows (first %s); Form B window: "
                "no recompute (host-tier module + exchange cursor), check the tier partials",
                lid, int(out_rows_t.numel()), out_rows_t[:8].tolist(),
            )
            return
        again = layer.mlp(mlp_in.clone(), forward_batch)
        again_bad = ~torch.isfinite(again)
        again_rows_t = torch.nonzero(again_bad.reshape(again.shape[0], -1).any(dim=1)).reshape(-1)
        if again_rows_t.numel() == 0:
            verdict = "TRANSIENT (recompute finite)"
        elif again_rows_t.numel() == out_rows_t.numel() and bool((again_rows_t == out_rows_t).all().item()):
            verdict = "PERSISTENT same rows"
        else:
            verdict = "PERSISTENT different rows"
        log.error(
            "[nan-guard] DISCRIMINATE layer %s: input finite, output %d bad rows (first %s); "
            "recompute on the same input: %d bad rows (first %s) -> %s",
            lid, int(out_rows_t.numel()), out_rows_t[:8].tolist(),
            int(again_rows_t.numel()), again_rows_t[:8].tolist(), verdict,
        )
        if disc2 is not None:
            try:
                from flliper.srt.layers.moe import nan_disc2

                experts_mod, cache, snap = disc2
                snap = nan_disc2.finish(
                    experts_mod, cache, snap, int(again_rows_t.numel())
                )
                log.error("%s", nan_disc2.render(lid, snap))
            except Exception as exc:  # noqa: BLE001
                log.error("[nan-disc2] post-recompute report failed: %r", exc)
        seen = 0
        for obj in vars(getattr(layer.mlp, "experts", layer.mlp)).values():
            resident = getattr(obj, "_resident", None)
            if not isinstance(resident, dict):
                continue
            seen += 1
            for attr, buf in resident.items():
                if not torch.is_tensor(buf) or not buf.is_floating_point():
                    continue
                flat = buf.reshape(buf.shape[0], -1)
                bad_slots = torch.nonzero(~torch.isfinite(flat).all(dim=1)).reshape(-1)
                log.error(
                    "[nan-guard] DISCRIMINATE layer %s: device buffer %s (%d slots) -> %d non-finite slot(s) %s",
                    lid, attr, int(buf.shape[0]), int(bad_slots.numel()), bad_slots[:16].tolist(),
                )
        if not seen:
            log.error("[nan-guard] DISCRIMINATE layer %s: no offload cache on the MoE block", lid)
    except Exception as exc:  # noqa: BLE001
        import logging

        logging.getLogger(__name__).error("[nan-guard] DISCRIMINATE failed: %r", exc)
from flliper.srt.layers.utils import PPMissingLayer
from flliper.srt.layers.quantization.compressed_tensors.ct_embedding import (
    vocab_named_in_targets,
)
from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import (
    dequantize_pack_quantized_weight,
)
from flliper.srt.layers.quantization.modelopt_quant import (
    ModelOptMixedPrecisionConfig,
)
from flliper.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from flliper.srt.layers.utils import get_layer_id
from flliper.srt.formhp_heads import vocab_is_unsharded
from flliper.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from flliper.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    ForwardMode,
    PPProxyTensors,
)
from flliper.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
    get_attn_backend,
    get_req_to_token_pool,
)
from flliper.srt.model_executor.runner import get_is_capture_mode
from flliper.srt.model_loader.weight_utils import default_weight_loader
from flliper.srt.models.qwen3_5 import (
    Qwen3_5AttentionDecoderLayer,
    Qwen3_5ForCausalLM,
    Qwen3_5GatedDeltaNet,
    Qwen3_5LinearDecoderLayer,
)
from flliper.srt.models.mtp_vocab_share import MtpEmbedDeferred
from flliper.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from flliper.srt.models.qwen4_exp_ple_table import (
    allocate_ple_host_table,
    make_ple_file_prefetcher,
    make_ple_checkpoint_prefetcher,
    make_ple_checkpoint_pread_gather,
    make_ple_file_rss_trimmer,
)
from flliper.srt.models.qwen4_exp_ple_prefetch import (
    PleHashParams,
    make_ple_prefetch_gather,
    ple_next_chunk_hasher,
)
from flliper.srt.models import qwen4_exp_ple_decode_pread as _ple_decode_pread
from flliper.srt.models.qwen4_exp_ple_decode_pread import make_ple_decode_stager
from flliper.srt.models.qwen4_exp_ple_exl3 import PLE_EXL3_MARKER_LEAF, Exl3MappedPleTable
from flliper.srt.models.qwen4_exp_ple_exl3 import table_path as exl3_ple_table_path
from flliper.srt.models.qwen4_exp_ple_gguf import (
    PLE_TABLE_MARKER_LEAF,
    GgufMappedPleTable,
    decode_ple_table_marker,
    map_ple_table_from_gguf,
)
from flliper.srt.models.qwen4_exp_ple_fp8 import ple_fp8_bytes_to_bf16, ple_fp8_decode_arg
from flliper.srt.pdflip import ple_state as _ple_handoff
from flliper.srt.runtime_context import get_parallel
from flliper.srt.utils import add_prefix, logger

# Decode/verify-sized batches only: at prefill sizes both chains are compute
# bound and serializing them on one stream is faster than contending.
_QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD = 1024


def _qsa_indexer_overlap_on() -> bool:
    """formhp-exl3-1121: ``FLLIPER_QSA_INDEXER_OVERLAP=0`` = the QSA indexer AFTER q / k / v on the round's own stream instead of beside
    them on the side stream (default 1: as before). A measurement arm for the EXL3 boot: every ExLlamaV3 gemm launch takes all SMs there
    (two launches that do not exclude each other meet in the kernels' one lock buffer -- three boots dead, layers/quantization/exl3
    ``part_force_sms``), so the two chains cannot overlap, they only contend: FORMHP-DENSECLOCK-FINE qkv + indexer_join 158 us an attention
    layer in boot X3A19, 208 us in X3A23 -- the same launches in another order."""
    return str(os.environ.get("FLLIPER_QSA_INDEXER_OVERLAP", "1")).strip().lower() not in ("0", "false", "off", "no")


def _ple_table_is_fp8(
    config: Qwen4ExpTextConfig,
    quant_config: Optional[QuantizationConfig],
    prefix: str,
) -> bool:
    """fp8 PLE shards: declared by config, an fp8 checkpoint, or a ModelOpt
    MIXED_PRECISION entry for the ngram table (nvidia/*-Flash-Next-NVFP4)."""
    if config.ple_embedding_dtype == "float8_e4m3fn":
        return True
    if quant_config is None:
        return False
    if quant_config.get_name() == "fp8":
        return True
    if isinstance(quant_config, ModelOptMixedPrecisionConfig):
        return quant_config.resolve_quant_algo(prefix) == "FP8"
    return False


def _get_ple_forward_mode(forward_batch: ForwardBatch) -> ForwardMode:
    if forward_batch._original_forward_mode is not None:
        return forward_batch._original_forward_mode
    return forward_batch.forward_mode


def _get_processed_token_count(
    forward_batch: ForwardBatch, physical_tokens: int
) -> int:
    # Upstream keeps a DP-global non-padded count on the batch; this line
    # carries the per-rank one (attention DP is 1 here), and neither is set
    # on a forward without padding (fn1p, 2026-09-16: the first forward
    # after 'ready' died on the missing attribute). The chain falls through
    # to the extend lengths and finally to the physical count.
    processed_tokens = getattr(forward_batch, "global_num_token_non_padded_cpu", None)
    if processed_tokens is None:
        processed_tokens = getattr(forward_batch, "num_token_non_padded_cpu", None)
    if processed_tokens is None and forward_batch.extend_seq_lens_cpu is not None:
        processed_tokens = sum(forward_batch.extend_seq_lens_cpu)
    if processed_tokens is None:
        return physical_tokens
    processed_tokens = int(processed_tokens)
    if not 0 <= processed_tokens <= physical_tokens:
        raise RuntimeError(
            f"invalid PLE token counts: {processed_tokens=}, {physical_tokens=}"
        )
    return processed_tokens


def images_tokenized() -> bool:
    """H125: does this group TOKENIZE images (pad ids in ``input_ids``, mrope
    positions and delta from the processor)?

    ``--pdflip-vision off`` passes ``--no-enable-multimodal`` (the explicit
    ``False`` of the tri-state) and nothing is tokenized -- every NF boot
    before H125. ``transient`` passes only ``language_model_only``: no tower,
    but the tokenizer builds mm_items. No server args (desk, unit tests)
    counts as not tokenized, so the model stays what it was."""
    try:
        from flliper.srt.runtime_context import get_server_args

        return getattr(get_server_args(), "enable_multimodal", None) is not False
    except Exception:  # noqa: BLE001 -- no server args: the pre-H125 model
        return False


def ple_ids_for_images(input_ids: torch.Tensor, image_token_id: int) -> torch.Tensor:
    """H125: the ids the PLE n-gram tables see at image positions.

    The scheduler's ``input_ids`` carry each image's hash-based ``pad_value``
    (``MM_PAD_SHIFT_VALUE`` + hash mod 2**30, so always >= 1,000,000 > the
    vocab) at its positions -- the radix key, not a token. The embed routine
    later clamps them IN PLACE to ``vocab_size - 1`` on the first PP stage
    only (``mm_utils.embed_mm_inputs``), so without this the PLE n-grams at
    and around an image hashed a random id on PP1/PP2 and ``vocab_size - 1``
    on PP0. The model's training input has ``image_token_id`` there (the
    processor's placeholder), so that is what PLE sees; text positions are
    untouched. Pure and allocation-only: no host sync."""
    from flliper.srt.managers.schedule_batch import MM_PAD_SHIFT_VALUE

    return torch.where(
        input_ids >= MM_PAD_SHIFT_VALUE, input_ids.new_tensor(int(image_token_id)), input_ids
    )


class Qwen4ExpDeepstackRefused(RuntimeError):
    """H125d: Qwen4-Exp merges image rows into the INPUT embeddings only.

    ``Qwen4ExpVLModel.forward`` takes ``input_deepstack_embeds`` for the
    signature and drops it: a checkpoint with a non-empty
    ``deepstack_visual_indexes`` would lose its per-layer visual residuals
    without a word. The NF checkpoint (Minachist) has ``[]``; any other one is
    refused at construction, and a deepstack tensor that still reaches the
    forward is refused there."""


DEEPSTACK_REFUSED = "H125d QWEN4EXP DEEPSTACK REFUSED"


def refuse_deepstack_config(config) -> None:
    vision = getattr(config, "vision_config", None)
    indexes = list(getattr(vision, "deepstack_visual_indexes", None) or [])
    if indexes:
        raise Qwen4ExpDeepstackRefused(
            f"{DEEPSTACK_REFUSED}: vision_config.deepstack_visual_indexes={indexes}; "
            "Qwen4-Exp adds no per-layer visual residuals, the image would be "
            "merged incompletely"
        )


def mrope_for_batch(forward_batch) -> bool:
    """H125d: under ``FLLIPER_PDFLIP_ENABLE_MROPE_IMAGE_EXTENT_ONLY``, does this
    batch need the 3D mrope path? Only an extend (not decode, not idle) that
    carries image inputs. Everything else reads row 0 of the mrope positions:
    for text positions all three sections are equal (``pos + delta``), so the
    1D rotary over row 0 is the same rotation."""
    mode = forward_batch.forward_mode
    if mode.is_decode_or_idle() or mode.is_target_verify():
        return False
    return bool(forward_batch.contains_image_inputs())


class _PLEBatch(msgspec.Struct, frozen=True):
    mode: ForwardMode
    use_decode_fast_path: bool
    physical_tokens: int
    processed_tokens: int
    lengths: torch.Tensor
    row_width: int
    req_indices: torch.Tensor
    token_offsets: torch.Tensor
    valid_tokens: torch.Tensor
    state_indices: torch.Tensor
    ngram_context: Optional[torch.Tensor]
    ngram_eos_token_id: Optional[int]


def _prepare_ple_batch(
    input_ids: torch.Tensor,
    forward_batch: ForwardBatch,
    *,
    ngram_size: Optional[int],
    ngram_eos_token_id: Optional[int],
) -> Optional[_PLEBatch]:
    """Prepare the token layout and the shared N-gram history once per forward."""

    if forward_batch.tbo_parent_token_range is not None:
        raise NotImplementedError("Qwen4 PLE is not compatible with two-batch overlap")
    spec_algorithm = forward_batch.spec_algorithm
    if spec_algorithm is not None and spec_algorithm.is_ngram():
        raise NotImplementedError("Qwen4 PLE does not support NGRAM speculation")
    if (
        forward_batch.spec_info is not None
        and getattr(forward_batch.spec_info, "topk", 1) != 1
    ):
        raise NotImplementedError("Qwen4 PLE speculative decoding supports only topk=1")

    mode = _get_ple_forward_mode(forward_batch)
    get_req_to_token_pool().ple_window_cache = None
    if mode.is_idle():
        return None
    use_decode_fast_path = (
        envs.FLLIPER_ENABLE_QWEN4_PLE_FUSION.get() and mode.is_decode()
    )

    if input_ids.dim() > 1:
        input_ids = input_ids.reshape(-1)
    physical_tokens = input_ids.shape[0]
    processed_tokens = _get_processed_token_count(forward_batch, physical_tokens)
    tokens = input_ids[:processed_tokens]
    positions = torch.arange(processed_tokens, device=tokens.device, dtype=torch.long)

    if mode.is_target_verify():
        assert forward_batch.spec_info is not None
        row_width = int(forward_batch.spec_info.draft_token_num)
        if row_width <= 0 or processed_tokens % row_width != 0:
            raise RuntimeError(
                "target verify rows must contain complete draft strides: "
                f"{processed_tokens=} {row_width=}"
            )
        sequence_count = processed_tokens // row_width
        # Eager verify rows can be shorter than the row stride;
        # ignore the synthetic one-token lengths from DP attention's verify-as-EXTEND.
        lengths = (
            forward_batch.extend_seq_lens[:sequence_count].long()
            if forward_batch.forward_mode.is_target_verify()
            and forward_batch.extend_seq_lens is not None
            else torch.full(
                (sequence_count,),
                row_width,
                dtype=torch.long,
                device=tokens.device,
            )
        )
        if lengths.shape[0] != sequence_count:
            raise RuntimeError(
                "target verify length metadata does not match its fixed rows: "
                f"{lengths.shape[0]=} {sequence_count=}"
            )
        req_indices = torch.div(positions, row_width, rounding_mode="floor")
        token_offsets = positions - req_indices * row_width
    elif mode.is_decode():
        lengths = torch.ones(processed_tokens, dtype=torch.long, device=tokens.device)
        row_width = 1
        req_indices = positions
        token_offsets = torch.zeros_like(positions)
    else:
        if forward_batch.extend_seq_lens is None:
            raise RuntimeError(f"PLE requires sequence lengths in {mode!r}")
        lengths = forward_batch.extend_seq_lens.long()
        extend_seq_lens_cpu = forward_batch.extend_seq_lens_cpu
        row_width = (
            max(extend_seq_lens_cpu, default=0)
            if extend_seq_lens_cpu is not None
            else processed_tokens
        )
        query_start_loc = torch.cat(
            [lengths.new_zeros(1), torch.cumsum(lengths, dim=0)]
        )
        sequence_count = lengths.shape[0]
        req_indices = torch.searchsorted(query_start_loc, positions, right=True) - 1
        if processed_tokens:
            req_indices = req_indices.clamp(min=0, max=sequence_count - 1)
        token_offsets = positions - query_start_loc.index_select(0, req_indices)

    sequence_count = lengths.shape[0]
    if use_decode_fast_path:
        # One token per decode row: every offset is valid, no index-select needed.
        valid_tokens = torch.ones(
            processed_tokens, dtype=torch.bool, device=tokens.device
        )
    else:
        valid_tokens = token_offsets < lengths.index_select(0, req_indices)

    state_indices = (
        get_req_to_token_pool()
        .get_mamba_indices(forward_batch.req_pool_indices[:sequence_count])
        .long()
    )

    # CUDA graph padding uses request slot 0, which may belong to a real request.
    # Map padded sequences to the state pools' reserved dummy slot instead.
    out_cache_loc = forward_batch.out_cache_loc
    if use_decode_fast_path:
        if out_cache_loc is not None:
            state_indices = torch.where(
                out_cache_loc[:sequence_count].ne(0),
                state_indices,
                torch.zeros_like(state_indices),
            )
    else:
        valid = lengths.ne(0)
        if out_cache_loc is not None and mode.is_decode():
            valid = valid & out_cache_loc[:sequence_count].ne(0)
        elif out_cache_loc is not None and mode.is_target_verify():
            valid = valid & out_cache_loc[:processed_tokens].reshape(
                sequence_count, row_width
            ).ne(0).any(dim=1)
        state_indices = torch.where(
            valid, state_indices, torch.zeros_like(state_indices)
        )

    ngram_context = None
    if ngram_size is not None:
        assert ngram_eos_token_id is not None
        if use_decode_fast_path:
            # One token per decode row:
            # this view is the padded tensor the general path would materialize.
            padded = tokens.unsqueeze(1)
        else:
            padded = tokens.new_full((sequence_count, row_width), ngram_eos_token_id)
            if processed_tokens:
                padded[req_indices, token_offsets] = torch.where(
                    valid_tokens,
                    tokens,
                    tokens.new_full((), ngram_eos_token_id),
                )
        if (
            _ple_handoff.enabled()
            and mode.is_extend()
            and not mode.is_target_verify()
            and not get_is_capture_mode()
        ):
            # fnFL2 H63c: a resumed slot's PLE side states come from the hand-off
            # (arena side rows on the load stream, E1 rows queued per rid) --
            # join the load and write the queued rows BEFORE the history is read
            _ple_handoff.before_ple_read(get_req_to_token_pool(), forward_batch)
        history = get_req_to_token_pool().get_ngram_context(state_indices)
        if history.shape[1] != ngram_size - 1:
            raise RuntimeError(
                "Qwen4 PLE N-gram cache has the wrong context width: "
                f"{history.shape[1]=} {ngram_size=}"
            )
        ngram_context = torch.cat([history, padded], dim=1)

    return _PLEBatch(
        mode=mode,
        use_decode_fast_path=use_decode_fast_path,
        physical_tokens=physical_tokens,
        processed_tokens=processed_tokens,
        lengths=lengths,
        row_width=row_width,
        req_indices=req_indices,
        token_offsets=token_offsets,
        valid_tokens=valid_tokens,
        state_indices=state_indices,
        ngram_context=ngram_context,
        ngram_eos_token_id=ngram_eos_token_id,
    )


def _commit_ple_batch(batch: Optional[_PLEBatch], forward_batch: ForwardBatch) -> None:
    """Commit the shared N-gram history after every PLE layer consumed it."""

    if batch is None or batch.ngram_context is None or not batch.processed_tokens:
        return

    pool = get_req_to_token_pool()
    context = batch.ngram_context
    context_len = context.shape[1] - batch.row_width
    if batch.mode.is_target_verify():
        step_contexts = context.unfold(1, context_len, 1)[:, 1:]
        valid_steps = batch.valid_tokens.reshape(
            batch.lengths.shape[0], batch.row_width
        )
        pool.set_ngram_intermediate_context(
            torch.where(
                valid_steps.unsqueeze(-1),
                step_contexts,
                torch.full_like(step_contexts, batch.ngram_eos_token_id),
            )
        )
        return

    if batch.use_decode_fast_path:
        # Decode advances every two-token history by exactly one column.  Slicing
        # preserves the int64 values while avoiding arange + gather launches.
        next_context = context[:, batch.row_width :]
        pool.set_ngram_context(batch.state_indices, next_context)
        track = _ple_track_targets(forward_batch, batch)
        if track is not None:
            track_indices, _ = track
            pool.set_ngram_context(track_indices, next_context)
        return

    context_cols = torch.arange(context_len, device=context.device, dtype=torch.long)
    next_context = context.gather(
        1, batch.lengths.unsqueeze(1) + context_cols.unsqueeze(0)
    )
    pool.set_ngram_context(batch.state_indices, next_context)

    track = _ple_track_targets(forward_batch, batch)
    if track is not None:
        track_indices, track_offsets = track
        pool.set_ngram_context(
            track_indices,
            context.gather(1, track_offsets.unsqueeze(1) + context_cols.unsqueeze(0)),
        )
    # TURN ANCHOR: the same boundary gather at the second track's offset
    # (registered as required whether or not the default track ran)
    turn = _ple_turn_rows(forward_batch, "ple_ngram")
    if turn is not None:
        pool.set_ngram_context(
            turn.dst_phys,
            context.index_select(0, turn.rows_dev).gather(
                1, turn.offsets_dev.unsqueeze(1) + context_cols.unsqueeze(0)
            ),
        )
        # once from the whole batch, whether the layers ran whole or as ranges
        getattr(turn, "wrote_whole", turn.done.add)("ple_ngram")


#: formhp-pfovl-1026 (formb59): from this many rows a chunk that runs its layers sequentially names why (formhp_pf_overlap.NAME_MIN_ROWS)
_PFO_NAME_MIN_ROWS = 4096


def _recorder_recording(rec) -> bool:
    """formhp-pfovl-1026: is the expert-distribution recorder recording (it keys its counts by a per-process current layer that
    two interleaved ranges would mix)?"""
    r = getattr(rec, "recording", False)
    try:
        return bool(r() if callable(r) else r)
    except Exception:  # noqa: BLE001 -- unknown recorder: assume it records
        return True


def _split_ple_batch_for_wavefront(batch: _PLEBatch, m: int) -> Tuple[_PLEBatch, _PLEBatch]:
    """formhp-pfovl-1026: one request's EXTEND PLE batch of T tokens as the PLE batches of two consecutive chunks [0, m) and
    [m, T) -- what ``_prepare_ple_batch`` builds for them: B's n-gram history is the n - 1 tokens before m (from the parent's
    context, which already holds A's tokens), token offsets are chunk-relative; the short-conv state passes from A to B through
    the request's state slot per layer (A's layer l runs first). The parent batch is committed once after both ranges (its
    history after B's last token is the one the next chunk reads)."""
    from flliper.srt.formhp_pf_overlap import ForwardBatchSplitRefused

    T = int(batch.processed_tokens)
    if (
        not batch.mode.is_extend()
        or batch.mode.is_target_verify()
        or batch.use_decode_fast_path
        or int(batch.lengths.shape[0]) != 1
        or int(batch.physical_tokens) != T
        or int(batch.row_width) != T
        or not (0 < m < T)
    ):
        raise ForwardBatchSplitRefused("ple_layout")
    ctx_w = None
    if batch.ngram_context is not None:
        ctx_w = int(batch.ngram_context.shape[1]) - T
        if ctx_w < 0:
            raise ForwardBatchSplitRefused("ple_ngram_context")
    out = []
    for a, b in ((0, m), (m, T)):
        n = b - a
        out.append(
            _PLEBatch(
                mode=batch.mode,
                use_decode_fast_path=False,
                physical_tokens=n,
                processed_tokens=n,
                lengths=torch.full_like(batch.lengths, n),
                row_width=n,
                req_indices=batch.req_indices[a:b],
                token_offsets=batch.token_offsets[a:b] - a,
                valid_tokens=batch.valid_tokens[a:b],
                state_indices=batch.state_indices,
                ngram_context=(
                    None
                    if batch.ngram_context is None
                    else batch.ngram_context[:, a : ctx_w + b]
                ),
                ngram_eos_token_id=batch.ngram_eos_token_id,
            )
        )
    return out[0], out[1]


def _pfo_pool_child():
    """formhp-pfpool-1029: a wavefront child thread's allocations go to its own pool of the pass in flight."""
    from flliper.srt import formhp_pfpool as _pfpool

    return _pfpool.child_scope()


def _split_ple_batch_multi(batch: _PLEBatch, m: int, lens: Sequence[int]) -> Tuple[_PLEBatch, _PLEBatch]:
    """formhp-latte-1029 WAVEFRONT MULTI: a multi-request EXTEND PLE batch (``lens`` = the requests' extend lengths, host) as the
    PLE batches of :func:`formhp_pf_overlap.build_children_multi` -- A = request 0's rows [0, m) alone, B = request 0's rows
    [m, T0) continuing + every other request whole. The n-gram rows are [history | tokens, eos-padded right] per request: A's
    row is request 0's first ``ctx_w + m`` columns; B's request-0 row starts m columns later (its history = the n - 1 tokens
    before m, all inside the parent's row), the other rows are the parent's; B's width = ctx_w + the longest B row. Short-conv
    and GDN states pass from A to B through request 0's slot (A's layer l runs first); the parent batch is committed once
    after every range."""
    from flliper.srt.formhp_pf_overlap import ForwardBatchSplitRefused

    T = int(batch.processed_tokens)
    lens = [int(x) for x in lens]
    bs = len(lens)
    if (
        not batch.mode.is_extend()
        or batch.mode.is_target_verify()
        or batch.use_decode_fast_path
        or bs < 2
        or int(batch.lengths.shape[0]) != bs
        or sum(lens) != T
        or int(batch.physical_tokens) != T
        or int(batch.row_width) != max(lens)
        or not (0 < m < lens[0])
    ):
        raise ForwardBatchSplitRefused("ple_layout_multi")
    t0 = lens[0]
    ctx = batch.ngram_context
    ctx_w = None
    if ctx is not None:
        ctx_w = int(ctx.shape[1]) - int(batch.row_width)
        if ctx_w < 0:
            raise ForwardBatchSplitRefused("ple_ngram_context")
    a = _PLEBatch(
        mode=batch.mode,
        use_decode_fast_path=False,
        physical_tokens=m,
        processed_tokens=m,
        lengths=torch.full_like(batch.lengths[:1], m),
        row_width=m,
        req_indices=batch.req_indices[:m],
        token_offsets=batch.token_offsets[:m],
        valid_tokens=batch.valid_tokens[:m],
        state_indices=batch.state_indices[:1],
        ngram_context=None if ctx is None else ctx[:1, : ctx_w + m],
        ngram_eos_token_id=batch.ngram_eos_token_id,
    )
    b_lens = [t0 - m] + lens[1:]
    w_b = max(b_lens)
    lengths_b = batch.lengths.clone()
    lengths_b.reshape(-1)[0] = t0 - m
    off_b = batch.token_offsets[m:].clone()
    off_b[: t0 - m] -= m
    ctx_b = None
    if ctx is not None:
        eos = int(batch.ngram_eos_token_id)
        pad = ctx.new_full((bs, m), eos)
        wide = torch.cat([ctx, pad], dim=1)  # row 0 shifted by m never reads past the parent's columns
        ctx_b = wide[:, : ctx_w + w_b].clone()
        ctx_b[0] = wide[0, m : m + ctx_w + w_b]
    b = _PLEBatch(
        mode=batch.mode,
        use_decode_fast_path=False,
        physical_tokens=T - m,
        processed_tokens=T - m,
        lengths=lengths_b,
        row_width=w_b,
        req_indices=batch.req_indices[m:],
        token_offsets=off_b,
        valid_tokens=batch.valid_tokens[m:],
        state_indices=batch.state_indices,
        ngram_context=ctx_b,
        ngram_eos_token_id=batch.ngram_eos_token_id,
    )
    return a, b


def _rotate_ple_batch(batch: _PLEBatch, k: int, lens: Sequence[int]) -> _PLEBatch:
    """formhp-pfgap-1110: the PLE batch of :func:`formhp_pf_overlap.rotate_requests` (``lens`` = the requests' extend lengths,
    host, before the rotation): the requests before request ``k`` move behind the others, the token rows with them -- request
    rows ([history | tokens] n-gram rows, lengths, state slots) roll by ``k``, the token arrays by ``base`` = the rows of
    r0..rk-1, ``req_indices`` renumbered ``(i - k) mod bs``. Every token keeps its own n-gram window (the rows are per request)."""
    from flliper.srt.formhp_pf_overlap import ForwardBatchSplitRefused, _roll_req, _roll_rows

    T = int(batch.processed_tokens)
    lens = [int(x) for x in lens]
    bs = len(lens)
    if (
        not batch.mode.is_extend()
        or batch.mode.is_target_verify()
        or batch.use_decode_fast_path
        or not 0 < k < bs
        or int(batch.lengths.shape[0]) != bs
        or sum(lens) != T
        or int(batch.physical_tokens) != T
        or int(batch.row_width) != max(lens)
    ):
        raise ForwardBatchSplitRefused("ple_layout_rotate")
    base = sum(lens[:k])
    ctx = batch.ngram_context
    return _PLEBatch(
        mode=batch.mode,
        use_decode_fast_path=False,
        physical_tokens=T,
        processed_tokens=T,
        lengths=_roll_req(batch.lengths, k),
        row_width=batch.row_width,
        req_indices=(_roll_rows(batch.req_indices, base) - k) % bs,
        token_offsets=_roll_rows(batch.token_offsets, base),
        valid_tokens=_roll_rows(batch.valid_tokens, base),
        state_indices=_roll_req(batch.state_indices, k),
        ngram_context=None if ctx is None else torch.cat([ctx[k:], ctx[:k]], dim=0),
        ngram_eos_token_id=batch.ngram_eos_token_id,
    )


def _ple_turn_rows(forward_batch: ForwardBatch, kind: str):
    """TURN ANCHOR (pdflip/turn_anchor.py): the batch's second tracks when the
    GDN backend added them (translated slots, rows, offsets on the device),
    with ``kind`` registered as required -- a turn anchor whose PLE side
    state was not written is never inserted. None = nothing to write."""
    # getattr: forward-batch doubles predating the field carry no plan (the
    # stub-drift class, as for the replay metadata in gdn_backend)
    turn = getattr(forward_batch, "pdflip_turn_tracks", None)
    if turn is None or not len(turn):
        return None
    # Review nf-rc31-forkanchor 1022: the same mode gate as ``turn_anchor.forward_rows`` (the GDN side). After a MIXED-D
    # forward the mixed batch object becomes the running batch (scheduler ``running_batch = last_batch``; filter_batch
    # returns early when nothing finished, prepare_for_decode keeps the field), so a DECODE forward can carry the
    # consumed descriptor with ``gdn`` already done and ``dst_phys`` set -- its slot by then a tree anchor or freed.
    # Only an extend that is not a verify writes a second track.
    mode = getattr(forward_batch, "forward_mode", None)
    try:
        if mode is None or not mode.is_extend() or mode.is_target_verify():
            return None
    except Exception:  # noqa: BLE001 - an unknown mode writes nothing (as forward_rows)
        return None
    turn.need.add(kind)
    if "gdn" not in turn.done or turn.dst_phys is None:
        return None
    return turn


def _ple_track_targets(
    forward_batch: ForwardBatch, batch: _PLEBatch
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Destination slots and gather offsets for the extra-buffer track snapshot.

    With extra_buffer the radix tree caches the ping-pong track slot,
    not the working slot.
    Both PLE side states are laid out [incoming_state | chunk tokens],
    so the boundary value is the state's own gather at a smaller offset;
    callers differ only in tensor rank, hence offsets rather than a gather.
    Masked-off rows route to reserved slot 0, so the shape stays graph-capturable.
    None when tracking is inactive or its metadata is absent.
    """
    track_indices = forward_batch.mamba_track_indices
    track_mask = forward_batch.mamba_track_mask
    if track_indices is None or track_mask is None:
        return None

    rows = batch.lengths.shape[0]
    track_indices = track_indices[:rows]
    dst = torch.where(track_mask[:rows], track_indices, torch.zeros_like(track_indices))

    if batch.mode.is_decode():
        # One token per step, so the boundary offset is the current one. Decode never
        # carries mamba_track_seqlens, so this path must not consult it.
        return dst, batch.lengths

    aligned = forward_batch.mamba_track_aligned_lens()
    if aligned is None:
        return None

    return dst, aligned[:rows].clamp(min=0).minimum(batch.lengths)


def _ple_short_conv_packed(
    x: torch.Tensor,
    state: torch.Tensor,
    weight: torch.Tensor,
    dilation: int,
    state_len: int,
    lengths: torch.Tensor,
    req_indices: torch.Tensor,
    token_offsets: torch.Tensor,
    asks: Iterable[Tuple[Optional[torch.Tensor], torch.Tensor]],
) -> Tuple[torch.Tensor, list]:
    """formhp-pleconv-1028: the PLE short conv of a MULTI-request extend without the padded [bs, max_len, C] layout.

    formb126 (ec9e5fddc, 28.10., TP0 OOM in this layer's PLE, wanted 192 MiB, free 145 MiB): the extend path padded
    every request to the longest one -- #969 EXTENT reqs=(8795 rows at prefix 77456, 1024 rows new) made padded_seq, conv_input
    and conv_output 2 x 8795 = 17590 rows of 10240 bf16 each (344 MiB) for 9819 real rows (192 MiB). FORMHP-CHUNK-FIT prices
    a chunk by its real rows (``ple_short_conv_transient_mib(rows)``), so every bs>1 pass carried an unbooked surplus
    (PDFLIP-VRAM-PEAK: bs=2 passes 2590/2698 MiB beside 2216/2279 MiB of bs=1 passes of the same rows, alloc_retries=2 each).
    Here the requests sit back to back as [state_0 | tokens_0 | state_1 | tokens_1 | ...] in ONE [C, rows + bs*S] tensor and
    one conv runs over it: request i's output t reads the input window [seg_i + t, seg_i + t + S], inside its own segment, the
    same values the padded layout read; the windows that straddle two segments are never gathered. Peak: x + packed + conv
    output (the single-request path's 3 copies), whatever the length spread.

    ``asks``: (request selection or None for all, per-selected-request offsets) -> the [n, C, S] state windows at those offsets
    (the next state, the track snapshot, the turn anchor), gathered before the packed input is dropped.
    Returns (conv rows [rows, C] before the SiLU, [windows per ask]).

    formhp-plepeak-1028: ``x`` may be a one-element list holding the only reference (``Qwen4ExpPLELayer._forward_lowpeak``):
    it is taken out and released once copied into ``packed`` -- the peak is then packed + conv output beside the caller's
    gated_value, x no longer among them.
    """
    if isinstance(x, list):
        x = x.pop()
    bs = int(lengths.shape[0])
    rows, channels = int(x.shape[0]), int(x.shape[1])
    s = int(state_len)
    dev = x.device
    lengths = lengths.to(device=dev, dtype=torch.long)
    starts = torch.zeros(bs, dtype=torch.long, device=dev)
    if bs > 1:
        starts[1:] = torch.cumsum(lengths, dim=0)[:-1]
    seg = starts + torch.arange(bs, dtype=torch.long, device=dev) * s
    packed = x.new_empty((channels, rows + bs * s))
    packed_t = packed.t()  # [T, C] view: rows are time steps
    tok_seg = seg.index_select(0, req_indices.to(dtype=torch.long))
    offs = token_offsets.to(dtype=torch.long)
    cols = torch.arange(s, dtype=torch.long, device=dev)
    if s:
        packed_t.index_copy_(
            0,
            (seg.unsqueeze(1) + cols.unsqueeze(0)).reshape(-1),
            state.to(dtype=x.dtype).permute(0, 2, 1).reshape(bs * s, channels),
        )
    if rows:
        packed_t.index_copy_(0, tok_seg + s + offs, x)
    del x  # formhp-plepeak-1028: frees it when the caller handed it over (a plain tensor stays held by the caller)
    wins = []
    for sel, off in asks:
        st = seg if sel is None else seg.index_select(0, sel.to(dtype=torch.long))
        idx = st.unsqueeze(1) + off.to(device=dev, dtype=torch.long).unsqueeze(1) + cols.unsqueeze(0)  # [n, S]
        wins.append(packed[:, idx].permute(1, 0, 2))  # [n, C, S]
    del packed_t
    out = F.conv1d(
        packed.unsqueeze(0), weight, bias=None, dilation=dilation, groups=channels
    )
    del packed
    rows_out = out[0].t().index_select(0, tok_seg + offs)
    del out
    return rows_out, wins


def _pad_token_rows(x: torch.Tensor, total_tokens: int) -> torch.Tensor:
    if x.shape[0] == total_tokens:
        return x
    out = x.new_zeros((total_tokens, *x.shape[1:]))
    out[: x.shape[0]] = x
    return out


def gguf_vocab_config(vocab_config):
    """NF-GGUF G8: the GGUF quant_config a QUANTIZED-RESIDENT vocabulary is
    built under, or ``None``.

    ``GGUFConfig`` has no ``.config`` dict, so the compressed-tensors rule in
    ``Qwen4ExpModel._build_embed_tokens`` (``vocab_named_in_targets(raw, name)``)
    can never fire for a GGUF target: ``embed_tokens`` came out as a DENSE
    parameter while the GGUF adapter ships ``token_embd`` as
    ``model.embed_tokens.qweight`` (+ ``qweight_type``) -> the loader found no
    parameter for it and skipped the tensor, a model without a vocabulary.
    The lm_head never had this hole: ``Qwen3VLForConditionalGeneration`` hands
    it the GGUF quant_config (GGUFLinearMethod, packed ``qweight``).

    Same decision the base backbone takes for the 27B GGUF
    (``Qwen3_5ForCausalLM._build_embed_tokens``): GGUF -> quantized-resident
    (``GGUFEmbeddingMethod``: ``index_select`` of the packed rows, then
    ``ggml_dequantize`` of only the gathered rows -- Q8_0 and Q6_K are in
    ``DEQUANT_TYPES``); ``FLLIPER_GGUF_DENSE_VOCAB=1`` (a test/escape hook, NOT
    a fix) keeps it dense, exactly like the loader (gguf_qwen35.transform_stream)
    and the lm_head (qwen3_vl.py) honour it. Any other quant_config -> ``None``
    here and the caller keeps its compressed-tensors rule byte-identically
    (the GGUF modules are not even imported for them).
    """
    if vocab_config is None or vocab_config.get_name() != "gguf":
        return None
    from flliper.srt.layers.quantization.gguf import GGUFConfig

    if not isinstance(vocab_config, GGUFConfig):
        return None
    from flliper.srt.model_loader.gguf_qwen35 import gguf_dense_vocab

    return None if gguf_dense_vocab() else vocab_config


def _use_attn_tp_ngram() -> bool:
    return is_dp_attention_enabled() and envs.FLLIPER_USE_ATTN_TP_NGRAM.get()


def ple_ngram_vocab_tp_kwargs(config, use_attn_tp_ngram: bool) -> dict:
    """fnFL2 H69b: the vocab-parallel layout of the PLE n-gram table.

    FORM A (F13, the seam's missing sibling): F13 builds the host's
    ``embed_tokens`` with ``enable_tp=False`` because ``tp_vocab_ratios`` keeps
    every vocab dimension EVEN under ``--rank-tp-ratio 1,0,0`` -- the host
    would hold one third of the rows. The n-gram table is a vocab dimension
    too and was left on the default: on D's host (TP=3) its shard is
    ``[0, V/3)`` of the n-gram id space, i.e. bigram heads 0-4 and a third of
    head 5, while ``Qwen4ExpPinnedHostEmbedding.reduce`` (F12) skips the
    all-reduce that would have added the workers' shards -- which a Form A
    worker never builds. The rest of head 5, bigram heads 6-7 and all eight
    trigram heads read as zero rows on D; x168 counted it: kernel_rows 685 of
    rows 2048 per 32 rounds (33.4 %). P (PP3, tp_size 1 per stage) is
    unaffected, so D decodes a different model than P prefilled.

    ``FLLIPER_PDFLIP_FORM_A_PLE_FULL_VOCAB=1`` gives the host the full table, like
    F13 does for ``embed_tokens``: tp_size 1, full range, no mask, no
    collective. Only with the ``checkpoint`` offload backend, which maps the
    whole table anyway; a copying backend would materialize all of it in host
    memory, so there the switch is refused by name and the layout stays.
    Off, or outside Form A: the pre-H69b layout, byte-identical."""
    if not (
        envs.FLLIPER_PDFLIP_FORM_A_PLE_FULL_VOCAB.get()
        and form_a_dense_is_unsharded()
        and not use_attn_tp_ngram
    ):
        return {}
    if not (
        getattr(config, "ple_offload_embedding", False)
        and getattr(config, "ple_offload_backend", None) == "checkpoint"
    ):
        logger.warning(
            "FLLIPER_PDFLIP_FORM_A_PLE_FULL_VOCAB refused: the full n-gram table "
            "is only taken with the 'checkpoint' PLE offload backend (got %r); "
            "the host keeps its even TP shard",
            getattr(config, "ple_offload_backend", None),
        )
        return {}
    return {"enable_tp": False}


class Qwen4ExpPLEGroupedNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        group_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.eps = eps
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = group_size if group_size is not None else hidden_size
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._jit_group_size is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from flliper.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(x, self.weight, self._jit_group_size, self.eps)
        compute_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
        else:
            group_shape = x_float.shape[:-1] + (-1, self.group_size)
            variance = x_float.reshape(group_shape).pow(2).mean(dim=-1, keepdim=True)
            variance = variance.expand(group_shape).reshape_as(x_float)
        x_norm = x_float * torch.rsqrt(variance + self.eps)
        weight = self.weight.float() + 1.0
        return (x_norm * weight).to(compute_dtype)


class Qwen4ExpNGramEmbedding(nn.Module):
    _MASK64 = (1 << 64) - 1
    _SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
    _SPLITMIX_M1 = 0xBF58476D1CE4E5B9
    _SPLITMIX_M2 = 0x94D049BB133111EB
    _PRIME_1 = 10007

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        embedding_dim: int,
        ple_layer_index: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.ngram_embed_dim = int(embedding_dim)
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = int(ple_layer_index)
        self.unigram_vocab_size = int(config.vocab_size)
        if self.ngram_size < 2:
            raise ValueError(f"ngram_size must be >= 2, got {self.ngram_size}")
        if self.heads_per_ngram <= 0:
            raise ValueError(f"heads_per_ngram must be > 0, got {self.heads_per_ngram}")
        if self.ngram_embed_dim % self.ngram_heads != 0:
            raise ValueError(
                "ple_embed_dim must be divisible by total ngram heads: "
                f"{self.ngram_embed_dim} % {self.ngram_heads} != 0"
            )
        self.ngram_vocab_size_base = int(config.ngram_vocab_size_base)
        if self.ngram_vocab_size_base <= 0:
            raise ValueError("ngram_vocab_size_base must be > 0")
        self.make_ngram_vocab_size_divisible_by = int(
            config.make_ngram_vocab_size_divisible_by
        )
        self.head_dim_per_ngram = self.ngram_embed_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)
        self.enable_ple_fusion = envs.FLLIPER_ENABLE_QWEN4_PLE_FUSION.get()

        self.register_buffer(
            "layer_multipliers",
            self._build_layer_multipliers(self.ngram_size),
            persistent=True,
        )
        head_vocab_sizes, head_offsets, total_vocab_size = (
            self._build_head_vocab_and_offsets()
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(head_vocab_sizes, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(head_offsets, dtype=torch.long),
            persistent=True,
        )
        padded_vocab_size = (
            (total_vocab_size + self.make_ngram_vocab_size_divisible_by - 1)
            // self.make_ngram_vocab_size_divisible_by
        ) * self.make_ngram_vocab_size_divisible_by
        self.use_attn_tp_ngram = _use_attn_tp_ngram()
        self.gather_dp_tokens = (
            is_dp_attention_enabled()
            and get_attention_dp_size() > 1
            and not self.use_attn_tp_ngram
        )
        ngram_prefix = f"{prefix}.ngram_embedding" if prefix else "ngram_embedding"
        # Line note (Qwen3.8-Flash-Next on 20/32 GB cards): with the PLE host
        # offload on, the device table is only a SHAPE/DTYPE carrier --
        # Qwen4ExpPinnedHostEmbedding reads those, copies the weight's
        # attributes and deletes it. Upstream still allocated the full
        # [vocab/tp, dim] shard on the card first (32 GiB per rank of the
        # 95 GiB table), which a 20 GB card cannot hold even transiently.
        # Build it on ``meta`` in that case; nothing downstream touches its
        # bytes before the wrapper replaces it.
        _table_device = (
            torch.device("meta")
            if getattr(config, "ple_offload_embedding", False)
            else contextlib.nullcontext()
        )
        with _table_device:
            self.ngram_embedding = VocabParallelEmbedding(
                padded_vocab_size,
                self.head_dim_per_ngram,
                params_dtype=(
                    torch.float8_e4m3fn
                    if _ple_table_is_fp8(config, quant_config, ngram_prefix)
                    else torch.bfloat16
                ),
                output_dtype=torch.bfloat16,
                use_attn_tp_group=self.use_attn_tp_ngram,
                **ple_ngram_vocab_tp_kwargs(config, self.use_attn_tp_ngram),
            )
        self.ngram_embedding.register_buffer(
            "weight_scale", torch.ones(1, dtype=torch.bfloat16), persistent=True
        )

    @classmethod
    def _splitmix64(cls, x: int) -> int:
        x = (x + cls._SPLITMIX_GAMMA) & cls._MASK64
        x = ((x ^ (x >> 30)) * cls._SPLITMIX_M1) & cls._MASK64
        x = ((x ^ (x >> 27)) * cls._SPLITMIX_M2) & cls._MASK64
        return (x ^ (x >> 31)) & cls._MASK64

    def _build_layer_multipliers(self, size: int) -> torch.Tensor:
        seed = int(getattr(self.config, "seed", 1234))
        max_long = (1 << 63) - 1
        m_max = max_long // max(self.unigram_vocab_size, 1)
        half_bound = max(1, m_max // 2)
        values = []
        base_seed = seed + self._PRIME_1 * self.ple_layer_index
        for idx in range(size):
            x0 = (base_seed + self._SPLITMIX_GAMMA * (idx + 1)) & self._MASK64
            mixed = self._splitmix64(x0)
            values.append(int(2 * (mixed % half_bound) + 1))
        return torch.tensor(values, dtype=torch.long)

    @staticmethod
    def _find_nth_prime_after(start: int, n: int) -> int:
        prime = int(start)
        for _ in range(n):
            prime = int(sympy.nextprime(prime))
        return prime

    def _build_head_vocab_and_offsets(self):
        sizes = []
        offsets = []
        total = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = self._find_nth_prime_after(
                self.ngram_vocab_size_base - 1, global_head_idx + 1
            )
            sizes.append(size)
            offsets.append(total)
            total += size
        return sizes, offsets, total

    def _embed_ngram_ids(
        self,
        ngram_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> torch.Tensor:
        lookup_ids, semantic_tokens = self._prepare_embedding_lookup(
            ngram_ids, forward_batch, physical_tokens
        )
        embeddings = self.ngram_embedding(lookup_ids)
        embeddings = embeddings * self.ngram_embedding.weight_scale
        return self._finish_embedding_lookup(
            embeddings, semantic_tokens, forward_batch, physical_tokens
        )

    def _prepare_embedding_lookup(
        self,
        ngram_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> Tuple[torch.Tensor, int]:
        semantic_tokens = ngram_ids.shape[0]
        if not self.gather_dp_tokens:
            return ngram_ids, semantic_tokens

        padded_ngram_ids = _pad_token_rows(ngram_ids, physical_tokens)
        global_tokens = forward_batch.global_dp_buffer_len
        if global_tokens is None:
            raise RuntimeError(
                "global-TP Qwen4 N-gram lookup under DP attention requires a "
                "DP token layout; set FLLIPER_USE_ATTN_TP_NGRAM=1 to shard the "
                "table within each attention-TP group"
            )

        global_ngram_ids = ngram_ids.new_empty((global_tokens, *ngram_ids.shape[1:]))
        dp_gather_replicate(
            global_ngram_ids, padded_ngram_ids.contiguous(), forward_batch
        )
        return global_ngram_ids, semantic_tokens

    def _finish_embedding_lookup(
        self,
        embeddings: torch.Tensor,
        semantic_tokens: int,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> torch.Tensor:
        if not self.gather_dp_tokens:
            return embeddings
        local_embeddings = embeddings.new_empty(
            (physical_tokens, *embeddings.shape[1:])
        )
        dp_scatter(local_embeddings, embeddings.contiguous(), forward_batch)
        return local_embeddings[:semantic_tokens]

    def _hash_contexts(
        self, contexts: torch.Tensor, *, decode_sized: bool = False
    ) -> torch.Tensor:
        contexts = contexts.to(torch.long)
        if self.enable_ple_fusion and decode_sized:
            from flliper.kernels.ops.qwen4_ple import (
                can_fuse_qwen4_ngram_hash,
                fused_qwen4_ngram_hash,
            )

            if can_fuse_qwen4_ngram_hash(
                contexts,
                self.layer_multipliers,
                self.ngram_heads_vocab_sizes,
                self.ngram_heads_offsets,
            ):
                return fused_qwen4_ngram_hash(
                    contexts,
                    self.layer_multipliers,
                    self.ngram_heads_vocab_sizes,
                    self.ngram_heads_offsets,
                    self.eos_token_id,
                )

        pool = get_req_to_token_pool()
        cached = pool.ple_window_cache
        if cached is not None and cached[1] is contexts and cached[2] is not None:
            shifted_tokens = cached[2]
            assert len(shifted_tokens) == self.ngram_size
        else:
            shifted_tokens = [contexts]
            for shift in range(1, self.ngram_size):
                shifted_tokens.append(self._shift_right_ignore_eos(contexts, shift))
            if cached is not None and cached[1] is contexts:
                pool.ple_window_cache = (cached[0], contexts, shifted_tokens)

        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            ngram_idx = ngram - 2
            start_idx = ngram_idx * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mix = shifted_tokens[0] * self.layer_multipliers[0]
            for pos in range(1, ngram):
                mix = torch.bitwise_xor(
                    mix, shifted_tokens[pos] * self.layer_multipliers[pos]
                )
            head_vocab_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            head_offsets = self.ngram_heads_offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(
                mix[:, -1:].unsqueeze(-1), head_vocab_sizes.view(1, 1, -1)
            )
            ngram_ids = ngram_ids + head_offsets.view(1, 1, -1)
            blocks.append(ngram_ids[:, 0])
        return torch.cat(blocks, dim=-1)

    def _shift_right_ignore_eos(self, tensor: torch.Tensor, n: int) -> torch.Tensor:
        if n == 0:
            return tensor
        batch_size, seq_len = tensor.shape
        idx = torch.arange(seq_len, device=tensor.device, dtype=torch.long)
        eos_mask = tensor == self.eos_token_id
        eos_pos = torch.where(eos_mask, idx, -1)
        prev_eos_inclusive = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat(
            [eos_pos.new_full((batch_size, 1), -1), prev_eos_inclusive[:, :-1]],
            dim=1,
        )
        segment_start = prev_eos + 1
        pos_in_segment = idx.unsqueeze(0) - segment_start
        src_idx = idx - n
        gather_idx = torch.clamp(src_idx, min=0).unsqueeze(0).expand(batch_size, -1)
        shifted = tensor.gather(dim=1, index=gather_idx)
        valid_mask = (pos_in_segment >= n) & (src_idx.unsqueeze(0) >= 0)
        return torch.where(valid_mask, shifted, tensor.new_full((), self.eos_token_id))

    def forward_idle(self, forward_batch: ForwardBatch) -> None:
        if not self.gather_dp_tokens:
            return
        input_ids = forward_batch.input_ids.reshape(-1)
        dummy_ids = input_ids.new_zeros((input_ids.shape[0], self.ngram_heads))
        self._embed_ngram_ids(dummy_ids, forward_batch, input_ids.shape[0])

    def forward(
        self,
        batch: _PLEBatch,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        ngram_ids = self.compute_ngram_ids(batch)
        embeddings = self._embed_ngram_ids(
            ngram_ids, forward_batch, batch.physical_tokens
        )
        return embeddings.flatten(start_dim=-2)

    def compute_ngram_ids(self, batch: _PLEBatch) -> torch.Tensor:
        assert batch.ngram_context is not None
        pool = get_req_to_token_pool()
        cached = pool.ple_window_cache
        if cached is not None and cached[0] is batch:
            contexts = cached[1]
        else:
            if batch.use_decode_fast_path:
                contexts = batch.ngram_context
            else:
                contexts = batch.ngram_context.unfold(1, self.ngram_size, 1)[
                    batch.req_indices, batch.token_offsets
                ]
            contexts = contexts.to(torch.long)
            pool.ple_window_cache = (batch, contexts, None)
        return self._hash_contexts(
            contexts,
            decode_sized=batch.mode.is_decode() or batch.mode.is_target_verify(),
        )


@triton.jit
def _gather_ple_embedding_from_pinned_kernel(
    weight_ptr,
    ids_ptr,
    output_ptr,
    embedding_dim,
    tp_vocab_start,
    tp_vocab_end,
    is_fp8: tl.constexpr,
    BLOCK_D: tl.constexpr,
    FP8_DECODE: tl.constexpr = 3,
):
    # H68d: FP8_DECODE (qwen4_exp_ple_fp8.py) -- 3 = the native fp8e4nv
    # pointer (sm90+; this branch and the bf16 one are the pre-H68d code),
    # 0..2 = uint8 bytes decoded in the kernel (sm86: no fp8e4nv there)
    row_id = tl.program_id(0)
    global_idx = tl.load(ids_ptr + row_id)
    in_range = (global_idx >= tp_vocab_start) & (global_idx < tp_vocab_end)
    local_idx = tl.where(in_range, global_idx - tp_vocab_start, 0)
    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < embedding_dim
    if is_fp8:
        if FP8_DECODE == 3:
            weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
        else:
            weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))
    else:
        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    if is_fp8 and FP8_DECODE != 3:
        values = ple_fp8_bytes_to_bf16(
            tl.load(weight_ptr + local_idx * embedding_dim + offsets, mask=mask, other=0),
            FP8_DECODE,
        )
    else:
        values = tl.load(
            weight_ptr + local_idx * embedding_dim + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.bfloat16)
    tl.store(
        output_ptr + row_id * embedding_dim + offsets,
        tl.where(in_range, values, 0.0),
        mask=mask,
    )


@triton.jit
def _gather_ple_embedding_from_shards_kernel(
    bases_ptr,
    shard_rows,
    ids_ptr,
    output_ptr,
    embedding_dim,
    tp_vocab_start,
    tp_vocab_end,
    is_fp8: tl.constexpr,
    BLOCK_D: tl.constexpr,
    FP8_DECODE: tl.constexpr = 3,
):
    """Same gather as the pinned kernel, but the table is a list of shard
    base pointers (read-only mmaps of the checkpoint files): global row ->
    (row // shard_rows, row % shard_rows). FP8_DECODE as in the pinned
    kernel (H68d)."""
    row_id = tl.program_id(0)
    global_idx = tl.load(ids_ptr + row_id).to(tl.int64)
    in_range = (global_idx >= tp_vocab_start) & (global_idx < tp_vocab_end)
    safe_idx = tl.where(in_range, global_idx, 0)
    shard = safe_idx // shard_rows
    local = safe_idx - shard * shard_rows
    base = tl.load(bases_ptr + shard)
    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < embedding_dim
    if is_fp8:
        if FP8_DECODE == 3:
            weight_ptr = base.to(tl.pointer_type(tl.float8e4nv))
        else:
            weight_ptr = base.to(tl.pointer_type(tl.uint8))
    else:
        weight_ptr = base.to(tl.pointer_type(tl.bfloat16))
    if is_fp8 and FP8_DECODE != 3:
        values = ple_fp8_bytes_to_bf16(
            tl.load(weight_ptr + local * embedding_dim + offsets, mask=mask, other=0),
            FP8_DECODE,
        )
    else:
        values = tl.load(
            weight_ptr + local * embedding_dim + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.bfloat16)
    tl.store(
        output_ptr + row_id * embedding_dim + offsets,
        tl.where(in_range, values, 0.0),
        mask=mask,
    )


class Qwen4ExpPinnedHostEmbedding(VocabParallelEmbedding):
    """PLE table read directly from host memory (pinned, or a file-backed mmap).

    The table stays in its checkpoint storage dtype (fp8 with a per-tensor
    weight_scale for fp8 checkpoints, bf16 otherwise); gathers emit bf16.
    """

    _COPIED_ATTRIBUTES = (
        "quant_config",
        "enable_tp",
        "use_attn_tp_group",
        "tp_size",
        "num_embeddings",
        "org_vocab_size",
        "padding_size",
        "num_added_embeddings",
        "use_presharded_weights",
        "org_vocab_size_padded",
        "num_embeddings_padded",
        "shard_indices",
        "embedding_dim",
        "num_embeddings_per_partition",
        "num_org_embeddings_per_partition",
        "num_added_embeddings_per_partition",
    )

    def __init__(
        self,
        embedding: VocabParallelEmbedding,
        *,
        backend: str = "pinned",
        table_dir: Optional[str] = None,
    ) -> None:
        nn.Module.__init__(self)
        # NF-GGUF G2: an IQ4_NL table does NOT come through the embedding's own
        # quant method (the n-gram embedding is built without a quant_config and
        # stays a bf16 shape carrier); it is mapped from the GGUF file by
        # ``attach_gguf_table`` under the ``checkpoint`` backend. Every OTHER
        # quantised embedding is still refused, by name.
        if not isinstance(embedding.quant_method, UnquantizedEmbeddingMethod):
            raise NotImplementedError(
                "PLE embedding offload requires an unquantized embedding table "
                f"(got quant method {type(embedding.quant_method).__name__}); a "
                "GGUF IQ4_NL table is mapped from the GGUF file, not quantised "
                "through the embedding (--ple-offload-backend checkpoint)"
            )
        if embedding.weight.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise TypeError(
                "PLE embedding offload requires bfloat16 or fp8 weights, got "
                f"{embedding.weight.dtype}"
            )
        if embedding.num_added_embeddings:
            raise NotImplementedError(
                "PLE embedding offload does not support added vocabulary rows"
            )
        for name in self._COPIED_ATTRIBUTES:
            setattr(self, name, getattr(embedding, name))
        # The unquantized CUDA post-load hook is a no-op. Exclude this CPU-only
        # table so the generic loader does not stage it back to GPU unnecessarily.
        self.quant_method = None

        source_weight = embedding.weight
        # ``checkpoint`` (this line): the table is never copied; the checkpoint
        # files themselves are mapped (see qwen4_exp_ple_table) and
        # ``self.weight`` is a 0-row carrier of dtype/attributes. The mapping
        # is created by the model's load_weights once it knows the checkpoint
        # tensor names (``attach_checkpoint_table``); a gather before that
        # refuses by name.
        self._ckpt_table = None
        self._ckpt_pread = None
        # NF-GGUF G2: set by attach_gguf_table (IQ4_NL table of a GGUF file)
        self._gguf_table: Optional[GgufMappedPleTable] = None
        # fnFL2 H32: the owning n-gram embedding's hash, for the next-chunk
        # prefetch (set by Qwen4ExpPLELayer; None = no prefetch)
        self.next_chunk_hasher = None
        # fnFL2 H40: the owning n-gram embedding's hash constants for the
        # decode stage (set by Qwen4ExpPLELayer; None = no stage), and the
        # stage itself (attach_checkpoint_table)
        self.decode_stage_params = None
        self._decode_stager = None
        self._retired_decode_stagers = []
        self._ckpt_backend = backend == "checkpoint"
        if self._ckpt_backend:
            host_table = torch.empty(
                (0, source_weight.shape[1]), dtype=source_weight.dtype, device="cpu"
            )
        else:
            host_table = allocate_ple_host_table(
                shape=source_weight.shape,
                dtype=source_weight.dtype,
                backend=backend,
                table_dir=table_dir,
                # Each TP rank holds a different vocabulary shard of the same shape.
                tag=(
                    f"rows{self.shard_indices.org_vocab_start_index}"
                    f"-{self.shard_indices.org_vocab_end_index}"
                ),
            )
        # Only the file backend has anything to prefetch (rows live on storage).
        self._file_prefetcher = make_ple_file_prefetcher(host_table)
        # ... and only it needs its resident set bounded: a fault maps a whole
        # folio, so the mapping would otherwise creep towards the full table.
        self._file_rss_trimmer = make_ple_file_rss_trimmer(host_table)
        cpu_weight = nn.Parameter(host_table, requires_grad=False)
        for name, value in vars(source_weight).items():
            setattr(cpu_weight, name, value)
        cpu_weight.weight_loader = self.weight_loader
        self.register_parameter("weight", cpu_weight)
        # The scale is tiny; keep it with the model instead of offloading it
        # with the table.
        self.register_buffer("weight_scale", embedding.weight_scale, persistent=True)
        del embedding.weight
        self._block_d = triton.next_power_of_2(self.embedding_dim)

    def attach_checkpoint_table(self, table) -> None:
        """``checkpoint`` backend: adopt the mapped shards (model load_weights)."""
        if not self._ckpt_backend:
            raise RuntimeError("attach_checkpoint_table on a non-checkpoint PLE table")
        if table.embedding_dim != self.embedding_dim or table.dtype != self.weight.dtype:
            raise ValueError(
                f"mapped PLE table {table.dtype}x{table.embedding_dim} does not "
                f"match the embedding {self.weight.dtype}x{self.embedding_dim}"
            )
        self._adopt_row_table(table)

    def _adopt_row_table(self, table) -> None:
        """The row movers of a mapped table (``CheckpointMappedPleTable``): page warmer, pread/prefetch gather, decode stage.
        formhp-ggufdec-1031: shared by the safetensors table and the GGUF table's byte view (``byte_rows_table``) -- one path
        for the rows, whatever their format."""
        self._ckpt_table = table
        # 10.11. (Xid 13 7xc5c2): the device bases are built HERE, eagerly, before any graph capture;
        # the key must be "cuda:N" (= str(flat_ids.device)), so the device carries its index.
        if torch.cuda.is_available() and hasattr(table, "bases_on"):
            # formhp-capwall-1110 (V1): also on the PREBUILD LIST (run_prebuild(device) rebuilds/checks it for a device that was not current at adopt time, before any capture)
            from flliper.srt.formhp_capture_wall import register_prebuild

            def _pre_bases(dev, _t=table):
                for tb in (_t, getattr(_t, "source", None) or getattr(_t, "gguf_table", None)):
                    if tb is not None and hasattr(tb, "bases_on"):
                        tb.bases_on(dev)
                return 0

            register_prebuild("PLE bases", _pre_bases)
            table.bases_on(torch.device("cuda", torch.cuda.current_device()))
            _src = getattr(table, "source", None) or getattr(table, "gguf_table", None)
            if _src is not None and hasattr(_src, "bases_on"):
                _src.bases_on(torch.device("cuda", torch.cuda.current_device()))
        self._ckpt_prefetcher = make_ple_checkpoint_prefetcher(table)
        self._ckpt_pread = make_ple_prefetch_gather(
            make_ple_checkpoint_pread_gather(table), table, self.next_chunk_hasher
        )
        if self._decode_stager is not None:
            # a graph captured against the old stage may still replay: retire
            # it (every id -1) but keep its host memory alive
            self._decode_stager.retire()
            self._retired_decode_stagers.append(self._decode_stager)
        self._decode_stager = make_ple_decode_stager(
            table,
            self.decode_stage_params,
            vocab_start=self.shard_indices.org_vocab_start_index,
            vocab_end=self.shard_indices.org_vocab_end_index,
        )

    def attach_gguf_table(self, table: GgufMappedPleTable) -> None:
        """``checkpoint`` backend, GGUF source (NF-GGUF G2): adopt the IQ4_NL
        table mapped from the GGUF file (model load_weights, on the marker the
        GGUF adapter yields).

        The rows are moved as 90-byte bit patterns by the SAME movers as the
        safetensors ``checkpoint`` table -- decode stage (autonomous pread
        workers, gated kernel in the verify graph), prefill pread/prefetch
        gather, page warmer, D-side warm -- over the table's byte view
        (``table.byte_rows_table()``), and dequantised to bf16 on the GPU by
        sgl-kernel ``ggml_dequantize`` -- see :meth:`_gather_gguf`.

        formhp-ggufdec-1031: before, none of the movers was wired ("G2 first
        form") and every gather went through the HMM kernel: formb225 GGUF bs1
        ``FORMHP-GRAPHCLOCK head_ms`` 153-241 ms per round (the verify graph's
        PLE gather faulting 128 cold rows), NVFP4 with the stage 0.25 ms.
        """
        if not self._ckpt_backend:
            raise RuntimeError("attach_gguf_table on a non-checkpoint PLE table")
        if table.embedding_dim != self.embedding_dim:
            raise ValueError(
                f"GGUF PLE table {table.embedding_dim} columns does not match the "
                f"embedding ({self.embedding_dim})"
            )
        if table.out_dtype != torch.bfloat16 or self.weight.dtype != torch.bfloat16:
            raise ValueError(
                "GGUF IQ4_NL PLE table dequantises to bf16; the embedding carrier is "
                f"{self.weight.dtype} (fp8 PLE storage is not combined with a GGUF table)"
            )
        if table.total_rows != self.org_vocab_size:
            raise ValueError(
                f"GGUF PLE table has {table.total_rows} rows, the embedding expects "
                f"{self.org_vocab_size}"
            )
        if self.shard_indices.org_vocab_end_index > table.total_rows:
            raise ValueError("PLE TP shard reaches beyond the GGUF table")
        rows = table.byte_rows_table()
        self._gguf_table = table
        self._adopt_row_table(rows)
        logger.info(
            "PLE-%s: row-coded table attached (%d rows x %d B); its rows take the checkpoint "
            "table's movers as %d bf16 bit patterns (decode stage %s, pread gather %s, page "
            "warm-up %s), then the format's own decode on the gathered bytes (formhp-ggufdec-1031)",
            getattr(table, "format_name", "GGUF IQ4_NL"),
            table.total_rows,
            table.row_bytes,
            rows.embedding_dim,
            "on" if self._decode_stager is not None else "off",
            "on" if self._ckpt_pread is not None else "off",
            "on" if self._ckpt_prefetcher is not None else "off",
        )

    def _gather_gguf(
        self, table: GgufMappedPleTable, flat_ids: torch.Tensor, output: torch.Tensor
    ) -> torch.Tensor:
        """IQ4_NL rows of ``flat_ids`` as bf16 into ``output`` ([..., dim]).

        1. ``torch.zeros`` a uint8 ``[m, 90]`` buffer, ``m`` = ``n`` padded to the
           sgl-kernel dequantiser's superblock (``table.padded_rows``);
        2. the checkpoint table's row path (:meth:`_gather_rows` over the byte
           view: decode stage, pread / prefetch gather, else the PLE shard-gather
           kernel through HMM) copies row ``id`` (in range) into it, every 90-byte
           row as 45 bf16 BIT PATTERNS (``is_fp8=False``, no arithmetic on the
           values); out-of-range rows and the padding stay zero bytes, i.e.
           ``d = 0``, i.e. zeros;
        3. ``ggml_dequantize`` (type 20) turns the buffer into bf16 ``[m, dim]``;
           the first ``n`` rows are the result, out-of-range ids forced to +0.0.
        Nothing here syncs the host, so the sequence is capturable.
        """
        n = int(flat_ids.numel())
        dim = self.embedding_dim
        m = table.padded_rows(n)
        raw = torch.zeros((m, table.row_bytes), dtype=torch.uint8, device=flat_ids.device)
        # formhp-ggufdec-1031: step 2 is the checkpoint table's own row path over the byte view (decode stage / pread /
        # prefetch / HMM kernel) -- the 90-byte rows land in ``raw`` as 45 bf16 bit patterns, whichever mover served them
        rows_table = self._ckpt_table
        if rows_table is None or rows_table is table:
            rows_table = table.byte_rows_table()
            self._ckpt_table = rows_table
        self._gather_rows(
            rows_table, flat_ids, raw.view(torch.bfloat16)[:n],
            triton.next_power_of_2(int(rows_table.embedding_dim)),
        )
        in_range = (flat_ids >= self.shard_indices.org_vocab_start_index) & (
            flat_ids < self.shard_indices.org_vocab_end_index
        )
        if getattr(table, "wants_ids", False):
            # formhp-exl3-1121: a row-coded table whose decode depends on the ROW (EXL3: a bias per hash head) takes the ids too --
            # and decodes in bounded steps STRAIGHT into ``output``, out-of-range rows +0.0 (FINDING boot X3A19: a
            # 13 952-token chunk = 223 232 rows decoded in one step took ~1.5 GiB nobody had booked -> OOM; no whole-gather
            # ``deq`` / ``where`` copies here either)
            table.dequantize_device(raw, m, flat_ids, out=output.view(n, dim), keep=in_range)
            return output
        deq = table.dequantize_device(raw, m)
        # zero bytes dequantise to -0.0 (d = +0 times kvalues[0] = -127); the
        # kernel's rule for an out-of-range id is a +0.0 row, so mask it here
        output.view(n, dim).copy_(torch.where(in_range.unsqueeze(1), deq[:n], 0))
        return output

    def _gather_rows(
        self, table, flat_ids: torch.Tensor, output: torch.Tensor, block_d: int
    ) -> torch.Tensor:
        """The row path of a mapped table (``CheckpointMappedPleTable``) into ``output`` ([n, table.embedding_dim] of the
        table's output dtype): pread / prefetch gather (prefill-sized), the small-gather slot, the page warmer, the decode
        stage, else the shard-gather kernel through HMM. formhp-ggufdec-1031: factored out of :meth:`gather` so the GGUF
        table's byte view takes the very same path (:meth:`_gather_gguf`); ``block_d`` = the kernels' row block for
        ``table.embedding_dim``."""
        pread = getattr(self, "_ckpt_pread", None)
        stager = self._decode_stager
        if (pread is None or not pread.wants(flat_ids)) and flat_ids.numel() and not (stager is not None and getattr(stager, "verify_armed", False)):
            # formhp-pleresident-1107: a gather that still reaches the HMM kernel (below the pread range) reads its pages through the GPU's page fault;
            # a COLD page is the Xid 13 / 31 of gpucore.789 / .788 / .1286. The host makes them resident FIRST (eager only: never inside a capture, never
            # for an armed verify round, nothing when the table is fully locked) and waits for it.
            try:
                from flliper.srt import formhp_ple_resident as _res

                # formhp-plewarm-capture-1107: warm_gather reads the ids back only outside EVERY capture (own stream, or another thread's capture held
                # on formhp_capture_gate.CAPTURE_GATE: the read-back is a gate reader and waits for it) -- no D2H + sync beside a capture
                _res.warm_gather(table, flat_ids, vocab_start=self.shard_indices.org_vocab_start_index, vocab_end=self.shard_indices.org_vocab_end_index)
            except Exception as _e_res:  # noqa: BLE001 -- the gather runs as before; named
                logging.getLogger(__name__).warning("FORMHP-PLE-WARM failed (%s: %s): the gather reads through HMM as before", type(_e_res).__name__, _e_res)
        if pread is not None and pread.wants(flat_ids):
            return pread.gather_into(
                flat_ids,
                output,
                vocab_start=self.shard_indices.org_vocab_start_index,
                vocab_end=self.shard_indices.org_vocab_end_index,
            )
        # NF-PLE-SMALL (20.10.): an extend gather below the pread range
        # (T < 128 tokens) reads its rows from a host slot the pread
        # workers filled (the previous chunk's prefetch, or this chunk's
        # tokens hashed on the host) through the staged kernel -- no
        # device read-back; before, it went to the HMM kernel below and
        # faulted cold checkpoint pages one by one (rc28 D: 0.11-1.42 s
        # of a whole TP group per such forward)
        wants_small = getattr(pread, "wants_small", None) if pread is not None else None
        if wants_small is not None and wants_small(flat_ids) and pread.gather_small(
            flat_ids,
            output,
            vocab_start=self.shard_indices.org_vocab_start_index,
            vocab_end=self.shard_indices.org_vocab_end_index,
            launch=functools.partial(self._launch_staged_small, table, block_d=block_d),
        ):
            return output
        prefetcher = getattr(self, "_ckpt_prefetcher", None)
        if prefetcher is not None:
            prefetcher.enqueue(
                flat_ids,
                vocab_start=self.shard_indices.org_vocab_start_index,
                vocab_end=self.shard_indices.org_vocab_end_index,
            )
        # fnFL2 H40: decode/verify-sized gathers read their staged rows
        # from the host stage the pread workers filled before the replay
        stager = self._decode_stager
        if stager is not None and stager.launch(
            flat_ids,
            output,
            vocab_start=self.shard_indices.org_vocab_start_index,
            vocab_end=self.shard_indices.org_vocab_end_index,
            block_d=block_d,
        ):
            return output
        _gather_ple_embedding_from_shards_kernel[(flat_ids.numel(),)](
            table.bases_on(flat_ids.device),
            table.shard_rows,
            flat_ids,
            output,
            embedding_dim=table.embedding_dim,
            tp_vocab_start=self.shard_indices.org_vocab_start_index,
            tp_vocab_end=self.shard_indices.org_vocab_end_index,
            is_fp8=table.dtype == torch.float8_e4m3fn,
            BLOCK_D=block_d,
            FP8_DECODE=ple_fp8_decode_arg(table.dtype, flat_ids.device),
        )
        return output

    def allocate_output(
        self, shape: Tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        allocation_context = nullcontext()
        if self.tp_size > 1:
            allocation_context = use_symmetric_memory(
                get_tp_group(), disabled=not is_allocation_symmetric()
            )
        with allocation_context, torch.inference_mode(False):
            # The gather kernel emits bf16 rows regardless of the table dtype.
            return torch.empty(shape, dtype=torch.bfloat16, device=device)

    def gather(
        self, input_ids: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        expected_shape = (*input_ids.shape, self.embedding_dim)
        if out is None:
            output = self.allocate_output(expected_shape, input_ids.device)
        else:
            if tuple(out.shape) != expected_shape:
                raise ValueError(
                    f"invalid PLE prefetch output shape: {tuple(out.shape)} != "
                    f"{expected_shape}"
                )
            if out.dtype != torch.bfloat16 or out.device != input_ids.device:
                raise ValueError(
                    "PLE prefetch output must be bfloat16 on the id device"
                )
            output = out

        flat_ids = input_ids.reshape(-1).long()
        if flat_ids.numel() and self._ckpt_backend:
            table = self._ckpt_table
            if table is None:
                raise RuntimeError(
                    "PLE checkpoint table was never attached (load_weights did "
                    "not see the ngram_embedding shards)"
                )
            # getattr: the safetensors checkpoint path must not depend on a G2
            # attribute (tests and callers build stand-in embeddings without it)
            gguf_table = getattr(self, "_gguf_table", None)
            if gguf_table is not None:
                return self._gather_gguf(gguf_table, flat_ids, output)
            # called through the class: stand-in embeddings (SimpleNamespace) of the wiring tests carry the attributes only
            return Qwen4ExpPinnedHostEmbedding._gather_rows(self, table, flat_ids, output, self._block_d)
        if flat_ids.numel():
            if self._file_prefetcher is not None:
                self._file_prefetcher.enqueue(
                    flat_ids,
                    vocab_start=self.shard_indices.org_vocab_start_index,
                    vocab_end=self.shard_indices.org_vocab_end_index,
                )
            _gather_ple_embedding_from_pinned_kernel[(flat_ids.numel(),)](
                self.weight.data_ptr(),
                flat_ids,
                output,
                embedding_dim=self.embedding_dim,
                tp_vocab_start=self.shard_indices.org_vocab_start_index,
                tp_vocab_end=self.shard_indices.org_vocab_end_index,
                is_fp8=self.weight.dtype == torch.float8_e4m3fn,
                BLOCK_D=self._block_d,
                FP8_DECODE=ple_fp8_decode_arg(self.weight.dtype, flat_ids.device),
            )
        return output

    def _launch_staged_small(self, table, flat_ids, output, addrs, counters, block_d=None) -> None:
        """NF-PLE-SMALL: the H40 staged kernel over a prefetch slot (row from
        the slot when its predicted id is the device's id, else from the
        table) -- the decode stage's launch, with the slot's addresses."""
        _ple_decode_pread._gather_ple_embedding_staged_kernel[(int(flat_ids.numel()),)](
            table.bases_on(flat_ids.device),
            table.shard_rows,
            flat_ids,
            addrs,
            counters,
            output,
            embedding_dim=table.embedding_dim,
            tp_vocab_start=self.shard_indices.org_vocab_start_index,
            tp_vocab_end=self.shard_indices.org_vocab_end_index,
            is_fp8=table.dtype == torch.float8_e4m3fn,
            BLOCK_D=self._block_d if block_d is None else block_d,
            FP8_DECODE=ple_fp8_decode_arg(table.dtype, flat_ids.device),
        )

    def reduce(self, output: torch.Tensor) -> torch.Tensor:
        # FORM A (F12): the dense side is not split across ranks -- this
        # rank owns all of it -- so there is no partial sum to reduce and
        # no second participant to reduce with. Issuing the collective
        # would block on ranks that never arrive.
        if form_a_dense_is_unsharded():
            return output
        if self.tp_size > 1 and not get_attn_tp_context().input_scattered:
            if self.use_attn_tp_group:
                return attn_tp_all_reduce(output)
            return tensor_model_parallel_all_reduce(output)
        return output

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.reduce(self.gather(input_ids))


class Qwen4ExpPLELayer(nn.Module):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        layer_id: Optional[int] = None,
        ple_layer_index: int = 0,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.ple_embed_dim = config.ple_embed_dim
        self.conv_kernel_size = config.ple_conv_kernel_size
        self.hc_count = config.hc_count
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = Qwen4ExpNGramEmbedding(
            config,
            self.ple_embed_dim,
            ple_layer_index=ple_layer_index,
            quant_config=quant_config,
            prefix=f"{prefix}.ple_embedding" if prefix else "ple_embedding",
        )
        if config.ple_offload_embedding:
            self.ple_embedding.ngram_embedding = Qwen4ExpPinnedHostEmbedding(
                self.ple_embedding.ngram_embedding,
                backend=getattr(config, "ple_offload_backend", "pinned"),
                table_dir=getattr(config, "ple_offload_dir", None),
            )
            self.ple_embedding.ngram_embedding.next_chunk_hasher = (
                ple_next_chunk_hasher(self.ple_embedding)
            )
            # fnFL2 H40: the decode stage hashes the verify windows on the
            # host; the DP-gathered layout (gather_dp_tokens) is not staged
            if not self.ple_embedding.gather_dp_tokens:
                self.ple_embedding.ngram_embedding.decode_stage_params = (
                    functools.partial(PleHashParams.of, self.ple_embedding)
                )
        self.short_conv_dilation = self.ple_embedding.ngram_size
        self.short_conv_state_len = (
            self.conv_kernel_size - 1
        ) * self.short_conv_dilation
        self.conv_channels = self.hc_hidden_size
        self.key_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.conv_channels,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.key_proj",
        )
        self.value_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.value_proj",
        )
        norm_hidden = self.hc_hidden_size
        norm_group = self.hidden_size
        self.norm_key = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.norm_query = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.norm_conv = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_channels,
            out_channels=self.conv_channels,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_channels,
            padding=(self.conv_kernel_size - 1) * self.short_conv_dilation,
            dilation=self.short_conv_dilation,
            bias=False,
        )
        nn.init.zeros_(self.conv1d.weight)
        self._prefetch_stream = (
            torch.cuda.Stream() if config.ple_offload_embedding else None
        )
        self._graph_prefetch_buffers = {}
        self._eager_prefetch_buffer = None
        self._prefetch_state = None
        # formhp-holder2-1029 STAGE DROP: the grow-only eager buffer goes at the Form B room's give-back after the last long
        # prefill (formhp_arena_regrow.drop_prefill_stages, FLLIPER_FORMHP_PF_STAGE_DROP)
        try:
            from flliper.srt.formhp_arena_regrow import register_stage_owner

            register_stage_owner(self)
        except Exception:  # noqa: BLE001 -- the buffer then stays for the boot (today's behaviour)
            pass
        # formhp-plepeak-1028: ``forward`` runs ``_forward_lowpeak`` (FLLIPER_FORMHP_PLE_LOWPEAK, default ON)
        self.ple_lowpeak = bool(envs.FLLIPER_FORMHP_PLE_LOWPEAK.get())

    def _apply_ple_norm(self, norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
        y = norm(x.flatten(-2, -1))
        return y.unflatten(-1, (self.hc_count, self.hidden_size))

    def _short_conv(
        self,
        x: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
    ) -> torch.Tensor:
        # formhp-plepeak-1028: ``x`` may come as a one-element list -- the caller (``_forward_lowpeak``) handed over its only
        # reference, so the input is released as soon as the conv input is built (padded path: after the cat; packed path:
        # after ``_ple_short_conv_packed`` copied it into the packed layout). A plain tensor stays held by its caller as before.
        hand = None
        if isinstance(x, list):
            hand = x
            x = hand.pop()
        if x.shape[0] == 0:
            return x
        pool = get_req_to_token_pool()
        conv_state = pool.short_conv_layer_cache(self.layer_id)

        if batch.use_decode_fast_path:
            # With row_width=1 the padded/transpose path is x.unsqueeze(-1),
            # and each state boundary is a one-column shift; conv and SiLU stay native.
            from flliper.kernels.ops.qwen4_ple import (
                can_fuse_qwen4_short_conv_state,
                fused_qwen4_short_conv_state,
            )

            fused_state = can_fuse_qwen4_short_conv_state(
                conv_state, batch.state_indices, x
            )
            if fused_state:
                conv_input = fused_qwen4_short_conv_state(
                    conv_state, batch.state_indices, x
                )
            else:
                state = conv_state.index_select(0, batch.state_indices).to(
                    dtype=x.dtype
                )
                conv_input = torch.cat([state, x.unsqueeze(-1)], dim=-1)
            conv_output = F.conv1d(
                conv_input,
                self.conv1d.weight.to(dtype=x.dtype),
                bias=None,
                dilation=self.short_conv_dilation,
                groups=self.conv_channels,
            ).squeeze(-1)
            next_state = conv_input[:, :, batch.row_width :]
            if not fused_state:
                conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)

            track = _ple_track_targets(forward_batch, batch)
            if track is not None:
                track_indices, _ = track
                conv_state[track_indices] = next_state.to(dtype=conv_state.dtype)
            return F.silu(conv_output)

        state = conv_state.index_select(0, batch.state_indices).to(dtype=x.dtype)
        # formhp-pleconv-1028 (formb126 OOM 28.10.): a multi-request extend runs packed, never padded to the
        # longest request (``_ple_short_conv_packed``); the verify keeps its fixed-stride layout (its intermediate cache is
        # [bs, row_width]), and a batch whose CPU lengths do not cover the rows exactly (padding rows) keeps the padded one
        lens_cpu = getattr(forward_batch, "extend_seq_lens_cpu", None)
        if (
            batch.lengths.shape[0] > 1
            and not batch.mode.is_target_verify()
            and not batch.mode.is_decode()
            and lens_cpu is not None
            and len(lens_cpu) == batch.lengths.shape[0]
            and int(sum(int(n) for n in lens_cpu)) == x.shape[0]
        ):
            if hand is not None:
                hand.append(x)
                del x
                return self._short_conv_packed(hand, state, conv_state, forward_batch, batch)
            return self._short_conv_packed(x, state, conv_state, forward_batch, batch)
        # formhp-dense-1026 (formb25 OOM 26.10., F.conv1d asked 140 MiB at the 16384-row chunk): the extend path held padded_seq, conv_input,
        # conv_output, the gathered rows and the silu result at once -- 5 x [rows, 10240] bf16 = 100 KiB per row. One request (the common prefill: the
        # padded layout IS x) takes x as a view instead of the zero-padded copy, padded_seq is dropped as soon as conv_input exists, conv_input as soon
        # as the state windows are gathered, and the silu runs in place on the gathered rows: 2 copies alive at the peak beside x, which the caller holds throughout (3 with x:
        # ple_short_conv_transient_mib, formhp-hcpeak-1028). formhp-plepeak-1028: a handed-over x is released right after the cat (``del x`` below;
        # with a plain tensor the caller still holds it and the del frees nothing), so the conv's own two copies are the peak beside the caller's
        # gated_value.
        x_dtype, x_device = x.dtype, x.device
        if batch.lengths.shape[0] == 1 and batch.row_width == x.shape[0]:
            padded_seq = x.unsqueeze(0)
        else:
            padded_seq = x.new_zeros(
                (batch.lengths.shape[0], batch.row_width, self.conv_channels)
            )
            padded_seq[batch.req_indices, batch.token_offsets] = x
        conv_input = torch.cat([state, padded_seq.transpose(1, 2)], dim=-1)
        del padded_seq
        del x  # formhp-plepeak-1028: from here on only x's dtype / device are read
        conv_output = F.conv1d(
            conv_input,
            self.conv1d.weight.to(dtype=x_dtype),
            bias=None,
            dilation=self.short_conv_dilation,
            groups=self.conv_channels,
        ).transpose(1, 2)

        if batch.mode.is_target_verify():
            intermediate_cache = pool.short_conv_layer_intermediate_cache(self.layer_id)
            if intermediate_cache is not None:
                if self.short_conv_state_len:
                    intermediate_state = (
                        conv_input.unfold(2, self.short_conv_state_len, 1)[
                            :, :, 1 : batch.row_width + 1
                        ]
                        .permute(0, 2, 1, 3)
                        .contiguous()
                    )
                else:
                    intermediate_state = torch.empty(
                        (
                            batch.lengths.shape[0],
                            batch.row_width,
                            self.conv_channels,
                            0,
                        ),
                        dtype=x_dtype,
                        device=x_device,
                    )
                valid_steps = batch.valid_tokens.reshape(
                    batch.lengths.shape[0], batch.row_width, 1, 1
                )
                intermediate_state = torch.where(
                    valid_steps,
                    intermediate_state,
                    torch.zeros_like(intermediate_state),
                )
                intermediate_cache[: batch.lengths.shape[0], : batch.row_width].copy_(
                    intermediate_state.to(dtype=intermediate_cache.dtype)
                )
        else:
            state_cols = torch.arange(
                self.short_conv_state_len, device=x_device, dtype=torch.long
            )

            def _gather_at(offsets: torch.Tensor) -> torch.Tensor:
                return conv_input.gather(
                    2,
                    (offsets.unsqueeze(1) + state_cols.unsqueeze(0))
                    .unsqueeze(1)
                    .expand(-1, self.conv_channels, -1),
                )

            next_state = _gather_at(batch.lengths)
            conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)

            # Same boundary mamba uses, into the slot the radix tree reads.
            track = _ple_track_targets(forward_batch, batch)
            if track is not None:
                track_indices, track_offsets = track
                conv_state[track_indices] = _gather_at(track_offsets).to(
                    dtype=conv_state.dtype
                )
            # TURN ANCHOR: the second track's window, same gather (registered
            # as required whether or not the default track ran)
            turn = _ple_turn_rows(forward_batch, "ple_conv")
            if turn is not None:
                conv_state[turn.dst_phys] = (
                    conv_input.index_select(0, turn.rows_dev)
                    .gather(
                        2,
                        (turn.offsets_dev.unsqueeze(1) + state_cols.unsqueeze(0))
                        .unsqueeze(1)
                        .expand(-1, self.conv_channels, -1),
                    )
                    .to(dtype=conv_state.dtype)
                )
                turn.done.add("ple_conv")
            del conv_input  # the state windows are out; only conv_output is read from here on

        rows_out = conv_output[batch.req_indices, batch.token_offsets]
        del conv_output
        return F.silu(rows_out, inplace=True)

    def _short_conv_packed(
        self,
        x: torch.Tensor,
        state: torch.Tensor,
        conv_state: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
    ) -> torch.Tensor:
        """formhp-pleconv-1028: the multi-request extend of ``_short_conv`` on the packed layout (``_ple_short_conv_packed``);
        writes the same next state, track snapshot and turn-anchor window in the same order as the padded path."""
        track = _ple_track_targets(forward_batch, batch)
        turn = _ple_turn_rows(forward_batch, "ple_conv")
        asks = [(None, batch.lengths)]
        if track is not None:
            asks.append((None, track[1]))
        if turn is not None:
            asks.append((turn.rows_dev, turn.offsets_dev))
        # formhp-plepeak-1028: ``x`` may be the caller's one-element hand-over list; it goes on to ``_ple_short_conv_packed`` as is
        dtype = (x[0] if isinstance(x, list) else x).dtype
        rows_out, wins = _ple_short_conv_packed(
            x,
            state,
            self.conv1d.weight.to(dtype=dtype),
            self.short_conv_dilation,
            self.short_conv_state_len,
            batch.lengths,
            batch.req_indices,
            batch.token_offsets,
            asks,
        )
        conv_state[batch.state_indices] = wins[0].to(dtype=conv_state.dtype)
        k = 1
        if track is not None:
            conv_state[track[0]] = wins[k].to(dtype=conv_state.dtype)
            k += 1
        if turn is not None:
            conv_state[turn.dst_phys] = wins[k].to(dtype=conv_state.dtype)
            turn.done.add("ple_conv")
        return F.silu(rows_out, inplace=True)

    def forward_idle(self, forward_batch: ForwardBatch) -> None:
        if self._prefetch_state is not None:
            self._consume_prefetched_embeddings(forward_batch)
        else:
            self.ple_embedding.forward_idle(forward_batch)

    def _allocate_prefetch_buffer(
        self, lookup_tokens: int, lookup_ids: torch.Tensor
    ) -> torch.Tensor:
        offloaded_embedding = self.ple_embedding.ngram_embedding
        return offloaded_embedding.allocate_output(
            (lookup_tokens, self.ple_embed_dim), lookup_ids.device
        )

    def _get_prefetch_buffer(
        self, lookup_tokens: int, lookup_ids: torch.Tensor
    ) -> torch.Tensor:
        if get_is_capture_mode():
            buffer = self._graph_prefetch_buffers.get(lookup_tokens)
            if buffer is None:
                buffer = self._allocate_prefetch_buffer(lookup_tokens, lookup_ids)
                self._graph_prefetch_buffers[lookup_tokens] = buffer
            return buffer

        buffer = self._eager_prefetch_buffer
        if buffer is None or buffer.shape[0] < lookup_tokens:
            buffer = self._allocate_prefetch_buffer(lookup_tokens, lookup_ids)
            self._eager_prefetch_buffer = buffer
        return buffer[:lookup_tokens]

    def start_prefetch(
        self,
        batch: Optional[_PLEBatch],
        forward_batch: ForwardBatch,
    ) -> None:
        """Gather PLE rows via UVA while the preceding decoder layer runs."""
        if self._prefetch_stream is None:
            return
        if self._prefetch_state is not None:
            raise RuntimeError("PLE prefetch state was not consumed before reuse")
        if batch is None:
            if not self.ple_embedding.gather_dp_tokens:
                return
            physical_tokens = forward_batch.input_ids.numel()
            ngram_ids = forward_batch.input_ids.new_zeros(
                (physical_tokens, self.ple_embedding.ngram_heads)
            )
        else:
            physical_tokens = batch.physical_tokens
            ngram_ids = self.ple_embedding.compute_ngram_ids(batch)

        lookup_ids, semantic_tokens = self.ple_embedding._prepare_embedding_lookup(
            ngram_ids, forward_batch, physical_tokens
        )
        lookup_tokens = lookup_ids.shape[0]
        if lookup_tokens == 0:
            return
        prefetched = self._get_prefetch_buffer(lookup_tokens, lookup_ids)
        output_view = prefetched.view(lookup_tokens, self.ple_embedding.ngram_heads, -1)
        offloaded_embedding = self.ple_embedding.ngram_embedding

        stream = self._prefetch_stream
        stream.wait_stream(torch.cuda.current_stream())
        lookup_ids.record_stream(stream)
        with torch.cuda.stream(stream):
            offloaded_embedding.gather(lookup_ids, out=output_view)
        self._prefetch_state = prefetched, semantic_tokens, physical_tokens

    def _consume_prefetched_embeddings(
        self, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if self._prefetch_state is None:
            raise RuntimeError("PLE prefetch state is missing")
        embeddings, semantic_tokens, physical_tokens = self._prefetch_state
        # fnFL2 H35: the join is timed as ``ple.wait`` (FLLIPER_DEBUG_DECODE_PLE_WAIT).
        wait_for_ple_prefetch(self._prefetch_stream)
        embeddings = self.ple_embedding.ngram_embedding.reduce(embeddings)
        embeddings = embeddings * self.ple_embedding.ngram_embedding.weight_scale
        embeddings = self.ple_embedding._finish_embedding_lookup(
            embeddings,
            semantic_tokens,
            forward_batch,
            physical_tokens,
        )
        self._prefetch_state = None
        return embeddings

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
    ) -> torch.Tensor:
        if getattr(self, "ple_lowpeak", False):
            return self._forward_lowpeak(hidden_states, forward_batch, batch)
        hidden_states = hidden_states[: batch.processed_tokens]
        if self._prefetch_state is not None:
            embeddings = self._consume_prefetched_embeddings(forward_batch)
        else:
            with ple_wait_scope():
                embeddings = self.ple_embedding(batch, forward_batch)
        key, _ = self.key_proj(embeddings)
        value, _ = self.value_proj(embeddings)
        token_count = hidden_states.shape[0]
        hidden_size = self.hidden_size
        hc_count = self.hc_count
        if hidden_states.shape[-1] != hc_count * hidden_size:
            raise RuntimeError(
                "PLE hidden size does not match its hyper-connection layout: "
                f"expected {hc_count * hidden_size}, got {hidden_states.shape[-1]}"
            )
        key = key.reshape(token_count, hc_count, hidden_size)
        query = hidden_states.reshape(token_count, hc_count, hidden_size)
        key_normed = self._apply_ple_norm(self.norm_key, key)
        query_normed = self._apply_ple_norm(self.norm_query, query)
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True)
        gate = gate / math.sqrt(hidden_size)
        fused_gate_value = False
        if batch.use_decode_fast_path:
            from flliper.kernels.ops.qwen4_ple import (
                can_fuse_qwen4_gate_value,
                fused_qwen4_gate_value,
            )

            fused_gate_value = can_fuse_qwen4_gate_value(gate, value)
        if fused_gate_value:
            gated_value = fused_qwen4_gate_value(gate, value)
        else:
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gate = torch.sigmoid(gate)
            gated_value = gate * value.unsqueeze(-2)
        gated_value_normed = self._apply_ple_norm(self.norm_conv, gated_value)
        gated_value = gated_value.flatten(-2)
        gated_value_normed = gated_value_normed.flatten(-2)
        conv_output = self._short_conv(
            gated_value_normed,
            forward_batch,
            batch,
        )
        output = gated_value + conv_output
        if not batch.use_decode_fast_path:
            output = torch.where(
                batch.valid_tokens.unsqueeze(-1),
                output,
                torch.zeros_like(output),
            )
        return _pad_token_rows(output, batch.physical_tokens)

    def _forward_lowpeak(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
    ) -> torch.Tensor:
        """formhp-plepeak-1028 (FLLIPER_FORMHP_PLE_LOWPEAK, default ON): ``forward`` with the same operations in the same order on
        the same values -- bit-identical -- but without holding every intermediate until the return.

        ``forward`` keeps its locals to the end of the frame: at the final ``torch.where`` embeddings, key, value, key_normed,
        query_normed, gated_value, gated_value_normed, the conv output, the sum, its ``zeros_like`` and the ``where`` result are alive
        together: 9.5 x [rows, hc*hidden] bf16 MEASURED (U = 20 KiB per row at 4 x 2560 -> 190 KiB per row; CPU harness,
        test_ple_layer_lowpeak_1028.py). Here:

        * every intermediate is dropped after its last read (embeddings after the projections, key after its norm, the gate
          product's operands after the sum, gate / value after the gated value);
        * the gate product is written into key_normed (``mul_``: the same elementwise kernel, the same rounding, then the same
          reduction over the same layout);
        * gated_value_normed is HANDED OVER to ``_short_conv`` as a one-element list, so the conv releases it once its own input
          is built instead of the caller's frame holding it through the conv;
        * the conv output is added into gated_value (``add_``) and the invalid rows are zeroed in place (``masked_fill_`` writes
          +0.0 exactly where ``where`` took the ``zeros_like`` +0.0 and leaves every other element's bits untouched).

        Every in-place target is a tensor THIS forward created (key_normed: a norm output; gated_value: the gate x value product
        or the fused kernel's ``torch.empty``) -- never the hidden states (a view of the caller's buffer), the prefetch buffer,
        the conv state or any graph input, so CUDA-graph capture (decode fast path) records the same reads of its inputs.
        Peak: 3 U (the short conv's two copies beside gated_value; before it 2.25 U = key_normed + query_normed + value), MEASURED
        3.00-3.02 U = 60.0-60.3 KiB per row at 4096 / 16384 rows, one request and packed --
        ``hc_mix_transient.ple_short_conv_peak_bytes_per_row`` books it."""
        hidden_states = hidden_states[: batch.processed_tokens]
        if self._prefetch_state is not None:
            embeddings = self._consume_prefetched_embeddings(forward_batch)
        else:
            with ple_wait_scope():
                embeddings = self.ple_embedding(batch, forward_batch)
        key, _ = self.key_proj(embeddings)
        value, _ = self.value_proj(embeddings)
        del embeddings
        token_count = hidden_states.shape[0]
        hidden_size = self.hidden_size
        hc_count = self.hc_count
        if hidden_states.shape[-1] != hc_count * hidden_size:
            raise RuntimeError(
                "PLE hidden size does not match its hyper-connection layout: "
                f"expected {hc_count * hidden_size}, got {hidden_states.shape[-1]}"
            )
        key_normed = self._apply_ple_norm(
            self.norm_key, key.reshape(token_count, hc_count, hidden_size)
        )
        del key
        query_normed = self._apply_ple_norm(
            self.norm_query, hidden_states.reshape(token_count, hc_count, hidden_size)
        )
        del hidden_states
        # (key_normed * query_normed) written into key_normed (a norm output of this forward), then the same sum
        gate = key_normed.mul_(query_normed).sum(dim=-1, keepdim=True)
        del key_normed, query_normed
        gate = gate / math.sqrt(hidden_size)
        fused_gate_value = False
        if batch.use_decode_fast_path:
            from flliper.kernels.ops.qwen4_ple import (
                can_fuse_qwen4_gate_value,
                fused_qwen4_gate_value,
            )

            fused_gate_value = can_fuse_qwen4_gate_value(gate, value)
        if fused_gate_value:
            gated_value = fused_qwen4_gate_value(gate, value)
        else:
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gate = torch.sigmoid(gate)
            gated_value = gate * value.unsqueeze(-2)
        del gate, value
        hand = [self._apply_ple_norm(self.norm_conv, gated_value).flatten(-2)]
        gated_value = gated_value.flatten(-2)
        conv_output = self._short_conv(hand, forward_batch, batch)
        del hand
        if (
            conv_output.dtype == gated_value.dtype
            and conv_output.shape == gated_value.shape
        ):
            output = gated_value.add_(conv_output)
        else:  # never on this model (same dtype, same rows); out of place keeps the old promotion / broadcast
            output = gated_value + conv_output
        del gated_value, conv_output
        if not batch.use_decode_fast_path:
            output.masked_fill_(batch.valid_tokens.unsqueeze(-1).logical_not(), 0)
        return _pad_token_rows(output, batch.physical_tokens)


class Qwen4ExpLayerExtensionMixin:
    #: block kind named in FORMHP-DENSECLOCK ("gdn" / "attn" on the decoder classes below)
    DENSE_KIND = "layer"

    def _init_qwen4_exp_layer_extensions(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.ple = None

        for attr_name in (
            "input_layernorm",
            "post_attention_layernorm",
            "layer_communicator",
        ):
            if hasattr(self, attr_name):
                delattr(self, attr_name)

        if (layer_id + 1) in config.ple_layer_ids:
            ple_layer_ids_sorted = sorted(set(config.ple_layer_ids))
            ple_layer_index = {
                abs_id: index for index, abs_id in enumerate(ple_layer_ids_sorted)
            }[layer_id + 1]
            # Strip the block-type segment like the dense mlp (PLE is attn's sibling);
            # else the quant prefix misses the ckpt skip-list -> NaN.
            ple_prefix = prefix.replace(".linear_attn", "").replace(".self_attn", "")
            # FORM A (F3, construction half): a worker holds experts and
            # nothing else, so the PLE is never built there -- which is what
            # actually keeps its parameters off the card. Inert on a classic
            # boot (skip_on_worker returns None when no role plan is
            # installed), so the default path constructs exactly as before.
            # formhp-pf2b-runner-1108 S1f: the constructor rides the worker's StageShell (built only for a prefill stage episode)
            def _ple():
                return Qwen4ExpPLELayer(
                    config,
                    quant_config=quant_config,
                    prefix=f"{ple_prefix}.ple" if ple_prefix else "ple",
                    layer_id=layer_id,
                    ple_layer_index=ple_layer_index,
                )

            _ple_ph = skip_on_worker("ple", ple_prefix, build=_ple, owner=self, attr="ple")
            self.ple = _ple_ph if _ple_ph is not None else _ple()

        hc_config = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        # Task #46 (19.09.): the mixers may stay INT8 (FLLIPER_HC_MIXER_INT8);
        # the prefix is the checkpoint name, which the CT config lists verbatim.
        hc_prefix = prefix.replace(".linear_attn", "").replace(".self_attn", "")
        # FORM A (F3): the two hyper-connection mixers are the largest
        # single post a worker carries for nothing -- they are NOT sharded
        # (layers/hyperconnection.py builds plain nn.Linear), so every rank
        # holds them in full: 0.63 GiB per rank in INT8, 1.19 in BF16
        # (measured, boot fn8ah). Skipping their construction is where that
        # VRAM actually comes back.
        # formhp-pf2b-runner-1108 S1f: the HC mixers are unsharded -- the stage build uses the same constructor (StageShell build)
        def _hc(which):
            return GatedResidual(
                hc_config,
                use_mix=True,
                use_combine=True,
                quant_config=quant_config,
                prefix=f"{hc_prefix}.{which}_hyper_connection" if hc_prefix else f"{which}_hyper_connection",
            )

        _attn_hc_ph = skip_on_worker("hyper_connection", f"{hc_prefix}.attn", build=lambda: _hc("attn"), owner=self, attr="attn_hyper_connection")
        self.attn_hyper_connection = _attn_hc_ph if _attn_hc_ph is not None else _hc("attn")
        _mlp_hc_ph = skip_on_worker("hyper_connection", f"{hc_prefix}.mlp", build=lambda: _hc("mlp"), owner=self, attr="mlp_hyper_connection")
        self.mlp_hyper_connection = _mlp_hc_ph if _mlp_hc_ph is not None else _hc("mlp")

    def _prepare_qwen4_exp_attn(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        *,
        ple_batch: Optional[_PLEBatch],
    ):
        # FORMHP-DENSECLOCK (formhp_denseclock.py): opens this layer's sub-block timeline in the captured verify graph (no-op otherwise)
        dense_mark("in", getattr(self, "layer_id", None), self.DENSE_KIND)
        # formhp-hcread-1026: the previous layer's MLP combine may arrive NOT applied (``residual`` = HcPending): the fused read folds it,
        # every other path applies it first (the PLE layer, a read that does not serve)
        from flliper.srt.layers.hc_read_fused import HcPending

        pending = residual if isinstance(residual, HcPending) else None
        if pending is not None:
            residual = None
        hc_dim = self.hc_count * self.hidden_size
        if pending is not None and (self.ple is not None or hidden_states.shape[-1] != hc_dim):
            hidden_states, pending = pending.apply(hidden_states), None
        if hidden_states.shape[-1] != hc_dim:
            assert hidden_states.shape[-1] == self.hidden_size
            hidden_states = torch.cat(
                [hidden_states for _ in range(self.hc_count)], dim=-1
            )

        if self.ple is not None:
            fwd_mark("other")
            if ple_batch is None:
                if not _get_ple_forward_mode(forward_batch).is_idle():
                    raise RuntimeError(
                        "non-idle Qwen4 PLE forward is missing its batch"
                    )
                self.ple.forward_idle(forward_batch)
            else:
                ple_query = (
                    hidden_states if residual is None else hidden_states + residual
                )
                if isinstance(ple_batch, _pfgraph.PfPleRef):
                    # formhp-pfgraph-1026: the PLE layer is an eager break on the live rows of a captured prefill chunk
                    hidden_states = hidden_states + _pfgraph.ple_break(
                        self.ple, ple_batch, ple_query
                    )
                else:
                    hidden_states = hidden_states + self.ple(
                        ple_query, forward_batch, ple_batch
                    )
            fwd_mark("ple")

        hidden_states, residual = self.attn_hyper_connection.read(hidden_states, pending)
        fwd_mark("hc")
        dense_mark("hc_attn")
        return hidden_states, residual

    def _prepare_qwen4_exp_mlp(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ):
        # fnFL2 H20: the segment ending here is the attention block's output
        # side -- o_proj / GDN norm + out_proj, the output gate.
        fwd_mark("dense")
        dense_mark("block")
        # FORM A (F12): see LinearBase.reduce -- unsharded dense means no
        # attn-TP partial to all-reduce.
        if not forward_batch.forward_mode.is_idle() and not form_a_dense_is_unsharded():
            hidden_states = attn_tp_all_reduce(hidden_states)
        from flliper.srt.layers.hc_read_fused import HcPending, HcReadRes

        if isinstance(residual, HcReadRes) and hidden_states.dim() == 2:
            # formhp-hcread-1026: the attention combine folds into the FFN read (router, top-k and the shared gate with it)
            pend = HcPending(hidden_states.contiguous(), residual.inj, residual.own)
            hidden_states, residual = self.mlp_hyper_connection.read(residual.x, pend, moe=getattr(self, "mlp", None))
        else:
            hidden_states = self.attn_hyper_connection.combine(hidden_states, residual)
            dense_mark("~combine")  # FORMHP-DENSECLOCK-FINE: the attention combine ends here, the MLP mix follows
            hidden_states, residual = self.mlp_hyper_connection.mix(hidden_states)
        fwd_mark("hc")
        dense_mark("hc_mlp")
        return hidden_states, residual

    def _qwen4_exp_use_dp_moe_gather(self) -> bool:
        return get_attention_dp_size() > 1 and get_moe_a2a_backend().is_none()

    def _qwen4_exp_use_attn_tp_a2a_scatter(self) -> bool:
        return get_parallel().attn_tp_size > 1 and not get_moe_a2a_backend().is_none()

    def _run_qwen4_exp_mlp(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if not self.config.num_experts:
            return self.mlp(hidden_states)

        use_dp_moe_gather = self._qwen4_exp_use_dp_moe_gather()
        use_attn_tp_a2a_scatter = self._qwen4_exp_use_attn_tp_a2a_scatter()

        if use_dp_moe_gather:
            hidden_states, local_hidden_states = (
                get_global_dp_buffer(get_tp_group()),
                hidden_states,
            )
            dp_gather_replicate(hidden_states, local_hidden_states, forward_batch)
        elif hidden_states.shape[0] == 0 and get_moe_a2a_backend().is_none():
            # Only safe to short-circuit an empty batch when the MoE holds no collective;
            # under deepep an idle DP rank must still join dispatch/combine or peers hang.
            return hidden_states

        attn_tp_chunks = None
        if use_attn_tp_a2a_scatter:
            attn_tp_size = get_parallel().attn_tp_size
            attn_tp_chunks = list(hidden_states.tensor_split(attn_tp_size))
            hidden_states = attn_tp_chunks[get_parallel().attn_tp_rank].contiguous()

        # FORM A (slice 6a): this is where the host hands the MoE input to
        # the ranks that have no dense chain to compute it with. On a
        # classic boot every rank produced the identical value itself (the
        # dense path ends in an all-reduce), so no carrier is needed and
        # this call is skipped entirely. Under Form A the value exists on
        # ONE card and the workers contribute zeros to the same collective,
        # which makes it a broadcast without a new transport.
        # form_a_worker_forward's docstring carries the count correction
        # this implies (96 collectives per round, not 48).
        # fnFA11 (20.09.): NOT for the solo MTP draft. The draft is the
        # host's alone (--speculative-draft-placement solo) with every expert
        # resident there (FLLIPER_MOE_OFFLOAD_EXCLUDE_DRAFT); the workers run
        # no draft forward at all, so a carrier collective here has no
        # second participant -- fnFA11 died in exactly that all-reduce.
        # FORM B (WP11, nf-formb-design-1025.md 3.1): the carrier all-reduce goes.
        # The router runs here on the host, the rows + ids + weights are PUT to
        # the expert peers and the partials come back through flags -- zero
        # collectives. Same exclusion as above: the solo draft is the host's
        # alone and keeps its all-resident experts and the plain block call.
        formhp_on = formhp_active() and not getattr(self, "is_nextn", False)
        if (
            form_a_dense_is_unsharded()
            and not getattr(self, "is_nextn", False)
            and not formhp_on
        ):
            hidden_states = publish_moe_input(hidden_states)

        mlp_in = hidden_states if _nan_guard_on() else None
        if mlp_in is not None:
            # formhp-nanlong-1104: the MoE INPUT checked too (lagged like mlp_out) -- the first non-finite tensor of a forward then
            # says expert (mlp_out of a layer whose input was finite) or upstream (attention / GDN / KV state), also when the hit is
            # read lagged and the discriminator below never sees the live tensors (230bn: layers 43 / 44 read lagged)
            _nan_check("mlp_in", mlp_in, getattr(self, "layer_id", None), forward_batch)
        # Form B WP16: tell the MoE layers below whether this forward is a prefill
        # chunk (the forward mode is known here and nowhere deeper); decode and
        # verify read DECODE and keep the Marlin W4A16 path. The scope wraps BOTH
        # branches: under Form B the host-tier experts run inside formhp_host_mlp
        # (which also marks mlp.experts with formhp_host_tier = True for the
        # WP16 prefill hook).
        with host_prefill_phase_scope(forward_batch.forward_mode):
            if formhp_on:
                hidden_states = formhp_host_mlp(
                    self.mlp,
                    hidden_states,
                    forward_batch,
                    getattr(self, "layer_id", getattr(self.mlp, "layer_id", None)),
                )
            else:
                hidden_states = self.mlp(hidden_states, forward_batch)
        # fnFL2 H20: the routed experts' tail (top-k combine, shared add).
        fwd_mark("moe_apply")

        # Task #49 (19.09.): FLLIPER_NAN_GUARD=1 names the first layer whose
        # MoE output stops being finite (the '!!!' = token-0 answers at 259k);
        # on a hit the discriminator says input / transient / persistent.
        if _nan_guard_on():
            ok = _nan_check("mlp_out", hidden_states, getattr(self, "layer_id", None), forward_batch)
            if not ok:
                _nan_discriminate(self, mlp_in, hidden_states, forward_batch)

        if use_dp_moe_gather:
            hidden_states, global_hidden_states = (
                get_local_dp_buffer(get_tp_group()),
                hidden_states,
            )
            if should_use_dp_reduce_scatterv():
                get_tp_group().reduce_scatterv(
                    global_hidden_states,
                    output=hidden_states,
                    sizes=get_dp_global_num_tokens(),
                )
            else:
                dp_scatter(hidden_states, global_hidden_states, forward_batch)
        elif use_attn_tp_a2a_scatter and not form_a_dense_is_unsharded():
            # FORM A (F12): nothing to gather -- this rank produced every
            # q packet itself.
            assert attn_tp_chunks is not None
            gathered = [torch.empty_like(t) for t in attn_tp_chunks]
            attn_tp_all_gather(gathered, hidden_states.contiguous())
            hidden_states = torch.cat(gathered)

        return hidden_states

    def _postprocess_qwen4_exp_layer(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ):
        from flliper.srt.layers.hc_read_fused import HcPending, HcReadRes

        if isinstance(residual, HcReadRes) and hidden_states.dim() == 2 and hidden_states.shape[0] == residual.x.shape[0]:
            # formhp-hcread-1026: the MLP combine is NOT applied here -- it travels as the next layer's ``residual`` (HcPending) and folds
            # into that layer's attention read; Qwen4ExpModel.forward applies it where nothing reads it (last layer, captures, PLE)
            dense_mark("hc_comb")
            return residual.x, HcPending(hidden_states.contiguous(), residual.inj, residual.own)
        hidden_states = self.mlp_hyper_connection.combine(hidden_states, residual)
        fwd_mark("hc")
        dense_mark("hc_comb")
        return hidden_states, None


class Qwen4ExpLinearDecoderLayer(
    Qwen4ExpLayerExtensionMixin, Qwen3_5LinearDecoderLayer
):
    DENSE_KIND = "gdn"
    L2PF_MID = True  # qwen-v100-1223: the GDN block calls formhp_l2pf.mid between its projections and its core (models/qwen3_5.py)

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:
        super().__init__(config, layer_id, quant_config, prefix, alt_stream, is_nextn)
        self.is_nextn = bool(is_nextn)
        dense_prompt.mark(getattr(self.linear_attn, "in_proj_qkvz", None), getattr(self.linear_attn, "out_proj", None))
        self._init_qwen4_exp_layer_extensions(config, layer_id, quant_config, prefix)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        **kwargs,
    ):
        forward_batch = kwargs.get("forward_batch", None)

        hidden_states, residual = self._prepare_qwen4_exp_attn(
            hidden_states,
            residual,
            forward_batch,
            ple_batch=kwargs.get("ple_batch"),
        )

        if not forward_batch.forward_mode.is_idle():
            hidden_states = self.linear_attn(hidden_states, forward_batch)

        hidden_states, residual = self._prepare_qwen4_exp_mlp(
            hidden_states, residual, forward_batch
        )
        hidden_states = self._run_qwen4_exp_mlp(hidden_states, forward_batch)
        return self._postprocess_qwen4_exp_layer(hidden_states, residual, forward_batch)


class Qwen4ExpAttentionDecoderLayer(
    Qwen4ExpLayerExtensionMixin, Qwen3_5AttentionDecoderLayer
):
    DENSE_KIND = "attn"
    L2PF_MID = True  # qwen-v100-1223: self_attention calls formhp_l2pf.mid between its projections and the attention

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:
        config.attn_output_gate = True
        super().__init__(config, layer_id, quant_config, prefix, alt_stream, is_nextn)
        self.is_nextn = bool(is_nextn)
        dense_prompt.mark(getattr(self, "qkv_proj", None), getattr(self, "o_proj", None))
        from flliper.srt.layers.attention.qsa.config import is_qwen_qsa
        from flliper.srt.layers.attention.qsa.glue import build_qsa_indexer

        self.is_qsa = is_qwen_qsa(config)
        # FORM A (F3): the QSA indexer is part of the attention host's
        # attention -- it selects the sparse rows for it. A worker runs no
        # attention at all, so it builds none.
        # formhp-pf2b-runner-1108 S1f: the indexer's constructor rides the worker's StageShell (unsharded: the same arguments)
        def _indexer():
            return build_qsa_indexer(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=f"{prefix}.indexer" if prefix else "indexer",
                rotary_emb=self.rotary_emb,
            )

        _idx_ph = skip_on_worker("self_attn", f"{prefix}.indexer", build=_indexer, owner=self, attr="indexer")
        if self.is_qsa and _idx_ph is not None:
            self.indexer = _idx_ph
        elif self.is_qsa:
            self.indexer = _indexer()
        self._init_qwen4_exp_layer_extensions(config, layer_id, quant_config, prefix)

    def _compute_qsa_topk_indices(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        from flliper.srt.layers.attention.qsa.glue import (
            get_qsa_indexer_metadata,
            resolve_qsa_sparse_backend,
        )

        # fnFL2 H20: q/k/v projection, q/k norm and rope end here.
        fwd_mark("dense")
        backend = get_attn_backend()
        sparse_backend = resolve_qsa_sparse_backend(backend)
        should_reuse = getattr(sparse_backend, "should_reuse_mtp_sparse_indices", None)
        if should_reuse is not None and should_reuse(forward_batch):
            # MTP decode steps reuse the draft-extend's target-aligned
            # selection; the indexer never runs inside the decode graph.
            return sparse_backend.lookup_mtp_sparse_indices(
                forward_batch, self.layer_id
            )
        indexer_metadata = get_qsa_indexer_metadata(
            backend, self.layer_id, forward_batch
        )
        topk_indices = self.indexer(
            hidden_states,
            positions,
            forward_batch,
            indexer_metadata,
        )
        should_capture = getattr(
            sparse_backend, "should_capture_mtp_sparse_indices", None
        )
        if should_capture is not None and should_capture(forward_batch):
            sparse_backend.capture_mtp_sparse_indices(
                topk_indices, forward_batch, self.layer_id, metadata=indexer_metadata
            )
        fwd_mark("qsa_idx")
        return topk_indices

    def mtp_ring_rows(self, positions: torch.Tensor, fused: torch.Tensor, forward_batch: ForwardBatch) -> Tuple[torch.Tensor, torch.Tensor]:
        """qwen-mtp-1224 (FORMHP-MTP-PREFILL): the K/V cells [rows, kv heads, head dim] of prompt rows from their fused input, and nothing
        else of the layer -- the attention's hyper-connection read, the K/V projection, norm and rope, as :meth:`forward` makes them."""
        hidden_states, _residual = self._prepare_qwen4_exp_attn(fused, None, forward_batch, ple_batch=None)
        k, v = self._prepare_kv_alone(positions, hidden_states)
        shape = (hidden_states.shape[0], self.num_kv_heads, self.head_dim)
        return k.reshape(shape), v.reshape(shape)

    def _self_attention_mtp_ring(self, positions, hidden_states, forward_batch, ring_mod) -> torch.Tensor:
        """D4-M2a (formhp-mtpring-1104, FLLIPER_FORMHP_MTP_RING): the MTP draft layer's attention on its own ring -- K/V cells written
        to the int8-g64 ring, dense window attention over it (fp16 tensor cores, fp32 accumulation), no draft KV pool, no QSA indexer
        (Basalt mtp.hpp:14-16). Gate and o_proj as in :meth:`self_attention`. Draft numerics only: the verify decides every token."""
        q, k, v, gate = self._prepare_qkv_gate(positions=positions, hidden_states=hidden_states, forward_batch=forward_batch)
        attn_output = ring_mod.attend(q, k, v, positions, forward_batch, self.num_heads, self.num_kv_heads, self.head_dim,
                                      getattr(self, "scaling", None))
        if gate is not None:
            if attn_output.is_cuda:
                attn_output = fused_sigmoid_mul(attn_output, gate, inplace=True)
            else:
                gate = gate.reshape(gate.shape[0], -1) if gate.ndim == 3 else gate
                attn_output = attn_output * torch.sigmoid(gate)
        output, _ = self.o_proj(attn_output)
        return output

    def self_attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if self.is_nextn:
            # D4-M2a: the MTP draft layer runs on its ring when the Form B host's NEXTN worker installed one (else: unchanged)
            from flliper.srt.speculative import formhp_mtp_ring as _mring

            if _mring.active() is not None:
                return self._self_attention_mtp_ring(positions, hidden_states, forward_batch, _mring)
        _pf = _pfgraph.active()
        overlap_indexer = (
            self.is_qsa
            and not _pf
            and self.alt_stream is not None
            and get_is_capture_mode()
            and hidden_states.shape[0] < _QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD
            and _qsa_indexer_overlap_on()
        )
        attention_kwargs = {}
        if overlap_indexer:
            # Safe to overlap: the indexer reads only hidden_states/positions,
            # and writes QSA-private pool buffers.
            current_stream = torch.cuda.current_stream()
            branch = _branch_beside.stream(self, hidden_states)  # qwen-v100-1223 (FORMHP-QSA-BESIDE): goes in front of the chain; else alt_stream
            branch.wait_stream(current_stream)

        with _branch_beside.projections(overlap_indexer):
            q, k, v, gate = self._prepare_qkv_gate(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )
        dense_mark("~qkv")  # FORMHP-DENSECLOCK-FINE: q/k/v(+gate) projection, q/k norm, rope

        if overlap_indexer:
            with torch.cuda.stream(branch):
                topk_indices = self._compute_qsa_topk_indices(
                    hidden_states, positions, forward_batch
                )
            current_stream.wait_stream(branch)
            # Allocated on the branch, consumed by attention on the current
            # stream; tell the caching allocator before the branch is reused.
            topk_indices.record_stream(current_stream)
            attention_kwargs["topk_indices"] = topk_indices
            dense_mark("~indexer_join")  # the side-stream indexer joined (its time overlaps ~qkv)
        elif self.is_qsa and _pf:
            # formhp-pfgraph-1026: the indexer reads the live batch's metadata (prefix, compression rows): an eager break
            attention_kwargs["topk_indices"] = _pfgraph.qsa_topk_break(
                self, hidden_states, positions
            )
        elif self.is_qsa:
            # formhp-qsacard-1110: CUDA-event pair around the indexer (prefill chunks >= 2048 tokens run eager here); begin() skips capture and non-extend
            # forwards, the pair is resolved by query() at the round's take (no wait)
            _qc0 = _qsacard.begin(hidden_states, forward_batch)
            attention_kwargs["topk_indices"] = self._compute_qsa_topk_indices(
                hidden_states, positions, forward_batch
            )
            _qsacard.end(_qc0)
            dense_mark("~indexer")

        _l2pf.mid(self, hidden_states)  # qwen-v100-1223 (FORMHP-L2PF): what the layer reads behind its attention, beside the attention
        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)
        dense_mark("~attn")
        if gate is not None:
            if attn_output.is_cuda:
                # The strided 3D gate view feeds the kernel directly, so the
                # gate reshape copy disappears along with the sigmoid + mul.
                attn_output = fused_sigmoid_mul(attn_output, gate, inplace=True)
            else:
                gate = gate.reshape(gate.shape[0], -1) if gate.ndim == 3 else gate
                attn_output = attn_output * torch.sigmoid(gate)
            dense_mark("~gate")  # the rest of the block segment is o_proj
        output, _ = self.o_proj(attn_output)
        _prj = _projection.runtime()
        if _prj is not None and not self.is_nextn:
            output = _prj.apply(output, self.layer_id, forward_batch)  # FORMHP-PROJECTION: the request's strength, before the residual streams
        return output

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        **kwargs: Any,
    ):
        hidden_states, residual = self._prepare_qwen4_exp_attn(
            hidden_states,
            residual,
            forward_batch,
            ple_batch=kwargs.get("ple_batch"),
        )

        if not forward_batch.forward_mode.is_idle():
            hidden_states = self.self_attention(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )

        hidden_states, residual = self._prepare_qwen4_exp_mlp(
            hidden_states, residual, forward_batch
        )
        hidden_states = self._run_qwen4_exp_mlp(hidden_states, forward_batch)
        return self._postprocess_qwen4_exp_layer(hidden_states, residual, forward_batch)


ALL_DECODER_LAYER_TYPES = {
    "attention": Qwen4ExpAttentionDecoderLayer,
    "full_attention": Qwen4ExpAttentionDecoderLayer,
    "linear_attention": Qwen4ExpLinearDecoderLayer,
}


def dflash_completed_layer_capture(
    hidden_states: torch.Tensor, hc_count: int, hidden_size: int
) -> torch.Tensor:
    """One completed decoder layer's hyper-connection stream -> draft features.

    DFlash2 (incoai/Qwen3.8-Flash-Next-DFlash2, Apache-2.0) was trained on
    COMPLETED, zero-based layer outputs AVERAGED OVER the hyper-connection
    streams -- see the repo's patches/qwen38-dflash2-capture.patch, which
    captures after the layer returns and takes ``.mean`` over the hc axis.
    That is the same plain average ``HyperConnectionBase.mix`` applies at the
    model head, so the drafter sees each capture layer under the identical
    projection the final mixer produces.

    Pure tensor math: runs on CPU, on CUDA graphs, and on 0-token idle
    forwards (the mean of no rows is no rows).
    """
    if hidden_states.shape[-1] != hc_count * hidden_size:
        raise RuntimeError(
            "DFlash2 capture expects the completed layer's flat hyper-connection "
            f"stream [..., {hc_count * hidden_size}], got [..., "
            f"{hidden_states.shape[-1]}]"
        )
    return hidden_states.unflatten(-1, (hc_count, hidden_size)).mean(dim=-2)


def _pfo_last_reason() -> str:
    """formhp-layerpf2-1031: the last named wavefront fallback reason (formhp_pf_overlap), for the FORMHP-LAYERPF FALLBACK line."""
    try:
        from flliper.srt import formhp_pf_overlap as _pfo

        r = _pfo.last_reason()        # (397) the LAST reason (was: the boot's most frequent one)
        if r:
            return str(r)
        c = _pfo.fallback_counts()
        return max(c, key=c.get) if c else "?"
    except Exception:  # noqa: BLE001
        return "?"


class Qwen4ExpModel(Qwen3_5ForCausalLM):
    decoder_layer_types = ALL_DECODER_LAYER_TYPES

    def _build_embed_tokens(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> nn.Module:
        # Minachist's AutoRound export packs embed_tokens (INT8 g128, group_3
        # `re:.*embed_tokens`) -- the vocab gets the quant_config only when a
        # config group NAMES it. cyankiwi (targets [Linear], embedding dense
        # and, being no Linear, absent from the ignore list) keeps the dense
        # embedding it always had; the ignore-only vocab rule would have
        # called it quantized.
        if not self.pp_group.is_first_rank:
            # WP5: like the base backbone -- only the first pipeline stage
            # embeds (the meta probe built a full embedding on every stage).
            return PPMissingLayer()
        name = add_prefix("embed_tokens", prefix)
        # FORM A (F3 / F13): the vocabulary is the host's. A worker never
        # embeds anything -- it enters the model at the MoE input of layer 0
        # and leaves at the last MoE combine.
        _emb_ph = skip_on_worker("embed_tokens", name)
        if _emb_ph is not None:
            return _emb_ph
        # fnFL2 H1b: the D drafter shares the TARGET's (INT8-packed) table;
        # its own BF16 one was never loaded and cost 1212.5 MiB of the
        # weights_draft tag (mtp_vocab_share.py). Decided in the base __init__.
        if self._defer_embed:
            return MtpEmbedDeferred()
        # #66: an MTP build hands its UNMODIFIED config in here (see
        # __init__); every other caller passes none and keeps its own.
        vocab_config = getattr(self, "_embed_quant_config", None) or quant_config
        raw = getattr(vocab_config, "config", None)
        vocab_quant = (
            vocab_config
            if isinstance(raw, dict) and vocab_named_in_targets(raw, name)
            else None
        )
        # NF-GGUF G8: a GGUF target keeps its vocabulary quantized-resident
        # (token_embd Q8_0 -> embed_tokens.qweight); see gguf_vocab_config.
        # Gated on the config class, so every other quantization takes the
        # lines above unchanged.
        if vocab_quant is None:
            vocab_quant = gguf_vocab_config(vocab_config)
        # formhp-embedhost-fix-1102: this was ``return VocabParallelEmbedding(...)`` in the committed tree -- the seam below was dead code after
        # the return, so the plan deducted the table and the host never moved it (230u/230v: OOM on card 0). The module is assigned, then
        # handed to the seam.
        # formhp-embedoffcard-1104: where the seam below will move the table to host RAM (the plan took it off the card), the module is BUILT on
        # meta -- the table is never cut on the card (it used to be cut in the ``weights`` tag pool and freed by the seam: a 1214 MiB segment that
        # stayed reserved for the whole boot). The MTP / draft builds and every other boot build as before.
        _host_seam = not str(name).startswith("mtp") and not getattr(self, "is_nextn", False)
        from flliper.srt import formhp_embed_host

        _bscope = formhp_embed_host.build_scope(name) if _host_seam else contextlib.nullcontext({"device": None})
        with _bscope as _bstate:
            _embed = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                org_num_embeddings=config.vocab_size,
                quant_config=vocab_quant,
                prefix=name,
                use_attn_tp_group=is_dp_attention_enabled(),
                # FORM A (F13): the vocab family deliberately does NOT inherit
                # the base ratio vector (distributed/utils.py:1734
                # tp_vocab_ratios, "vocab always even"), so under a Form A plan
                # the host would still hold one third of the rows and
                # all-reduce the embedding with two ranks that hold none. The
                # sharding has to fall the same way the dense sharding does
                # (F12): enable_tp=False gives tp_size=1 here -- full vocab, no
                # mask, no collective. Form B (formhp-u-1025): the same answer
                # without a role plan (peer-detached TP=1 host world) --
                # formhp_heads.vocab_is_unsharded() = F13 OR host-only heads.
                enable_tp=not vocab_is_unsharded(),
            )
        # formhp-embedhost-1102: the Form B host's TARGET table (BF16, unsharded) lives in pinned host RAM, gathered by a UVA kernel; the MTP /
        # draft builds ("mtp" prefix) and every other boot keep their module as built
        if _host_seam:
            formhp_embed_host.mark_build(_embed, _bstate)
            _embed = formhp_embed_host.maybe_install(_embed, name, tied=bool(getattr(config, "tie_word_embeddings", False)))
        return _embed

    def _build_hyper_connection_mixer(self, hc_config, quant_config=None, prefix: str = "") -> nn.Module:
        # fnFL2x21 (2026-09-23): like the vocab (first stage only), the
        # model-level mixer belongs to the LAST pipeline stage -- forward()
        # hands every other stage's stream on before `mix`. Built everywhere it
        # was a dead replica on PP0/PP1, and the flip join, which takes the
        # first stage that publishes a replicated name as its holder, moved the
        # bytes to PP0: the one stage that mixes (PP2) got nothing at a D->P
        # wake, and PP1's copy had no source at the P->D sleep (W106).
        if not self.pp_group.is_last_rank:
            return PPMissingLayer()
        # FORM A (F3): the model-level mixer, like the two per-layer ones,
        # is not sharded at all -- every rank held it in full. A worker
        # enters the model at a MoE input and never touches it.
        _mix_ph = skip_on_worker("hyper_connection", "hyper_connection_mixer")
        if _mix_ph is not None:
            return _mix_ph
        # formhp-fp8: on the Form B host the model-level mixer is part of the online-FP8 dense set like the per-layer
        # ones (built as ReplicatedLinear so the construction seam reaches it); every other boot: as before.
        from flliper.srt.layers.hyperconnection import (
            hc_mixer_ckpt_quant_config,
            hc_mixer_formhp_fp8_on,
            hc_mixer_int8_on,
        )

        # formhp-hcmix-1031 (weights as the checkpoint holds them, int8 stays int8): Minachist ships the model-level mixer
        # quantized (INT8 g64, named in the config groups) like the 96 per-layer ones. Built without a quant_config it was a BF16 module and
        # ``load_packed_hc_linear`` WIDENED the checkpoint's codes into it. Under the same condition as the per-layer mixers
        # (FLLIPER_HC_MIXER_INT8 / the Form B dense seam) and only where the checkpoint names it, it is the quantized ReplicatedLinear that
        # runs through ``_mix_quantized``; a BF16 mixer in the checkpoint (MTP head, NVFP4 / AWQ / GGUF) takes the unchanged lines below.
        mixer_name = add_prefix("hyper_connection_mixer", prefix) if prefix else "model.hyper_connection_mixer"
        mixer_qc = None
        if quant_config is not None and (hc_mixer_int8_on(quant_config) or hc_mixer_formhp_fp8_on()):
            mixer_qc = hc_mixer_ckpt_quant_config(quant_config, mixer_name)
        if mixer_qc is not None:
            return GatedResidual(hc_config, use_combine=False, quant_config=mixer_qc, prefix=mixer_name)
        if hc_mixer_formhp_fp8_on():
            return GatedResidual(hc_config, use_combine=False, prefix="model.hyper_connection_mixer")
        return GatedResidual(hc_config, use_combine=False)

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        is_nextn: bool = False,
        embed_quant_config: Optional[QuantizationConfig] = None,
    ) -> None:
        # #66 (fnFL2v67): a caller may override the config the VOCAB is built
        # under. The draft-KV producer needs that: under placement A the
        # vocab rows come from the TARGET checkpoint, and target and draft
        # disagree in opposite directions -- Minachist packs the vocab
        # (AutoRound group_3 `re:.*embed_tokens`) while the albucino MTP
        # checkpoint lists it under `ignore`. Building the draft's table from
        # the DRAFT's config therefore produced a bf16 table that no
        # `weight_packed` fits into. The producer sets this from the target
        # model before it loads (draft_kv_producer.load_resident_embedding);
        # the MTP constructor does NOT -- its own config is the draft's and
        # would be exactly the wrong one.
        # Set BEFORE super().__init__, which is what calls the builder.
        self._embed_quant_config = embed_quant_config
        super().__init__(config, quant_config, prefix, is_nextn)
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.has_ple = bool(config.ple_layer_ids)
        self.ple_ngram_size = int(config.ngram_size) if self.has_ple else None
        self.ple_ngram_eos_token_id = (
            int(config.eos_token_id) if self.ple_ngram_size is not None else None
        )
        if hasattr(self, "norm"):
            delattr(self, "norm")
        hc_config = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.hyper_connection_mixer = self._build_hyper_connection_mixer(hc_config, quant_config, prefix)
        # formhp-pfgap-1110: one row of the hyper-connection stream the layer loop carries, for the pass price's rotation term
        from flliper.srt import formhp_pf_overlap as _pfo_geom

        _pfo_geom.note_rot_geometry(self.hc_count * self.hidden_size * torch.empty((), dtype=torch.bfloat16).element_size())
        # qwen-uebertrag-1223: a pass that anchors a turn runs as ranges too -- the PLE layer writes the anchor's conv window in the range that
        # holds it (``_short_conv``), the n-gram history once behind the layers (``_commit_ple_batch``)
        _pfo_geom.note_turn_cut_kinds("ple_conv", "ple_ngram")
        from flliper.srt import formhp_pf_line as _pf_line

        _pf_line.kinds([getattr(layer, "DENSE_KIND", "-") for layer in self.layers])      # FORMHP-PFLINE: its means are taken per kind of layer
        # WP5 (PP=3 prefill): the PLE batch (n-gram hashing, prefetch, commit)
        # is only built on the stage that owns a PLE layer.
        self._stage_has_ple = self.has_ple and any(
            getattr(self.layers[i], "ple", None) is not None
            for i in range(self.start_layer, self.end_layer)
        )

    def _qwen4_layer_loop(
        self,
        hidden_states,
        residual,
        positions,
        forward_batch: ForwardBatch,
        ple_batch,
        aux_hidden_states,
        _dflash_completed,
        ple_prefetch: bool = True,
    ):
        """The decoder-layer loop of :meth:`forward` (one forward batch). ``ple_prefetch`` False: every PLE layer gathers its
        rows itself (a wavefront range: the prefetch state lives on the layer object, one per forward)."""
        from flliper.srt.layers.hc_read_fused import HcPending

        _pf = _pfgraph.active()  # formhp-pfgraph-1026: inside a captured prefill body the PLE layer is a break (no prefetch)
        # qwen-uebertrag-1223 (FORMHP-DRAFT-TAIL): the rows of a prompt's piece the draft looks back on one day; a recorded body and a PF2b stage capture every row, as before
        _draft_rows = None if _pf or getattr(self.pp_group, "_pf2b_real", None) is not None else getattr(forward_batch, "_draft_rows", None)
        # formhp-pf2b-layerfp-1122 (50), a DIAGNOSIS (default OFF: one int compare per forward): a pass of exactly _LAYERFP_ROWS rows says one
        # line with a fingerprint of the stream after every layer -- the same probe before and after a PF2b episode shows WHERE the values part
        _fp = [] if (_LAYERFP_ROWS and not _pf and int(hidden_states.shape[0]) in _LAYERFP_ROWS) else None
        for i in range(self.start_layer, self.end_layer):
            layer = self.layers[i]
            _hap.checkpoint("layer", layer=i)
            if ple_prefetch and i + 1 < self.end_layer and not _pf:
                next_ple = getattr(self.layers[i + 1], "ple", None)
                if next_ple is not None:
                    next_ple.start_prefetch(ple_batch, forward_batch)
                    # the pread gather blocks the host here (PLE-GATHER-PREFILL)
                    fwd_mark("ple")
            _fw = _layerfp_watch_begin(i, layer, forward_batch) if (_fp is not None and i in _LAYERFP_WATCH) else None
            with get_global_expert_distribution_recorder().with_current_layer(i):
                hidden_states, residual = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    residual=residual,
                    forward_batch=forward_batch,
                    ple_batch=ple_batch,
                    captured_last_layer_outputs=(
                        aux_hidden_states
                        if getattr(layer, "_is_layer_to_capture", False)
                        else None
                    ),
                )
            if isinstance(residual, HcPending) and (
                i + 1 >= self.end_layer
                or i in _dflash_completed
                or getattr(self.layers[i + 1], "_is_layer_to_capture", False)
            ):
                # formhp-hcread-1026: a deferred MLP combine is applied wherever the completed stream is read
                # (the last layer of this stage, a DFLASH capture, a captured next layer)
                hidden_states, residual = residual.apply(hidden_states), None
            if _fw is not None:
                _layerfp_watch_end(i, int(hidden_states.shape[0]), *_fw)
            if _fp is not None:
                _layerfp_note(_fp, i, hidden_states, residual)
            if i in _dflash_completed:
                # Completed-layer capture for the DFLASH draft: the
                # hyper-connection stream of the COMPLETED layer i, averaged
                # over the streams (see dflash_completed_layer_capture).
                # Upstream validates this capture at TP1/CP1; here DP
                # attention and a proposing DFLASH under PP>1 are refused by
                # arg_groups/speculative_hook, so every TP rank holds every
                # row -- the same replication the draft's fc projection
                # assumes (models/dflash.py, "replicated after its own TP
                # all-reduce").
                aux_hidden_states.append(
                    dflash_completed_layer_capture(
                        hidden_states if _draft_rows is None else hidden_states[_draft_rows[0] : _draft_rows[1]],
                        self.hc_count,
                        self.hidden_size,
                    )
                )
        if _fp is not None:
            _layerfp_say(_fp, int(hidden_states.shape[0]))
        return hidden_states, residual

    def _is_a_drafter(self) -> bool:
        """The MTP block's own model: it reads the prompts the target reads, under the same request ids."""
        return bool(getattr(self.layers[self.start_layer], "is_nextn", False))

    def _formhp_wavefront_layers(
        self, hidden_states, positions, forward_batch: ForwardBatch, ple_batch, _dflash_completed
    ):
        """formhp-pfovl-1026 (formhp_pf_overlap.py): the layer loop of a Form B prefill chunk as two consecutive token ranges A | B
        of its request, each a chunked-prefill chunk with its own forward batch, attention backend and PLE batch, run as a
        wavefront (A's layer l, B's layer l, A's layer l + 1, ...; A's MoE requests reach the 3080s before B's dense runs).
        Returns ``(hidden_states, aux_hidden_states)``, or None after a NAMED fallback (the sequential loop then runs; nothing of
        the chunk ran yet)."""
        from flliper.srt import formhp_pf_overlap as _pfo
        from flliper.srt.formhp_worker_forward import get_formhp_host_runtime
        from flliper.srt.layers.moe.expert_offload import eager_pool_sync_scope
        from flliper.srt.runtime_context import get_server_args

        T = int(hidden_states.shape[0])
        large = T >= _pfo.NAME_MIN_ROWS  # formb59: every sequential decision on such a chunk is named (FORMHP-PFOVERLAP reason=)
        if forward_batch.forward_mode != ForwardMode.EXTEND:
            if large:
                _pfo.fallback(f"mode:{getattr(forward_batch.forward_mode, 'name', forward_batch.forward_mode)}")
            return None
        if not _pfo.enabled():
            if large:
                _pfo.fallback("switched_off")
            return None
        try:
            rt = get_formhp_host_runtime()
        except Exception:  # noqa: BLE001 -- not the Form B host (a peer, the draft): nothing to overlap
            return None
        if rt is None or getattr(self.layers[self.start_layer], "is_nextn", False):
            return None
        reason = None
        if not (self.pp_group.is_first_rank and self.pp_group.is_last_rank):
            # (397) a PF2b stage pass runs this model under the stage's own PP view (formhp_pf2b_meta.pp_view): that says nothing about the
            # passes of today's path -- named apart, so that it does not stand as "the wavefront cannot cut this server's passes"
            reason = "pf2b_stage" if getattr(self.pp_group, "_pf2b_real", None) is not None else "pipeline_parallel"
        elif get_is_capture_mode() or (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        ):
            reason = "capture"
        elif any(
            getattr(self.layers[i], "_is_layer_to_capture", False)
            for i in range(self.start_layer, self.end_layer)
        ):
            reason = "aux_capture"
        elif _recorder_recording(get_global_expert_distribution_recorder()):
            reason = "expert_distribution_recorder"
        elif "Unified" in type(get_req_to_token_pool()).__name__:
            reason = "mamba_virtual_slots"
        else:
            reason = rt.split_refusal(T)
        # formhp-pfpipe-1027: K token ranges (FLLIPER_FORMHP_PF_OVERLAP_RANGES, auto 3 from an 8k chunk); a runtime without the
        # K cut (a test double) keeps the two ranges
        cuts = (list(rt.range_cuts(T)) if hasattr(rt, "range_cuts") else [rt.a_rows(T)]) if reason is None else []
        cuts = [c for c in cuts if 0 < c < T]
        # formhp-latte-1029 WAVEFRONT MULTI: a chunk of several requests is cut inside its first request only (formb178d: the
        # latte-bs6 chunks of 4197-4388 rows ran reason=batch_size); the one-request form keeps its cuts
        multi = int(getattr(forward_batch, "batch_size", 1) or 1) > 1
        rotated_front = None  # formhp-pfgap-1110: (rows moved behind the front request, its index) once the chunk was rotated
        ple_rot = None
        if reason is None and multi:
            why_m = _pfo.multi_refusal(forward_batch)
            if why_m is not None:
                reason = why_m
            else:
                _min = (_pfo.min_range_rows(rt.exchange.geometry.prefill_sub_chunk_rows)
                        if hasattr(rt, "exchange") else 0)
                # formhp-pfgap-1110 (7xc5b ``rid_rows=771b674a:131,b005a462:25,8d303263:16128``: ``multi_first_short`` on 5 of the 27
                # chunks >= 4096 rows, 4332-4641 ms against 3263-3656 ms of the wavefront chunks of 13.5-16.3k rows): the first
                # request is too short for a cut -- the longest request moves to the front (the usual cut inside it, the existing
                # multi wavefront), the output rows go back
                a0 = rt.a_rows(T) if hasattr(rt, "a_rows") else 0
                try:
                    cuts, front = _pfo.multi_choose(forward_batch, list(cuts), a0, _min)
                    ple_rot = None
                    if front is not None:
                        ple_rot = (
                            None
                            if ple_batch is None
                            else _rotate_ple_batch(
                                ple_batch, front[0], [int(x) for x in forward_batch.extend_seq_lens_cpu]
                            )
                        )
                except _pfo.ForwardBatchSplitRefused as exc:
                    _pfo.fallback(str(exc), getattr(exc, "detail", ""))
                    return None
                if front is not None:
                    k_front, forward_batch, front_base = front
                    ple_batch = ple_rot
                    rotated_front = (front_base, k_front)  # the inputs stay as they are: the ranges are views of them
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
            # more ranges could not get their own attention backend: the two-range wavefront (named once)
            _pfo.note_fewer_ranges(len(cuts) + 1, why)
            cuts = [rt.a_rows(T)]
            backends, why = _pfo.child_backends(2)
        if backends is None:
            _pfo.fallback(why)
            return None
        # formhp-cublaswf-1028: the children hold their cuBLAS handle + workspace for this stream (made at construction; a child
        # that cannot make it now is a named sequential chunk instead of CUBLAS_STATUS_ALLOC_FAILED on a child, formb137)
        why = _pfo.prepare_children(len(cuts) + 1)
        if why is not None:
            _pfo.fallback(why)
            return None
        try:
            track_chunk = (
                get_server_args().mamba_cache_chunk_size
                if forward_batch.mamba_track_mask is not None
                else None
            )
            if multi:
                fbs = _pfo.build_children_multi_k(forward_batch, cuts, track_chunk=track_chunk)
            else:
                fbs = _pfo.build_children_k(forward_batch, cuts, track_chunk=track_chunk)
            ples = [None] * len(fbs)
            if ple_batch is not None:
                rest, base = ple_batch, 0
                lens = [int(x) for x in forward_batch.extend_seq_lens_cpu] if multi else None
                for i, c in enumerate(cuts):
                    if multi:
                        ples[i], rest = _split_ple_batch_multi(rest, c - base, lens)
                        lens = [lens[0] - (c - base)] + lens[1:]
                    else:
                        ples[i], rest = _split_ple_batch_for_wavefront(rest, c - base)
                    base = c
                ples[-1] = rest
        except _pfo.ForwardBatchSplitRefused as exc:
            # formhp-wavefix-1026: the reason names the case (track_* / meta:<invariant> of the host check in build_children),
            # the detail its numbers
            _pfo.fallback(str(exc), getattr(exc, "detail", ""))
            return None
        try:
            for b, fbi in zip(backends, fbs):
                b.init_forward_metadata(fbi)
        except Exception as exc:  # noqa: BLE001 -- named; no window of the chunk ran yet
            _pfo.fallback("child_metadata", f"{type(exc).__name__}: {str(exc)[:200]}")
            return None
        wf = _pfo.Wavefront(T, cuts if len(cuts) > 1 else cuts[0])
        K = wf.K
        if rotated_front is not None:
            _pfo.note_multi_front(rotated_front[1], rotated_front[0], K)
        try:  # formhp-layerpf2-1031: the pass as it RUNS (ranges, largest range) -- ChunkFit's sample carries it, the window's price reads it
            from flliper.srt import formhp_layerpf as _lpf

            _b = list(wf.bounds)
            _lpf.note_pass(T, K, max(y - x for x, y in zip(_b[:-1], _b[1:])))
        except Exception:  # noqa: BLE001 -- an instrument of the price
            pass
        aux = tuple([] for _ in range(K))
        if rotated_front is None and getattr(forward_batch, "_draft_rows", None) is not None:
            from flliper.srt.speculative import formhp_draft_tail

            formhp_draft_tail.children(forward_batch, fbs, wf.bounds)
        if rotated_front is not None:
            # formhp-pfgap-1110: the ranges of the rotated chunk are views of the chunk as it came (only the last one wraps: the
            # long request's tail + the short requests' rows, cut from two views = the rot_term_bytes the pass price books)
            hs_r = _pfo.rotated_range_views(hidden_states, rotated_front[0], wf.bounds, 0)
            pos_r = _pfo.rotated_range_views(positions, rotated_front[0], wf.bounds, positions.dim() - 1)
        else:
            hs_r = [hidden_states[a:b] for a, b in zip(wf.bounds[:-1], wf.bounds[1:])]
            pos_r = [positions[..., a:b] for a, b in zip(wf.bounds[:-1], wf.bounds[1:])]
        ranges = tuple((hs_r[i], pos_r[i], fbs[i], ples[i]) for i in range(K))

        def child(i):
            hs, pos, fbi, plei = ranges[i]

            def run():
                with _pfo_pool_child(), forward_context(ForwardContext(attn_backend=backends[i])), eager_pool_sync_scope():
                    out, _residual = self._qwen4_layer_loop(
                        hs, None, pos, fbi, plei, aux[i], _dflash_completed, ple_prefetch=False
                    )
                return out

            return run

        # qwen-v100-1223 (FORMHP-ROPE-ROWS): every range's rows of the RoPE table once, not by every head of every attention layer (the ranges start with a copy of this context)
        with window_rows.scope(window_rows.rotary_of(self.layers), *pos_r, use=window_rows.for_loop(True, False, positions)):
            outs = wf.run(*(child(i) for i in range(K)))
        if len({len(x) for x in aux}) != 1:
            raise RuntimeError(
                f"{_pfo.MARK}: the ranges captured {[len(x) for x in aux]} DFLASH layers"
            )
        # formhp-pfgap-1110: a rotated chunk comes back in the chunk's own request order from the SAME cat the unrotated chunk makes
        rb = rotated_front[0] if rotated_front is not None else 0
        return _pfo.cat_unrotated(list(outs), rb), [_pfo.cat_unrotated(list(xs), rb) for xs in zip(*aux)]

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        inputs_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> torch.Tensor:
        # WP5: under pipeline parallelism the activation crossing a stage
        # boundary is the hyper-connection stream (hc_count x hidden), which
        # the decoder layers pass along as ``hidden_states`` with a None
        # residual (see _postprocess_qwen4_exp_layer). The first stage embeds;
        # every later stage takes the stream out of the proxy.
        if self.pp_group.is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_tokens(input_ids)
        elif pp_proxy_tensors is not None:
            hidden_states = pp_proxy_tensors["hidden_states"]
        else:
            raise AssertionError(
                "a non-first PP stage of Qwen4-Exp entered the forward without "
                "pp_proxy_tensors: the hyper-connection stream of the previous "
                "stage did not arrive."
            )
        fwd_mark("embed")

        # formhp-pfgraph-1026: inside a captured Form B prefill body the PLE batch is built from the LIVE batch inside the PLE break
        # (its lengths are host values); the body only carries the model-level N-gram settings
        _pf = _pfgraph.active()
        if not self._stage_has_ple:
            ple_batch = None
        elif _pf:
            ple_batch = _pfgraph.PfPleRef(self.ple_ngram_size, self.ple_ngram_eos_token_id)
        else:
            ple_batch = _prepare_ple_batch(
                input_ids,
                forward_batch,
                ngram_size=self.ple_ngram_size,
                ngram_eos_token_id=self.ple_ngram_eos_token_id,
            )
        fwd_mark("ple")
        residual = None
        aux_hidden_states = []
        # DFlash2 target capture (set_dflash_layers_to_capture on
        # Qwen4ExpForConditionalGeneration): ids of COMPLETED layers whose
        # hc-stream projection feeds the draft KV. Empty on every boot
        # without a DFLASH drafter -- the loop below reads this once, so the
        # flag is frozen when a CUDA graph captures this forward.
        _dflash_completed = getattr(self, "_dflash_completed_layer_ids", ())
        # H13: FLLIPER_DEBUG_HOST_ANON_PROBE -- one pass per model forward, a
        # RssAnon checkpoint before every decoder layer (no-op when off).
        _hap.pass_begin(
            getattr(forward_batch.forward_mode, "name", str(forward_batch.forward_mode)),
            int(hidden_states.shape[0]),
        )
        # y6o: the host-planned eager MoE layers republish their pool tables
        # (device reads) once at the end of this loop, not after each layer --
        # a sticky pool error still raises here, naming its layer, before the
        # hidden states leave the forward.
        from flliper.srt.layers.moe.expert_offload import eager_pool_sync_scope

        from flliper.srt.layers.hc_read_fused import HcPending

        from flliper.srt import formhp_pfpool as _pfpool

        # formhp-pfpool-1029: a large Form B extend pass runs in its own memory pool (released whole after the pass, so the
        # chunk room's lent slots come back in full); FLLIPER_FORMHP_PF_POOL=0 = the general pool
        # qwen-mtp-1224: the MTP drafter's own forward behind the pass is not a pass of the prompt -- it reported itself as one (note_pass
        # below: K = 1 over the pass that had just run as K ranges, the sample the chunk fit learns its price from), took a pool scope and
        # a staging scope of its own
        _of_draft = bool(getattr(self.layers[self.start_layer], "is_nextn", False)) if self.start_layer < self.end_layer else False
        _pool_ok = (
            forward_batch.forward_mode == ForwardMode.EXTEND
            and not _pf
            and not get_is_capture_mode()
            and formhp_active()
            and not _of_draft
        )
        # formhp-stagepersist-1103 (1a): the persistent KV staging buffer of a prompt is freed when this extend pass finishes its prompt (or raises); decode / capture get the
        # shared null scope (no line of the staging module runs in the decode path)
        from flliper.srt import formhp_kvstream as _kvs_scope

        hc_rows = int(hidden_states.shape[0])
        if _pool_ok:
            window_rows.look(hc_rows)  # FORMHP-ROPE-ROWS: does the RoPE table still lie on the card (one line when that changes)
        with _pfpool.pass_scope(int(hidden_states.shape[0]), _pool_ok), _kvs_scope.stage_pass_scope(_pool_ok), eager_pool_sync_scope():
            # formhp-pfovl-1026: a Form B prefill chunk runs as two token ranges in a wavefront over the layers (the 3080s compute
            # one range's experts while the 5090 runs the other range's attention/dense); None = the sequential loop (named)
            wave = (
                self._formhp_wavefront_layers(
                    hidden_states, positions, forward_batch, ple_batch, _dflash_completed
                )
                if (
                    forward_batch.forward_mode == ForwardMode.EXTEND
                    or hidden_states.shape[0] >= _PFO_NAME_MIN_ROWS
                )
                and hidden_states.shape[0] > 0
                and not _pf
                and formhp_active()
                else None
            )
            if wave is None and not _of_draft and getattr(forward_batch, "pdflip_turn_tracks", None) is not None:
                from flliper.srt import formhp_pf_overlap as _pfo_whole

                _pfo_whole.turn_whole(forward_batch)  # a refusal behind the cut: this pass writes its turn anchor itself
            if (forward_batch.forward_mode == ForwardMode.EXTEND and hidden_states.shape[0] > 0 and not _pf
                    and formhp_active() and not _of_draft):
                try:  # formhp-layerpf2-1031: a sequential extend pass is K = 1 (and a decided virtual window that lost its ranges is named)
                    from flliper.srt import formhp_layerpf as _lpf

                    _T = int(hidden_states.shape[0])
                    if wave is None:
                        _lpf.note_pass(_T, 1, _T)
                        if _lpf.forced_k_for(_T):
                            _lpf.fallback(f"wavefront refused ({_pfo_last_reason()})")
                    elif _lpf.forced_k_for(_T) and _lpf.last_pass()["k"] < _lpf.forced_k_for(_T):
                        _lpf.fallback(f"{_lpf.last_pass()['k']} ranges of the {_lpf.forced_k_for(_T)} the window was priced for")
                    _lpf.clear_force()
                except Exception:  # noqa: BLE001 -- an instrument
                    pass
            if wave is not None:
                try:  # (397) a pass ran as a wavefront: the standing refusal (formhp_pf_overlap.window_refusal) ends here
                    from flliper.srt import formhp_pf_overlap as _pfo_ok

                    _pfo_ok.note_wave_ok()
                except Exception:  # noqa: BLE001 -- an instrument
                    pass
                hidden_states, aux_hidden_states = wave
                residual = None
            else:
                # qwen-v100-1223 (FORMHP-ROPE-ROWS): this loop's rows of the RoPE table once, not by every head of every attention layer
                with window_rows.scope(window_rows.rotary_of(self.layers), positions,
                                       use=window_rows.for_loop(forward_batch.forward_mode == ForwardMode.EXTEND or bool(_pf), bool(_pf), positions)):
                    hidden_states, residual = self._qwen4_layer_loop(
                        hidden_states,
                        residual,
                        positions,
                        forward_batch,
                        ple_batch,
                        aux_hidden_states,
                        _dflash_completed,
                    )
        if _pool_ok:
            window_rows.look(hc_rows, after=True)

        if ple_batch is not None:
            if _pf:
                _pfgraph.ple_commit_break(ple_batch)
            else:
                _commit_ple_batch(ple_batch, forward_batch)
            fwd_mark("ple")
        _hap.pass_end()
        tail_mark("t_loop")  # FORMHP-GRAPHCLOCK tail mark (formhp-graphclock-rest-1104): the layer loop (+ PLE commit) is done; no-op outside the verify capture

        if not self.pp_group.is_last_rank:
            # Hand the hyper-connection stream to the next stage. The residual
            # is None between Qwen4-Exp layers, so it is not part of the proxy.
            # Flat [tokens, hc_count * hidden]: the runner sizes the proxy
            # buffer by hc_hidden_size (mHC form, as DeepSeek-V4 does).
            return PPProxyTensors({"hidden_states": hidden_states.flatten(1)})

        hc_hidden_states = hidden_states
        hidden_states, _ = self.hyper_connection_mixer.mix(hidden_states)
        tail_mark("t_mix")  # FORMHP-GRAPHCLOCK tail mark: the final hyper-connection mix (+ its norm) is done
        if os.environ.get("FLLIPER_ML5_LOGIT_TAP", "0") not in ("", "0") and not _pf and not get_is_capture_mode() and not self._is_a_drafter():
            from flliper.srt import ml5_logit_tap as _tap          # a measuring mode, only for the requests it names; never the drafter's pass over the same prompt

            _tap.take_prompt(hidden_states, forward_batch, aux_hidden_states, getattr(forward_batch, "_draft_rows", None))
        if _dflash_completed:
            # DFLASH capture outranks the hc-stream return: element 1 is the
            # list of captured draft features (one per completed layer id, in
            # ascending order), which the base
            # Qwen3VLForConditionalGeneration.forward unpacks when
            # capture_aux_hidden_states is set and routes to the
            # LogitsProcessor.
            return hidden_states, aux_hidden_states
        if not forward_batch.forward_mode.is_idle():
            return hidden_states, hc_hidden_states

        if len(aux_hidden_states) == 0:
            return hidden_states
        return hidden_states, aux_hidden_states


class Qwen4ExpVLModel(Qwen4ExpModel):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        self.last_hc_hidden_states = None
        # H125: set by Qwen4ExpForConditionalGeneration.forward for one
        # forward when the batch carries images (ple_ids_for_images); None on
        # every text batch and on every boot that tokenizes no images.
        self.ple_input_ids = None

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[Any] = None,
        input_deepstack_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.last_hc_hidden_states = None
        if input_deepstack_embeds is not None:
            # H125d: see Qwen4ExpDeepstackRefused -- never dropped silently
            raise Qwen4ExpDeepstackRefused(
                f"{DEEPSTACK_REFUSED}: input_deepstack_embeds "
                f"{tuple(input_deepstack_embeds.shape)} reached the language model"
            )
        # mm routine passes input_ids=None; PLE needs the real ids.
        # H125: with images in the batch, the ids captured BEFORE the embed
        # routine clamped the pad ids in place, image positions mapped to
        # image_token_id (ple_ids_for_images).
        if self.ple_input_ids is not None:
            input_ids = self.ple_input_ids
        elif input_ids is None:
            input_ids = forward_batch.input_ids
        model_output = super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            inputs_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        if isinstance(model_output, tuple):
            if getattr(self, "_dflash_completed_layer_ids", ()):
                # DFLASH capture mode: element 1 is the aux capture list, not
                # the hc stream. Leave the pair intact for
                # Qwen3VLForConditionalGeneration.forward, which unpacks it
                # under capture_aux_hidden_states and feeds the
                # LogitsProcessor; last_hc_hidden_states (hidden_states output)
                # stays None.
                return model_output
            hidden_states, self.last_hc_hidden_states = model_output
            return hidden_states
        return model_output  # a tensor, or the PPProxyTensors of a non-last stage


_LAYER_ID_RE = re.compile(r"\.layers\.(\d+)\.")

# Form A (F3): the loader veto in weight_name_needed. Imported at module
# level rather than inside the method because it runs once per checkpoint
# tensor -- 225.300 of them for this model.
from flliper.srt.form_a_construction import skip_on_worker  # noqa: E402
from flliper.srt.form_a_worker_forward import publish_moe_input  # noqa: E402
from flliper.srt.formhp_worker_forward import (  # noqa: E402
    formhp_active,
    formhp_host_mlp,
)
from flliper.srt.debug_utils import host_anon_probe as _hap  # noqa: E402
from flliper.srt.rank_role import (  # noqa: E402
    form_a_dense_is_unsharded,
    this_rank_is_form_a_worker,
    worker_keeps_parameter,
)


def weight_layer_is_owned(name: str, start_layer: int, end_layer: int) -> bool:
    """WP5 (pipeline parallelism): does this stage own the decoder layer a
    checkpoint tensor belongs to? Names without a ``layers.N.`` component
    (embedding, lm_head, mixers) are owned by whoever has the module -- the
    per-tensor lookups decide those. Skipping foreign layers here keeps the
    expert loader's KeyError and the generic branch's per-tensor warning
    (thousands under PP) off the load path."""
    m = _LAYER_ID_RE.search(name)
    if m is None:
        return True
    layer_id = int(m.group(1))
    return start_layer <= layer_id < end_layer


def store_adopt_moe_layer(model, local_name: str):
    """NF-Bootzeit H2: the FusedMoE module of the decoder layer ``local_name``
    belongs to, or None (no layer index, foreign layer, no routed experts).
    Module level on purpose: the veto tests drive ``weight_name_needed`` on a
    bare stub that carries only the veto methods."""
    m = _LAYER_ID_RE.search(local_name)
    if m is None:
        return None
    lid = int(m.group(1))
    lm = getattr(model, "model", None)
    start = int(getattr(lm, "start_layer", 0))
    layers = getattr(lm, "layers", None)
    try:
        layer = layers[lid - start] if layers is not None else None
    except (IndexError, TypeError):
        return None
    experts = getattr(getattr(layer, "mlp", None), "experts", None)
    if experts is None or int(getattr(experts, "layer_id", lid) or lid) != lid:
        return None
    return experts


def mixer_is_foreign(model, name: str) -> bool:
    """fnFL2x21: the model-level mixer exists on the last pipeline stage only
    (``Qwen4ExpModel._build_hyper_connection_mixer``). On every other stage its
    checkpoint tensors have no module; they are skipped before
    ``load_packed_hc_linear`` would refuse them as a module-less KeyError."""
    return name.startswith("model.hyper_connection_mixer.") and isinstance(
        model.hyper_connection_mixer, PPMissingLayer
    )


_HC_PACKED_SUFFIXES = (".weight_packed", ".weight_scale", ".weight_shape")


def load_packed_hc_linear(
    pending: dict, name: str, loaded_weight: torch.Tensor, params_dict: dict
) -> bool:
    """Minachist's AutoRound export quantizes the hyper-connection mixers
    (``*_hyper_connection.input_mix_weight_down/up``, INT8 g64) which this
    line keeps as plain ``nn.Linear`` (3 MB each). The packed payload and its
    scale are collected per module in ``pending`` and, once both are there,
    widened into the dense parameter. Returns True when ``name`` was one of
    those tensors. The ``weight_shape`` tensor is implied by the module."""
    if "hyper_connection" not in name or ".input_mix_weight_" not in name:
        return False
    suffix = next((s for s in _HC_PACKED_SUFFIXES if name.endswith(s)), None)
    if suffix is None:
        return False
    module_name = name[: -len(suffix)]
    if module_name + ".weight_packed" in params_dict:
        # Task #46: the mixer is a quantized ReplicatedLinear -- its own
        # params take the packed tensors as they are, nothing is widened.
        param = params_dict.get(name)
        if param is None:
            return True  # weight_shape is implied by the module
        loader = getattr(param, "weight_loader", None)
        if loader is None:
            param.data.copy_(loaded_weight.to(param.dtype))
        else:
            loader(param, loaded_weight)
        return True
    if suffix == ".weight_shape":
        return True
    param_name = module_name + ".weight"
    if param_name not in params_dict:
        raise KeyError(f"packed hyper-connection weight without a module: {name}")
    slot = pending.setdefault(module_name, {})
    slot[suffix[1:]] = loaded_weight
    if "weight_packed" in slot and "weight_scale" in slot:
        param = params_dict[param_name]
        dense = dequantize_pack_quantized_weight(
            slot["weight_packed"], slot["weight_scale"], param.shape
        )
        param.data.copy_(dense.to(param.dtype))
        del pending[module_name]
    return True


def _transpose_in_worker() -> bool:
    """ONE switch, read by BOTH sides of the seam (#66).

    `Qwen4ExpForConditionalGeneration.weight_post_load` transposes the expert
    shards in the loader thread iff this is on; `_weight_loader_impl` skips
    its own transpose iff this is on. Read fresh each call -- the load happens
    once per process and a cached verdict would only hide a mis-set env.
    """
    return os.environ.get("FLLIPER_LOAD_TRANSPOSE_IN_WORKER") == "1"


#: The checkpoint tensors the compressed-tensors WNA16 MoE path transposes:
#: the packed weights and everything that shares their [out, in/pack]
#: orientation. Names come from the checkpoint, before any mapping.
_CT_EXPERT_SUFFIXES = (
    "weight_packed",
    "weight_scale",
    "weight_zero_point",
)


#: #68f: HOW OFTEN did the load worker really rotate -- per process, not
#: per rank log row. Without this number "the switch brought nothing" and
#: "the switch never engaged" not distinguishable at the end of a boot NICHT; exact
#: w58 (env didn't arrive) and w59 (predicate always said no) are to blame for this
#: cost one boot each. Only count, hold nothing: no tensor, no
#: Reference, no memory -- an instrument may not
#: hold fast.
_WORKER_TRANSPOSED = [0, 0]  # [rotated, offered]


def worker_transpose_counts():
    """(rotated, offered) since process start."""
    return tuple(_WORKER_TRANSPOSED)


def _ct_expert_layer_to_transpose(name: str, model):
    """The FusedMoE module whose shards this worker may transpose --
    or None. Carries the decision AND its addressee, so that the
    ack (#68e) lands exactly where the consumer reads it."""
    if not _is_ct_wna16_expert_shard(name, model):
        return None
    return _expert_layer_for_name(name, model)


def _is_ct_wna16_expert_shard(name: str, model) -> bool:
    """Is this checkpoint tensor one the WNA16 MoE path would transpose?

    Deliberately narrow: an expert tensor of a compressed-tensors checkpoint.
    A name this returns False for keeps the consumer's own transpose, so a
    miss costs speed and never correctness -- the asymmetry a switch like this
    must have.
    """
    if ".experts." not in name:
        return False
    if not name.endswith(_CT_EXPERT_SUFFIXES):
        return False
    # THE METHOD OF THE LAYER, NOT THE TYPE OF THE MODEL.
    #
    # Here stood `"CompressedTensors" in type(model.quant_config).__name__`
    # -- and that's exactly what killed fnFL2v87 ("The size of tensor a (2560) must
    # match the size of tensor b (80)"): the CONSUMER only transposes
    # below three very specific layer methods, this predicate matched
    # every compressed-tensors schema. Wider than the consumer means:
    # the worker transposes tensors that the consumer never touches,
    # and the shapes no longer match afterward.
    #
    # Now this function asks the SAME source as the consumer --
    # `ct_method_transposes` in fused_moe_triton/layer.py -- and specifically at
    # the method OF THE LAYER the tensor belongs to. If it finds the
    # If the layer does not apply, the answer is False: a miss then costs
    # speed (the consumer transposes itself), never
    # correctness -- the asymmetry that such a switch must have.
    from flliper.srt.layers.moe.fused_moe_triton.layer import (
        ct_effective_method,
        ct_method_transposes,
    )

    layer = _expert_layer_for_name(name, model)
    if layer is None:
        return False
    # `ct_effective_method` instead of `layer.quant_method`. The names in
    # `_CT_TRANSPOSING_METHODS` are schema names; `quant_method` alone
    # never hit one of them, so the worker NEVER transposed -- and the
    # Consumer jumped over its own anyway because of the Env
    # Transposition (fnFL2w59, "2560 vs 80").
    return ct_method_transposes(ct_effective_method(layer))


def _expert_layer_for_name(name: str, model):
    """The FusedMoE module to which this checkpoint tensor belongs (#68a).

    ``model.language_model.layers.7.mlp.experts.3.down_proj.weight_packed``
    -> the ``experts`` module of layer 7. Via ``get_submodule`` on the
    prefix BEFORE ``.experts.``, so that the name form stands in exactly one
    place and does not live as a second rule next to the loader.
    """
    mark_label = ".experts."
    if mark_label not in name:
        return None
    name_prefix = name.split(mark_label, 1)[0] + ".experts"
    for candidate in (
        name_prefix.replace("model.language_model.", "model."),
        name_prefix,
        name_prefix.replace("model.", "model.language_model.", 1),
    ):
        try:
            return model.get_submodule(candidate)
        except AttributeError:
            continue
    return None


def _expert_mapping_index(mapping):
    """BOOTZEIT 5: the index over the non-fused expert mapping, or None.

    The index (``FLLIPER_OPT_LOAD_EXPERT_MAPPING_INDEX``, default on) returns
    for a tensor name exactly the entries the linear scan would stop at, in
    list order; None (switch off) keeps the scan over the whole list (A/B).
    """
    from flliper.srt.environ import envs

    if not envs.FLLIPER_OPT_LOAD_EXPERT_MAPPING_INDEX.get():
        return None
    from flliper.srt.model_loader.expert_mapping_index import ExpertMappingIndex

    return ExpertMappingIndex(mapping)


class Qwen4ExpForConditionalGeneration(Qwen3VLForConditionalGeneration):
    PROJECTION_TAP = "attention_output_v1"  # FORMHP-PROJECTION: Qwen4ExpAttentionDecoderLayer.self_attention applies it
    packed_modules_mapping = Qwen3_5ForCausalLM.packed_modules_mapping
    hf_to_flliper_mapper = None

    @staticmethod
    def shared_experts_fusion_disable_reason(hf_config, quant_config):
        return Qwen4ExpVLModel.shared_experts_fusion_disable_reason(
            hf_config, quant_config
        )

    def __init__(
        self,
        config: Qwen4ExpConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        language_model_cls=Qwen4ExpVLModel,
    ) -> None:
        refuse_deepstack_config(config)  # H125d
        super().__init__(config, quant_config, prefix, language_model_cls)
        rope_config = getattr(self.config, "rope_parameters", None) or getattr(
            self.config, "rope_scaling", {}
        )
        # H125 (transient vision on NF): a group that TOKENIZES images needs
        # the 3D mrope positions its processor computed (and the decode needs
        # the request's mrope delta), with or without a tower of its own --
        # the 27B's Qwen3-VL keeps mrope on independent of
        # language_model_only (qwen3_vl.py). The upstream #37500 gate (mrope
        # off under language_model_only) stays exactly as it was on every
        # group that tokenizes no images: `--pdflip-vision off` passes
        # --no-enable-multimodal, so images_tokenized() is False there.
        self.images_tokenized = images_tokenized()
        self.is_mrope_enabled = "mrope_section" in rope_config and (
            not self.language_model_only or self.images_tokenized
        )
        # H125: PLE's ids at image positions (ple_ids_for_images); None when
        # no image can reach this model.
        self.ple_image_token_id = (
            int(getattr(config, "image_token_id"))
            if self.images_tokenized and getattr(config, "image_token_id", None) is not None
            else None
        )
        if self.ple_image_token_id is not None:
            from flliper.srt.models import qwen4_exp_ple_prefetch as _ple_pf

            _ple_pf.set_mm_pad_token(self.ple_image_token_id)
            logging.getLogger(__name__).info(
                "H125 Qwen4-Exp tokenizes images: mrope=%s, PLE reads image_token_id=%d "
                "at image positions (pad ids >= MM_PAD_SHIFT_VALUE), also in the PLE "
                "prefetch keys", self.is_mrope_enabled, self.ple_image_token_id,
            )
        self.deepstack_visual_indexes = (
            self.visual.deepstack_visual_indexes if self.visual is not None else []
        )
        # H125d: mrope only where an extend holds image positions (switch,
        # read once). Only meaningful when mrope is on at all.
        self.mrope_image_extent_only = bool(
            self.is_mrope_enabled and envs.FLLIPER_PDFLIP_ENABLE_MROPE_IMAGE_EXTENT_ONLY.get()
        )
        if self.mrope_image_extent_only:
            logging.getLogger(__name__).info(
                "H125d MROPE IMAGE-EXTENT-ONLY: 3D mrope only for extends with image "
                "inputs; decode and text extends use mrope row 0 on the 1D rotary"
            )

    def set_dflash_layers_to_capture(self, layer_ids: Optional[list[int]]):
        """Arm the DFlash2 target capture (speculative algorithm DFLASH).

        Called by model_runner.init_aux_hidden_state_capture with the
        drafter's dflash_config.target_layer_ids (resolved through
        DFlashDraftConfig.resolve_target_layer_ids). Ported from
        incoai/Qwen3.8-Flash-Next-DFlash2 patches/qwen38-dflash2-capture.patch
        (validated there at sglang 3c560089e1, TP1), with two adaptations:

        * The inherited Qwen3VLForConditionalGeneration implementation offsets
          every id by +1 (the EAGLE-3 convention that counts from the
          embedding). DFlash2 was trained on ZERO-BASED, COMPLETED layer
          outputs, so this override takes the ids as given.
        * The upstream patch pins the trained list with an equality assert.
          Here the ids already come from the checkpoint's own config; only
          well-formedness is checked, so a retrained drafter with other ids
          boots without a code change.

        All layers keep ``_is_layer_to_capture`` False: the capture happens at
        the model loop over the COMPLETED layer's hyper-connection stream
        (averaged over the streams), not inside a layer.
        """
        if layer_ids is None:
            raise ValueError(
                "DFLASH requires explicit layer_ids for Qwen4-Exp aux capture."
            )
        ids = [int(v) for v in layer_ids]
        if not ids:
            raise ValueError("DFLASH layer_ids must be non-empty for Qwen4-Exp.")
        if len(set(ids)) != len(ids):
            raise ValueError(
                f"DFLASH layer_ids must be distinct for Qwen4-Exp, got {ids}."
            )
        if int(self.pp_group.world_size) > 1:
            raise ValueError(
                "DFLASH (DFlash2) capture on Qwen4-Exp is validated at PP1 "
                "only: the captured streams ride no pipeline proxy yet (the "
                "aux_layer_* ride in distributed/pp_aux_capture covers the "
                "Qwen3_5 layer loop, not the Qwen4-Exp one)."
            )
        num_layers = int(self.model.config.num_hidden_layers)
        for lid in ids:
            if lid < 0 or lid >= num_layers:
                raise ValueError(
                    f"DFLASH layer id {lid} is outside Qwen4-Exp's "
                    f"{num_layers} layers."
                )
        self.capture_aux_hidden_states = True
        self.model._dflash_completed_layer_ids = tuple(ids)
        for layer in self.model.layers:
            layer._is_layer_to_capture = False
        logger.info(
            "Q4EXP_DFLASH_CAPTURE completed_layers=%s hc_mean=True features=%d",
            ids,
            len(ids) * int(self.model.hidden_size),
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        get_embedding: bool = False,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        # fn5c 2026-09-16: ModelRunner decides PP support by
        # `"pp_proxy_tensors" in inspect.signature(model.forward).parameters`;
        # the former `*args, **kwargs` wrapper hid the base signature and PP=3
        # died at init ("Pipeline Parallel is not compatible with this model").
        # fnFL2 H20: FWD-TIMING-PREFILL spans exactly this call -- the body
        # the rank's gpu-ms event pair wraps (eager_runner -> model.forward).
        # Switch off: one env read, nothing else evaluated.
        timed = fwd_timing_on() and begin_if_timed(
            forward_mode=forward_batch.forward_mode,
            tokens=int(forward_batch.input_ids.shape[0]),
            layers=self.model.end_layer - self.model.start_layer,
        )
        # H125: captured BEFORE the embed routine clamps the pad ids in place;
        # only on an extend that carries images, so a text batch (and every
        # boot without image tokenization) takes the pre-H125 path.
        if (
            self.ple_image_token_id is not None
            and not forward_batch.forward_mode.is_decode_or_idle()
            and forward_batch.contains_mm_inputs()
        ):
            self.model.ple_input_ids = ple_ids_for_images(
                forward_batch.input_ids if input_ids is None else input_ids,
                self.ple_image_token_id,
            )
        # H125d FLLIPER_PDFLIP_ENABLE_MROPE_IMAGE_EXTENT_ONLY: a batch without an
        # image extent takes row 0 of the mrope positions (pos + delta, equal
        # in all three sections for text) through the 1D rotary -- today's
        # text path. Decided per forward in Python, so a decode graph is
        # captured on the 1D path and replays it for image requests too
        # (their decode positions carry the delta in row 0).
        mrope_1d = self.mrope_image_extent_only and not mrope_for_batch(forward_batch)
        if mrope_1d:
            mrope_positions = getattr(forward_batch, "mrope_positions", None)
            if mrope_positions is not None:
                positions = mrope_positions[0]
            self.is_mrope_enabled = False
        try:
            output = super().forward(
                input_ids, positions, forward_batch,
                get_embedding=get_embedding, pp_proxy_tensors=pp_proxy_tensors,
            )
        except BaseException:
            if timed:
                fwd_abort()
            raise
        finally:
            self.model.ple_input_ids = None
            if mrope_1d:
                self.is_mrope_enabled = True
        if timed:
            fwd_end()
        _answers.passed()     # FORMHP-WRONG-READ: what the kernels refused in a prompt's pass goes to the host with it
        hc_hidden_states = self.model.last_hc_hidden_states
        if hc_hidden_states is not None and isinstance(output, LogitsProcessorOutput):
            output.hidden_states = hc_hidden_states
        return output

    _EXPERT_ID_RE = re.compile(r"\.experts\.(\d+)\.")

    def weight_post_load(self, name: str, tensor):
        """Transform applied IN THE LOADER THREAD, before load_weights sees
        the tensor.

        WHAT AND WHY. The compressed-tensors WNA16 MoE path transposes every
        expert shard -- fused_moe_triton/layer.py, `loaded_weight.t()
        .contiguous()` -- because the checkpoint stores [out, in/pack] while
        create_weights lays the parameter out as [E, in/pack, out]. The
        transpose is NECESSARY (checked against the two layouts) and it is
        expensive in the WRONG PLACE: measured on fnFL2v84/v85 it is 43-50 %
        of the whole load, serial, on the consumer thread, while the eight
        file workers sit in threading.wait with a full buffer and the NVMe
        reports 40-60 % read load at queue depth 0,64.

        Doing it HERE costs the same microseconds on a thread that had
        nothing to do, and takes them off the critical path.

        ONE SWITCH, READ IN BOTH PLACES. The consumer skips its own transpose
        under the same env, so the work happens exactly once. A per-tensor
        marker was the alternative and is refused: a marker that gets lost on
        the way (a narrow, a clone, a dict round-trip) transposes twice and
        loads SILENTLY WRONG, which is the one failure this code must not
        have. A global switch can be read by both sides and checked by a
        test.

        DEFECTIVE AND LOCKED (fnFL2v87, 21.09.). When enabled
        the boot died with

            RuntimeError: The size of tensor a (2560) must match the size of
            tensor b (80) at non-singleton dimension 1

        so exactly on the shape conflict that this seam must not have. The
        cause is the predicate, not the idea: the consumer does NOT transpose
        every tensor that `_is_ct_wna16_expert_shard` hits -- it has
        branches that turn off before (`_load_single_value`, `_load_w13`,
        `_load_w2`), and the condition there depends on the LAYER'S METHOD,
        not on the model's quant_config. My predicate is broader than
        its, so the worker transposes tensors that the consumer would never
        have touched.

        AND IT WASN'T FASTER EITHER: measured, the row did migrate out of
        the profile (layer.py:1973 disappears, the consumer stands at
        34,2 % in threading.wait), but the load time ROSE -- PP2 36,7 -> 47,5
        s, PP1 50,3 -> 57,0 s. Reason: `post_load` runs per file SERIALLY in
        one worker, the eight workers only parallelize over files, and
        the sliding-window pipeline therefore has less warmup. The bottleneck
        moved, it did not get smaller.

        Therefore this path THROWS, instead of loading silently: a switch that
        loads a model wrongly must be loud. Whoever turns it back on
        requires first (1) a predicate that hits exactly the tensors that
        the consumer transposes, and (2) a pool that splits the keys of ONE
        file -- then the measured 1,55-1,96x take effect, without blocking
        the consumer (#68).
        """
        if not _transpose_in_worker():
            return tensor
        # #68a THE GUARD FALLS, BECAUSE ITS REASON IS GONE.
        #
        # It stood here because this worker's predicate was WIDER than
        # that of the consumer -- fnFL2v87 died on this ("size of tensor a
        # (2560) must match tensor b (80)"). Since df11022316 BOTH ask
        # same function (`ct_method_transposes`, on the method DES
        # LAYERS), and a test sets it against the same name list.
        #
        # THE SECOND REASON STAYS AND IS NOT RESOLVED HERE: "post_load
        # runs serially per file" -- this work runs in the file worker,
        # but per file in ONE Thread. Measured was therefore PP2 36,7 ->
        # 47,5 s. Whoever turns this switch on MUST measure the load time against
        # the run with it turned off; it is no free runner.
        #
        # DEFAULT STAYS OFF (`FLLIPER_LOAD_TRANSPOSE_IN_WORKER` not set),
        # and the consumer skips its own transpose below
        # THE SAME Env -- the work happens exactly once.
        _WORKER_TRANSPOSED[1] += 1
        layer = _ct_expert_layer_to_transpose(name, self)
        if layer is None:
            return tensor
        _WORKER_TRANSPOSED[0] += 1
        # #68e THE ACK STANDS AT THE LAYER, NICHT AN EINER ENV.
        #
        # The consumer only skips its own transposition
        # for layers that were HERE really transposed. Does this say
        # Worker for one tensor no -- layer not resolvable, method
        # not in the list -- then the consumer transposes itself.
        # Before, it read a process-wide env and skipped even then:
        # nobody transposed, and the boot died on "2560 vs 80".
        from flliper.srt.layers.moe.fused_moe_triton.layer import (
            CT_WORKER_TRANSPOSED_ATTR,
        )

        setattr(layer, CT_WORKER_TRANSPOSED_ATTR, True)
        return tensor.t()

    def weight_name_needed(self, name: str):
        """Loader veto BEFORE a checkpoint tensor is read (weight_utils
        pread_safetensors_file): True = read, False = skip, "meta" = hand
        load_weights a meta tensor of the right shape (the name is all it
        needs). fn1v/fn1w 2026-09-16: the mmap loader materialised 95 GB of
        PLE shards per rank that the checkpoint backend only maps by name,
        plus every expert of every layer on every rank."""
        if "rotary_emb.inv_freq" in name or "mtp" in name:
            return False  # load_weights drops these on the floor anyway
        if "visual" in name and self.language_model_only:
            return False
        # FORM B (WP11b): a routed-expert tensor of another tier is never read on this rank (the cold tier is
        # the host process's CPU arena, read from the checkpoint by formhp_construct, not by this loader).
        if formhp_active():
            from flliper.srt.formhp_construct import routed_expert_needed as _formhp_needed

            if not _formhp_needed(name, self._num_routed_experts_for_form_a() or 0):
                return False
        # FORM A (F3): a worker rank holds the ROUTED experts and nothing
        # else -- no attention, no GDN, no mixer, no embeddings, no lm_head,
        # no PLE, no router, no shared expert. Vetoing by NAME here rather
        # than skipping later in load_weights is the whole point: the tensor
        # is never read, so the 1.84 GiB of dense weights per worker never
        # touch the card. Inert on a classic boot -- no role plan installed
        # means this is False for every rank.
        if this_rank_is_form_a_worker() and not worker_keeps_parameter(
            name, self._num_routed_experts_for_form_a()
        ):
            return False
        local = name.replace("model.language_model.", "model.")
        lm = self.model
        start = int(getattr(lm, "start_layer", 0))
        end = int(getattr(lm, "end_layer", getattr(self.config, "num_hidden_layers", 1 << 30)))
        if not weight_layer_is_owned(local, start, end):
            return False
        if ".ngram_embedding.shard_" in name:
            emb = self._ple_ngram_embedding()
            if emb is not None and getattr(emb, "_ckpt_backend", False):
                return "meta"
            return True
        m = self._EXPERT_ID_RE.search(local)
        if m is not None:
            gid = int(m.group(1))
            rng = self._owned_expert_range()
            if rng is not None:
                lo, hi = rng
                if not lo <= gid < hi:
                    return False
            # NF-Bootzeit H2: group D does not read the rows P already put
            # into the shared store (store_adopt; inert everywhere else).
            moe = store_adopt_moe_layer(self, local)
            if moe is not None:
                from flliper.srt.layers.moe import store_adopt as _sa

                if _sa.veto_expert(moe, gid):
                    return False
        return True

    def _num_routed_experts_for_form_a(self):
        """`config.num_experts`, or None when it cannot be read.

        Used only to tell a ROUTED expert from the FUSED shared expert,
        which arrives under the same ``mlp.experts.<id>.`` name with
        id == num_experts (models/qwen3_5.py:2448-2452). None means "do not
        try", which keeps the fused shared expert on a worker -- wrong, but
        visible in the census, whereas guessing a count would be wrong and
        invisible.
        """
        n = getattr(self.config, "num_experts", None)
        return int(n) if isinstance(n, int) and n > 0 else None

    def _ple_ngram_embedding(self):
        for layer in getattr(self.model, "layers", ()):
            ple = getattr(layer, "ple", None)
            if ple is not None:
                return getattr(getattr(ple, "ple_embedding", None), "ngram_embedding", None)
        return None

    def _owned_expert_range(self):
        """(lo, hi) of the experts this rank holds under the expert-index shard
        (the same on every MoE layer), None when experts are not index-sharded."""
        cached = getattr(self, "_owned_expert_range_cache", "unset")
        if cached != "unset":
            return cached
        rng = None
        for layer in getattr(self.model, "layers", ()):
            experts = getattr(getattr(layer, "mlp", None), "experts", None)
            if experts is None:
                continue
            if getattr(experts, "_gguf_expert_shard", False):
                rng = tuple(int(x) for x in experts._gguf_expert_range)
            break
        self._owned_expert_range_cache = rng
        return rng

    def _load_qwen4_exp_ple_buffer(
        self,
        name: str,
        loaded_weight: torch.Tensor,
        buffers: dict,
        loaded_buffers: Set[str],
    ) -> bool:
        if ".ple.ple_embedding." not in name:
            return False
        buffer_name = name.rsplit(".", 1)[-1]
        if buffer_name.startswith("hashstats_"):
            return True
        if buffer_name == "token_lookup":
            return True
        if buffer_name not in {
            "layer_multipliers",
            "ngram_heads_offsets",
            "ngram_heads_vocab_sizes",
            "weight_scale",
        }:
            return False
        buffer = buffers.get(name)
        if buffer is None:
            return False
        if buffer.shape != loaded_weight.shape:
            raise ValueError(
                f"Shape mismatch for {name}: expected {tuple(buffer.shape)}, "
                f"got {tuple(loaded_weight.shape)}"
            )
        buffer.copy_(loaded_weight.to(device=buffer.device, dtype=buffer.dtype))
        loaded_buffers.add(name)
        return True

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            # Checkpoints use the qwen3.5 head-first in_proj layout,
            # matching Qwen3_5GatedDeltaNet's forward, not qwen3-next's group-first.
            ("in_proj_qkvz.", "in_proj_qkv.", (0, 1, 2)),
            ("in_proj_qkvz.", "in_proj_z.", 3),
            ("in_proj_ba.", "in_proj_b.", 0),
            ("in_proj_ba.", "in_proj_a.", 1),
        ]

        num_experts = getattr(self.config, "num_experts", None)
        expert_params_mapping = (
            FusedMoE.make_expert_params_mapping(
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=num_experts,
            )
            if num_experts is not None
            else []
        )
        fused_expert_params_mapping = [
            ("experts.w13_weight", "experts.gate_up_proj", 0, "w1"),
            ("experts.w2_weight", "experts.down_proj", 0, "w2"),
        ]
        from flliper.srt.model_loader.load_consumer import (
            ExpertLoadPool,
            consumer_threads,
            current_device_index,
        )

        expert_pool = ExpertLoadPool(
            consumer_threads(), device_index=current_device_index()
        )
        from flliper.srt.layers.moe import store_prefetch

        try:
            with expert_pool:
                loaded_params = self._load_weights_with_pool(
                    weights,
                    stacked_params_mapping=stacked_params_mapping,
                    expert_params_mapping=expert_params_mapping,
                    fused_expert_params_mapping=fused_expert_params_mapping,
                    num_experts=num_experts,
                    expert_pool=expert_pool,
                )
        finally:
            # BOOTZEIT 5c: every presplit of this load has run; what the
            # store prefetch opened and nobody took is dropped, census logged.
            store_prefetch.drain(what=type(self).__name__)
        logger.info(
            "Ladezeit-2 EXPERT-CONSUMER threads=%d submitted=%d completed=%d "
            "wait_slots_s=%.2f deferred_s=%.2f deferred_run=%d drain_wait_s=%.2f",
            expert_pool.threads,
            expert_pool.submitted,
            expert_pool.completed,
            expert_pool.wait_slots_s,
            expert_pool.deferred_s,
            expert_pool.deferred_run,
            expert_pool.drain_wait_s,
        )
        return loaded_params

    def _load_weights_with_pool(
        self,
        weights: Iterable[Tuple[str, torch.Tensor]],
        *,
        stacked_params_mapping,
        expert_params_mapping,
        fused_expert_params_mapping,
        num_experts,
        expert_pool,
    ):
        ignore_suffixes = (
            ".bias",
            "_bias",
            ".k_scale",
            "_k_scale",
            ".v_scale",
            "_v_scale",
            ".weight_scale_inv",
            "_weight_scale_inv",
            ".input_scale_inv",
            "_input_scale_inv",
            "_weight_scale",
            "_input_scale",
        )

        def load_fused_expert_weights(
            name: str,
            params_dict: dict,
            loaded_weight: torch.Tensor,
            shard_id: str,
            num_experts: int,
        ) -> bool:
            if name not in params_dict:
                return False
            if formhp_active():
                raise ValueError(
                    "FORMHP: fused 3-D expert tensors (gate_up_proj / down_proj stacked over all experts) cannot be "
                    "mapped to tier slots; Form B loads per-expert ModelOpt NVFP4 tensors"
                )
            param = params_dict[name]
            weight_loader = param.weight_loader
            for expert_id in range(num_experts):
                weight_loader(
                    param,
                    loaded_weight[expert_id],
                    name,
                    shard_id,
                    expert_id,
                )
            return True

        def copy_ple_rows_to_tp_embedding(
            emb, loaded_weight: torch.Tensor, row_start: int, row_end: int
        ) -> None:
            tp_start = emb.shard_indices.org_vocab_start_index
            tp_end = emb.shard_indices.org_vocab_end_index
            ov_start = max(row_start, tp_start)
            ov_end = min(row_end, tp_end)
            if ov_start < ov_end:
                local_start = ov_start - tp_start
                src_start = ov_start - row_start
                n_rows = ov_end - ov_start
                emb.weight.data[local_start : local_start + n_rows].copy_(
                    loaded_weight[src_start : src_start + n_rows].to(
                        device=emb.weight.device, dtype=emb.weight.dtype
                    )
                )

        def load_qwen4_exp_ple_shard(name: str, loaded_weight: torch.Tensor) -> bool:
            if ".ngram_embedding.shard_" not in name:
                return False
            import re

            match = re.search(r"\.ngram_embedding\.shard_(\d+)\.weight$", name)
            if not match:
                return False
            shard_idx = int(match.group(1))
            mod_prefix = name[: name.index(".ngram_embedding.shard_")]
            ple_mod = ple_modules.get(mod_prefix)
            if ple_mod is None:
                return False
            emb = ple_mod.ngram_embedding
            if getattr(emb, "_ckpt_backend", False):
                # checkpoint backend: nothing is copied; map the shards once.
                if emb._ckpt_table is None:
                    from flliper.srt.models.qwen4_exp_ple_table import (
                        map_ple_table_from_checkpoint,
                    )
                    from flliper.srt.runtime_context import get_server_args

                    shard_size = (
                        emb.org_vocab_size + ple_num_sync_shards - 1
                    ) // ple_num_sync_shards
                    emb.attach_checkpoint_table(
                        map_ple_table_from_checkpoint(
                            get_server_args().model_path,
                            name[: name.index(".shard_")],
                            shard_rows=shard_size,
                            total_rows=emb.org_vocab_size,
                            embedding_dim=emb.embedding_dim,
                        )
                    )
                loaded_shard_params.add(f"{mod_prefix}.ngram_embedding.weight")
                return True
            if (
                loaded_weight.dtype == torch.float8_e4m3fn
                and emb.weight.dtype != torch.float8_e4m3fn
            ):
                if isinstance(emb, Qwen4ExpPinnedHostEmbedding):
                    # offload gathers from pinned host memory; a swapped-in
                    # pageable tensor would fault in the Triton kernel.
                    raise ValueError(
                        "fp8 PLE auto-switch is unsupported with "
                        "ple_offload_embedding; set "
                        'text_config.ple_embedding_dtype="float8_e4m3fn" instead'
                    )
                logger.info(
                    "PLE embedding switched to fp8 storage: %s (%s)",
                    mod_prefix,
                    tuple(emb.weight.data.shape),
                )
                old_weight_data = emb.weight.data
                # StartupWeightLoadManager enforces tensor identity/dtype; this
                # swap breaks that contract if the model is ever enrolled.
                emb.weight = torch.nn.Parameter(
                    torch.empty_like(old_weight_data, dtype=torch.float8_e4m3fn),
                    requires_grad=False,
                )
                del old_weight_data
                # params_dict was snapshotted before the loop; drop the stale
                # entry or it pins the old bf16 storage until load end.
                params_dict.pop(f"{mod_prefix}.ngram_embedding.weight", None)
                torch.cuda.empty_cache()
            if (
                emb.weight.dtype == torch.float8_e4m3fn
                and loaded_weight.dtype != torch.float8_e4m3fn
            ):
                if not getattr(load_qwen4_exp_ple_shard, "_warned_downcast", False):
                    load_qwen4_exp_ple_shard._warned_downcast = True
                    logger.warning(
                        "PLE checkpoint shards are %s but the embedding storage "
                        "is fp8 (ple_embedding_dtype / fp8 quant config); "
                        "downcasting is lossy",
                        loaded_weight.dtype,
                    )
            shard_size = (
                emb.org_vocab_size + ple_num_sync_shards - 1
            ) // ple_num_sync_shards
            shard_start = shard_idx * shard_size
            actual_rows = loaded_weight.shape[0]
            shard_end = shard_start + actual_rows
            copy_ple_rows_to_tp_embedding(emb, loaded_weight, shard_start, shard_end)
            loaded_shard_params.add(f"{mod_prefix}.ngram_embedding.weight")
            return True

        def load_qwen4_exp_ple_gguf_table(name: str, loaded_weight: torch.Tensor) -> bool:
            """NF-GGUF G2: the marker the GGUF adapter yields for the IQ4_NL PLE
            table (its location, not its 28.8 GB payload)."""
            suffix = f".ngram_embedding.{PLE_TABLE_MARKER_LEAF}"
            if not name.endswith(suffix):
                return False
            mod_prefix = name[: -len(suffix)]
            ple_mod = ple_modules.get(mod_prefix)
            if ple_mod is None:
                # a rank that builds no PLE (Form A worker, other PP stage)
                logger.debug("PLE GGUF marker %s: no PLE module on this rank", name)
                return True
            emb = ple_mod.ngram_embedding
            if not getattr(emb, "_ckpt_backend", False):
                raise ValueError(
                    "a GGUF export carries the PLE n-gram table as one IQ4_NL tensor "
                    "(28.8 GB for Qwen3.8-Flash-Next); it is only mapped, never copied "
                    "or dequantised whole. Boot with --ple-offload-embedding "
                    "--ple-offload-backend checkpoint"
                )
            if emb._ckpt_table is None:
                emb.attach_gguf_table(
                    map_ple_table_from_gguf(
                        decode_ple_table_marker(loaded_weight),
                        total_rows=emb.org_vocab_size,
                        embedding_dim=emb.embedding_dim,
                    )
                )
            loaded_shard_params.add(f"{mod_prefix}.ngram_embedding.weight")
            return True

        def load_qwen4_exp_ple_exl3_table(name: str, loaded_weight: torch.Tensor) -> bool:
            """formhp-exl3-1121: the marker of an EXL3 checkpoint's PLE n-gram table (``ngram_embedding.safetensors`` beside the
            shards: 36.4 GiB of row-coded trellis; the marker is its place, yielded by the dense cache). The table is mapped,
            never copied; its rows take the checkpoint table's movers and are decoded on the gathered bytes
            (``qwen4_exp_ple_exl3.Exl3MappedPleTable``, the twin of the GGUF table)."""
            suffix = f".ngram_embedding.{PLE_EXL3_MARKER_LEAF}"
            if not name.endswith(suffix):
                return False
            mod_prefix = name[: -len(suffix)]
            ple_mod = ple_modules.get(mod_prefix)
            if ple_mod is None:
                # a rank that builds no PLE (Form A worker, other PP stage)
                logger.debug("PLE EXL3 marker %s: no PLE module on this rank", name)
                return True
            emb = ple_mod.ngram_embedding
            if not getattr(emb, "_ckpt_backend", False):
                raise ValueError(
                    "an EXL3 checkpoint carries the PLE n-gram table as one row-coded trellis tensor "
                    "(36.4 GiB for Qwen3.8-Flash-Next); it is only mapped, never copied or decoded "
                    "whole. Boot with --ple-offload-embedding --ple-offload-backend checkpoint"
                )
            if emb._ckpt_table is None:
                from flliper.srt.runtime_context import get_server_args

                emb.attach_gguf_table(
                    Exl3MappedPleTable(
                        exl3_ple_table_path(str(get_server_args().model_path)),
                        total_rows=emb.org_vocab_size,
                        embedding_dim=emb.embedding_dim,
                    )
                )
            loaded_shard_params.add(f"{mod_prefix}.ngram_embedding.weight")
            return True

        params_dict = dict(self.named_parameters(remove_duplicate=False))
        buffers = dict(self.named_buffers())

        ple_modules = {
            mod_name: mod
            for mod_name, mod in self.named_modules()
            if isinstance(mod, Qwen4ExpNGramEmbedding)
        }
        text_config = getattr(self.config, "text_config", self.config)
        ple_num_sync_shards = int(
            getattr(
                text_config,
                "split_ngram_parts",
                getattr(self.config, "split_ngram_parts", 512),
            )
        )
        loaded_params: Set[str] = set()
        loaded_buffers: Set[str] = set()
        loaded_shard_params: Set[str] = set()
        skipped_visual_count = 0
        hc_packed_pending: dict = {}
        # WP5: this stage's decoder layer range (whole model when PP is off).
        pp_start_layer = int(getattr(self.model, "start_layer", 0))
        pp_end_layer = int(
            getattr(self.model, "end_layer", getattr(self.config, "num_hidden_layers", 1 << 30))
        )
        skipped_foreign_layer_count = 0
        # BOOTZEIT 5: the non-fused expert mapping (3 x num_experts entries)
        # is looked up, not scanned -- same entries, same order, the loop
        # body below is unchanged (model_loader/expert_mapping_index.py).
        expert_mapping_index = _expert_mapping_index(expert_params_mapping)

        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if "mtp" in name:
                continue
            if "visual" in name and self.language_model_only:
                skipped_visual_count += 1
                continue
            if "language_model" in name:
                name = name.replace("model.language_model.", "model.")
            if not weight_layer_is_owned(name, pp_start_layer, pp_end_layer):
                skipped_foreign_layer_count += 1
                continue
            if mixer_is_foreign(self.model, name):
                continue
            if ".self_attn." in name:
                name = name.replace(".self_attn", "")
            if name.endswith(".k_proj.k_scale"):
                name = name.replace(".k_proj.k_scale", ".attn.k_scale")
            elif name.endswith(".v_proj.v_scale"):
                name = name.replace(".v_proj.v_scale", ".attn.v_scale")

            if load_packed_hc_linear(hc_packed_pending, name, loaded_weight, params_dict):
                continue
            if self._load_qwen4_exp_ple_buffer(
                name, loaded_weight, buffers, loaded_buffers
            ):
                continue
            if load_qwen4_exp_ple_gguf_table(name, loaded_weight):
                continue
            if load_qwen4_exp_ple_exl3_table(name, loaded_weight):
                continue
            if load_qwen4_exp_ple_shard(name, loaded_weight):
                continue
            if ".ple.ple_embedding.ngram_embedding." in name and name.endswith(
                (".qweight", ".qweight_type")
            ):
                raise ValueError(
                    f"GGUF PLE table arrived through the weight stream ({name}): the "
                    "28.8 GB payload would be copied. The GGUF loader must build its "
                    "iterator from adapter.stream_name_map()"
                )
            if ".ple.ple_embedding.ngram_embedding." in name and name.endswith(
                ".weight"
            ):
                raise ValueError(
                    f"unsupported PLE weight layout (expected shard_N shards): {name}"
                )

            if (
                self.config.tie_word_embeddings
                and self.pp_group.is_last_rank
                and "model.embed_tokens.weight" in name
                and "lm_head.weight" in params_dict
            ):
                lm_head_param = params_dict["lm_head.weight"]
                weight_loader = getattr(
                    lm_head_param, "weight_loader", default_weight_loader
                )
                weight_loader(lm_head_param, loaded_weight)

            layer_id = get_layer_id(name)
            if layer_id is not None and (
                layer_id < self.start_layer or layer_id >= self.end_layer
            ):
                continue

            is_fused_expert = (
                "experts.gate_up_proj" in name or "experts.down_proj" in name
            )

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if "visual" in name or "mlp.experts" in name:
                    continue
                mapped_name = name.replace(weight_name, param_name)
                if (
                    mapped_name.endswith(ignore_suffixes)
                    and mapped_name not in params_dict
                ):
                    continue
                if mapped_name not in params_dict:
                    continue
                param = params_dict[mapped_name]
                param.weight_loader(param, loaded_weight, shard_id)
                name = mapped_name
                break
            else:
                is_expert_weight = False
                if is_fused_expert:
                    current_expert_params_mapping = fused_expert_params_mapping
                elif expert_mapping_index is not None:
                    current_expert_params_mapping = expert_mapping_index.candidates(
                        name
                    )
                else:
                    current_expert_params_mapping = expert_params_mapping
                for mapping in current_expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    if "visual" in name or self.config.encoder_only:
                        continue
                    is_expert_weight = True
                    mapped_name = name.replace(weight_name, param_name)
                    if is_fused_expert:
                        if "experts.gate_up_proj" in name:
                            gate_weight, up_weight = loaded_weight.chunk(2, dim=-2)
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                gate_weight,
                                "w1",
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                up_weight,
                                "w3",
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                        else:
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                loaded_weight,
                                shard_id,
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                    else:
                        if (
                            mapped_name.endswith(ignore_suffixes)
                            and mapped_name not in params_dict
                        ):
                            continue
                        param = params_dict[mapped_name]
                        if formhp_active() and expert_id < num_experts:
                            # FORM B (WP11b): logical id -> slot of this rank's tier module; another tier's
                            # expert is not loaded (weight_name_needed already vetoed its read).
                            from flliper.srt.formhp_construct import expert_slot_for_load as _formhp_slot

                            _lm = re.search(r"layers\.(\d+)\.", mapped_name)
                            _slot = (
                                _formhp_slot(int(_lm.group(1)), expert_id)
                                if _lm is not None
                                else expert_id
                            )
                            if _slot is None:
                                name = mapped_name
                                break
                            expert_id = _slot
                        # Ladezeit 2: the expert shards land through the
                        # consumer pool (load_consumer.py); serial when
                        # FLLIPER_LOAD_CONSUMER_THREADS=0
                        expert_pool.submit(
                            param.weight_loader,
                            param,
                            loaded_weight,
                            mapped_name,
                            shard_id=shard_id,
                            expert_id=expert_id,
                        )
                    name = mapped_name
                    break
                else:
                    if is_expert_weight:
                        continue
                    if "visual" in name:
                        name = name.replace("attn.qkv.", "attn.qkv_proj.")
                        name = name.replace("model.visual.", "visual.")
                    if name.endswith(ignore_suffixes) and name not in params_dict:
                        continue
                    if name.endswith("_scale") and name not in params_dict:
                        # fn7r (19.09., PP=3): a stage that does not own the
                        # module sees its GROUP scales too (lm_head.weight_scale,
                        # 4.97 M elements on PP1) -- only a scalar scale is the
                        # "must be 1.0" case; a foreign module's scale is skipped.
                        if loaded_weight.numel() == 1:
                            assert abs(loaded_weight.item() - 1.0) < 1e-6, (
                                f"Expected 1.0, got {loaded_weight.item()} in skipped {name}"
                            )
                        continue
                    if name in params_dict:
                        param = params_dict[name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight)
                    else:
                        # G13 (stage-A boot 12.10.2026): on a Form A WORKER (rank-tp-ratio 0) this line is
                        # EXPECTED for every dense tensor -- embed_tokens, lm_head, attention, GDN, hyper-
                        # connection, PLE, shared expert (1230 lines per worker, 0 on the host rank). The
                        # worker builds only routed experts + router (rank_role.worker_keeps_parameter); the
                        # safetensors loader never reads such tensors (weight_name_needed above), the GGUF
                        # stream delivers them all and they end here. Not an error: no routed expert and no
                        # router name is among them (test_gguf_g13_cold_tier_pool_map_1012).
                        logger.warning(
                            "Parameter %s not found while loading Qwen4-Exp VL weights",
                            name,
                        )
                        continue
            loaded_params.add(name)

        loaded_params.update(loaded_buffers)
        loaded_params.update(loaded_shard_params)
        if hc_packed_pending:
            raise ValueError(
                "packed hyper-connection weights without their scale (or vice versa): "
                f"{sorted(hc_packed_pending)}"
            )

        if skipped_foreign_layer_count > 0:
            logger.info(
                "[pp] Qwen4 load_weights: skipped %d tensors of layers outside "
                "this stage [%d, %d)",
                skipped_foreign_layer_count,
                pp_start_layer,
                pp_end_layer,
            )
        if skipped_visual_count > 0:
            logger.info(
                f"[language_model_only] Qwen4 load_weights: skipped "
                f"{skipped_visual_count} visual weights"
            )

        # H79: the fusion's census, one line per rank. On a Weg-2 flip rank
        # every layer that would fuse reads `reason=pdflip-flip` (the flip form
        # keeps qkvz/ba in their own band storages, no 80 MiB hole per layer);
        # outside Weg-2 `tags=` names the band of each fused block and
        # `unbanded` the ones fused outside any band.
        _fuse_status = [
            module.finalize_fused_in_proj()
            for module in self.modules()
            if isinstance(module, Qwen3_5GatedDeltaNet)
        ]
        if _fuse_status:
            logger.info(
                "%s", Qwen3_5GatedDeltaNet.fused_in_proj_census_line(_fuse_status)
            )

        # #68f: the switch says what it should -- this number says what it
        # TAT. gedreht=0 bei eingeschaltetem Schalter heisst: das Praedikat
        # said no for each tensor (w59) or the env did not arrive
        # (w58); the load time then measures the OLD form, not the new one.
        _rotated, _offered = worker_transpose_counts()
        logger.info(
            "#68 WORKER-TRANSPOSE: gedreht=%d von angeboten=%d (Schalter %s)",
            _rotated,
            _offered,
            "an" if _transpose_in_worker() else "aus",
        )
        # BOOTZEIT 5: says whether the index took the lookups (a switch that
        # never engaged and one that did not help must read differently).
        logger.info(
            "BOOTZEIT5 EXPERT-MAPPING index=%s entries=%d unindexed=%s lookups=%s",
            "on" if expert_mapping_index is not None else "off",
            len(expert_params_mapping),
            expert_mapping_index.unindexed if expert_mapping_index is not None else "-",
            expert_mapping_index.lookups if expert_mapping_index is not None else "-",
        )

        return loaded_params

    def precompile_kernels_after_loading(self) -> None:
        from flliper.srt.layers.quantization.unquant import precompile_splitk_tactics

        if precompile_splitk_tactics():
            logger.info("Precompiled BF16 split-K GEMM tactics for Qwen4-Exp")

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        text_config = getattr(config, "text_config", config)
        if getattr(text_config, "num_experts", None) is None:
            return None
        return ModelConfigForExpertLocation(
            num_layers=text_config.num_hidden_layers,
            num_logical_experts=text_config.num_experts,
            num_groups=None,
        )


EntryClass = [Qwen4ExpForConditionalGeneration]
