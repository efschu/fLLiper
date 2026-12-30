from flliper.srt.formhp_capture_gate import gated_pin as _gated_pin, gated_pin_if as _gated_pin_if  # capgate-1103: capture-unsafe pinned alloc under the gate
import os
import logging
import math
import threading
from typing import Any, Callable, List, Optional, Tuple
from dataclasses import replace
from typing import List, Optional, Tuple

import torch

from flliper.kernels.ops.speculative.cache_locs import (
    assign_extend_cache_locs_func,
    rebuild_compact_draft_req_to_token_func,
)
from flliper.kernels.ops.speculative.dflash import (
    _compute_dflash_accept_bonus_triton_unchecked,
    _prepare_dflash_draft_block_unchecked,
)
from flliper.srt.speculative import formhp_cxx_tail as _cxx_tail_mod  # formhp-cxxloop-1029
from flliper.srt.speculative import formhp_df_full as _df_full_mod  # cxx-dauerschleife-1105 S2b
from flliper.srt.speculative import formhp_penalties as _penalties_mod  # FORMHP-PENALTY: penalties counted on the card
from flliper.srt.speculative import spec_grammar_overlap as _grammar_overlap  # qwen-1225 (SGLang #31488)
from flliper.srt.speculative.dspark_components.kernels.dspark_accept import (
    accept_sampling,
)
from flliper.srt.distributed import get_tp_group
from flliper.srt.environ import envs
from flliper.srt.layers.logits_processor import should_apply_lm_head_quant_method
from flliper.srt.managers.schedule_batch import ScheduleBatch
from flliper.srt.managers.scheduler import GenerationBatchResult
from flliper.srt.managers.tp_worker import TpModelWorker
from flliper.srt.managers.pdflip_d_hostgap import meter as _d_hostgap_meter
from flliper.srt.managers.pdflip_d_hostgap import split_mark as _d_hostgap_split_mark
from flliper.srt.speculative.dflash_host_split import DflashRoundSplit
from flliper.srt import formhp_dstep as _dstep
from flliper.srt import formhp_tailclock as _tailclock
from flliper.srt import formhp_round_gate as _round_gate
from flliper.srt import formhp_prewait as _prewait

try:  # formhp-pkgb-1027: the decode round tail in C++/CUDA (FLLIPER_FORMHP_ROUNDTAIL_CPP, default on; None = the torch chains)
    from flliper.srt.layers.moe.formhp_csrc import formhp_round_tail as _rt
except Exception:  # noqa: BLE001 -- the eager chains run
    _rt = None
from flliper.srt.managers.pdflip_d_hostgap import (
    early_draft_window_exact as _early_draft_window_exact,
)
from flliper.srt.model_executor.cuda_graph_config import Backend
from flliper.srt.models.qwen4_exp_ple_decode_pread import (
    arm_ple_verify_gate,
    begin_ple_verify_stage,
    disarm_ple_verify_gate,
    finish_ple_verify_stage,
    post_ple_bonus_stage,
)
from flliper.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
    compute_position,
)
from flliper.srt.server_args import ServerArgs
from flliper.srt.speculative.base_spec_worker import BaseSpecWorker
from flliper.srt.speculative import formhp_adaptive_k_rt as _ak_rt_mod  # formhp-adaptk-1028 (FORMHP-ADAPTIVE-K)
from flliper.srt.speculative.dflash_info import DFlashVerifyInput
from flliper.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from flliper.srt.speculative.dflash_utils import (
    apply_dflash_verify_logits_adjustments,
    can_dflash_use_fused_qkv_proj,
    compute_dflash_correct_drafts_and_bonus,
    compute_dflash_sampling_correct_drafts_and_bonus,
    is_dense_head_weight,
    is_dflash_sampling_verify_available,
    parse_dflash_draft_config,
    SELECTOR_Q_GUARD_STATS,
    selector_q_guard_scatter,
)
from flliper.srt.speculative.draft_worker_common import (
    build_block_pos_offsets,
    build_draft_tp_worker,
    make_draft_block_spec_info,
    make_draft_input_v2,
    make_draft_sampler_capture_hook,
)
from flliper.srt.speculative.dspark_components.dspark_draft import resolve_greedy_mask
from flliper.srt.speculative.spec_info import SpeculativeAlgorithm
from flliper.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from flliper.srt.speculative.spec_utils import (
    assign_req_to_token_pool_func,
    capture_safe_tp_broadcast,
    mamba_track_grid,
    prepare_mamba_track_for_verify,
)
from flliper.srt.utils import is_cuda, is_hip, is_npu

_is_npu = is_npu()


logger = logging.getLogger(__name__)


class DraftGraphCaptureDefect(RuntimeError):
    """formhp-bootfix-1110: the Form B solo host's draft decode cuda graph could not be captured. The drafter is never left EAGER silently (never eager): the boot ends with this
    named defect, unless ``FLLIPER_FORMHP_DRAFT_GRAPH_EAGER_OK=1`` (the user's explicit switch) keeps the old named fallback."""


def _draft_is_oom(exc: BaseException) -> bool:
    from flliper.srt import formhp_capture_place as _cp

    return _cp.is_oom(exc)


def _draft_failed_alloc_mib(exc: BaseException) -> float:
    """The allocation the OOM names ("Tried to allocate 256.00 MiB"), 0 when it names none."""
    from flliper.srt import formhp_capture_place as _cp

    return _cp.failed_alloc_mib(exc)


def _draft_place_wait(worker, need_gb: float) -> float:
    """formhp-bootfix-1110: release the place this process can give and wait, bounded (``formhp_capture_place.place_wait``), for the free bytes to cover ``need_gb``. -> the last free (GB)."""
    from flliper.srt import formhp_capture_place as _cp

    return _cp.place_wait(worker.device, worker.gpu_id, need_gb)


def _draft_capture_defect(worker, exc: BaseException, attempts: int) -> bool:
    """formhp-bootfix-1110: the capture is lost for good. Named defect (ends the boot), or -- only with the user's switch -- the old named eager fallback."""
    if envs.FLLIPER_FORMHP_DRAFT_GRAPH_EAGER_OK.get():
        worker._formhp_draft_eager_fallback(exc)
        return False
    msg = (
        f"FORMHP-DRAFT-GRAPH DEFECT: the draft decode cuda graph capture failed after {attempts} attempt(s): {type(exc).__name__}: "
        f"{(str(exc).splitlines()[0] if str(exc) else '')[:300]} -- the drafter is never left eager; the boot ends here. "
        f"The place for the draft capture must be a boot post the Hauptverteiler books BEFORE the expert first placement "
        f"(FLLIPER_FORMHP_DRAFT_GRAPH_EAGER_OK=1 = the old named eager fallback, the decision only)"
    )
    logger.error(msg)
    raise DraftGraphCaptureDefect(msg) from exc


def _draft_capture_placed(worker) -> bool:
    """formhp-bootfix-1110: ``init_cuda_graphs(capture_decode_cuda_graph=True)`` with a named retry after an OOM (place released, bounded wait), a defect when it stays lost."""
    from flliper.srt.formhp_vram_ledger import NEAR_OOM_MIB

    attempts = 1 + max(0, int(envs.FLLIPER_FORMHP_DRAFT_GRAPH_RETRIES.get()))
    last: Optional[BaseException] = None
    for n in range(1, attempts + 1):
        try:
            worker._draft_worker.init_cuda_graphs(capture_decode_cuda_graph=True)
        except Exception as exc:  # noqa: BLE001 -- classified below, never swallowed
            last = exc
            if not _draft_is_oom(exc):
                return _draft_capture_defect(worker, exc, n)
            need_gb = (_draft_failed_alloc_mib(exc) + float(NEAR_OOM_MIB)) / 1024.0
            if n < attempts:
                free = _draft_place_wait(worker, need_gb)
                logger.warning(
                    "FORMHP-DRAFT-GRAPH OOM attempt %d/%d: %s: %s -- place released (empty_cache), free now %.2f GB against the %.2f GB the capture asked "
                    "(failed allocation + near-OOM line); capturing again",
                    n, attempts, type(exc).__name__, (str(exc).splitlines()[0] if str(exc) else "")[:200], free, need_gb,
                )
            continue
        if n > 1:
            logger.info("FORMHP-DRAFT-GRAPH CAPTURED after %d attempt(s) (the earlier OOM(s) released the place)", n)
        return True
    return _draft_capture_defect(worker, last, attempts)


def _verify_vocab_round_note(worker, path: str) -> None:
    """FLLIPER_DFLASH_VERIFY_VOCAB_ARGMAX, LS12 (30.09.) metal proof: how many
    verify rounds took the vocab-parallel argmax vs. the local-shard gather.
    Logged when the round total reaches 1, 2, 4, 8 ... -- log2(N)+1 lines."""
    c = worker.__dict__.setdefault("_verify_vocab_rounds", {"argmax": 0, "gather": 0})
    c[path] += 1
    n = c["argmax"] + c["gather"]
    if n & (n - 1) == 0:
        logger.info("DFLASH-VERIFY-VOCAB-ARGMAX rounds=%d argmax=%d gather=%d "
                    "(argmax = one [rows,2] all_gather instead of the [rows,vocab] one)",
                    n, c["argmax"], c["gather"])

_FusedKVMaterializeHelper = None


ACCEPT_SYNC_FUSED_ENV = "FLLIPER_DFLASH_ACCEPT_SYNC_FUSED"


def accept_sync_fused_on() -> bool:
    """FLLIPER_DFLASH_ACCEPT_SYNC_FUSED: an explicitly set value decides as
    always (only ``1`` arms); unset or blank takes the published form's profile
    default (27B row 24h, ``ModelProfile.d_hostgap_levers``: qwen27b on,
    nextflash off; no form: off). Rank-uniform: rank 0 broadcasts, every rank
    of the group reads the same form."""
    raw = os.environ.get(ACCEPT_SYNC_FUSED_ENV, "")
    if raw.strip():
        return raw == "1"
    try:
        from flliper.srt.pdflip.form import profile_switch_default

        return bool(profile_switch_default(ACCEPT_SYNC_FUSED_ENV, False))
    except Exception:  # noqa: BLE001 -- no form module: the code default off
        return False


def _get_fused_kv_materialize_helper():
    global _FusedKVMaterializeHelper
    if _FusedKVMaterializeHelper is None:
        from flliper.kernels.ops.speculative.fused_kv_materialize import (
            FusedKVMaterializeHelper,
        )

        _FusedKVMaterializeHelper = FusedKVMaterializeHelper
    return _FusedKVMaterializeHelper


def _resolve_lm_head_compute(lm_head, context: str):
    """Pick how DFLASH draft sampling must turn hidden states into logits.

    Returns ``(dense_weight, quant_method)`` with exactly one of the two set:

    * a dense float ``.weight`` -> the direct ``hidden @ weight.T`` this worker
      has always used. EVERY head that worked before lands here (dense HF /
      FP8-checkpoint targets keep an unquantized bf16 lm_head), so that path
      stays byte-identical.
    * no dense ``.weight`` -> a quantized-resident head, i.e. a GGUF ``lm_head``
      the loader keeps packed as ``qweight`` + ``GGUFEmbeddingMethod``
      (``layers/quantization/gguf.py``: a VocabParallelEmbedding only gets a
      dense weight when it is listed in ``modules_to_not_convert``). Then the
      logits are computed through the head's OWN ``quant_method.apply``, gated
      by the very predicate ``LogitsProcessor._compute_lm_head`` uses
      (``should_apply_lm_head_quant_method``). Draft sampling therefore runs
      the exact kernel (``fused_mul_mat_gguf``) the target verify runs, so the
      draft argmax is consistent with the logits the verify scores. This
      mirrors how the NEXTN rung reuses the packed lm_head MODULE
      (``models/qwen3_5_mtp.py: set_embed_and_head_modules``) and how
      llama.cpp's DFlash builds its logits over the quantized output tensor
      (``build_lora_mm(output, cur)``, PR ggml-org/llama.cpp#22105). No dense
      copy of the head is materialized on purpose: that would change the base
      target's own verify numerics and cost ~1-1.5 GB of VRAM.

    Raises when the head offers neither.
    """
    from flliper.srt.layers.logits_processor import should_apply_lm_head_quant_method

    weight = getattr(lm_head, "weight", None)
    if is_dense_head_weight(weight):  # an e4m3 head (formhp-fp8) is floating point but NOT a dense matrix
        return weight, None
    quant_method = getattr(lm_head, "quant_method", None)
    if should_apply_lm_head_quant_method(lm_head, quant_method):
        return None, quant_method
    raise NotImplementedError(
        f"{context} requires the target lm_head to expose either a dense "
        "floating-point `.weight` or a quantized module whose `quant_method` "
        "computes the logits (as a GGUF-resident head does); got "
        f"{type(lm_head).__name__} with neither."
    )


class _DflashDraftSampler:
    """Capture-safe greedy argmax over the target LM head, run inside the draft
    cuda graph so the draft sampling is captured and counted in fwd_occupancy.
    DFLASH's draft has no head of its own; it borrows the target `lm_head`.
    tp=1 / no-added-vocab only; TP>1 stays eager in the worker.
    """

    def __init__(self, *, weight, block_size, num_org, org_vocab_start, max_bs, tp_group=None):
        self.weight = weight
        self.block_size = int(block_size)
        self.num_org = int(num_org)
        self.org_vocab_start = int(org_vocab_start)
        self.tp_group = tp_group
        self.tp_size = int(tp_group.world_size) if tp_group is not None else 1
        max_tokens = int(max_bs) * (self.block_size - 1)
        device = weight.device
        self.out = torch.empty((max_tokens,), dtype=torch.int64, device=device)
        if self.tp_size > 1:
            # Static buffers (fixed addresses) keep the in-graph select replay-safe.
            self.local_max = torch.empty(
                (max_tokens,), dtype=weight.dtype, device=device
            )
            self.local_arg = torch.empty(
                (max_tokens,), dtype=torch.int64, device=device
            )
            self.gathered_max = torch.empty(
                (self.tp_size * max_tokens,), dtype=weight.dtype, device=device
            )
            self.gathered_ids = torch.empty(
                (self.tp_size * max_tokens,), dtype=torch.int64, device=device
            )
            self.best_rank = torch.empty(
                (1, max_tokens), dtype=torch.int64, device=device
            )
            self.selected_ids = torch.empty(
                (1, max_tokens), dtype=torch.int64, device=device
            )

    def __call__(self, hidden_states, input_ids=None):
        # draft tokens are block positions 1: (pos 0 is the seeded bonus token)
        bs = hidden_states.shape[0] // self.block_size
        hs = hidden_states.view(bs, self.block_size, -1)[:, 1:, :].reshape(
            -1, hidden_states.shape[-1]
        )
        if hs.dtype != self.weight.dtype:
            hs = hs.to(self.weight.dtype)
        logits = torch.matmul(hs, self.weight[: self.num_org].T)
        tokens = torch.argmax(logits, dim=-1).to(torch.long)
        if self.org_vocab_start:
            tokens += self.org_vocab_start
        self.out[: tokens.shape[0]].copy_(tokens)


def _ple_verify_stage_begin(target_runner, batch, verify_input):
    """formhp-hostlayer-1026: the verify round's PLE rows staged by the pread
    workers, as ``EAGLEWorkerV2.verify`` does (fnFL2 H40/H69/H73) -- until now
    only EAGLE called it, so a DFLASH verify ran the graph's staged/gated PLE
    gather un-armed and read EVERY row (rows x 16 n-gram heads) through HMM
    from the mmapped checkpoint table: GPU page faults on file-backed pages
    at the head of the captured verify (formb17: zero PLE-DECODE-PREAD round
    lines with the 8 autonomous workers up; FORMHP-GRAPHCLOCK outside ~100 ms).

    After the draft (its tokens are ``verify_input.draft_token`` =
    ``[bonus, d1 .. dk]`` per request, the EAGLE row layout): post the round
    (autonomous: the workers hash + pread, the gate is armed) or queue the
    D2H (H40) and arm a host-released gate (H69); a non-autonomous stage is
    staged here, before the launch (the H40 order). None = nothing to stage
    (no PLE stager in this process, idle batch, a shape the stage does not
    hold) -- the round runs exactly as before."""
    stage = begin_ple_verify_stage(
        getattr(target_runner, "model", None),
        getattr(target_runner, "req_to_token_pool", None),
        batch,
        verify_input,
    )
    stage = arm_ple_verify_gate(stage)
    finish_ple_verify_stage(stage)
    return stage


def _ple_bonus_stage_post(target_runner, batch, bonus_tokens, width: int) -> bool:
    """formhp-hostlayer-1026 (fnFL2 H73 bonus-early, as EAGLE): after the
    accept committed the n-gram history, post ``[history | bonus]`` so the
    workers read the NEXT verify row's first rows while the draft runs."""
    return post_ple_bonus_stage(
        getattr(target_runner, "model", None),
        getattr(target_runner, "req_to_token_pool", None),
        batch,
        bonus_tokens,
        int(width),
    )


def _commit_accept(candidates, accept_len, bonus_tokens):
    """The committed block: drafted tokens shifted left, the bonus at the accept
    boundary. Returns it with the commit lengths."""
    out_tokens = torch.empty_like(candidates, dtype=torch.int64)
    out_tokens[:, :-1].copy_(candidates[:, 1:])
    out_tokens[:, -1].fill_(0)
    out_tokens.scatter_(1, accept_len.to(torch.int64)[:, None], bonus_tokens[:, None])
    return out_tokens, accept_len.to(torch.int32) + 1


def compact_draft_lens_exact_host(
    host_seq_lens: torch.Tensor, window: int, page_size: int, out: torch.Tensor
) -> None:
    """Host twin of ``DFlashWorkerV2._compute_compact_draft_seq_lens`` (formhp-dstep-1026):
    ``len - aligned_start`` with ``visible = min(len, window)``, ``start = len - visible``,
    ``aligned_start = start - start % page_size`` -- int64 on the host, the device's own
    integer arithmetic, written into ``out`` (int32). Exact when ``host_seq_lens`` is."""
    lens = host_seq_lens.to(dtype=torch.int64, device="cpu").reshape(-1)
    visible = torch.clamp(lens, max=int(window))
    if int(page_size) <= 1:
        out.copy_(visible.to(torch.int32))
        return
    start = lens - visible
    aligned = start - torch.remainder(start, int(page_size))
    out.copy_((lens - aligned).to(torch.int32))


def _rt_translate_write(mapper, global_locs: torch.Tensor, commit_lens: Optional[torch.Tensor] = None) -> torch.Tensor:
    """formhp-pkgb-1027: ``mapper.translate_write`` (with ``commit_lens``: of the prefix-valid mask
    ``arange(width) < commit_lens`` over ``global_locs`` [rows, width]) -- the sync-free body's device math as ONE launch
    (formhp_round_tail), else the mapper's own call. Bit-identical either way."""
    if _rt is not None:
        d = _rt.translate_write(mapper, global_locs, commit_lens)
        if d is not None:
            return d
    if commit_lens is None:
        return mapper.translate_write(global_locs)
    width = int(global_locs.shape[1])
    valid = (
        torch.arange(width, device=global_locs.device).unsqueeze(0)
        < commit_lens.unsqueeze(1)
    )
    return mapper.translate_write(global_locs, valid=valid)


def _rt_mamba_interval(batch) -> int:
    """formhp-pkgb-1027: the GDN commit's track grid (0 = no track indices this round), the value
    ``_update_target_mamba_state_after_verify`` derives."""
    if getattr(batch, "mamba_track_indices", None) is None:
        return 0
    return int(mamba_track_grid(batch.tree_cache.page_size))


def _compact_page(worker) -> int:
    """The page size the compact draft window is aligned to (formhp-hostrunde2-1027): the worker's resolver when it has
    one, else its ``page_size`` (stand-ins built without the resolver keep the old arithmetic)."""
    res = getattr(type(worker), "_draft_compact_page", None)
    if res is None or not isinstance(worker, DFlashWorkerV2):
        return int(getattr(worker, "page_size", 1))
    return res(worker)


def _compact_bound_cap(worker) -> int:
    """formhp-draft-window-width-1130 (407): the largest value the compact host bound takes for any request -- the window, plus one
    page with a paged backend (the envelope of ``_compute_compact_draft_seq_lens_host``; a stand-in works like the worker)."""
    page = _compact_page(worker)
    return int(worker.draft_window_size) + (page if page > 1 else 0)


def draft_compact_unaligned_ok(backend, draft_model, window) -> Tuple[bool, str]:
    """formhp-hostrunde2-1027: may the DFLASH draft's compact window drop the page alignment (``min(len, W)``)?

    The alignment in ``_compute_compact_draft_seq_lens`` keeps up to ``page_size - 1`` extra tokens on the LEFT of the
    window because a PAGED attention backend derives its page table from local token positions. Two facts make it
    unnecessary for the draft of Form B:

    * ``FlashInferAttnBackend`` plans and indexes the draft's KV per TOKEN: every ``begin_forward`` of that backend
      passes page size 1, and the DFLASH verify-mode kv indices are built token by token
      (``DFlashVerifyInput.generate_attn_arg_prefill`` -> ``create_flashinfer_kv_indices_triton``);
    * FlashInfer masks ``window_left`` relative to the END of the kv view: query ``i`` of the block sits at
      ``kv_len - qo_len + i`` and sees kv positions ``>= kv_len - qo_len + i - window_left``. For an aligned view
      (start ``len - W - r``) and the unaligned one (start ``len - W``) that is the same set of ABSOLUTE positions
      (``>= len - W + 1 + i`` for ``window_left = W - 1``): the ``r`` extra tokens are masked in every layer whose
      window is ``<= W - 1``. A full-attention layer (window -1) would see them -- then the alignment stays.

    The draft output is mathematically the same; FlashInfer's split of a shorter kv may sum in another order (bits of
    the DRAFT logits, i.e. at most the accept length -- the verify decides every emitted token).
    Returns (ok, why)."""
    if window is None:
        return False, "no draft window (non-compact draft cache)"
    try:
        from flliper.srt.environ import envs

        if not envs.FLLIPER_DFLASH_COMPACT_UNALIGNED.get():
            return False, "FLLIPER_DFLASH_COMPACT_UNALIGNED=0"
    except Exception:  # noqa: BLE001 -- a test stub without the env registry decides on the facts below
        pass
    be = getattr(backend, "full_attn_backend", backend)  # a hybrid wrapper keeps the FlashInfer half there
    name = type(be).__name__
    if name != "FlashInferAttnBackend":
        return False, f"draft attention backend {name} (not the per-token FlashInferAttnBackend)"
    if getattr(be, "uneven_dcp", False):
        return False, "draft attention backend runs the uneven-DCP path"
    from flliper.srt.layers.radix_attention import RadixAttention

    wins = [getattr(m, "sliding_window_size", None) for m in draft_model.modules() if isinstance(m, RadixAttention)]
    if not wins:
        return False, "the draft has no attention layer"
    bad = [w for w in wins if w is None or int(w) < 0 or int(w) > int(window) - 1]
    if bad:
        return False, f"draft attention windows {sorted(set(int(-1 if w is None else w) for w in wins))} (need every one in [0, {int(window) - 1}])"
    return True, f"{len(wins)} draft attention layers, window_left {sorted(set(int(w) for w in wins))} <= W-1 = {int(window) - 1}"


def _sampler_parity_ensure(device) -> None:
    """formhp-samplerparity-1029 (FORMHP-SAMPLER-PARITY): the boot self-test of the verify's target distribution, once."""
    from flliper.srt.speculative import formhp_sampler_parity as _sp

    _sp.ensure_selftest(device)


def _round_rand(shape, device) -> torch.Tensor:
    """formhp-cxxloop-1029 (FORMHP-ROUND-RNG): ``torch.rand(shape)`` from the device counter word under Form B, else torch.rand."""
    from flliper.srt.speculative import formhp_round_rng as _rrng

    return _rrng.rand(tuple(shape), device)


def _cxx_recording_now() -> bool:
    from flliper.srt.speculative.formhp_round_record import active

    return active() is not None


def _cxx_rec_reraise() -> None:
    """formhp-cxxloop-1029 (FORMHP-CXXLOOP): called first in an ``except`` of a call site inside the post-verify stretch. While
    the C++ engine records the stretch, the caught exception is re-raised: the recording fails cleanly (the key stays on the
    Python stretch) instead of taking a fallback that flips a process-wide switch (fused KV off, Triton accept off, the draft
    chain disabled) or launches the fallback into an already invalid capture."""
    from flliper.srt.speculative.formhp_round_record import active

    if active() is not None:
        raise


def _selacc_family_on() -> bool:
    """§15 ``FLLIPER_FORMHP_SELACC_FAMILY`` (default on): the selector-accept graph's sampling flags as a variant of one family."""
    return os.environ.get("FLLIPER_FORMHP_SELACC_FAMILY", "1").strip().lower() not in ("0", "false", "off", "no")


def selacc_variant(sampling_info, draft_input) -> tuple:
    """§15: the host values the selector accept branches on (``_accept_sampling_core`` / ``build_dflash_verify_target_probs`` /
    ``_build_parity_target_probs``): the batch flags, the sparse top-k shape and the parity filter order. One variant = one captured graph
    of the selacc family; the C++ tail switches its recorded launch to the batch's variant."""
    from flliper.srt.speculative import formhp_sampler_parity as _sp

    need_k = bool(getattr(sampling_info, "need_top_k_sampling", False))
    need_p = bool(getattr(sampling_info, "need_top_p_sampling", False))
    need_m = bool(getattr(sampling_info, "need_min_p_sampling", False))
    return (need_k, need_p, need_m, getattr(draft_input, "max_top_k", None), getattr(draft_input, "uniform_top_k_value", None),
            bool(_sp.switch_on()), _sp.filter_mode(need_m))


#: CX1B3 (formhp-cxxwarm-direkt-b3-1113): the (need_top_k, need_top_p, need_min_p, max_top_k, uniform_top_k_value) host values the selector accept branched on in the BS16F boot
#: (boot_weg2_dkrnfnvfp4bbar1sw311131125_b77afce948_1113_112544.D.log, the ``FORMHP-SEGGRAPH name=selacc new variant`` lines: 12 distinct tuples over the plan's greedy / default /
#: six homogeneous / three mixed phases). The sweep captures all of them per family; a combination the load brings that is not listed learns live as before (named SEGGRAPH line).
_TOPK_ALL = 1 << 30
SELACC_SWEEP_BASE = (
    (True, True, False, _TOPK_ALL, None),
    (True, False, False, _TOPK_ALL, None),
    (True, True, True, _TOPK_ALL, None),
    (False, False, False, _TOPK_ALL, _TOPK_ALL),
    (True, True, False, 20, None),
    (False, True, False, _TOPK_ALL, _TOPK_ALL),
    (True, False, True, _TOPK_ALL, None),
    (True, True, False, 20, 20),
    (False, False, True, _TOPK_ALL, _TOPK_ALL),
    (True, False, False, 40, 40),
    (True, False, False, 40, None),
    (True, False, False, 20, 20),
)


def selacc_sweep_on() -> bool:
    """``FLLIPER_FORMHP_SELACC_SWEEP`` (default ON; 0 = every variant needs its own decode phase, the plan keeps the variant phases); the recorder's GROUP decision wins
    (``formhp_cxxwarm.set_sweep_group``): the worker and the plan never disagree."""
    from flliper.srt import formhp_cxxwarm as _cw

    return _cw.sweep_on()


def selacc_sweep_variants() -> list:
    """The full variant tuples (the five host values + parity switch + filter mode, exactly what :func:`selacc_variant` returns) the sweep captures."""
    from flliper.srt.speculative import formhp_sampler_parity as _sp

    on = bool(_sp.switch_on())
    return [tuple(v) + (on, _sp.filter_mode(bool(v[2]))) for v in SELACC_SWEEP_BASE]


def _selacc_max_keys() -> int:
    """CX1B3 (review b2): the selacc SegmentGraph's entry cap from the census (``formhp_cxxwarm.segment_cap``), not the stock 64."""
    from flliper.srt import formhp_cxxwarm as _cw

    try:
        from flliper.srt.runtime_context import get_server_args

        return _cw.segment_cap(get_server_args())
    except Exception:  # noqa: BLE001 -- unreadable server args: the cap of the biggest launch (32 seats)
        return _cw.segment_cap(None, 32)


#: CX2B5: what the FIRST family's sweep asks the distributor for (every later family asks what the previous one measured). An assumption, not a measurement: the 8-seat boot
#: ba4a0465d5 (13:00, fda76ab6ff, which measured no memory) swept a family in 58-190 ms; ``FLLIPER_FORMHP_SELACC_SWEEP_START_MIB`` overrides, the SWEEP line's ``reserved_mib`` replaces it.
SELACC_SWEEP_START_MIB = 64.0


def _sweep_start_mib() -> float:
    try:
        return max(1.0, float(os.environ.get("FLLIPER_FORMHP_SELACC_SWEEP_START_MIB", str(SELACC_SWEEP_START_MIB))))
    except ValueError:
        return SELACC_SWEEP_START_MIB


def _sweep_scoped(seg, kw: dict) -> None:
    """CX2B5 (the Hauptverteiler decides BEFORE every VRAM allocation): the family's sweep runs INSIDE ``CardLedger.scope("selacc-sweep-graphs", estimate)`` -- refused by name
    (ScopeOverFreeError / ScopeUnreadableError) before anything allocates when the card cannot take the estimate. Refused: the sweep is left out, the family is marked handled and the boot's
    seg gate runs the variant phases for the rung. Allowed: the sweep, then the measured value is booked as before (``_book_sweep``). Without an armed ledger the scope is a no-op context
    (CPU tests, no card): the sweep runs, nothing was asked. Never raises."""
    import contextlib

    try:
        from flliper.srt import formhp_vram_ledger as _vl
    except Exception:  # noqa: BLE001 -- no ledger module: no distributor to ask
        _vl = None
    ke = kw.get("key_extra") or ()
    try:   # CX3B5: this family's parity-filter copies: 3 x (bs x block rows) x vocab x 4 B -- the figure FORMHP-SAMPLER-PARITY books ("3 copies (121.2 MiB each)" at 128 rows)
        formula = 3.0 * float(ke[0]) * float(ke[1]) * float(ke[2]) * 4.0 / float(1 << 20)
    except Exception:  # noqa: BLE001
        formula = 0.0
    est = seg.sweep_estimate_mib(_sweep_start_mib(), formula)
    kw = dict(kw, formula_mib=formula)
    with contextlib.ExitStack() as stack:
        if _vl is not None:
            try:
                stack.enter_context(_vl.scope("selacc-sweep-graphs", est))
            except (_vl.ScopeOverFreeError, _vl.ScopeUnreadableError) as exc:
                seg.refuse_sweep(kw["key_extra"], kw["staged"], kw["pinned"], est, f"{type(exc).__name__}: {exc}")
                return
        seg.sweep(**kw)
    _book_sweep(seg)


def _book_sweep(seg) -> None:
    """CX1B3 (review b3): the device memory the sweeps took is booked in the card ledger BEFORE READY (name ``selacc-sweep-graphs``, the measured sum so far). A reading after the fact, not
    an admission: the graphs live in the allocator / driver already, so the entry makes the measured figure visible to every later decision. Never raises."""
    try:
        from flliper.srt import formhp_vram_ledger as _vl

        led = _vl.current()
        if led is not None and seg.sweep_mib > 0:
            led.book("selacc-sweep-graphs", float(seg.sweep_mib), "serve", "formhp_segment_graph.SegmentGraph.sweep (measured: torch reserved growth / driver free drop)")
    except Exception as exc:  # noqa: BLE001
        logger.warning("FORMHP-SEGGRAPH name=selacc SWEEP booking failed: %r", exc)


def _selacc_sweep_active() -> bool:
    """The boot's recording RUNS (state ``run``: not armed, not draining after a failure) and the sweep switch is on (one list read + a cached env read)."""
    try:
        from flliper.srt import formhp_cxxrec as _cr

        return bool(_cr.ACTIVE[0]) and _cr._REC.state == "run" and selacc_sweep_on()
    except Exception:  # noqa: BLE001
        return False


def _is_all_greedy(sampling_info) -> bool:
    return sampling_info is None or sampling_info.is_all_greedy


def _verify_plain_greedy(sampling_info) -> bool:
    """All-greedy AND ``apply_dflash_verify_logits_adjustments`` is a no-op:
    no custom logit processor, no penalties (dense or accumulated), no vocab
    mask, no logit bias. The exact complement of every branch of that
    function, so a round that passes may argmax the raw verify logits."""
    if sampling_info is None:
        return True
    if not sampling_info.is_all_greedy:
        return False
    if getattr(sampling_info, "penalties", None) is not None:  # FORMHP-PENALTY: counted on the card, applied in the round's tail
        return False
    if getattr(sampling_info, "has_custom_logit_processor", False):
        return False
    if getattr(sampling_info, "acc_linear_penalties", None) is not None:
        return False
    penalizer = getattr(sampling_info, "penalizer_orchestrator", None)
    if penalizer is not None and getattr(penalizer, "is_required", False):
        return False
    if getattr(sampling_info, "vocab_mask", None) is not None:
        return False
    if getattr(sampling_info, "logit_bias", None) is not None:
        return False
    return True


def _cold_arm_on() -> bool:
    """FLLIPER_FORMHP_CHAIN_COLD_ARM (formhp-cxxnopy-1105, default on): the draft-chain self-test carries draft-cold rows itself."""
    return str(os.environ.get("FLLIPER_FORMHP_CHAIN_COLD_ARM", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _yarn_off_live(batch) -> list:
    """formhp-yarnstage-run-1108: ``[batch.rope_stage_off]`` when the staged-YaRN offset is a device static (formhp_yarn_run) and this round's
    verify prep built it, else [] -- one list for the prep key's statics (extra_items) and the check's live tensors (set_live), same order."""
    from flliper.srt.speculative import formhp_yarn_run as _yr

    t = getattr(batch, _yr.STATIC, None)
    return [t] if isinstance(t, torch.Tensor) and _yr.static_active() else []


def _verify_adjust_noop(sampling_info) -> bool:
    """cxx-dauerschleife-1105 S2b (sampling in the RUN): ``apply_dflash_verify_logits_adjustments`` is a no-op for this round -- no custom
    logit processor, no penalties (dense or accumulated), no vocab mask, no logit bias -- whatever the temperature / top-k / top-p
    (those act inside the sampling accept, which the recorded tail carries with the round RNG). _verify_plain_greedy minus is_all_greedy."""
    penalizer = getattr(sampling_info, "penalizer_orchestrator", None)
    if penalizer is not None and getattr(penalizer, "is_required", False):
        return False
    return round_adjust_noop(sampling_info)


def round_adjust_noop(sampling_info, counted: bool = False) -> bool:
    """:func:`_verify_adjust_noop` asked of the SCHEDULER'S sampling state, about a round that has not run yet: would it have anything to adjust?
    v100-1224 (FORMHP-PENALTY-RUN): the penalizers are not looked at, because no round sees them. Every forward, with overlap and without, gets a copy of the state without them
    (Scheduler._forward_isolation, SamplingBatchInfo.copy_for_forward); what they add up lies in acc_additive_penalties and acc_scaling_penalties, which this drafter's verify does not
    read. A round in Python with a penalised request therefore writes what the recorded one writes, and the RUN refused such a batch for nothing: at every change of its requests.
    ``counted``: the card counts the penalties (formhp_penalties, FLLIPER_FORMHP_PENALTY=1) and holds the biases, too; the round's recording applies both."""
    if sampling_info is None:
        return True
    if getattr(sampling_info, "has_custom_logit_processor", False):
        return False
    if getattr(sampling_info, "acc_linear_penalties", None) is not None:
        return False
    if getattr(sampling_info, "vocab_mask", None) is not None:
        return False
    if getattr(sampling_info, "logit_bias", None) is not None and not counted:
        return False
    return True


def vocab_parallel_argmax(
    local_logits: torch.Tensor, num_org: int, org_vocab_start: int, all_gather
) -> torch.Tensor:
    """``torch.argmax`` over the FULL vocab, from this rank's vocab shard.

    Per row: the shard's max over its real columns ``[0, num_org)`` and that
    column's global token id, packed as ``[id, fp32 bits]`` int64 pairs and
    all-gathered ONCE across TP (``all_gather(t) -> [tp, rows, 2]``); the
    global winner is the largest value, and among equal values the lowest
    rank. Shards are contiguous prefix slices of the vocab in rank order and
    ``torch.max`` returns the first maximal column, so this is exactly the
    first maximal index of the concatenated logits -- the tie rule of
    ``torch.argmax``. The value compare runs in fp32 on values converted from
    the shard's dtype, which is exact, so bf16 ties stay ties."""
    packed = vocab_shard_pack(local_logits, num_org, org_vocab_start)
    return vocab_shard_select(all_gather(packed.unsqueeze(0)))


def vocab_shard_pack(
    local_logits: torch.Tensor, num_org: int, org_vocab_start: int
) -> torch.Tensor:
    """This rank's ``[rows, 2]`` int64 candidates: global id, fp32 bits of the
    shard max (sign-extended int32, so the unpack is a lossless cast)."""
    rows = int(local_logits.shape[0])
    device = local_logits.device
    if num_org > 0:
        vals, idx = torch.max(local_logits[:, :num_org], dim=-1)
        vals32 = vals.float().contiguous()
        ids = idx.to(torch.int64) + int(org_vocab_start)
    else:
        vals32 = torch.full((rows,), float("-inf"), dtype=torch.float32, device=device)
        ids = torch.zeros((rows,), dtype=torch.int64, device=device)
    return torch.stack((ids, vals32.view(torch.int32).to(torch.int64)), dim=-1)


def vocab_shard_select(gathered: torch.Tensor) -> torch.Tensor:
    """``[tp, rows, 2]`` gathered candidates -> ``[rows]`` global argmax ids
    (largest value; the lowest rank among equal values)."""
    g_ids = gathered[..., 0]
    g_vals = gathered[..., 1].to(torch.int32).view(torch.float32)
    best = torch.argmax(g_vals, dim=0, keepdim=True)
    return g_ids.gather(0, best).squeeze(0)


def _selector_lattice(draft_model, pred_hidden, anchor_token_ids):
    # Flattened to [N, H] and viewed back because the radix top-k kernel is 2D.
    bs, num_pred = pred_hidden.shape[0], pred_hidden.shape[1]
    candidate_ids, unary_logits = draft_model.compute_candidates(
        pred_hidden.reshape(-1, pred_hidden.shape[-1])
    )
    candidate_ids = candidate_ids.view(bs, num_pred, -1)
    return candidate_ids, draft_model.candidate_selector.build_lattice(
        candidate_ids=candidate_ids,
        unary_logits=unary_logits.view(bs, num_pred, -1),
        hidden_states=pred_hidden,
        anchor_token_ids=anchor_token_ids,
    )


class _SelectorDraftSampler:
    """Selector decode folded into the draft cuda graph, greedy and T>0 alike.

    One captured graph serves both: it always walks the sampling path, and a static
    greedy_mask selects the argmax per row.
    """

    def __init__(self, *, draft_model, block_size, max_bs, device):
        self.draft_model = draft_model
        self.selector = draft_model.candidate_selector
        self.block_size = int(block_size)
        max_bs, gamma, top_k = int(max_bs), self.block_size - 1, self.selector.top_k
        self.out = torch.empty((max_bs * gamma,), dtype=torch.int64, device=device)
        # Written by the host before replay, or read after it; the addresses are
        # baked into the captured graph.
        self.temperatures = torch.ones((max_bs,), dtype=torch.float32, device=device)
        self.greedy_mask = torch.ones((max_bs,), dtype=torch.bool, device=device)
        self.uniforms = torch.empty((max_bs, gamma), dtype=torch.float32, device=device)
        self.candidate_out = torch.empty(
            (max_bs, gamma, top_k), dtype=torch.int64, device=device
        )
        self.q_out = torch.empty(
            (max_bs, gamma, top_k), dtype=torch.float32, device=device
        )
        # formhp-cxxloop-1029 (FORMHP-ROUND-RNG): decided here, eagerly, before any capture of the draft graph: the in-graph draw
        # comes from the device counter word (the C++ engine's launch of this graph then draws fresh numbers every round)
        from flliper.srt.speculative import formhp_round_rng as _rrng

        self.rng = _rrng.for_device(device)

    def stage_sampling_params(self, *, bs: int, sampling_info) -> None:
        """Host-side refresh of the static sampling params; must run before the draft
        graph replay that consumes them."""
        if sampling_info is None:
            self.temperatures[:bs].fill_(1.0)
            self.greedy_mask[:bs].fill_(True)
            return
        torch.clamp(
            sampling_info.temperatures.view(-1)[:bs].to(torch.float32),
            min=1e-5,
            out=self.temperatures[:bs],
        )
        self.greedy_mask[:bs].copy_(
            resolve_greedy_mask(
                bs=bs, sampling_info=sampling_info, device=self.greedy_mask.device
            )
        )

    def __call__(self, hidden_states, input_ids):
        bs = hidden_states.shape[0] // self.block_size
        block_ids = input_ids.view(bs, self.block_size)
        hs = hidden_states.view(bs, self.block_size, -1)[:, 1:, :]  # pos 0 = anchor
        candidate_ids, scores = _selector_lattice(self.draft_model, hs, block_ids[:, 0])
        _tailclock.draft("lattice")
        # In-graph philox draw: each replay advances the generator and redraws.
        tokens, q_rows = self.selector.sample_path(
            candidate_ids=candidate_ids,
            scores=scores,
            uniforms=(self.rng.fill(self.uniforms[:bs]) if self.rng is not None else self.uniforms[:bs].uniform_()),
            temperatures=self.temperatures[:bs],
            greedy_mask=self.greedy_mask[:bs],
        )
        _tailclock.draft("walk")
        self.out[: tokens.numel()].copy_(tokens.reshape(-1))
        self.candidate_out[:bs].copy_(candidate_ids)
        self.q_out[:bs].copy_(q_rows)
        _tailclock.draft("out")


#: formhp-decodeutil-1026: under Form B the host-sync census runs by default (named start values): SYNC_TRACE_FORMB_ROUNDS
#: steady decode rounds after SYNC_TRACE_FORMB_SKIP untraced ones -- every Form B boot then names the implicit host syncs left
#: in its decode round (DFLASH-SYNC-ROUND / DFLASH-SYNC-SITE), the work list of the "decode step without host round trip".
SYNC_TRACE_FORMB_ROUNDS = 32
SYNC_TRACE_FORMB_SKIP = 256


def dflash_sync_trace_plan() -> tuple:
    """``(rounds, skip)`` of the #31468 host-sync census: an explicitly set
    FLLIPER_DEBUG_DFLASH_SYNC_TRACE decides (skip 0, the old behaviour; 0 =
    off); unset, a Form B rank (FLLIPER_FORMHP) traces
    SYNC_TRACE_FORMB_ROUNDS rounds after SYNC_TRACE_FORMB_SKIP; anything else
    is off."""
    raw = os.environ.get("FLLIPER_DEBUG_DFLASH_SYNC_TRACE", "")
    if raw.strip():
        return max(0, int(envs.FLLIPER_DEBUG_DFLASH_SYNC_TRACE.get())), 0
    if envs.FLLIPER_FORMHP.get():
        return SYNC_TRACE_FORMB_ROUNDS, SYNC_TRACE_FORMB_SKIP
    return 0, 0


def _is_dflash_decode_round(batch) -> bool:
    try:
        mode = batch.forward_mode
        return not (
            mode.is_extend() or batch.is_extend_in_batch or mode.is_idle()
        )
    except AttributeError:
        return False


def _dflash_sync_traced(fn, budget: int, tp_rank: int, skip: int = 0):
    """FLLIPER_DEBUG_DFLASH_SYNC_TRACE=N (#31468 metal check).

    Runs the first N DFLASH decode rounds under torch's sync-debug "warn" mode
    and logs, per round, how many implicit host syncs torch saw
    (``DFLASH-SYNC-ROUND``) and each synchronising call site once
    (``DFLASH-SYNC-SITE``). A diagnostic only: ``catch_warnings`` is
    process-global, so another thread's sync in that window is counted too.
    Same mechanism as hicache_write_path.sync_trace.

    ``skip`` (formhp-decodeutil-1026): the first ``skip`` decode rounds run
    untraced, so the census sees steady rounds, not the first replays and the
    warm-up of the pools.
    """
    import functools
    import warnings

    state = {"used": 0, "seen": set(), "skipped": 0}

    @functools.wraps(fn)
    def wrapper(batch, *args, **kwargs):
        if (
            state["used"] >= budget
            or not torch.cuda.is_available()
            or not _is_dflash_decode_round(batch)
        ):
            return fn(batch, *args, **kwargs)
        if state["skipped"] < skip:
            state["skipped"] += 1
            return fn(batch, *args, **kwargs)
        state["used"] += 1
        prev = torch.cuda.get_sync_debug_mode()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
            try:
                result = fn(batch, *args, **kwargs)
            finally:
                torch.cuda.set_sync_debug_mode(prev)
        n_sync = 0
        for w in caught:
            msg = str(w.message)
            if "synchroniz" not in msg:
                continue
            n_sync += 1
            site = "%s:%d" % (w.filename, w.lineno)
            if site in state["seen"]:
                continue
            state["seen"].add(site)
            logger.warning(
                "DFLASH-SYNC-SITE rank=%d round=%d site=%s msg=%s",
                tp_rank,
                state["used"],
                site,
                msg.splitlines()[0][:160],
            )
        logger.warning(
            "DFLASH-SYNC-ROUND rank=%d round=%d syncs=%d",
            tp_rank,
            state["used"],
            n_sync,
        )
        return result

    return wrapper


def _log_draft_param_bytes(model, tp_rank: int) -> None:
    """One INFO line per rank: the draft's parameter bytes by module group
    (19.09., Task #37 shard proof -- a sharded draft shows the plan's ratio
    across the ranks in attention/mlp, a replicated one the same bytes on
    every rank; fc/selector/conv are the replicated remainder)."""
    try:
        groups = {}
        for name, p in model.named_parameters():
            key = name.split(".")[0] if not name.startswith("layers.") else "layers." + name.split(".")[2]
            groups[key] = groups.get(key, 0) + p.numel() * p.element_size()
        total = sum(groups.values())
        logger.info(
            "DFLASH draft parameter bytes on rank %d: total %.0f MB; %s",
            tp_rank, total / 1e6,
            ", ".join(f"{k}={v / 1e6:.0f}" for k, v in sorted(groups.items(), key=lambda kv: -kv[1])),
        )
    except Exception as exc:  # instrument only
        logger.warning("DFLASH draft parameter bytes not logged: %s", exc)


SOLO_COMPACT_ENV = "FLLIPER_DFLASH_SOLO_COMPACT"


def solo_compact_allowed() -> "tuple[bool, str]":
    """May the solo draft host keep the compact draft cache? ``FLLIPER_DFLASH_SOLO_COMPACT`` decides when set ("1" = yes,
    anything else = no); unset it is ON under Form B (``FLLIPER_FORMHP``) and OFF elsewhere. Returns (allowed, why)."""
    if SOLO_COMPACT_ENV in os.environ:
        v = str(os.environ[SOLO_COMPACT_ENV])
        return v == "1", f"{SOLO_COMPACT_ENV}={v}"
    if envs.FLLIPER_FORMHP.get():
        return True, f"FLLIPER_FORMHP (default of Form B; {SOLO_COMPACT_ENV} unset)"
    return False, f"{SOLO_COMPACT_ENV} unset"


_FWD_SEQ_LOCK = threading.Lock()  # formhp-dchain-cause-1102: gate 3's forward counter (see DFlashWorkerV2._bump_fwd_seq)

#: formhp-pf2b-pieceround-1129 (343): the draft-KV write of a PF2b piece wider than the scheduler's chunk is split into rounds (default on)
PIECE_ROUND_SPLIT_ENV = "FLLIPER_FORMHP_PF2B_AUX_ROUND_SPLIT"
_PIECE_ROUND_STATS = {"split_pieces": 0, "rounds": 0}


def _pieces_round_rows(worker) -> int:
    """(343) The rows ONE round of the window pool's mapper is promised: ``--chunked-prefill-size`` (speculative/dflash_solo_pool
    ``window_pool_chunk_margin``: "the rows of one prefill forward -- the largest single write besides a decode round"). 0 = no bound known or
    the switch off: one round a piece, as before."""
    if str(os.environ.get(PIECE_ROUND_SPLIT_ENV, "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        return 0
    try:
        return max(0, int(getattr(getattr(worker, "server_args", None), "chunked_prefill_size", 0) or 0))
    except (TypeError, ValueError):
        return 0


class DFlashWorkerV2(BaseSpecWorker):
    #: Form B host-only heads (formhp-u-1025): True when the target's vocabulary is built FULL on the solo host and not at all
    #: on the shadows (``formhp_heads.vocab_is_unsharded``), so the solo draft path issues NO vocab collective (no embed
    #: all-reduce, no hidden-state broadcast, no candidate / greedy all-gather, no selector-sample broadcast). Decided from
    #: process state in ``_solo_setup_vocab_broadcast`` (rank-uniform by construction). False = the classic sharded-vocab solo.
    _solo_vocab_local: bool = False
    #: formhp-dstep-1026: the DFlash2 selector rides in the draft graph on a solo host (see _solo_selector_fold_ok)
    _solo_selector_folded: bool = False

    """DFLASH speculative decoding worker (spec-v2).

    Drives both overlap and non-overlap scheduling, same as EAGLE: the
    scheduler runs it synchronously when overlap is disabled.
    """

    # FLLIPER_PDFLIP_D_DEFER_SEQ_LENS_CPU (managers/pdflip_d_hostgap.py): a decode
    # round accepts a `seq_lens_cpu_ready` callback and calls it before its
    # first host read of the exact lengths, so the scheduler may defer that read.
    supports_deferred_seq_lens_cpu = True

    @property
    def _h58_round(self) -> DflashRoundSplit:
        """formhp-decodeutil-1026: this worker's DECODE-HOST-SPLIT feed (created on first use; a test double built without
        ``__init__`` gets one too)."""
        r = self.__dict__.get("_h58_round_obj")
        if r is None:
            r = DflashRoundSplit()
            self.__dict__["_h58_round_obj"] = r
        return r

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        tp_rank: int,
        dp_rank: Optional[int],
        moe_ep_rank: int,
        attn_cp_rank: int,
        moe_dp_rank: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        self.server_args = server_args
        self.gpu_id = gpu_id
        self.tp_rank = tp_rank
        self.dp_rank = dp_rank
        self.moe_ep_rank = moe_ep_rank
        self.attn_cp_rank = attn_cp_rank
        self.moe_dp_rank = moe_dp_rank
        self.nccl_port = nccl_port
        self._target_worker = target_worker
        self.model_runner = target_worker.model_runner
        self._need_mamba_verify_commit = False
        self.page_size = server_args.page_size
        # Normalized in arg_groups.speculative_hook.handle_speculative_decoding.
        self.draft_window_size: Optional[int] = (
            server_args.speculative_draft_window_size
        )
        self.use_compact_draft_cache = self.draft_window_size is not None
        # Weg 2 group P: --speculative-draft-kv-only turns this worker into a
        # draft-KV PRODUCER (dflash_draft_kv_producer): no proposals, no
        # verify, no selector sampler, no graphs; a chunk ring instead of a
        # pool that mirrors the target's slot space.
        self.draft_kv_only = bool(
            getattr(server_args, "speculative_draft_kv_only", False)
        )
        self.producer_ring_slots = 0
        self.device = target_worker.device
        # Small solo draft-KV pool (T156 task D): set in alloc_memory_pool
        # on the solo HOST when a policy/gate context cap bounds the DFLASH
        # rung; None = full global-mirror pool (default, byte-identical).
        self._solo_pool_mapper = None
        self._window_pool = False  # set by _maybe_init_solo_small_pool

        self._warned_sampling_fallback = False
        self._draft_probs_buf = None
        self._verify_logits_anew = False  # the round's logits are a new tensor every time (_gather_verify_logits)
        self._verify_logits_buf = None
        self._q_guard_stats = None  # 27b-specverify-1023: device counters
        self._q_guard_rounds = 0
        self._q_guard_last = None
        self._selector_sample = None  # DFlash2: (candidate_ids, q_rows) of a sampling round
        self._logged_first_verify = False
        # T156 stage 3 (cross-algorithm schedule mode, set by CrossAlgoWorker):
        # the target captures the FINAL hidden states in
        # logits_output.hidden_states (for the co-resident NEXTN/MTP rung) and
        # the DFLASH aux concat in logits_output.cross_aux_hidden_states --
        # this worker then reads its context features from the latter.
        self._cross_dual_capture = False
        self._tp_sync = SpecTpSync(get_tp_group())

        bundle = build_draft_tp_worker(
            server_args=server_args,
            gpu_id=gpu_id,
            tp_rank=tp_rank,
            dp_rank=dp_rank,
            moe_ep_rank=moe_ep_rank,
            attn_cp_rank=attn_cp_rank,
            moe_dp_rank=moe_dp_rank,
            nccl_port=nccl_port,
            target_model_config=target_worker.model_runner.model_config,
            algo_label="DFLASH",
        )
        self._draft_worker = bundle.draft_worker
        self.draft_model_runner = bundle.draft_model_runner
        self._draft_sampler = None
        self.draft_model = bundle.draft_model
        _log_draft_param_bytes(self.draft_model, tp_rank)

        # Draft-solo placement (--speculative-draft-placement solo): the DFLASH
        # draft is a self-drafting block model built weight-TP=1 on the solo
        # HOST rank; every other rank is a SHADOW (meta draft, no draft
        # weights / KV / graphs) that skips the draft forward and receives the
        # host's block token ids via one broadcast per round. The model-build
        # layer (ModelRunner.compute_draft_solo_role) already gave the host a
        # full unsharded draft and the shadows a meta draft; the role flags
        # live on the draft model runner.
        self._spec_solo_active = bool(
            getattr(self.draft_model_runner, "is_draft_solo_host", False)
            or getattr(self.draft_model_runner, "is_draft_solo_shadow", False)
        )
        self._spec_solo_is_host = bool(
            getattr(self.draft_model_runner, "is_draft_solo_host", False)
        )
        self._spec_solo_rank = (
            server_args.speculative_draft_solo_rank()
            if self._spec_solo_active
            else 0
        )
        # 19.09. (Punkt 5, D-Kapazitaet): FLLIPER_DFLASH_SOLO_COMPACT=1 lets the
        # solo host keep the compact draft cache (the shadows run no draft,
        # write no draft KV and skip the round prep, so they never touch the
        # compact req->token table); measured on xsn384 ff. Form B (FLLIPER_FORMHP,
        # 26.10.): ON BY CONSTRUCTION -- DFlash2's 2048-token sliding window is what
        # the compact cache is for, and the solo host is the only rank that holds
        # draft KV, so the night boots needed the env injected through a profile
        # hook; an explicit FLLIPER_DFLASH_SOLO_COMPACT=0 still restores the
        # refusal below. Elsewhere the v2 refusal stands unless the env is set.
        _solo_compact_ok, _solo_compact_why = solo_compact_allowed()
        if (self._spec_solo_active and self.use_compact_draft_cache
                and _solo_compact_ok):
            logger.info("DFLASH solo x compact draft cache ALLOWED by %s "
                        "(host=%s window=%s)", _solo_compact_why,
                        self._spec_solo_is_host, self.draft_window_size)
        elif self._spec_solo_active and self.use_compact_draft_cache:
            raise ValueError(
                "--speculative-draft-placement solo does not support the "
                "DFLASH compact draft cache (--speculative-draft-window-size): "
                "the draft KV lives only on the solo host, so the shadow ranks "
                "have no compact req->token table to maintain. "
                "FLLIPER_DFLASH_SOLO_COMPACT=1 allows it (default under FLLIPER_FORMHP)."
            )
        self.selector = self.draft_model.candidate_selector
        # A/B (17.09.): FLLIPER_DFLASH_DISABLE_SELECTOR=1 proposes the
        # draft's per-slot unary argmax through the legacy greedy head path
        # instead of the DFlash2 lattice -- separates "the draft hidden rows
        # are wrong" from "the selector integration is wrong".
        if os.environ.get("FLLIPER_DFLASH_DISABLE_SELECTOR", "0") == "1" and self.selector is not None:
            logger.warning("#1489 DFlash2 candidate selector DISABLED by env (A/B): unary argmax proposals")
            self.selector = None
        draft_config = parse_dflash_draft_config(
            draft_hf_config=self.draft_model_runner.model_config.hf_config
        )
        if server_args.speculative_num_draft_tokens is None:
            # Should not happen (ServerArgs should have inferred it), but keep a fallback.
            self.block_size = int(draft_config.resolve_block_size(default=16))
        else:
            self.block_size = int(server_args.speculative_num_draft_tokens)
            model_block_size = draft_config.block_size
            if model_block_size is None:
                model_block_size = getattr(self.draft_model, "block_size", None)
            if model_block_size is not None and int(model_block_size) != int(
                self.block_size
            ):
                logger.warning(
                    "DFLASH block size mismatch: using speculative_num_draft_tokens=%s but draft config block_size=%s.",
                    self.block_size,
                    model_block_size,
                )
        self.draft_model.set_block_size(self.block_size)
        self.speculative_num_draft_tokens = int(self.block_size)

        self._mask_token = draft_config.mask_token
        self._mask_token_id_override = draft_config.mask_token_id
        self._mask_token_id = self._resolve_mask_token_id(
            mask_token=self._mask_token,
            mask_token_id=self._mask_token_id_override,
        )
        if self.tp_rank == 0:
            logger.info(
                "Initialized DFLASH draft runner. attention_backend=%s, model=%s, block_size=%s, draft_window_size=%s, compact_cache=%s",
                bundle.resolved_attention_backend,
                self.draft_model.__class__.__name__,
                self.block_size,
                self.draft_window_size,
                self.use_compact_draft_cache,
            )
            logger.info(
                "DFLASH draft runner ready. mask_token=%s, mask_token_id=%s, mask_token_id_override=%s",
                self._mask_token,
                self._mask_token_id,
                self._mask_token_id_override,
            )

        self._block_pos_offsets = build_block_pos_offsets(
            length=self.block_size, device=self.device
        )
        self._draft_block_ids_buf: Optional[torch.Tensor] = None  # [cap_bs, block_size]
        self._draft_block_positions_buf: Optional[torch.Tensor] = (
            None  # [cap_bs, block_size]
        )
        self._draft_block_tokens_buf: Optional[torch.Tensor] = (
            None  # [cap_bs, block_size]
        )
        self._draft_verify_out_cache_loc_buf: Optional[torch.Tensor] = (
            None  # [cap_bs, block_size]
        )
        self._draft_block_end_buf: Optional[torch.Tensor] = None  # [cap_bs]
        self._selector_sample: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._draft_seq_lens_cpu_buf: Optional[torch.Tensor] = None  # [cap_bs] on CPU
        self._draft_block_spec_info = make_draft_block_spec_info(
            draft_token_num=int(self.block_size), device=self.device
        )
        self._draft_greedy_gathered_max_buf: Optional[torch.Tensor] = None
        self._draft_greedy_gathered_ids_buf: Optional[torch.Tensor] = None
        self._draft_greedy_gather_cap: int = 0
        self._draft_greedy_local_max_buf: Optional[torch.Tensor] = None
        self._draft_greedy_local_arg_buf: Optional[torch.Tensor] = None
        self._draft_greedy_local_cap: int = 0
        self._draft_greedy_best_rank_buf: Optional[torch.Tensor] = None
        self._draft_greedy_rank_index_buf: Optional[torch.Tensor] = None
        self._draft_greedy_selected_ids_buf: Optional[torch.Tensor] = None
        self._draft_greedy_index_cap: int = 0
        self._use_fused_kv_materialize = is_cuda() or is_hip()
        self._fused_kv_helper: Optional[object] = None
        if self._use_fused_kv_materialize:
            self._init_fused_kv_helper()

        supports_gpu_triton = is_cuda() or is_hip()
        self._use_triton_prepare_block = supports_gpu_triton
        self._use_triton_accept_bonus = supports_gpu_triton
        # #31468: the legacy compact-rebuild path host-syncs twice per step
        # (lengths.max().item() + the masked gather's implicit nonzero D2H);
        # keep it only for platforms without GPU triton and for the solo small
        # pool, whose mapper has to translate the gathered locations.
        self._use_triton_compact_rebuild = supports_gpu_triton
        # FLLIPER_PDFLIP_D_DEFER_REBUILD (pdflip_d_hostgap): stage 2 of the deferred
        # length read -- read once; it only acts on a round whose read the
        # scheduler actually deferred.
        from flliper.srt.managers.pdflip_d_hostgap import defer_rebuild_on

        self._defer_rebuild = defer_rebuild_on()
        # FLLIPER_PDFLIP_D_EARLY_DRAFT (pdflip_d_hostgap): stage 3 -- launch the
        # draft before the host wait when the exact compact lengths are known
        # without it (every committed length >= the draft window). Read once.
        from flliper.srt.managers.pdflip_d_hostgap import early_draft_on

        self._early_draft = early_draft_on()
        # formhp-devdraft-b3-1028 (FORMHP-DRAFT-CHAIN, default on): the draft of round N+1 at the end of round N
        from flliper.srt.speculative.dflash_draft_chain import DraftChainState

        self._draft_chain = DraftChainState.from_env()
        self._fwd_seq = 0
        # FLLIPER_DFLASH_ACCEPT_SYNC_FUSED: the five rank-0 broadcasts of the
        # Triton accept outputs travel as ONE broadcast of a flat buffer the
        # five outputs are views of (_ensure_accept_bonus_buffers). Read once.
        self._accept_sync_fused = accept_sync_fused_on()
        self._accept_bonus_flats: List[torch.Tensor] = []
        self._accept_bonus_last_flat: Optional[torch.Tensor] = None
        if self._early_draft:
            logger.info(
                "DGAP-EARLY-DRAFT armed (FLLIPER_PDFLIP_D_EARLY_DRAFT=1): a deferred "
                "decode round whose committed lengths are all >= the draft window "
                "launches the draft before the host wait"
            )
        if self._accept_sync_fused:
            logger.info(
                "DFLASH accept sync fused (FLLIPER_DFLASH_ACCEPT_SYNC_FUSED=1): the "
                "five Triton accept outputs travel as one rank-0 broadcast"
            )
        # formhp-accepttail-1028 (FLLIPER_FORMHP_ROUNDTAIL_ACCEPT, default on): the
        # greedy round's accept as ONE native call (_accept_tail_round). Decided
        # ONCE here from rank-uniform inputs only (env + platform): it fixes the
        # round's collective sequence (one broadcast of the fused slot, no
        # target_predict broadcast) on every rank alike. Whether the native call
        # or the old compute fills the slot is per rank and per round -- that
        # choice never touches a collective.
        self._accept_tail_mode = bool(
            self._accept_sync_fused
            and supports_gpu_triton
            and _rt is not None
            and _rt.enabled("accept")
        )
        self._accept_tail_triton_ok = True
        self._accept_tail_targets: Optional[torch.Tensor] = None
        self._accept_tail_mamba_bufs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self._accept_tail_last_slot = 0
        if self._accept_tail_mode:
            logger.info(
                "FORMHP-ROUNDTAIL accept tail mode (FLLIPER_FORMHP_ROUNDTAIL_ACCEPT=1): "
                "greedy rounds take argmax + accept/bonus + GDN steps as one native "
                "call into the fused accept slot and broadcast that slot once (no "
                "target_predict broadcast)"
            )
        # FLLIPER_DFLASH_PLAN_SYNC_FREE (layers/dcp/verify_preplan.py): build
        # the verify's uneven-DCP owned-slot index before the draft and plan
        # draft + verify from exact host metadata. Resolved lazily: the target
        # attention backend may be swapped (phase flip) after construction.
        self._plan_sync_free = bool(envs.FLLIPER_DFLASH_PLAN_SYNC_FREE.get())
        # FLLIPER_DFLASH_WINDOW_HOLE_MASK (default off; dflash_window_holes.py):
        # take the window's hole rows out of the draft softmax. Acts only in
        # the sync-free window-pool rebuild; resolved per draft attention
        # backend on first use (_window_hole_resolve).
        self._window_hole_mask = bool(envs.FLLIPER_DFLASH_WINDOW_HOLE_MASK.get())
        self._window_hole_wl: Optional[int] = None
        self._window_hole_state = None
        self._compact_unaligned_state = None  # formhp-hostrunde2-1027: (draft attention backend, admitted) once decided
        self._accept_bonus_buffer_cap: int = 0
        self._accept_bonus_buffer_slot: int = 0
        self._accept_len_buf: Optional[torch.Tensor] = None
        self._commit_lens_bufs: List[torch.Tensor] = []
        self._bonus_id_bufs: List[torch.Tensor] = []
        self._out_tokens_bufs: List[torch.Tensor] = []
        self._new_seq_lens_bufs: List[torch.Tensor] = []

        # Solo: the vocab tables STAY SHARDED where they already are. Rather
        # than moving ~5 GB of embed + lm_head rows onto the host, the host
        # moves the ACTIVATIONS to the tables: it broadcasts the draft trunk's
        # hidden states once per round and every rank computes the logits for
        # ITS OWN vocab shard through the target's vocab-parallel lm_head,
        # reusing the existing greedy cross-rank reduction.
        self._solo_hidden_dim: int = 0
        self._solo_hs_dtype: Optional[torch.dtype] = None
        self._solo_hs_buf: Optional[torch.Tensor] = None
        self._solo_hs_cap: int = 0
        self._draft_block_recv_buf: Optional[torch.Tensor] = None
        if self._spec_solo_active:
            self._solo_setup_vocab_broadcast()

        # === DFLASH AUDIT INSTRUMENTATION (temporary, env-gated, remove-safe) ===
        # FLLIPER_DFLASH_AUDIT_DUMP=<path>: per verify round append one JSON line
        #   (rank 0 only) with accept lens, per-position match bits, and the
        #   drafted block -- powers per-position accept histograms and draft
        #   block identity A/B across topologies.
        # FLLIPER_DFLASH_PHASE_TIMING=<path>: cuda-event phase decomposition of
        #   each round (per rank file), flushed every 200 rounds.
        # Both default OFF; the default path only pays two attribute reads.
        import os as _os

        _dump = _os.environ.get("FLLIPER_DFLASH_AUDIT_DUMP")
        self._audit_dump_path = (
            f"{_dump}.rank{self.tp_rank}" if _dump and self.tp_rank == 0 else None
        )
        _timing = _os.environ.get("FLLIPER_DFLASH_PHASE_TIMING")
        self._audit_timing_path = f"{_timing}.rank{self.tp_rank}" if _timing else None
        self._audit_round_events: list = []
        self._audit_pending_rounds: list = []
        self._audit_timing_flush_every = 200
        # === END DFLASH AUDIT INSTRUMENTATION ===

        # #31468 host-sync census (env-gated, default off): an instance
        # attribute shadows the class method only when armed.
        _sync_trace_rounds, _sync_trace_skip = dflash_sync_trace_plan()
        if _sync_trace_rounds > 0:
            self.forward_batch_generation = _dflash_sync_traced(
                self.forward_batch_generation, _sync_trace_rounds, int(self.tp_rank),
                skip=_sync_trace_skip,
            )
        # formhp-dstep-1026: FORMHP-DSTEP (formhp_dstep.py) on the Form B host's decode worker, default on.
        if envs.FLLIPER_FORMHP.get() and not self._solo_is_shadow:
            _dstep.install(rank=int(self.tp_rank))
        # formhp-pkgb-1027: build/load the round-tail library off the rounds (a background build, no CUDA call); the
        # device self-test runs once inline at its first use, and the rounds run the torch chains until then.
        if _rt is not None and _rt.enabled():
            try:
                if torch.device(self.device).type == "cuda":
                    _rt.prepare(("cuda",))
            except Exception as _e:  # noqa: BLE001
                logger.warning("FORMHP-ROUNDTAIL prepare failed (%s: %s); the torch chains run", type(_e).__name__, _e)

    # === DFLASH AUDIT INSTRUMENTATION (temporary, env-gated, remove-safe) ===
    def _audit_mark(self, label: str) -> None:
        if self._audit_timing_path is None:
            return
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self._audit_round_events.append((label, ev))

    def _audit_round_end(self) -> None:
        if self._audit_timing_path is None or not self._audit_round_events:
            return
        self._audit_pending_rounds.append(self._audit_round_events)
        self._audit_round_events = []
        if len(self._audit_pending_rounds) < self._audit_timing_flush_every:
            return
        # formhp-pdconc1b-ts-1029: the audit events are on this thread's current stream -- no device sync that would also wait for
        # a prefill on the side thread (switch off: the device sync as before)
        from flliper.srt.formhp_pdconc_tsafe import stream_sync

        stream_sync()
        sums: dict = {}
        n = 0
        for round_events in self._audit_pending_rounds:
            prev_label, prev_ev = round_events[0]
            for label, ev in round_events[1:]:
                key = f"{prev_label}->{label}"
                sums[key] = sums.get(key, 0.0) + prev_ev.elapsed_time(ev)
                prev_label, prev_ev = label, ev
            total_key = "TOTAL"
            sums[total_key] = sums.get(total_key, 0.0) + round_events[0][
                1
            ].elapsed_time(round_events[-1][1])
            n += 1
        self._audit_pending_rounds = []
        import json as _json

        with open(self._audit_timing_path, "a") as f:
            f.write(
                _json.dumps({"rounds": n, "ms_avg": {k: v / n for k, v in sums.items()}})
                + "\n"
            )

    def _audit_dump_round(
        self,
        *,
        candidates: torch.Tensor,
        target_predict: Optional[torch.Tensor],
        commit_lens: torch.Tensor,
        prefix_lens: torch.Tensor,
    ) -> None:
        if self._audit_dump_path is None:
            return
        import json as _json
        import time as _time

        rec = {
            "ts": _time.monotonic(),
            "prefix_lens": prefix_lens.tolist(),
            "commit_lens": commit_lens.tolist(),
            "draft": candidates.tolist(),
        }
        if target_predict is not None:
            matches = (candidates[:, 1:] == target_predict[:, :-1]).to(torch.int32)
            rec["match_bits"] = matches.tolist()
            rec["target"] = target_predict.tolist()
        with open(self._audit_dump_path, "a") as f:
            f.write(_json.dumps(rec) + "\n")

    # === END DFLASH AUDIT INSTRUMENTATION ===

    def _solo_setup_vocab_broadcast(self) -> None:
        """Solo: record the geometry the per-round hidden-state broadcast needs
        and give shadow ranks their stub draft-runner surface.

        NO COLLECTIVE and NO vocab gather. The earlier solo implementation
        assembled the FULL unsharded embed + lm_head on the host (~5 GB at a
        ~150k vocab in bf16) purely so the host could embed and sample without
        a collective the absent shadows could not join. That inverted the cost:
        the tables are huge and static, the activations are tiny and per-step.

        The broadcast scheme instead keeps both tables sharded exactly where
        the target already put them:

        * embedding — every rank calls the target's vocab-parallel
          ``embed_tokens`` on the (rank-uniform) block ids; the module's own
          masked-lookup + all_reduce reconstructs the full embedding on every
          rank, so the host gets a bit-identical result to the old local
          ``F.embedding`` against the gathered table (the all_reduce adds
          exact zeros from the non-owning ranks).
        * sampling — the host broadcasts the draft trunk's hidden states and
          every rank runs the EXISTING vocab-parallel greedy reduction
          (``_greedy_sample_from_vocab_parallel_head``) over its own lm_head
          shard. That is the same code path, and the same collective, the
          split placement already uses.

        Shadow ranks therefore DO participate in the draft phase now — as
        vocab-shard logit providers — even though they still run no draft
        forward and hold no draft weights / KV / graphs.
        """
        from flliper.srt.formhp_heads import vocab_is_unsharded
        from flliper.srt.speculative.eagle_worker_v2 import (
            install_shadow_draft_runner_surface,
        )

        # Form B / Form A host-only vocabulary: the host's lm_head and embed_tokens are FULL (tp_size 1), a shadow holds a
        # HostOnlyModule in their place. There is no shard to broadcast hidden states to and nothing to gather: the host
        # samples against its own head, the shadow joins no vocab collective. Process-state decision, never a module probe.
        self._solo_vocab_local = bool(vocab_is_unsharded())
        if self._solo_vocab_local and not self._spec_solo_is_host:
            install_shadow_draft_runner_surface(self.draft_model_runner)
            return

        target_model = self._target_worker.model_runner.model
        lm_head = getattr(target_model, "lm_head", None)
        if lm_head is None:
            raise NotImplementedError(
                "--speculative-draft-placement solo with DFLASH requires the "
                "target to expose an lm_head (every rank samples the draft "
                "block against its own vocab shard of it)."
            )
        # Rank-uniform by construction: the branch below is decided by the
        # target head's MODULE structure, which every rank loads identically.
        weight, quant_method = _resolve_lm_head_compute(
            lm_head, "--speculative-draft-placement solo with DFLASH"
        )
        if weight is not None:
            # Dense lm_head: the hidden dim is the weight's input dim and the
            # broadcast dtype is the weight dtype the greedy matmul casts to
            # anyway, so the payload needs no extra cast on the receiving side.
            self._solo_hidden_dim = int(weight.shape[1])
            self._solo_hs_dtype = weight.dtype
        else:
            # Quantized-resident (GGUF) lm_head: no dense weight to read the
            # geometry off, so take it from the module itself. The broadcast
            # dtype is the head's compute dtype (= the model dtype the target
            # verify feeds into the same kernel), so staging the hidden states
            # into the buffer is a no-op cast and the per-rank
            # `quant_method.apply` below sees exactly what verify sees.
            self._solo_hidden_dim = int(lm_head.embedding_dim)
            self._solo_hs_dtype = (
                getattr(quant_method, "params_dtype", None)
                or self._target_worker.model_runner.dtype
            )
        if not self._spec_solo_is_host:
            # Shadow: expose the loud-AttributeError / None surface on the meta
            # draft runner. No recv buffers to drop — nothing was gathered.
            install_shadow_draft_runner_surface(self.draft_model_runner)

    @property
    def _solo_is_shadow(self) -> bool:
        return self._spec_solo_active and not self._spec_solo_is_host

    def _solo_hidden_broadcast_buf(self, num_tokens: int) -> torch.Tensor:
        """Grow-only [num_tokens, hidden] staging buffer for the per-round
        hidden-state broadcast. Rank-uniform shape/dtype by construction."""
        # NOTE: no device comparison here. ``self.device`` is an INDEXLESS
        # string ("cuda") while an allocated tensor reports "cuda:0", so a
        # device check would miss on every call and reallocate the buffer each
        # round. The worker never migrates devices, so creation on
        # ``self.device`` once is enough.
        if self._solo_hs_buf is None or self._solo_hs_cap < num_tokens:
            cap = max(int(num_tokens), 1)
            self._solo_hs_buf = torch.empty(
                (cap, self._solo_hidden_dim),
                dtype=self._solo_hs_dtype,
                device=self.device,
            )
            self._solo_hs_cap = cap
        return self._solo_hs_buf[:num_tokens]

    def _solo_broadcast_draft_hidden(
        self, num_tokens: int, hidden_states: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Publish the solo host's draft hidden states to every rank.

        This is THE transfer that replaces the full-vocab gather: one
        ``[num_tokens, hidden]`` tensor per draft round (num_tokens =
        bs * (block_size - 1)) instead of ~5 GB of vocab rows held forever.

        CAPTURE SAFETY: called from the eager draft loop only, AFTER the draft
        graph replay has returned — never from inside a captured region. A
        collective captured on the host would have no matching shadow
        participant (the shadows capture no draft graphs at all) and would
        deadlock the round.
        """
        if self._solo_vocab_local:
            # Host-only vocabulary: the head is on this rank, nothing to publish (and no shadow to receive it).
            if hidden_states is None:
                raise RuntimeError(
                    "DFLASH solo with a host-only vocabulary: a shadow asked for the draft hidden states, "
                    "but no rank samples against a shard."
                )
            return hidden_states
        buf = self._solo_hidden_broadcast_buf(num_tokens)
        tp_group = get_tp_group()
        if tp_group.world_size == 1 or num_tokens == 0:
            # Nothing to publish (or nobody to publish to). num_tokens is
            # rank-uniform, so skipping stays symmetric.
            return hidden_states if hidden_states is not None else buf
        if hidden_states is not None:
            if int(hidden_states.shape[-1]) != self._solo_hidden_dim:
                raise RuntimeError(
                    "--speculative-draft-placement solo with DFLASH needs the "
                    "draft trunk's hidden width to match the target lm_head's "
                    f"input width, but got {int(hidden_states.shape[-1])} vs "
                    f"{self._solo_hidden_dim}. The draft cannot be sampled "
                    "against the target's vocab shards."
                )
            # Host: stage into the rank-uniform buffer (this is also the cast
            # to the lm_head weight dtype the greedy matmul would do anyway).
            buf.copy_(hidden_states)
        capture_safe_tp_broadcast(tp_group, (buf,), src=self._spec_solo_rank)
        return buf

    def _solo_broadcast_selector_sample(self, bs: int, sampling_info) -> None:
        """Solo x DFlash2 selector, a SAMPLING round (any non-greedy row):
        the host's (candidate_ids, q_rows) -- the sparse draft distribution
        the verify's accept scatters -- to the shadows, one broadcast each.
        Greedy rounds carry nothing (every rank keeps `_selector_sample`
        None and the verify accepts greedily). Rank-uniform decision: the
        sampling params are the same batch on every rank."""
        if _is_all_greedy(sampling_info):
            return
        if self._solo_vocab_local:
            # Host-only vocabulary: the host owns the accept decision (the shadows hold no logits), so the sparse draft
            # distribution has no receiver.
            return
        tp_group = get_tp_group()
        if tp_group.world_size == 1:
            return
        gamma = int(self.block_size) - 1
        top_k = int(self.selector.top_k)
        if self._spec_solo_is_host:
            if self._selector_sample is None:
                raise RuntimeError(
                    "DFLASH solo host: a sampling round left no selector sample "
                    "to publish to the shadows."
                )
            cand, q = self._selector_sample
            cand = cand.contiguous()
            q = q.contiguous().float()
        else:
            dev = self.device
            cand = torch.empty((bs, gamma, top_k), dtype=torch.int64, device=dev)
            q = torch.empty((bs, gamma, top_k), dtype=torch.float32, device=dev)
        capture_safe_tp_broadcast(tp_group, (cand, q), src=self._spec_solo_rank)
        self._selector_sample = (cand, q)

    def _solo_broadcast_draft_block(self, draft_tokens: torch.Tensor) -> None:
        """One broadcast per round: the host's [bs, block_size] draft block to
        the shadow ranks. Eager (never inside a captured region); capture-safe
        primitive so co-located rigs work too."""
        tp_group = get_tp_group()
        if tp_group.world_size == 1:
            return
        capture_safe_tp_broadcast(
            tp_group, (draft_tokens,), src=self._spec_solo_rank
        )

    @property
    def target_worker(self) -> TpModelWorker:
        return self._target_worker

    @property
    def draft_worker(self):
        # DFLASH drives the draft model through a plain TpModelWorker: the
        # draft KV is materialized from target hidden states, so there is no
        # EagleDraftWorkerBase draft/draft_extend split to wrap it in.
        return self._draft_worker

    @property
    def draft_runner(self):
        # The name the EAGLE family exposes (eagle_worker_v2.draft_runner);
        # kv_cache_builder.get_draft_kv_pool and the flip's draft bootstrap
        # reach the draft KV pool through it for every drafter.
        return self.draft_model_runner

    @property
    def spec_v2_attn_backends(self) -> tuple:
        # Every attn backend a spec_v2 forward touches; consumed by
        # decide_needs_cpu_seq_lens to gate the seq_lens_cpu D2H.
        return (
            self._target_worker.model_runner.attn_backend,
            self.draft_model_runner.attn_backend,
        )

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
    ):
        # Without draft windowing, the draft worker aliases the target
        # request->token mapping and allocation state. With draft windowing
        # enabled, the draft worker keeps a private compact req->token table
        # over the same global KV index space, so radix-cache/prefix-hit KV
        # remains reusable while draft attention sees only the recent window.
        if self._solo_is_shadow:
            # Shadow rank: NO draft KV pool (the draft never runs here; the
            # solo host holds the whole draft KV). Pure VRAM win.
            return
        # FORMHP-PENALTY: the tables of the seats' counts, on every rank that draws the tokens. (This drafter's rounds never told the host's penalizers
        # what they had accepted: a frequency, presence or repetition penalty did nothing behind the first token.)
        seats = getattr(req_to_token_pool, "req_to_token", None)
        if seats is not None and not self.draft_kv_only:
            _penalties_mod.install(
                int(seats.shape[0]),
                int(self.target_worker.model_runner.model_config.vocab_size),
                seats.device,
                without="a penalty has no effect in the rounds of this drafter (as before)",
                group=None if self._spec_solo_active else get_tp_group(),
            )
            if self._spec_solo_active and self._spec_solo_rank != 0 and _penalties_mod.active() is not None:
                logger.warning("%s the draft lies whole on rank %d (--speculative-draft-gpu), and it counts there; the group takes what rank 0 decides, and that rank counts nothing: a penalty has no effect in "
                               "the rounds of this drafter", _penalties_mod.MARK, self._spec_solo_rank)
        if self.draft_kv_only:
            # Producer form (group P): a CHUNK RING the size of one prefill
            # batch. The rows are published hash-keyed into the draft arena
            # inside the same produce() call, so nothing outlives the chunk
            # and no slot of the target pool is mirrored (a mirror would be
            # 20 KiB x every P slot on the last stage's card).
            import dataclasses

            ring = int(self.producer_ring_slots or 0)
            if ring <= 0:
                raise RuntimeError(
                    "DFLASH producer: producer_ring_slots is unset; the "
                    "producer must size the ring before the pools are built"
                )
            ring_cfg = dataclasses.replace(
                memory_pool_config, max_total_num_tokens=ring
            )
            self._draft_worker.alloc_memory_pool(
                memory_pool_config=ring_cfg,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            )
            pool_size = int(
                getattr(self.draft_model_runner.token_to_kv_pool, "size", -1)
            )
            if pool_size < ring:
                raise RuntimeError(
                    "DFLASH producer: the draft chunk ring was built with "
                    f"{pool_size} slots, fewer than the {ring} requested"
                )
            if self.tp_rank == 0:
                logger.info(
                    "DFLASH producer: draft chunk ring of %d slots", pool_size
                )
            return
        self._solo_pool_mapper = self._maybe_init_solo_small_pool(
            memory_pool_config, token_to_kv_pool_allocator
        )
        if self._solo_pool_mapper is not None:
            # Task D: the draft pool holds only num_draft_slots slots; every
            # draft-KV address is translated global->draft slot (mapper) and
            # the draft attention runs over a PRIVATE req_to_token table in
            # draft-slot space (maintained per decode round). The global
            # allocator's config is cloned with the small token count so the
            # standard pool construction sizes the buffers.
            import dataclasses

            small_cfg = dataclasses.replace(
                memory_pool_config,
                max_total_num_tokens=self._solo_pool_mapper.num_draft_slots,
            )
            self._draft_worker.alloc_memory_pool(
                memory_pool_config=small_cfg,
                req_to_token_pool=None,  # private table in draft-slot space
                token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            )
            pool = self.draft_model_runner.token_to_kv_pool
            # The cache controller translates its row-addressed draft
            # transfers (host<->device) through the same mapper.
            pool.pdflip_slot_mapper = self._solo_pool_mapper
            pool_size = int(getattr(pool, "size", -1))
            if pool_size != self._solo_pool_mapper.num_draft_slots:
                raise RuntimeError(
                    "DFLASH small solo pool: the draft KV pool was built "
                    f"with {pool_size} slots instead of the requested "
                    f"{self._solo_pool_mapper.num_draft_slots} "
                    f"({type(pool).__name__}); the pool class does not obey "
                    "max_total_num_tokens -- disable via "
                    "FLLIPER_DFLASH_SOLO_POOL_CAP=off."
                )
            return
        self._draft_worker.alloc_memory_pool(
            memory_pool_config=memory_pool_config,
            req_to_token_pool=(
                None if self.use_compact_draft_cache else req_to_token_pool
            ),
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        )

    def _maybe_init_solo_small_pool(
        self, memory_pool_config, token_to_kv_pool_allocator
    ):
        """Resolve whether the small solo draft pool (task D) applies and
        build its slot mapper. Returns None (full mirror pool) unless every
        precondition holds; each decision is logged."""
        import os

        from flliper.srt.mem_cache.allocator.paged import (
            PagedTokenToKVPoolAllocator,
        )
        from flliper.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
        from flliper.srt.speculative.dflash_solo_pool import (
            DEFAULT_SOLO_POOL_FACTOR,
            SOLO_POOL_FACTOR_ENV,
            DraftKVSlotMapper,
            resolve_dflash_solo_pool_cap,
            selftest_round_capacity,
            solo_pool_draft_slots,
            window_pool_chunk_margin,
            window_pool_round_need,
        )

        # WINDOW POOL (Weg 2 group D, DFlash2): with the compact draft cache
        # (--speculative-draft-window-size W) the draft attends to the last
        # W tokens only, so the draft pool needs rows for W tokens per
        # running request, not a mirror of the target pool (12.8 KiB/token
        # on the 5090's head share x 670k slots would be 8.6 GB). Same slot
        # mapper as the small solo pool, cap = W, no per-request ctx guard.
        self._window_pool = bool(
            self.use_compact_draft_cache
            and os.environ.get("FLLIPER_DFLASH_WINDOW_POOL", "0") == "1"
        )
        try:
            # formhp-pf2b-auxtail-1129 (344): the PF2b stage pass keeps only the end of a request's features when this pool keeps a window only
            from flliper.srt import formhp_pf2b_auxpieces as _ap344

            _ap344.note_window_pool(self._window_pool, int(self.draft_window_size) if self._window_pool else 0)
        except Exception:  # noqa: BLE001 -- not noted: every row is kept, as before
            pass
        if self._window_pool:
            cap, source = (
                int(self.draft_window_size),
                "window pool (FLLIPER_DFLASH_WINDOW_POOL=1, cap = --speculative-draft-window-size)",
            )
        else:
            if not (self._spec_solo_active and self._spec_solo_is_host):
                return None
            if self.use_compact_draft_cache:
                return None
            cap, source = resolve_dflash_solo_pool_cap(self.server_args)
        if cap is None:
            logger.info(
                "DFLASH solo draft pool: full global-mirror pool (%s).", source
            )
            return None
        if memory_pool_config is None or token_to_kv_pool_allocator is None:
            logger.warning(
                "DFLASH solo draft pool: cap %d resolved (%s) but no memory "
                "pool config / allocator was provided; keeping the full "
                "mirror pool.",
                cap,
                source,
            )
            return None
        # Slot lifetimes are mirrored through the allocator's free listener;
        # wired + verified for the two token-granular allocators (page 1).
        # The uneven-DCP rig uses PagedTokenToKVPoolAllocator with the
        # NATURAL page_size 1 and size = the GLOBAL virtual index space.
        alloc_ok = type(token_to_kv_pool_allocator) is TokenToKVPoolAllocator or (
            type(token_to_kv_pool_allocator) is PagedTokenToKVPoolAllocator
            and int(token_to_kv_pool_allocator.page_size) == 1
        ) or (
            # Form B host (page 64): PagedTokenToKVPoolAllocator.free/clear call _notify_free/_notify_clear with
            # the freed TOKEN indices, the same contract as page 1. Without this the window pool fell back to the
            # full mirror pool, 2.5 GiB of draft KV at 262144 tokens that the plan priced as 21 MiB (formb8).
            self._window_pool
            and envs.FLLIPER_FORMHP.get()
            and type(token_to_kv_pool_allocator) is PagedTokenToKVPoolAllocator
        )
        if not alloc_ok:
            logger.warning(
                "DFLASH solo draft pool: allocator %s (page_size=%s) is not "
                "a wired token-granular allocator; free-listener coverage "
                "unverified -- keeping the full mirror pool.",
                type(token_to_kv_pool_allocator).__name__,
                getattr(token_to_kv_pool_allocator, "page_size", "?"),
            )
            return None
        factor = float(
            os.environ.get(SOLO_POOL_FACTOR_ENV, DEFAULT_SOLO_POOL_FACTOR)
        )
        if factor < 1.0:
            raise ValueError(
                f"{SOLO_POOL_FACTOR_ENV} must be >= 1.0; got {factor}."
            )
        # The GLOBAL slot index space: the allocator's size (under even DCP
        # it exceeds the per-rank token count; cache locs index into it).
        num_global = max(
            int(memory_pool_config.max_total_num_tokens),
            int(getattr(token_to_kv_pool_allocator, "size", 0)),
        )
        mrr = int(
            memory_pool_config.max_running_requests
            or self.server_args.max_running_requests
            or 1
        )
        block = int(self.block_size)
        # Sizing: live sub-cap requests need at most (cap + block) tokens
        # each; the factor is the safety margin for radix-retained sub-cap
        # prefixes (they keep their draft KV for later reuse). +1: draft
        # slot 0 is the reserved zero-KV hole slot.
        # Review 26.10. (RISK): under the Form B window pool one prefill forward writes up to
        # chunked_prefill_size rows before the window trims; 4105 slots against a 4096-token chunk left
        # 9 rows of margin -> "pool exhausted". ONE formula (solo_pool_draft_slots) for this allocation and
        # for the planner that prices it (pool_configurator.window_pool_draft_slots).
        # formhp-drafter-1029: the chunk margin is counted ONCE (one prefill forward writes <= chunk rows in all), not
        # once per running request -- window_pool_chunk_margin says which form applies (FLLIPER_DFLASH_WINDOW_POOL_EXACT,
        # HiCache draft tier); the planner prices through the same two calls.
        chunk = 0
        margin_form = "none"
        if self._window_pool and envs.FLLIPER_FORMHP.get():
            chunk, margin_form = window_pool_chunk_margin(self.server_args)
        num_draft_slots = solo_pool_draft_slots(
            cap, block, mrr, factor, chunk, exact=(margin_form == "exact")
        )
        if num_draft_slots >= num_global:
            logger.info(
                "DFLASH solo draft pool: sized cap pool (%d slots) would not "
                "beat the global pool (%d slots); keeping the mirror pool.",
                num_draft_slots,
                num_global,
            )
            return None
        # FLLIPER_DFLASH_WINDOW_POOL_SYNC_FREE (default off): the window pool's
        # mapper and per-round rebuild without host reads (dflash_solo_pool).
        sync_free = bool(
            self._window_pool and envs.FLLIPER_DFLASH_WINDOW_POOL_SYNC_FREE.get()
        )
        # Review 26.10. (BUG-1): a paged allocator hands out pages 1..num_pages, so token ids reach
        # size + page_size - 1; translate_read/write index the map without a bounds check.
        num_global += max(0, int(getattr(token_to_kv_pool_allocator, "page_size", 1) or 1) - 1)
        mapper = DraftKVSlotMapper(
            num_global_slots=num_global,
            num_draft_slots=num_draft_slots,
            ctx_cap=int(cap),
            device=self.device,
            sync_free=sync_free,
        )
        if sync_free:
            logger.info(
                "DFLASH window pool: SYNC-FREE mapper armed "
                "(FLLIPER_DFLASH_WINDOW_POOL_SYNC_FREE=1) -- no host read on "
                "the per-round rebuild / draft-KV append; exact reads only "
                "for writes beyond the free-count bound."
            )
        # S84: declared a per-slot MIRROR -- a page move (d_kv_compact) must not
        # re-point slots under it (its draft rows are keyed by the old slot id).
        from flliper.srt.mem_cache.allocator.base import (
            LISTENER_ROLE_SLOT_MIRROR,
            mark_listener,
        )

        token_to_kv_pool_allocator.register_free_listener(
            mark_listener(
                lambda idx: mapper.on_global_free(idx), LISTENER_ROLE_SLOT_MIRROR, mapper
            ),
            mark_listener(
                lambda: mapper.on_global_clear(), LISTENER_ROLE_SLOT_MIRROR, mapper
            ),
        )
        # FLLIPER_DFLASH_WINDOW_POOL_DEDUP_CARRY (default off): a D prefill of a
        # span the radix already holds (e.g. past a mamba-refused match) writes
        # its draft rows to FRESH slots, and the insert then frees those in
        # favour of the tree's older slots, which carry no draft row -- the
        # computed draft KV is thrown away and the window reads zero holes.
        # With the switch the dedup hands each fresh draft row to the kept
        # slot instead (dflash_solo_pool.DraftKVSlotMapper._apply_alias).
        if self._window_pool and envs.FLLIPER_DFLASH_WINDOW_POOL_DEDUP_CARRY.get():
            if hasattr(token_to_kv_pool_allocator, "register_alias_listener"):
                token_to_kv_pool_allocator.register_alias_listener(
                    mapper.on_global_alias
                )
                logger.info(
                    "DFLASH window pool: DEDUP-CARRY armed "
                    "(FLLIPER_DFLASH_WINDOW_POOL_DEDUP_CARRY=1) -- radix dedup "
                    "moves the fresh draft rows to the kept slots."
                )
            else:
                logger.warning(
                    "DFLASH window pool: FLLIPER_DFLASH_WINDOW_POOL_DEDUP_CARRY=1 "
                    "but allocator %s has no alias listener; carry NOT armed.",
                    type(token_to_kv_pool_allocator).__name__,
                )
        if chunk > 0:
            legacy_slots = solo_pool_draft_slots(cap, block, mrr, factor, chunk, exact=False)
            formula = (
                f"max(1 + (cap {cap} + block {block}) x max_running {mrr} x factor {factor:g}, "
                + (
                    f"1 + chunk {chunk} + (cap {cap} + block {block}) x max_running {mrr})"
                    if margin_form == "exact"
                    else f"1 + (chunk {chunk} + cap {cap} + block {block}) x max_running {mrr})"
                )
            )
        else:
            legacy_slots = num_draft_slots
            formula = f"1 + (cap {cap} + block {block}) x max_running {mrr} x factor {factor:g}"
        logger.info(
            "DFLASH small solo draft pool ACTIVE: ctx cap %d (%s), "
            "%d draft slots (= %s; chunk margin %s) instead of %d global slots.",
            cap,
            source,
            num_draft_slots,
            formula,
            margin_form,
            num_global,
        )
        if chunk > 0 and margin_form == "exact":
            # Boot self-test in the real path (formhp-drafter-1029): the worst round the exact sizing claims to hold,
            # played on THIS mapper before any request, then reset. A failure raises with the Notaus named instead of
            # serving a pool that could exhaust mid-request (the pool is built from num_draft_slots right after).
            row_bytes = 0
            try:
                geo = getattr(self.model_runner, "dflash_family_draft_kv_geometry", None)
                layers = getattr(self.model_runner, "dflash_family_draft_num_layers", None)
                kv_dtype = getattr(self.model_runner, "kv_cache_dtype", None)
                if geo and layers and kv_dtype is not None:
                    kv_heads, head_dim, v_head_dim = (int(x) for x in geo)
                    from flliper.srt.formhp_draft_cells import cell_bytes  # v100-1224

                    row_bytes = int(layers) * cell_bytes(self.model_runner, kv_heads, head_dim, v_head_dim, kv_dtype)
            except Exception:  # noqa: BLE001 -- the MiB figure is cosmetic; the slot counts carry the line
                row_bytes = 0
            st = selftest_round_capacity(mapper, cap, block, mrr, chunk)
            logger.info(
                "DFLASH-WINDOW-POOL-EXACT SELFTEST %s: slots %d (need %d = 1 + chunk %d + max_running %d x (W %d + "
                "block %d)), legacy formula %d slots, saved %d slots%s; worst round played on the real mapper: "
                "reclaims %d, window holes %d%s",
                "ok" if st["ok"] else "FAILED",
                num_draft_slots,
                window_pool_round_need(cap, block, mrr, chunk),
                chunk,
                mrr,
                cap,
                block,
                legacy_slots,
                legacy_slots - num_draft_slots,
                (f" ({(legacy_slots - num_draft_slots) * row_bytes >> 20} MiB)" if row_bytes > 0 else ""),
                st["reclaims"],
                st["holes"],
                (f" -- {st['why']}" if st["why"] else ""),
            )
            # The plan prices the pool through pool_configurator.window_pool_draft_slots (server args); this allocation
            # uses the memory pool config's max_running. A difference is a mispriced post, named here.
            try:
                from flliper.srt.model_executor.pool_configurator import window_pool_draft_slots

                planned = int(window_pool_draft_slots(self.server_args, int(cap)))
            except Exception as e:  # noqa: BLE001
                planned = -1
                logger.warning("DFLASH-WINDOW-POOL-EXACT: planner slot count unavailable (%s)", e)
            if planned >= 0 and planned != int(num_draft_slots):
                logger.warning(
                    "DFLASH-WINDOW-POOL-EXACT: the plan priced %d draft slots, the pool allocates %d "
                    "(max_running %d here vs server args %s) -- the drafter post is off by %d rows",
                    planned, num_draft_slots, mrr, getattr(self.server_args, "max_running_requests", None),
                    int(num_draft_slots) - planned,
                )
            if not st["ok"]:
                raise RuntimeError(
                    "DFLASH-WINDOW-POOL-EXACT SELFTEST FAILED: the exact window-pool size "
                    f"({num_draft_slots} slots) does not hold one worst round ({st['why']}). "
                    "Notaus: FLLIPER_DFLASH_WINDOW_POOL_EXACT=0 restores the previous size."
                )
        return mapper

    def init_attention_backends(self):
        # The mamba-verify-commit flag is a TARGET-pool property (read on every
        # rank), so resolve it before any shadow short-circuit.
        self._need_mamba_verify_commit = (
            self.model_runner.mambaish_config is not None
            and hasattr(
                self.model_runner.attn_backend,
                "update_mamba_state_after_mtp_verify",
            )
        )
        if self._solo_is_shadow:
            # Shadow rank: the draft forward never runs here -> no draft
            # attention backend (skips its flashinfer workspace too).
            return
        self._draft_worker.init_attention_backends()
        if self._draft_window_attn() is not None:
            self._window_hole_mask = False  # v100-1224: the draft's own attention does not look at a position without a cell; nothing to count or correct

    def _draft_window_attn(self):
        """v100-1224 (FORMHP-DRAFT-CELLS): the attention of a draft with int8 cells (layers/attention/draft_window_attn.DraftWindow); None = FlashInfer serves the draft, with a plan a round."""
        from flliper.srt.layers.attention import draft_window_attn

        return draft_window_attn.serving(self.__dict__.get("draft_model_runner"))

    def _prove_drawn_rounds(self) -> None:
        """The self-tests the first round with a temperature asks for (the target's distribution, the accept on the kept tokens) run while the server starts: over the
        27B's 248 320 tokens they take 2.7 s, on every card at once, and the first such answer stood still for them. They load the kernels of such a round as
        well. A server whose rounds are recorded at the start (FORMHP) draws in that recording already."""
        if self.selector is None or envs.FLLIPER_FORMHP.get():
            return
        import time

        from flliper.srt.speculative import formhp_selector_accept as _sa

        t0 = time.perf_counter()
        try:
            _sampler_parity_ensure(self.device)
            _sa.ensure_selftest(self.device, int(self.target_worker.model_runner.model_config.vocab_size))
        except Exception as exc:  # noqa: BLE001 -- the first such round asks again
            logger.warning("DFLASH the self-tests of a drawn round did not run at the start: %s: %s", type(exc).__name__, exc)
        if is_cuda():
            torch.cuda.empty_cache()                         # (their matrices over the vocabulary are nobody's any more)
        if self.tp_rank == 0:
            logger.info("DFLASH rounds with a temperature are proven at the start: %.1f s", time.perf_counter() - t0)

    def init_cuda_graphs(self):
        if self._solo_is_shadow:
            # Shadow rank: capture NO draft graphs (the draft forward never
            # runs here).
            return
        if self.draft_kv_only:
            # Producer form: no draft round ever runs, so no verify/decode
            # graph and no greedy-head sampler. The eager-only terminal state
            # is installed by the draft worker's own init (the same refusal
            # DraftKvProducer.init_cuda_graphs relies on), never by skipping
            # the call.
            self._draft_worker.init_cuda_graphs(capture_decode_cuda_graph=False)
            return
        self._prove_drawn_rounds()
        self._install_draft_pad_sink()  # formhp-padsink-1102: BEFORE the draft capture (the registry is built with the sink policy)
        if self._spec_solo_is_host:
            # Solo host: the draft graphs capture rank-locally (weight-TP=1,
            # collective-free forward) while shadows skip draft capture, so the
            # capture backends must not issue their per-warmup TP barrier
            # against this runner (it would deadlock on the absent shadows).
            self.draft_model_runner.spec_solo_rank_local_graphs = True
        capture_decode_cuda_graph = (
            self.server_args.cuda_graph_config.decode.backend != Backend.DISABLED
        )
        if is_cuda() and capture_decode_cuda_graph:
            if self._spec_solo_is_host:
                # xsn384/385 (19.09.): the shadows left this method at the top,
                # so the group-minimum here is a collective with no peers -- the
                # host hung in it and the shadows timed out in the sampler
                # warmup barrier. The solo host's draft graphs are rank-local;
                # so is their memory question.
                from flliper.srt.utils import get_available_gpu_memory as _gag
                available_mem = _gag(self.device, self.gpu_id, distributed=False)
            else:
                available_mem = self._tp_sync.available_memory_gb(
                    SpecTpSyncSite.DFLASH_MEM,
                    self.device,
                    self.gpu_id,
                    group=get_tp_group(),
                )
            min_free_gb = self._draft_graph_min_free_gb()
            if available_mem < min_free_gb and self._spec_solo_is_host and envs.FLLIPER_FORMHP.get() and envs.FLLIPER_FORMHP_DRAFT_GRAPH_FLOOR.get():
                # formhp-bootfix-1110: under the near-OOM line the capture is not attempted -- but the drafter is not left eager silently: the place is waited for (bounded), then a defect
                available_mem = _draft_place_wait(self, min_free_gb)
                if available_mem < min_free_gb:
                    _draft_capture_defect(
                        self,
                        RuntimeError(f"only {available_mem:.2f} GB GPU memory is available after target backend initialization (gate {min_free_gb:.2f} GB)"),
                        0,
                    )
            if available_mem < min_free_gb:
                capture_decode_cuda_graph = False
                logger.warning(
                    "Disable DFLASH draft cuda graph because only %.2f GB GPU "
                    "memory is available after target backend initialization (gate %.2f GB).",
                    available_mem,
                    min_free_gb,
                )
        if capture_decode_cuda_graph:
            # Must run before capture so the draft graph folds the head in.
            self._draft_sampler = self._maybe_build_draft_sampler()
            if self._draft_sampler is not None:
                self._draft_sampler_hook = make_draft_sampler_capture_hook(self._draft_sampler)
                self.draft_model_runner.capture_tail_hooks.append(self._draft_sampler_hook)
        if (
            capture_decode_cuda_graph
            and envs.FLLIPER_FORMHP.get()
            and self._spec_solo_is_host
        ):
            # formb9 26.10. died here (flashinfer PrefillPlanImpl "num_qo_heads 32 should be divisible by
            # num_kv_heads 6"); root cause fixed in flashinfer_backend._formhp_solo_draft_full_head_counts, so the
            # capture is ON again. Named fallback: the solo host's draft capture is rank-local (the shadows skip
            # it), so a capture that still raises leaves the drafter EAGER on this rank instead of killing the boot.
            # formhp-bootfix-1110: OOM -> place released + captured again; lost for good -> named DraftGraphCaptureDefect (EAGER_OK=1: the old fallback, returns False)
            if _draft_capture_placed(self):
                from flliper.srt.utils import get_available_gpu_memory as _gag

                free_after = _gag(self.device, self.gpu_id, distributed=False)
                logger.info(
                    "FORMHP-DRAFT-GRAPH DFLASH draft decode cuda graph CAPTURED on the solo host "
                    "(free before %.2f GB, after %.2f GB: the capture took %.2f GB)",
                    available_mem,
                    free_after,
                    available_mem - free_after,
                )
            self._zero_draft_hole_slot("after the draft capture / eager fallback")  # formhp-padsink-1102
            return
        self._draft_worker.init_cuda_graphs(
            capture_decode_cuda_graph=capture_decode_cuda_graph
        )
        self._zero_draft_hole_slot("after init_cuda_graphs")  # formhp-padsink-1102

    def _zero_draft_hole_slot(self, why: str) -> int:
        """formhp-padsink-1102: zero row 0 (the HOLE slot every unmapped window entry reads) of every draft layer's K and V. The capture's
        own warm-up forwards write it; called at the end of EVERY capture (``capture_end_hooks``) and after ``init_cuda_graphs``. Standard
        3-D layout only; returns the number of layers zeroed (0 = nothing to do)."""
        pool = getattr(self.draft_model_runner, "token_to_kv_pool", None)
        ks, vs = getattr(pool, "k_buffer", None), getattr(pool, "v_buffer", None)
        if self.__dict__.get("_solo_pool_mapper") is None or not self.__dict__.get("_pad_sink_slot_set") or not (ks and vs):
            return 0
        n = 0
        if ks[0].dim() == 3 and vs[0].dim() == 3:
            with torch.no_grad():
                for k, v in zip(ks, vs):
                    k[0].zero_()
                    v[0].zero_()
                    n += 1
        if n and not self.__dict__.get("_pad_sink_zero_said"):
            self._pad_sink_zero_said = True
            logger.info("FORMHP-PADSINK hole slot zeroed in %d draft layer(s) (%s; named once, repeated at every capture end)", n, why)
        return n

    def _install_draft_pad_sink(self) -> str:
        """formhp-padsink-1102 (root cause of the DRAFT-CHAIN self-test flake, formb230z3): under the small solo / window pool the
        draft slot 0 is the HOLE slot -- every unmapped window entry reads it, documented as zero K/V. Two things wrote it:

          * a padded draft graph replay: ``fill_from`` zeroes the padded tail of ``out_cache_loc`` (registry slot, ZERO policy) and the
            draft attention saves K/V of ALL ``q`` rows at ``out_cache_loc`` before it reads (flashinfer_backend ``set_kv_buffer(layer,
            cache_loc, k, v)``) -- the padded rows' K/V, computed from stale padded inputs, landed in the hole slot at every replay;
          * the capture's own warm-up forwards (``out_cache_loc`` all zero) wrote it, at boot and at every recapture.

        A hole row's draft therefore attended over bytes that differ from one replay to the next (chained draft vs old-path draft: a
        different candidate lattice on exactly the rows with holes), and the accept rate of hole rows read garbage, not zero.

        Fix (review 18: not a policy change after the fact): BEFORE the draft capture the runner is told its sink --
        ``draft_model_runner.graph_out_cache_loc_pad = mapper.pad_sink_slot`` (the first row past the mapper's range, never mapped, never read).
        The decode graph runner then registers ``out_cache_loc`` with FILL_SENTINEL(sink) from the start (so a re-registration cannot bring
        ZERO back), fills the whole input buffer with the sink before every capture (the first, ``recapture_if_needed``), names + repairs a
        policy that is not the sink's at a replay load, and runs ``capture_end_hooks`` after every capture: the hook zeroes the hole slot
        again. Returns a status string (logged). FLLIPER_FORMHP_DRAFT_PAD_SINK=0 = the old behaviour."""
        from flliper.srt.speculative import dflash_solo_pool as _sp

        mapper = self.__dict__.get("_solo_pool_mapper")
        if mapper is None:
            return "no solo pool mapper (the draft pool is the full mirror: no hole slot)"
        if not _sp.pad_sink_on():
            return f"off ({_sp.PAD_SINK_ENV}=0)"
        drm = self.draft_model_runner
        pool = drm.token_to_kv_pool
        sink = int(mapper.pad_sink_slot)
        rows = int(getattr(pool, "size", -1)) + int(getattr(pool, "page_size", 1) or 1)
        _k = getattr(pool, "k_buffer", None)
        if _k and _k[0].dim() == 3:
            rows = min(rows, int(_k[0].shape[0]))  # the physical rows, not the formula
        if int(getattr(pool, "size", -1)) != int(mapper.num_draft_slots) or rows <= sink:
            logger.warning("FORMHP-PADSINK not installed: draft pool size %s rows %d vs mapper slots %d -- no spare row for the sink",
                           getattr(pool, "size", "?"), rows, int(mapper.num_draft_slots))
            return "no spare pool row"
        drm.graph_out_cache_loc_pad = sink
        self._pad_sink_slot_set = True
        hooks = getattr(drm, "capture_end_hooks", None)
        if hooks is not None and not self.__dict__.get("_pad_sink_hook"):
            self._pad_sink_hook = lambda runner: self._zero_draft_hole_slot("end of a draft capture")
            hooks.append(self._pad_sink_hook)
        zeroed = self._zero_draft_hole_slot("install")
        msg = (
            f"padded draft graph rows will write row {sink} (the first row past the mapper's {int(mapper.num_draft_slots)} slots) instead of the "
            f"hole slot 0 (registered with the runner before its capture; hole slot zeroed in {zeroed} layer(s) now and at every capture end)"
        )
        logger.info("FORMHP-PADSINK %s (%s)", msg, _sp.PAD_SINK_ENV)
        return msg

    def _draft_graph_min_free_gb(self) -> float:
        """formhp-draftgraph-1029: the free memory the draft decode capture asks for. Upstream's 1.0 GB stays everywhere but
        on the Form B solo host, where it sat ON the ~1 GB corridor line and made it a run-time gate (the
        line is a plan target, only near-OOM < 400 MiB is hard): formb177B/178nl/179/179h1 had 0.28-0.99 GB free, skipped the
        capture, drafted eager (x_chain 1.7 -> 9 ms of host launches) and lost 1.5-2.5 ms per bs1 round. There the gate is
        the near-OOM line; a capture that still does not fit raises into the named eager fallback.
        FLLIPER_FORMHP_DRAFT_GRAPH_FLOOR=0: the 1.0 GB gate (named fallback)."""
        if (
            self._spec_solo_is_host
            and envs.FLLIPER_FORMHP.get()
            and envs.FLLIPER_FORMHP_DRAFT_GRAPH_FLOOR.get()
        ):
            from flliper.srt.formhp_vram_ledger import NEAR_OOM_MIB

            return NEAR_OOM_MIB / 1024.0
        return 1.0

    def _solo_selector_fold_ok(self) -> bool:
        """formhp-dstep-1026: may the DFlash2 selector fold into the draft graph although draft-solo is active?

        Only on the solo HOST with a host-only vocabulary (Form B: ``vocab_is_unsharded``): there the eager selector
        path joins no collective at all (``_solo_broadcast_draft_hidden`` returns the rows unchanged,
        ``_solo_broadcast_selector_sample`` returns at once, ``compute_candidates`` takes its tp_size-1 head branch), so
        the reason the solo draft keeps its sampler eager -- shadows joining the vocab-parallel reduction -- does not
        exist. The per-round draft-block broadcast to the shadows stays where it is (after the replay, eager). Greedy rows
        are bit-identical (``sample_path`` selects the argmax by ``greedy_mask``; the same kernels run, replayed instead
        of launched one by one). ``FLLIPER_FORMHP_DRAFT_SELECTOR_FOLD=0``: the eager selector (named fallback)."""
        return bool(
            self._spec_solo_is_host
            and self._solo_vocab_local
            and getattr(self, "selector", None) is not None
            and envs.FLLIPER_FORMHP_DRAFT_SELECTOR_FOLD.get()
        )

    def _formhp_draft_eager_fallback(self, exc: BaseException) -> None:
        """Form B solo host: the draft decode capture raised -> eager drafter, named, not a dead boot."""
        logger.warning(
            "FORMHP-DRAFT-GRAPH FALLBACK EAGER: DFLASH draft decode cuda graph capture raised %s: %s -- "
            "the drafter runs eager on the solo host (rank-local; shadows never capture the draft)",
            type(exc).__name__,
            str(exc).splitlines()[0] if str(exc) else "",
        )
        if self._draft_sampler is not None:
            # The sampler folds only into a captured graph; the eager drafter samples through the plain head.
            hook = getattr(self, "_draft_sampler_hook", None)
            hooks = getattr(self.draft_model_runner, "capture_tail_hooks", [])
            if hook is not None and hook in hooks:
                hooks.remove(hook)
            self._draft_sampler = None
            self._solo_selector_folded = False
        self.draft_model_runner._install_eager_only_runners(
            "FORMHP-DRAFT-GRAPH draft runner EAGER after a failed decode capture (Form B solo host)"
        )
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass

    def _maybe_build_draft_sampler(self):
        def _eager(reason):
            if self.tp_rank == 0:
                logger.info("DFLASH draft greedy head kept eager (reason=%s).", reason)
            return None

        if envs.FLLIPER_DFLASH_EAGER_DRAFT_SAMPLER.get():
            return _eager("FLLIPER_DFLASH_EAGER_DRAFT_SAMPLER=1")
        if self._spec_solo_active and not self._solo_selector_fold_ok():
            # Solo samples through the vocab-parallel greedy reduction, which
            # is a TP collective and must stay eager (outside the replayed
            # region) so the shadow ranks can join it.
            return _eager("draft-solo")
        if self.block_size <= 1:
            return _eager("block_size<=1")
        target_model = self._target_worker.model_runner.model
        lm_head = getattr(target_model, "lm_head", None)
        if lm_head is None:
            return _eager("no target lm_head")

        if self.selector is not None:
            # compute_candidates needs the target lm_head attached before capture.
            # A gate-admitted quantized head is capture-safe: the target's own
            # logits path already runs the same kernel under CUDA graphs.
            if not is_dense_head_weight(
                getattr(lm_head, "weight", None)
            ) and not should_apply_lm_head_quant_method(
                lm_head, getattr(lm_head, "quant_method", None)
            ):
                return _eager("unsupported quantized lm_head")
            self.draft_model.lm_head = lm_head
            if self.tp_rank == 0:
                logger.info(
                    "DFLASH selector decode (greedy + sampling) folded into the "
                    "draft cuda graph."
                )
            if self._spec_solo_active or get_tp_group().world_size == 1:
                # v100-1224 (FORMHP-DRAFT-VOCAB): this rank alone holds the vocabulary and drafts.
                from flliper.srt.speculative import formhp_draft_vocab

                formhp_draft_vocab.arm(
                    self.draft_model,
                    lm_head,
                    sessions=list(self.server_args.cuda_graph_config.decode.bs),
                    block_size=self.block_size,
                    model_dir=str(getattr(self.server_args, "model_path", "") or ""),
                )
            if self._spec_solo_active:
                self._solo_selector_folded = True
                logger.info(
                    "FORMHP-DRAFT-SELECTOR folded into the draft cuda graph on the solo host (host-only vocabulary: no "
                    "shadow joins a vocab collective; FLLIPER_FORMHP_DRAFT_SELECTOR_FOLD=0 = the eager selector)"
                )
            return _SelectorDraftSampler(
                draft_model=self.draft_model,
                block_size=self.block_size,
                max_bs=max(self.server_args.cuda_graph_config.decode.bs),
                device=self.device,
            )
        # The DFlash2 selector above folds under TP as upstream does (df2a,
        # 17.09.: eager selector 57.9 tok/s vs NEXTN 73.7 on the same prompts):
        # its candidate top-k all-gathers K logits per rank inside the graph,
        # the in-graph philox draw is replay-uniform across ranks (same seed,
        # same replay count), and the accept decisions ride SpecTpSync.  Only
        # the legacy greedy head sampler below stays TP=1-only on this line.
        if get_tp_group().world_size != 1:
            return _eager("tp>1")
        if not hasattr(lm_head, "weight"):
            return _eager("quantized lm_head has no dense weight")
        if not is_dense_head_weight(lm_head.weight):
            # Quantized lm_head (FP8/INT) would break the static matmul.
            return _eager("quantized lm_head")
        tp_group = get_tp_group()
        if not hasattr(lm_head, "shard_indices"):
            num_org = int(lm_head.weight.shape[0])
            org_vocab_start = 0
        else:
            shard = lm_head.shard_indices
            if int(shard.num_added_elements) != 0:
                return _eager("added vocab")
            num_org = int(shard.num_org_elements)
            org_vocab_start = int(shard.org_vocab_start_index)
        if self.tp_rank == 0:
            logger.info("DFLASH draft greedy head folded into the draft cuda graph.")
        return _DflashDraftSampler(
            weight=lm_head.weight,
            block_size=self.block_size,
            num_org=num_org,
            org_vocab_start=org_vocab_start,
            max_bs=max(self.server_args.cuda_graph_config.decode.bs),
            tp_group=tp_group,
        )

    def _init_fused_kv_helper(self) -> None:
        """Initialize the fused KV materialization helper with pre-stacked weights."""
        try:
            layers = self.draft_model.layers
            fused_disable_reason: Optional[str] = None

            if len(layers) == 0:
                fused_disable_reason = "no layers found"
            elif not getattr(self.draft_model, "supports_fused_context_kv", False):
                fused_disable_reason = "draft model does not support fused context KV"

            if fused_disable_reason is not None:
                if self.tp_rank == 0:
                    logger.info(
                        "DFLASH fused KV materialization disabled: %s",
                        fused_disable_reason,
                    )
                self._use_fused_kv_materialize = False
                self._fused_kv_helper = None
                return

            for layer_idx, layer in enumerate(layers):
                attn = layer.self_attn
                eligible, reason = can_dflash_use_fused_qkv_proj(attn.qkv_proj)
                if not eligible:
                    fused_disable_reason = f"{reason}: layer={layer_idx}"
                    break

                # Keep semantics aligned with set_kv_buffer scaling behavior.
                k_scale = getattr(attn.attn, "k_scale", None)
                v_scale = getattr(attn.attn, "v_scale", None)
                if k_scale is not None and not math.isclose(float(k_scale), 1.0):
                    fused_disable_reason = (
                        "non-unit k_scale is not supported for fused KV path: "
                        f"layer={layer_idx}, k_scale={k_scale}"
                    )
                    break
                if v_scale is not None and not math.isclose(float(v_scale), 1.0):
                    fused_disable_reason = (
                        "non-unit v_scale is not supported for fused KV path: "
                        f"layer={layer_idx}, v_scale={v_scale}"
                    )
                    break

                rope_is_neox_style = bool(
                    getattr(attn.rotary_emb, "is_neox_style", True)
                )
                if not rope_is_neox_style:
                    fused_disable_reason = (
                        "non-neox RoPE is not supported for fused KV path: "
                        f"layer={layer_idx}, rope_is_neox_style={rope_is_neox_style}"
                    )
                    break

            if fused_disable_reason is not None:
                if self.tp_rank == 0:
                    logger.info(
                        "DFLASH fused KV materialization disabled: %s",
                        fused_disable_reason,
                    )
                self._use_fused_kv_materialize = False
                self._fused_kv_helper = None
                return

            FusedKVMaterializeHelper = _get_fused_kv_materialize_helper()
            first_attn = layers[0].self_attn
            rotary_emb = first_attn.rotary_emb

            self._fused_kv_helper = FusedKVMaterializeHelper(
                layers=layers,
                rotary_emb=rotary_emb,
                num_kv_heads=first_attn.num_kv_heads,
                head_dim=first_attn.head_dim,
                device=self.device,
                max_position_hint=self.target_worker.model_runner.model_config.context_len
                + int(self.block_size),
            )
            if self.tp_rank == 0:
                logger.info(
                    "DFLASH fused KV materialization enabled. "
                    "n_layers=%d, num_kv_heads=%d, head_dim=%d",
                    len(layers),
                    first_attn.num_kv_heads,
                    first_attn.head_dim,
                )
        except Exception as e:
            logger.warning(
                "DFLASH fused KV initialization failed, falling back to sequential path: %s",
                e,
            )
            self._use_fused_kv_materialize = False
            self._fused_kv_helper = None

    def _ensure_draft_block_buffers(self, bs: int) -> None:
        cap = (
            0
            if self._draft_block_ids_buf is None
            else int(self._draft_block_ids_buf.shape[0])
        )
        if cap >= int(bs):
            return

        new_cap = max(self._stable_buffer_cap(bs), cap * 2 if cap > 0 else int(bs))
        self._note_round_buffer_realloc("draft block", int(cap), int(new_cap), (
            "_draft_block_ids_buf", "_draft_block_positions_buf", "_draft_block_tokens_buf", "_draft_verify_out_cache_loc_buf",
            "_draft_block_end_buf", "_draft_seq_lens_cpu_buf"))
        device = self.device
        block_size = int(self.block_size)
        self._draft_block_ids_buf = torch.empty(
            (new_cap, block_size), dtype=torch.long, device=device
        )
        self._draft_block_positions_buf = torch.empty(
            (new_cap, block_size), dtype=torch.int64, device=device
        )
        self._draft_block_tokens_buf = torch.empty(
            (new_cap, block_size), dtype=torch.long, device=device
        )
        self._draft_verify_out_cache_loc_buf = torch.empty(
            (new_cap, block_size), dtype=torch.int64, device=device
        )
        self._draft_block_end_buf = torch.empty(
            (new_cap,), dtype=torch.int32, device=device
        )
        self._draft_seq_lens_cpu_buf = torch.empty(
            (new_cap,), dtype=torch.int32, device="cpu"
        )

    def __getattr__(self, name):
        # Delegate anything not implemented yet to the target worker. Guard
        # the backing field so a lookup before __init__ sets it raises
        # AttributeError instead of recursing through the property.
        if name == "_target_worker":
            raise AttributeError(name)
        return getattr(self.target_worker, name)

    def clear_cache_pool(self):
        # The target worker owns the shared KV allocator/cache. For the compact
        # sliding-window path, the draft req->token view is rebuilt from committed
        # target state before each draft forward, so there is nothing persistent
        # to flush here.
        pass

    def _gather_req_to_token_masked(
        self,
        *,
        req_to_token: torch.Tensor,
        req_pool_indices: torch.Tensor,
        pos2d: torch.Tensor,
        mask: torch.Tensor,
        context: str,
    ) -> torch.Tensor:
        if pos2d.ndim != 2:
            raise RuntimeError(
                f"{context} expected 2D positions, got shape={tuple(pos2d.shape)}."
            )
        if mask.shape != pos2d.shape:
            raise RuntimeError(
                f"{context} mask/position shape mismatch: {tuple(mask.shape)} vs {tuple(pos2d.shape)}."
            )

        if req_pool_indices.dtype != torch.int64:
            req_pool_indices = req_pool_indices.to(torch.int64)
        if mask.dtype != torch.bool:
            mask = mask.to(torch.bool)

        table_width = int(req_to_token.shape[1])
        if table_width <= 0:
            if bool(mask.any().item()):
                raise RuntimeError(
                    f"{context} req_to_token table is empty but gather mask is non-empty."
                )
            return torch.empty((0,), dtype=torch.int64, device=self.device)

        # Only the masked-off rectangular padding can be out of range in the normal
        # ragged-batch case. Replace those don't-care columns with a valid in-range
        # position before the gather so the kernel only sees real positions.
        safe_pos2d = pos2d.masked_fill(~mask, 0)
        return req_to_token[req_pool_indices[:, None], safe_pos2d][mask].to(torch.int64)

    def _gather_req_to_token_segments(
        self,
        *,
        req_to_token: torch.Tensor,
        req_pool_indices: torch.Tensor,
        start: torch.Tensor | None,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        lengths = lengths.to(torch.int64)
        if lengths.numel() == 0:
            return torch.empty((0,), dtype=torch.int64, device=self.device)
        max_len = int(lengths.max().item())
        if max_len <= 0:
            return torch.empty((0,), dtype=torch.int64, device=self.device)

        if req_pool_indices.dtype != torch.int64:
            req_pool_indices = req_pool_indices.to(torch.int64)
        offsets = torch.arange(
            max_len, device=self.device, dtype=torch.int64
        ).unsqueeze(0)
        if start is None:
            pos2d = offsets.expand(req_pool_indices.shape[0], -1)
        else:
            pos2d = start.to(torch.int64).unsqueeze(1) + offsets
        mask = offsets < lengths.unsqueeze(1)
        return self._gather_req_to_token_masked(
            req_to_token=req_to_token,
            req_pool_indices=req_pool_indices,
            pos2d=pos2d,
            mask=mask,
            context="DFLASH req_to_token segment gather",
        )

    def _draft_compact_page(self) -> int:
        """formhp-hostrunde2-1027: the page size the compact draft window is aligned to -- ``page_size``, or 1 when
        :func:`draft_compact_unaligned_ok` holds for the draft's attention backend and layers (decided once per backend
        object, named once in the log)."""
        ps = int(self.page_size)
        if ps <= 1:
            return ps
        d = self.__dict__  # own fields only: __getattr__ would delegate a missing one to the target worker
        backend = getattr(d.get("draft_model_runner"), "attn_backend", None)
        st = d.get("_compact_unaligned_state")
        if st is None or st[0] is not backend:
            try:
                ok, why = draft_compact_unaligned_ok(backend, d.get("draft_model"), self.draft_window_size)
            except Exception as exc:  # noqa: BLE001 -- the aligned window is always correct
                ok, why = False, f"{type(exc).__name__}: {exc}"
            self._compact_unaligned_state = (backend, ok)
            logger.info(
                "DFLASH-COMPACT-UNALIGNED %s: %s (page_size %d; on = compact draft length min(len, W), the early draft "
                "can run before the host length wait)", "on" if ok else "off", why, ps)
            st = self._compact_unaligned_state
        return 1 if st[1] else ps

    def _compute_compact_draft_seq_lens(self, seq_lens: torch.Tensor) -> torch.Tensor:
        assert self.draft_window_size is not None
        visible_lens = torch.clamp(
            seq_lens.to(dtype=torch.int32, device=self.device),
            max=int(self.draft_window_size),
        )
        page = _compact_page(self)  # formhp-hostrunde2-1027: 1 when the alignment is not needed
        if page <= 1:
            return visible_lens

        # Paged FA backends derive the page table from local token positions, so the
        # compact suffix must start on a page boundary. Keep up to page_size - 1 extra
        # tokens on the left to preserve valid local page structure.
        seq_lens_i64 = seq_lens.to(torch.int64)
        visible_lens_i64 = visible_lens.to(torch.int64)
        visible_start = seq_lens_i64 - visible_lens_i64
        aligned_start = visible_start - torch.remainder(visible_start, page)
        return (seq_lens_i64 - aligned_start).to(torch.int32)

    def _compute_compact_draft_seq_lens_host(
        self, host_seq_lens: torch.Tensor, out: torch.Tensor
    ) -> None:
        """Sync-free host upper bound for _compute_compact_draft_seq_lens (#31468).

        Deliberately NOT the exact page-align arithmetic: that mapping is a
        non-monotonic sawtooth in [window, window+page), so evaluating it on an
        over-estimated host len could UNDER-shoot the true device value.
        min(len, window+page) is its monotonic envelope (always >= the exact
        compact len); consumers only need an upper bound. With page_size == 1
        (the 27B D group) and an exact host mirror it is the exact value.
        """
        assert self.draft_window_size is not None
        bound = _compact_bound_cap(self)
        lens = host_seq_lens.to(dtype=torch.int64, device="cpu")
        out.copy_(torch.clamp(lens, max=bound).to(torch.int32))

    def _window_hole_resolve(self, backend, buf) -> bool:
        """FLLIPER_DFLASH_WINDOW_HOLE_MASK: may this draft attention backend
        take the hole correction? Decided once per backend object (a phase
        flip may install a new one) and logged once. Not armed = the buffer is
        never written, i.e. exactly the switch-off behaviour."""
        st = self._window_hole_state
        if st is not None and st[0] is backend:
            return st[1]
        ok, why = True, ""
        if buf is None:
            ok, why = False, (
                f"draft attention backend {type(backend).__name__} has no hole "
                "buffer (not the FlashInfer draft backend)"
            )
        elif getattr(backend, "uneven_dcp", False):
            ok, why = False, "draft attention backend runs the uneven-DCP path"
        else:
            from flliper.srt.layers.radix_attention import (
                AttentionType,
                RadixAttention,
            )

            wls = {
                -1 if m.sliding_window_size is None else int(m.sliding_window_size)
                for m in self.draft_model.modules()
                if isinstance(m, RadixAttention)
                and m.attn_type == AttentionType.ENCODER_ONLY
            }
            if len(wls) != 1:
                ok, why = False, (
                    f"draft layers carry {sorted(wls)} sliding windows "
                    "(needs exactly one)"
                )
            else:
                self._window_hole_wl = wls.pop()
        self._window_hole_state = (backend, ok)
        if ok:
            logger.info(
                "DFLASH window hole mask armed (FLLIPER_DFLASH_WINDOW_HOLE_MASK=1): "
                "window rows without draft KV leave the draft softmax "
                "(window_left=%s).",
                self._window_hole_wl,
            )
        else:
            logger.warning(
                "DFLASH window hole mask NOT armed: %s -- holes stay in the "
                "draft softmax (switch-off behaviour).",
                why,
            )
        return ok

    def _stage_window_hole_counts(
        self,
        holes: Optional[torch.Tensor],
        lengths: torch.Tensor,
        block_size: int,
        bs: int,
    ) -> Optional[torch.Tensor]:
        """Write this round's per-token visible hole counts into the draft
        backend's static buffer (device only, fixed shape). Returns the
        buffer, which the caller zeroes after the draft forward, or None."""
        backend = getattr(self.draft_model_runner, "attn_backend", None)
        # A hybrid wrapper keeps the FlashInfer half as full_attn_backend.
        backend = getattr(backend, "full_attn_backend", backend)
        buf = getattr(backend, "_dflash_window_hole_tok", None)
        if not self._window_hole_resolve(backend, buf):
            return None
        from flliper.srt.speculative.dflash_window_holes import (
            window_hole_counts_per_token,
        )

        counts = window_hole_counts_per_token(
            holes, lengths, int(block_size), self._window_hole_wl, int(bs)
        )
        n = int(counts.numel())
        if n > int(buf.numel()):
            raise RuntimeError(
                f"FLLIPER_DFLASH_WINDOW_HOLE_MASK: {n} draft query rows exceed "
                f"the hole-count buffer ({int(buf.numel())} rows)."
            )
        buf.zero_()
        buf[:n].copy_(counts)
        return buf

    def _compact_draft_host_lens_exact(self) -> bool:
        """May the draft plan schedule from the compact host lengths?

        Only when they ARE the device lengths: the switch is on, the draft uses
        the compact window, the page size is 1 (min(len, W) exactly -- with
        pages the host value is the page-aligned envelope), and the caller
        derived them from the published ``batch.seq_lens_cpu`` (not from the
        reservation bound ``nxt_kv_lens_cpu``). FA2 lays its split output out
        by the DEVICE length, so an upper bound would mis-address partials.
        """
        return bool(
            self._plan_sync_free
            and self.use_compact_draft_cache
            and _compact_page(self) <= 1
        )

    def _compact_draft_lens_from_mirror(
        self, host_seq_lens: torch.Tensor, out: torch.Tensor
    ) -> bool:
        """The compact draft lengths from the EXACT host mirror (the published
        ``batch.seq_lens_cpu``) into ``out``; returns whether ``out`` now holds
        the device lengths exactly (the draft plan may then schedule from it).

        Page size 1: ``min(len, window)``, exact (the old path). Page size > 1
        (formhp-dstep-1026, Form B runs 64; FLLIPER_DFLASH_PLAN_SYNC_FREE_PAGED,
        default on): the page-aligned value of ``_compute_compact_draft_seq_lens``
        by the same integer arithmetic on the host. The envelope's caveat (the
        sawtooth evaluated on an OVER-estimated length can undershoot) does not
        apply to an exact length -- the host computes the device's own number.
        Before, every paged round fell back to the device-length plan, whose
        FlashInfer ``plan()`` reads qo/kv_indptr and last_page_len back
        (``.to("cpu")`` x3, each a drain of the forward stream). Switch off:
        the envelope, not exact (byte-identical to the old path)."""
        page = _compact_page(self)
        if (
            page > 1
            and self._plan_sync_free
            and self.use_compact_draft_cache
            and envs.FLLIPER_DFLASH_PLAN_SYNC_FREE_PAGED.get()
        ):
            compact_draft_lens_exact_host(
                host_seq_lens, int(self.draft_window_size), int(page), out
            )
            return True
        self._compute_compact_draft_seq_lens_host(host_seq_lens, out=out)
        return self._compact_draft_host_lens_exact()

    def _target_dcp_verify_backend(self):
        """The target's FlashInfer backend when it takes the weighted-DCP
        verify split (directly or as a hybrid model's full-attention half),
        else None. Looked up per round: the phase flip may install a new
        backend object."""
        backend = getattr(self.target_worker.model_runner, "attn_backend", None)
        backend = getattr(backend, "full_attn_backend", backend)
        if backend is None or not hasattr(backend, "dcp_verify_prebuild"):
            return None
        if not (
            getattr(backend, "uneven_dcp", False)
            and getattr(backend, "uneven_dcp_weighted", False)
        ):
            return None
        return backend

    def _dcp_verify_prebuild(self, batch: ScheduleBatch, draft_input):
        """FLLIPER_DFLASH_PLAN_SYNC_FREE: the verify's owned-slot index, built
        now -- after the block prep, BEFORE the draft forward on this stream.

        The verify reads the committed prefix [0, seq_lens), whose slot ids
        are settled, so nothing here depends on the draft. The owned counts
        reach the host through an event recorded right after this build; the
        verify plan reads them while the GPU runs the draft. The host length
        mirror (exact when published, the reservation bound otherwise) only
        sizes the slot buffer.
        """
        backend = self._target_dcp_verify_backend()
        if backend is None:
            return None
        host = batch.seq_lens_cpu
        if host is None:
            host = getattr(draft_input, "nxt_kv_lens_cpu", None)
        if host is None:
            return None
        return backend.dcp_verify_prebuild(batch.req_pool_indices, batch.seq_lens, host)

    def _resolve_mask_token_id(
        self, *, mask_token: str, mask_token_id: Optional[int] = None
    ) -> int:
        if not isinstance(mask_token, str) or not mask_token:
            raise ValueError(
                f"DFLASH mask_token must be a non-empty string, got {mask_token!r}."
            )

        vocab_size = int(self.target_worker.model_runner.model_config.vocab_size)
        if mask_token_id is not None:
            resolved_id = int(mask_token_id)
            if resolved_id >= vocab_size:
                raise ValueError(
                    "DFLASH mask_token_id is outside the target vocab size. "
                    f"mask_token_id={resolved_id}, vocab_size={vocab_size}. "
                    f"This likely means mask_token={mask_token!r} requires vocab expansion beyond the model's embedding size. "
                    "fLLiper does not support resizing target embeddings for DFLASH yet."
                )

            tokenizer = getattr(self.target_worker, "tokenizer", None)
            if tokenizer is not None:
                token_id_from_vocab = tokenizer.get_vocab().get(mask_token, None)
                if (
                    token_id_from_vocab is not None
                    and int(token_id_from_vocab) != resolved_id
                ):
                    raise ValueError(
                        "DFLASH config mismatch: dflash_config.mask_token_id conflicts with tokenizer vocab id "
                        f"for dflash_config.mask_token. mask_token={mask_token!r}, "
                        f"mask_token_id={resolved_id}, tokenizer_vocab_id={int(token_id_from_vocab)}."
                    )
            return resolved_id

        tokenizer = getattr(self.target_worker, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError(
                "DFLASH requires tokenizer initialization when dflash_config.mask_token_id is not set "
                "(skip_tokenizer_init is not supported in this mode)."
            )

        resolved_id = None
        if getattr(tokenizer, "mask_token", None) == mask_token:
            resolved_id = getattr(tokenizer, "mask_token_id", None)

        if resolved_id is None:
            # Prefer checking the explicit vocab mapping first.
            vocab = tokenizer.get_vocab()
            resolved_id = vocab.get(mask_token, None)

        if resolved_id is None:
            # Mirror the reference DFlash HF demo by adding the mask token to the tokenizer.
            # This is safe only when the resulting id stays within the target model vocab size.
            added = tokenizer.add_special_tokens({"mask_token": mask_token})
            resolved_id = getattr(tokenizer, "mask_token_id", None)
            if resolved_id is None:
                resolved_id = tokenizer.convert_tokens_to_ids(mask_token)

            if added and self.tp_rank == 0:
                logger.info(
                    "Added DFLASH mask token to tokenizer. token=%s, mask_token_id=%s, tokenizer_len=%s, model_vocab_size=%s",
                    mask_token,
                    resolved_id,
                    len(tokenizer),
                    vocab_size,
                )

        if resolved_id is None or int(resolved_id) < 0:
            raise ValueError(
                "DFLASH requires resolving a mask token id, but it could not be resolved. "
                f"mask_token={mask_token!r}."
            )

        if resolved_id >= vocab_size:
            raise ValueError(
                "DFLASH mask_token_id is outside the target vocab size. "
                f"mask_token_id={resolved_id}, vocab_size={vocab_size}. "
                f"This likely means mask_token={mask_token!r} requires vocab expansion beyond the model's embedding size. "
                "fLLiper does not support resizing target embeddings for DFLASH yet."
            )

        return int(resolved_id)

    def _propose_selector_block(
        self,
        *,
        draft_logits_output,
        bs: int,
        lm_head,
        anchor_token_ids: torch.Tensor,
        sampling_info,
    ) -> torch.Tensor:
        """The eager fallback for batches the draft graph cannot take."""
        draft_model = self.draft_model
        if draft_model.lm_head is None:
            draft_model.lm_head = lm_head

        draft_hidden = draft_logits_output.hidden_states
        if draft_hidden is None:
            raise RuntimeError("DFLASH selector draft returned no hidden states.")
        draft_hidden = draft_hidden.view(bs, int(self.block_size), -1)
        pred_hidden = draft_hidden[:, 1:, :]  # [bs, block_size-1, H]
        num_pred = pred_hidden.shape[1]

        candidate_ids, scores = _selector_lattice(
            draft_model, pred_hidden, anchor_token_ids
        )
        # instrument (df2l8-10): rank 0's candidates differ from ranks 1/2
        # (shifted by one slot) with the selector eager AND folded, DCP on and
        # off.  Name the first stage that differs: draft hidden rows, the
        # codebooks, the candidate ids, the lattice scores.
        _n = getattr(self, "_1485c_n", 0)
        if _n < 4:
            self._1485c_n = _n + 1
            try:
                sel = draft_model.candidate_selector
                logger.warning(
                    "#1485c SELECTOR-TRACE rank=%d bs=%d hidden=%s rows_sum=%s anchor=%s cand[0,:3,:4]=%s "
                    "scores_sum=%.3f codebooks(pred,succ,proj)=(%.4f,%.4f,%.4f) lm_head_shard=%s",
                    int(self.tp_rank), bs, tuple(draft_hidden.shape),
                    [round(float(x), 3) for x in draft_hidden[0].float().sum(-1).tolist()],
                    anchor_token_ids.flatten()[:4].tolist(), candidate_ids[0, :3, :4].tolist(),
                    float(scores.float().sum().item()),
                    float(sel.predecessor_codebook.weight.float().sum().item()), float(sel.successor_codebook.weight.float().sum().item()),
                    float(sel.hidden_projection.weight.float().sum().item()),
                    (int(lm_head.shard_indices.org_vocab_start_index), int(lm_head.shard_indices.num_org_elements)) if hasattr(lm_head, "shard_indices") else None,
                )
            except Exception as _e:  # noqa: BLE001
                logger.warning("#1485c SELECTOR-TRACE rank=%d n/a (%s: %s)", int(self.tp_rank), type(_e).__name__, _e)
        device = pred_hidden.device
        # Clamped like DSpark so greedy rows don't divide by zero.
        temperatures = (
            torch.ones(bs, dtype=torch.float32, device=device)
            if sampling_info is None
            else sampling_info.temperatures.view(-1).float().clamp_min(1e-5)
        )
        tokens, q_rows = self.selector.sample_path(
            candidate_ids=candidate_ids,
            scores=scores,
            uniforms=_round_rand((bs, num_pred), device),  # formhp-cxxloop-1029: FORMHP-ROUND-RNG when on
            temperatures=temperatures,
            greedy_mask=resolve_greedy_mask(
                bs=bs, sampling_info=sampling_info, device=device
            ),
        )
        if not _is_all_greedy(sampling_info):
            self._selector_sample = (candidate_ids, q_rows)
        return tokens.view(bs, num_pred)

    def _gather_verify_logits(self, vlp, logits: torch.Tensor, lm_head) -> torch.Tensor:
        """This card's shard of the verify logits -> the logits over the whole vocabulary, a new tensor (``finish_local_verify_logits``)."""
        self._verify_logits_anew = True
        return vlp.finish_local_verify_logits(logits, lm_head)

    def _logits_in_place(self, logits: torch.Tensor, bs: int) -> torch.Tensor:
        """The accept's graphs hold every large tensor they read, and its address is in their key (``_selacc_graph_run``). Logits that are new in every
        round were held as soon as a graph was captured over them; the next ones then lay elsewhere: another key, another graph, another 8 MiB held
        (8 rows x 248 320 tokens), for as many keys as there may be. So the accept reads them from one place that is there for every seat."""
        n, per = logits.numel(), logits.numel() // int(bs)
        buffer = self.__dict__.get("_verify_logits_buf")
        if buffer is None or buffer.numel() < n or buffer.dtype != logits.dtype or buffer.device != logits.device:
            seats = self._stable_buffer_cap(bs)
            self._note_round_buffer_realloc("verify logits", 0 if buffer is None else buffer.numel() // per, seats, ("_verify_logits_buf",))
            buffer = self._verify_logits_buf = torch.empty((seats * per,), dtype=logits.dtype, device=logits.device)
        return buffer[:n].view(logits.shape).copy_(logits)

    def _selector_sampling_accept(
        self,
        *,
        candidates: torch.Tensor,
        next_token_logits: torch.Tensor,
        candidate_ids: torch.Tensor,
        q_rows: torch.Tensor,
        sampling_info,
        draft_input,
        verify_lens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Scatter the selector's sparse q into a dense one for DSpark's kernel. ``verify_lens`` (formhp-adaptk-1028,
        FORMHP-ADAPTIVE-K): int32 [bs] verify width per seat -- the chain ends at slot w-1 inside the sampling kernel."""
        bs, block = candidates.shape
        gamma = block - 1
        vocab = int(next_token_logits.shape[-1])
        if self.__dict__.get("_verify_logits_anew"):
            next_token_logits = self._logits_in_place(next_token_logits, bs)
        _sampler_parity_ensure(candidates.device)  # formhp-samplerparity-1029: once per process, eager, before the first capture
        from flliper.srt.speculative import formhp_selector_accept as _sa

        _sa.ensure_selftest(candidates.device, vocab)  # qwen-uebertrag-1223 (q8): likewise
        # A fresh dense q would zero the whole vocabulary to carry top_k per row.
        buffer = self._draft_probs_buf
        if buffer is None or buffer.shape[0] < bs or buffer.shape[1:] != (gamma, vocab):
            cap = max(self._stable_buffer_cap(bs), bs if buffer is None else max(bs, buffer.shape[0] * 2))   # formhp-stablebuf-1101
            self._note_round_buffer_realloc("selector dense q", 0 if buffer is None else int(buffer.shape[0]), int(cap), ("_draft_probs_buf",))
            buffer = torch.zeros(
                (cap, gamma, vocab), dtype=torch.float32, device=candidates.device
            )
            self._draft_probs_buf = buffer
        draft_probs = buffer[:bs]
        guard = envs.FLLIPER_DFLASH_Q_GUARD.get()
        stats = None
        if guard:
            # 27b-specverify-1023: a q row that is no valid proposal for the
            # drafted token (non-finite, off-sum, token not among the ids,
            # duplicates) verifies target-only -- exact for any proposal.
            stats = self._q_guard_stats
            if stats is None or stats.device != candidates.device:
                stats = self._q_guard_stats = torch.zeros(
                    len(SELECTOR_Q_GUARD_STATS),
                    dtype=torch.int64,
                    device=candidates.device,
                )

        def _body(cands, cand_ids, q, si, di, vl=None):
            # formhp-selaccgraph-1028: the eager path and the graph (FORMHP-SEGGRAPH) run this same body.
            if _sa.takes(next_token_logits, cand_ids, q, si, di):
                # qwen-uebertrag-1223 (q8): a top-k of at most 64 in every request -- the accept on the kept tokens alone, no [rows, vocabulary] matrix (``draft_probs`` stays zero)
                return _sa.run(candidates=cands, logits=next_token_logits, candidate_ids=cand_ids, q_rows=q, sampling_info=si, draft_input=di, verify_lens=vl, stats=stats)
            draft_tokens = cands[:, 1:]
            try:
                if guard:
                    selector_q_guard_scatter(
                        draft_probs=draft_probs,
                        candidate_ids=cand_ids,
                        q_rows=q,
                        draft_tokens=draft_tokens,
                        stats=stats,
                    )
                else:
                    draft_probs.scatter_(-1, cand_ids, q.float())
                accept_len, bonus, _ = accept_sampling(
                    candidates=cands,
                    target_logits=next_token_logits,
                    draft_probs=draft_probs,
                    sampling_info=si,
                    draft_input=di,
                    gamma=gamma,
                    verify_num_draft_tokens=block,
                    cutoff_verify_lens=None,
                    verify_lens=vl,
                )
            finally:
                # Here, not before the next write: candidate_ids may be a view of a
                # buffer the next draft step overwrites. In finally because the next
                # call scatters different ids and reads q across the whole vocabulary.
                draft_probs.scatter_(-1, cand_ids, 0.0)
                if guard:
                    # the fallback's point mass sits at x, which need not be a candidate
                    draft_probs.scatter_(-1, draft_tokens.to(torch.int64).unsqueeze(-1), 0.0)
            return accept_len.to(torch.int32), bonus.to(torch.int64)

        out = self._selacc_graph_run(
            _body, bs, block, vocab, guard, candidates, candidate_ids, q_rows, next_token_logits, draft_probs,
            stats, sampling_info, draft_input, verify_lens,
        )
        if out is None:
            out = _body(candidates, candidate_ids, q_rows, sampling_info, draft_input, verify_lens)
        accept_len, bonus = out
        if guard:
            self._q_guard_report()
        return accept_len, bonus

    def _selacc_graph_run(
        self, body, bs, block, vocab, guard, candidates, candidate_ids, q_rows, next_token_logits, draft_probs, stats,
        sampling_info, draft_input, verify_lens=None,
    ):
        """formhp-selaccgraph-1028 (FORMHP-SEGGRAPH name=selacc): the selector accept as one graph replay per key; None =
        run the eager body. Everything the body touches is staged (small per-batch rows) or pinned (in the key + held)."""
        seg = self.__dict__.get("_selacc_seg")
        if seg is None:
            from flliper.srt.speculative import formhp_segment_graph as _sgm

            seg = self._selacc_seg = _sgm.SegmentGraph(
                "selacc", switch_env="FLLIPER_FORMHP_SELACC_GRAPH", rank=int(getattr(self, "tp_rank", 0) or 0), max_keys=_selacc_max_keys()
            )
        if not seg.on:
            return None
        from flliper.srt.speculative import formhp_segment_graph as _sgm
        from flliper.srt.speculative.dflash_utils import _get_or_create_chain_verify_buffers

        try:
            need_k = bool(getattr(sampling_info, "need_top_k_sampling", False))
            need_p = bool(getattr(sampling_info, "need_top_p_sampling", False))
            need_m = bool(getattr(sampling_info, "need_min_p_sampling", False))  # formhp-samplerparity-1029
            temps = sampling_info.temperatures
            top_ks = getattr(sampling_info, "top_ks", None) if need_k or need_p else None
            top_ps = getattr(sampling_info, "top_ps", None) if need_k or need_p else None
            min_ps = getattr(sampling_info, "min_ps", None) if need_m else None
            max_top_k = getattr(draft_input, "max_top_k", None)
            uni_k = getattr(draft_input, "uniform_top_k_value", None)
            # the module-level chain-verify buffers the accept writes (re-allocated when bs outgrows them): pinned
            chain = _get_or_create_chain_verify_buffers(bs=bs, draft_token_num=block, device=candidates.device,
                                                        stable_cap=self._stable_buffer_cap(bs))
        except Exception:  # noqa: BLE001 - a sampling state this does not know: eager
            return None
        # formhp-adaptk-1028: the verify widths are a staged input (one more graph key: with / without widths)
        from flliper.srt.speculative import formhp_sampler_parity as _sp

        # §15 (sampling as data, design (b)): the sampling flags / top-k shape are a VARIANT of one family per (bs, block, vocab, guard,
        # widths) -- every variant replays on the same staged inputs (all four sampling rows always staged) and writes the same outputs,
        # so the C++ tail's recorded launch is switched per batch instead of one tail key per flag combination
        variant = None
        all_rows = all(isinstance(getattr(sampling_info, a, None), torch.Tensor) for a in ("temperatures", "top_ks", "top_ps", "min_ps"))
        if all_rows and _selacc_family_on():
            key_extra = (bs, block, vocab, bool(guard), verify_lens is not None)
            variant = selacc_variant(sampling_info, draft_input)
            staged = [candidates, candidate_ids, q_rows, temps, sampling_info.top_ks, sampling_info.top_ps, verify_lens,
                      sampling_info.min_ps]
        else:
            key_extra = (bs, block, vocab, bool(guard), need_k, need_p, max_top_k, uni_k, verify_lens is not None,
                         need_m, _sp.switch_on(), _sp.filter_mode(need_m))
            staged = [candidates, candidate_ids, q_rows, temps, top_ks, top_ps, verify_lens, min_ps]

        def _mk_graph_body(nk, np_, nm, mk, uk):
            def graph_body(c, ci, q, t, tk, tp, vl, mp):
                si = _sgm.SamplingProxy(temperatures=t, top_ks=tk, top_ps=tp, need_top_k_sampling=nk,
                                        need_top_p_sampling=np_, min_ps=mp, need_min_p_sampling=nm)
                di = _sgm.DraftProxy(max_top_k=mk, uniform_top_k_value=uk)
                return body(c, ci, q, si, di, vl)
            return graph_body

        graph_body = _mk_graph_body(need_k, need_p, need_m, max_top_k, uni_k)

        # formhp-cxxloop-1029 (FORMHP-ROUND-RNG): the accept's uniforms come from the counter word -- pinned (in the key) and
        # mutable (the self-test puts it back between the eager run and the replay, so both draw the same numbers)
        from flliper.srt.speculative import formhp_round_rng as _rrng

        _rng = _rrng.for_device(candidates.device)
        _word = [_rng.counter] if _rng is not None else []
        if variant is not None and _selacc_sweep_active():
            # CX1B3 (formhp-cxxwarm-direkt-b3-1113): while the boot's recording runs, the family's other variants are captured HERE, in one step, on this round's own staged
            # inputs (SegmentGraph.sweep) -- not one decode phase per variant. One list read per round when no recording runs.
            try:
                _pin = [next_token_logits, draft_probs, stats, *chain, *_word]
                if not seg.sweep_done(key_extra, staged, _pin):
                    _sweep_scoped(seg, dict(key_extra=key_extra, staged=staged, pinned=_pin, mutable=([stats] if stats is not None else []) + _word, zero_check=draft_probs,
                                            variants=[(v, _mk_graph_body(*v[:5])) for v in selacc_sweep_variants() if v != variant]))
            except Exception as exc:  # noqa: BLE001 -- a recording aid: the round runs as before, the phases / first real rounds capture what the sweep did not
                logger.warning("FORMHP-SEGGRAPH name=selacc SWEEP failed: %r", exc)
        return seg.run(
            key_extra=key_extra,
            staged=staged,
            pinned=[next_token_logits, draft_probs, stats, *chain, *_word],
            mutable=([stats] if stats is not None else []) + _word,
            zero_check=draft_probs,
            body=graph_body,
            eager=lambda: body(candidates, candidate_ids, q_rows, sampling_info, draft_input, verify_lens),
            variant=variant,
        )

    def _q_guard_report(self) -> None:
        """DFLASH-Q-INVALID (27b-specverify-1023): every 256 guarded sampling rounds
        one host read of the device counters; a line on TP0 when a slot fell back
        since the last line (plus the first read, so an armed guard is visible)."""
        if _cxx_recording_now():
            return  # formhp-cxxloop-1029: its every-256th host read would sit inside the engine's capture (an instrument only)
        self._q_guard_rounds += 1
        # formhp-syncqguard-1102 (py-spy on 230t TP0: 2 of the 8 post-verify samples sat in this ``.tolist()``): the every-256th host read of the device
        # counters waited for the stream, i.e. for the whole current verify. An instrument -- read it LAGGED: the 256th round queues a non-blocking copy into a
        # pinned buffer behind the work issued so far and records an event; a later round reads it once the event is done. Same values, same line, a few rounds
        # later. ``FLLIPER_FORMHP_QGUARD_ASYNC=0``: the old blocking read.
        if os.environ.get("FLLIPER_FORMHP_QGUARD_ASYNC", "1").strip().lower() not in ("0", "false", "off", "no") and self._q_guard_stats is not None \
                and self._q_guard_stats.is_cuda:
            pend = self.__dict__.get("_q_guard_pend")
            if pend is not None:
                pin, ev = pend
                if not ev.query():
                    return
                self._q_guard_pend = None
                vals = [int(v) for v in pin.tolist()]
            elif self._q_guard_rounds % 256 != 0:
                return
            else:
                pin = _gated_pin(torch.empty, self._q_guard_stats.shape, dtype=self._q_guard_stats.dtype, what="dflash_worker_v2._q_guard_report")
                pin.copy_(self._q_guard_stats, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record()
                self._q_guard_pend = (pin, ev)
                return
        else:
            if self._q_guard_rounds % 256 != 0 or self._q_guard_stats is None:
                return
            vals = [int(v) for v in self._q_guard_stats.tolist()]
        last = self._q_guard_last
        self._q_guard_last = vals
        if self.tp_rank != 0:
            return
        if last is not None and vals[1] == last[1]:
            return
        logger.warning(
            "DFLASH-Q-INVALID rounds=%d %s (a fallback slot verifies target-only; "
            "a non-zero count means the draft handed the verify a q row that is "
            "no proposal distribution -- FLLIPER_DFLASH_Q_GUARD=1)",
            self._q_guard_rounds,
            " ".join(f"{k}={v}" for k, v in zip(SELECTOR_Q_GUARD_STATS, vals)),
        )

    def _greedy_sample_from_quantized_head(
        self,
        *,
        hidden_states: torch.Tensor,
        lm_head,
        chunk_size: int,
    ) -> torch.Tensor:
        """Greedy argmax over a target LM head that has no dense ``weight``.

        A GGUF head stores packed ``qweight`` plus a type tag, so the dense path's
        ``weight[:num_org]`` slicing has nothing to slice. Logits come from the
        layer's own kernel instead -- the same call ``LogitsProcessor._get_logits``
        makes for GGUF models. Padding rows are excluded so argmax cannot return
        an id outside the real vocabulary.
        """
        tp_size = int(get_tp_group().world_size)
        if tp_size != 1:
            raise RuntimeError(
                "DFLASH with a quantized target lm_head is only supported at "
                f"tp=1, got tp_size={tp_size}."
            )

        num_tokens = int(hidden_states.shape[0])
        out_tokens = torch.empty(
            (num_tokens,), dtype=torch.long, device=hidden_states.device
        )
        num_org = int(getattr(lm_head, "org_vocab_size", 0)) or None

        for start in range(0, num_tokens, int(chunk_size)):
            end = min(num_tokens, start + int(chunk_size))
            logits = lm_head.quant_method.apply(lm_head, hidden_states[start:end], None)
            if num_org is not None and logits.shape[-1] > num_org:
                logits = logits[:, :num_org]
            out_tokens[start:end] = torch.argmax(logits, dim=-1).to(torch.long)
        return out_tokens

    def _greedy_sample_from_vocab_parallel_head(
        self,
        *,
        hidden_states: torch.Tensor,
        lm_head,
        chunk_size: int = 256,
    ) -> torch.Tensor:
        """Greedy argmax over the target LM head in a TP-safe way.

        We cannot materialize full logits for large vocabularies efficiently, and with
        TP>1 each rank only owns a shard of the LM head weight. This computes the
        per-rank max, gathers candidates across TP ranks, and selects the global max.
        """

        if hidden_states.numel() == 0:
            return torch.empty((0,), dtype=torch.long, device=hidden_states.device)

        # Head dispatch: dense `.weight` -> the matmul path, unchanged;
        # quantized-resident (GGUF) head -> the head's own quant kernel, i.e.
        # the same one the target verify uses. See _resolve_lm_head_compute.
        # The per-rank argmax + cross-rank greedy reduction below is orthogonal
        # to that choice and is shared by both branches.
        # weight: [local_vocab_padded, hidden]
        weight, quant_method = _resolve_lm_head_compute(
            lm_head, "DFLASH greedy draft sampling"
        )
        _dense_head = weight is not None
        if _dense_head:
            weight_dtype = weight.dtype
        else:
            # Compute dtype of the packed head (= the model dtype); the cast
            # below is then a no-op and the kernel input matches verify's.
            weight_dtype = (
                getattr(quant_method, "params_dtype", None) or hidden_states.dtype
            )
        num_tokens = int(hidden_states.shape[0])
        out_tokens = torch.empty(
            (num_tokens,), dtype=torch.long, device=hidden_states.device
        )

        def _cast_hs(x: torch.Tensor) -> torch.Tensor:
            return x if x.dtype == weight_dtype else x.to(weight_dtype)

        if not hasattr(lm_head, "shard_indices"):
            for start in range(0, num_tokens, int(chunk_size)):
                end = min(num_tokens, start + int(chunk_size))
                hs = _cast_hs(hidden_states[start:end])
                if _dense_head:
                    logits = torch.matmul(hs, weight.T)
                else:
                    logits = quant_method.apply(lm_head, hs)
                out_tokens[start:end] = torch.argmax(logits, dim=-1).to(torch.long)
            return out_tokens

        shard = lm_head.shard_indices
        tp_group = get_tp_group()
        tp_size = int(tp_group.world_size)
        if getattr(lm_head, "tp_size", None) == 1:
            # Host-only vocabulary under a wider TP group (Form B): this head IS the whole vocab, the group's other ranks
            # hold none and never join a reduction. Take the local fast path below; the shard layout (num_org, offsets 0)
            # still excludes the padded rows.
            tp_size = 1

        # Valid ranges in the local shard (excluding padding):
        #   base vocab:  [0, num_org)
        #   added vocab: [num_org_padded, num_org_padded + num_added)
        num_org = int(shard.num_org_elements)
        num_org_padded = int(shard.num_org_elements_padded)
        num_added = int(shard.num_added_elements)
        org_vocab_start = int(shard.org_vocab_start_index)
        added_vocab_start = int(shard.added_vocab_start_index)

        def _shard_base_added_logits(hs: torch.Tensor):
            """Per-chunk (base_logits, added_logits) over this rank's shard.

            Dense head: two sliced matmuls (weight rows -> base / added), byte
            identical to the original path. Quantized (GGUF) head: ONE packed
            kernel apply produces the full local-shard logits
            ``[chunk, local_vocab_padded]``; the base/added split becomes a
            COLUMN slice of that, because a packed ``qweight`` cannot be
            row-sliced (its rows are quant blocks along the HIDDEN dim). The
            column layout is the same as the dense weight's row layout: the
            GGUF vocab loader materializes exactly
            ``num_embeddings_per_partition`` rows and zero-fills the padding
            ones (``vocab_parallel_embedding.py`` weight_loader), and zero
            bytes dequantize to exact 0.0 — so excluding padding via the
            ``:num_org`` / ``num_org_padded:`` bounds matches the dense path's
            row-slice exclusion. Argmax indices therefore line up with the same
            global-token conversion below.
            """
            if _dense_head:
                base = torch.matmul(hs, weight[:num_org].T) if num_org > 0 else None
                added = None
                if num_added > 0:
                    added = torch.matmul(
                        hs, weight[num_org_padded : num_org_padded + num_added].T
                    )
                return base, added
            if num_org == 0 and num_added == 0:
                return None, None
            local = quant_method.apply(lm_head, hs)  # [chunk, local_vocab_padded]
            need = num_org_padded + num_added if num_added > 0 else num_org
            if int(local.shape[1]) < need:
                # Fail loudly instead of silently sampling the wrong columns.
                raise RuntimeError(
                    "DFLASH greedy draft sampling: quantized lm_head produced "
                    f"{int(local.shape[1])} local vocab columns but the shard "
                    f"layout needs {need} (num_org={num_org}, "
                    f"num_org_padded={num_org_padded}, num_added={num_added})."
                )
            base = local[:, :num_org] if num_org > 0 else None
            added = (
                local[:, num_org_padded : num_org_padded + num_added]
                if num_added > 0
                else None
            )
            return base, added

        def _ensure_local_reduce_buffers(
            chunk_len: int,
            value_dtype: torch.dtype,
            device: torch.device,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if (
                self._draft_greedy_local_cap < chunk_len
                or self._draft_greedy_local_max_buf is None
                or self._draft_greedy_local_arg_buf is None
                or self._draft_greedy_local_max_buf.dtype != value_dtype
                or self._draft_greedy_local_max_buf.device != device
                or self._draft_greedy_local_arg_buf.device != device
            ):
                cap = max(int(chunk_size), chunk_len)
                # formhp-cxxwriteguard-v2-1102: reported growth, old buffers parked until launched replays finished
                from flliper.srt.speculative import formhp_round_record as _rr

                with _rr.regrow("dflash.greedy_local_reduce", lambda: (
                        self.__dict__.get("_draft_greedy_local_max_buf"), self.__dict__.get("_draft_greedy_local_arg_buf"))):
                    self._draft_greedy_local_max_buf = torch.empty(
                        (cap,), dtype=value_dtype, device=device
                    )
                    self._draft_greedy_local_arg_buf = torch.empty(
                        (cap,), dtype=torch.int64, device=device
                    )
                self._draft_greedy_local_cap = cap
            return (
                self._draft_greedy_local_max_buf[:chunk_len],
                self._draft_greedy_local_arg_buf[:chunk_len],
            )

        # Fast path (common): single-rank greedy sampling over the base vocab shard.
        # Avoids extra max/id bookkeeping that is only needed for TP sync or added vocab.
        #
        # DFLASH draft sampling only materializes a small fixed block of hidden states
        # each step. On tp=1, splitting those states into many 256-token chunks adds
        # extra matmul/argmax launches without reducing peak memory meaningfully.
        if tp_size == 1 and num_added == 0:
            fast_chunk_size = max(int(chunk_size), 1024)
            for start in range(0, num_tokens, fast_chunk_size):
                end = min(num_tokens, start + fast_chunk_size)
                hs = _cast_hs(hidden_states[start:end])
                if num_org > 0:
                    base_logits, _ = _shard_base_added_logits(hs)
                    local_max, local_arg = _ensure_local_reduce_buffers(
                        end - start, base_logits.dtype, hs.device
                    )
                    torch.max(base_logits, dim=-1, out=(local_max, local_arg))
                    out_tokens[start:end].copy_(local_arg)
                    out_tokens[start:end].add_(org_vocab_start)
                else:
                    out_tokens[start:end] = 0
            return out_tokens

        for start in range(0, num_tokens, int(chunk_size)):
            end = min(num_tokens, start + int(chunk_size))
            hs = _cast_hs(hidden_states[start:end])
            chunk_len = int(hs.shape[0])

            # Base + added shard logits (dense matmul or quantized apply).
            base_logits, added_logits = _shard_base_added_logits(hs)

            # Base vocab logits.
            if num_org > 0:
                local_max, local_arg = _ensure_local_reduce_buffers(
                    chunk_len, base_logits.dtype, hs.device
                )
                torch.max(base_logits, dim=-1, out=(local_max, local_arg))
            else:
                local_max = torch.full(
                    (chunk_len,),
                    torch.finfo(weight_dtype).min,
                    dtype=weight_dtype,
                    device=hs.device,
                )
                local_arg = torch.zeros(
                    (chunk_len,), dtype=torch.int64, device=hs.device
                )

            # Added vocab logits (e.g., LoRA-added embeddings), if present.
            if num_added > 0:
                added_max, added_arg = torch.max(added_logits, dim=-1)
                use_added = added_max > local_max
                local_max = torch.where(use_added, added_max, local_max)
                # For base/added conversion below, keep local_arg expressed in the full local
                # weight index space (base + padding + added), matching `lm_head.weight`.
                local_arg = torch.where(
                    use_added, added_arg.to(local_arg.dtype) + num_org_padded, local_arg
                )

            # Convert local argmax indices to global token ids.
            if num_added == 0:
                local_arg.add_(org_vocab_start)
                global_ids = local_arg
            else:
                global_ids = torch.empty(
                    (chunk_len,), dtype=torch.int64, device=hs.device
                )
                is_base = local_arg < num_org
                global_ids[is_base] = org_vocab_start + local_arg[is_base]
                global_ids[~is_base] = added_vocab_start + (
                    local_arg[~is_base] - num_org_padded
                )

            if tp_size == 1:
                out_tokens[start:end] = global_ids.to(torch.long)
                continue

            # Gather per-rank maxima and associated global ids, then select the global max.
            needed = tp_size * chunk_len
            chunk_cap = int(chunk_size)
            if (
                self._draft_greedy_gather_cap < needed
                or self._draft_greedy_gathered_max_buf is None
                or self._draft_greedy_gathered_ids_buf is None
                or self._draft_greedy_gathered_max_buf.dtype != local_max.dtype
                or self._draft_greedy_gathered_max_buf.device != hs.device
            ):
                # Allocate enough space for the max chunk size to avoid reallocations.
                cap = tp_size * chunk_cap
                self._draft_greedy_gathered_max_buf = torch.empty(
                    (cap,), dtype=local_max.dtype, device=hs.device
                )
                self._draft_greedy_gathered_ids_buf = torch.empty(
                    (cap,), dtype=global_ids.dtype, device=hs.device
                )
                self._draft_greedy_gather_cap = cap

            if (
                self._draft_greedy_index_cap < chunk_len
                or self._draft_greedy_best_rank_buf is None
                or self._draft_greedy_rank_index_buf is None
                or self._draft_greedy_selected_ids_buf is None
                or self._draft_greedy_best_rank_buf.device != hs.device
                or self._draft_greedy_selected_ids_buf.device != hs.device
            ):
                self._draft_greedy_best_rank_buf = torch.empty(
                    (chunk_cap,), dtype=torch.int64, device=hs.device
                )
                self._draft_greedy_rank_index_buf = torch.empty(
                    (1, chunk_cap), dtype=torch.int64, device=hs.device
                )
                self._draft_greedy_selected_ids_buf = torch.empty(
                    (1, chunk_cap), dtype=torch.int64, device=hs.device
                )
                self._draft_greedy_index_cap = chunk_cap

            gathered_max = self._draft_greedy_gathered_max_buf[:needed]
            gathered_ids = self._draft_greedy_gathered_ids_buf[:needed]

            tp_group.all_gather_into_tensor(gathered_max, local_max.contiguous())
            tp_group.all_gather_into_tensor(gathered_ids, global_ids.contiguous())
            gathered_max = gathered_max.view(tp_size, chunk_len)
            gathered_ids = gathered_ids.view(tp_size, chunk_len)

            best_rank = self._draft_greedy_best_rank_buf[:chunk_len]
            torch.argmax(gathered_max, dim=0, out=best_rank)

            rank_index = self._draft_greedy_rank_index_buf[:, :chunk_len]
            rank_index[0].copy_(best_rank)
            selected_ids = self._draft_greedy_selected_ids_buf[:, :chunk_len]
            torch.gather(gathered_ids, 0, rank_index, out=selected_ids)
            out_tokens[start:end].copy_(selected_ids.view(-1))

        return out_tokens

    def _solo_pool_prepare_decode(
        self, batch, prefix_lens, verify_out_cache_loc, bs: int
    ) -> torch.Tensor:
        """Task D per-round prep on the solo host (small pool active):

        1. GUARD (readable error, never a silent OOB): the drafter policy /
           ctx gate must have evicted DFLASH before any request reaches the
           ctx cap; a violation here is a routing bug.
        2. Gather the requests' committed prefix cache locations from the
           TARGET (global) req_to_token table, translate them to draft
           slots (unmapped -> zero-KV hole slot, counted) and materialize
           them into the draft's private req_to_token rows.
        3. Translate the verify block's cache locations (allocating draft
           slots) for rows [prefix, prefix+block) and return them as the
           draft forward's out_cache_loc.
        """
        from flliper.srt.speculative.dflash_solo_pool import SOLO_POOL_CAP_ENV

        mapper = self._solo_pool_mapper
        # formhp-drafter-1029: a DECODE round -- its rows are the live windows for the reclaim (begin_decode_round)
        getattr(mapper, "begin_decode_round", mapper.begin_round)()
        if bs > 0:
            if batch.seq_lens_cpu is not None:
                max_ctx = int(batch.seq_lens_cpu.max().item())
            else:
                max_ctx = int(prefix_lens.max().item())
            # Overlap decision lag: the policy/gate decides at round
            # boundaries on seq_lens that trail the in-flight round by up
            # to one verify block, so a request legitimately crosses the
            # cap DURING its last DFLASH round and one more round may run
            # before the switch lands (measured 2026-07-22: ctx 4097 at
            # cap 4096 on the transition prompt). The pool sizing factor
            # already budgets (cap + block) per request; only a crossing
            # BEYOND the lag window is a genuine routing bug.
            if max_ctx >= mapper.ctx_cap + 2 * int(self.block_size):
                raise RuntimeError(
                    "DFLASH small solo pool: a request with context "
                    f"{max_ctx} reached the DFLASH decode path, beyond the "
                    f"ctx cap {mapper.ctx_cap} plus the one-round overlap "
                    f"decision lag (2 x block {int(self.block_size)}). The "
                    "drafter policy / ctx gate must evict the DFLASH rung "
                    "at the cap; this is a routing bug (or the cap is "
                    f"misconfigured -- {SOLO_POOL_CAP_ENV})."
                )
        prefix_loc_global = self._gather_req_to_token_segments(
            req_to_token=self.model_runner.req_to_token_pool.req_to_token,
            req_pool_indices=batch.req_pool_indices,
            start=None,
            lengths=prefix_lens,
        )
        prefix_loc_draft = mapper.translate_read(prefix_loc_global)
        draft_table = self.draft_model_runner.req_to_token_pool.req_to_token
        zeros = torch.zeros_like(prefix_lens)
        assign_req_to_token_pool_func(
            batch.req_pool_indices,
            draft_table,
            zeros,
            prefix_lens,
            prefix_loc_draft,
            bs,
        )
        block_loc_draft = mapper.translate_write(verify_out_cache_loc)
        assign_req_to_token_pool_func(
            batch.req_pool_indices,
            draft_table,
            prefix_lens,
            prefix_lens + int(self.block_size),
            block_loc_draft,
            bs,
        )
        return block_loc_draft

    def _rt_commit_accept(self, candidates, accept_len, bonus, prefix_lens, batch, seq_lens_pre_verify):
        """formhp-pkgb-1027: ``_commit_accept`` + ``new_seq_lens`` (+ the GDN commit's step math when this worker commits
        Mamba state) as ONE launch. Returns ``(out_tokens, commit_lens, new_seq_lens, mamba_pre)`` -- ``new_seq_lens`` and
        ``mamba_pre`` None when the eager ``_commit_accept`` ran (the round derives them later, as before)."""
        if _rt is not None:
            mamba = bool(self._need_mamba_verify_commit and seq_lens_pre_verify is not None)
            interval = _rt_mamba_interval(batch) if mamba else 0
            got = _rt.commit_tail(
                candidates,
                accept_len,
                bonus,
                prefix_lens,
                mamba=mamba,
                seq_pre=seq_lens_pre_verify if interval else None,
                interval=interval,
            )
            if got is not None:
                out_tokens, commit_lens, new_seq_lens, last_correct, steps = got
                return out_tokens, commit_lens, new_seq_lens, ((last_correct, steps) if mamba else None)
        out_tokens, commit_lens = _commit_accept(candidates, accept_len, bonus)
        return out_tokens, commit_lens, None, None

    def _append_target_hidden_to_draft_kv_by_loc(
        self,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        positions: torch.Tensor,
        cache_loc_2d: Optional[torch.Tensor] = None,
        commit_lens: Optional[torch.Tensor] = None,
    ) -> None:
        """Materialize target context features into the draft KV cache at explicit slots.

        For the spec-v2 overlap path, callers can pass dense `[bs, block_size]`
        `cache_loc_2d` plus `commit_lens`; the prefix-valid writer then commits
        only the live prefix rows without constructing masked/packed index tensors.
        """
        if target_hidden is None:
            raise RuntimeError("DFLASH missing target hidden context features.")
        if target_hidden.numel() == 0:
            return
        if target_hidden.ndim != 2:
            raise ValueError(
                "DFLASH target_hidden must be 2D, "
                f"got shape={tuple(target_hidden.shape)}."
            )

        if cache_loc.ndim != 1:
            raise ValueError(
                f"DFLASH cache_loc must be 1D, got shape={tuple(cache_loc.shape)}."
            )
        if positions.ndim != 1:
            raise ValueError(
                f"DFLASH positions must be 1D, got shape={tuple(positions.shape)}."
            )
        num_tokens = int(target_hidden.shape[0])
        if int(cache_loc.numel()) != num_tokens:
            raise ValueError(
                "DFLASH cache_loc length mismatch: "
                f"cache_loc={int(cache_loc.numel())}, target_hidden={num_tokens}."
            )
        if int(positions.numel()) != num_tokens:
            raise ValueError(
                "DFLASH positions length mismatch: "
                f"positions={int(positions.numel())}, target_hidden={num_tokens}."
            )
        if cache_loc_2d is not None:
            if cache_loc_2d.ndim != 2:
                raise ValueError(
                    "DFLASH cache_loc_2d must be 2D, "
                    f"got shape={tuple(cache_loc_2d.shape)}."
                )
            if int(cache_loc_2d.numel()) != num_tokens:
                raise ValueError(
                    "DFLASH cache_loc_2d size mismatch: "
                    f"cache_loc_2d={int(cache_loc_2d.numel())}, target_hidden={num_tokens}."
                )
            if commit_lens is None:
                raise ValueError(
                    "DFLASH cache_loc_2d requires commit_lens for prefix-valid writes."
                )

        device = self.model_runner.device
        if cache_loc.device != device:
            cache_loc = cache_loc.to(device, non_blocking=True)
        if positions.device != device:
            positions = positions.to(device, non_blocking=True)
        if target_hidden.device != device:
            target_hidden = target_hidden.to(device, non_blocking=True)

        if cache_loc.dtype != torch.int64:
            cache_loc = cache_loc.to(torch.int64)
        if positions.dtype != torch.int64:
            positions = positions.to(torch.int64)
        if cache_loc_2d is not None:
            if cache_loc_2d.device != device:
                cache_loc_2d = cache_loc_2d.to(device, non_blocking=True)
            if cache_loc_2d.dtype != torch.int64:
                cache_loc_2d = cache_loc_2d.to(torch.int64)
        if commit_lens is not None:
            if commit_lens.device != device:
                commit_lens = commit_lens.to(device, non_blocking=True)
            if commit_lens.dtype != torch.int32:
                commit_lens = commit_lens.to(torch.int32)

        if self._solo_pool_mapper is not None:
            # Task D (small solo pool): translate the write addressing from
            # global to draft-slot space, allocating draft slots for fresh
            # globals. Prefix-valid (2d) writes: rows at/after a request's
            # commit length are never touched by the writer, so they map to
            # the hole slot WITHOUT allocating -- this is also what keeps
            # gated (zero-commit) requests out of the pool entirely.
            mapper = self._solo_pool_mapper
            if cache_loc_2d is not None:
                # formhp-pkgb-1027: mask + translate as one launch (formhp_round_tail), else the same chain as before
                cache_loc_2d = _rt_translate_write(mapper, cache_loc_2d, commit_lens)
                cache_loc = cache_loc_2d.reshape(-1)
            else:
                cache_loc = _rt_translate_write(mapper, cache_loc)

        with torch.inference_mode():
            ctx_hidden = self.draft_model.project_target_hidden(target_hidden)

            if cache_loc_2d is not None:
                bs = int(commit_lens.shape[0])
                if int(cache_loc_2d.shape[0]) != bs:
                    raise ValueError(
                        "DFLASH cache_loc_2d batch size mismatch: "
                        f"cache_loc_2d={tuple(cache_loc_2d.shape)}, commit_lens={tuple(commit_lens.shape)}."
                    )
                if bs == 0:
                    return
                if self._use_fused_kv_materialize and self._fused_kv_helper is not None:
                    try:
                        self._append_target_hidden_fused(
                            ctx_hidden=ctx_hidden,
                            ctx_positions=positions,
                            ctx_cache_loc=cache_loc,
                            ctx_cache_loc_2d=cache_loc_2d,
                            commit_lens=commit_lens,
                        )
                        return
                    except Exception as e:
                        _cxx_rec_reraise()  # formhp-cxxloop-1029: inside a recording an error ends the recording, never a fallback switch
                        logger.warning(
                            "DFLASH fused prefix-direct KV append failed; falling back to the per-layer prefix-direct path: %s",
                            e,
                        )
                        self._use_fused_kv_materialize = False
                        self._fused_kv_helper = None

                for layer in self.draft_model.layers:
                    attn = layer.self_attn
                    layer_ctx_hidden = self.draft_model.prepare_context_hidden_for_kv(
                        layer, ctx_hidden
                    )
                    k, v = attn.kv_proj_only(layer_ctx_hidden)
                    k = attn.apply_k_norm(k)
                    k = attn.apply_k_rope(positions, k)
                    k = k.view(-1, attn.num_kv_heads, attn.head_dim)
                    v = v.view(-1, attn.num_kv_heads, attn.head_dim)

                    self.draft_model_runner.token_to_kv_pool.set_kv_buffer_prefix_valid(
                        attn.attn,
                        cache_loc_2d,
                        commit_lens,
                        k,
                        v,
                        attn.attn.k_scale,
                        attn.attn.v_scale,
                    )
                return

            if self._use_fused_kv_materialize and self._fused_kv_helper is not None:
                try:
                    self._append_target_hidden_fused(
                        ctx_hidden=ctx_hidden,
                        ctx_positions=positions,
                        ctx_cache_loc=cache_loc,
                    )
                    return
                except Exception as e:
                    _cxx_rec_reraise()  # formhp-cxxloop-1029: inside a recording an error ends the recording, never a fallback switch
                    logger.warning(
                        "DFLASH fused KV append-by-loc failed; falling back to sequential path: %s",
                        e,
                    )
                    self._use_fused_kv_materialize = False
                    self._fused_kv_helper = None

            self._append_target_hidden_sequential(
                ctx_hidden=ctx_hidden,
                ctx_positions=positions,
                ctx_cache_loc=cache_loc,
            )

    def _append_target_hidden_sequential(
        self,
        ctx_hidden: torch.Tensor,
        ctx_positions: torch.Tensor,
        ctx_cache_loc: torch.Tensor,
    ) -> None:
        for layer in self.draft_model.layers:
            attn = layer.self_attn
            layer_ctx_hidden = self.draft_model.prepare_context_hidden_for_kv(
                layer, ctx_hidden
            )
            if _is_npu:
                _, k, v = attn.forward_prepare_npu(ctx_positions, layer_ctx_hidden)
            else:
                k, v = attn.kv_proj_only(layer_ctx_hidden)
                k = attn.apply_k_norm(k)
                k = attn.apply_k_rope(ctx_positions, k)
            k = k.view(-1, attn.num_kv_heads, attn.head_dim)
            v = v.view(-1, attn.num_kv_heads, attn.head_dim)
            self.draft_model_runner.token_to_kv_pool.set_kv_buffer(
                attn.attn,
                ctx_cache_loc,
                k,
                v,
                attn.attn.k_scale,
                attn.attn.v_scale,
            )

    def _append_target_hidden_fused(
        self,
        ctx_hidden: torch.Tensor,
        ctx_positions: torch.Tensor,
        ctx_cache_loc: torch.Tensor,
        ctx_cache_loc_2d: Optional[torch.Tensor] = None,
        commit_lens: Optional[torch.Tensor] = None,
    ) -> None:
        """Fused KV materialization using batched projection + Triton kernel."""
        token_to_kv_pool = self.draft_model_runner.token_to_kv_pool
        if self._fused_kv_helper is None:
            raise RuntimeError("DFLASH fused KV helper is not initialized.")

        def _write_layer_kv(
            layer_idx: int,
            cache_k: torch.Tensor,
            cache_v: torch.Tensor,
        ) -> None:
            attn = self.draft_model.layers[layer_idx].self_attn.attn
            if ctx_cache_loc_2d is not None and commit_lens is not None:
                token_to_kv_pool.set_kv_buffer_prefix_valid(
                    attn,
                    ctx_cache_loc_2d,
                    commit_lens,
                    cache_k,
                    cache_v,
                    attn.k_scale,
                    attn.v_scale,
                )
            else:
                token_to_kv_pool.set_kv_buffer(
                    attn,
                    ctx_cache_loc,
                    cache_k,
                    cache_v,
                    attn.k_scale,
                    attn.v_scale,
                )

        def _write_layer_kv_rows(
            layer_idx: int,
            cache_k: torch.Tensor,
            cache_v: torch.Tensor,
            row0: int,
            row1: int,
        ) -> None:
            # formhp-hostfill-1028: one materialization tile of a long context -- its rows' slots
            attn = self.draft_model.layers[layer_idx].self_attn.attn
            token_to_kv_pool.set_kv_buffer(
                attn,
                ctx_cache_loc[row0:row1],
                cache_k,
                cache_v,
                attn.k_scale,
                attn.v_scale,
            )

        prefix_valid = ctx_cache_loc_2d is not None and commit_lens is not None

        def _write_all_layers_kv(cache_k_all: torch.Tensor, cache_v_all: torch.Tensor) -> bool:
            # formhp-devdraft-xkv-1028 (FORMHP-XKV-LAYERS, memory_pool.set_kv_buffer_prefix_valid_layers): one cast + one launch
            fn = getattr(token_to_kv_pool, "set_kv_buffer_prefix_valid_layers", None)
            if fn is None:
                return False
            attns = [self.draft_model.layers[i].self_attn.attn for i in range(int(cache_k_all.shape[0]))]
            return bool(fn(attns, ctx_cache_loc_2d, commit_lens, cache_k_all, cache_v_all))

        self._fused_kv_helper.materialize(
            ctx_hidden=ctx_hidden,
            positions=ctx_positions,
            write_layer_kv=_write_layer_kv,
            write_layer_kv_rows=None if prefix_valid else _write_layer_kv_rows,
            write_all_layers_kv=_write_all_layers_kv if prefix_valid else None,
        )

    @staticmethod
    def _dflash_grammar_vocab_mask(
        *,
        batch: ScheduleBatch,
        verify_input: DFlashVerifyInput,
        draft_tokens_cpu: torch.Tensor,
        upload: Callable[[torch.Tensor], torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """upstream #30096, with the fork's ``generate_token_bitmask``.

        A DFLASH verify block is a LINEAR chain: node i's only child is i + 1
        (column 0 is the already-committed anchor, so mask row i constrains
        the target's prediction AFTER chain token i -- the same row the target
        logits carry). The fork's ``generate_token_bitmask`` walks that chain
        per grammar request (accept / fill / rollback, stopping below the
        first draft token the grammar refuses) and stamps
        ``verify_input.grammar``. Rows it never reaches stay all-allowed; they
        lie past the first refused draft, which the masked target can never
        accept. Deterministic on the rank-synced draft tokens and identical
        grammar states, so every rank builds the same mask."""
        from flliper.srt.speculative.spec_utils import generate_token_bitmask

        bs, chain_len = draft_tokens_cpu.shape
        next_token = torch.full((bs, chain_len), -1, dtype=torch.int64)
        if chain_len > 1:
            next_token[:, :-1] = torch.arange(1, chain_len, dtype=torch.int64)
        next_sibling = torch.full((bs, chain_len), -1, dtype=torch.int64)
        vocab_mask = generate_token_bitmask(
            batch.reqs,
            verify_input,
            next_token,
            next_sibling,
            draft_tokens_cpu,
            batch.sampling_info.vocab_size,
        )
        # As on the EAGLE v2 path: a mask left from the extend stage must not
        # be applied to the verify block by the logit adjustments.
        batch.sampling_info.vocab_mask = None
        if vocab_mask is None:
            return None
        assert verify_input.grammar is not None
        return upload(vocab_mask)

    #: qwen-1225 (spec_grammar_overlap, SGLang #31488): the scheduler's hook that takes the previous round's tokens through the grammars; asked behind the launch of this round's verify. None = nobody
    #: wired it, a round with a grammar waits for the previous result as before
    grammar_barrier = None

    def _grammar_draft(self, batch: ScheduleBatch, draft_tokens: torch.Tensor) -> Optional[_grammar_overlap.DraftChain]:
        """In front of the verify's launch: the block's (rank-synced) draft tokens on their way to the host -- queued behind the draft, nobody waits here while the overlap is on. None = no grammar."""
        if not getattr(batch, "has_grammar", False):
            return None
        return _grammar_overlap.DraftChain(draft_tokens, ahead=_grammar_overlap.overlaps(self))

    def _grammar_masks(self, batch: ScheduleBatch, verify_input: DFlashVerifyInput, draft: Optional[_grammar_overlap.DraftChain], device: Any) -> Optional[torch.Tensor]:
        """Behind the launch, beside the card's round: the previous round's tokens through the automata, then this round's draft tokens, the masks and their way up."""
        if draft is None:
            return None
        t = _grammar_overlap.barrier(self.grammar_barrier)
        mask = self._dflash_grammar_vocab_mask(
            batch=batch,
            verify_input=verify_input,
            draft_tokens_cpu=draft.tensors()[0],
            upload=lambda m: draft.upload(m, device),
        )
        _grammar_overlap.note(t)
        return mask

    @staticmethod
    def _dflash_verify_logprobs(
        *,
        batch: ScheduleBatch,
        logits_output,
        out_tokens: torch.Tensor,
        bs: int,
        block_size: int,
    ) -> None:
        """upstream #33459: out_tokens[:, j] is the token the verify logits row
        j predicts (accepted drafts, then the bonus), so every row is its own
        accept index; the processor slices the first commit_len per request."""
        from flliper.srt.layers.utils.logprob import compute_spec_v2_logprobs

        output_indices = torch.arange(
            bs * block_size, dtype=torch.int64, device=out_tokens.device
        ).view(bs, block_size)
        compute_spec_v2_logprobs(
            batch,
            logits_output,
            out_tokens.reshape(-1),
            output_indices,
            block_size - 1,
        )

    def _update_target_mamba_state_after_verify(
        self,
        *,
        batch: ScheduleBatch,
        seq_lens_pre_verify: torch.Tensor,
        seq_lens_post_verify: torch.Tensor,
        commit_lens: torch.Tensor,
        precomputed: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
    ) -> None:
        """Commit Mamba intermediate states for accepted verify steps.

        During TARGET_VERIFY, Mamba kernels run with `disable_state_update=True` and
        cache per-step intermediate states. After acceptance, we need to commit the
        state corresponding to each request's last accepted step.

        upstream #37818: the track-boundary crossing is measured against the
        POST-verify lengths (prefix_lens + commit_lens). ``batch.seq_lens`` is
        still the pre-verify value here (it is advanced by the scheduler from
        ``new_seq_lens`` afterwards), so comparing against it made
        ``to_track_mask`` always False: DFLASH decode never wrote a tracked
        Mamba state, while the scheduler (batch_result_processor
        ``_mamba_check_track_boundary``) still flipped the ping-pong slot and
        recorded ``mamba_last_track_seqlen`` for the cache insert.
        """
        if not self._need_mamba_verify_commit:
            return
        attn_backend = self.target_worker.model_runner.attn_backend

        # formhp-pkgb-1027: (last_correct_step_indices, mamba_steps_to_track) as ONE launch (formhp_round_tail) -- handed in
        # by the fused accept tail, or derived here from the Triton accept's lengths; None -> the chain below.
        if precomputed is None and _rt is not None:
            _interval = _rt_mamba_interval(batch)
            precomputed = _rt.mamba_steps(
                commit_lens,
                seq_lens_post_verify,
                seq_pre=seq_lens_pre_verify if _interval else None,
                interval=_interval,
            )
        if precomputed is not None:
            last_correct_step_indices, mamba_steps_to_track = precomputed
        else:
            last_correct_step_indices = commit_lens.to(torch.int64) - 1
            mamba_steps_to_track = None

        if precomputed is None and batch.mamba_track_indices is not None:
            # upstream #35412 (DFlash hunk): the checkpoint must land on a
            # radix node -> the fork's own grid (spec_utils.mamba_track_grid,
            # lcm of tree page, mamba chunk and track interval). Under the
            # weighted uneven DCP the tree page stays natural (page_size), so
            # this equals the raw interval on the 27B D group.
            mamba_track_interval = mamba_track_grid(batch.tree_cache.page_size)
            to_track_mask = (
                seq_lens_pre_verify // mamba_track_interval
                != seq_lens_post_verify // mamba_track_interval
            )
            tracking_point = (
                seq_lens_post_verify // mamba_track_interval * mamba_track_interval
            )
            to_track_ith = torch.clamp(tracking_point - seq_lens_pre_verify - 1, min=0)
            can_track_mask = to_track_mask & (
                to_track_ith < commit_lens.to(to_track_ith.dtype)
            )
            mamba_steps_to_track = torch.where(
                can_track_mask,
                to_track_ith.to(torch.int64),
                torch.full_like(to_track_ith, -1, dtype=torch.int64),
            )

        attn_backend.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=batch.mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            model=self.target_worker.model_runner.model,
        )

    def _slot_trace(self, candidates, target_predict, prefix_lens, positions) -> None:
        """#1488 instrument: per-slot draft quality.  candidates[:, i] is the
        draft's proposal for slot i (slot 0 = the verified anchor);
        target_predict[:, i-1] is what the target says follows slot i-1.
        A histogram of the FIRST mismatching slot over 256 rounds tells
        whether the draft is blind from slot 2 on (context/positions) or
        merely weak.  Rank 0 only, greedy path only, bounded (the caller
        checks FLLIPER_DFLASH_SLOT_TRACE)."""
        try:
            _h = getattr(self, "_1488_hist", None)
            if _h is None:
                _h = self._1488_hist = [0] * (int(self.block_size) + 1)
                self._1488_n = 0
                self._1488_slot_ok = [0] * int(self.block_size)
            _c = candidates[0].tolist(); _t = target_predict[0].tolist()
            _first = int(self.block_size)
            for _i in range(1, int(self.block_size)):
                if _c[_i] == _t[_i - 1]:
                    self._1488_slot_ok[_i] += 1
                elif _first == int(self.block_size):
                    _first = _i
            _h[_first] += 1; self._1488_n += 1
            if self._1488_n <= 3:
                logger.warning("#1488 SLOT-TRACE round=%d prefix_len=%s positions[:8]=%s cand=%s target=%s",
                               self._1488_n, int(prefix_lens[0].item()) if prefix_lens is not None else None,
                               positions.flatten()[:8].tolist() if positions is not None else None, _c, _t)
            if self._1488_n % 64 == 0:
                logger.warning("#1488 SLOT-HIST n=%d first_mismatch_slot=%s slot_ok(any-position match, slots1..)=%s",
                               self._1488_n, _h, self._1488_slot_ok[1:])
        except Exception as _e:  # noqa: BLE001
            logger.warning("#1488 n/a (%s: %s)", type(_e).__name__, _e)

    def _accept_tail_round(
        self,
        *,
        bs: int,
        candidates: torch.Tensor,
        logits: Optional[torch.Tensor],
        vocab_target_predict: Optional[torch.Tensor],
        prefix_lens: torch.Tensor,
        batch,
        seq_lens_pre_verify: Optional[torch.Tensor],
    ):
        """formhp-accepttail-1028: the greedy round's accept in the accept tail
        mode -- the target ids (argmax of the verify logits, or the
        vocab-parallel argmax's ids), the Triton accept's five outputs and the
        GDN commit's (last_correct, steps) written into this round's fused slot,
        then ONE rank-0 broadcast of that slot.

        Collectives: exactly one ``sync(DFLASH_ACCEPT_GREEDY, slot)`` on every
        path below (native, Triton, eager), so a rank whose native call is not
        ready (library still building, self-test, an input it does not take)
        keeps the group's collective sequence. The old round's target_predict
        broadcast is gone: every value it fed is a function of
        (candidates, target ids, prefix_lens) and lands in the slot, which the
        broadcast overwrites with rank 0's -- bit-identical to the old round on
        every rank. (The GDN steps additionally read seq_lens_pre_verify =
        batch.seq_lens, rank-equal by the scheduler's rank unity; the slot then
        carries rank 0's steps to every rank.)

        Returns (accept_len, commit_lens, bonus, out_tokens, new_seq_lens,
        target_predict, mamba_pre)."""
        block = int(self.block_size)
        accept_len, commit_lens, bonus, out_tokens, new_seq_lens = (
            self._next_accept_bonus_buffers(bs)
        )
        mamba = bool(self._need_mamba_verify_commit and seq_lens_pre_verify is not None)
        interval = _rt_mamba_interval(batch) if mamba else 0
        last_correct = steps = None
        if mamba:
            lc_buf, st_buf = self._accept_tail_mamba_bufs[self._accept_tail_last_slot]
            last_correct = lc_buf[:bs]
            steps = st_buf[:bs] if interval else None
        targets = self._accept_tail_targets[: bs * block]
        taken = _rt.accept_tail(
            candidates,
            prefix_lens,
            accept_len,
            commit_lens,
            bonus,
            out_tokens,
            new_seq_lens,
            logits=logits if vocab_target_predict is None else None,
            target_in=vocab_target_predict,
            target_out=targets,
            last_correct=last_correct,
            steps=steps,
            seq_pre=seq_lens_pre_verify if interval else None,
            interval=interval,
        )
        if taken:
            target_predict = (
                vocab_target_predict
                if vocab_target_predict is not None
                else targets.view(bs, block)
            )
        else:
            # named in formhp_round_tail (once per reason); nothing was written:
            # the old compute fills the same slot views
            target_predict = (
                vocab_target_predict
                if vocab_target_predict is not None
                else torch.argmax(logits, dim=-1).view(bs, block)
            )
            self._accept_tail_fill_eager(
                candidates, target_predict, prefix_lens, accept_len, commit_lens,
                bonus, out_tokens, new_seq_lens,
            )
            if mamba:
                last, stp = _rt.ref_mamba_steps(
                    seq_lens_pre_verify if interval else None,
                    new_seq_lens,
                    commit_lens,
                    interval,
                )
                last_correct.copy_(last)
                if steps is not None:
                    steps.copy_(stp)
        self._tp_sync.sync(
            SpecTpSyncSite.DFLASH_ACCEPT_GREEDY, self._accept_bonus_last_flat
        )
        mamba_pre = (last_correct, steps) if mamba else None
        return (
            accept_len,
            commit_lens,
            bonus,
            out_tokens,
            new_seq_lens,
            target_predict,
            mamba_pre,
        )

    def _accept_tail_fill_eager(
        self, candidates, target_predict, prefix_lens, accept_len, commit_lens,
        bonus, out_tokens, new_seq_lens,
    ) -> None:
        """The accept tail's per-rank fallback: the Triton accept into the slot
        views (the old round's kernel), or -- once it raised on this rank -- the
        eager chain copied into them in the Triton buffers' dtypes."""
        if self._accept_tail_triton_ok:
            try:
                _compute_dflash_accept_bonus_triton_unchecked(
                    candidates=candidates,
                    target_top1=target_predict,
                    accept_lens_out=accept_len,
                    commit_lens_out=commit_lens,
                    bonus_ids_out=bonus,
                    out_tokens_out=out_tokens,
                    prefix_lens=prefix_lens,
                    new_seq_lens_out=new_seq_lens,
                )
                return
            except Exception as e:  # noqa: BLE001 -- named, the eager chain fills the slot
                _cxx_rec_reraise()  # formhp-cxxloop-1029: inside a recording an error ends the recording, never a fallback switch
                self._accept_tail_triton_ok = False
                logger.warning(
                    "DFLASH Triton accept/bonus failed in the accept tail fallback; "
                    "the eager chain fills the fused slot from now on: %s", e,
                )
        acc, bon = compute_dflash_correct_drafts_and_bonus(
            candidates=candidates, target_predict=target_predict
        )
        out, com = _commit_accept(candidates, acc, bon)
        accept_len.copy_(acc)
        commit_lens.copy_(com)
        bonus.copy_(bon)
        out_tokens.copy_(out)
        new_seq_lens.copy_(prefix_lens + com.to(prefix_lens.dtype))

    def _stable_buffer_cap(self, bs: int) -> int:
        """formhp-stablebuf-1101: the per-round worker buffers (accept / commit / bonus slots, the draft block) are born ONCE at the
        server's seat count instead of doubling as the batch grows. A re-allocation moved their addresses while CUDA-graph
        recordings (the C++ round engine's tail, the commit / selector segment graphs) kept the old ones: formb230r/230t CXXLOOP keys
        produced invalid bonus ids for a subset of rows (bonus32 [1, 7019] vs python [2956, 7019]). A few KB per seat.
        FLLIPER_FORMHP_STABLE_ROUND_BUFFERS=0 = the old doubling."""
        if os.environ.get("FLLIPER_FORMHP_STABLE_ROUND_BUFFERS", "1").strip().lower() in ("0", "false", "off", "no"):
            return int(bs)
        seats = 0
        for n in ("max_running_requests", "max_running_requests_ceiling"):   # the ceiling: /set_internal_state may raise the seat count
            try:
                seats = max(seats, int(getattr(self.server_args, n, 0) or 0))
            except Exception:  # noqa: BLE001
                pass
        return max(int(bs), seats)

    def _note_round_buffer_realloc(self, name: str, old_cap: int, new_cap: int, attrs: Tuple[str, ...] = ()) -> None:
        """formhp-stablebuf-1101 (review): every re-allocation of a round buffer is named -- after the first one at boot it means the
        batch outgrew the seat count, and recorded programs / keyed graphs of the old addresses re-record (CXXLOOP fingerprint).
        formhp-cxxwriteguard-v2-1102 (review 75): called BEFORE the re-allocation -- a growth inside a C++ engine recording is deferred
        (RecordDeferred), a growth from a held capacity moves the re-allocation generation and parks the tensors of ``attrs`` (read from
        ``__dict__``: ``__getattr__`` forwards to the target worker) until the replays launched before it have finished."""
        from flliper.srt.speculative import formhp_round_record as _rr

        _rr.note_grow(f"round.{name}", int(old_cap), int(new_cap), [self.__dict__.get(a) for a in attrs])
        lvl = logger.warning if old_cap > 0 else logger.info
        lvl("FORMHP-ROUND-BUFFER %s re-allocated cap %d -> %d%s", name, old_cap, new_cap,
            " (the batch outgrew the stable capacity: keys holding the old addresses re-record)" if old_cap > 0 else "")

    def _ensure_accept_bonus_buffers(self, bs: int) -> None:
        if self._accept_bonus_buffer_cap >= int(bs):
            return
        try:  # §14: the chain-verify buffers (accept index / predicts, pinned by the selector-accept graphs) at the same seat count
            from flliper.srt.speculative.dflash_utils import set_chain_verify_stable_cap

            set_chain_verify_stable_cap(self._stable_buffer_cap(bs))
        except Exception:  # noqa: BLE001
            pass

        new_cap = max(
            self._stable_buffer_cap(bs),
            (
                self._accept_bonus_buffer_cap * 2
                if self._accept_bonus_buffer_cap > 0
                else int(bs)
            ),
        )
        device = self.device
        block_size = int(self.block_size)
        self._note_round_buffer_realloc("accept/bonus slots", int(self._accept_bonus_buffer_cap), int(new_cap), (
            "_accept_len_buf", "_commit_lens_bufs", "_bonus_id_bufs", "_out_tokens_bufs", "_new_seq_lens_bufs", "_accept_bonus_flats",
            "_accept_len_bufs_fused", "_accept_tail_mamba_bufs", "_accept_tail_targets"))
        if getattr(self, "_accept_sync_fused", False):
            self._alloc_fused_accept_bonus_buffers(new_cap, block_size, device)
            self._accept_bonus_buffer_cap = new_cap
            return
        self._accept_len_buf = torch.empty((new_cap,), dtype=torch.int32, device=device)
        self._commit_lens_bufs = [
            torch.empty((new_cap,), dtype=torch.int32, device=device) for _ in range(2)
        ]
        self._bonus_id_bufs = [
            torch.empty((new_cap,), dtype=torch.int32, device=device) for _ in range(2)
        ]
        self._out_tokens_bufs = [
            torch.empty((new_cap, block_size), dtype=torch.int64, device=device)
            for _ in range(2)
        ]
        self._new_seq_lens_bufs = [
            torch.empty((new_cap,), dtype=torch.int64, device=device) for _ in range(2)
        ]
        self._accept_bonus_buffer_cap = new_cap

    @staticmethod
    def _fused_accept_layout(cap: int, block_size: int):
        """FLLIPER_DFLASH_ACCEPT_SYNC_FUSED: int32-word offsets of the five
        Triton accept outputs inside ONE flat int32 buffer per slot --
        accept_len | commit_lens | bonus (int32, cap each), then new_seq_lens
        and out_tokens (int64, 8-byte aligned). Returns (offsets, total words)."""
        cap = int(cap)
        o_acc, o_com, o_bon = 0, cap, 2 * cap
        o_nsl = 3 * cap + (3 * cap) % 2  # 8-byte alignment for the int64 views
        o_out = o_nsl + 2 * cap
        total = o_out + 2 * cap * int(block_size)
        return (o_acc, o_com, o_bon, o_nsl, o_out), total

    def _alloc_fused_accept_bonus_buffers(self, cap: int, block_size: int, device) -> None:
        """Same shapes and dtypes as the per-tensor buffers, carved out of one
        flat buffer per slot, so the five rank-0 broadcasts become one
        broadcast of that buffer (pure data movement, byte-identical results).
        accept_len gets one view per slot as well (the per-tensor layout keeps
        one buffer; nothing reads it beyond the round)."""
        (o_acc, o_com, o_bon, o_nsl, o_out), total = self._fused_accept_layout(
            cap, block_size
        )
        # formhp-accepttail-1028: the accept tail mode appends the GDN commit's
        # last_correct | steps (int64, cap each; total is even -> 8-byte aligned)
        # to the slot, so the ONE slot broadcast carries them too
        tail = bool(self.__dict__.get("_accept_tail_mode", False))  # (__getattr__ forwards to the target worker)
        flats = [
            torch.zeros((total + (4 * cap if tail else 0),), dtype=torch.int32, device=device)
            for _ in range(2)
        ]
        if tail:
            self._accept_tail_mamba_bufs = [
                (
                    f[total : total + 2 * cap].view(torch.int64),
                    f[total + 2 * cap : total + 4 * cap].view(torch.int64),
                )
                for f in flats
            ]
            self._accept_tail_targets = torch.empty(
                (cap * block_size,), dtype=torch.int64, device=device
            )
        self._accept_bonus_flats = flats
        self._accept_len_bufs_fused = [f[o_acc : o_acc + cap] for f in flats]
        self._accept_len_buf = self._accept_len_bufs_fused[0]
        self._commit_lens_bufs = [f[o_com : o_com + cap] for f in flats]
        self._bonus_id_bufs = [f[o_bon : o_bon + cap] for f in flats]
        self._new_seq_lens_bufs = [
            f[o_nsl : o_nsl + 2 * cap].view(torch.int64) for f in flats
        ]
        self._out_tokens_bufs = [
            f[o_out : o_out + 2 * cap * block_size].view(torch.int64).view(
                cap, block_size
            )
            for f in flats
        ]

    def _next_accept_bonus_buffers(self, bs: int) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        self._ensure_accept_bonus_buffers(bs)
        assert self._accept_len_buf is not None
        slot = self._accept_bonus_buffer_slot
        self._accept_bonus_buffer_slot = (slot + 1) % 2
        if getattr(self, "_accept_sync_fused", False) and self._accept_bonus_flats:
            self._accept_bonus_last_flat = self._accept_bonus_flats[slot]
            self._accept_tail_last_slot = slot
            return (
                self._accept_len_bufs_fused[slot][:bs],
                self._commit_lens_bufs[slot][:bs],
                self._bonus_id_bufs[slot][:bs],
                self._out_tokens_bufs[slot][:bs],
                self._new_seq_lens_bufs[slot][:bs],
            )
        return (
            self._accept_len_buf[:bs],
            self._commit_lens_bufs[slot][:bs],
            self._bonus_id_bufs[slot][:bs],
            self._out_tokens_bufs[slot][:bs],
            self._new_seq_lens_bufs[slot][:bs],
        )

    def _accept_block(
        self,
        *,
        candidates: torch.Tensor,
        next_token_logits: torch.Tensor,
        sampling_info,
        draft_input,
        prefix_lens: torch.Tensor,
        bs: int,
    ):
        new_seq_lens = None
        target_predict = None
        if self._selector_sample is not None:
            selector_candidate_ids, selector_q_rows = self._selector_sample
            accept_len, bonus = self._selector_sampling_accept(
                candidates=candidates,
                next_token_logits=next_token_logits,
                candidate_ids=selector_candidate_ids,
                q_rows=selector_q_rows,
                sampling_info=sampling_info,
                draft_input=draft_input,
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, accept_len)
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, bonus)
            out_tokens, commit_lens = _commit_accept(candidates, accept_len, bonus)
        elif (
            not _is_all_greedy(sampling_info) and is_dflash_sampling_verify_available()
        ):
            accept_len, bonus = compute_dflash_sampling_correct_drafts_and_bonus(
                candidates=candidates,
                next_token_logits=next_token_logits,
                sampling_info=sampling_info,
                max_top_k=draft_input.max_top_k,
                uniform_top_k_value=draft_input.uniform_top_k_value,
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, accept_len)
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, bonus)
            out_tokens, commit_lens = _commit_accept(candidates, accept_len, bonus)
        else:
            target_predict = torch.argmax(next_token_logits, dim=-1).view(
                bs, int(self.block_size)
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_GREEDY, target_predict)
            if self._use_triton_accept_bonus:
                try:
                    (
                        accept_len,
                        commit_lens,
                        bonus,
                        out_tokens,
                        new_seq_lens,
                    ) = self._next_accept_bonus_buffers(bs)
                    _compute_dflash_accept_bonus_triton_unchecked(
                        candidates=candidates,
                        target_top1=target_predict,
                        accept_lens_out=accept_len,
                        commit_lens_out=commit_lens,
                        bonus_ids_out=bonus,
                        out_tokens_out=out_tokens,
                        prefix_lens=prefix_lens,
                        new_seq_lens_out=new_seq_lens,
                    )
                    # The decisions this kernel derived, group-wide
                    if self._accept_sync_fused:
                        # FLLIPER_DFLASH_ACCEPT_SYNC_FUSED: the five outputs are
                        # views of this slot's flat buffer -- one broadcast.
                        self._tp_sync.sync(
                            SpecTpSyncSite.DFLASH_ACCEPT_GREEDY,
                            self._accept_bonus_last_flat,
                        )
                    else:
                        for _t in (accept_len, commit_lens, bonus, out_tokens, new_seq_lens):
                            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_GREEDY, _t)
                except Exception as e:
                    _cxx_rec_reraise()  # formhp-cxxloop-1029: inside a recording an error ends the recording, never a fallback switch
                    self._use_triton_accept_bonus = False
                    logger.warning(
                        "DFLASH Triton accept/bonus failed; falling back to eager path: %s",
                        e,
                    )
                    accept_len, bonus = compute_dflash_correct_drafts_and_bonus(
                        candidates=candidates,
                        target_predict=target_predict,
                    )
                    out_tokens, commit_lens = _commit_accept(
                        candidates, accept_len, bonus
                    )
            else:
                accept_len, bonus = compute_dflash_correct_drafts_and_bonus(
                    candidates=candidates,
                    target_predict=target_predict,
                )
                out_tokens, commit_lens = _commit_accept(candidates, accept_len, bonus)
        return accept_len, commit_lens, bonus, out_tokens, new_seq_lens, target_predict

    def on_verify_complete_cpu(
        self,
        num_correct_drafts_per_req: list[int],
        batch_size: int = 0,
        steps: int | None = None,
    ) -> None:
        """formhp-adaptk-1028: the accept counts of the oldest launched window, on the CPU (result processor, launch order) ->
        FORMHP-ADAPTIVE-K learns the per-position acceptance. No-op without the runtime."""
        rt = self.__dict__.get(_ak_rt_mod._ATTR, None)
        if rt:
            rt.on_verify_complete_cpu(num_correct_drafts_per_req)

    def _validate_phase1_sampling_support(self, batch: ScheduleBatch) -> None:
        sampling_info = batch.sampling_info
        # A selector draft carries its own q and verifies through accept_sampling, so
        # it never falls back to greedy argmax however this build was compiled.
        if (
            sampling_info is None
            or sampling_info.is_all_greedy
            or self.selector is not None
        ):
            return

        if (
            not is_dflash_sampling_verify_available()
            and not self._warned_sampling_fallback
            and self.tp_rank == 0
        ):
            logger.warning(
                "DFLASH non-greedy verification is unavailable on this build/device; "
                "falling back to greedy argmax verification."
            )
            self._warned_sampling_fallback = True

    def _make_next_draft_input_prefill(
        self,
        *,
        bonus_tokens: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> DFlashDraftInputV2:
        return make_draft_input_v2(bonus_tokens=bonus_tokens, new_seq_lens=seq_lens)

    def _make_next_draft_input_decode(
        self,
        *,
        bonus_tokens: torch.Tensor,
        new_seq_lens: torch.Tensor,
    ) -> DFlashDraftInputV2:
        return make_draft_input_v2(bonus_tokens=bonus_tokens, new_seq_lens=new_seq_lens)

    def _target_context_hidden(self, logits_output) -> Optional[torch.Tensor]:
        """The target hidden rows that feed the DFLASH draft KV (aux concat).

        Dual capture (cross-algorithm schedule mode) stores them in
        `cross_aux_hidden_states` (with the FINAL hidden states left in
        `hidden_states` for the NEXTN/MTP rung); single mode stores them in
        `hidden_states` as before.
        """
        if self._cross_dual_capture:
            return logits_output.cross_aux_hidden_states
        return logits_output.hidden_states

    def _release_target_context_hidden(self, logits_output) -> None:
        """Drop the consumed context rows (avoid overlap D2H of big buffers).

        Dual capture releases only the aux field: the final hidden states are
        still consumed afterwards by the meta-worker's NEXTN warm-keeping
        catch-up, which nulls them when done.
        """
        if self._cross_dual_capture:
            logits_output.cross_aux_hidden_states = None
        else:
            logits_output.hidden_states = None

    def prefill_after_target(
        self, batch: ScheduleBatch, batch_output: GenerationBatchResult
    ) -> DFlashDraftInputV2:
        """DFLASH's post-target prefill work: materialize the prompt tokens'
        context features into the draft KV cache and build the next draft
        input. Split out of forward_batch_generation so the cross-algorithm
        meta-worker can run it against ONE shared target prefill forward."""
        logits_output, next_token_ids = (
            batch_output.logits_output,
            batch_output.next_token_ids,
        )
        target_hidden = self._target_context_hidden(logits_output)
        if target_hidden is None:
            raise RuntimeError(
                "DFLASH requires target aux hidden capture for prefill, but got None. "
                "Make sure the target model has DFlash layers-to-capture configured."
            )

        if batch.extend_lens is None or batch.prefix_lens is None:
            raise RuntimeError(
                "DFLASH expected extend_lens / prefix_lens to be populated in extend mode, "
                "but got None."
            )
        # upstream #33614: rank 0's target tokens are the group's (TP state divergence).
        self._tp_sync.sync(SpecTpSyncSite.DFLASH_TARGET, next_token_ids)

        # Materialize prompt tokens into the draft KV cache immediately. This is required
        # for radix cache safety (the scheduler may update radix after prefill returns).
        # Solo shadow: no draft KV pool here -> skip (the solo host writes
        # the draft prefill KV; next_token_ids is replicated on every rank
        # via the target forward, so the next-draft-input still matches).
        if not self._solo_is_shadow:
            device = next_token_ids.device
            ctx_lens = torch.tensor(
                batch.extend_lens, dtype=torch.int32, device=device
            )
            draft_seq_lens = torch.tensor(
                batch.prefix_lens, dtype=torch.int32, device=device
            )

            if batch.out_cache_loc is None:
                raise RuntimeError(
                    "DFLASH prefill expected out_cache_loc, but got None."
                )
            positions, _ = compute_position(
                self.model_runner.server_args.attention_backend,
                draft_seq_lens,
                ctx_lens,
                int(sum(batch.extend_lens)),
            )
            if getattr(target_hidden, "is_aux_pieces", False):
                # formhp-pf2b-auxpieces-1123: a PF2b stage pass of several pieces hands the prompt rows' features PIECE BY PIECE
                # (formhp_pf2b_auxpieces.AuxPieces) -- each piece is written as one forward's rows would be.
                self._prefill_pieces_to_draft_kv(batch, target_hidden, positions)
                self._release_target_context_hidden(logits_output)
                return self._make_next_draft_input_prefill(
                    bonus_tokens=next_token_ids,
                    seq_lens=batch.seq_lens,
                )
            prefill_hidden = target_hidden
            prefill_cache_loc = batch.out_cache_loc
            prefill_positions = positions
            if self._solo_pool_mapper is not None and not self._window_pool:
                # (window pool: every request keeps its last W rows; the
                # solo pool's "drop requests over the cap" does not apply)
                (
                    prefill_hidden,
                    prefill_cache_loc,
                    prefill_positions,
                ) = self._solo_pool_filter_prefill(
                    batch, target_hidden, batch.out_cache_loc, positions
                )
            window_mapper = (
                self._solo_pool_mapper
                if self._solo_pool_mapper is not None and self._window_pool
                else None
            )
            if window_mapper is not None and prefill_cache_loc is not None:
                # qwen-uebertrag-1223 (FORMHP-DRAFT-TAIL): the rows the draft looks back on one day; none = nothing to write, no slot to reclaim for it
                from flliper.srt.speculative import formhp_draft_tail as _dt

                prefill_hidden, prefill_cache_loc, prefill_positions = _dt.select(
                    getattr(batch, _dt.ATTR, None), prefill_hidden, prefill_cache_loc, prefill_positions
                )
            if window_mapper is not None and (prefill_cache_loc is None or prefill_cache_loc.numel() > 0):
                # 27b-ddeath-1023: under the WINDOW pool a prefill forward is a
                # mapper ROUND. The LRU reclaim only frees slots "not touched
                # in the current round", and the round used to advance on the
                # DECODE prep alone. A long chunked D prefill with no decode in
                # between (idle D, #running-req 0) wrote every chunk at ONE
                # epoch: boot ...10231804 died with 'DFLASH small
                # solo pool exhausted: need 87 more draft slots but only 0
                # reclaimable of 24673 total (ctx cap 2048)' at 22872 of a
                # 32k-token prompt. Advancing here makes earlier forwards' rows
                # reclaimable; this forward's rows stay protected.
                # Window pool ONLY: the non-window solo pool is full-context
                # (an evicted early chunk would be a permanent mid-context
                # hole), and its live set is bounded by the sizing itself
                # (over-cap requests are filtered out above).
                window_mapper.begin_round()
            if prefill_cache_loc is not None and prefill_cache_loc.numel() > 0:
                # qwen-1224 (FORMHP-PIECE): a round of the window pool is promised the rows of ONE scheduler piece beside the running windows. A pass above that size hands over a prompt's last windows
                # only (formhp_draft_tail); should it ever be more, it goes in rounds, as a PF2b piece does (343) -- not into "DFLASH small solo pool exhausted", which ends the server
                rows_k, round_k = int(prefill_cache_loc.numel()), _pieces_round_rows(self) if window_mapper is not None else 0
                step_k = round_k if 0 < round_k < rows_k else rows_k
                for s0 in range(0, rows_k, step_k):
                    if s0 > 0:
                        window_mapper.begin_round()
                    self._append_target_hidden_to_draft_kv_by_loc(
                        target_hidden=prefill_hidden if step_k == rows_k else prefill_hidden[s0:s0 + step_k],
                        cache_loc=prefill_cache_loc if step_k == rows_k else prefill_cache_loc[s0:s0 + step_k],
                        positions=prefill_positions if step_k == rows_k else prefill_positions[s0:s0 + step_k],
                    )
            if window_mapper is not None:
                self._window_pool_mark_prefill_tails(batch, window_mapper)

        # Avoid copying large hidden-state buffers to CPU in overlap scheduling.
        self._release_target_context_hidden(logits_output)

        return self._make_next_draft_input_prefill(
            bonus_tokens=next_token_ids,
            seq_lens=batch.seq_lens,
        )

    def _prefill_pieces_to_draft_kv(self, batch, pieces, positions) -> int:
        """formhp-pf2b-auxpieces-1123: the draft-KV prefill of a forward whose features come as PIECES (a PF2b stage pass wider than the
        scheduler's chunk). -> the rows written.

        Every step of ``_append_target_hidden_to_draft_kv_by_loc`` is per row (projection, K/V, K norm, RoPE by the row's position, the
        write at the row's draft slot), so the rows of a forward can be written in any partition. Each piece is ONE round of the window
        pool's mapper (``begin_round``), as each 16k chunk of today's path is one forward: the pool is sized for one chunk a round
        ("1 + chunk 16384 + max_running x (W + block)", dflash_solo_pool) -- a pass of several chunks in one round would leave
        ``_reclaim`` no untouched slot ("DFLASH small solo pool exhausted"). The window-tail marks are set once, for the whole forward:
        the same end state as chunk by chunk (each later chunk unmarks the tail the earlier one marked). A piece's features are released
        before the next one is taken: the card holds one piece at a time."""
        cache_loc = batch.out_cache_loc
        keep = None
        if self._solo_pool_mapper is not None and not self._window_pool:
            keep = self._solo_pool_keep_mask(batch)
        window_mapper = (
            self._solo_pool_mapper
            if self._solo_pool_mapper is not None and self._window_pool
            else None
        )
        written = 0
        for k in range(len(pieces)):
            idx, hidden = pieces.take(k)
            if keep is False or int(idx.numel()) == 0:
                del hidden
                continue
            if keep is not None:
                sel = keep[idx]
                idx = idx[sel]
                hidden = hidden[sel.to(hidden.device)]
                if int(idx.numel()) == 0:
                    del hidden
                    continue
            # formhp-pf2b-pieceround-1129 (343): a piece WIDER than the scheduler's chunk is written in rounds of at most one chunk -- the window
            # pool is sized for ONE chunk a round beside the running requests' windows ("1 + chunk 16384 + max_running 8 x (W 2048 + block 8)").
            # Z1D97 (04d8471ffb) 29.11., pieces of 20 blocks ("PIPELINE pass=0 blocks=99 pieces=[20, 20, 20, 20, 19]"): "RuntimeError:
            # DFLASH small solo pool exhausted: need 12160 more draft slots but only 4096 reclaimable of 32897 total (ctx cap 2048)", "Scheduler
            # hit an exception", the server restarted. The pieces in service since (330) are 12 blocks = 24 576 rows: they fit only while no
            # other request holds a window (32 897 - 1 - 8 x 2056 = 16 448 slots are what a round is promised). Every step of the append is
            # per row, so the split writes the same rows at the same slots (see the docstring); the parts are even, never a sliver at the end.
            n_k = int(idx.numel())
            rr = _pieces_round_rows(self) if window_mapper is not None else 0
            parts = -(-n_k // rr) if 0 < rr < n_k else 1
            step = -(-n_k // parts)
            for s0 in range(0, n_k, step):
                if window_mapper is not None:
                    window_mapper.begin_round()
                i_k = idx[s0:s0 + step] if parts > 1 else idx
                self._append_target_hidden_to_draft_kv_by_loc(
                    target_hidden=hidden[s0:s0 + step] if parts > 1 else hidden,
                    cache_loc=cache_loc[i_k.to(cache_loc.device)],
                    positions=positions[i_k.to(positions.device)],
                )
            if parts > 1:
                _PIECE_ROUND_STATS["split_pieces"] += 1
                _PIECE_ROUND_STATS["rounds"] += parts
                if _PIECE_ROUND_STATS["split_pieces"] == 1 or _PIECE_ROUND_STATS["split_pieces"] % 256 == 0:
                    logger.info("FORMHP-PF2B-AUXPIECES draft write: a piece of %d rows is written in %d rounds of at most %d rows (the window pool takes one "
                                "scheduler chunk of %d rows a round; so far %d piece(s) in %d rounds; %s=0 = one round a piece, as before; "
                                "formhp-pf2b-pieceround-1129)", n_k, parts, step, rr, _PIECE_ROUND_STATS["split_pieces"], _PIECE_ROUND_STATS["rounds"],
                                PIECE_ROUND_SPLIT_ENV)
            written += n_k
            del hidden
        if window_mapper is not None and written > 0:
            self._window_pool_mark_prefill_tails(batch, window_mapper)
        return written

    def _solo_pool_keep_mask(self, batch):
        """``_solo_pool_filter_prefill``'s rule as a row mask over the forward's rows: None = every row is kept, False = none, else a
        bool tensor [rows] (CPU)."""
        cap = self._solo_pool_mapper.ctx_cap
        keep_flags = []
        for req, pl, el in zip(batch.reqs, batch.prefix_lens, batch.extend_lens):
            total = max(len(req.origin_input_ids), int(pl) + int(el))
            keep_flags.append(total < cap)
        if all(keep_flags):
            return None
        if not any(keep_flags):
            return False
        return torch.repeat_interleave(
            torch.tensor(keep_flags, dtype=torch.bool),
            torch.tensor([int(el) for el in batch.extend_lens]),
        )

    def _window_pool_mark_prefill_tails(self, batch, mapper) -> None:
        """27b-ddeath-1023 review: the reclaim's LAST victims are the next
        decode window (last W rows) of every prefilled request. Rows of one
        forward share one epoch, so epoch order alone can hole the window of
        an earlier request of a back-to-back burst (6 x 4000 at X=4096).
        Per request of this extend: rows [max(0, end - W), end) are marked as
        window tail, rows that fell out of it since the previous chunk
        ([max(0, prefix - W), max(0, end - W)) below prefix) are unmarked.
        The decode prep clears all marks (it refreshes every running window's
        epoch itself). Host-int slicing only, no device read."""
        W = int(self.draft_window_size)
        req_to_token = self.model_runner.req_to_token_pool.req_to_token
        rows = batch.req_pool_indices
        for i, (p, n) in enumerate(zip(batch.prefix_lens, batch.extend_lens)):
            p = int(p)
            e = p + int(n)
            tail_lo = max(0, e - W)
            old_lo = max(0, p - W)
            row = req_to_token[rows[i]]
            if old_lo < min(p, tail_lo):
                mapper.unmark_window_tail(row[old_lo : min(p, tail_lo)])
            if tail_lo < e:
                mapper.mark_window_tail(row[tail_lo:e])

    def _solo_pool_filter_prefill(
        self, batch, target_hidden, cache_loc, positions
    ):
        """Task D: drop draft-KV prefill materialization for requests that
        can never be served by the DFLASH rung under the ctx cap (their
        TOTAL prompt already reaches it -- checked against the full
        origin_input_ids, so chunked prefills of a long prompt are skipped
        from the FIRST chunk on, not just the crossing one). Their tokens
        would only flood the small pool; the policy/gate routes them to the
        NEXTN rung anyway. Sub-cap requests keep the exact stock behavior.

        Returns (hidden, cache_loc, positions) filtered to the kept
        requests' extend tokens; (None, None, None) when nothing is kept.
        """
        cap = self._solo_pool_mapper.ctx_cap
        keep_flags = []
        for req, pl, el in zip(batch.reqs, batch.prefix_lens, batch.extend_lens):
            total = max(len(req.origin_input_ids), int(pl) + int(el))
            keep_flags.append(total < cap)
        if all(keep_flags):
            return target_hidden, cache_loc, positions
        if not any(keep_flags):
            return None, None, None
        mask = torch.repeat_interleave(
            torch.tensor(keep_flags, dtype=torch.bool),
            torch.tensor([int(el) for el in batch.extend_lens]),
        ).to(cache_loc.device)
        return target_hidden[mask], cache_loc[mask], positions[mask]

    def _verify_local_vocab_processor(self):
        """The target's LogitsProcessor when it keeps the verify logits as a
        local vocab shard (FLLIPER_DFLASH_VERIFY_VOCAB_ARGMAX), else None.
        Looked up per round: nothing is cached across a phase flip."""
        if self._solo_vocab_local:
            # Host-only vocabulary: the verify logits are already the full vocab on the host (no shard, no gather).
            return None
        model = getattr(getattr(self.target_worker, "model_runner", None), "model", None)
        lp = getattr(model, "logits_processor", None)
        return lp if getattr(lp, "verify_local_vocab", False) else None

    def _verify_vocab_argmax_eligible(self, batch, sampling_info, lm_head, lp) -> bool:
        """The rounds whose accept needs only the argmax of the RAW verify
        logits: plain greedy (no adjustment applies), no DFlash2 selector
        sample, no grammar, no logprobs, a head without added vocab and no
        final softcap, no penalty. Every other round gathers the full logits."""
        if getattr(self, "_selector_sample", None) is not None:
            return False
        if _penalties_mod.wanted(batch):
            # (asked of the requests, which every rank has: one without tables of its own -- a shadow beside a solo drafter -- has to gather with those that count)
            return False
        if getattr(batch, "has_grammar", False) or getattr(batch, "return_logprob", False):
            return False
        if getattr(lp, "final_logit_softcapping", None):
            return False
        shard = getattr(lm_head, "shard_indices", None)
        if shard is None or int(shard.num_added_elements) != 0:
            return False
        return _verify_plain_greedy(sampling_info)

    # -- formhp-devdraft-b2-1028: FORMHP-DRAFT-PLAN-SKIP (speculative/dflash_plan_skip.py) --------------------------------------------
    def _vprep_early_state(self):
        """formhp-devdraft-vprep-1028: the FORMHP-VPREP-EARLY verdict of this worker (speculative/dflash_vprep_early.py)."""
        st = self.__dict__.get("_vprep_early")
        if st is None:
            from flliper.srt.speculative.dflash_vprep_early import VprepEarly

            st = self.__dict__["_vprep_early"] = VprepEarly()
        return st

    def _draft_plan_skip_updater(self):
        backend = getattr(self.draft_model_runner, "attn_backend", None)
        backend = getattr(backend, "full_attn_backend", backend)  # a hybrid wrapper keeps the FlashInfer half there
        return getattr(backend, "indices_updater_prefill", None)

    def _draft_plan_skip_probe_ids(self, batch, host_lens_exact, hole_buf):
        """The wrapper ids the self-test probes this round, or ``()``: the verdict is taken, the switch is off, not a Form B DFLASH host,
        a collective could sit inside the draft forward, a non-greedy round (a sampler would draw twice), the device-length plan (the probe
        layout is host-planned), or the hole mask (zeroed after the first forward)."""
        ps = self.__dict__.get("_draft_plan_skip")
        if ps is None:
            from flliper.srt.speculative.dflash_plan_skip import DraftPlanSkip

            ps = self.__dict__["_draft_plan_skip"] = DraftPlanSkip()
        if ps.verdict is not None:
            return ()
        if str(os.environ.get("FLLIPER_FORMHP", "") or "").strip().lower() not in ("1", "true", "yes", "on"):
            return ()
        if self._solo_is_shadow or not host_lens_exact or hole_buf is not None or self._draft_window_attn() is not None:
            return ()
        no_collective = (self._spec_solo_active and bool(self.__dict__.get("_solo_selector_folded", False))) or int(
            getattr(self.draft_model_runner, "tp_size", 1) or 1
        ) == 1
        if not no_collective or not _is_all_greedy(batch.sampling_info):
            return ()
        return ps.candidate(self._draft_plan_skip_updater(), getattr(self.draft_model_runner, "model", None))

    def _draft_plan_skip_snapshot(self, draft_out, bs):
        lo = draft_out.logits_output
        hs = getattr(lo, "hidden_states", None)
        tok = None
        if self._draft_sampler is not None and draft_out.can_run_graph:
            tok = self._draft_sampler.out[: bs * (int(self.block_size) - 1)]
        return (
            bool(draft_out.can_run_graph),
            hs.clone() if hs is not None else None,
            tok.clone() if tok is not None else None,
        )

    def _draft_plan_skip_probe(self, make_fb, ids, bs):
        """The self-test's first forward: wrapper(s) ``ids`` planned on the one-key probe layout. Returns its snapshot or None (an error
        decides FAILED)."""
        ps = self.__dict__["_draft_plan_skip"]
        upd = self._draft_plan_skip_updater()
        try:
            upd.probe_wrapper_ids = frozenset(ids)
            out = self.draft_model_runner.forward(make_fb())
            return self._draft_plan_skip_snapshot(out, bs)
        except Exception as e:  # noqa: BLE001 -- a self-test never breaks a round
            _cxx_rec_reraise()  # formhp-cxxloop-1029: inside a recording an error ends the recording, never a fallback switch
            ps.decide(upd, False, f"probe forward raised {type(e).__name__}: {e}")
            return None
        finally:
            upd.probe_wrapper_ids = frozenset()

    def _draft_plan_skip_judge(self, snap, draft_out, bs, ids):
        from flliper.srt.speculative.dflash_plan_skip import outputs_equal

        ps = self.__dict__["_draft_plan_skip"]
        ref = self._draft_plan_skip_snapshot(draft_out, bs)
        if not (snap[0] and ref[0]):
            # an eager draft round proves nothing about the captured one: decide on a graph round, at most a few probes
            ps.undecided += 1
            if ps.undecided >= ps.max_undecided:
                ps.decide(self._draft_plan_skip_updater(), False, f"{ps.undecided} probe rounds without a draft graph replay")
            return
        if snap[1] is None and snap[2] is None:
            ps.decide(self._draft_plan_skip_updater(), False, "the draft forward exposed neither hidden rows nor tokens")
            return
        ok, why = outputs_equal(snap[1:], ref[1:])
        ps.decide(self._draft_plan_skip_updater(), ok, f"bs {bs}, probe (wrapper {list(ids)} on one key) vs old plan: {why}", ids)

    # ------------------------------------------------------------------------------------------------------------------------------
    # formhp-devdraft-b3-1028: FORMHP-DRAFT-CHAIN (speculative/dflash_draft_chain.py) -- the draft of round N+1 at the end of round N
    # ------------------------------------------------------------------------------------------------------------------------------
    def _early_draft_eligible(self, seq_lens_cpu_ready, bs, draft_input) -> bool:
        """FLLIPER_PDFLIP_D_EARLY_DRAFT (stage 3, needs the deferred read): with
        page size 1 the exact compact length is min(len, window); when
        every row's host LOWER bound (the committed length the batch
        carried before the resolve) is >= the window, it is the window
        itself -- known without round N's lengths. The draft is then
        planned from exactly the values the waited path computes and
        launched before the wait; the wait is the verify's belt."""
        return bool(
            self._early_draft
            and seq_lens_cpu_ready is not None
            and self.use_compact_draft_cache
            and _early_draft_window_exact(
                seq_lens_cpu_ready,
                bs,
                self.draft_window_size,
                _compact_page(self),  # formhp-hostrunde2-1027: 1 on Form B's FlashInfer draft
                draft_input.nxt_kv_lens_cpu,
                len_data=self._draft_len_data(),
            )
        )

    def _draft_len_data(self) -> bool:
        """cxx-dauerschleife-1105 §16 (chain_gate, ``FLLIPER_FORMHP_DRAFT_LEN_DATA``, default on): the DFlash draft plans on the length
        bounds (window + block kv entries per row, today's split -- for full windows today's plan) and takes the device lengths on the
        device -- rows shorter than the draft window are drafted early, chained and replayed by the engine like full ones. Needs the compact
        draft cache with page size 1 and the fLLiper §16 FlashInfer prefill patch (marker + probe, ``formhp_fi_lendata``); without it OFF by
        name and today's chain_gate. Decided once (never inside a capture)."""
        v = self.__dict__.get("_len_data_cached")
        if v is None:
            on = os.environ.get("FLLIPER_FORMHP_DRAFT_LEN_DATA", "1").strip().lower() not in ("0", "false", "off", "no")
            v = bool(on and self.use_compact_draft_cache and self.draft_window_size is not None and _compact_page(self) == 1)
            if v:
                if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                    return False  # decided on a later, uncaptured call
                v = self._draft_len_data_kernel_ok()
            self.__dict__["_len_data_cached"] = v
            if v:
                split = int(self.draft_window_size) + int(self.block_size)
                try:
                    self._draft_block_spec_info.len_data_split = split
                except Exception:  # noqa: BLE001
                    pass
                logger.info("FORMHP-DRAFT-LEN-DATA on: the draft plans on the length bounds of %d kv entries (window %d + block %d) with "
                            "the device lengths; rows shorter than the window draft early / chain / replay (FLLIPER_FORMHP_DRAFT_LEN_DATA)",
                            split, int(self.draft_window_size), int(self.block_size))
        return bool(v)

    def _draft_len_data_kernel_ok(self) -> bool:
        """§16: the marker + probe of the loaded FlashInfer prefill on the draft's attention shape and card (formhp_fi_lendata.check)."""
        if self._draft_window_attn() is not None:
            return True  # v100-1224: it reads the lengths on the card, and plans nothing
        from flliper.srt.speculative import formhp_fi_lendata as _fil

        backend = getattr(self.__dict__.get("draft_model_runner"), "attn_backend", None)
        upd = getattr(backend, "indices_updater_prefill", None)
        try:
            shape = (int(upd.num_qo_heads), int(upd.num_kv_heads), int(upd.head_dim), upd.q_data_type, upd.data_type)
        except Exception:  # noqa: BLE001
            logger.error("FORMHP-DRAFT-LEN-DATA OFF by=fi_probe_params: the draft attention backend has no FlashInfer prefill updater "
                         "(%s) -- rows shorter than the draft window stay in Python (chain_gate), as before", type(upd).__name__)
            return False
        dev = torch.device("cuda", torch.cuda.current_device())
        ok, _detail = _fil.check(dev, *shape, int(self.draft_window_size), int(self.block_size), getattr(backend, "workspace_buffer", None))
        return bool(ok)

    def _draft_chain_struct(self, batch, seq_lens_cpu_ready) -> Optional[str]:
        """Structural preconditions of a chained launch (None = all hold). 'deferred' is a per-round skip, the rest is logged once."""
        if self._solo_is_shadow:
            return "shadow rank"
        if get_tp_group().world_size != 1:
            return "TP world > 1 (the draft section has collectives before the Form B peer detach)"
        if not self._early_draft:
            return "early draft off (FLLIPER_PDFLIP_D_EARLY_DRAFT)"
        if not self.use_compact_draft_cache or self.draft_window_size is None or _compact_page(self) != 1:
            return "no compact draft cache with page size 1"
        if not self._use_triton_prepare_block:
            return "no Triton block prep"
        if seq_lens_cpu_ready is None:
            return "deferred"
        return None

    def _draft_gpu_clock(self):
        """formhp-draftclock-1029 (FORMHP-DSTEP ``draft_gpu_ms``): the draft forward's card time by a CUDA event pair, read without
        a sync rounds later; only while FORMHP-DSTEP is active (TP0) and FLLIPER_DFLASH_DRAFT_GPU_CLOCK is on (default)."""
        if _dstep.active() is None:
            return None
        from flliper.srt.speculative.formhp_round_record import active as _cxx_recording

        if _cxx_recording() is not None:
            return None  # formhp-cxxloop-1029: no timing events inside the C++ engine's recording (a capture edge, never a record)
        from flliper.srt.speculative import dflash_draft_clock as _dc_clock

        if not _dc_clock.clock_on():
            return None
        clk = self.__dict__.get("_draft_clock_obj")
        if clk is None:
            clk = self.__dict__["_draft_clock_obj"] = _dc_clock.DraftGpuClock(lambda ms: _dstep.value("draft_gpu", ms))
        return clk

    def _draft_chain_launch(
        self, host_draft, *, batch, draft_input, next_draft_input, seq_lens_cpu_ready, bonus, new_seq_lens, bs
    ) -> None:
        """End of round N: draft round N+1's block with round N's bonus and post-verify lengths (the values N+1's FutureMap resolve
        hands it, same int64 dtype), through the same ``host_draft``. Gates 1/2 on round N's exact host lengths first."""
        st = self.__dict__.get("_draft_chain")
        if st is None or not st.active or bs <= 0:
            return
        from flliper.srt.speculative import dflash_draft_chain as _dc

        why = self._draft_chain_struct(batch, seq_lens_cpu_ready)
        if why == "deferred":
            st.note_skip("deferred")
            return
        if why is not None:
            st.note_struct(why)
            return
        block = int(self.block_size)
        why = _dc.gate_launch(
            seq_lens_exact=batch.seq_lens_cpu,
            nxt_kv_lens=draft_input.nxt_kv_lens_cpu,
            bs=bs,
            block=block,
            window=self.draft_window_size,
            len_data=self._draft_len_data(),
            real_bs=_dc.real_bs(batch, bs),  # formhp-roundpad2-1110: a padded round's gates count the real rows
        )
        if why is not None:
            st.note_skip(why)
            return
        try:
            from flliper.srt.managers.pdflip_d_hostgap import split_suspended as _split_suspended

            self._ensure_draft_block_buffers(bs)
            block_ids = self._draft_block_ids_buf[:bs]
            positions_2d = self._draft_block_positions_buf[:bs]
            cache_loc_2d = self._draft_verify_out_cache_loc_buf[:bs]
            draft_tokens = self._draft_block_tokens_buf[:bs]
            prefix_lens = new_seq_lens.to(torch.int64)  # FutureMap.new_seq_lens_buf dtype (round N+1's batch.seq_lens)
            self._chain_sanitize_lens(prefix_lens, block)
            with _dstep.suspended(), _split_suspended():
                _prepare_dflash_draft_block_unchecked(
                    bonus_tokens=bonus.to(torch.int64).view(-1),  # FutureMap.output_tokens_buf dtype
                    prefix_lens=prefix_lens.view(-1),
                    req_pool_indices=batch.req_pool_indices.view(-1),
                    req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                    block_ids_out=block_ids,
                    positions_out=positions_2d,
                    cache_loc_out=cache_loc_2d,
                    mask_token_id=int(self._mask_token_id),
                )
                self._chain_sanitize_bonus(block_ids)
                draft_tokens[:, 0].copy_(block_ids[:, 0])
                _tailclock.draft("ids")
                prep = (
                    (block_ids.clone(), positions_2d.clone(), cache_loc_2d.clone())
                    if st.mode == "selftest"
                    else None
                )
                # formhp-dchain-remap-1103: the TARGET slots of every row's window, BEFORE the chained draft reads them (a rewrite
                # on another stream that lands before / inside the chained draft then shows as moved, never as a fixed input)
                twin = self._draft_chain_target_window(batch, prefix_lens, bs) if st.mode == "selftest" else None
                host_draft(
                    batch,
                    draft_input,
                    seq_lens_cpu_ready,
                    bs,
                    block_ids,
                    prefix_lens,
                    positions_2d.reshape(-1),
                    cache_loc_2d.reshape(-1),
                    cache_loc_2d,
                    draft_tokens,
                    bs * (block - 1),
                    True,
                )
            tok = _dc.ChainToken(
                fwd_seq=int(self._fwd_seq),
                bs=_dc.real_bs(batch, bs),  # formhp-roundpad2-1110: the REAL row count (the consume gate compares real counts)
                rows=_dc.batch_rows(batch.reqs),
                future_slots=_dc.real_slots(batch),
                selector_sample=self._selector_sample,
                prep=prep,
                probe=self._draft_chain_probe(batch, bs) if (st.mode == "selftest" and _dc.diag_on()) else None,
                prot=_dc.batch_prot(batch.reqs),
                twin=twin,
            )
            next_draft_input.formhp_chain_mark = tok
            st.pending = tok
            st.launched += 1
        except Exception as exc:  # noqa: BLE001 -- the old path is always there
            _cxx_rec_reraise()  # formhp-cxxloop-1029: inside a recording an error ends the recording, never a fallback switch
            logger.exception("%s chained draft failed", _dc.TAG)
            st.note_skip("error")
            st.disable(f"the chained draft raised {exc!r}")

    def _draft_chain_target_window(self, batch, prefix_lens, bs) -> Optional[torch.Tensor]:
        """formhp-dchain-remap-1103: the target ``req_to_token`` entries of every row's draft window ``[len - W, len)`` (the committed
        slots the compact rebuild maps into draft-slot space), as a device clone -- stream-ordered, no host read. Self-test only. None =
        not reachable (the comparison then excuses nothing)."""
        try:
            w = int(self.draft_window_size)
            r2t = self.model_runner.req_to_token_pool.req_to_token
            rows = batch.req_pool_indices[:bs].to(device=r2t.device, dtype=torch.int64).view(-1, 1)
            lens = prefix_lens.reshape(-1)[:bs].to(device=r2t.device, dtype=torch.int64).view(-1, 1)
            ramp = torch.arange(w, device=r2t.device, dtype=torch.int64).view(1, -1)
            cols = (lens - w).clamp(min=0) + ramp
            cols = torch.minimum(cols, torch.full_like(cols, int(r2t.shape[1]) - 1))
            return r2t[rows, cols].clone()
        except Exception:  # noqa: BLE001 -- a stub without a target pool: nothing snapshotted
            return None

    def _draft_chain_hole_rows(self, batch, bs) -> list:
        """formhp-dchain-remap-1103: the rows whose draft window holds zero-KV hole entries (draft slot 0) after the old-path draft's
        rebuild -- draft-cold by evidence, marked or not (a device radix hit on a draft-cold request's prefix carries no mark). One host
        read, on a failed self-test only. [] = not reachable."""
        try:
            drm = self.draft_model_runner
            r2t = drm.req_to_token_pool.req_to_token
            rows = batch.req_pool_indices[:bs].to(device=r2t.device, dtype=torch.int64)
            win = r2t[rows, : int(self.draft_window_size)]
            return torch.nonzero((win == 0).any(dim=1)).reshape(-1).tolist()
        except Exception:  # noqa: BLE001
            return []

    def _draft_chain_probe(self, batch, bs) -> Optional[dict]:
        """formhp-dchain-cause-1102 (FORMHP-DRAFT-CHAIN-DIFF): the draft-side inputs a draft READS besides the block prep, snapshotted
        stream-ordered with NO host read (device clones / device byte-sums; the failure's compare reads them once): the window rows of the
        draft's req_to_token (draft-slot space, 0 = the reserved hole slot), the per-row byte sum of the window's draft K (first draft
        layer), K / V byte sums of the hole slot itself (padded draft rows write their K/V there: out_cache_loc of a padded graph replay is
        zeroed), the mapper's hole / reclaim counters, whether the draft forward was a graph replay, the rows' sampling mode. Self-test mode
        only (the chain's first consumable block); None = the pool is not reachable (unit-test stub)."""
        from flliper.srt.speculative import dflash_draft_chain as _dc

        try:
            drm = self.draft_model_runner
            rows = batch.req_pool_indices[:bs].to(torch.int64)
            w = int(self.draft_window_size)
            win = drm.req_to_token_pool.req_to_token[rows, :w].clone()
            pool = drm.token_to_kv_pool
            layer = int(getattr(pool, "start_layer", 0))
            kb, vb = pool.get_key_buffer(layer), pool.get_value_buffer(layer)

            def _bytes(t):
                return t.reshape(t.shape[0], -1).contiguous().view(torch.uint8).sum(dim=1, dtype=torch.int64)

            idx = win.reshape(-1).to(torch.int64)
            kwin = _bytes(kb[idx]).view(bs, w).sum(dim=1)
            hole_k = _bytes(kb[:1]).reshape(())
            hole_v = _bytes(vb[:1]).reshape(())
            mapper = self.__dict__.get("_solo_pool_mapper")
            si = batch.sampling_info
            greedy = temps = None
            if si is not None:
                greedy = resolve_greedy_mask(bs=bs, sampling_info=si, device=win.device).detach().clone()
                temps = si.temperatures.detach().reshape(-1)[:bs].clone()
            return _dc.probe_dict(
                fwd_seq=int(self._fwd_seq),
                bs=int(bs),
                window_slots=win,
                window_k_sum=kwin,
                hole_k_sum=hole_k,
                hole_v_sum=hole_v,
                holes_total=None if mapper is None else int(getattr(mapper, "holes_read_total", 0)),
                reclaims=None if mapper is None else int(getattr(mapper, "reclaim_events", 0)),
                graph=self.__dict__.get("_draft_last_graph"),
                greedy=greedy,
                temps=temps,
            )
        except Exception:  # noqa: BLE001 -- a diagnostic; the self-test itself never depends on it
            return None

    def _chain_sanitize_bonus(self, block_ids: torch.Tensor) -> None:
        """formhp-cxxbadtok-1101: the chained draft embeds column 0 of the block (round N's bonus token). formb230p / formb230o
        died in a device-side assert (``indexSelectSmallIndex`` bf16/long, index 0xFFFFFFFF = -1, GPU core cuda-gdb) while the C++
        engine re-ran a recorded tail whose accept handed the chain a -1 bonus; a device assert kills the rank, no ``except`` sees it.
        Here, captured with the stretch (pure stream work, no host read): an id outside [0, vocab) is counted into ``_chain_bad_tok`` and
        clamped into range, so the embedding never faults. Valid ids pass bit-identical (clamp of an in-range id is the id). The count is
        read by the engine's self-test after its run (``chain_bad_tokens``): a non-zero count fails that key -- the recording produced an
        invalid token -- instead of the rank. FLLIPER_FORMHP_CHAIN_TOKEN_GUARD=0 = off."""
        if os.environ.get("FLLIPER_FORMHP_CHAIN_TOKEN_GUARD", "1").strip().lower() in ("0", "false", "off", "no"):
            return
        v = self.__dict__.get("_chain_vocab")
        if v is None:
            try:
                v = int(self.__dict__["model_runner"].model_config.vocab_size)   # the target's runner (set in __init__)
            except Exception:  # noqa: BLE001 -- no target model config (unit-test stub): nothing to bound against
                v = 0
            self._chain_vocab = v
        if v <= 0:
            return
        flag = self.__dict__.get("_chain_bad_tok")
        if flag is None or flag.device != block_ids.device:
            flag = self._chain_bad_tok = torch.zeros(1, dtype=torch.int32, device=block_ids.device)
        col = block_ids[:, 0]
        flag.add_(((col < 0) | (col >= v)).sum().to(torch.int32).view(1))
        col.clamp_(0, v - 1)

    def _chain_sanitize_lens(self, prefix_lens: torch.Tensor, block: int) -> None:
        """formhp-cxxbadtok-1101 (review): the chained draft turns round N's post-verify lengths into positions and req_to_token
        gathers (cache_loc). A length the recorded accept never wrote (garbage / a sentinel) would index out of range -> device fault, rank
        dead, like the -1 bonus. Lengths outside [1, req_to_token width - block] are counted into ``_chain_bad_tok`` and clamped in place
        (``.to(int64)`` of an int64 buffer is the buffer itself: only an invalid entry changes there); valid lengths pass unchanged."""
        if os.environ.get("FLLIPER_FORMHP_CHAIN_TOKEN_GUARD", "1").strip().lower() in ("0", "false", "off", "no"):
            return
        try:
            width = int(self.model_runner.req_to_token_pool.req_to_token.shape[1])
        except Exception:  # noqa: BLE001 -- no pool (unit-test stub)
            return
        hi = max(1, width - int(block))
        flag = self.__dict__.get("_chain_bad_tok")
        if flag is None or flag.device != prefix_lens.device:
            flag = self._chain_bad_tok = torch.zeros(1, dtype=torch.int32, device=prefix_lens.device)
        flag.add_(((prefix_lens < 1) | (prefix_lens > hi)).sum().to(torch.int32).view(1))
        prefix_lens.clamp_(1, hi)

    def chain_bad_tokens(self, reset: bool = False) -> int:
        """formhp-cxxbadtok-1101: how many invalid bonus ids the chained draft clamped since the last reset (a host read: syncs)."""
        flag = self.__dict__.get("_chain_bad_tok")
        if flag is None:
            return 0
        n = int(flag.item())
        if reset:
            flag.zero_()
        return n

    def _draft_chain_consume(self, host_draft, args) -> bool:
        """Round N+1's draft section: verify the block pre-drafted at the end of round N when gates 2/3/4 hold (the first time: the
        self-test), otherwise draft here. Returns the round's ``_early_draft``."""
        st = self.__dict__.get("_draft_chain")
        if st is None or st.mode == "off":
            return host_draft(*args)
        from flliper.srt.speculative import dflash_draft_chain as _dc

        batch, draft_input, seq_lens_cpu_ready, bs = args[0], args[1], args[2], args[3]
        tok = st.take()
        why = _dc.gate_consume(
            tok,
            draft_input=draft_input,
            reqs=batch.reqs,
            bs=_dc.real_bs(batch, bs),  # formhp-roundpad2-1110: real rows against token.bs (real), so a padded batch keeps its pre-drafted block
            fwd_seq=int(self._fwd_seq),
            early_draft=self._early_draft_eligible(seq_lens_cpu_ready, bs, draft_input),
        )
        if why is not None:
            st.note_drop(why)
            return host_draft(*args)
        if st.mode == "selftest":
            return self._draft_chain_selftest(st, tok, host_draft, args)
        st.note_hit()
        self._selector_sample = tok.selector_sample
        _dgap = _d_hostgap_meter()  # the round's draft was launched (at the end of the round before)
        if _dgap is not None:
            _dgap.mark("draft")
            _dgap.note_early_draft()
            _dgap.mark_draft_launched()
        return True

    def _draft_chain_cands(self, bs):
        c = getattr(self._draft_sampler, "candidate_out", None) if self._draft_sampler is not None else None
        return None if c is None else c[:bs]

    def _draft_chain_selftest(self, st, tok, host_draft, args) -> bool:
        """The first consumable chained block: draft the round again the old way (its result is the round's) and compare bitwise
        -- block prep (bonus / positions / verify slots), the block of every greedy row, the candidate lattice of every row."""
        from flliper.srt.speculative import dflash_draft_chain as _dc

        batch, bs = args[0], args[3]
        block_ids, positions, cache_loc_2d, draft_tokens = args[4], args[6], args[8], args[9]
        # formhp-dchain-cold-1101 (formb230p: the first test of the process ran on a bs2 round with a 220K-token DRAFT-COLD request,
        # "candidate lattice differs in rows [1]", the chain went OFF for the process): the rows of a draft-cold request read window rows that
        # hold the previous occupants' bytes / holes and move between the two drafts -- they can never compare equal and say nothing about
        # the chain. A round with ONLY such rows takes no test (the old path drafts, the test waits for a round with a warm row); the warm
        # rows of a mixed round are compared, the cold ones named
        cold = []
        try:
            from flliper.srt.managers.phase_flip_draft_bootstrap import COLD_ARMED_ATTR

            cold = [i for i, r in enumerate(batch.reqs) if getattr(r, COLD_ARMED_ATTR, False)]
        except Exception:  # noqa: BLE001 -- no phase-flip module: no cold marks
            cold = []
        # formhp-cxxnopy-1105 (230cx: "deferred: every row of this round is a draft-cold request", chain_not_armed for the whole boot --
        # COLD_ARMED_ATTR is never cleared, an agent's store-backed prefix keeps its request cold for life):
        # a draft-cold row is NOT a correctness question -- its window rows are zeros / holes, the
        # target verifies every proposed token, the cost is acceptance (phase_flip_draft_bootstrap: "Acceptance only -- answers are
        # unaffected"). So a round with only cold rows is tested like any other: the block prep (host-derived anchor, positions, verify
        # slots) is compared for EVERY row, the drafted block / lattice of the cold rows is not comparable and named. Switch
        # FLLIPER_FORMHP_CHAIN_COLD_ARM (default on; 0 = the old deferral).
        cold_arm = _cold_arm_on()
        if cold and len(cold) >= int(bs) and not cold_arm:
            if not st.__dict__.get("_cold_logged"):
                st.__dict__["_cold_logged"] = True
                logger.info("%s self-test deferred: every row of this round is a draft-cold request (rows %s) -- the test waits for a round with a "
                            "warm row; the chain stays unarmed, the old path drafts", _dc.TAG, cold)
            return host_draft(*args)
        # formhp-dchain-remap-1103 (230au and 7 more boots since 02.11.: "candidate lattice differs" on the row of a
        # request whose last prefill chunk was processed between the two drafts -- its radix dedup rewrote the window's target slots):
        # the test compares FIXED inputs only. A row whose window target slots moved since the chained draft is not one; the round takes
        # no test (the old path drafts it), the test runs again in a later round -- within the try budget, then off.
        moved = _dc.moved_rows(tok.twin, self._draft_chain_target_window(batch, args[5], bs)) if tok.twin is not None else None
        if moved:
            if st.spend_try():
                st.note_drop("selftest")
                logger.warning("%s self-test deferred (%d/%d): the window target slots of rows %s moved between the chained draft and this "
                               "round (a rewrite gate 5 did not see) -- not a fixed input; the old path drafts, the test runs in a later round",
                               _dc.TAG, st.retries, st.tries, moved)
                return host_draft(*args)
            st.note_drop("selftest")
            st.disable(f"self-test inputs moved in {st.tries + 1} round(s) (window target slots of rows {moved}); no fixed-input round to test on")
            return host_draft(*args)
        try:
            greedy = resolve_greedy_mask(bs=bs, sampling_info=batch.sampling_info, device=draft_tokens.device)
            snap = _dc.snapshot(draft_tokens, greedy, self._draft_chain_cands(bs))
            prep_now = (block_ids.clone(), positions.view(bs, -1).clone(), cache_loc_2d.clone())
        except Exception as exc:  # noqa: BLE001
            st.note_drop("selftest")
            st.disable(f"self-test snapshot raised {exc!r}")
            return host_draft(*args)
        diag = _dc.diag_on() and tok.probe is not None
        probe_now = self._draft_chain_probe(batch, bs) if diag else None  # before the old draft: what the chain's draft left behind
        early = host_draft(*args)  # the old path: this round's block either way
        probe_after = self._draft_chain_probe(batch, bs) if diag else None
        try:
            ok, detail = _dc.compare(snap, draft_tokens, self._draft_chain_cands(bs), prep_then=tok.prep, prep_now=prep_now, skip_rows=cold)
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, f"compare raised {exc!r}"
        st.note_drop("selftest")
        if ok:
            st.mode = "armed"
            logger.info("%s self-test PASSED: chained block == old-path block (%s); the chain is armed%s", _dc.TAG, detail,
                        " -- every row draft-cold: the block prep of every row compared, the cold rows' lattice is acceptance only"
                        if cold and len(cold) >= int(bs) else "")
        else:
            logger.error("%s self-test FAILED: %s", _dc.TAG, detail)
            if diag:
                try:
                    lat = ""
                    cb = self._draft_chain_cands(bs)
                    if snap.candidates is not None and cb is not None and snap.candidates.shape == cb.shape:
                        ca_c, cb_c = snap.candidates.to("cpu"), cb.detach().to("cpu")
                        rows = torch.nonzero((ca_c != cb_c).reshape(ca_c.shape[0], -1).any(dim=1)).reshape(-1).tolist()
                        lat = _dc.describe_lattice(ca_c, cb_c, rows)
                    logger.error("%s the inputs of the two drafts: %s || lattice: %s", _dc.DIAG_TAG,
                                 _dc.describe_probe(tok.probe, probe_now, probe_after), lat or "-")
                except Exception as exc:  # noqa: BLE001
                    logger.error("%s diagnosis raised %r", _dc.DIAG_TAG, exc)
            # formhp-dchain-remap-1103: a failure confined to draft-cold rows (cold mark or hole entries in the window) is retried in a
            # later round within the try budget; a warm row, a block-prep difference or a spent budget turns the chain off
            try:
                prep_eq, bad_rows = _dc.failure_rows(snap, draft_tokens, self._draft_chain_cands(bs), prep_then=tok.prep, prep_now=prep_now)
            except Exception:  # noqa: BLE001
                prep_eq, bad_rows = False, []
            cold_ev = sorted(set(cold) | set(self._draft_chain_hole_rows(batch, bs))) if prep_eq and bad_rows else []
            if cold_arm and _dc.failure_retryable(prep_eq, bad_rows, cold_ev):
                # formhp-cxxnopy-1105: the block prep is equal and EVERY differing row is draft-cold by evidence -- acceptance, never
                # bytes: armed (a warm row that differs still turns the chain off below)
                st.mode = "armed"
                logger.info("%s self-test PASSED on the warm part: block prep equal, the differing rows %s are all draft-cold (cold mark / hole "
                            "entries: %s) -- acceptance only, the target verifies every token; the chain is armed", _dc.TAG, bad_rows, cold_ev)
                return early
            if _dc.failure_retryable(prep_eq, bad_rows, cold_ev) and st.spend_try():
                logger.error("%s self-test retry %d/%d: the differing rows %s are all draft-cold (cold mark / hole entries: %s) -- the chain "
                             "stays unarmed, the test runs again in a later round", _dc.TAG, st.retries, st.tries, bad_rows, cold_ev)
                return early
            st.disable("self-test FAILED" + (f" on warm rows {sorted(set(bad_rows) - set(cold_ev))}" if bad_rows else ""))
        return early

    # formhp-pdconc-1b-1029: the extend branch of forward_batch_generation in three steps, so the Form B side read
    # (formhp_pdconc, Basalt generate.cpp:9535-9666) can run the TARGET forward on its side thread and the steps that touch the
    # draft KV / the FutureMap on the scheduler thread between two decode rounds. forward_batch_generation calls the same three
    # in the same order (the default path is unchanged).
    def _extend_note_and_capture(self, batch: ScheduleBatch) -> None:
        _ak_rt_mod.note_other_forward(self)  # formhp-adaptk-1028: the next window period is not one
        # Target prefill: capture DFlash aux hidden states for prompt tokens.
        batch.capture_hidden_mode = CaptureHiddenMode.FULL
        # qwen-uebertrag-1223 (FORMHP-DRAFT-TAIL): under the window pool only those the draft will ever look back on
        from flliper.srt.speculative import formhp_draft_tail as _dt

        _dt.note(batch, int(self.draft_window_size) if self._solo_pool_mapper is not None and self._window_pool and not self._cross_dual_capture else 0)

    def _bump_fwd_seq(self) -> None:
        """formhp-dchain-cause-1102 (note on review of dchain_cause): the forward counter of gate 3 is read-modify-written under a lock.
        All three bump sites (``forward_batch_generation``, ``forward_extend_prepare``, ``forward_extend_finish``) run on the SCHEDULER thread
        today -- a side read's target forward runs on thread B, but ``finish`` is its mailbox job (``formhp_pdconc`` ``post(lambda:
        ops.finish(...))`` -> ``pump()`` on the scheduler thread; the boot self-test of the lane names a job that ran anywhere else) -- so the
        lock is never contended; it only keeps the count exact should a caller ever move."""
        with _FWD_SEQ_LOCK:
            self._fwd_seq = self.__dict__.get("_fwd_seq", 0) + 1

    def forward_extend_prepare(self, batch: ScheduleBatch) -> None:
        """Side read, scheduler thread, before the target forward goes to the side thread: what forward_batch_generation does
        before its extend branch's target forward (the scheduler never defers an extend's lengths, so no
        ``seq_lens_cpu_ready``; the sync-free pool's owner stream is bound in :meth:`forward_extend_finish`, on the stream the
        draft prefill runs on)."""
        self._validate_phase1_sampling_support(batch)
        self._bump_fwd_seq()
        self._extend_note_and_capture(batch)

    def forward_extend_target(self, batch: ScheduleBatch) -> GenerationBatchResult:
        """The target forward of an extend (the only step a side read runs on its side thread)."""
        return self.target_worker.forward_batch_generation(batch)

    def forward_extend_finish(
        self, batch: ScheduleBatch, batch_output: GenerationBatchResult, on_publish=None, bind_owner: bool = False
    ) -> GenerationBatchResult:
        """After the target forward: publish the lengths, write the prompt's draft KV, build the next draft input."""
        if bind_owner:
            _mapper = self._solo_pool_mapper
            if _mapper is not None and _mapper.sync_free:
                _mapper.bind_owner_stream()
        # formhp-dchain-cause-1102 (FORMHP-DRAFT-CHAIN gate 3): a side read's finish writes the prompt's draft KV and runs the draft
        # mapper's translate between two decode rounds -- the draft-KV state a chained draft read at the end of round N is not the one
        # round N+1 reads. forward_batch_generation counts such a forward; this one did not, so gate 3 let the stale block through (and the
        # self-test compared it). FLLIPER_FORMHP_CHAIN_FINISH_GATE=0 = the old count.
        from flliper.srt.speculative import dflash_draft_chain as _dc_fin

        if _dc_fin.finish_gate_on():
            self._bump_fwd_seq()
        batch_output.new_seq_lens = batch.seq_lens
        if on_publish is not None:
            on_publish(batch_output.new_seq_lens)

        batch_output.next_draft_input = self.prefill_after_target(
            batch, batch_output
        )
        return batch_output

    # cxx-dauerschleife-1105 S2b (3): the RUN contract of formhp_round_run_sched (speculative/formhp_df_run.py) -- the decode round of a
    # steady greedy batch as a RUN of the C++ round engine (block prep + verify start + verify graph + window ops + tail per round,
    # rounds chained on the device), Python only at events; every refusal is named (FORMHP-CXXRUN OFF by=..) and keeps today's round
    def cxxrun_offer(self, batch: ScheduleBatch):
        from flliper.srt.speculative import formhp_df_run as _df_run

        return _df_run.offer(self, batch)

    def cxxrun_result(self, batch: ScheduleBatch, out) -> GenerationBatchResult:
        from flliper.srt.speculative import formhp_df_run as _df_run

        return _df_run.result(self, batch, out)

    def cxxrun_end(self, batch: ScheduleBatch, end):
        from flliper.srt.speculative import formhp_df_run as _df_run

        return _df_run.end(self, batch, end)

    def cxxrun_switch(self, batch: ScheduleBatch, dead, join=None):
        """S-E1 step 2: the successor composition inside a RUN (a finished row leaves, a prepared request joins): a plan or a named refusal (formhp_df_switch)."""
        from flliper.srt.speculative import formhp_df_run as _df_run

        return _df_run.switch(self, batch, dead, join)

    def cxxrun_bounds_due(self, batch: ScheduleBatch) -> bool:
        """v100-1224: a row of the running RUN is about to end it at its second checkpoint; a switch to the same rows would carry it on."""
        from flliper.srt.speculative import formhp_df_run as _df_run

        return _df_run.bounds_due(self, batch)

    def cxxrun_cancel(self, batch: ScheduleBatch) -> None:
        from flliper.srt.speculative import formhp_df_run as _df_run

        _df_run.cancel(self, batch)

    def cxxrun_boundary(self, batch: ScheduleBatch, round_no: int) -> None:
        """§14: the RUN waits at the boundary before ``round_no`` (formhp_round_run pause) -- the boundary's work (the swap commit)."""
        from flliper.srt.speculative import formhp_df_run as _df_run

        _df_run.boundary(self, batch, round_no)

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        seq_lens_cpu_ready=None,
    ) -> GenerationBatchResult:
        # upstream #33459: return_logprob is served (verify-time
        # compute_spec_v2_logprobs, see _dflash_verify_logprobs); the refusal
        # that stood here is gone. The target prefill computes its own.
        # formhp-bs32pad-1110 (package (c), FORMHP-ROUNDPAD): a decode round whose batch size lies BETWEEN two ladder rungs runs on the size of its rung (padded rows: request row 0 /
        # KV slot 0 / mamba slot 0), so the C++ round engine's keys carry the rung and no in-between size ever learns live in Python. The padded round re-enters this method with
        # ``_roundpad_busy`` set; a prerequisite or self-check failure falls back, named (FORMHP-ROUNDPAD FALLBACK why=...), to the real bs.
        from flliper.srt.speculative import formhp_roundpad as _roundpad

        _rp = _roundpad.run_padded(self, batch, on_publish, seq_lens_cpu_ready, _roundpad.worker_ladder(self))
        if _rp is not _roundpad.NOT_PADDED:
            return _rp
        self._validate_phase1_sampling_support(batch)
        # formhp-devdraft-b3-1028 (FORMHP-DRAFT-CHAIN gate 3): every forward of this worker counts; a pre-drafted block is only
        # verified by the forward right after the one that drafted it.
        self._bump_fwd_seq()
        # seq_lens_cpu_ready (FLLIPER_PDFLIP_D_DEFER_SEQ_LENS_CPU): the scheduler
        # deferred the host half of this batch's length read; batch.seq_lens_cpu
        # / seq_lens_sum are None until it is called. Idempotent. The decode
        # round calls it right before the draft prep (the first exact read);
        # the target-prefill and idle paths below call it before anything else
        # (the scheduler defers only decode batches -- this is the belt).
        if seq_lens_cpu_ready is not None and (
            batch.forward_mode.is_extend()
            or batch.is_extend_in_batch
            or batch.forward_mode.is_idle()
        ):
            seq_lens_cpu_ready()

        _mapper = self._solo_pool_mapper
        if _mapper is not None and _mapper.sync_free:
            # Sync-free window pool: this forward's stream is the one whose
            # mapper calls may skip the host reads (dflash_solo_pool).
            _mapper.bind_owner_stream()

        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            self._extend_note_and_capture(batch)
            from flliper.srt.speculative import formhp_short_read as _short_read  # nemochonk-1223: a short rest behind a cached prefix = recorded rounds

            batch_output = _short_read.forward(self, batch, self.forward_extend_target)
            return self.forward_extend_finish(batch, batch_output, on_publish)

        # Decode / target-verify stage.
        if batch.spec_info is None:
            batch.spec_info = DFlashDraftInputV2.create_idle_input(device=self.device)

        draft_input = batch.spec_info
        if not isinstance(draft_input, DFlashDraftInputV2):
            raise RuntimeError(
                "DFLASH spec-v2 expected DFlashDraftInputV2 state on the running batch."
            )

        if batch.forward_mode.is_idle():
            _ak_rt_mod.note_other_forward(self)  # formhp-adaptk-1028
            empty_ids = torch.empty((0,), dtype=torch.int64, device=self.device)
            empty_lens = torch.empty((0,), dtype=torch.int32, device=self.device)
            next_draft_input = self._make_next_draft_input_decode(
                bonus_tokens=torch.empty((0,), device=self.device, dtype=torch.int64),
                new_seq_lens=torch.empty((0,), device=self.device, dtype=torch.int64),
            )
            if on_publish is not None:
                on_publish(next_draft_input.new_seq_lens)
            return GenerationBatchResult(
                logits_output=None,
                next_token_ids=empty_ids,
                accept_lens=empty_lens,
                next_draft_input=next_draft_input,
                can_run_cuda_graph=False,
                speculative_num_draft_tokens=int(self.block_size),
                new_seq_lens=next_draft_input.new_seq_lens,
            )

        # `seq_lens` is carried over from the previous overlap iteration and may have been
        # produced on another stream.
        batch.seq_lens.record_stream(
            torch.get_device_module(self.device).current_stream()
        )

        bs = len(batch.seq_lens)
        device = self.device

        # --- 1) Draft a fixed block with the draft model.
        target_model = self.target_worker.model_runner.model
        embed_module = target_model.get_input_embeddings()
        lm_head = getattr(target_model, "lm_head", None)
        if lm_head is None:
            raise RuntimeError(
                "DFLASH requires the target model to expose an `lm_head`."
            )
        # Do NOT demand a dense `.weight` here: a GGUF target keeps the head
        # packed (qweight + GGUFEmbeddingMethod) and is sampled through its own
        # quant kernel. _resolve_lm_head_compute (called by the sampler below)
        # is the single place that decides — and rejects a head that offers
        # neither route.

        block_size = int(self.block_size)
        self._audit_mark("t0")  # DFLASH AUDIT (env-gated)
        # formhp-decodeutil-1026: DECODE-HOST-SPLIT (H58) spans + device marks of this round (dflash_host_split.py)
        _h58r = self._h58_round
        _h58r.begin()
        _dstep.begin(bs * block_size)  # formhp-dstep-1026 (FORMHP-DSTEP marks below)
        self._ensure_draft_block_buffers(bs)
        assert self._draft_block_ids_buf is not None
        assert self._draft_block_positions_buf is not None
        assert self._draft_block_tokens_buf is not None
        assert self._draft_verify_out_cache_loc_buf is not None
        assert self._draft_block_end_buf is not None
        assert self._draft_seq_lens_cpu_buf is not None

        block_ids = self._draft_block_ids_buf[:bs]
        prefix_lens = batch.seq_lens
        positions_2d = self._draft_block_positions_buf[:bs]
        verify_out_cache_loc_2d = self._draft_verify_out_cache_loc_buf[:bs]

        # cxx-dauerschleife-1105 S2b (2) §9.1: the block prep as a local function, bit-identical (the same kernels on the same buffers) --
        # the round runs it here as before; the FORMHP-CXXRUN prep recording runs it once more on the key's STATICS (it reads
        # ``batch.seq_lens`` / ``draft_input.bonus_tokens`` / ``batch.req_pool_indices`` at CALL time, so the recorder's swap reaches it)
        def _block_prep():
            _pl = batch.seq_lens
            if self._use_triton_prepare_block:
                try:
                    _prepare_dflash_draft_block_unchecked(
                        bonus_tokens=draft_input.bonus_tokens.view(-1),
                        prefix_lens=_pl.view(-1),
                        req_pool_indices=batch.req_pool_indices.view(-1),
                        req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                        block_ids_out=block_ids,
                        positions_out=positions_2d,
                        cache_loc_out=verify_out_cache_loc_2d,
                        mask_token_id=int(self._mask_token_id),
                    )
                except Exception as e:
                    _cxx_rec_reraise()  # S2b: inside the FORMHP-CXXRUN prep recording an error ends the recording, never a fallback switch
                    self._use_triton_prepare_block = False
                    logger.warning(
                        "DFLASH Triton prepare_block failed; falling back to eager path: %s",
                        e,
                    )
                    block_ids.fill_(int(self._mask_token_id))
                    block_ids[:, 0].copy_(draft_input.bonus_tokens)
                    torch.add(
                        _pl.unsqueeze(1),
                        self._block_pos_offsets,
                        out=positions_2d,
                    )
                    end_offset = _pl + block_size
                    verify_out_cache_loc = assign_extend_cache_locs_func(
                        req_pool_indices=batch.req_pool_indices,
                        req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                        start_offset=_pl,
                        end_offset=end_offset,
                        batch_size=bs,
                        draft_token_num=block_size,
                        device=device,
                    )
                    verify_out_cache_loc_2d.copy_(verify_out_cache_loc.view(bs, block_size))
            else:
                block_ids.fill_(int(self._mask_token_id))
                block_ids[:, 0].copy_(draft_input.bonus_tokens)
                torch.add(
                    _pl.unsqueeze(1),
                    self._block_pos_offsets,
                    out=positions_2d,
                )
                end_offset = _pl + block_size
                verify_out_cache_loc = assign_extend_cache_locs_func(
                    req_pool_indices=batch.req_pool_indices,
                    req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                    start_offset=_pl,
                    end_offset=end_offset,
                    batch_size=bs,
                    draft_token_num=block_size,
                    device=device,
                )
                verify_out_cache_loc_2d.copy_(verify_out_cache_loc.view(bs, block_size))

        _block_prep()

        self._audit_mark("prep")  # DFLASH AUDIT (env-gated)
        # FLLIPER_DFLASH_PLAN_SYNC_FREE: every rank runs the target verify, so
        # every rank (solo shadows included) prebuilds its index here, ahead
        # of the draft. None -> the verify plans the old way.
        dcp_verify_prebuilt = (
            self._dcp_verify_prebuild(batch, draft_input)
            if self._plan_sync_free
            else None
        )
        # cxx-dauerschleife-1105 §13 (230cy: by=dcp_prebuild on every round -- the pdflip form's profile defaults PLAN_SYNC_FREE on, but
        # the prebuild exists only with the weighted uneven-DCP verify split; without it it is None and the verify plans as recorded):
        # the RUN refuses only a round that really had a prebuilt index
        self.__dict__["_cxxrun_dcp"] = dcp_verify_prebuilt is not None
        # positions + verify cache locs are pure functions of batch state and
        # are needed on EVERY rank for the target verify below (identical bytes
        # on all ranks), so compute them outside the host-only draft region.
        positions = positions_2d.reshape(-1)
        verify_out_cache_loc = verify_out_cache_loc_2d.reshape(-1)

        draft_tokens = self._draft_block_tokens_buf[:bs]
        draft_tokens[:, 0].copy_(block_ids[:, 0])

        # Number of hidden-state rows the draft samples this round. Pure
        # function of rank-uniform state (bs, block_size), so the solo shadows
        # can size the broadcast buffer without hearing from the host.
        num_sample_tokens = bs * (int(self.block_size) - 1)
        _early_draft = False  # formhp-hostrunde2-1027: set by the host branch below; the verify's belt wait reads it

        # formhp-devdraft-b3-1028 (FORMHP-DRAFT-CHAIN, speculative/dflash_draft_chain.py): the HOST / split draft of one round as a
        # local function -- the round below runs it for itself, and the end of the round runs the very same code for round N+1
        # (``chain=True``: round N's bonus + post-verify lengths in place of N+1's FutureMap resolve, the early-draft window lengths,
        # no wait, the instruments suspended). Returns the round's ``_early_draft``.
        def _host_draft(
            batch,
            draft_input,
            seq_lens_cpu_ready,
            bs,
            block_ids,
            prefix_lens,
            positions,
            verify_out_cache_loc,
            verify_out_cache_loc_2d,
            draft_tokens,
            num_sample_tokens,
            chain=False,
        ):
            # HOST / split path: draft-block forward + greedy sampling.
            # Under solo this is the same vocab-parallel embedding call the
            # split path makes: the shadows join its all_reduce (see above),
            # so no unsharded embed table is needed on the host.
            noise_embedding = embed_module(block_ids)
            self._audit_mark("embed")  # DFLASH AUDIT (env-gated)
            input_embeds = noise_embedding.view(-1, noise_embedding.shape[-1])

            # FLLIPER_PDFLIP_D_DEFER_REBUILD (stage 2 of the deferred read, needs
            # FLLIPER_PDFLIP_D_DEFER_SEQ_LENS_CPU): in the compact sync-free window
            # pool the row rebuild below only needs a WIDTH, and the compact
            # envelope of the reservation bound is one (>= every exact compact
            # length, dflash_solo_pool.rebuild_window_rows_sync_free writes only
            # [0, lengths[b]) per row). So the whole device part of the draft
            # prep is queued before the host waits; the exact host lengths the
            # draft PLAN needs are read right after it.
            _defer_rebuild = (
                seq_lens_cpu_ready is not None
                and getattr(self, "_defer_rebuild", False)
                and self.use_compact_draft_cache
                and not (
                    self._use_triton_compact_rebuild and self._solo_pool_mapper is None
                )
                and self._solo_pool_mapper is not None
                and self._solo_pool_mapper.sync_free
                and draft_input.nxt_kv_lens_cpu is not None
            )
            # FLLIPER_PDFLIP_D_EARLY_DRAFT (stage 3, needs the deferred read): with
            # page size 1 the exact compact length is min(len, window); when
            # every row's host LOWER bound (the committed length the batch
            # carried before the resolve) is >= the window, it is the window
            # itself -- known without round N's lengths. The draft is then
            # planned from exactly the values the waited path computes and
            # launched before the wait; the wait is the verify's belt below.
            # formhp-devdraft-b3-1028: a chained draft (``chain``) is early by its launch gate (every exact length of round N >= the
            # window); the parenthesised conditions are _early_draft_eligible's (the chain's consume gate 2), kept literally equal.
            _early_draft = bool(
                chain
                or (
                    self._early_draft
                    and seq_lens_cpu_ready is not None
                    and self.use_compact_draft_cache
                    and _early_draft_window_exact(
                        seq_lens_cpu_ready,
                        bs,
                        self.draft_window_size,
                        _compact_page(self),  # formhp-hostrunde2-1027: 1 on Form B's FlashInfer draft
                        draft_input.nxt_kv_lens_cpu,
                        len_data=self._draft_len_data(),
                    )
                )
            )
            if seq_lens_cpu_ready is not None and not _defer_rebuild:
                # FLLIPER_PDFLIP_D_DEFER_SEQ_LENS_CPU: the block prep, the DCP
                # prebuild (sized by the reservation bound, see
                # _dcp_verify_prebuild) and the embedding with its all_reduce
                # are queued; the draft prep below is the first exact read.
                if not _early_draft:
                    _dstep.mark("d_prep")
                    _prewait.run()  # formhp-hostrunde-1027: host work that needs nothing of round N, while the card finishes it
                    _dstep.mark("d_pw")
                    seq_lens_cpu_ready()
                    _dstep.mark("d_wait")
                    _prewait.run_post()  # formhp-bs1-1027: round N's graph is done -- the next COMMIT part's CPU rows copy beside the pre-replay stretch
            # formhp-rundenaufwand-1027: from here to the verify launch the card waits for this thread
            # (formhp_round_gate: background Python waits between its units)
            _round_gate.enter()
            seq_lens_cpu = self._draft_seq_lens_cpu_buf[:bs]
            # FLLIPER_DFLASH_PLAN_SYNC_FREE: True only when seq_lens_cpu below
            # is the device length itself (published mirror, page_size 1,
            # compact window) -- the one case in which the draft plan may
            # schedule from it. An upper bound is NOT enough there (FA2 lays
            # its split output out by the device length).
            draft_host_lens_exact = False
            _hole_buf = None  # FLLIPER_DFLASH_WINDOW_HOLE_MASK, staged below
            _rt_block_end = False  # formhp-pkgb-1027: block_end already written by the fused compact launch
            _rt_suffix_start = None
            if self.use_compact_draft_cache:
                # Rebuild the draft-local sliding-window view from committed target state.
                # formhp-pkgb-1027: compact lengths + suffix start + block end as ONE launch (formhp_round_tail);
                # None -> the same chain as before.
                _rtc = (
                    _rt.compact_lens(
                        prefix_lens,
                        window=int(self.draft_window_size),
                        page=_compact_page(self),
                        block=block_size,
                        block_end_out=self._draft_block_end_buf[:bs],
                    )
                    if _rt is not None and self.draft_window_size is not None
                    else None
                )
                if _rtc is not None:
                    draft_prefix_lens, _rt_suffix_start = _rtc
                    _rt_block_end = True
                else:
                    draft_prefix_lens = self._compute_compact_draft_seq_lens(prefix_lens)
                # #31468: host planning bound without a device sync; backends
                # consume seq_lens_cpu as a safe upper bound (same contract as
                # the non-compact branch below). The mirror resolved by
                # overlap_utils.resolve_seq_lens_cpu is exact, so with
                # page_size == 1 this is the exact compact length.
                if _defer_rebuild:
                    # Stage 2: the envelope of the reservation bound, for the
                    # rebuild WIDTH only; overwritten with the exact lengths
                    # after the wait below, before anything plans with it.
                    self._compute_compact_draft_seq_lens_host(
                        draft_input.nxt_kv_lens_cpu, out=seq_lens_cpu
                    )
                elif _early_draft:
                    # Stage 3: every exact compact length is the window.
                    seq_lens_cpu.fill_(int(self.draft_window_size))
                    draft_host_lens_exact = self._compact_draft_host_lens_exact()
                    _d_hostgap_split_mark("lens")
                elif batch.seq_lens_cpu is not None:
                    # formhp-dstep-1026: exact also under a paged KV (see
                    # _compact_draft_lens_from_mirror).
                    draft_host_lens_exact = self._compact_draft_lens_from_mirror(
                        batch.seq_lens_cpu, out=seq_lens_cpu
                    )
                elif draft_input.nxt_kv_lens_cpu is not None:
                    self._compute_compact_draft_seq_lens_host(
                        draft_input.nxt_kv_lens_cpu, out=seq_lens_cpu
                    )
                else:
                    # Last resort: the legacy blocking D2H copy.
                    seq_lens_cpu.copy_(
                        draft_prefix_lens.to(device="cpu", dtype=torch.int32)
                    )

                if _rt_suffix_start is not None:
                    suffix_start = _rt_suffix_start
                else:
                    suffix_start = prefix_lens.to(torch.int64) - draft_prefix_lens.to(
                        torch.int64
                    )
                block_loc = verify_out_cache_loc
                if self._use_triton_compact_rebuild and self._solo_pool_mapper is None:
                    # #31468: one pass, fixed grid, no host reads: row
                    # [0, prefix) = committed target suffix window,
                    # [prefix, prefix + block) = this round's verify slots.
                    rebuild_compact_draft_req_to_token_func(
                        draft_req_to_token=self.draft_model_runner.req_to_token_pool.req_to_token,
                        target_req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                        req_pool_indices=batch.req_pool_indices,
                        suffix_start=suffix_start,
                        draft_prefix_lens=draft_prefix_lens,
                        verify_out_cache_loc_2d=verify_out_cache_loc_2d,
                        batch_size=bs,
                        block_size=block_size,
                    )
                elif (
                    self._solo_pool_mapper is not None
                    and self._solo_pool_mapper.sync_free
                ):
                    # Window pool, FLLIPER_DFLASH_WINDOW_POOL_SYNC_FREE=1: the
                    # same draft rows as the branch below, without its host
                    # reads (lengths.max().item(), the boolean compaction and
                    # the mapper's counts). Width = the host bound seq_lens_cpu
                    # the backends plan with (>= every device length).
                    from flliper.srt.speculative.dflash_solo_pool import (
                        rebuild_window_rows_sync_free,
                        window_rebuild_width,
                    )

                    mapper = self._solo_pool_mapper
                    # formhp-draft-window-width-1130 (407): ONE width for the clear, the rebuild and the native tail gather -- the
                    # cap of the host bound under the lengths-as-data plan (the round's recording is replayed for requests of every
                    # length; the bound of the request that records must not be baked into it), else the host bound as before.
                    _wb = (
                        window_rebuild_width(
                            int(seq_lens_cpu.max()), _compact_bound_cap(self), bool(self._draft_len_data())
                        )
                        if bs > 0
                        else 0
                    )
                    # formhp-drafter-1029: a DECODE round -- its rows are the live windows for the reclaim (begin_decode_round)
                    getattr(mapper, "begin_decode_round", mapper.begin_round)()
                    # formhp-tailgather-1028: the clear + rebuild below as ONE native launch (formhp_round_tail,
                    # FLLIPER_FORMHP_ROUNDTAIL_TAILGATHER); None -> the two eager calls (verbatim), nothing touched.
                    # Width = the same host bound seq_lens_cpu the eager calls take.
                    _tg = (
                        _rt.tail_gather(
                            mapper,
                            self.model_runner.req_to_token_pool.req_to_token,
                            self.draft_model_runner.req_to_token_pool.req_to_token,
                            batch.req_pool_indices,
                            suffix_start,
                            draft_prefix_lens,
                            _wb,
                            lookback=int(self.draft_window_size),
                            return_holes=self._window_hole_mask,
                        )
                        if _rt is not None
                        else None
                    )
                    if _tg is not None:
                        _holes = _tg[0]
                    else:
                        # Per request (review RISK 27b-ddeath2-1023): only the
                        # marks of THIS batch's windows; prefilled-but-not-yet-
                        # decoding requests keep theirs.
                        mapper.clear_window_tail_for_rows(
                            self.model_runner.req_to_token_pool.req_to_token,
                            batch.req_pool_indices,
                            suffix_start,
                            draft_prefix_lens,
                            _wb,
                            lookback=int(self.draft_window_size),
                        )
                        _holes = rebuild_window_rows_sync_free(
                            mapper=mapper,
                            target_req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                            draft_req_to_token=self.draft_model_runner.req_to_token_pool.req_to_token,
                            req_pool_indices=batch.req_pool_indices,
                            start=suffix_start,
                            lengths=draft_prefix_lens,
                            max_len=_wb,
                            return_holes=self._window_hole_mask,
                        )
                    if self._window_hole_mask:
                        _hole_buf = self._stage_window_hole_counts(
                            _holes, draft_prefix_lens, block_size, bs
                        )
                    # formhp-pkgb-1027: the sync-free translate as one launch (formhp_round_tail); None -> the mapper's call
                    block_loc = (
                        _rt.translate_write(mapper, verify_out_cache_loc) if _rt is not None else None
                    )
                    if block_loc is None:
                        block_loc = mapper.translate_write(verify_out_cache_loc)
                    block_end = self._draft_block_end_buf[:bs]
                    if not _rt_block_end:
                        torch.add(draft_prefix_lens, block_size, out=block_end)
                    assign_req_to_token_pool_func(
                        batch.req_pool_indices,
                        self.draft_model_runner.req_to_token_pool.req_to_token,
                        draft_prefix_lens,
                        block_end,
                        block_loc,
                        bs,
                    )
                    if _defer_rebuild:
                        # The device part of the draft prep is queued; now the
                        # host waits for round N's lengths and takes the exact
                        # compact mirror the draft plan reads (the same two
                        # calls the non-deferred branch above makes).
                        if _early_draft:
                            # Stage 3: no wait -- the exact compact length of
                            # every row is the window (see _early_draft).
                            seq_lens_cpu.fill_(int(self.draft_window_size))
                            draft_host_lens_exact = self._compact_draft_host_lens_exact()
                        else:
                            _dstep.mark("d_prep")
                            _prewait.run()  # formhp-hostrunde-1027 (see the first wait site)
                            _dstep.mark("d_pw")
                            seq_lens_cpu_ready()
                            _dstep.mark("d_wait")
                            _prewait.run_post()  # formhp-bs1-1027 (see the first wait site)
                            # formhp-dstep-1026: exact also under a paged KV
                            # (see _compact_draft_lens_from_mirror).
                            draft_host_lens_exact = self._compact_draft_lens_from_mirror(
                                batch.seq_lens_cpu, out=seq_lens_cpu
                            )
                        _d_hostgap_split_mark("lens")
                else:
                    suffix_cache_loc = self._gather_req_to_token_segments(
                        req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                        req_pool_indices=batch.req_pool_indices,
                        start=suffix_start,
                        lengths=draft_prefix_lens,
                    )
                    if self._solo_pool_mapper is not None:
                        # window pool: the draft rows live in draft-slot space;
                        # unmapped prefix rows read the zero-KV hole slot.
                        mapper = self._solo_pool_mapper
                        # formhp-drafter-1029: a DECODE round -- its rows are the live windows for the reclaim (begin_decode_round)
                        getattr(mapper, "begin_decode_round", mapper.begin_round)()
                        # Per request (review RISK 27b-ddeath2-1023): the
                        # request rows of this batch's windows (+ the rows
                        # that slid out since the prefill marked them).
                        mapper.clear_window_tail_for_rows(
                            self.model_runner.req_to_token_pool.req_to_token,
                            batch.req_pool_indices,
                            suffix_start,
                            draft_prefix_lens,
                            int(draft_prefix_lens.max().item()),
                            lookback=int(self.draft_window_size),
                        )
                        suffix_cache_loc = mapper.translate_read(suffix_cache_loc)
                        block_loc = mapper.translate_write(verify_out_cache_loc)
                    assign_req_to_token_pool_func(
                        batch.req_pool_indices,
                        self.draft_model_runner.req_to_token_pool.req_to_token,
                        torch.zeros_like(draft_prefix_lens),
                        draft_prefix_lens,
                        suffix_cache_loc,
                        bs,
                    )

                    block_end = self._draft_block_end_buf[:bs]
                    if not _rt_block_end:
                        torch.add(draft_prefix_lens, block_size, out=block_end)
                    assign_req_to_token_pool_func(
                        batch.req_pool_indices,
                        self.draft_model_runner.req_to_token_pool.req_to_token,
                        draft_prefix_lens,
                        block_end,
                        block_loc,
                        bs,
                    )
                draft_seq_lens = draft_prefix_lens
                draft_seq_lens_sum = int(seq_lens_cpu.sum().item())
                draft_out_cache_loc = block_loc
            else:
                # Non-windowed path uses the shared overallocated mapping directly.
                # Backend planning only needs a safe upper bound for the committed
                # prefix lengths, not the full allocator reservation length.
                draft_seq_lens = prefix_lens
                if batch.seq_lens_cpu is not None:
                    # Host bound = committed prefix + one verify block.
                    seq_lens_cpu.copy_(batch.seq_lens_cpu)
                    seq_lens_cpu.add_(block_size)
                    draft_seq_lens_sum = int(seq_lens_cpu.sum())
                elif draft_input.nxt_kv_lens_cpu is not None:
                    # GPU-only backend: reserved is a safe over-estimate.
                    seq_lens_cpu.copy_(draft_input.nxt_kv_lens_cpu)
                    draft_seq_lens_sum = int(draft_input.nxt_kv_lens_sum)
                else:
                    seq_lens_cpu.copy_(prefix_lens.to("cpu", dtype=torch.int32))
                    draft_seq_lens_sum = int(prefix_lens.sum().item())

                draft_out_cache_loc = verify_out_cache_loc
                if self._solo_pool_mapper is not None:
                    # Task D (small solo pool): rebuild the draft's PRIVATE
                    # req_to_token rows in draft-slot space and translate
                    # this round's block cache locs; the draft forward (incl.
                    # its graphs) never sees a global slot id.
                    draft_out_cache_loc = self._solo_pool_prepare_decode(
                        batch, prefix_lens, verify_out_cache_loc, bs
                    )

            def _draft_forward_batch():
                return ForwardBatch(
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    batch_size=bs,
                    input_ids=block_ids.flatten(),
                    req_pool_indices=batch.req_pool_indices,
                    seq_lens=draft_seq_lens,
                    out_cache_loc=draft_out_cache_loc,
                    seq_lens_sum=draft_seq_lens_sum,
                    seq_lens_cpu=seq_lens_cpu,
                    positions=positions,
                    input_embeds=input_embeds,
                    spec_algorithm=SpeculativeAlgorithm.DFLASH,
                    spec_info=self._draft_block_spec_info,
                    capture_hidden_mode=CaptureHiddenMode.NULL,
                )

            forward_batch = _draft_forward_batch()

            if self.selector is not None:
                # DFlash2 (upstream #35371): the candidate selector replaces the
                # greedy head argmax; a sampling round keeps (candidate_ids, q)
                # for the verify's accept.  Staged before the replay because the
                # in-graph sample consumes it.
                self._selector_sample = None
                if self._draft_sampler is not None:
                    self._draft_sampler.stage_sampling_params(
                        bs=bs, sampling_info=batch.sampling_info
                    )
            # FLLIPER_DFLASH_PLAN_SYNC_FREE: the flag lives on the shared draft
            # block spec info, so it is raised for exactly this forward and
            # lowered again whatever happens inside it.
            self._draft_block_spec_info.host_lens_exact = draft_host_lens_exact
            _d_hostgap_split_mark("fb")
            _dstep.mark("d_build")
            _dclock = self._draft_gpu_clock()  # formhp-draftclock-1029: events around the draft forward + selection
            if _dclock is not None:
                _dclock.start()
            # formhp-devdraft-b2-1028 (FORMHP-DRAFT-PLAN-SKIP): once per process, the self-test's probe forward runs first; the forward
            # below is the round's (old path) result either way.
            _ps_ids = self._draft_plan_skip_probe_ids(batch, draft_host_lens_exact, _hole_buf)
            if _ps_ids and _cxx_recording_now():
                _ps_ids = None  # formhp-cxxloop-1029: the one-time probe forward runs on a real round, never inside a recording
            _ps_snap = None
            try:
                with torch.inference_mode():
                    if _ps_ids:
                        _ps_snap = self._draft_plan_skip_probe(_draft_forward_batch, _ps_ids, bs)
                    draft_out = self.draft_model_runner.forward(forward_batch)
                    self._draft_last_graph = bool(draft_out.can_run_graph)  # FORMHP-DRAFT-CHAIN-DIFF: read by the self-test's probe
                    if _ps_snap is not None:
                        self._draft_plan_skip_judge(_ps_snap, draft_out, bs, _ps_ids)
            finally:
                self._draft_block_spec_info.host_lens_exact = False
                if _hole_buf is not None:
                    # Stream-ordered after the draft forward: any other forward
                    # through this backend sees zero counts (the identity).
                    _hole_buf.zero_()
            _dgap = _d_hostgap_meter()  # #DGAP (FLLIPER_PDFLIP_D_HOSTGAP)
            if _dgap is not None and not chain:  # formhp-devdraft-b3-1028: a chained draft is no round's own launch
                _dgap.mark("draft")
                if _early_draft:
                    _dgap.note_early_draft()
                _dgap.mark_draft_launched()
            self._audit_mark("draft_fwd")  # DFLASH AUDIT (env-gated)
            _dstep.mark("d_fwd")
            draft_logits_output = draft_out.logits_output

            if (
                self._draft_sampler is not None
                and draft_out.can_run_graph
                and (not self._spec_solo_active or self._solo_selector_folded)
            ):
                # Graph-folded greedy head. Not taken under solo (the solo
                # sampling reduction is a TP collective and must stay eager,
                # outside the replayed region, so the shadows can join it) --
                # except on the Form B solo host with a host-only vocabulary
                # (formhp-dstep-1026, _solo_selector_fold_ok): no shadow joins
                # anything there, the selector folds into the draft graph.
                draft_next = self._draft_sampler.out[
                    : bs * (int(self.block_size) - 1)
                ].view(bs, int(self.block_size) - 1)
                if self.selector is not None and not _is_all_greedy(batch.sampling_info):
                    self._selector_sample = (
                        self._draft_sampler.candidate_out[:bs],
                        self._draft_sampler.q_out[:bs],
                    )
            elif self.selector is not None:
                if self._spec_solo_active:
                    # 19.09. (xsn388) solo HOST with the DFlash2 selector: the
                    # lattice and the sample are rank-local (the host's own
                    # draft codebooks), but `compute_candidates` all-gathers
                    # every rank's lm_head-shard top-k -- so the shadows need
                    # the predicted hidden rows first (the same broadcast the
                    # greedy solo path makes), then they join the two gathers
                    # (`shadow_join_candidate_gather`), and a sampling round's
                    # (candidate_ids, q) reaches them by one more broadcast.
                    _dh = draft_logits_output.hidden_states
                    if _dh is None:
                        raise RuntimeError("DFLASH selector draft returned no hidden states.")
                    _dh = _dh.view(bs, int(self.block_size), -1)
                    self._solo_broadcast_draft_hidden(
                        num_sample_tokens, _dh[:, 1:, :].reshape(-1, _dh.shape[-1])
                    )
                    self._audit_mark("hs_bcast")  # DFLASH AUDIT (env-gated)
                draft_next = self._propose_selector_block(
                    draft_logits_output=draft_logits_output,
                    bs=bs,
                    lm_head=lm_head,
                    anchor_token_ids=block_ids[:, 0],
                    sampling_info=batch.sampling_info,
                )
                if self._spec_solo_active:
                    self._solo_broadcast_selector_sample(bs, batch.sampling_info)
            else:
                draft_hidden = draft_logits_output.hidden_states
                if draft_hidden is None:
                    raise RuntimeError(
                        "DFLASH draft model returned no hidden states."
                    )
                draft_hidden = draft_hidden.view(bs, int(self.block_size), -1)
                sample_hs = draft_hidden[:, 1:, :].reshape(-1, draft_hidden.shape[-1])
                if self._spec_solo_active:
                    # Solo host: publish the trunk's hidden states (EAGER —
                    # the graph replay above has already returned) and then run
                    # the SAME vocab-parallel greedy reduction the split path
                    # uses. Each rank contributes the argmax over its own
                    # lm_head shard; the reduction picks the global winner.
                    sample_hs = self._solo_broadcast_draft_hidden(
                        num_sample_tokens, sample_hs
                    )
                self._audit_mark("hs_bcast")  # DFLASH AUDIT (env-gated)
                draft_next = self._greedy_sample_from_vocab_parallel_head(
                    hidden_states=sample_hs,
                    lm_head=lm_head,
                ).view(bs, int(self.block_size) - 1)
            self._audit_mark("greedy")  # DFLASH AUDIT (env-gated)
            _dstep.mark("d_sel")
            if _dclock is not None:
                _dclock.stop()

            draft_tokens[:, 1:].copy_(draft_next)
            if self._spec_solo_active:
                # Solo host: publish the drafted block to the shadow ranks
                # (one broadcast per round, eager, never inside capture).
                self._solo_broadcast_draft_block(draft_tokens)
            self._audit_mark("blk_bcast")  # DFLASH AUDIT (env-gated)
            return _early_draft

        if self._solo_is_shadow and self._solo_vocab_local:
            # Shadow rank with a host-only vocabulary (Form B): no draft forward and no vocab to contribute, so there is
            # no embed all-reduce / hidden broadcast / greedy or candidate gather to join. The per-round draft-block
            # broadcast stays (the shadow's scheduler mirror still needs the token ids until the peers detach).
            self._solo_broadcast_draft_block(draft_tokens)
            self._audit_mark("blk_bcast")  # DFLASH AUDIT (env-gated)
        elif self._solo_is_shadow:
            # Shadow rank: runs NO draft forward, but is a vocab-shard logit
            # provider for the host's draft sampling. It must therefore join,
            # in this exact order, every collective the host issues below:
            #   1. the vocab-parallel embedding all_reduce (block_ids are
            #      already rank-uniform — filled + seeded above on every rank),
            #   2. the host's hidden-state broadcast,
            #   3. the vocab-parallel greedy reduction over its own lm_head
            #      shard (result discarded here; the host's block is
            #      authoritative),
            #   4. the per-round draft-block broadcast, which remains the
            #      single source of truth for the proposed token ids.
            embed_module(block_ids)
            self._audit_mark("embed")  # DFLASH AUDIT (env-gated)
            recv_hs = self._solo_broadcast_draft_hidden(num_sample_tokens, None)
            self._audit_mark("hs_bcast")  # DFLASH AUDIT (env-gated)
            if self.selector is not None:
                # 19.09. (xsn388): the host runs the DFlash2 selector; this
                # shadow joins its `compute_candidates` all-gathers with its
                # own lm_head shard (3a) and, on a sampling round, receives
                # the host's (candidate_ids, q) for the verify's accept (3b).
                from flliper.srt.models.dflash import shadow_join_candidate_gather

                self._selector_sample = None
                shadow_join_candidate_gather(lm_head, recv_hs, int(self.selector.top_k))
                self._audit_mark("greedy")  # DFLASH AUDIT (env-gated)
                self._solo_broadcast_selector_sample(bs, batch.sampling_info)
            else:
                self._greedy_sample_from_vocab_parallel_head(
                    hidden_states=recv_hs,
                    lm_head=lm_head,
                )
                self._audit_mark("greedy")  # DFLASH AUDIT (env-gated)
            # Column 0 (the seeded bonus) is already rank-consistent.
            self._solo_broadcast_draft_block(draft_tokens)
            self._audit_mark("blk_bcast")  # DFLASH AUDIT (env-gated)
        else:
            # HOST / split path: draft-block forward + greedy sampling (_host_draft above). formhp-devdraft-b3-1028: a block
            # pre-drafted for this round at the end of the previous one is verified when every gate holds; otherwise (or with
            # FLLIPER_FORMHP_DRAFT_CHAIN=0) the round drafts here as before.
            _early_draft = self._draft_chain_consume(
                _host_draft,
                (
                    batch,
                    draft_input,
                    seq_lens_cpu_ready,
                    bs,
                    block_ids,
                    prefix_lens,
                    positions,
                    verify_out_cache_loc,
                    verify_out_cache_loc_2d,
                    draft_tokens,
                    num_sample_tokens,
                ),
            )

        _h58r.draft_end()
        _dstep.mark("d_blk")
        _round_gate.enter()  # idempotent belt: shadow / early-draft rounds reach the verify without the draft prep above

        # --- 2) Target verify.
        # TARGET_VERIFY uses standard causal masking; custom masks are unnecessary here.
        custom_mask = None
        sampling_info = batch.sampling_info

        def _verify_prep(rebuild_track=True):
            """The verify input + forward batch (+ graph load / attention metadata). Reads round N's exact host lengths at one place,
            the host bound below; without them (an early prep, FORMHP-VPREP-EARLY) it takes the reservation bound. ``rebuild_track``
            False (S2b: the FORMHP-CXXRUN prep recording only): the mamba track indices are not rebuilt from the requests (a host list
            -> H2D, never recordable); the recording reads the key's static of them (constant in a RUN, which never crosses a track
            interval: formhp_df_run gates the run before the boundary)."""
            verify_input_ids = draft_tokens.reshape(-1)
            verify_input = DFlashVerifyInput(
                draft_token=verify_input_ids,
                positions=positions,
                draft_token_num=int(self.block_size),
                custom_mask=custom_mask,
                capture_hidden_mode=CaptureHiddenMode.FULL,
                dcp_verify_prebuilt=dcp_verify_prebuilt,
            )

            batch.out_cache_loc = verify_out_cache_loc

            # upstream 44fd17b696 (the hunk the fork had not ported; the
            # post-verify-lengths half is #37818 above): the decode batch's mamba
            # track fields are None after any filter/merge and spec batches skip
            # the refresh in prepare_for_decode, so rebuild the track indices from
            # the requests (and clear the stale mask/seqlens) BEFORE the verify
            # ForwardBatch snapshots them and before the post-verify commit reads
            # them. Without it the GPU wrote no track while the scheduler still
            # recorded the grid anchor (mamba_last_track_seqlen). Inert unless
            # enable_mamba_extra_buffer (checked inside the helper).
            if rebuild_track:
                prepare_mamba_track_for_verify(batch)

            seq_lens_pre_verify = (
                batch.seq_lens.clone() if self._need_mamba_verify_commit else None
            )
            seq_lens_cpu_backup = batch.seq_lens_cpu
            seq_lens_sum_backup = batch.seq_lens_sum
            if seq_lens_cpu_backup is not None:
                # Verify host bound = committed prefix + one verify block (matches draft).
                verify_host_seq_lens = seq_lens_cpu_backup + block_size
                batch.seq_lens_cpu = verify_host_seq_lens
                batch.seq_lens_sum = int(verify_host_seq_lens.sum())
            elif draft_input.nxt_kv_lens_cpu is not None:
                batch.seq_lens_cpu = draft_input.nxt_kv_lens_cpu
                batch.seq_lens_sum = int(draft_input.nxt_kv_lens_sum)

            verify_forward_batch, can_graph = verify_input.prepare_for_verify(
                batch, self.target_worker
            )
            batch.seq_lens_cpu = seq_lens_cpu_backup
            batch.seq_lens_sum = seq_lens_sum_backup
            return verify_input, verify_forward_batch, seq_lens_pre_verify, bool(can_graph)

        # (moved, review 17.09.): the ranks' draft blocks differ
        # (5090 sm_120 vs 3080 sm_86 in the REPLICATED selector math, TP1==TP2
        # != TP0); rank 0's block has to be the one every rank VERIFIES and
        # writes KV for -- syncing after the verify left ranks 1/2 with
        # target/draft KV of a block they then discarded.
        # formhp-devdraft-vprep-1028: ONCE per round, ahead of the prep (a self-test round prepares twice; a collective must not
        # run twice), and ahead of the length wait (it needs only the drafted block).
        self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, draft_tokens)

        def _prep_marks():
            _d_hostgap_split_mark("vprep")
            _h58r.vprep_end()
            _dstep.mark("v_prep")
            self._audit_mark("verify_prep")  # DFLASH AUDIT (env-gated)

        # formhp-devdraft-vprep-1028 (FORMHP-VPREP-EARLY, speculative/dflash_vprep_early.py): in an early-draft round the prep runs
        # BEFORE the length wait with the reservation bound; after the wait the exact host values go where the old order put them.
        def _length_wait():
            if seq_lens_cpu_ready is not None:
                # Idempotent belt (the solo-shadow branch above has no draft prep):
                # the verify's host bound below reads the exact mirror.
                if _early_draft:
                    # formhp-hostrunde2-1027: an early-draft round waits HERE (the draft is queued behind round N already):
                    # the prewait hooks and the wait marks move with it
                    _prewait.run()
                    _dstep.mark("d_pw")
                    seq_lens_cpu_ready()
                    _dstep.mark("d_wait")
                    _prewait.run_post()  # formhp-bs1-1027 (see the first wait site)
                else:
                    seq_lens_cpu_ready()

        from flliper.srt.speculative import dflash_vprep_early as _vpe_mod

        _vp = _vpe_mod.staged_prep(
            state=self._vprep_early_state(),
            eligible=bool(
                seq_lens_cpu_ready is not None
                and _early_draft
                and draft_input.nxt_kv_lens_cpu is not None
                and batch.seq_lens_cpu is None
                and not getattr(batch, "has_grammar", False)
            ),
            prep=_verify_prep,
            marks=_prep_marks,
            wait=_length_wait,
            exact_lens=lambda: batch.seq_lens_cpu,
            runner=self.target_worker.model_runner.decode_cuda_graph_runner,
            block_size=block_size,
            bs=bs,
        )
        verify_input, verify_forward_batch, seq_lens_pre_verify, _vp_graph = _vp

        # upstream #30096 / #31488: a grammar's masks need the block's draft
        # tokens on the host; only a grammar batch pays this D2H.
        grammar_draft = self._grammar_draft(batch, draft_tokens)

        # formhp-hostlayer-1026: the round's PLE rows go to the pread workers
        # before the launch (the verify graph's gate waits for them on the
        # prefetch stream; un-armed, every row faulted in through HMM).
        ple_stage = _ple_verify_stage_begin(
            self.target_worker.model_runner, batch, verify_input
        )
        _dstep.mark("v_ple")
        # formhp-adaptk-1028 (FORMHP-ADAPTIVE-K, speculative/formhp_adaptive_k_rt.py): the verify width per seat -- rows >= w_s of
        # seat s are masked out of the Form B MoE (row mask armed here, one H2D); None = every seat verifies the full block
        _ak = _ak_rt_mod.for_worker(self)
        _ak_widths = None
        if _ak is not None:
            # formhp-adaptk-1028: selector-sampling rounds verify narrow too (the chain ends at w-1 inside the sampling kernel);
            # full width only for grammar (the vocab mask walks the whole block) and logprob rounds (every row's logprob)
            _ak_widths = _ak.before_verify(
                batch,
                bs,
                forced=(
                    "grammar"
                    if getattr(batch, "has_grammar", False)
                    else "logprob"
                    if getattr(batch, "return_logprob", False)
                    else None
                ),
            )
        # cxx-dauerschleife-1105 S2b (2): a pending FORMHP-CXXRUN prep check (it runs inside this verify's load_batch) gets this round's
        # live per-round tensors (the key's statics order) and the block prep's output buffers to compare; one dict read otherwise
        _dff_pre = self.__dict__.get("_cxx_df_full")
        # review M2 (06.11.): only a round whose bs has a key in checking prepares the check -- a key of a bs that never returns kept
        # ``pending`` non-None for good (set_live every round, compare_extra holding this round's buffers)
        if _dff_pre and _dff_pre.checking_for(int(batch.batch_size()) if callable(getattr(batch, "batch_size", None)) else len(batch.reqs)):
            _dff_pre.set_live(
                [batch.seq_lens, batch.req_pool_indices, draft_input.bonus_tokens]
                + ([batch.mamba_track_indices] if isinstance(getattr(batch, "mamba_track_indices", None), torch.Tensor) else [])
                + _yarn_off_live(batch),
                [("worker.block_ids", block_ids), ("worker.positions", positions_2d),
                 ("worker.verify_out_cache_loc", verify_out_cache_loc_2d), ("worker.draft_tokens", draft_tokens)],
            )
        _h58r.launch_begin()
        try:
            target_out = self.target_worker.forward_batch_generation(
                batch=None,
                forward_batch=verify_forward_batch,
                is_verify=True,
                skip_attn_backend_init=True,
            )
        except BaseException:
            if _ak is not None:
                _ak.abort()  # the row mask goes back to all ones before anything else runs a window
            raise
        finally:
            disarm_ple_verify_gate(ple_stage)
        if _ak is not None:
            _ak.after_launch()
        logits_output = target_out.logits_output
        can_run_cuda_graph = target_out.can_run_cuda_graph
        _d_hostgap_split_mark("verify")
        _h58r.launch_end()
        _dstep.mark("v_tail")
        self._audit_mark("verify")  # DFLASH AUDIT (env-gated)
        # FORMHP-PENALTY (formhp_penalties): the seats of requests that are new in the batch are written, and the round knows its penalties; the tail below applies and counts them
        _pen = _penalties_mod.begin_round(batch, draft_tokens)

        # FLLIPER_DFLASH_VERIFY_VOCAB_ARGMAX: the verify forward left this
        # rank's vocab SHARD (no [rows, vocab] all_gather at the end of the
        # graph). A plain-greedy round takes the vocab-parallel argmax -- one
        # [rows, 2] int64 all_gather; every other round gathers the full
        # logits here, with the processor's own ops, and proceeds unchanged.
        vocab_target_predict = None
        _vlp = self._verify_local_vocab_processor()
        if _vlp is not None and logits_output.next_token_logits is not None:
            if self._verify_vocab_argmax_eligible(batch, sampling_info, lm_head, _vlp):
                _shard = lm_head.shard_indices
                _tp = get_tp_group()
                vocab_target_predict = vocab_parallel_argmax(
                    logits_output.next_token_logits,
                    int(_shard.num_org_elements),
                    int(_shard.org_vocab_start_index),
                    lambda t: _tp.all_gather(t, dim=0),
                ).view(bs, int(self.block_size))
                _verify_vocab_round_note(self, "argmax")
            else:
                logits_output.next_token_logits = self._gather_verify_logits(
                    _vlp, logits_output.next_token_logits, lm_head
                )
                _verify_vocab_round_note(self, "gather")

        grammar_vocab_mask = (
            self._grammar_masks(
                batch, verify_input, grammar_draft, logits_output.next_token_logits.device
            )
            if grammar_draft is not None
            else None
        )

        if sampling_info is not None and vocab_target_predict is None:
            apply_dflash_verify_logits_adjustments(
                next_token_logits=logits_output.next_token_logits,
                sampling_info=sampling_info,
                draft_token_num=int(self.block_size),
            )

        # upstream #30096: constrain every chain position before accept picks
        # from it (greedy argmax, the sampling kernels and the selector all
        # read these logits).
        if grammar_vocab_mask is not None:
            verify_input.grammar.apply_vocab_mask(
                logits=logits_output.next_token_logits, vocab_mask=grammar_vocab_mask
            )

        # cxx-dauerschleife-1105 S2b (1) (FORMHP-CXXRUN stage=full, speculative/formhp_df_full.py): the verify start of this round
        # (prep + target forward) is recorded once per key AFTER Python's own launch -- nothing executes, the verify graph becomes one
        # nested op -- and the prep is self-tested on the next rounds without a second verify replay (peers: one round per replay)
        _dff = _df_full_mod.for_worker(self)
        self.__dict__["_cxxrun_prev"] = None  # S2b (3): what this round's verify start allows a RUN (formhp_df_run.offer reads it)
        # S2b (PLE / adaptive K in the RUN): this round's PLE stage (autonomous: the RUN posts it per round itself) and its verify widths
        # (a narrowed round: the RUN arms the same row mask per round; frozen for the RUN)
        self.__dict__["_cxxrun_ple"] = ple_stage
        # §15: in the masked form a wide round carries [block] * bs (narrow and wide = one key; the RUN arms nothing for full widths)
        _ak_widths_key = _ak.widths_now(bs, _ak_widths) if _ak is not None and hasattr(_ak, "widths_now") else _ak_widths
        self.__dict__["_cxxrun_ak"] = list(_ak_widths_key) if _ak_widths_key is not None else None
        if _dff is not None and not getattr(self, "_solo_is_shadow", False):
            _dff_by = _dff.refusal(
                batch,
                ple_stage=ple_stage,
                ak_widths=_ak_widths,
                adjust_noop=_verify_adjust_noop(sampling_info) and vocab_target_predict is None and _vlp is None,
                can_graph=bool(can_run_cuda_graph),
            )
            _dff_runner = self.target_worker.model_runner.decode_cuda_graph_runner
            _dff_key = (bs, int(self.block_size), str(getattr(_dff_runner, "_replay_graph_key", None)))
            self.__dict__["_cxxrun_prev"] = (_dff_key, _dff_by)
            if _dff_by is None:

                def _dff_record():
                    # S2b (2) §9.1: the block prep is part of the recorded verify start (a RUN round reads positions / verify slots /
                    # block column 0 the round itself computes from its chained bonus + lengths); then the verify prep without the
                    # host-list track rebuild, then the target forward (load_batch + the verify graph as one nested op)
                    _block_prep()
                    draft_tokens[:, 0].copy_(block_ids[:, 0])
                    _vi, _vfb, _sl, _g = _verify_prep(rebuild_track=False)
                    self.target_worker.forward_batch_generation(
                        batch=None, forward_batch=_vfb, is_verify=True, skip_attn_backend_init=True
                    )

                _dff_extra = [(draft_input, "bonus_tokens")]
                if isinstance(getattr(batch, "mamba_track_indices", None), torch.Tensor):
                    _dff_extra.append((batch, "mamba_track_indices"))
                if _yarn_off_live(batch):
                    # formhp-yarnstage-run-1108: the staged-YaRN row offset is a static of the key (offer / join fill it; the recorded
                    # verify prep adds it) -- same order as set_live above
                    from flliper.srt.speculative.formhp_yarn_run import STATIC as _YSTATIC

                    _dff_extra.append((batch, _YSTATIC))
                _dff.after_verify(
                    _dff_key,
                    batch,
                    _dff_runner,
                    _dff_record,
                    0,
                    overrides=[(batch, "seq_lens_cpu", None), (batch, "seq_lens_sum", None), (draft_input, "nxt_kv_lens_cpu", None)],
                    extra_items=_dff_extra,
                )

        # formhp-cxxloop-1029 (FORMHP-CXXLOOP stage TAIL, speculative/formhp_cxx_tail.py): the post-verify stretch below (accept ..
        # chained draft of N+1) as a local function -- the round runs it here as before, or the C++ round engine replays its
        # recording (one command, no Python); the three parameters are the per-round tensors the recording takes from statics.
        def _round_tail(prefix_lens, seq_lens_pre_verify, on_publish):
            candidates = draft_tokens
            if _pen is not None:  # FORMHP-PENALTY: every row counts the answer so far and the drafts in front of it (a row the grammar has cut to -inf stays cut)
                _pen.apply(logits_output.next_token_logits, draft_tokens, batch.req_pool_indices)
            # formhp-adaptk-1028: a narrowed window accepts at most w_s - 1 drafts per seat. Greedy accepts read a COPY of the block with
            # column j >= w_s set to -1 (no target id is -1: every greedy accept stops there, the bonus comes from a verified row); the
            # sampling accept cuts its chain at node w_s - 1 instead (exact chain rule of a block of w_s, real tokens kept).
            _ak_sampling_widths = None
            _ak_selector_widths = None
            # §15 narrow as data: while the controller chooses widths, every window takes the masked accept form (a wide one on a mask of
            # ones: identical tokens) -- narrow and wide rounds are ONE round-engine key
            if _ak_widths is not None or (_ak is not None and getattr(_ak, "masked", False)):
                if self._selector_sample is not None:
                    _ak_selector_widths = _ak.widths_tensor(bs)  # DFlash2 selector: the chain kernel stops at w-1
                elif not _is_all_greedy(sampling_info) and is_dflash_sampling_verify_available():
                    _ak_sampling_widths = _ak.widths_tensor(bs)
                else:
                    candidates = _ak.accept_candidates(draft_tokens, bs)
            new_seq_lens = None
            _mamba_pre = None  # formhp-pkgb-1027: GDN commit steps from the fused accept tail
            target_predict = None  # DFLASH AUDIT (env-gated dump below)
            _dstep.mark("a_pred")
            _tailclock.mark("a_pred")
            # (df2l6/df2l7): the ranks left a 1024-token greedy decode one
            # round apart with no divergence at the synced sites -- so the draft
            # CANDIDATES themselves (the folded selector's out buffer) are what
            # can differ per rank.  Sync them like upstream syncs the decisions.
            if self._selector_sample is not None:
                selector_candidate_ids, selector_q_rows = self._selector_sample
                accept_len, bonus = self._selector_sampling_accept(
                    candidates=candidates,
                    next_token_logits=logits_output.next_token_logits,
                    candidate_ids=selector_candidate_ids,
                    q_rows=selector_q_rows,
                    sampling_info=sampling_info,
                    draft_input=draft_input,
                    verify_lens=_ak_selector_widths,
                )
                self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, accept_len)
                self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, bonus)
                # formhp-pkgb-1027: commit block + lengths (+ GDN steps) as one launch
                out_tokens, commit_lens, new_seq_lens, _mamba_pre = self._rt_commit_accept(
                    candidates, accept_len, bonus, prefix_lens, batch, seq_lens_pre_verify
                )
            elif (
                not _is_all_greedy(sampling_info) and is_dflash_sampling_verify_available()
            ):
                accept_len, bonus = compute_dflash_sampling_correct_drafts_and_bonus(
                    candidates=candidates,
                    next_token_logits=logits_output.next_token_logits,
                    sampling_info=sampling_info,
                    max_top_k=draft_input.max_top_k,
                    uniform_top_k_value=draft_input.uniform_top_k_value,
                    verify_widths=_ak_sampling_widths,
                )
                self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, accept_len)
                self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, bonus)
                out_tokens, commit_lens, new_seq_lens, _mamba_pre = self._rt_commit_accept(
                    candidates, accept_len, bonus, prefix_lens, batch, seq_lens_pre_verify
                )
            elif self.__dict__.get("_accept_tail_mode", False):
                # formhp-accepttail-1028: argmax + accept/bonus + GDN steps as ONE
                # native call into the fused slot, ONE broadcast of that slot.
                (
                    accept_len,
                    commit_lens,
                    bonus,
                    out_tokens,
                    new_seq_lens,
                    target_predict,
                    _mamba_pre,
                ) = self._accept_tail_round(
                    bs=bs,
                    candidates=candidates,
                    logits=logits_output.next_token_logits,
                    vocab_target_predict=vocab_target_predict,
                    prefix_lens=prefix_lens,
                    batch=batch,
                    seq_lens_pre_verify=seq_lens_pre_verify,
                )
                if self.tp_rank == 0 and os.environ.get("FLLIPER_DFLASH_SLOT_TRACE", "0") == "1":
                    self._slot_trace(candidates, target_predict, prefix_lens, positions)
            else:
                if vocab_target_predict is not None:
                    target_predict = vocab_target_predict
                else:
                    target_predict = torch.argmax(
                        logits_output.next_token_logits, dim=-1
                    ).view(bs, int(self.block_size))
                self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_GREEDY, target_predict)
                # instrument: per-slot draft quality.  candidates[:, i] is the
                # draft's proposal for slot i (slot 0 = the verified anchor);
                # target_predict[:, i-1] is what the target says follows slot i-1.
                # A histogram of the FIRST mismatching slot over 256 rounds tells
                # whether the draft is blind from slot 2 on (context/positions) or
                # merely weak.  Rank 0 only, greedy path only, bounded.
                if self.tp_rank == 0 and os.environ.get("FLLIPER_DFLASH_SLOT_TRACE", "0") == "1":  # (D2H per round, only for diagnosis)
                    self._slot_trace(candidates, target_predict, prefix_lens, positions)
                if self._use_triton_accept_bonus:
                    try:
                        (
                            accept_len,
                            commit_lens,
                            bonus,
                            out_tokens,
                            new_seq_lens,
                        ) = self._next_accept_bonus_buffers(bs)
                        _compute_dflash_accept_bonus_triton_unchecked(
                            candidates=candidates,
                            target_top1=target_predict,
                            accept_lens_out=accept_len,
                            commit_lens_out=commit_lens,
                            bonus_ids_out=bonus,
                            out_tokens_out=out_tokens,
                            prefix_lens=prefix_lens,
                            new_seq_lens_out=new_seq_lens,
                        )
                        # The decisions this kernel derived, group-wide
                        if self._accept_sync_fused:
                            # FLLIPER_DFLASH_ACCEPT_SYNC_FUSED: the five outputs are
                            # views of this slot's flat buffer -- one broadcast.
                            self._tp_sync.sync(
                                SpecTpSyncSite.DFLASH_ACCEPT_GREEDY,
                                self._accept_bonus_last_flat,
                            )
                        else:
                            for _t in (accept_len, commit_lens, bonus, out_tokens, new_seq_lens):
                                self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_GREEDY, _t)
                    except Exception as e:
                        _cxx_rec_reraise()  # formhp-cxxloop-1029: inside a recording an error ends the recording, never a fallback switch
                        self._use_triton_accept_bonus = False
                        logger.warning(
                            "DFLASH Triton accept/bonus failed; falling back to eager path: %s",
                            e,
                        )
                        accept_len, bonus = compute_dflash_correct_drafts_and_bonus(
                            candidates=candidates,
                            target_predict=target_predict,
                        )
                        out_tokens, commit_lens = _commit_accept(
                            candidates, accept_len, bonus
                        )
                else:
                    accept_len, bonus = compute_dflash_correct_drafts_and_bonus(
                        candidates=candidates,
                        target_predict=target_predict,
                    )
                    out_tokens, commit_lens = _commit_accept(candidates, accept_len, bonus)

            if _ak is not None:
                _ak.after_accept(out_tokens)  # formhp-adaptk-1028: out_tokens >= 0, row mask back to all ones
            if _pen is not None:
                _pen.commit(out_tokens, commit_lens, batch.req_pool_indices)  # the drafts this round took and the token behind them
            # === DFLASH AUDIT (env-gated) ===
            self._audit_mark("accept")
            _dstep.mark("a_acc")
            _tailclock.mark("a_acc")
            if self._audit_dump_path is not None:
                self._audit_dump_round(
                    candidates=candidates,
                    target_predict=target_predict,
                    commit_lens=commit_lens,
                    prefix_lens=prefix_lens,
                )
            # === END DFLASH AUDIT ===

            # upstream #33459: logprobs of the committed run (drafts + bonus) off
            # the verify logits, in the spec-v2 layout the result processor reads.
            if getattr(batch, "return_logprob", False):
                self._dflash_verify_logprobs(
                    batch=batch,
                    logits_output=logits_output,
                    out_tokens=out_tokens,
                    bs=bs,
                    block_size=int(self.block_size),
                )

            if self._need_mamba_verify_commit:
                assert seq_lens_pre_verify is not None
                # upstream #37818: hand the POST-verify lengths to the Mamba
                # commit (the Triton accept path already produced them; the
                # eager/sampling paths derive them here, once, and the value is
                # reused for the publish below).
                if new_seq_lens is None:
                    new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)
                self._update_target_mamba_state_after_verify(
                    batch=batch,
                    seq_lens_pre_verify=seq_lens_pre_verify,
                    seq_lens_post_verify=new_seq_lens,
                    commit_lens=commit_lens,
                    precomputed=_mamba_pre,
                )
            _dstep.mark("a_mamba")
            _tailclock.mark("a_mamba")
            # formhp-hostlayer-1026: the next verify row starts with the bonus; its
            # PLE rows are read while the draft extend and the next draft run
            # (after the commit above: the history is the next round's). No-op
            # without an autonomous bonus stage in this process.
            _ple_bonus_stage_post(
                self.target_worker.model_runner, batch, bonus, int(self.block_size)
            )

            if new_seq_lens is None:
                new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)
            if on_publish is not None:
                on_publish(new_seq_lens)

            _h58r.accept_end()
            _dstep.mark("a_pub")
            _tailclock.mark("a_pub")

            # --- 3) Materialize committed verify-input tokens into draft KV cache.
            # Solo shadow: no draft KV pool here (the solo host owns the whole draft
            # KV), so skip the write. Every rank still ran the target verify and
            # holds identical accept/bonus/out_tokens.
            hidden = self._target_context_hidden(logits_output)
            if hidden is None:
                raise RuntimeError(
                    "DFLASH verify requires target hidden states, but got None."
                )
            if not self._solo_is_shadow:
                hidden = hidden.view(bs, int(self.block_size), -1)
                self._append_target_hidden_to_draft_kv_by_loc(
                    target_hidden=hidden.reshape(-1, hidden.shape[-1]),
                    cache_loc=verify_out_cache_loc,
                    cache_loc_2d=verify_out_cache_loc_2d,
                    positions=positions,
                    commit_lens=commit_lens,
                )

            _dstep.mark("x_kv")
            _tailclock.mark("x_kv")
            # Avoid copying large hidden-state buffers to CPU in overlap scheduling.
            # (Dual capture keeps the FINAL hidden states for the meta-worker's
            # NEXTN warm-keeping catch-up, which nulls them when done.)
            self._release_target_context_hidden(logits_output)

            # === DFLASH AUDIT (env-gated) ===
            self._audit_mark("kv_commit")
            _h58r.dext_end()
            self._audit_round_end()
            # === END DFLASH AUDIT ===

            next_draft_input = self._make_next_draft_input_decode(
                bonus_tokens=bonus,
                new_seq_lens=new_seq_lens,
            )
            _dstep.mark("x_end")
            _tailclock.mark("x_end")
            # cxx-dauerschleife-1105 §13.3: inside the CXXLOOP tail recording the chained draft is a named span (its inputs: the accept's
            # bonus and new lengths) -- formhp_df_run replays exactly that span as the LEAD draft of a RUN's first round after a batch change
            from flliper.srt.speculative.formhp_round_record import active as _cxx_rec_now

            _crec = _cxx_rec_now()
            if _crec is not None and callable(getattr(_crec, "mark", None)):
                _crec.mark("chain_begin", bonus, new_seq_lens)
            # formhp-devdraft-b3-1028 (FORMHP-DRAFT-CHAIN): the draft of round N+1, queued behind verify N and its draft-KV append
            self._draft_chain_launch(
                _host_draft,
                batch=batch,
                draft_input=draft_input,
                next_draft_input=next_draft_input,
                seq_lens_cpu_ready=seq_lens_cpu_ready,
                bonus=bonus,
                new_seq_lens=new_seq_lens,
                bs=bs,
            )
            _tailclock.mark("x_chain")   # inside the chained draft's span: behind it a span mark ends the segment
            if _crec is not None and callable(getattr(_crec, "mark", None)):
                _crec.mark("chain_end")
            _dstep.mark("x_chain")
            return out_tokens, commit_lens, new_seq_lens, next_draft_input

        _cxx_tail = _cxx_tail_mod.for_worker(self)
        _cxx_out = (
            _cxx_tail.round(
                _cxx_tail_mod.RoundCtx(
                    batch=batch,
                    bs=bs,
                    prefix_lens=prefix_lens,
                    seq_lens_pre_verify=seq_lens_pre_verify,
                    on_publish=on_publish,
                    draft_input=draft_input,
                    logits_output=logits_output,
                    sampling_info=sampling_info,
                    vocab_target_predict=vocab_target_predict,
                    grammar_vocab_mask=grammar_vocab_mask,
                    ak_widths=_ak_widths_key,
                    seq_lens_cpu_ready=seq_lens_cpu_ready,
                    draft_tokens=draft_tokens,
                ),
                _round_tail,
            )
            if _cxx_tail is not None
            else None
        )
        if _cxx_out is None:
            out_tokens, commit_lens, new_seq_lens, next_draft_input = _round_tail(
                prefix_lens, seq_lens_pre_verify, on_publish
            )
        else:
            out_tokens, commit_lens, new_seq_lens, next_draft_input = _cxx_out
            _dstep.mark("x_cxx")
        _dstep.end()
        _round_gate.leave()  # belt: the graph window's after_replay already left (an eager verify has no replay hook)

        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=out_tokens.reshape(-1),
            accept_lens=commit_lens,
            can_run_cuda_graph=can_run_cuda_graph,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=int(self.block_size),
            # The non-overlap (sync) scheduler path advances batch.seq_lens
            # from the result; overlap carries it via next_draft_input instead.
            new_seq_lens=new_seq_lens,
        )
