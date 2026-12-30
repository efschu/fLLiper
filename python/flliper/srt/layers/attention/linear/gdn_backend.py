import logging
from typing import Optional, Tuple, Union

import torch

from flliper.srt.layers.attention.fla.fused_gdn_gating import fused_gdn_gating
from flliper.srt.layers.attention.hybrid_linear_attn_backend import (
    MambaAttnBackendBase,
    _ints,
    _track_rows_host,
)
from flliper.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from flliper.srt.layers.attention.linear.utils import (
    LinearAttnKernelBackend,
    get_linear_attn_decode_backend,
    get_linear_attn_prefill_backend,
)
from flliper.srt.layers.attention.mamba.causal_conv1d_triton import (
    PAD_SLOT_ID,
    causal_conv1d_fn,
    causal_conv1d_update,
)
from flliper.srt.layers.radix_linear_attention import RadixLinearAttention
from flliper.srt.mem_cache.memory_pool import MambaPool
from flliper.srt.model_executor.forward_batch_info import ForwardBatch
from flliper.srt.model_executor.model_runner import ModelRunner
from flliper.srt.utils import is_cpu, is_cuda, is_hip, is_npu
from flliper.srt.utils.common import rank0_log

if not is_cpu():
    from flliper.srt.layers.attention.fla.chunk_delta_h import (
        CHUNK_SIZE as FLA_CHUNK_SIZE,
    )

if is_cuda() or is_hip():
    from flliper.jit_kernel.triton.gdn_fused_proj import fused_qkv_split_gdn_prefill

MAX_FUSED_QKV_SPLIT_DIM = 8192

logger = logging.getLogger(__name__)

if is_cuda():
    from flliper.srt.layers.attention.mamba.causal_conv1d import (
        causal_conv1d_fn as causal_conv1d_fn_cuda,
    )

    causal_conv1d_fn = causal_conv1d_fn_cuda
elif is_npu():
    from sgl_kernel_npu.fla.fused_gdn_gating import fused_gdn_gating_npu
    from sgl_kernel_npu.mamba.causal_conv1d import (
        causal_conv1d_fn_npu,
        causal_conv1d_update_npu,
    )

    fused_gdn_gating = fused_gdn_gating_npu
    causal_conv1d_fn = causal_conv1d_fn_npu
    causal_conv1d_update = causal_conv1d_update_npu
elif is_cpu():
    from sgl_kernel.mamba import causal_conv1d_fn_cpu, causal_conv1d_update_cpu

    causal_conv1d_fn = causal_conv1d_fn_cpu
    causal_conv1d_update = causal_conv1d_update_cpu
    fused_gdn_gating = torch.ops.sgl_kernel.fused_gdn_gating_cpu


class GdnTargetVerifyRaggedTokens(RuntimeError):
    """The target-verify token count is not a whole number of draft windows.

    #1233 FIX 4, boot weg2tr1: this branch reshapes the packed ``mixed_qkv``
    to ``[batch_size, draft_token_num, -1]`` with
    ``batch_size = seq_len // draft_token_num``. The floor division is only
    correct while every sequence in the batch carries EXACTLY
    ``draft_token_num`` candidate tokens; on a token count that is not a
    multiple it silently drops the remainder and the view then asks for
    ``batch_size * draft_token_num`` tokens' worth of a tensor that holds
    ``seq_len``. What reached the log was torch's shape message --
    ``shape '[2, 3, -1]' is invalid for input of size 81920`` -- which names
    neither ``seq_len`` (8) nor the remainder (2) nor this backend's
    uniform-window assumption, so the arithmetic had to be reconstructed from
    the element count. It is named here instead.
    """


def target_verify_batch_size(seq_len: int, draft_token_num: int) -> int:
    """``seq_len // draft_token_num``, refusing a non-multiple by name.

    Pure arithmetic on two ints so it is testable without a GPU, a model or a
    ForwardBatch -- the whole defect is decidable from these two numbers.
    """
    if draft_token_num is None or int(draft_token_num) <= 0:
        raise GdnTargetVerifyRaggedTokens(
            "GDN target-verify: draft_token_num must be a positive int, got "
            f"{draft_token_num!r}. A target-verify forward without a candidate "
            "window has no packed layout to reshape."
        )
    seq_len = int(seq_len)
    draft_token_num = int(draft_token_num)
    remainder = seq_len % draft_token_num
    if remainder:
        raise GdnTargetVerifyRaggedTokens(
            "GDN target-verify: this backend packs the candidate tokens as "
            f"[batch_size, draft_token_num, -1] and needs seq_len to be a whole "
            f"number of draft windows, but seq_len={seq_len} is not a multiple "
            f"of draft_token_num={draft_token_num} (remainder={remainder}; "
            f"seq_len // draft_token_num would silently floor to "
            f"{seq_len // draft_token_num}, i.e. drop {remainder} token(s)). "
            "Either the batch is RAGGED (per-sequence candidate counts differ, "
            "which this branch does not implement) or a caller built a "
            "target-verify forward with a decode-shaped token count."
        )
    return seq_len // draft_token_num


def maybe_set_default_flashinfer_gdn_prefill(model_runner: ModelRunner) -> None:
    """Use FlashInfer for the narrow SM100 GDN prefill domain we validated."""
    args = model_runner.server_args
    if (
        args.linear_attn_prefill_backend is not None
        or args.linear_attn_backend != "triton"
        or args.enable_page_major_kv_layout
        or not is_cuda()
        or torch.cuda.get_device_capability()[0] != 10
    ):
        return

    # Extra-buffer strategies need intermediate state checkpoints.
    if args.uses_mamba_radix_cache and args.mamba_radix_cache_strategy != "no_buffer":
        return

    cuda_version = torch.version.cuda
    chunk_size = args.chunked_prefill_size
    config = model_runner.hybrid_gdn_config
    if (
        cuda_version is None
        or int(cuda_version.split(".", 1)[0]) < 13
        or args.enable_dynamic_chunking
        or chunk_size is None
        or not 1 <= chunk_size <= 8192
        or getattr(config, "linear_key_head_dim", None) != 128
        or getattr(config, "linear_value_head_dim", None) != 128
        or model_runner.req_to_token_pool.mamba_pool.mamba_cache.temporal.dtype
        != torch.bfloat16
    ):
        return

    from flliper.srt.layers.attention.linear.kernels.gdn_flashinfer import (
        is_flashinfer_gdn_prefill_available,
    )

    if is_flashinfer_gdn_prefill_available():
        args.linear_attn_prefill_backend = "flashinfer"
        rank0_log("Defaulting SM100 GDN prefill backend to FlashInfer.")


class GDNKernelDispatcher:
    """Dispatches GDN kernel calls to the appropriate backend per mode."""

    def __init__(
        self,
        decode_backend: LinearAttnKernelBackend,
        prefill_backend: LinearAttnKernelBackend,
    ):
        triton_kernel = TritonGDNKernel()
        self.tree_verify_kernel = triton_kernel

        cutedsl_kernel = None
        if decode_backend.is_triton():
            self.decode_kernel = triton_kernel
        elif decode_backend.is_cutedsl():
            if not is_cuda():
                raise ValueError("GDN CuTe DSL backend requires CUDA")
            from flliper.srt.layers.attention.linear.kernels.gdn_cutedsl import (
                CuteDSLGDNKernel,
            )

            cutedsl_kernel = CuteDSLGDNKernel()
            self.decode_kernel = cutedsl_kernel
        elif decode_backend.is_flashinfer():
            if not is_cuda():
                raise ValueError("FlashInfer GDN backend requires CUDA")
            from flliper.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                FlashInferGDNKernel,
            )

            flashinfer_kernel = FlashInferGDNKernel()
            self.decode_kernel = flashinfer_kernel
        else:
            raise ValueError(f"Unsupported GDN decode backend: {decode_backend}")

        if prefill_backend.is_triton():
            self.extend_kernel = triton_kernel
        elif prefill_backend.is_cutedsl():
            if not is_cuda():
                raise ValueError("GDN CuTe DSL backend requires CUDA")
            # Reuse the CuteDSL kernel if already created for decode
            if cutedsl_kernel is None:
                from flliper.srt.layers.attention.linear.kernels.gdn_cutedsl import (
                    CuteDSLGDNKernel,
                )

                cutedsl_kernel = CuteDSLGDNKernel()
            # The CuteDSL prefill kernel is validated on SM100/SM103 only.
            # Everywhere else -- SM90 (Hopper) below it, consumer Blackwell
            # (SM12x) above it -- fall back to Triton so users can pick
            # `cutedsl` uniformly across hardware.
            if cutedsl_kernel.supports_prefill:
                self.extend_kernel = cutedsl_kernel
            else:
                rank0_log(
                    "CuTe DSL GDN prefill is not supported on this GPU "
                    "(requires SM100/SM103). Falling back to Triton for prefill."
                )
                self.extend_kernel = triton_kernel
        elif prefill_backend.is_flashinfer():
            if not is_cuda():
                raise ValueError("FlashInfer GDN backend requires CUDA")
            # Reuse the FlashInfer kernel if already created for decode
            if decode_backend.is_flashinfer():
                self.extend_kernel = flashinfer_kernel
            else:
                from flliper.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                    FlashInferGDNKernel,
                )

                flashinfer_kernel = FlashInferGDNKernel()
                self.extend_kernel = flashinfer_kernel
        else:
            raise ValueError(f"Unsupported GDN prefill backend: {prefill_backend}")

        # Verify kernel: use FlashInfer when the selected FlashInfer kernel
        # supports MTP verify. SM90 uses the fp32-state path; SM100 uses the
        # bf16-state adapter in FlashInferGDNKernel.
        if (
            decode_backend.is_flashinfer() or prefill_backend.is_flashinfer()
        ) and flashinfer_kernel.supports_target_verify:
            self.verify_kernel = flashinfer_kernel
        else:
            self.verify_kernel = triton_kernel

        self.supports_packed_decode = getattr(
            self.decode_kernel, "supports_packed_decode", False
        )

        rank0_log(
            f"GDN kernel dispatcher: decode={self.decode_kernel.__class__.__name__}, "
            f"extend={self.extend_kernel.__class__.__name__}, "
            f"verify={self.verify_kernel.__class__.__name__} "
            f"packed_decode={self.supports_packed_decode}"
        )

    def packed_decode(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        num_v_heads: int,
        head_v_dim: int,
        **kwargs,
    ) -> Optional[torch.Tensor]:
        """Attempt packed decode. Returns output tensor or None if
        the decode kernel does not support packed decode."""
        if not self.supports_packed_decode:
            return None
        return self.decode_kernel.packed_decode(
            mixed_qkv,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            num_v_heads=num_v_heads,
            head_v_dim=head_v_dim,
            **kwargs,
        )

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return self.decode_kernel.decode(
            q,
            k,
            v,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> tuple:
        return self.extend_kernel.extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )

    def target_verify(
        self,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        verify_kernel = self._get_target_verify_kernel(
            kwargs.get("retrieve_parent_token")
        )
        return verify_kernel.target_verify(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )


    def target_verify_supports_strided_qkv(
        self, retrieve_parent_token: Optional[torch.Tensor]
    ) -> bool:
        """Upstream #33778: may the verify split stay torch.split views?"""
        verify_kernel = self._get_target_verify_kernel(retrieve_parent_token)
        return (
            getattr(verify_kernel, "supports_strided_target_verify_qkv", False) is True
        )

    def _get_target_verify_kernel(self, retrieve_parent_token: Optional[torch.Tensor]):
        # FlashInfer verify supports a linear MTP chain. Tree-shaped drafts
        # carry parent indices and must use Triton even when decode/prefill use
        # FlashInfer.
        return (
            self.tree_verify_kernel
            if retrieve_parent_token is not None
            else self.verify_kernel
        )


def _turn_grid(model_runner: ModelRunner) -> int:
    """Rows between two states the prefill leaves for the prefix tree."""
    grid = getattr(
        getattr(model_runner, "server_args", None), "mamba_cache_chunk_size", None
    )
    return int(grid) if isinstance(grid, int) and grid > 0 else FLA_CHUNK_SIZE


class GDNAttnBackend(MambaAttnBackendBase):
    """Attention backend for GDN (Gated Delta Network) linear attention."""

    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner: ModelRunner):
        super().__init__(model_runner)
        self.conv_states_shape = (
            model_runner.req_to_token_pool.mamba_pool.mamba_cache.conv[0].shape
        )
        if not is_cpu() and not is_npu():
            assert (
                self.conv_states_shape[-1] < FLA_CHUNK_SIZE
            ), f"{self.conv_states_shape[-1]=} should be less than {FLA_CHUNK_SIZE}"

        decode_backend = get_linear_attn_decode_backend()
        prefill_backend = get_linear_attn_prefill_backend()
        self.kernel_dispatcher = GDNKernelDispatcher(decode_backend, prefill_backend)
        self.verify_intermediate_state_indices = torch.arange(
            self.req_to_token_pool.size, dtype=torch.int32, device=model_runner.device
        )
        # qwen-uebertrag-1223: a prefill pass that runs as overlapping ranges
        # writes a turn's second track in the range that holds it -- the chunk
        # kernel leaves a state every ``mamba_cache_chunk_size`` rows, and the
        # range's own last state (``_pdflip_turn_rows``).
        from flliper.srt import formhp_pf_overlap as _pfo

        _pfo.note_turn_cut_backend(grid=_turn_grid(model_runner))
        # request-private conv window for TARGET_VERIFY. See
        # `_target_verify_conv` for why the verify conv must not run on the
        # persistent pool row. Rows are the rows the intermediate caches
        # already use, so the buffer is bounded by the same spec state size and
        # carries no new indexing rule. Allocated once at backend construction
        # (never on the hot path, never inside a graph capture) and shared
        # across layers: within one forward the layers run in sequence on one
        # stream.
        #
        # correction: those rows are BATCH POSITIONS, not slots, so they
        # are not self-owning -- two batches both start at row 0. What keeps
        # concurrent verifies apart is that this buffer and the intermediate
        # caches are per-runner: the lane is its own ModelRunner with its
        # own req_to_token_pool and its own attention backend. That is a
        # precondition, pinned in
        # test/registered/unit/spec/test_verify_intermediate_row_ownership_450.py.
        self._verify_conv_scratch: Optional[torch.Tensor] = None
        mamba_cache = model_runner.req_to_token_pool.mamba_pool.mamba_cache
        if isinstance(mamba_cache, MambaPool.SpeculativeState):
            conv = mamba_cache.conv[0]
            intermediate = mamba_cache.intermediate_conv_window[0]
            self._verify_conv_scratch = torch.empty(
                (intermediate.shape[1], conv.shape[-2], conv.shape[-1]),
                dtype=conv.dtype,
                device=conv.device,
            )

    def _target_verify_conv(
        self,
        layer: RadixLinearAttention,
        mixed_qkv_reshaped: torch.Tensor,
        conv_states: torch.Tensor,
        cache_indices: torch.Tensor,
        intermediate_conv_window_cache: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        retrieve_next_token: Optional[torch.Tensor],
        retrieve_next_sibling: Optional[torch.Tensor],
        retrieve_parent_token: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Run the TARGET_VERIFY conv on a request-private copy of the window.

        The conv kernel is intentionally in-place: STEP 2 of
        ``_causal_conv1d_update_kernel``
        (``mamba/causal_conv1d_triton.py:752``) stores the shifted window back
        into whatever ``conv_state`` it was handed, and that store is not gated
        on ``SAVE_INTERMEDIATE``. Handing it the persistent pool row therefore
        advanced that row over EVERY drafted step, accepted or not, and the
        pool only became correct again once
        ``update_mamba_state_after_mtp_verify``
        (``hybrid_linear_attn_backend.py:1098``) scattered the accepted step
        back out of the intermediate cache.

        Between those two points the pool row held the last candidate's
        window: a state that is neither the pre-verify state nor the committed
        one. Single-stream that window is unobservable — nothing between the
        verify forward and the commit reads the recurrent pool. It is
        observable for anything that reads the same pool concurrently, and
        mutate-then-repair is only ever as correct as the absence of such a
        reader. (the dual-group lane is NOT that reader -- it is a
        second ModelRunner with its own pool, `_build_lane_under_scope`. The
        window is real; the concurrent reader was not.)

        Running on a private copy removes the window instead of timing it. The
        persistent row is now written exactly once per verify, by the commit,
        from the intermediate cache — which already carries the full
        ``dim x (K-1)`` window of every step, so no information is lost: the
        commit's scatter overwrites every element of the row it touches
        (``mamba/mamba_state_scatter_triton.py:_fused_conv_window_scatter_with_mask_kernel``),
        and the row count it covers is the verify batch
        (``speculative/spec_utils.py:commit_mamba_states_after_verify``).
        The committed bytes are therefore unchanged; only the intermediate
        window stops being published.
        """
        batch_size = cache_indices.shape[0]
        rows = intermediate_state_indices[:batch_size]
        if retrieve_parent_token is None and self._verify_conv_direct(layer, mixed_qkv_reshaped, conv_states):
            # formhp-gdnfuse-1101 (FORMHP-GDN-VERIFY-CONV-DIRECT): the conv reads the pool's window in place and writes nothing back -- no
            # private copy (the seed kernel) and no shifted-window store; outputs / intermediate windows bit-identical (verify_conv_direct.py).
            # Padded lanes carry PAD_SLOT_ID in ``cache_indices`` (the per-bs buffers are filled with it): the kernel returns before them.
            conv_out = None
            if mixed_qkv_reshaped.stride(0) != mixed_qkv_reshaped.shape[1] * mixed_qkv_reshaped.shape[2]:
                bs_, dim_, steps_ = mixed_qkv_reshaped.shape
                conv_out = mixed_qkv_reshaped.new_empty((bs_, steps_, dim_)).transpose(1, 2)
            return causal_conv1d_update(
                mixed_qkv_reshaped,
                conv_states,
                layer.conv_weights,
                layer.bias,
                layer.activation,
                out=conv_out,
                conv_state_indices=cache_indices,
                intermediate_conv_window=intermediate_conv_window_cache,
                intermediate_state_indices=rows,
                write_state=False,
            )
        scratch = self._verify_conv_scratch
        assert scratch is not None, (
            "TARGET_VERIFY reached GDNAttnBackend without a speculative mamba "
            "cache: the private conv window was never allocated."
        )
        # A verify replayed into a larger captured graph carries
        # PAD_SLOT_ID (-1) in the tail of `cache_indices`
        # (`hybrid_linear_attn_backend.py:378`/`:459` fill the per-bs buffers
        # with it, `:555` re-stamps it over the padding requests on every
        # replay, `:97-99` does the same eagerly). The conv kernel tolerates
        # that by construction -- USE_PAD_SLOT returns before the padded lane
        # reads or writes anything (`causal_conv1d_triton.py:659-662`) -- but
        # `index_select` / `index_copy_` bounds-check, and a -1 row is the
        # device-side assert `indexSelectSmallIndex: srcIndex <
        # srcSelectDimSize`. Both sides therefore have to be masked, and the
        # mask has to stay on the device: this runs per layer per verify, so
        # `.item()` / `.nonzero()` would put a D2H sync on the hot path and
        # would not be capturable in a CUDA graph at all.
        # formhp-dense-1026 (lever C): the seven statements below (mask, gather-row fill, two casts, index_select, index_copy_, kernel-row
        # fill) are seven graph nodes per GDN layer; one kernel does the same copy and row table (verify_conv_seed.py), bit-equal,
        # validated on the live device before the first capture. ``None`` = the statements.
        kernel_rows = self._seed_verify_conv_window(scratch, conv_states, cache_indices, rows)
        if kernel_rows is None:
            pad_lanes = cache_indices < 0
            # Gather side: clamp the padded rows onto row 0 so the read is in
            # bounds. Their seeded values are never consumed -- the kernel skips
            # exactly those lanes below -- so which valid row is read is arbitrary.
            # Seed the private rows with the persistent window the kernel needs as
            # its prior state. `rows` is the same index space the intermediate
            # caches use, so the private buffer inherits their ownership rule
            # instead of introducing a second one (that rule is per-runner
            # isolation, not per-row identity).
            scratch.index_copy_(
                0,
                rows.to(torch.int64),
                conv_states.index_select(
                    0, cache_indices.masked_fill(pad_lanes, 0).to(torch.int64)
                ),
            )
            # Scatter side: hand the kernel PAD_SLOT_ID for the padded lanes so it
            # still skips them. Masking only the gather would leave every padded
            # lane pointing at a real scratch row, and the kernel would run the
            # conv on it instead of not running it -- writing a private row and an
            # intermediate window the pre-444a path never wrote.
            kernel_rows = rows.masked_fill(pad_lanes, PAD_SLOT_ID)
        conv_out = None
        if mixed_qkv_reshaped.stride(0) != mixed_qkv_reshaped.shape[1] * mixed_qkv_reshaped.shape[2]:
            # formhp-gdnfuse-1029: a split view (rows strided by the in_proj width) -- the conv writes the layout it writes for a dense
            # mixed_qkv ([B, S, dim] transposed), so the transpose(1, 2).view below stays a view; the values are the same elements
            bs_, dim_, steps_ = mixed_qkv_reshaped.shape
            conv_out = mixed_qkv_reshaped.new_empty((bs_, steps_, dim_)).transpose(1, 2)
        return causal_conv1d_update(
            mixed_qkv_reshaped,
            scratch,
            layer.conv_weights,
            layer.bias,
            layer.activation,
            out=conv_out,
            conv_state_indices=kernel_rows,
            intermediate_conv_window=intermediate_conv_window_cache,
            intermediate_state_indices=rows,
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            retrieve_parent_token=retrieve_parent_token,
        )

    def _verify_conv_direct(self, layer, mixed_qkv_reshaped: torch.Tensor, conv_states: torch.Tensor) -> bool:
        """formhp-gdnfuse-1101: may this verify conv read the pool window in place (verify_conv_direct.py)? Validated once per backend on the
        live device by the eager warm-up (a capture that meets an unvalidated state keeps the seed path); off on CPU outside the interpreter."""
        state = self.__dict__.get("_verify_conv_direct_state")
        if state is None:
            from flliper.srt.layers.attention.linear import verify_conv_direct as vcd

            state = vcd.DirectState()
            state.ok = None if (vcd.on() and (conv_states.is_cuda or vcd._interpreting())) else False
            self._verify_conv_direct_state = state
        if state.ok is False:
            return False
        if state.ok is None:
            if conv_states.is_cuda and torch.cuda.is_current_stream_capturing():
                return False
            from flliper.srt.layers.attention.linear import verify_conv_direct as vcd

            try:
                ok, why = vcd.selftest(
                    conv_states.device, dim=int(conv_states.shape[1]), width=int(conv_states.shape[2]) + 1,
                    steps=int(mixed_qkv_reshaped.shape[2]), dtype=conv_states.dtype,
                    activation=layer.activation if isinstance(layer.activation, str) else "silu",
                )
            except Exception as exc:  # noqa: BLE001 -- a self-test that cannot run keeps the seed path
                ok, why = False, f"self-test raised {type(exc).__name__}: {str(exc)[:200]}"
            state.ok = bool(ok)
            logger.info("GDN-VERIFY-CONV-DIRECT self-test %s (%s)", "PASSED" if ok else "FAILED -> seeded private window", why)
            if not ok:
                return False
        return True

    def _seed_verify_conv_window(
        self,
        scratch: torch.Tensor,
        conv_states: torch.Tensor,
        cache_indices: torch.Tensor,
        rows: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """formhp-dense-1026 lever C: the one-kernel seed of the private verify conv window, or ``None`` (CPU, switch off, kernel declines,
        failed self-test, or not validated yet while a capture runs: a capture cannot synchronise, the eager warm-up validates)."""
        state = self.__dict__.get("_verify_conv_seed_state")
        if state is None:
            from flliper.srt.environ import envs
            from flliper.srt.layers.attention.linear import verify_conv_seed as vcs

            state = vcs.SeedState()
            state.ok = None if (scratch.is_cuda and vcs._HAS_TRITON and envs.FLLIPER_GDN_VERIFY_CONV_SEED.get()) else False
            self._verify_conv_seed_state = state
        if state.ok is False:
            return None
        from flliper.srt.layers.attention.linear import verify_conv_seed as vcs

        if state.ok is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            ok, why = vcs.selftest(
                scratch.device, dim=int(conv_states.shape[1]), width=int(conv_states.shape[2]), dtype=conv_states.dtype
            )
            state.ok = bool(ok)
            logger.info("GDN-VERIFY-CONV-SEED self-test %s (%s)", "PASSED" if ok else "FAILED -> torch statements", why)
            if not ok:
                return None
        return vcs.seed_verify_conv_window(
            scratch, conv_states, cache_indices, rows, pad_slot_id=PAD_SLOT_ID
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        self._track_h_cuts = None
        super().init_forward_metadata(forward_batch)
        self.forward_metadata.track_h_cuts = self._track_h_cuts
        if self.forward_metadata.has_mamba_track_mask:
            rows = _track_rows_host(self, forward_batch)
            self.forward_metadata.mamba_track_mask_indices = (
                forward_batch.mamba_track_mask.nonzero(as_tuple=True)[0]
                if rows is None
                else _ints(self, [r[0] for r in rows])  # nemochonk-1224: no wait for the pass in front
            )
            self.forward_metadata.conv_states_mask_indices = (
                forward_batch.mamba_track_indices[
                    self.forward_metadata.mamba_track_mask_indices
                ]
            )
        # getattr: forward-batch doubles predating the field carry no plan. Also
        # for a batch without a track of its own: a range of an overlapped pass
        # holds the turn's while the row's own one lies in the other range.
        if getattr(forward_batch, "pdflip_turn_tracks", None) is not None:
            self._pdflip_turn_rows(forward_batch)

    def _pdflip_turn_rows(self, forward_batch: ForwardBatch) -> None:
        """TURN ANCHOR (pdflip/turn_anchor.py): append the batch's second tracks
        to this forward's track gathers -- one more state row and one more conv
        window per turn row, into the turn slot -- and mark them written. The
        default rows stay first and unchanged; a batch whose geometry is not
        the planned one gets no rows (and no mark: the tree frees the slot).

        The state after ``t - prefix`` rows of the pass is ``h`` of the chunk
        that starts there; behind the pass's LAST row no chunk starts, the state
        is the request's own slot after the kernel (a range of an overlapped
        pass that ends at the target, formhp_pf_overlap)."""
        from flliper.srt.runtime_context import get_server_args
        from flliper.srt.pdflip import turn_anchor as _ta

        tt = _ta.forward_rows(forward_batch)
        if tt is None:
            return
        md = self.forward_metadata
        ext = forward_batch.extend_seq_lens_cpu
        conv_len = self.conv_states_shape[-1]
        starts = _ta.conv_starts(ext, tt.rows, tt.targets, tt.prefixes, conv_len)
        conv_idx = (
            torch.tensor(starts, dtype=torch.int64).unsqueeze(-1)
            + torch.arange(conv_len, dtype=torch.int64)
        ).clamp(0, max(0, int(sum(ext)) - 1))
        dst = self._translate_mamba_indices(
            torch.cat([s.view(-1) for s in tt.slots]).to(
                device=self.device, dtype=torch.int64
            )
        )

        def more(have, rows):
            """``have`` (None: the batch has no track of its own) with ``rows``."""
            if have is None:
                return rows.to(self.device, non_blocking=True)
            return torch.cat(
                [have, rows.to(self.device, have.dtype, non_blocking=True)]
            )

        last = [
            int(t) - int(p) == int(ext[r])
            for r, t, p in zip(tt.rows, tt.targets, tt.prefixes)
        ]
        for final in (False, True):
            ks = [k for k, x in enumerate(last) if x is final]
            if not ks:
                continue
            to = dst if len(ks) == len(last) else dst[ks]
            if final:
                rows = torch.tensor([int(tt.rows[k]) for k in ks], dtype=torch.int64)
                src = md.mamba_cache_indices[rows.to(self.device, non_blocking=True)]
                md.track_ssm_final_src = more(md.track_ssm_final_src, src)
                md.track_ssm_final_dst = more(md.track_ssm_final_dst, to)
            else:
                h_src = _ta.h_rows(
                    ext,
                    [tt.rows[k] for k in ks],
                    [tt.targets[k] for k in ks],
                    [tt.prefixes[k] for k in ks],
                    get_server_args().mamba_cache_chunk_size,
                )
                md.track_ssm_h_src = more(
                    md.track_ssm_h_src, torch.tensor(h_src, dtype=torch.int64)
                )
                md.track_ssm_h_dst = more(md.track_ssm_h_dst, to)
                chunk = int(get_server_args().mamba_cache_chunk_size)
                md.track_h_cuts = list(md.track_h_cuts or ()) + [
                    (int(tt.rows[k]), (int(tt.targets[k]) - int(tt.prefixes[k])) // chunk * chunk)
                    for k in ks
                ]
        none = torch.empty((0,), dtype=torch.int64, device=self.device)
        for name in (
            "track_ssm_h_src",
            "track_ssm_h_dst",
            "track_ssm_final_src",
            "track_ssm_final_dst",
        ):
            if getattr(md, name, None) is None:
                setattr(md, name, none)
        md.track_conv_indices = more(md.track_conv_indices, conv_idx)
        md.conv_states_mask_indices = more(md.conv_states_mask_indices, dst)
        md.has_mamba_track_mask = True
        tt.dst_phys = dst
        tt.rows_dev = torch.tensor(tt.rows, dtype=torch.int64).to(
            self.device, non_blocking=True
        )
        tt.offsets_dev = torch.tensor(
            [t - p for t, p in zip(tt.targets, tt.prefixes)], dtype=torch.int64
        ).to(self.device, non_blocking=True)
        tt.done.add("gdn")

    def forward_decode(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        layer_cache = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        query_start_loc = self.forward_metadata.query_start_loc
        cache_indices = self.forward_metadata.mamba_cache_indices
        # GDN ReplaySSM (slice 1a): per-layer ring slices + the once-per-forward
        # per-row write cursor. All None unless --enable-linear-replayssm, so the
        # legacy dispatch below is byte-identical when the flag is off.
        replayssm_write_pos = self.forward_metadata.replayssm_write_pos
        # GDN ReplaySSM (slice 2b): per-row force-flush at radix track
        # boundaries (None unless --enable-linear-replayssm). When present the
        # kernel folds the ring into temporal[slot] on the snapshot steps.
        replayssm_force_flush = self.forward_metadata.replayssm_force_flush
        replayssm_d = layer_cache.replayssm_d
        replayssm_k = layer_cache.replayssm_k
        replayssm_g = layer_cache.replayssm_g

        assert isinstance(mixed_qkv, torch.Tensor)
        mixed_qkv = causal_conv1d_update(
            mixed_qkv,
            conv_states,
            layer.conv_weights,
            layer.bias,
            layer.activation,
            conv_state_indices=cache_indices,
        )

        # Skip split + reshape + separate gating kernel by consuming
        # the packed mixed_qkv directly in a single fused Triton kernel.
        if self.kernel_dispatcher.supports_packed_decode:
            core_attn_out = self.kernel_dispatcher.packed_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                scale=layer.head_k_dim**-0.5,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                num_v_heads=layer.num_v_heads,
                head_v_dim=layer.head_v_dim,
                replayssm_d=replayssm_d,
                replayssm_k=replayssm_k,
                replayssm_g=replayssm_g,
                replayssm_write_pos=replayssm_write_pos,
                replayssm_force_flush=replayssm_force_flush,
            )
            self._track_mamba_state_decode(
                forward_batch, conv_states, ssm_states, cache_indices
            )
            return core_attn_out

        query, key, value = torch.split(
            mixed_qkv,
            [layer.q_dim, layer.k_dim, layer.v_dim],
            dim=-1,
        )
        # Reshape from [bs, h*d] to [1, bs, h, d]
        bs = forward_batch.batch_size
        query = query.view(1, bs, layer.num_q_heads, layer.head_q_dim)
        key = key.view(1, bs, layer.num_k_heads, layer.head_k_dim)
        value = value.view(1, bs, layer.num_v_heads, layer.head_v_dim)

        core_attn_out = self.kernel_dispatcher.decode(
            q=query,
            k=key,
            v=value,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
        )

        self._track_mamba_state_decode(
            forward_batch, conv_states, ssm_states, cache_indices
        )

        return core_attn_out

    def forward_extend(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        assert isinstance(mixed_qkv, torch.Tensor)
        seq_len = mixed_qkv.shape[0]
        # formhp-gdnfuse-1029: the model's offer to run its gated RMSNorm inside the verify kernel (gdn_core_gnorm.GnormRequest)
        gnorm_req = kwargs.pop("gnorm", None)

        is_target_verify = forward_batch.forward_mode.is_target_verify()
        forward_metadata = self.forward_metadata

        query_start_loc = forward_metadata.query_start_loc
        cache_indices = forward_metadata.mamba_cache_indices
        retrieve_next_token = forward_metadata.retrieve_next_token
        retrieve_next_sibling = forward_metadata.retrieve_next_sibling
        retrieve_parent_token = forward_metadata.retrieve_parent_token

        mamba_cache_params = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        conv_states = mamba_cache_params.conv[0]
        ssm_states = mamba_cache_params.temporal
        # 27B ReplaySSM package (S3): the verify metadata planned request rows
        # iff the pool runs the GDN spec ring (see _replayssm_spec_rows).
        # getattr: metadata doubles predating the field are not ring batches
        # (the stub-drift class).
        replayssm_spec_rows = getattr(forward_metadata, "replayssm_spec_rows", None)
        if is_target_verify:
            assert isinstance(mamba_cache_params, MambaPool.SpeculativeState)
            intermediate_state_cache = mamba_cache_params.intermediate_ssm
            if intermediate_state_cache is None and replayssm_spec_rows is None:
                raise RuntimeError(
                    "GDN target verify: the pool has neither the per-draft "
                    "intermediate state nor planned ReplaySSM spec-ring rows "
                    "(forward_metadata.replayssm_spec_rows is None)"
                )
            if replayssm_spec_rows is not None and retrieve_parent_token is not None:
                raise RuntimeError(
                    "GDN target verify: the ReplaySSM spec ring replays a "
                    "linear draft chain only; this batch carries a draft tree "
                    "(retrieve_parent_token)"
                )
            intermediate_conv_window_cache = (
                mamba_cache_params.intermediate_conv_window[0]
            )
            intermediate_state_indices = self.verify_intermediate_state_indices
        else:
            has_initial_states = forward_batch.extend_prefix_lens > 0

        # Page-major envelope: the prefill kernels (CUDA causal_conv1d_fwd,
        # chunk_gated_delta_rule) write state back in place assuming a contiguous
        # slot layout, so they silently drop the write to the strided envelope
        # pool. Run them on contiguous per-sequence copies (identity-indexed) and
        # scatter the result back. No-op for the default contiguous pool.
        # TODO(ch-wan): drop these .contiguous() copies by making the prefill conv
        # and chunk_gated_delta_rule kernels honor the pool's real slot stride +
        # int64 indexing, like packed_decode / causal_conv1d_update already do.
        needs_state_gather = (not is_target_verify) and (
            not conv_states.is_contiguous() or not ssm_states.is_contiguous()
        )
        if needs_state_gather:
            conv_states_contig = conv_states[cache_indices].contiguous()
            ssm_states_contig = ssm_states[cache_indices].contiguous()
            state_cache_indices = torch.arange(
                cache_indices.shape[0],
                device=cache_indices.device,
                dtype=cache_indices.dtype,
            )
        else:
            conv_states_contig = conv_states
            ssm_states_contig = ssm_states
            state_cache_indices = cache_indices

        conv_fold = None
        if is_target_verify:
            draft_token_num = forward_batch.spec_info.draft_token_num
            batch_size = target_verify_batch_size(seq_len, draft_token_num)
            if replayssm_spec_rows is not None and retrieve_parent_token is None:
                # nemochonk-1224 (FORMHP-GDN-WIDE): a window of many rows of one request (speculative/formhp_wide_round) runs token by token;
                # None = a drafter's window, or a layout those kernels do not read: as before
                from flliper.srt.layers.attention.fla import gdn_wide_verify

                pool = self.req_to_token_pool.mamba_pool
                phys = getattr(pool, "_intermediate_conv_window_phys", None)
                wide = gdn_wide_verify.run(
                    layer, mixed_qkv, a, b, conv_states, mamba_cache_params,
                    phys[0][self.req_to_token_pool.mamba_map[layer.layer_id]] if phys else None,
                    intermediate_state_indices[:batch_size], cache_indices[:batch_size], replayssm_spec_rows[:batch_size],
                    pool.replayssm_cache_base, draft_token_num)
                if wide is not None:
                    return wide
            mixed_qkv_reshaped = mixed_qkv.view(
                batch_size, draft_token_num, -1
            ).transpose(1, 2)
            # formhp-gdnconvfold-1101 (FORMHP-GDN-CONV-FOLD): the conv as the ReplaySSM verify kernel's prologue where it is the pair's bits
            # (gdn_conv_fold.plan: self-test per geometry; None = the conv node below runs, then the verify node)
            conv_fold = None
            if replayssm_spec_rows is not None and retrieve_parent_token is None:
                from flliper.srt.layers import gdn_conv_fold

                conv_fold = gdn_conv_fold.plan(
                    layer, mixed_qkv, conv_states, intermediate_conv_window_cache,
                    intermediate_state_indices, mamba_cache_params, batch_size, draft_token_num,
                    max_spec_len=draft_token_num,
                )
            if conv_fold is None:
                mixed_qkv_processed = self._target_verify_conv(
                    layer,
                    mixed_qkv_reshaped,
                    conv_states,
                    cache_indices[:batch_size],
                    intermediate_conv_window_cache,
                    intermediate_state_indices,
                    retrieve_next_token,
                    retrieve_next_sibling,
                    retrieve_parent_token,
                )
                mixed_qkv = mixed_qkv_processed.transpose(1, 2).view(seq_len, -1)
        else:
            mixed_qkv = mixed_qkv.transpose(0, 1)
            if forward_metadata.has_mamba_track_mask:
                mixed_qkv_to_track = mixed_qkv[
                    :, forward_metadata.track_conv_indices
                ].transpose(0, 1)
                conv_states[forward_metadata.conv_states_mask_indices] = (
                    mixed_qkv_to_track
                )

            mixed_qkv = causal_conv1d_fn(
                mixed_qkv,
                layer.conv_weights,
                layer.bias,
                activation=layer.activation,
                conv_states=conv_states_contig,
                has_initial_state=has_initial_states,
                cache_indices=state_cache_indices,
                query_start_loc=query_start_loc,
                seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            ).transpose(0, 1)[:seq_len]

        actual_seq_len = mixed_qkv.shape[0]
        qkv_dim = layer.q_dim + layer.k_dim + layer.v_dim
        # Upstream #33778: target verify hands the verify kernel strided
        # torch.split views of the post-conv mixed_qkv when that kernel honours
        # token strides (Triton), instead of materializing q/k/v copies every
        # layer every verify step. Prefill keeps the fused split (FLA chunk
        # kernels want dense [1, T, H, D]). UNIFY S7: the NF ReplaySSM ring route
        # (_replayssm_target_verify) flattens dense or strided q/k/v by numel.
        use_strided_verify_qkv = conv_fold is not None or (
            is_target_verify
            and self.kernel_dispatcher.target_verify_supports_strided_qkv(
                retrieve_parent_token
            )
        )
        if (
            (is_cuda() or is_hip())
            and qkv_dim <= MAX_FUSED_QKV_SPLIT_DIM
            and not use_strided_verify_qkv
        ):
            query, key, value = fused_qkv_split_gdn_prefill(
                mixed_qkv,
                layer.num_q_heads,
                layer.num_k_heads,
                layer.num_v_heads,
                layer.head_q_dim,
                layer.head_k_dim,
                layer.head_v_dim,
            )
        else:
            query, key, value = torch.split(
                mixed_qkv,
                [layer.q_dim, layer.k_dim, layer.v_dim],
                dim=-1,
            )
            query = query.view(1, actual_seq_len, layer.num_q_heads, layer.head_q_dim)
            key = key.view(1, actual_seq_len, layer.num_k_heads, layer.head_k_dim)
            value = value.view(1, actual_seq_len, layer.num_v_heads, layer.head_v_dim)

        if is_target_verify and replayssm_spec_rows is not None:
            core_attn_out = self._replayssm_target_verify(
                layer=layer,
                query=query,
                key=key,
                value=value,
                a=a,
                b=b,
                layer_cache=mamba_cache_params,
                cache_indices=cache_indices,
                replay_indices=replayssm_spec_rows,
                query_start_loc=query_start_loc,
                draft_token_num=forward_batch.spec_info.draft_token_num,
                gnorm=gnorm_req,
                conv_fold=conv_fold,
            )
        elif is_target_verify:
            core_attn_out = self.kernel_dispatcher.target_verify(
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                q=query,
                k=key,
                v=value,
                a=a,
                b=b,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                intermediate_states_buffer=intermediate_state_cache,
                intermediate_state_indices=intermediate_state_indices,
                cache_steps=forward_batch.spec_info.draft_token_num,
                retrieve_parent_token=retrieve_parent_token,
            )
        else:
            g, beta = fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)
            core_attn_out, last_recurrent_state, h = self.kernel_dispatcher.extend(
                q=query,
                k=key,
                v=value,
                g=g,
                beta=beta,
                ssm_states=ssm_states_contig,
                cache_indices=state_cache_indices,
                query_start_loc=query_start_loc,
            )

            if is_npu() and last_recurrent_state is not None:
                last_recurrent_state = last_recurrent_state.to(
                    ssm_states.dtype, copy=False
                )
                ssm_states[cache_indices] = last_recurrent_state

            if needs_state_gather:
                # Scatter the in-place-updated contiguous copies back to the
                # strided envelope pool (advanced indexing handles the strides).
                conv_states[cache_indices] = conv_states_contig
                ssm_states[cache_indices] = ssm_states_contig

            if h is not None:
                self._track_mamba_state_extend(
                    forward_batch, h, ssm_states, forward_metadata
                )

        return core_attn_out

    def _replayssm_target_verify(
        self,
        *,
        layer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        layer_cache: "MambaPool.SpeculativeState",
        cache_indices: torch.Tensor,
        replay_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        draft_token_num: int,
        gnorm=None,
        conv_fold=None,
    ) -> torch.Tensor:
        """27B ReplaySSM package (S3): the GDN target verify on the spec ring.

        Port of upstream ``GDNAttnBackend._replayssm_target_verify`` (#28695 ..
        #35544), same kernel call. The verify output is reconstructed from the
        frozen checkpoint (``temporal``, read-only here) plus the ring history,
        and this window's compact records (d, k, g; low parts for 16-bit
        activations) are written at ``replay_indices`` -- request rows, the
        cursors are request-row pool tensors shared by all GDN layers of the
        step. Nothing here advances a cursor or touches ``temporal``: the
        commit (HybridLinearAttnBackend._commit_replayssm_spec_after_verify)
        folds the accepted prefix once per step for every layer.

        HV / H are this layer's (this rank's) own heads, read off the layer,
        so the uneven GDN split per rank needs no special case: the ring was
        allocated from the same rank-local temporal shape.

        ``launch_mode="verify"``: the fold is never done in the verify on this
        line (fold every commit), so no row is in the flush state here.
        """
        from flliper.srt.layers.attention.fla.gdn_replayssm_spec_decode import (
            gdn_replayssm_spec_decode,
        )

        mamba_pool = self.req_to_token_pool.mamba_pool
        H, K = layer.num_k_heads, layer.head_k_dim
        HV, V = layer.num_v_heads, layer.head_v_dim
        # q/k/v may be [1, seq, *] (split views) or [seq, *] (fused split);
        # derive the packed token count from numel so both layouts flatten
        # without a copy (the split views keep their token stride).
        seq_len = query.numel() // (H * K)
        q = query.reshape(seq_len, H, K)
        k = key.reshape(seq_len, H, K)
        v = value.reshape(seq_len, HV, V)
        a = a.reshape(seq_len, HV)
        b = b.reshape(seq_len, HV)
        d_cache = layer_cache.replayssm_d  # [request rows, HV, L, V]
        out = q.new_empty(seq_len, HV, V)
        # formhp-gdnfuse-1029 (FORMHP-GDN-CORE-GNORM): the gated RMSNorm as this kernel's epilogue where it is the pair's bits
        # (None = the model runs its norm after this kernel, as before)
        gn = None
        if gnorm is not None:
            from flliper.srt.layers import gdn_core_gnorm

            gn = gdn_core_gnorm.prepare(
                gnorm, self, layer.layer_id, out, q=q, k=k, layer_cache=layer_cache,
                batch=query_start_loc.shape[0] - 1, max_spec_len=draft_token_num, verify_kwargs={},
            )
        gdn_replayssm_spec_decode(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            checkpoint_state=layer_cache.temporal,
            d_cache=d_cache,
            k_cache=layer_cache.replayssm_k,
            g_cache=layer_cache.replayssm_g,
            rawv_cache=layer_cache.replayssm_rawv,
            rawk_cache=layer_cache.replayssm_rawk,
            beta_cache=None,
            out=out,
            query_start_loc=query_start_loc,
            ssm_state_indices=cache_indices,
            replay_indices=replay_indices,
            write_pos=mamba_pool.replayssm_spec_write_pos,
            cache_base=mamba_pool.replayssm_cache_base,
            is_flush=mamba_pool.replayssm_is_flush,
            max_cache_len=d_cache.shape[-2],
            max_spec_len=draft_token_num,
            scale=K**-0.5,
            use_qk_l2norm_in_kernel=True,
            # Padded rows carry mamba slot -1 (valid slots start at 0).
            null_block_id=-1,
            launch_mode="verify",
            gnorm=gn,
            conv=conv_fold,
        )
        if gn is not None:
            gnorm.done, gnorm.y = True, gn["y"]
        # The recurrent route's output shape (== value.shape).
        return out.reshape(value.shape)
