from typing import Optional

import msgspec

import torch

from flliper.srt.formhp_pfdense import sp_begin as _sp_begin, sp_end as _sp_end  # formhp-hcfuse-1031: hc.* spans of FORMHP-PFDENSE (no-op unless sampled)
import torch.nn as nn
import torch.nn.functional as F

from flliper.srt.formhp_denseclock import dense_mark
from flliper.srt.layers.hc_mix_triton import fused_hc_mix, fused_hc_mix_supported


def hc_mixer_int8_on(quant_config) -> bool:
    """FLLIPER_HC_MIXER_INT8 (Task #46, 19.09.): keep the hyper-connection
    mixers (input_mix_weight_down/up, INT8 g64 in Minachist's export) as
    quantized ReplicatedLinear layers instead of widening them to BF16
    nn.Linear at load -- 1.19 GiB per rank measured ([vram-census] fn7l),
    about half of it comes back. '1' = every rank, 'tp0' = TP rank 0 only
    (the 5090, where every freed GiB becomes LRU rows), unset/'0' = off.
    Needs a quant config whose targets name the mixers verbatim."""
    import os

    if quant_config is None:
        return False
    v = str(os.environ.get("FLLIPER_HC_MIXER_INT8", "0")).strip().lower()
    if v in ("", "0", "off", "false"):
        return False
    if v.startswith("tp"):
        try:
            from flliper.srt.runtime_context import get_parallel

            return int(get_parallel().tp_rank) in {
                int(x) for x in v[2:].split(",") if x
            }
        except Exception:  # noqa: BLE001
            return False
    return True


def hc_mixer_ckpt_quant_config(quant_config, module_prefix: str):
    """formhp-hcmix-1031 (weights are computed as the checkpoint holds them, never widened -- int8 stays int8):
    ``quant_config`` when the CHECKPOINT quantizes both halves of the mixer module ``module_prefix`` (its config groups name
    ``<module_prefix>.input_mix_weight_down`` and ``.input_mix_weight_up`` verbatim -- Minachist's global ``hyper_connection_mixer``,
    INT8 g64), else None (= the module keeps its own dtype: a BF16 mixer -- the MTP head's, an NVFP4 / AWQ checkpoint's, a GGUF
    dequantised one -- is built exactly as before). Only a config that can say it (compressed-tensors ``_explicit_target_scheme``)
    answers yes. ``FLLIPER_HC_MIXER_CKPT_QUANT=0`` is the emergency stop (the former widening to BF16)."""
    if quant_config is None:
        return None
    from flliper.srt.environ import envs

    if not envs.FLLIPER_HC_MIXER_CKPT_QUANT.get():
        return None
    explicit = getattr(quant_config, "_explicit_target_scheme", None)
    if not callable(explicit):
        return None
    for half in ("input_mix_weight_down", "input_mix_weight_up"):
        if explicit(f"{module_prefix}.{half}") is None:
            return None
    return quant_config


def hc_mixer_formhp_fp8_on() -> bool:
    """Form B host (formhp-fp8-1026): the mixers belong to the dense set the online FP8 quantiser converts
    (formhp_dense_quant ``input_mix_weight_(up|down)``, 1.19 GiB BF16), so they are built as ReplicatedLinear --
    the only way a LinearBase construction seam can give them the FP8 method -- whenever that seam is armed for the
    dense set (only while the Form B host builds its target model). The quantized-mixer forward (Task #46) is the one
    that runs them through their linear method.

    formhp-sharedhc-1030: under FLLIPER_FORMHP_SHARED_HC_QUANT=bf16 (default) the seam keeps them on the unquantized
    method (BF16 weights) but they are STILL built as ReplicatedLinear: the quantized-mixer forward runs the mix in row
    blocks (hc_mix_transient, the formb22 OOM fix the plan's hc-mix transient post prices); the nn.Linear path would run
    the unblocked torch.compile chain at a 16k-row prefill chunk. The FP8 fused mix / read decline by name."""
    from flliper.srt import formhp_dense_quant as _fdq

    a = _fdq.armed()
    return a is not None and a.dense


#: formhp-sharedhc-1030: the FP8-only fused HC paths already named for BF16 mixers in this process (one line per path)
_BF16_MIXER_NOTED: set = set()


def _bf16_mixers(down, up) -> bool:
    """Both mixers hold BF16 / FP16 weights through an unquantized linear method (FLLIPER_FORMHP_SHARED_HC_QUANT=bf16 on the
    Form B host: built as ReplicatedLinear because the dense seam was armed, kept BF16 by the switch)."""
    wd, wu = getattr(down, "weight", None), getattr(up, "weight", None)
    return (isinstance(wd, torch.Tensor) and isinstance(wu, torch.Tensor)
            and wd.dtype in (torch.bfloat16, torch.float16) and wu.dtype in (torch.bfloat16, torch.float16))


def hc_fused_bf16_on() -> bool:
    """formhp-hcbf16-1030: ``FLLIPER_FORMHP_HC_FUSED_BF16`` (default on) -- BF16 mixers take the fused HC read (hc_read_fused, WQ=False)
    and the fused mix (hc_mix_fp8_fused.fused_hc_mix_bf16) like the FP8 mixers did; 0 = the unfused chains (Notaus / A/B)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_HC_FUSED_BF16.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return True


def note_bf16_mixer_decline(path: str) -> None:
    """One INFO line per process and fused path that does NOT serve the BF16 mixers (formhp-sharedhc-1030; formhp-hcbf16-1030: only
    while FLLIPER_FORMHP_HC_FUSED_BF16=0 -- no silent fall to a slower path)."""
    if path in _BF16_MIXER_NOTED:
        return
    _BF16_MIXER_NOTED.add(path)
    import logging

    what = {
        "mix": "FORMHP-HC-MIX (fused mix) OFF -> unfused BF16 mix chain in row blocks (hc_norm + down GEMM + silu + up GEMM + "
               "sigmoid/gate/mean)",
        "read": "FORMHP-HC-READ (fused read: pending combine + hc_norm + mix + router / shared-gate fold) OFF -> today's "
                "chain (combine kernel, hc_norm, BF16 mix, router GEMM + top-k, shared gate)",
    }.get(path, path)
    logging.getLogger(__name__).info("FORMHP-SHARED-HC hc mixers are BF16 (FLLIPER_FORMHP_SHARED_HC_QUANT=bf16), "
                                     "FLLIPER_FORMHP_HC_FUSED_BF16=0: %s", what)


def note_bf16_mixer_fused(path: str) -> None:
    """formhp-hcbf16-1030: one INFO line per process and fused path that serves the BF16 mixers (which path runs, named once)."""
    key = "fused:" + path
    if key in _BF16_MIXER_NOTED:
        return
    _BF16_MIXER_NOTED.add(key)
    import logging

    what = {
        "mix": "FORMHP-HC-MIX fused mix ON for BF16 mixers (K1 = the module's BF16 down GEMM, K2 = silu + up dot + sigmoid + gate + mean "
               "in one kernel, WQ=False)",
        "read": "FORMHP-HC-READ fused read ON for BF16 mixers (pending combine + hc_norm + down + up + mix + inject dots, FFN read + router "
                "/ top-k / shared gate, ONE kernel, WQ=False)",
    }.get(path, path)
    logging.getLogger(__name__).info("FORMHP-HC-BF16 %s (FLLIPER_FORMHP_HC_FUSED_BF16=1; 0 = the unfused chain)", what)


_HC_COMPILED: dict = {}


def _hc_compiled(name: str, fn):
    """(137) the compiled form of ``fn`` -- compiled at the first ask of the process, the same wrapper for every instance after it."""
    c = _HC_COMPILED.get(name)
    if c is None:
        c = _HC_COMPILED[name] = torch.compile(fn)
    return c


def hc_compile_dynamic_rows_on() -> bool:
    """FLLIPER_ENABLE_HC_COMPILE_DYNAMIC_ROWS (P-HC-DYNROWS, 30.09.): the
    torch.compile fallbacks of :class:`GatedResidual` (``_mix_compute`` for
    rows > 16 without the sm_100 CuTe mix, ``_combine_compute`` without the
    JIT combine) take the row count as a dynamic dimension from their first
    call. Measured reason (NF y4k 09301110 / y4l 09301150, P logs, PP2 = sm86,
    the model-level mixer of the last stage): FWD-TIMING-PREFILL other_ms
    1265.7 / 1228.1 on the first forward (16384 rows: a static compile), 328.9
    / 332.2 on the second (65 rows: the automatic-dynamic RECOMPILE), 5-8 ms
    after. Desk (CPU inductor): the stock wrapper builds 2 graphs over rows
    16384, 65, 8258, 16, 17; with the rows marked dynamic 1 graph, bytes equal
    to the static compile at every row count. Off until metal."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_ENABLE_HC_COMPILE_DYNAMIC_ROWS.get())


def _mark_rows_dynamic(*tensors: torch.Tensor) -> None:
    # maybe_: a row count dynamo must specialise (0/1) specialises instead of
    # raising; every tensor carrying the rows is marked, so no unmarked twin
    # pins the symbol back to a constant
    for t in tensors:
        torch._dynamo.maybe_mark_dynamic(t, 0)


class HyperConnectionConfig(msgspec.Struct, frozen=True):
    hc_count: int = 4
    hidden_size: int = 64
    params_dtype: torch.dtype = torch.bfloat16
    mtp_hc: bool = False
    hc_lowrank: int = 16
    rms_norm_eps: float = 1e-6
    hc_per_branch_norm: bool = False


class GroupedGemmaRMSNorm(nn.Module):
    def __init__(
        self, hidden_size: int, eps: float = 1e-6, group_size: Optional[int] = None
    ):
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
        self.group_size = group_size
        self.weight.weight_loader = self._weight_loader
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = group_size if group_size is not None else hidden_size
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def _weight_loader(self, param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._jit_group_size is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from flliper.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(
                x, self.weight, self._jit_group_size, self.variance_epsilon
            )
        input_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
            x_norm = x_float * torch.rsqrt(variance + self.variance_epsilon)
        else:
            x_grouped = x_float.reshape(
                *x_float.shape[:-1],
                x_float.shape[-1] // self.group_size,
                self.group_size,
            )
            variance = x_grouped.pow(2).mean(dim=-1, keepdim=True)
            x_norm = (
                x_grouped * torch.rsqrt(variance + self.variance_epsilon)
            ).flatten(-2)
        return (x_norm * (1.0 + self.weight.float())).to(input_dtype)


class HyperConnectionBase(nn.Module):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
    ):
        super().__init__()

        self.config = config
        self.hc_count = config.hc_count
        if config.mtp_hc and role is not None and "mtp" in role:
            self.hc_count = self.hc_count + 1
        self.hidden_size = config.hidden_size
        self.params_dtype = config.params_dtype

    def mix(self, hyper_input: torch.Tensor):
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        mixed_input = hyper_input.view(
            *hyper_input.shape[:-1], self.hc_count, self.hidden_size
        ).mean(dim=-2)
        return mixed_input, hyper_input

    def combine(
        self, block_output: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        assert residual.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        residual_reshaped = residual.view(
            *residual.shape[:-1], self.hc_count, self.hidden_size
        )
        combined_output = residual_reshaped + block_output.unsqueeze(-2)
        combined_output = combined_output.view(
            *residual.shape[:-1], self.hc_count * self.hidden_size
        )
        return combined_output


class GatedResidual(HyperConnectionBase):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
        quant_config=None,
        prefix: str = "",
    ):
        super().__init__(config, use_mix, use_combine, role)
        self._mix_quantized = False
        self._hc_clock_key = prefix  # formhp-hcclock-1028: names this read's FORMHP-HCCLOCK slot (layer, attn / ffn)

        norm_dim = (
            self.config.hidden_size * self.hc_count
            if self.config.hc_per_branch_norm
            else self.config.hidden_size
        )
        norm_group_size = (
            self.config.hidden_size if self.config.hc_per_branch_norm else None
        )
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_dim, eps=self.config.rms_norm_eps, group_size=norm_group_size
        )

        if use_mix and (hc_mixer_int8_on(quant_config) or hc_mixer_formhp_fp8_on()):
            from flliper.srt.layers.linear import ReplicatedLinear

            self.input_mix_weight_down = ReplicatedLinear(
                self.hidden_size * self.hc_count,
                self.config.hc_lowrank,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.input_mix_weight_down" if prefix else "input_mix_weight_down",
                params_dtype=config.params_dtype,
            )
            self.input_mix_weight_up = ReplicatedLinear(
                self.config.hc_lowrank,
                self.hc_count * self.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.input_mix_weight_up" if prefix else "input_mix_weight_up",
                params_dtype=config.params_dtype,
            )
            self._mix_quantized = True
            self._jit_mix_ok = False
            self._mix_up_weight_padded = None
            # formhp-hcint8-1101: the loader keeps an INT8 group checkpoint mixer row-major (codes + group scales) for the fused read
            self.input_mix_weight_down._formhp_hc_mixer = True
            self.input_mix_weight_up._formhp_hc_mixer = True
        elif use_mix:
            self.input_mix_weight_down = nn.Linear(
                self.hidden_size * self.hc_count,
                self.config.hc_lowrank,
                bias=False,
                device=torch.cuda.current_device(),
                dtype=config.params_dtype,
            )
            self.input_mix_weight_up = nn.Linear(
                self.config.hc_lowrank,
                self.hc_count * self.hidden_size,
                bias=False,
                device=torch.cuda.current_device(),
                dtype=config.params_dtype,
            )
        if use_mix and not self._mix_quantized:
            lowrank = self.config.hc_lowrank
            self._jit_mix_ok = (
                torch.cuda.is_available()
                # The CuTe split-K pair is tcgen05 (sm_100 family) only.
                and torch.cuda.get_device_capability()[0] == 10
                and (self.hc_count * self.hidden_size) % 2048 == 0
                and self.hidden_size % 8 == 0
                and lowrank > 0
                and lowrank % 8 == 0
            )
            self._mix_up_weight_padded = None

        if use_combine:
            self.block_inject_weight = nn.Linear(
                self.hidden_size * self.hc_count,
                self.hc_count,
                bias=False,
                device=torch.cuda.current_device(),
                dtype=config.params_dtype,
            )
            # hc_combine rejects other shapes; device and dtype are checked per call.
            self._jit_combine_ok = (
                self.hidden_size % 8 == 0
                and (self.hc_count * self.hidden_size) % 2048 == 0
            )
            vecs = self.hc_count * self.hidden_size // 8
            self._split_combine_ok = (
                self._jit_combine_ok
                and vecs % (8 * 160) == 0
                and (self.hidden_size // 8) % (vecs // 8) == 0
            )

        def _mix_compute(
            hyper_input_normed: torch.Tensor,
            input_mix_weight_down: torch.Tensor,
            input_mix_weight_up: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            input_mix_weight = F.silu(
                F.linear(hyper_input_normed, input_mix_weight_down) / hc
            )
            input_mix_weight = F.linear(input_mix_weight, input_mix_weight_up)
            input_mix_weight = torch.sigmoid(input_mix_weight)
            input_mix_weight = input_mix_weight.unflatten(-1, (hc, hs))
            output = (
                input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))
            ).mean(dim=-2)
            return output

        def _combine_compute(
            block_output: torch.Tensor,
            residual: torch.Tensor,
            normed_residual: torch.Tensor,
            block_inject_weight: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            R = residual.unflatten(-1, (hc, hs))
            block_inject_weight_out = 2 * torch.sigmoid(
                F.linear(normed_residual, block_inject_weight) / hc
            )
            injection = block_output.unsqueeze(-2) * block_inject_weight_out.unsqueeze(
                -1
            )
            return (R + injection).flatten(-2)

        # formhp-pf2b-stagebuild-1124 (137): ONE compiled wrapper per process for each of the two functions. They are pure (no state of the
        # module: every tensor is an argument), every instance defines the same code object, and torch's compile cache is keyed by that code
        # object -- but ``torch.compile()`` itself copies the compiler's whole config at every call (py-spy, the PF2b stage build:
        # compile -> get_compiler_config -> get_config_copy -> deepcopy, ~0.1 s of a stage card's 0.55 s for its 18 hyper connections).
        self._mix_compute = _hc_compiled("mix", _mix_compute)
        self._combine_compute = _hc_compiled("combine", _combine_compute)
        self._compile_dynamic_rows = hc_compile_dynamic_rows_on()

    def _mix_quantized_rows(self, hyper_input_normed: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The quantized mix of ONE row block (Task #46: the quantized mixers answer through their own apply; the math is
        ``_mix_compute``'s, unfused), with the transient of the unfused chain removed (formb22): each intermediate is freed as soon as its consumer
        ran, and the sigmoid and the gate multiply run in place in the ``up`` buffer -- the same arithmetic and rounding as the out-of-place ops, so
        the result is bit-identical. Peak per row: layers/hc_mix_transient.py."""
        hc, hs = self.hc_count, self.hidden_size
        _t = _sp_begin()
        down = self.input_mix_weight_down(hyper_input_normed)
        down = down[0] if isinstance(down, tuple) else down  # formhp-hcgeneric-1101: ReplicatedLinear (out, bias) or a plain nn.Linear
        _sp_end(_t, "hc.mix_down")
        dense_mark("~down")  # FORMHP-DENSECLOCK-FINE: the down GEMV ends here
        _t = _sp_begin()
        w = F.silu(down / hc)
        del down
        up = self.input_mix_weight_up(w)
        up = up[0] if isinstance(up, tuple) else up
        del w
        _sp_end(_t, "hc.mix_silu_up")
        _t = _sp_begin()
        if up.dtype == hyper_input_normed.dtype and up.is_contiguous():
            gate = torch.sigmoid(up, out=up).unflatten(-1, (hc, hs))
            gate.mul_(hyper_input_normed.unflatten(-1, (hc, hs)))
            if out is not None and out.dtype == gate.dtype:
                mixed_input = torch.mean(gate, dim=-2, out=out)
            else:
                mixed_input = gate.mean(dim=-2)
        else:  # a dtype mix the in-place ops would change: the plain statements
            w = torch.sigmoid(up).unflatten(-1, (hc, hs))
            mixed_input = (w * hyper_input_normed.unflatten(-1, (hc, hs))).mean(dim=-2)
        _sp_end(_t, "hc.mix_gate")
        if out is not None and mixed_input.data_ptr() != out.data_ptr():
            out.copy_(mixed_input)  # the block's rows land in the caller's output either way
            return out
        return mixed_input.to(self.params_dtype)

    def _mix_quantized_unfused(self, hyper_input_normed: torch.Tensor) -> torch.Tensor:
        """The unfused quantized mix in row blocks (formb22 OOM: a 16k-row prefill chunk allocated 1050 MiB here). Every op is row-wise and the
        blocks are an even split (never a <= 16-row block, which would take the W8A16 lane the unblocked rows did not). For the FP8 mixers (their
        GEMV / W8A8 kernels are row-wise, the tile fixed) the blocked result is bit-identical to the unblocked one; for BF16 mixers through cuBLAS
        it is NOT guaranteed -- the GEMM's algorithm and its BF16 output depend on M, and a block runs at another M than the whole
        (formhp-hcmixm-1101: the prefill self-test therefore judges the fused mix against ``_mix_quantized_rows`` at the SAME M); the block size comes from a transient budget (``FLLIPER_FORMHP_HC_MIX_BLOCK_MIB``, 0 = one block)."""
        from flliper.srt.layers import hc_mix_transient as tr

        rows = int(hyper_input_normed.shape[0])
        try:
            from flliper.srt.environ import envs

            budget = int(envs.FLLIPER_FORMHP_HC_MIX_BLOCK_MIB.get())
        except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
            budget = tr.DEFAULT_BLOCK_MIB
        lowrank = getattr(self.input_mix_weight_down, "output_size", None) or getattr(getattr(self, "config", None), "hc_lowrank", 320)
        blk = tr.block_rows(rows, budget, self.hc_count, self.hidden_size, int(lowrank), int(hyper_input_normed.element_size()))
        if blk >= rows:
            return self._mix_quantized_rows(hyper_input_normed)
        out = hyper_input_normed.new_empty((rows, self.hidden_size))
        i0 = 0
        for n in tr.block_sizes(rows, blk):
            self._mix_quantized_rows(hyper_input_normed[i0:i0 + n], out[i0:i0 + n])
            i0 += n
        return out.to(self.params_dtype)

    def _mix_fused(self, hyper_input_normed: torch.Tensor) -> Optional[torch.Tensor]:
        """The fused FP8 mix (layers/hc_mix_fp8_fused.py) or ``None`` (CPU, switch off, rows over the cap, mixers that are not the online-FP8
        dense method, kernels decline, failed self-test, or not validated yet while a capture runs -- a capture cannot synchronise, the
        eager warm-up validates)."""
        from flliper.srt.layers import hc_mix_fp8_fused as fm

        st = fm.FusedMixState
        if not hyper_input_normed.is_cuda or not fm._HAS_TRITON:
            return None
        from flliper.srt.environ import envs

        if not envs.FLLIPER_FORMHP_HC_FUSED_MIX.get():
            return None
        if hyper_input_normed.shape[0] > min(fm.MAX_ROWS, int(envs.FLLIPER_FORMHP_HC_FUSED_MAX_ROWS.get())) and not (
                fm.hc_prefill_on() and fm.hc_fused_on() and _bf16_mixers(getattr(self, "input_mix_weight_down", None),
                                                                          getattr(self, "input_mix_weight_up", None))):   # formhp-hcfuse-1031: BF16 mixers also at prefill sizes
            return None
        down, up = self.input_mix_weight_down, self.input_mix_weight_up
        if not (getattr(down, "_formhp_dense_fp8", False) and getattr(up, "_formhp_dense_fp8", False)):
            if _bf16_mixers(down, up) and down.weight.dtype == hyper_input_normed.dtype and up.weight.dtype == hyper_input_normed.dtype:
                if hc_fused_bf16_on():
                    return self._mix_fused_bf16(hyper_input_normed)
                note_bf16_mixer_decline("mix")
            return None
        if st.ok is False or getattr(down, "bias", None) is not None or getattr(up, "bias", None) is not None:
            return None
        wd, sd, wu, su = down.weight.t(), down.weight_scale, up.weight.t(), up.weight_scale
        if st.ok is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            import logging

            ok, why = fm.selftest(wd, sd, wu, su, self.hc_count, self.hidden_size, dtype=hyper_input_normed.dtype,
                                  unfused=self._mix_quantized_unfused)
            st.ok = bool(ok)
            logging.getLogger(__name__).info("FORMHP-HC-MIX self-test %s (%s)", "PASSED" if ok else "FAILED -> unfused mixers", why)
            if not ok:
                return None
        return fm.fused_hc_mix_fp8(hyper_input_normed, wd, sd, wu, su, self.hc_count, self.hidden_size)

    def _mix_down_rows(self, n: torch.Tensor) -> torch.Tensor:
        """K1 of the BF16 fused mix: the down mixer's own linear method (the unfused chain's down GEMM, bit-identical)."""
        out, _ = self.input_mix_weight_down(n)
        return out

    def _mix_fused_bf16(self, hyper_input_normed: torch.Tensor) -> Optional[torch.Tensor]:
        """formhp-hcbf16-1030: the fused mix over BF16 mixers (``fm.fused_hc_mix_bf16``), self-tested once before the first capture against
        the fp32 oracle and the unfused chain at every row count; a failure keeps the unfused chain with an ERROR line."""
        from flliper.srt.layers import hc_mix_fp8_fused as fm

        st = fm.FusedMixState
        if st.ok_bf16 is False:
            return None
        down, up = self.input_mix_weight_down, self.input_mix_weight_up
        if getattr(down, "bias", None) is not None or getattr(up, "bias", None) is not None:
            return None
        if hyper_input_normed.shape[0] > fm.MAX_ROWS:
            # formhp-hcfuse-1031: prefill-size rows (big-tile K2): its own verdict, rows 65 / 300 / 2048 against the fp32 oracle; a failure
            # keeps only the prefill mix unfused (the decode kernels keep their verdict)
            if st.ok_bf16_prefill is False:
                return None
            if st.ok_bf16_prefill is None:
                if torch.cuda.is_current_stream_capturing():
                    return None
                import logging

                try:
                    # formhp-hcmixm-1101 (formb230n, rows=2048 only; 65 and 300 passed with FUSED == UNFUSED to the last digit):
                    # the baseline is the unfused chain at the SAME row count in ONE block (``_mix_quantized_rows``), not the row-blocked
                    # ``_mix_quantized_unfused``. At 2048 rows the blocked chain runs its down / up GEMMs at M = 1024 and the fused read's K1 at
                    # M = 2048: cuBLAS picks another algorithm per M, and its BF16 output (reduced-precision reductions: equal=0.77 against the
                    # fp64 oracle for BOTH) moves with it -- mean_abs 3.428e-4 vs 3.351e-4 is that GEMM's noise (the shared K1 stage, > 100x the
                    # error K2 adds), not K2's. Each stage is judged against today's implementation of that stage on the SAME input.
                    ok, why = fm.selftest(down.weight, None, up.weight, None, self.hc_count, self.hidden_size, dtype=hyper_input_normed.dtype,
                                          unfused=self._mix_quantized_rows, down_fn=self._mix_down_rows, rows=fm.NM_ROWS_PREFILL, seeds=(0,))
                except Exception as exc:  # noqa: BLE001
                    ok, why = False, f"self-test raised {type(exc).__name__}: {exc}"
                st.ok_bf16_prefill = bool(ok)
                (logging.getLogger(__name__).info if ok else logging.getLogger(__name__).error)(
                    "FORMHP-HC-MIX BF16 prefill self-test %s (%s)", "PASSED -> K2 (silu + up + sigmoid + gate + mean) in one kernel at prefill sizes"
                    if ok else "FAILED -> unfused prefill mix", why)
                if not ok:
                    return None
            return fm.fused_hc_mix_bf16(hyper_input_normed, down.weight, up.weight, self.hc_count, self.hidden_size,
                                        down_fn=self._mix_down_rows)
        if st.ok_bf16 is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            import logging

            try:
                ok, why = fm.selftest(down.weight, None, up.weight, None, self.hc_count, self.hidden_size, dtype=hyper_input_normed.dtype,
                                      unfused=self._mix_quantized_unfused, down_fn=self._mix_down_rows)
            except Exception as exc:  # noqa: BLE001 -- formhp-hcfuse-1031: a self-test that cannot run is not a pass
                ok, why = False, f"self-test raised {type(exc).__name__}: {exc}"
            st.ok_bf16 = bool(ok)
            (logging.getLogger(__name__).info if ok else logging.getLogger(__name__).error)(
                "FORMHP-HC-MIX BF16 self-test %s (%s)", "PASSED" if ok else "FAILED -> unfused BF16 mix chain", why)
            if not ok:
                return None
            note_bf16_mixer_fused("mix")
        return fm.fused_hc_mix_bf16(hyper_input_normed, down.weight, up.weight, self.hc_count, self.hidden_size,
                                    down_fn=self._mix_down_rows)

    # ------------------------------------------------------------------ formhp-hcread-1026: the fused READ (layers/hc_read_fused.py)
    def read(self, hyper_input: torch.Tensor, pending=None, moe=None):
        """``mix`` with the previous half's combine (``pending``: an ``HcPending``) folded in, as ONE kernel when the fused read serves
        (FORMHP-HC-READ): returns ``(mixed, HcReadRes(x', inject dots))`` and, for an FFN read of an eligible MoE block ``moe``, leaves the
        router's ids / weights and the shared expert's gate on ``moe`` (``_hc_routed`` / ``_hc_gate_sh``, consumed by the host route and
        ``_forward_shared_experts``). A prompt's rows: the prompt kernels (layers/hc_read_prompt). Otherwise today's chain: the pending combine applied, then ``mix``."""
        prompt = self._read_prompt(hyper_input, pending)
        if prompt is not None:
            return prompt
        _t = _sp_begin()
        fused = self._read_fused(hyper_input, pending, moe)
        if fused is not None:
            _sp_end(_t, "hc.read_fused")
            return fused
        if pending is not None:
            _t = _sp_begin()
            hyper_input = pending.apply(hyper_input)
            _sp_end(_t, "hc.apply")
        return self.mix(hyper_input)

    def _read_prompt(self, hyper_input: torch.Tensor, pending):
        from flliper.srt.layers import hc_read_prompt

        return hc_read_prompt.read(self, hyper_input, pending)

    def _hc_read_tune(self, hr, moe, again: bool = False) -> None:
        """formhp-fenster2-1027 (HC-READ-TUNE): persistent CTAs per SM measured on the card once the read passed its self-test (and once
        more when the router fold passed: the FFN read is the longer one). One named line either way; any failure keeps one CTA per SM."""
        import logging

        log = logging.getLogger(__name__)
        st = hr.HcReadState
        if (st.tuned and not again) or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
            return
        if not hr.tune_enabled():
            st.tuned = True
            log.info("%s OFF (FLLIPER_FORMHP_HC_READ_TUNE=0): one CTA per SM", hr.TUNE_TAG)
            return
        try:
            best, why = hr.tune_grid(self, moe)
        except Exception as exc:  # noqa: BLE001 -- one CTA per SM is always correct
            st.grid_mult, st.tuned = 1, True
            log.error("%s FAILED -> one CTA per SM (%s: %s)", hr.TUNE_TAG, type(exc).__name__, exc)
            return
        log.info("%s grid=x%d CTAs per SM (%s)", hr.TUNE_TAG, best, why)

    def _read_fused(self, x: torch.Tensor, pending, moe):
        from flliper.srt.layers import hc_read_fused as hr

        st = hr.HcReadState
        # formhp-hcgeneric-1101: plain nn.Linear BF16 / FP16 mixers (the GGUF boot: hc=bf16[194], built without a quant config) take the
        # same fused read as the ReplicatedLinear BF16 mixers of NVFP4 / AWQ -- the kernel reads [L, D] / [D, L] row-major either way; the
        # read declined them on ``_mix_quantized`` alone (formb229d GGUF: 0 HC-READ self-test lines)
        plain = (not self._mix_quantized and _bf16_mixers(getattr(self, "input_mix_weight_down", None),
                                                          getattr(self, "input_mix_weight_up", None)))
        if (st.ok is False or not x.is_cuda or not hr.available() or not (self._mix_quantized or plain)
                or getattr(self, "block_inject_weight", None) is None):
            return None
        if not 0 < x.shape[0] <= hr.MAX_ROWS or x.dim() != 2:
            return None
        down, up = self.input_mix_weight_down, self.input_mix_weight_up
        bf16 = False
        int8 = getattr(down, "hc_codes", None) is not None and getattr(up, "hc_codes", None) is not None
        if int8:
            # formhp-hcint8-1101: INT8 group mixers as the checkpoint ships them (int4 AutoRound) -- the same kernel, WI8 decode
            if getattr(down, "hc_scales", None) is None or down.hc_scales.dtype != x.dtype:
                return None
        elif not (getattr(down, "_formhp_dense_fp8", False) and getattr(up, "_formhp_dense_fp8", False)):
            if not _bf16_mixers(down, up):
                return None
            if not hc_fused_bf16_on():
                note_bf16_mixer_decline("read")
                return None
            if down.weight.dtype != x.dtype or up.weight.dtype != x.dtype:
                return None
            bf16 = True   # formhp-hcbf16-1030: the same kernel with the BF16 weights (WQ=False)
        if getattr(down, "bias", None) is not None or getattr(up, "bias", None) is not None:
            return None
        from flliper.srt.environ import envs

        if not envs.FLLIPER_FORMHP_HC_READ.get():
            return None
        rp = hr.router_params(moe) if moe is not None and st.router_ok is not False else None
        if st.csplit_ok is None and hr.csplit_on() and not torch.cuda.is_current_stream_capturing():
            # formhp-hccsplit-1028: the split phase C bit for bit against the loop, before the read's own self-test runs with it
            import logging

            ok_cs, why_cs = hr.csplit_selftest(self, moe if rp is not None else None)
            st.csplit_ok = bool(ok_cs)
            (logging.getLogger(__name__).info if ok_cs else logging.getLogger(__name__).error)(
                "FORMHP-HC-READ-CSPLIT self-test %s (%s)", "PASSED -> phase C per (column block, branch)" if ok_cs else "FAILED -> phase C loop", why_cs)
        if st.bgroup_ok is None and hr.bgroup_on() and not torch.cuda.is_current_stream_capturing():
            # formhp-hcbgroup-1028: phase B with 4 down blocks per item bit for bit against one block per item
            import logging

            ok_bg, why_bg = hr.bgroup_selftest(self, moe if rp is not None else None)
            st.bgroup_ok = bool(ok_bg)
            (logging.getLogger(__name__).info if ok_bg else logging.getLogger(__name__).error)(
                "FORMHP-HC-READ-BGROUP self-test %s (%s)", "PASSED -> phase B 4 down blocks per item" if ok_bg else "FAILED -> phase B one block per item", why_bg)
        if st.dfast_ok is None and rp is not None and hr.dfast_on() and not torch.cuda.is_current_stream_capturing():
            # formhp-hcdfast-1028: the FFN read's gate split + one-reduction top-k bit for bit against the gate loop + max/min top-k
            import logging

            ok_df, why_df = hr.dfast_selftest(self, moe)
            st.dfast_ok = bool(ok_df)
            (logging.getLogger(__name__).info if ok_df else logging.getLogger(__name__).error)(
                "FORMHP-HC-READ-DFAST self-test %s (%s)", "PASSED -> gate split + one-reduction top-k" if ok_df else "FAILED -> gate loop + max/min top-k", why_df)
        if (hr.rowchunk_on() and not torch.cuda.is_current_stream_capturing()
                and (st.rowchunk_ok is None or (rp is not None and st.rowchunk_ok and st.rowchunk_router_ok is None))):
            # formhp-hcrowchunk-1029: the up / router dots in 16-row chunks bit for bit against the whole tiles -- once on the first read
            # (attention: phase C) and once more on the first FFN read with the router (phase D's router dot); any failure keeps the tiles
            import logging

            ok_rc, why_rc = hr.rowchunk_selftest(self, moe if rp is not None else None)
            if rp is not None:
                st.rowchunk_router_ok = bool(ok_rc)
            st.rowchunk_ok = bool(ok_rc) if st.rowchunk_ok is None else bool(st.rowchunk_ok and ok_rc)
            (logging.getLogger(__name__).info if ok_rc else logging.getLogger(__name__).error)(
                "FORMHP-HC-READ-ROWCHUNK self-test %s (%s)",
                "PASSED -> up / router dots in 16-row chunks (peak shared memory <= 48 KB: two CTAs per SM on sm_120)" if ok_rc
                else "FAILED -> whole-tile dots", why_rc)
        if (hr.sync_on() and not torch.cuda.is_current_stream_capturing()
                and (st.sync_ok is None or (rp is not None and st.sync_ok and st.sync_router_ok is None))):
            # formhp-hcsync-1101: acquire polling + per-branch / per-tile dependency counters + adaptive phase-B grouping, bit for bit
            # against the base form -- once on the first read and once more on the first FFN read (router / gate waits per tile)
            import logging

            ok_sy, why_sy = hr.sync_selftest(self, moe if rp is not None else None)
            if rp is not None:
                st.sync_router_ok = bool(ok_sy)
            st.sync_ok = bool(ok_sy) if st.sync_ok is None else bool(st.sync_ok and ok_sy)
            (logging.getLogger(__name__).info if ok_sy else logging.getLogger(__name__).error)(
                "FORMHP-HC-READ-SYNC self-test %s (%s)",
                "PASSED (bit-identical; which levers RUN is the timed verdict below)" if ok_sy
                else "FAILED -> global counters, RMW polling", why_sy)
        kind_sy = "ffn" if rp is not None else "attn"
        if (hr.sync_on() and st.sync_ok is True and kind_sy not in st.sync_tuned and not torch.cuda.is_current_stream_capturing()):
            # formhp-hcsync-1101 (formb230o: all three levers on were SLOWER, attention read +4-5 us): time the base form and every lever
            # combination of this read kind on the layer's own weights (CUDA stamps, L2 flushed), keep the fastest per rows class; the base
            # form is the fallback. Log: every time.
            import logging

            try:
                n_sy, why_sy2 = hr.sync_tune(self, moe if rp is not None else None, kinds=(kind_sy,))
            except Exception as exc:  # noqa: BLE001 -- a timing that cannot run leaves the base form
                n_sy, why_sy2 = 0, f"{type(exc).__name__}: {exc}"
            st.sync_tuned.add(kind_sy)
            logging.getLogger(__name__).info("FORMHP-HC-READ-SYNC-TUNE %s read, %d rows classes decided: %s", kind_sy, n_sy, why_sy2)
        if st.ok is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            import logging

            try:
                ok, router_ok, why = hr.selftest(self, moe if rp is not None else None)
            except Exception as exc:  # noqa: BLE001 -- formhp-hcfuse-1031: a self-test that cannot run is not a pass; today's chain serves, no crash
                ok, router_ok, why = False, False, f"self-test raised {type(exc).__name__}: {exc}"
            st.ok = bool(ok)
            if rp is not None or router_ok is False:
                st.router_ok = router_ok
            (logging.getLogger(__name__).info if ok else logging.getLogger(__name__).error)(
                "FORMHP-HC-READ self-test %s%s (%s)", "[BF16 mixers] " if bf16 else "",
                "PASSED" if ok else "FAILED -> hc_norm + mix + combine kernels (today's chain)", why)
            if not ok:
                return None
            if x.is_cuda and torch.cuda.is_available():
                # formhp-hcfuse-1031: the read as the windows run it (CUDA graph) against the eager read, bit for bit; a difference keeps
                # today's chain for the process
                ok_c, why_c = hr.captured_selftest(self, moe if rp is not None and router_ok else None)
                (logging.getLogger(__name__).info if ok_c else logging.getLogger(__name__).error)(
                    "FORMHP-HC-READ captured self-test %s%s (%s)", "[BF16 mixers] " if bf16 else "",
                    "PASSED" if ok_c else "FAILED -> hc_norm + mix + combine kernels (today's chain)", why_c)
                if not ok_c:
                    st.ok = False
                    return None
            if bf16:
                note_bf16_mixer_fused("read")
            self._hc_read_tune(hr, moe if rp is not None and router_ok else None)
        elif rp is not None and st.router_ok is None:
            if torch.cuda.is_current_stream_capturing():
                rp = None
            else:
                import logging

                ok, router_ok, why = hr.selftest(self, moe)
                st.router_ok = bool(ok and router_ok)
                logging.getLogger(__name__).info("FORMHP-HC-READ router self-test %s (%s)",
                                                 "PASSED" if st.router_ok else "FAILED -> router as today", why)
                if st.router_ok:
                    self._hc_read_tune(hr, moe, again=True)
        if rp is not None and not st.router_ok:
            rp = None
        kind_ph = "ffn" if rp is not None else "attn"
        if (st.ok is True and hr.phases_on() and kind_ph not in st.phases_tuned and not torch.cuda.is_current_stream_capturing()):
            # formhp-hcphases-1101: the bit-identical scheduling alternatives of the read (phase-B down blocks per item, warps, split phase C, row
            # chunks, L2 prefetch) timed on the layer's own weights per rows class (CUDA stamps, L2 flushed); the base form is the fallback. The
            # isolated timing cannot see a displaced side stream: FORMHP-HC-READ-PHASES-LIVE names the effect on indexer_join in the first live windows.
            import logging

            try:
                n_ph, why_ph = hr.phases_tune(self, moe if rp is not None else None, kinds=(kind_ph,))
            except Exception as exc:  # noqa: BLE001 -- a timing that cannot run leaves the base form
                n_ph, why_ph = 0, f"{type(exc).__name__}: {exc}"
            st.phases_tuned.add(kind_ph)
            logging.getLogger(__name__).info("FORMHP-HC-READ-PHASES-TUNE %s read, %d rows classes with a non-base verdict: %s", kind_ph, n_ph, why_ph)
        kw = {}
        if rp is not None:
            kw = dict(router_w=rp["router_w"], gate_w=rp["gate_w"], top_k=rp["top_k"], renormalize=rp["renormalize"])
        wd, sd, wu, su = hr.mixer_operands(self)
        if not torch.cuda.is_current_stream_capturing():
            hr.prealloc(x.device, x.shape[1], int(wd.shape[0]), (0, int(rp["router_w"].shape[0])) if rp is not None else (0,),
                        x.dtype)
        kw["clock_slot"] = hr.clock_slot(getattr(self, "_hc_clock_key", ""), x.device)
        from flliper.srt.layers import hc_read_decode

        out = hc_read_decode.read(self, x, pending, rp) if bf16 else None  # qwen-v100-1223 (FORMHP-HC-QUEUE): the queued kernel, where the boot found it faster
        if out is None:
            out = hr.hc_read(x, pending, hr._norm_weight(self), wd, sd, wu, su,
                             self.block_inject_weight.weight, self.hc_count, self.hidden_size, float(self.hc_norm.variance_epsilon), **kw)
        if out is None:
            return None
        if rp is not None:
            moe._hc_routed = (out.mixed, out.ids, out.weights)
            moe._hc_gate_sh = (out.mixed, out.gate_sh) if out.gate_sh is not None else None
        return out.mixed, hr.HcReadRes(out.x, out.inj)

    def mix(self, hyper_input: torch.Tensor):
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        if hyper_input.shape[0] == 0:
            mixed_input = hyper_input.new_empty(
                (*hyper_input.shape[:-1], self.hidden_size), dtype=self.params_dtype
            )
            return mixed_input, (hyper_input, hyper_input)

        prompt = self._read_prompt(hyper_input, None)
        return prompt if prompt is not None else self._mix_today(hyper_input)

    def _mix_today(self, hyper_input: torch.Tensor):
        """hc_norm, then the mix: (mixed, the residuals of ``combine``)."""
        _t = _sp_begin()
        if self.config.hc_per_branch_norm:
            hyper_input_normed = self.hc_norm(hyper_input)
        else:
            hyper_input_normed = self.hc_norm(
                hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
            ).flatten(-2)
        _sp_end(_t, "hc.norm")
        dense_mark("~norm")  # FORMHP-DENSECLOCK-FINE (no-op unless the verify capture is armed): hc_norm ends here
        if self._mix_quantized:
            # formhp-dense-1026 (lever B): hc_norm + two kernels instead of the 11-15 unfused nodes below (FP8 mixers of the Form B host)
            _t = _sp_begin()
            fused = self._mix_fused(hyper_input_normed)
            if fused is not None:
                _sp_end(_t, "hc.mix_fused")
                return fused, (hyper_input, hyper_input_normed)
            _m = self._mix_quantized_unfused(hyper_input_normed)
            _sp_end(_t, "hc.mix_unfused")
            return _m, (hyper_input, hyper_input_normed)
        if (
            self._jit_mix_ok
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            and hyper_input_normed.shape[0] <= 24
        ):
            from flliper.kernels.ops.elementwise.hc_mix import (
                hc_mix,
                permute_pad_up_weight,
            )

            if self._mix_up_weight_padded is None:
                self._mix_up_weight_padded = permute_pad_up_weight(
                    self.input_mix_weight_up.weight, self.hc_count
                )
            mixed_input = hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight.data,
                self._mix_up_weight_padded,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif fused_hc_mix_supported(
            hyper_input_normed,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
        ):
            mixed_input = fused_hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        else:
            if getattr(self, "_compile_dynamic_rows", False):
                _mark_rows_dynamic(hyper_input_normed)
            mixed_input = self._mix_compute(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        return mixed_input, (hyper_input, hyper_input_normed)

    def combine(self, block_output: torch.Tensor, residuals) -> torch.Tensor:
        _t = _sp_begin()
        out = self._combine(block_output, residuals)
        _sp_end(_t, "hc.combine")
        return out

    def _combine(self, block_output: torch.Tensor, residuals) -> torch.Tensor:
        from flliper.srt.layers.hc_read_fused import HcReadRes, apply_pending

        if isinstance(residuals, HcReadRes):  # the fused read computed the inject dots already (formhp-hcread-1026)
            return apply_pending(residuals.x, block_output, residuals.inj)
        hyper_input, hyper_input_normed = residuals
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        if block_output.shape[0] == 0:
            return hyper_input.to(self.params_dtype)

        if (
            self._jit_combine_ok
            and block_output.is_cuda
            and block_output.dtype in (torch.bfloat16, torch.float16)
            and hyper_input.dtype == block_output.dtype
            and hyper_input_normed.dtype == block_output.dtype
            and self.block_inject_weight.weight.dtype == block_output.dtype
        ):
            if self._split_combine_ok and block_output.shape[0] <= 32:
                from flliper.kernels.ops.elementwise.hc_combine import (
                    hc_combine_split,
                )

                return hc_combine_split(
                    block_output,
                    hyper_input,
                    hyper_input_normed,
                    self.block_inject_weight.weight.data,
                    self.hc_count,
                    self.hidden_size,
                )
            from flliper.kernels.ops.elementwise.hc_combine import hc_combine

            return hc_combine(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                self.hc_count,
                self.hidden_size,
            )

        if getattr(self, "_compile_dynamic_rows", False):
            _mark_rows_dynamic(block_output, hyper_input, hyper_input_normed)
        updated_residuals = self._combine_compute(
            block_output,
            hyper_input,
            hyper_input_normed,
            self.block_inject_weight.weight,
            self.hc_count,
            self.hidden_size,
        ).to(self.params_dtype)
        return updated_residuals


HYPERCONNECTION_CLASS_DICT = {
    "hyperconnection_average": HyperConnectionBase,
    "gated_residual_simple": GatedResidual,
}
