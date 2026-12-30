import functools
import os
import subprocess
import warnings
from contextlib import ExitStack, contextmanager
from enum import IntEnum
from typing import Any, Optional


def _profile_default(name: str, fallback):
    """UNIFY S2/S3: a callable default for the switch ``name`` -- the value the
    published pdflip form's MODEL PROFILE gives it (pdflip/form.py
    PROFILE_SWITCH_DEFAULTS, derived from the registry rows), read at get()
    time (not cached: the form env is per group); ``fallback`` (the NF line's
    code default) without a form. An explicitly set env var never reaches this.
    pdflip.form is stdlib-only, so this stays light."""

    def _default():
        from flliper.srt.pdflip.form import profile_switch_default

        return profile_switch_default(name, fallback)

    _default.__name__ = f"_profile_default_{name}"
    return _default


_dense_repack_outside_pool_default = _profile_default(
    "FLLIPER_PDFLIP_DENSE_REPACK_OUTSIDE_POOL", True)


#: The 27B line's switch that armed its END-anchor hold (together with its
#: inner-anchor release, 479f6eccb0/c255e10ddb; the release half is the 27B
#: mamba-anchor policy and comes with the profile field ``mamba_anchor``).
_MAMBA_CARRIER_HOLD_27B_ALIAS = "FLLIPER_PDFLIP_MAMBA_INNER_ANCHOR_RELEASE"


def _mamba_carrier_hold_default() -> bool:
    """UNIFY S2: FLLIPER_PDFLIP_ENABLE_MAMBA_CARRIER_HOLD's default when unset --
    the 27B alias if set (``1/true/yes/on`` = hold, as on the 27B line), else
    the profile's default (pdflip/form.py), else True (the NF line's default)."""
    raw = os.environ.get(_MAMBA_CARRIER_HOLD_27B_ALIAS)
    if raw is not None and raw.strip():
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return _profile_default("FLLIPER_PDFLIP_ENABLE_MAMBA_CARRIER_HOLD", True)()


def _admission_wedge_recovery_default():
    """SCHALTER-HALBPORT 1002: FLLIPER_ADMISSION_WEDGE_RECOVERY_SECONDS's default
    when unset -- the seconds the published form's profile states (pdflip/form.py
    ModelProfile.admission_wedge_recovery_s: nextflash 2.0), else the env's own
    unset sentinel -1 (= the 60 s code default), unchanged in type."""
    val = _profile_default("FLLIPER_ADMISSION_WEDGE_RECOVERY_SECONDS", None)()
    return -1 if val is None else float(val)


@functools.lru_cache(maxsize=1)
def _default_hip() -> bool:
    """Lazy ROCm/HIP detection for platform-conditional env defaults.

    Avoids importing torch at environ import time (this module is intentionally
    stdlib-only and loaded very early). Resolved on first EnvField.get() that uses
    it as a default, by which point torch is already imported in any real run;
    falls back to False if torch is unavailable.
    """
    try:
        import torch

        return torch.version.hip is not None
    except Exception:
        return False


def _default_cache_subdir(name: str) -> str:
    """``$FLLIPER_CACHE_DIR/<name>``; asked when the switch is not set, so it follows the cache folder in force then."""
    return os.path.join(os.path.expanduser(envs.FLLIPER_CACHE_DIR.get()), name)


class EnvField:
    _allow_set_name = True

    def __init__(self, default: Any):
        self.default = default
        # NOTE: environ can only accept str values, so we need a flag to indicate
        # whether the env var is explicitly set to None.
        self._set_to_none = False

    def __set_name__(self, owner, name):
        assert EnvField._allow_set_name, "Usage like `a = envs.A` is not allowed"
        self.name = name

    def parse(self, value: str) -> Any:
        raise NotImplementedError()

    def _resolve_default(self) -> Any:
        # Support a callable default for lazily/platform-computed defaults
        # (e.g. EnvBool(_default_hip)); evaluated only when the env is unset.
        return self.default() if callable(self.default) else self.default

    def get(self) -> Any:
        value = os.getenv(self.name)

        # Explicitly set to None
        if self._set_to_none:
            assert value == str(None)
            return None

        # Not set, return default
        if value is None:
            return self._resolve_default()

        try:
            return self.parse(value)
        except ValueError as e:
            default = self._resolve_default()
            warnings.warn(
                f'Invalid value for {self.name}: {e}, using default "{default}"'
            )
            return default

    def is_set(self):
        return self.name in os.environ

    def set(self, value: Any):
        self._set_to_none = value is None
        os.environ[self.name] = str(value)

    @contextmanager
    def override(self, value: Any):
        backup_present = self.name in os.environ
        backup_value = os.environ.get(self.name)
        backup_set_to_none = self._set_to_none
        self.set(value)
        # review nf-rc33-extendkorridor-1022: restore in ``finally`` -- without it an exception inside the ``with``
        # (a red test body) left the variable set and poisoned every following module of the same pytest run
        # (22 follow-up failures in the author's first HEAD run)
        try:
            yield
        finally:
            if backup_present:
                os.environ[self.name] = backup_value
            else:
                os.environ.pop(self.name, None)
            self._set_to_none = backup_set_to_none

    def clear(self):
        os.environ.pop(self.name, None)
        self._set_to_none = False

    def __bool__(self):
        raise RuntimeError(
            "Please use `envs.YOUR_FLAG.get()` instead of `envs.YOUR_FLAG`"
        )

    def __len__(self):
        raise RuntimeError(
            "Please use `envs.YOUR_FLAG.get()` instead of `envs.YOUR_FLAG`"
        )


class EnvTuple(EnvField):
    def parse(self, value: str) -> tuple[str, ...]:
        return tuple(s.strip() for s in value.split(",") if s.strip())


class EnvStr(EnvField):
    def parse(self, value: str) -> str:
        return value


class EnvBool(EnvField):
    def parse(self, value: str) -> bool:
        value = value.lower()
        if value in ["true", "1", "yes", "y"]:
            return True
        if value in ["false", "0", "no", "n"]:
            return False
        raise ValueError(f'"{value}" is not a valid boolean value')


class EnvInt(EnvField):
    def parse(self, value: str) -> int:
        try:
            return int(value)
        except ValueError:
            raise ValueError(f'"{value}" is not a valid integer value')


class _DeprecatedEnvFallback:
    """Mixin for EnvField subclasses: if the canonical env var is not set,
    check *deprecated_name* and emit DeprecationWarning before reading it.

    Usage:
        FLLIPER_DSA_FUSE_TOPK = EnvBoolWithAlias(True, deprecated_name="FLLIPER_NSA_FUSE_TOPK")
    """

    def __init__(self, default: Any, deprecated_name: str):
        super().__init__(default)
        self.deprecated_name = deprecated_name

    def get(self) -> Any:
        if os.getenv(self.name) is None:
            fallback = os.getenv(self.deprecated_name)
            if fallback is not None:
                warnings.warn(
                    f"Environment variable '{self.deprecated_name}' is deprecated; "
                    f"use '{self.name}' instead. "
                    "The alias will be removed in a future release.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                os.environ[self.name] = fallback
        return super().get()


class EnvBoolWithAlias(_DeprecatedEnvFallback, EnvBool):
    pass


class EnvIntWithAlias(_DeprecatedEnvFallback, EnvInt):
    pass


class EnvFloat(EnvField):
    def parse(self, value: str) -> float:
        try:
            return float(value)
        except ValueError:
            raise ValueError(f'"{value}" is not a valid float value')


class EnvFloatVector(EnvField):
    """A float that may also be given per rank as a comma-list.

    ``"0.45"`` parses to the float ``0.45`` -- indistinguishable from
    :class:`EnvFloat`, so every existing reader and the default path are
    byte-identical. ``"0.485,0.42,0.42"`` parses to a tuple, one entry per
    tensor-parallel rank.

    ``get()`` deliberately REFUSES to answer once a vector is set. The value
    has a dozen readers, and a reader that has not been taught about ranks
    would otherwise compare a tuple against a float and either raise something
    obscure or, worse, silently size a buffer from the wrong number. Failing
    here names the sanctioned accessor instead. Use :meth:`get_vector` (or the
    helpers in ``flliper.srt.layers.moe.resident_fraction``) to read it.
    """

    def parse(self, value: str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        if not parts:
            raise ValueError(f"{self.name} is empty")
        out = []
        for p in parts:
            try:
                out.append(float(p))
            except ValueError:
                raise ValueError(f'"{p}" is not a valid float value in {self.name}')
        return out[0] if len(out) == 1 else tuple(out)

    def get(self):
        value = super().get()
        if isinstance(value, tuple):
            raise RuntimeError(
                f"{self.name} is set per rank ({','.join(str(v) for v in value)}), "
                f"so there is no single value to return. Read it through "
                f"flliper.srt.layers.moe.resident_fraction: "
                f"resident_fraction_for_rank(rank) for anything that sizes or "
                f"books memory, offload_active() for a plain is-offload-on check."
            )
        return value

    def get_vector(self) -> tuple:
        """The sanctioned reader: always a tuple, length 1 when scalar."""
        value = super().get()
        return value if isinstance(value, tuple) else (value,)


class ToolStrictLevel(IntEnum):
    """
    Defines the strictness levels for tool call parsing and validation.

    OFF: No strict validation
    FUNCTION: Enables structural tag constraints for all tools
    PARAMETER: Enforces strict parameter validation for all tools
    """

    OFF = 0
    FUNCTION = 1
    PARAMETER = 2


class PdFlipHeapCensus(IntEnum):
    """Where the sleep's gc census of the host heap runs (pdflip/heap_census.py).

    OFF: no census (the trim and its line stay)
    DEFER: on a daemon timer after the sleep answered -- off the flip's path
    INLINE: inside the sleep RPC, the form before fnFL2 H16
    """

    OFF = 0
    DEFER = 1
    INLINE = 2


class PresplitGcMode(IntEnum):
    """The per-layer host reclaim at the end of the expert presplit
    (layers.moe.expert_offload.presplit_host_reclaim).

    FULL: gc.collect() + malloc_trim(0), the form since 19.07.
    TRIM: malloc_trim(0) only
    """

    FULL = 0
    TRIM = 1


class Envs:
    # --- release layout (U3b): where the rig-specific trees live; neutral defaults ---
    # FLLIPER_RIG_ROOT: the directory under which a rig keeps its evidence / arbitration / worktree
    # trees (a rig sets $FLLIPER_RIG_ROOT); FLLIPER_MODELS_DIR: the model-weight directory (rig: its models
    # cache); FLLIPER_GPUQ_URL: the rig's GPU-window planner API; FLLIPER_RIG_HOST: ssh name of the
    # machine the rig scripts talk to (none by default: they ask for it).
    FLLIPER_RIG_ROOT = EnvStr("/srv/flliper")
    FLLIPER_MODELS_DIR = EnvStr("/models")
    FLLIPER_GPUQ_URL = EnvStr("http://127.0.0.1:8770")
    FLLIPER_RIG_HOST = EnvStr("")
    # Raise on bare server_args field assignments after resolution; mutation
    # must go through ServerArgs.override() (enabled by the test harness).
    FLLIPER_STRICT_CONFIG_MUTATION = EnvBool(False)
    # Which speculative decisions rank 0 broadcasts to its TP group (upstream
    # #33614, spec_tp_sync.py); narrowing it under live traffic isolates where
    # ranks diverge. Comma separated presets ("all", "rng", "init", "off"), or
    # SpecTpSyncSite slugs and numbers, each negatable with a leading "-".
    FLLIPER_SPEC_TP_SYNC = EnvStr("all")
    # Divergence instrument in SpecTpSync.sync: how many broadcasts per
    # rank compare the rank-local value against rank 0's (each compare is a
    # blocking device read). -1 = never retire (the pre-#31468 behaviour on the
    # receiving ranks), 0 = off. The broadcast source never compares.
    FLLIPER_SPEC_TP_DIVERGE_CHECKS = EnvInt(64)
    # A/B: keep the DFLASH draft sampler (greedy head or DFlash2 selector) eager,
    # not folded into the draft cuda graph.
    FLLIPER_DFLASH_EAGER_DRAFT_SAMPLER = EnvBool(False)
    # 27b-specverify-1023: the DFlash2 selector's sampling verify checks every
    # q row before the rejection-sampling kernel; a row that is no proposal
    # distribution for the drafted token (non-finite, off-sum, token missing,
    # duplicate ids) verifies target-only (point mass at the token), which is
    # exact for any proposal. Off (0) = the unchecked scatter (A/B only): a
    # NaN row then drops every selector candidate from the output.
    FLLIPER_DFLASH_Q_GUARD = EnvBool(True)
    # formhp-qguard-1028: the q guard as ONE fused Triton launch per round instead of ~50 eager torch ops (py-spy formb165
    # bs1: selector_q_guard_scatter 1.77 ms of a_acc's 2.97 ms on the scheduler thread, dispatch under the GIL). Same
    # values scattered, same counters. Off (0) = the eager torch guard (A/B).
    FLLIPER_FORMHP_QGUARD_FUSED = EnvBool(True)
    # DFLASH window pool (FLLIPER_DFLASH_WINDOW_POOL=1): run the draft-slot
    # mapper and the per-round window rebuild without host reads, so the host
    # is not held behind the verify (dflash_solo_pool sync-free mode). Off =
    # the legacy mapper, byte-identical. Default: the HG base of the published
    # form's profile (pdflip/form.py ModelProfile.d_hostgap_base, qwen27b on
    # since 30.09., nextflash off); off without a form; explicit value wins.
    FLLIPER_DFLASH_WINDOW_POOL_SYNC_FREE = EnvBool(
        _profile_default("FLLIPER_DFLASH_WINDOW_POOL_SYNC_FREE", False))
    # DFLASH window pool, radix-dedup draft-row carry (27b-draftholes 26.09.):
    # when an insert frees a request's fresh KV slots in favour of the tree's
    # own (same tokens), move the draft rows the fresh slots hold to the kept
    # slots instead of dropping them. Off = no alias listener, byte-identical.
    # Default: the 27B release fixes of the published form's profile
    # (pdflip/form.py ModelProfile.d_release_fixes, qwen27b on since 30.09.,
    # nextflash off); off without a form; an explicit value wins.
    FLLIPER_DFLASH_WINDOW_POOL_DEDUP_CARRY = EnvBool(
        _profile_default("FLLIPER_DFLASH_WINDOW_POOL_DEDUP_CARRY", False))
    # Producer-phase census ledger: O(1) FIFO eviction at its cap (KR
    # e54ac95c65, mem_cache/producer_phase_census.py, read once per process;
    # the reader keeps its parse of an explicit value, only "1" arms). Default
    # as DEDUP_CARRY above (ModelProfile.d_release_fixes). The entry itself stands in the
    # SCHALTER-HALBPORT block below (one environ entry per registry switch).
    # DFLASH window pool, hole rows out of the draft softmax (27b-draftwin
    # 26.09.): window rows without draft KV (prefix from P / HiCache after a
    # flip or loadback) read the hole slot 0 and dilute the draft attention.
    # With the switch the draft attention removes their share exactly
    # (speculative/dflash_window_holes.py); needs the sync-free window pool.
    # Default ON (draftfix-1110 part 2, draft_cold acceptance 2.9-3.0 vs 3.3-3.4 warm). 0 = no buffer, no LSE path, byte-identical.
    FLLIPER_DFLASH_WINDOW_HOLE_MASK = EnvBool(True)
    # DFLASH decode round, stage 2 of the host-sync removal: plan the draft
    # and the uneven-DCP target verify with HOST-known FlashInfer metadata so
    # the host never waits for the draft forward (owner.py compact[owned] /
    # repeat_interleave, prefill.py plan .to("cpu"), flashinfer_backend
    # _host_sum_or_device). The verify's owned-slot index is built BEFORE the
    # draft in stream order and read back through an event that fires ahead
    # of the draft. Off = the old planning path, byte-identical. Default: the
    # HG base (ModelProfile.d_hostgap_base, as WINDOW_POOL_SYNC_FREE above).
    FLLIPER_DFLASH_PLAN_SYNC_FREE = EnvBool(
        _profile_default("FLLIPER_DFLASH_PLAN_SYNC_FREE", False))
    # formhp-dstep-1026: the sync-free draft plan above also under a paged KV
    # (page_size > 1, Form B runs 64): the host takes the EXACT page-aligned
    # compact length from the exact mirror with the device's own integer
    # arithmetic (_compute_compact_draft_seq_lens), so the draft's FlashInfer
    # plan no longer reads qo/kv_indptr + last_page_len back (prefill.py
    # .to("cpu") x3, a full stream drain every decode round). Acts only where
    # PLAN_SYNC_FREE acts and only on the exact-mirror branches; the device
    # re-check (_assert_plan_indptr_matches) stays. 0 = the envelope as before
    # (named fallback).
    FLLIPER_DFLASH_PLAN_SYNC_FREE_PAGED = EnvBool(True)
    # formhp-hostrunde2-1027 (dflash_worker_v2.draft_compact_unaligned_ok): the DFLASH draft's compact window is
    # min(len, W) -- NOT page-aligned -- when the draft attends through FlashInferAttnBackend (it plans and indexes the
    # KV per token: every begin_forward of that backend passes page size 1) and EVERY draft attention layer is a sliding
    # window with window_left <= W - 1 (the up to page_size - 1 tokens the alignment adds on the left are masked by that
    # window anyway). Then the compact length of a row with len >= W is W whatever round N commits, so
    # FLLIPER_PDFLIP_D_EARLY_DRAFT can launch the draft before the host length wait on a paged KV (Form B, page 64).
    # 0 = the page-aligned window as before.
    FLLIPER_DFLASH_COMPACT_UNALIGNED = EnvBool(True)
    # 27B row 24h, the HG BASE (30.09.): the deferred host-length read and its
    # stage 2 (managers/pdflip_d_hostgap.py). The HG levers below act only on a
    # deferred round (EARLY_DRAFT is stage 3 of this read), and the dhg
    # measurement ran with all four base switches on in both arms. The reader
    # (pdflip_d_hostgap.defer_seq_lens_cpu_on / defer_rebuild_on) keeps its
    # parse of an explicit value (only "1" arms) and takes this default when
    # the env is unset or blank.
    FLLIPER_PDFLIP_D_DEFER_SEQ_LENS_CPU = EnvBool(
        _profile_default("FLLIPER_PDFLIP_D_DEFER_SEQ_LENS_CPU", False))
    FLLIPER_PDFLIP_D_DEFER_REBUILD = EnvBool(
        _profile_default("FLLIPER_PDFLIP_D_DEFER_REBUILD", False))
    # 27B row 24h (HG): the three D host-gap levers, ONE registry field
    # (pdflip/form.py ModelProfile.d_hostgap_levers: qwen27b on since 29.09.,
    # nextflash off); off without a form; an explicitly set value wins. The
    # readers keep their own parse of an explicit value (pdflip_d_hostgap
    # early_draft_on, dflash_worker_v2 accept_sync_fused_on, barlink_bar1
    # canon_order_on) and take this default when the env is unset or blank.
    FLLIPER_PDFLIP_D_EARLY_DRAFT = EnvBool(_profile_default("FLLIPER_PDFLIP_D_EARLY_DRAFT", False))
    FLLIPER_DFLASH_ACCEPT_SYNC_FUSED = EnvBool(
        _profile_default("FLLIPER_DFLASH_ACCEPT_SYNC_FUSED", False))
    FLLIPER_BARLINK_BAR1_CANON_ORDER = EnvBool(
        _profile_default("FLLIPER_BARLINK_BAR1_CANON_ORDER", False))
    # [vram-peak] high-water check (model_runner, every forward): read the
    # allocator peak straight from torch's nested stats dict instead of the
    # flattened memory_stats() -- the same number without the Python flatten
    # (~0.7 ms per DFLASH round on D). Off = torch.cuda.max_memory_allocated().
    # Default per profile (ModelProfile.vram_peak_fast_read, SCHALTER-HALBPORT
    # 1002): nextflash on; off for qwen27b (its profiles set it). nemochonk-1224: ON without a form -- the two Mistrals
    # start without one and paid the flat table (78 / 98 us) at every forward, twice a decode round.
    FLLIPER_VRAM_PEAK_FAST_READ = EnvBool(_profile_default("FLLIPER_VRAM_PEAK_FAST_READ", True))
    # LS12 rest (30.09.): the profile-default contract entries (UNIFY S2) of the switches whose
    # readers parse the environment themselves and ask the same registry when unset/blank:
    # logits_processor.verify_local_vocab_requested, arena_pool.load_index_async,
    # unified_radix_cache._hicache_drain_agree_every, front._env_switch_on_or_profile (kicks).
    FLLIPER_DFLASH_VERIFY_VOCAB_ARGMAX = EnvBool(_profile_default("FLLIPER_DFLASH_VERIFY_VOCAB_ARGMAX", False))
    FLLIPER_HICACHE_DRAIN_AGREE_EVERY = EnvInt(_profile_default("FLLIPER_HICACHE_DRAIN_AGREE_EVERY", 1))
    # INT8 W8A8 small-M GEMM on sm_120 (27b-int8tri 26.09.): route
    # CompressedTensorsW8A8Int8.apply_weights through the Triton kernel with
    # exact int32 split-K (layers/quantization/int8_sm120_triton.py) when the
    # device is sm_120, M <= 16, bias-free bf16, and (N, K) is in the table
    # measured on the 5090 (int8_mm_sweep 20260926T171511Z). Every other
    # call, and every other device, stays on sgl_kernel.int8_scaled_mm.
    # Off = the sgl call only, byte-identical.
    FLLIPER_INT8_SM120_TRITON = EnvBool(False)

    # desk/wna16-nbit-native-1030:
    # compressed-tensors
    # pack-quantized W{1..8}A16 linears whose width Marlin does not know (2, 3,
    # 5, 6, 7 bit, symmetric or with zero point) are computed from the
    # checkpoint packing by layers/quantization/wna16_nbit_triton.py -- codes
    # extracted in the kernel, scales in their checkpoint dtype. On by default.
    # False = EMERGENCY STOP only: the 2026-09-16 form (symmetric 6 bit
    # widened to 8 bit at load, 8-bit Marlin; other widths refused).
    FLLIPER_WNA16_NBIT_NATIVE = EnvBool(True)
    # Extra widths that run native even though Marlin knows them ("4,8" for an
    # A/B against Marlin). Empty = 4 and 8 stay on Marlin (allowed by the order).
    FLLIPER_WNA16_NBIT_NATIVE_BITS = EnvStr("")
    # The CUDA kernels of the native route (jit_kernel/csrc/gemm/wna16_nbit.cuh;
    # dense bitstream, K and group multiples of 32, no act-order): CUDA-core
    # GEMV up to GEMV_MAX_M rows, tensor-core MMA up to MMA_MAX_M rows (both on
    # the exact checkpoint codes, scale applied in fp32 after the products),
    # above that a dequant transient (one RNE rounding of (c - z) * s, capped
    # at PREFILL_CHUNK_MIB) + cuBLAS. False = the generic Triton kernel for all.
    FLLIPER_WNA16_NBIT_CUDA = EnvBool(True)
    FLLIPER_WNA16_NBIT_GEMV_MAX_M = EnvInt(2)
    FLLIPER_WNA16_NBIT_MMA_MAX_M = EnvInt(64)
    FLLIPER_WNA16_NBIT_PREFILL_CHUNK_MIB = EnvInt(64)
    # desk/formhp-w6gemm-1031 (layers/quantization/wna16_humming.py): the native N-bit dense linears (Minachist: int6 g64, 192 modules)
    # are computed by Humming (vllm-project/humming, Apache-2.0: JIT tensor-core GEMM, any weight width <= 8 bit, bf16 activations, fp32
    # accumulation) after a LOSSLESS repack of the checkpoint codes (a bijection on the code space + a bit permutation, no value
    # re-rounded; the group scales go to the activation dtype like every Marlin layer of the line). Armed only where Humming is
    # installed AND a load-time gate passed per (shape, bits, group, dtype, card): the Humming output against the exact fp64 dequant
    # of the checkpoint codes (tolerance 2^-6 of |x||W|^T) and the Humming time against the native kernels at M 1 / 8 / 48 (decode)
    # and 2048 (prefill). A failed gate leaves the checkpoint tensors and the native route untouched, named. Default ON;
    # 0 = Notaus (the native route for every layer, as before this order).
    FLLIPER_WNA16_HUMMING = EnvBool(True)
    # widths routed to Humming (comma list; 5, 6 and 7 are the odd widths no Marlin type knows)
    FLLIPER_WNA16_HUMMING_BITS = EnvStr("6")
    # 0 = adopt on the correctness verdict alone (the A/B against the native kernels is then the caller's); default 1 = the speed gate
    FLLIPER_WNA16_HUMMING_GATE = EnvBool(True)
    # speed gate: geometric mean of (Humming time / native time) over the decode rows must be <= this ...
    FLLIPER_WNA16_HUMMING_MARGIN = EnvFloat(0.97)
    # ... and Humming at the prefill row count may be at most this much slower than the native dequant + cuBLAS (a Humming layer has no
    # native codes left to fall back to for prefill)
    FLLIPER_WNA16_HUMMING_PREFILL_SLACK = EnvFloat(1.15)
    # desk/formhp-wna8-1031 MARLIN FIT (schemes/wna16_marlin_fit.py): a 4/8-bit compressed-tensors linear that misses the
    # Python Marlin shape check (vLLM's GPTQ_MARLIN_MIN_THREAD_K = 128; the JIT kernel's own minimum is 64) runs on GPTQ-Marlin
    # at the kernel's real limits -- zero-padded to them only where needed (codes = the type's zero, scale 0, activation 0) --
    # after a load-time self-test against the exact checkpoint dequant (the native route's reference). Default ON
    # (new features on); 0 = the native route for every such layer (the 31.10. form).
    FLLIPER_WNA16_MARLIN_FIT = EnvBool(True)
    # formhp-hcmix-1031 (models/qwen4_exp.py ``Qwen4ExpModel._build_hyper_connection_mixer``): the model-level hyper-connection mixer is built as
    # the quantized ReplicatedLinear the checkpoint holds (Minachist: INT8 g64, input_mix_weight_down/up -- named in the config groups) instead of
    # being widened to a BF16 nn.Linear (weights as the checkpoint holds them). A BF16 mixer in the checkpoint (MTP head,
    # NVFP4 / AWQ / GGUF) is untouched. Default ON; 0 = Notaus, the former widening.
    FLLIPER_HC_MIXER_CKPT_QUANT = EnvBool(True)
    # formhp-hcmix-1031 (layers/linear.py ``ReplicatedLinear.weight_loader``): an adopting parameter (native N-bit / Marlin-fit group scales) takes the
    # CHECKPOINT dtype (Minachist's fp16 scales) before the copy instead of being rounded to the model's bf16 -- the 96 + 96 per-layer hyper-connection
    # mixer scales were. Default ON; 0 = Notaus (the former plain copy).
    FLLIPER_REPLICATED_ADOPT = EnvBool(True)
    # formhp-hcmix-1031 (schemes/wna16_marlin_fit.py ``selftest``): the load-time self-test of a fitted layer compares the Marlin output with the
    # exact fp64 dequant in blocks of this many OUTPUT rows (default 2048) instead of materialising the whole layer in fp64 on the card; the verdict
    # is the same, the transient is bounded. 0 = one block (the former whole-layer form).
    FLLIPER_WNA16_MARLIN_FIT_SELFTEST_BLOCK_ROWS = EnvInt(2048)

    # Downgrade the draft-model unloaded-parameter check from a
    # hard error to a log line. An unloaded drafter proposes noise, so this is
    # a debugging escape hatch, not a supported configuration.
    FLLIPER_ALLOW_UNLOADED_DRAFT_PARAMS = EnvBool(False)

    # fnFL2 H36: per-request acceptance profile. When a speculative request
    # finishes, TP rank 0 logs one SPEC-ACCEPT-PROFILE line: the correct-drafts
    # histogram of the whole request, split into its first N verify rounds and
    # the rest, plus the phase flip's draft-cold mark. It reads counters the
    # batch-result processor already holds on the CPU (no device sync), so a
    # flipped request's warm-up can be told from its steady state in the D log
    # without SPEC-TRACE. 0 turns the line off.
    FLLIPER_LOG_SPEC_ACCEPT_PROFILE_HEAD_ROUNDS = EnvInt(64)

    # H25: does the
    # Does the Weg-2 prefill group P carry the MTP draft head? False = P boots with no
    # draft (no weights_draft tag, no draft-KV producer; P's draft KV has had
    # no reader since fnFL2x63), the freed VRAM on P's draft card goes to that
    # stage's expert residency (launcher PP-CUT draft post), and D's own draft
    # is parked in pinned system RAM while P runs (pdflip/draft_park.py). The
    # pdflip launcher resolves it once, together with --draft-kv-on-p, and
    # publishes the resolved value to the front and both groups' ranks.
    FLLIPER_PDFLIP_DRAFT_ON_P = EnvBool(False)

    # 1476: read-thread instrument. When a storage read batch delivers fewer
    # tokens than expected, the read terminates the operation without naming
    # the batch that missed (pdflip-9-40: pages 47-50 of 1501). With this switch
    # on, the terminate point logs ONE line naming the batch (first page hash,
    # page count, token counts). Off by default; read-only, no sync.
    FLLIPER_PDFLIP_READ_FIRST_FAIL_LOG = EnvBool(False)

    # 1494: mamba-arena fill instrument. No log says how many of the arena's
    # slots are occupied when a claim is refused or room is made (the Q-1303
    # measurement had to use ARENA-CLAIM REFUSED / ARENA-DROP as a proxy). With
    # this switch on, those events (and, rate-limited, successful claims) log
    # ONE `PDFLIP MAMBA-ARENA-FILL` line from the arena's existing counters
    # (stats(): slots/complete/claimed) and the staging free list. Off by
    # default; no extra sync, no slot scan.
    FLLIPER_PDFLIP_MAMBA_ARENA_FILL_LOG = EnvBool(False)

    # allocate the permanent phase-flip host weight images at their exact
    # size (MAP_ANONYMOUS + cudaHostRegister) instead of through torch's pinned
    # caching allocator, which rounds every request up to a power of two and
    # held 13.65 GiB of pure rounding for the life of the process.
    # Set to 0 to restore the pre-ack allocation. That is the comparand arm of
    # the flip-latency A/B (MERGE-R5 §6) and the opt-out if the exact-size path
    # ever has to be taken off by default without reverting the commit. It does
    # NOT disable the host-post registration or the shmem pricing from the same
    # commit -- those are correct under either allocator.
    FLLIPER_PHASE_FLIP_EXACT_PIN = EnvBool(True)
    # Flip host images as FILE-BACKED shared mappings instead of page-locked
    # RAM: the pages become reclaimable page cache (written back to disk under
    # pressure, refaulted at the next flip) and the ~tens-of-GiB image post
    # leaves the pinned-host ledger. Opt-in: the flip's H2D refill then runs
    # pageable instead of DMA, plus a disk refault when the box was actually
    # under pressure (#89's hibernate restore, 8-14 s for a full weight set on
    # the same pool, is the cold-read anchor; measured the pinned DMA
    # refill at 9,614.9 MiB/rank). Requires FLLIPER_PHASE_FLIP_IMAGE_DIR on a
    # persistent filesystem; refuses (never silently pins) otherwise.
    # F4: the seam's DRAIN BUDGET, in milliseconds -- the longest
    # device-tier quiesce the flip will enter the no-return window carrying.
    # Above it the arm is REFUSED BY NAME (bounded defer, then escalate and
    # proceed, exactly as the host-RAM guard does) instead of the seam
    # silently holding the ring for as long as the drain happens to take.
    #
    # THE DEFAULT IS DERIVED, NOT PINNED, and 1094 is odd on purpose so it
    # stays traceable. It is the largest cutover step observed anywhere in the
    # pre-integration corpus ANALYSE_830 section 2.1 measures: 1014 flips with
    # HiCache off, across boot_knowngood_r15 (503 flips), the 303-flip
    # 2026-08-17 bundle, boot_735_nohc and boot_735_w2 -- max cutover 1094 ms,
    # max total 4155 ms, zero faults. So the claim behind the number is
    # narrow and checkable: the seam has demonstrably held the ring this long,
    # a thousand times, without producing a single fault. A projected drain
    # that would push past a duration with that much clean evidence behind it
    # is worth refusing an arm over.
    #
    # 0 disables the guard (no refusal, projection still logged). Raise it if
    # a boot shows the refusal firing on drains that complete harmlessly --
    # that is data, and this number should move on data.
    FLLIPER_FLIP_SEAM_DRAIN_BUDGET_MS = EnvInt(1094)
    # THE SEAM SHRINK. Off by default, and "off" means the shipped path
    # runs unchanged -- every new branch in phase_flip_runtime.py and
    # phase_flip_spill.py is entered only through this gate.
    #
    # WHAT IT CHANGES, in one sentence per half:
    #
    #   A  the device-tier quiesce moves to ARM TIME. The device tier is
    #      disarmed and its in-flight copies drained while the pipeline is
    #      still serving, instead of the flip arming first and then waiting
    #      for those copies inside the no-return window with the requests
    #      parked. The seam's own quiesce is NOT removed -- it stays exactly
    #      where it is and becomes the confirmation that the drain already
    #      happened (M11: removing it re-opens two SIGSEGVs that no
    #      Python-side shape check can catch).
    #   B  the rank-local half of ``recover_kv_backing`` -- the
    #      cuMemCreate/cuMemMap grow that F2 measured as ~99% of the
    #      cutover term -- moves OUT of the no-return window and runs after
    #      the cutover. The COLLECTIVE levelling stays in the seam, because
    #      that is the half that cannot move: it is what stops one rank
    #      exposing an id a peer has not backed, and running it at a
    #      rank-local cadence is the 2026-08-08 boots 9/10 PP wedge shape.
    #
    # THE HAZARD THIS GATE EXISTS FOR is that both halves change WHEN work
    # happens relative to a collective, and both of B's failure modes -- a
    # three-rank abort inside store_kvcache's bounds assert, and
    # permanent pool shrink -- are invisible to a hermetic suite. So the
    # default is the measured, booted path, and the shrink is what a GPU
    # window turns on deliberately.
    FLLIPER_SEAM_SHRINK = EnvBool(False)
    # Per-half overrides, for attributing a window's result to one half rather
    # than to "the shrink". -1 = follow FLLIPER_SEAM_SHRINK, 0 = force off,
    # 1 = force on. A window that moves both at once cannot say which moved
    # the number, and this family has already paid twice for reading adjacency
    # as attribution.
    FLLIPER_SEAM_SHRINK_PREARM_QUIESCE = EnvInt(-1)
    FLLIPER_SEAM_SHRINK_DEFER_GROW = EnvInt(-1)
    # B step 4: the RATCHET GUARD's patience, in flip-runtime rounds.
    #
    # A deferred grow that no levelling has consumed is its trap wearing a
    # new shape: the rows are backed but not exposed, so the pool stays small
    # while the memory is already spent. After this many rounds with a grow
    # still outstanding the runtime says so LOUDLY and names it, the way the
    # abort window's "drain missed" check does. It never self-heals by
    # exposing unlevelled rows -- that is the abort this design refuses.
    #
    # 32 is a patience, not a measurement: the levelling runs at the seam's
    # funding-verdict cadence, which is asked at least once per arm, and an
    # instance that has not armed in 32 rounds has a different problem. It
    # should move on data from the first window that turns the shrink on.
    FLLIPER_SEAM_SHRINK_GROW_DEBT_ROUNDS = EnvInt(32)
    FLLIPER_PHASE_FLIP_IMAGE_FILE_BACKED = EnvBool(False)
    FLLIPER_PHASE_FLIP_IMAGE_DIR = EnvStr("")
    # keep BOTH layout images as their own files, so a flip leg reads
    # the incoming layout from its own file and DISCARDS the outgoing arena
    # content instead of copying it back. The copy-back is 94.7-95.2 % of the
    # leg under the file-backed arm (measured PP0 pp_to_tp 63.911 s, of which
    # d2h-issue 60.692 s) because its destination is an unregistered ZFS
    # MAP_SHARED mapping: the copy cannot be async and goes out through the
    # mmap write path at 153-226 MiB/s, while the SAME file reads at 2 595
    # MiB/s buffered / 8 304 O_DIRECT.
    #
    # VALID ONLY WITH FLLIPER_PHASE_FLIP_IMAGE_FILE_BACKED, and that is a
    # refusal in `require_two_file_preconditions`, not a note. Two PINNED
    # lifetime images are 55.99 GiB across this rig's three ranks -- the dual
    # pin W26 OOM-killed, merely renamed (phase_flip_boot.py:1861-1865).
    # File-backed they are reclaimable page cache: +27.15 GiB of DISK against
    # 501 GiB free, and no locked RAM.
    FLLIPER_PHASE_FLIP_IMAGE_TWO_FILE = EnvBool(False)
    # Hold ONE page-locked host buffer per rank, sized to the LARGER of
    # this rank's two layout images, and fill it with the INCOMING layout's
    # image file while the flip drains. At the cutover the refill takes the
    # leading `[0, bytes_valid)` bytes from that buffer as a real DMA and
    # falls through to the file for the rest, so the content is identical by
    # construction and only the TIMING moves (weights_arena.py, FlipImagePin).
    #
    # WHAT THIS SUPERSEDES, and only in part. The 2026-08-18 rationale above
    # (:255-263) moved the images off pinned RAM because PINNED LIFETIME
    # IMAGES FOR BOTH LAYOUTS were 55.99 GiB and W26 OOM-killed under them
    # That verdict stands: the images stay file-backed and the file
    # stays the carrier. What this adds is ONE buffer per rank -- the larger
    # image, not both, ~28 GiB summed over this rig's three ranks against the
    # host ledger's 60.10 GB of posts in 115.97 GB minus a 10.74 GB
    # reserve -- and it is a READ-AHEAD, not a second copy of the truth.
    #
    # GATED BY THE #721 LEDGER, not by this flag: the buffer is declared to
    # `pinned_host_budget` before it is allocated and the boot REFUSES BY NAME
    # if it does not fit, because a pin that silently did not happen is the
    # Silently-inert-flag class. Measured Boot 10/11: refill legs 11.0-
    # 12.7 s at 1.3-1.4 GB/s (STORAGE-BOUND) against ~1.5 s for 7 GiB on the
    # x4 link alone (4.93 GB/s H2D on rank 1), which is the whole gap
    # this buys.
    #
    # VALID ONLY WITH FILE_BACKED + TWO_FILE, and that is a refusal in
    # `require_pin_preconditions` (weights_arena.py), not a note: the pin
    # reads the incoming layout's OWN image file, and under one rotating
    # image there is no such file to read ahead of.
    FLLIPER_PHASE_FLIP_IMAGE_PIN_INCOMING = EnvBool(False)
    # FLLIPER_PINNED_HOST_RESERVE_GIB (the pinned-host OS reserve, GiB) is NOT declared
    # here: its one reader is pinned_host_budget.pinned_host_reserve(), which reads it
    # at call time, validates it and names its source (unify step 1, 27B form a9fc5e52ef).
    # How long the post-cutover forward warmup may stay OPEN
    # before the scheduler says so in ONE named line. It is a REPORTING bound,
    # not a stop: the group stop for a one-sided cutover belongs here
    # (RAENGE-NIE-UNEINS) and is deliberately not built here.
    #
    # Measured weg1b3: the window opened on PP0 and PP2, PP1 never
    # entered it, and no 'CUTOVER FORWARD WARMUP done' or 'build window CLOSE'
    # ever followed. The only evidence the boot produced for that state was
    # 82,350 '... RESUMING' lines -- 41 % of the log -- which is the
    # symptom, not the event. 120 s is chosen against the honest population:
    # every completed warmup in that boot took 28-629 ms (tp layout 2/8..8/8,
    # pp layout 1/8..8/8 across), so 120 s is ~190x
    # the longest honest one and cannot fire on a healthy group.
    FLLIPER_CUTOVER_WARMUP_OPEN_WARN_S = EnvFloat(120.0)
    # refill a FILE-BACKED image by READING the file into a pinned
    # staging ring, instead of copying straight off the mapping and taking one
    # synchronous major fault per 4 KiB page. Measured on this rig 2026-08-22
    # for the 16 699 408 904-byte PP0 image: the mapping path costs 4 077 045
    # faults and 12 572 ms (1266 MiB/s) on a pool that writes at ~3500 MiB/s.
    # Advisory hints do NOT fix it here and this arm deliberately does not use
    # them -- on this OpenZFS pool MADV_WILLNEED populates nothing (12 564 ms,
    # 4 077 052 faults, mincore residency 0.0 after the call) and per-chunk
    # MADV_SEQUENTIAL is a 15.6x regression (196 200 ms).
    # Only affects the file-backed arm; the default pinned image path never
    # reaches it. Set to 0 for the comparand arm of the A/B on one binary.
    FLLIPER_PHASE_FLIP_REFILL_STAGED = EnvBool(True)
    # Staging chunk and ring depth. The ring is allocated ONCE and charged to
    # the pinned-host registry (ReadBufferPool), so the whole new host
    # post is CHUNK_MIB x DEPTH per rank -- bounded, unlike the image itself.
    # 32 MiB x 2 measured fastest of the sweep at 1 918 ms / 8 304 MiB/s, a
    # 7.50x improvement on the 14 377 ms mapping baseline. Buffered reads of
    # the same shape reach only 2 242 MiB/s because they pay a second pass
    # into the ARC, so the read path prefers O_DIRECT and falls back to
    # buffered only when the filesystem refuses it.
    FLLIPER_PHASE_FLIP_REFILL_CHUNK_MIB = EnvInt(32)
    FLLIPER_PHASE_FLIP_REFILL_DEPTH = EnvInt(2)
    FLLIPER_PHASE_FLIP_REFILL_SAVE_SLICES = EnvInt(4)

    # Weg-2 flip legs (H11, fnFL2x83-x105): the non-physics time of the legs.
    # TAG_PLAN_PREWARM: the per-tag plan key the deposit (hook=source) and the
    # collect (hook=authoritative) read is derived at boot with the hook plans,
    # not by the first tag of the first flip (PP0 106-517 ms, D 200-330 ms).
    FLLIPER_PDFLIP_TAG_PLAN_PREWARM = EnvBool(True)
    # WAKE_LANE_TURNS: the tag-order gate of a host/IPC lane waits only for the
    # earlier tags that USE that lane (a turn per lane, as the BAR1 lanes do),
    # not for every earlier tag of every source card.
    FLLIPER_PDFLIP_WAKE_LANE_TURNS = EnvBool(True)
    # WAKE_COLLECT_SPARE: collect workers beyond the run-ahead bound
    # (FLLIPER_PDFLIP_WAKE_COLLECT_WORKERS, default 2). The bound keeps bound+1
    # collects submitted; a pool of exactly `bound` queued the just-resumed
    # tag behind two tags of other source cards (x105 PP0 weights_1/2: lane
    # p0 waited 115/139 ms). 0 = the pool of the 2026-09-18 form. Resumes and
    # VRAM are unchanged by it.
    FLLIPER_PDFLIP_WAKE_COLLECT_SPARE = EnvInt(1)
    # ARENA_OWNER_LANE_DMA (01.10., NF y6o P->D): a Form-A worker's owner
    # loadback after the wake ("dma" mode, registered arena) copies only the
    # lanes the rank owns -- one cudaMemcpy2DAsync per run of consecutive
    # slots (src pitch = owner split x cell, width = owned run x cell) into a
    # compact device stage -- instead of whole pages (y6o: 3601 pages = 2.83
    # GB per worker, TP1 owns 40/64 lanes, TP2 24/64). Same stage bytes, same
    # loaded KV bytes; =0 restores the whole-page load for an A/B. The same
    # switch for a stage of a pipeline that has only some of a page's layers
    # (arena_pool.own_layers_of_a_page): it brings those, =0 the whole pages.
    FLLIPER_PDFLIP_ARENA_OWNER_LANE_DMA = EnvBool(True)
    # WAKE_RUNAHEAD_ANY (30.09., NF y4k/y4l P->D, pdflip/wake_runahead.py): the
    # run-ahead bound waits for ANY collect in flight to finish instead of the
    # OLDEST (a slow 3080 source's band held D TP1/TP2's resume of PP0's next
    # band -- the flip's critical chain -- while newer collects were done;
    # main-loop gaps 654/659 ms per flip, PP0 p0/p1 credit waits 313/138 ms).
    # Same collects in flight, same resumes and credit waits, no VRAM. Per
    # group (the waking group reads it); off until metal.
    FLLIPER_PDFLIP_WAKE_RUNAHEAD_ANY = EnvBool(False)
    # WAKE_RUNAHEAD_DEPOSITOR (barlink-lanes2-1023, pdflip/wake_runahead.py): the
    # run-ahead bound also ends when the NEXT tag's BAR1 depositor already
    # waits for its first free (its ring is full, the bytes are on the wire),
    # while at most bound+1 collects are unfinished -- at most ONE collect
    # beyond the bound, each resume still behind its VRAM credit wait, one
    # extra collect worker. Boot 10230932: 25 of 49 slow tags were this start
    # offset (P PP0 p1 8-weights_4: 354 ms in the bound, 271 ms credit wait on
    # the depositor). Default on (new features on); 0 = the bound.
    FLLIPER_PDFLIP_WAKE_RUNAHEAD_DEPOSITOR = EnvBool(True)
    # CREDIT_LIVE_STAGING: the waker's credit check subtracts only the peer's
    # stagings that are booked but not yet allocated; an allocated staging is
    # already missing from the free reading (x105 TP2: 943 MiB counted twice,
    # 311 + 293 ms credit waits).
    FLLIPER_PDFLIP_CREDIT_LIVE_STAGING = EnvBool(True)
    # HANDOFF_PENDING_EXPIRE_S: a P hand-off still marked pending after
    # this many seconds leaves the eviction order by name (EXPIRED) and reads
    # LOST (reason=expired, first_lost_page=0), never none -- so a rid still
    # waiting for its seat is re-routed fresh, never priced on unprotected
    # pages. It clears the mark of a rid that ended where nobody reported it
    # (the front's drop missing). A garbage bound, not a capacity: the order
    # itself never holds a slot. Seat waits up to 658 s were measured (rc12r).
    FLLIPER_PDFLIP_HANDOFF_PENDING_EXPIRE_S = EnvFloat(900.0)
    # ENABLE_DUAL_ANCHOR_RELEASE (Q-610, dual y8t: P's tree held a
    # reader reference on every mamba anchor it ever wrote -- 92 of the 112
    # arena slots on each PP rank -- because the dual layout never resets P,
    # the only point that gave them back): on a group-P rank of the dual
    # layout an END anchor's tree reference goes once the front ended its rid,
    # and a refused mamba claim gives back the settled prefix-cache anchors.
    # The pages stay COMPLETE in the arena until a claim needs their slot.
    # Inert outside FLLIPER_PDFLIP_DUAL_LAYOUT=1 + FLLIPER_PDFLIP_GROUP=P.
    FLLIPER_PDFLIP_ENABLE_DUAL_ANCHOR_RELEASE = EnvBool(True)
    # #1500a ANCHOR-AGING (pdflip/dual_anchor_release.py, dual layout group D only, needs the switch
    # above): D gives anchors no match touched for more than ..._TICKS D ticks (256 HICACHE rounds
    # each, ~9-60 s; counted, never wall time) back softly. Default OFF; TICKS default 40 (>= 6 min
    # at the fastest measured D round rate).
    FLLIPER_PDFLIP_DUAL_ANCHOR_AGING = EnvBool(False)
    FLLIPER_PDFLIP_DUAL_ANCHOR_AGING_TICKS = EnvInt(40)
    # #1500a ANCHOR-AGING-P: the same rule on dual group P's radix tree (P pins ~30 of the 112 mamba
    # slots for ever after D's aging). Age counted in RETAINS (finished requests), the
    # same ..._TICKS value; END anchors only when their rid is done; counted L3 copy, not gated. Default OFF.
    FLLIPER_PDFLIP_DUAL_ANCHOR_AGING_P = EnvBool(False)
    # told-anchor hold (y9d4, pdflip/dual_told_anchor_hold.py): dual group P keeps the anchor a
    # standing told names from told to admission (cap / Q-610 / inner release skip it). 0 = off.
    FLLIPER_PDFLIP_DUAL_TOLD_ANCHOR_HOLD = EnvBool(True)
    FLLIPER_PDFLIP_DUAL_TOLD_ANCHOR_HOLD_MAX = EnvInt(24)  # = dual_told_anchor_hold.DEFAULT_MAX (the module reads os.environ itself)
    FLLIPER_PDFLIP_DUAL_TOLD_ANCHOR_HOLD_RUNS = EnvInt(256)
    # Q-670 DUAL-PARALLEL (pdflip.dual_parallel; dual layout only): a request
    # counts as short at or below DUAL_SHORT_BYPASS_TOKENS uncached tokens and
    # may pass a paused or long head; a head is overtaken for at most
    # DUAL_BYPASS_HEAD_AGE_S seconds (front SHORT-FIRST and PP0 GRANT-BYPASS),
    # then newcomers wait behind it again.
    FLLIPER_PDFLIP_DUAL_SHORT_BYPASS_TOKENS = EnvInt(8192)
    FLLIPER_PDFLIP_DUAL_BYPASS_HEAD_AGE_S = EnvFloat(60.0)
    # #1530 GRANT-RETRY throttle (dual layout, PP0 only; 0 = OFF = every pass retries as before).
    # B9g boot 5 (04.10.): PP0 retried 9 held legs on EVERY scheduler pass (~2000
    # grants/s: stage JSON + ledger reads each), CPU 101 % under the GIL, forward/publish starved
    # (stop-and-go, Deadman HAENGT 2x ~90 s). With N > 0 a held rid retries at most every N ms
    # unless a card ledger record changed since its last attempt; stage tables are cached by mtime.
    FLLIPER_PDFLIP_DUAL_GRANT_RETRY_MS = EnvInt(0)
    # #1640 GRANT-INFEASIBLE: a request whose group grant is short on a card even if
    # D gave back EVERYTHING it holds there (need > ledger free + D committed; card 0 of the 27B dual:
    # ~3.1 GB pool vs 4.08 GB for level 196608) can only be released by a falling level, never by D.
    # With the switch on, PP0's ``_older_waits`` does not count such a head, so it no longer blocks the
    # younger grants after FLLIPER_PDFLIP_DUAL_BYPASS_HEAD_AGE_S (hold=older-head, '0 running' wedge). PP0-local
    # (no collective, no wall clock in the decision); the head keeps retrying itself. The marker
    # '#1640 GRANT-INFEASIBLE' is a pure log line and is written with or without the switch. 0 = off (default).
    FLLIPER_PDFLIP_DUAL_GRANT_INFEASIBLE_SKIP = EnvBool(False)
    # #1920 HEAD-BYPASS-FLOOR (lever B, 1910): dual b9p/top112 still showed P-KV waits of 63-127 s
    # and ADMISSION-WEDGEs of 65 s because a RUNNING D request on a high row (``D-LIVE-FLOOR ... live_row=198899``)
    # blocks the D shrink; the oldest P waiter then holds (``hold=older-head``, ``_older_waits``) every younger
    # request that would be grantable NOW once it is older than FLLIPER_PDFLIP_DUAL_BYPASS_HEAD_AGE_S. With the
    # switch on (set it for BOTH groups: D publishes the flag, PP0 reads it) a head whose grant is short while D's
    # tick reports SHRINK-BLOCKED reason=live_floor does not hold a younger request whose own group grant
    # succeeds right now (order violation on purpose). Starvation guard: the head keeps priority whenever its
    # grant is satisfiable from the ledger's free bytes, and at most FLLIPER_PDFLIP_DUAL_HEAD_BYPASS_FLOOR_MAX
    # overtakers pass one head (then hold=older-head as before). Dual P, PP0-local decision (the told carries the
    # grant; no collective, no clock beyond the existing head age). Marker '#1920 HEAD-BYPASS-FLOOR'. 0 = off.
    FLLIPER_PDFLIP_DUAL_HEAD_BYPASS_FLOOR = EnvBool(False)
    FLLIPER_PDFLIP_DUAL_HEAD_BYPASS_FLOOR_MAX = EnvInt(4)
    # #1720 SEATS-STALL-OFF: on dual group P (--max-running-requests 1) the seat gate
    # declines with 'running=empty' whenever the ONE request slot is held by a mini request flying in the PP
    # ring (self.mbs, not running_batch); IntakeStallWatch never resets on a slot change, so after 1.0 s the
    # next observation fires a false-positive 503 (gate=seats) that aborts a healthy head (30-36 s cost).
    # With the switch on AND dual P (FLLIPER_PDFLIP_DUAL_LAYOUT=1, FLLIPER_PDFLIP_GROUP=P) the gate=seats
    # observation is skipped; a real wedge stays covered by wedge_recovery (gate=admission-wedge, >=20 s,
    # immediate). Pure env, identical on every rank, no clock in the decision. 0 = off (default).
    FLLIPER_PDFLIP_DUAL_SEATS_STALL_OFF = EnvBool(False)
    # #1730 FRONT-REJECT-OVERLONG (b9o: 27 of 28 claude-cli 503 = P's 400 'Input length (134k-150k) exceeds the
    # maximum allowed length (131072 tokens)', each one a 1-token stub that held a full ring slot on P and fed the
    # gate=seats stall): in the DUAL layout the front answers a request whose EXACT front token count (X-EXACT) is over
    # the group's --max-kv-per-request with HTTP 400 invalid_request_error (Anthropic or OpenAI body by route) BEFORE any
    # route/seat/leg 1, P untouched. Inert in the flip form (no dual layout), without an exact count, and without a
    # known cap. #1958 FRONT-CAP-LEVEL-TOP: the cap is min(--max-kv-per-request, P's max_req_input_len), the latter
    # read once from P's /get_server_info (top112: --dual-p-kv-max-tokens 114688 -> 114682), so prompts between P's
    # ceiling and max-kv no longer reach P. 0 = off (default).
    FLLIPER_PDFLIP_FRONT_REJECT_OVERLONG = EnvBool(False)
    # CONTEXT-GATE-KV-CAP (27b-int4ar 23.10., pdflip-4-82): in EVERY form the CONTEXT-GATE refuses against
    # min(the groups' context_length, their --max-kv-per-request) -- a prompt above the request cap but under the
    # context (131360 tokens against max-kv 131072, context 262144) was routed, reached D and died there with
    # REQ RE-CONSTRUCTED / aborts instead of the clean 400 a client (Claude Code) compacts on. Default on;
    # 0 = the gate uses the context length alone (as before).
    FLLIPER_PDFLIP_CONTEXT_GATE_KV_CAP = EnvBool(True)
    # Q-680 DUAL RESUME-STALE-LEDGER (dual y8w fs10031623: two P
    # followers kept 201/302 MB committed for 905 s, the front's RESUME-WAIT
    # held the whole queue): when P is idle (no leg in flight) and the only
    # thing a paused head waits for is "P committed" -- no pressure, no D
    # demand -- for this many seconds, the front resumes it.
    FLLIPER_PDFLIP_DUAL_RESUME_STALE_S = EnvFloat(10.0)
    # Q-696 DUAL D-CACHE-HOLDS-CARD (dual y8z fs10031909: P's
    # 94720-token grant waited 73.9 s on PP0's card while D held 225280 mapped
    # rows for ONE running request, 163929 of them evictable cache): once P has
    # waited for a card this many seconds (group MAX), a RUNNING D yields its
    # unlocked cache too and shrinks to its live floor; <= 0 = only an idle D
    # yields (the pre-Q-696 rule). DUAL_D_REGROW_HOLD_S: no D shrink this many
    # seconds after a D grow (GROW 110592->196608, SHRINK back and a
    # GROUP-WAIT for the same level within one second -> a second P pause).
    # Inert outside FLLIPER_PDFLIP_DUAL_LAYOUT=1 + FLLIPER_PDFLIP_GROUP=D.
    FLLIPER_PDFLIP_DUAL_D_LIVE_YIELD_WAIT_S = EnvFloat(4.0)
    FLLIPER_PDFLIP_DUAL_D_REGROW_HOLD_S = EnvFloat(5.0)
    # #1540 D-LOW-FIRST: D's KV allocator hands out ids in free-list order
    # (token allocator: freed ids go to the TAIL; paged: to the head, unsorted), so ONE running request
    # can sit on a page near the top of the mapped span and the D-KV shrink (live_floor) cannot give P's
    # card the rest back (b9i pdflip-0-50 page 229371 for 62 s, 1.4 GB). N > 0: every N-th allocation
    # call merges the released ids and sorts the free list ascending, so new work lands low and
    # max_live_id falls. A pure function of the replicated call count (never wall time), so every D
    # rank holds the same list. Inert outside the dual layout + group D. 0 = off (default).
    FLLIPER_PDFLIP_DUAL_D_LOW_FIRST = EnvInt(0)
    # D-COMPACT (dual262kbar1fs10061152: P's KV grant waited 473 s because two running seats held D rows
    # 198716/198717 and the D-KV span shrinks only from the top): when P has waited past
    # FLLIPER_PDFLIP_DUAL_D_LIVE_YIELD_WAIT_S and live rows above the shrink target hold the span, every D rank
    # moves them (KV bytes of all layers, owner-class preserving under uneven DCP; req_to_token, tree values,
    # prefix_indices, DFlash draft rows via the alias carry) to free ids below the target and shrinks in the
    # same tick. Three group collectives (plan fingerprint / copy ok / new floor), rollback before any
    # reference changes, named REFUSED otherwise (pdflip/dual_d_compact.py). DEFAULT ON, but inert outside
    # FLLIPER_PDFLIP_DUAL_LAYOUT=1 + group D + FLLIPER_PDFLIP_DUAL_D_KV_MAX_TOKENS > 0; 0 = off. The module reads
    # os.environ itself.
    FLLIPER_PDFLIP_DUAL_D_COMPACT = EnvBool(True)
    # #1420r DEFER-REARM (desk 1420 point 5): D-HANDBACK-DEFER is single-shot -- the one re-read lands
    # empty while P's write-through of the tail anchor is still in flight, the second W31 spends the
    # mark and the request goes back over P (second prefill, ~58 s). N > 0 = a mark whose read has
    # been issued is RE-ARMED up to N times (PASS-counted, so every D rank decides alike; the wall
    # bound stays the existing length-priced vote in ``pending``). 0 = off = the old behaviour,
    # byte-identical. Dual D only (dual_handback_defer.armed()). The module reads os.environ itself.
    FLLIPER_PDFLIP_DUAL_HANDBACK_DEFER_REARM = EnvInt(0)
    # #1500i PKVWAIT-INSTR (y9d4d, desk analysis 1390 Fix 1): LOG-ONLY census lines that name why a
    # full-arena D hands no VRAM to a waiting P -- the refusal reasons of ``spill_host_only``, the
    # evictable size after the D cache yield, the owner of D's topmost live row. At most one line per
    # 5 s per rank and marker, no collective, no behaviour. Inert outside FLLIPER_PDFLIP_DUAL_LAYOUT=1
    # (either group with its KV cap); 0 = no line, no cost.
    FLLIPER_PDFLIP_DUAL_PKVWAIT_INSTR = EnvBool(True)
    # #2004 D-WANT-LOCKED (card-0 wall 262k): dual D only. DEFAULT OFF = the old
    # code, byte for byte. On: D's level (``want``) is built from the rows it really holds (mapped - free -
    # evictable = ``locked``, a prefix the seats share counts ONCE) plus the not yet allocated need of the
    # queue and the chunked request, instead of the SUM of every request's full token count (pt4: mapped
    # 308634 for ~149246 occupied rows). Never above the old want; floor_want, the live floor and the
    # immediate grow stay. The module reads os.environ itself (dual_d_kv_stage.want_locked_armed).
    FLLIPER_PDFLIP_DUAL_D_WANT_LOCKED = EnvBool(False)
    # #1390f UNBACKED-DROP (y9d4d/B9, desk analysis 1390 Fix 2): dual D only. DEFAULT OFF = the old code
    # path byte for byte. On: while P waits for its card >= DROP_WAIT_S, the D group has no demand and no
    # hold and the shared arena refused a claim recently, D's cache yield drops un-backed childless leaves
    # (group-uniform order on the tick collective; a parked/held request blocks it).
    FLLIPER_PDFLIP_DUAL_D_UNBACKED_DROP_ON_WAIT = EnvBool(False)
    FLLIPER_PDFLIP_DUAL_D_UNBACKED_DROP_WAIT_S = EnvFloat(8.0)
    # #1430q LATER-TOLD DROPS HELD ZOMBIE: dual P followers only. A told verdict of a later PP0 list than a held (#1180-W) waiting-queue abort takes
    # that abort's unadmitted instance (a zombie; the told belongs to the rid's NEW instance) out of the queue, object-exact.
    # #DPJ-S1: on by default; =0 = the old code path.
    FLLIPER_PDFLIP_DUAL_LATER_TOLD_DROP = EnvBool(True)
    # #1470 POP KEEPS TWIN: dual P followers only. The #1180-W 'pop' verdict (PP0 popped the aborted request at receipt) takes out only the objects the hold was
    # made for when a newer instance of the same rid is queued, instead of AbortReq(rid) (prefix: both instances + the
    # new instance's told).
    # #DPJ-S1: on by default; =0 = the old code path.
    FLLIPER_PDFLIP_DUAL_POP_KEEPS_TWIN = EnvBool(True)
    # #1480 LEND-RESUME-GATE (B9c): dual FRONT only (the P-stage ladder). DEFAULT ON (new
    # features on; 27B dual 21.10. the same class again: PP0's reclaim refused, 939524096 B lent, P resumed
    # 200 ms later, the 5090 ran to driver_free 2.7 MiB); =0 = the old code path byte for byte. On: the front's resume 'from=lend' needs every P stage file at lent==0. The front read the stage files under
    # the tag 'pdflip' (its own env carries neither FLLIPER_PDFLIP_DUAL_KV_TAG nor FLLIPER_PDFLIP_TAG, the P ranks' env does), so
    # p_lent was always 0 and P resumed 200 ms after PP0's REFUSED reclaim (1.85 GiB lent, 302 MiB free) -> OOM. On: p_lent is
    # read under the front's own --tag too (max with the old reading); a refused/open reclaim holds the resume.
    FLLIPER_PDFLIP_DUAL_LEND_RESUME_GATE = EnvBool(True)
    # #1495 FRONT-KV-TAG (desk 1495): the front's reads of the dual P stage files
    # (_dual_p_stage_reading: grant/air/weights/card_room/p_lent; d_signal_file;
    # the ANCHOR-OWED read_room) key the file names by FLLIPER_PDFLIP_DUAL_KV_TAG or
    # FLLIPER_PDFLIP_TAG, which only the RANK env carries (launcher dual_share_env);
    # the front env (fenv = dict(os.environ)) has neither, so the front reads
    # wkvs-sha1("pdflip")-ppN.json and finds nothing: the pressure ladder is BLIND in
    # every dual boot (p_lent always 0, the resume after stage 1 goes at once).
    # On: the launcher exports the boot's --tag as FLLIPER_PDFLIP_DUAL_KV_TAG into the
    # FRONT env (dual layout only). The ladder then SEES the cards: new stalls are
    # possible (P held while a lend is open), so this is its own observed boot.
    # DEFAULT ON since 22.10. (new features on; 27B dual 21.10.: the
    # blind ladder left PP0's 939524096 B awake loan in the 5090's card budget while P
    # regrew its cache -- driver_free 2.7 MiB); =0 = front env byte for byte as before.
    # The launcher reads the raw env (dual_front_kv_tag_env), this entry is its catalog.
    FLLIPER_PDFLIP_DUAL_FRONT_KV_TAG_FIX = EnvBool(True)
    # #1956 WAKE-SEES-LOAN (f9 rc12z30y9f9, 05.10., PP1 W-DUAL-P-WAKE-SHORT): dual FRONT only (the P-stage
    # ladder). DEFAULT OFF = the old code path byte for byte. The front's wake from sleep is guarded per card by
    # card_room (free >= that card's loan + one P step + D's look-ahead); without the env tag the front read no
    # stage file, card_room was None and the fallback 'free_min >= weights+grant+air' compared against 0+0+0 -> P woke
    # the instant a D seat ended, while D's waiting group grant had taken 178782208 B of PP1's 3235905536 B sleep loan.
    # On: card_room is built from the stage files under the front's own --tag as well, a wake from sleep
    # needs card_room (blind = P stays asleep, one named line) and the sleep leg's RPC answered (the loan is published
    # at its end). No reserve, no D brake: D may grow into the loan; P returns only once the card has it free again.
    FLLIPER_PDFLIP_DUAL_WAKE_SEES_LOAN = EnvBool(False)
    # #1962 P-LAYER-STREAM (dual P, PP0 only; pdflip/p_layer_stream.py). DEFAULT OFF = the old code path byte for
    # byte (nothing is built, no hook installed, the grant path never calls in). Goal: Dual-P prefills 262144 tokens
    # (1959/1960: the K0 pool is 3.3 GB against 6.0 GB for level 266240; no static cut carries it under D load).
    # On: when PP0's atomic group grant is short ONLY on PP0's own card, PP0 pauses whole weight-chunk tags of its
    # P-PRIVATE layer bytes (TMS pause, VA kept), lends the freed bytes to the card pool and streams those layers'
    # tensors from pinned host images per forward (side stream, FLLIPER_PDFLIP_DUAL_P_LAYER_STREAM_PREFETCH layers
    # ahead) -- the 27B analogue of NF's "experts out, KV in", staged by the prompt's level. Regain at idle when the
    # ledger has the bytes back (P never presses D; D may grow into the loan, then P keeps streaming). PP0 runs
    # eager while a unit is paused (graphs read the paused VA). Same math, same outputs, no collective, no rank
    # but PP0 changes behaviour.
    FLLIPER_PDFLIP_DUAL_P_LAYER_STREAM = EnvBool(False)
    # layers whose streamed tensors are copied ahead of the forward (staging = this many layers' bytes).
    FLLIPER_PDFLIP_DUAL_P_LAYER_STREAM_PREFETCH = EnvInt(2)
    # #1540 D-SIGNAL-SEATS (dual front, default off): d_signal (D's id-space / Mamba-arena reading,
    # dual_d_priority.d_signal_short) counts as pressure only while D really has work that needs the
    # rows -- a live seat (front._d_seats_live) or a leg-1-done request waiting for one
    # (front._ready_for_d). B9e: with the tag fix the ladder SAW id_space 0.93-0.99
    # (D holds cache rows, running-req 0) as pressure in every tick, P slept after the lend (stage 2)
    # and never woke (pressure<=0 is a wake condition); only a workaround (D_ID_PRESSURE=1.0) existed.
    # On: no live seat and nothing waiting for one -> d_signal contributes 0 (ledger bytes unchanged).
    # DEFAULT ON since 22.10. (new features on): with the front's own-tag reading
    # (31c8d07d72) dual round 2 saw "d_signal id_space=0.99" at boot with no D seat, lent and
    # slept P, and no LONG request was ever served (B9e again). =0 = byte for byte as before.
    FLLIPER_PDFLIP_DUAL_D_SIGNAL_SEATS = EnvBool(True)
    # #1986 D-SEAT-LONG-FIRST (dual front, default 0 = off): N > 0 -> a request whose finished P leg 1 COMPUTED
    # >= N tokens (leg1 prompt_tokens - cached_tokens) takes the next free D seat before the waiting requests
    # that did not (pdflip/dual_seat_long_first.py). Only the ORDER OF THE WAITING for a free seat changes: no
    # running decode is touched or parked, seats/KV gates/backfill unchanged, front-side only (no collective,
    # no wall clock). pt2 (fs10051150): a 174 s P leg (249962 tok) waited 43 s without a D seat and was dropped
    # by the client's 300 s timeout. Suggested 32768 for the metal check.
    FLLIPER_PDFLIP_DUAL_D_SEAT_LONG_P_TOKENS = EnvInt(0)
    # (dual front, default off): with FLLIPER_PDFLIP_DUAL_D_SEAT_LONG_P_TOKENS > 0 the 'long' measure becomes the
    # RAW prompt length of the request (leg1 prompt_tokens, est_prompt as fallback) instead of the tokens the LAST
    # P leg computed (prompt - cached). pt4: the 250k needle, paused 3x and resumed from L2, computed only 8257 in
    # its last leg and did not count as long. Threshold unchanged (metal: 131072). Off = old measure, byte for byte.
    FLLIPER_PDFLIP_DUAL_D_SEAT_LONG_USE_RAW_PROMPT = EnvBool(False)
    # #1976 D-SIGNAL-LOCKED (dual front, default off): d_signal reads D's LOCKED rows (mapped - available -
    # evictable, over the 1M-row id space) and the Mamba arena's PINNED slots instead of the table fill
    # (id_space = size - available - evictable, which counts the rows D never mapped; arena = COMPLETE
    # slots, a full cache). f11 (fs10050941): id_space 0.91-1.00 and arena 111-112/112 in every
    # tick, so each D seat (56 of 67 stage-1 events within 1 s of a D-ADMIT) stopped P with d_need = one P
    # grant step (92274688 B = 4096 tok x 22528 B) while no card was short; 10 P-PAUSE of the 262k leg, 69 %
    # of the wall clock P asleep (stage 2). On: the front takes locked_frac / arena_pinned from D's published
    # reading (an older D without them: the old fields). DEFAULT ON since 22.10. (dual round 2:
    # id_space 0.99 = the 1M-row table counting rows D never mapped). =0 = byte for byte as before.
    FLLIPER_PDFLIP_DUAL_D_SIGNAL_LOCKED = EnvBool(True)
    # #1989 D-PARK OLDER-LIVE-FREE (dual D, default off): a SEAT-AGE victim (pressure park) that waits only
    # because an OLDER request is RUNNING (``d_seats.admission_gate`` older_live; no older one still waiting
    # for it, no decode-first deferral, nothing parked outside the queue) cannot resume this pass -- so it
    # no longer holds every younger newcomer behind the barrier while free seats exist. Newcomers take at
    # most ``seat_cap - running - parked`` seats this pass (the parked one's seat stays held); KV, X gate,
    # HOL and the adder decide as always. pt2 (fs10051150): pdflip-0-7 displaced for
    # pdflip-0-5, 0-5 decoded 12648 tokens for 243 s, D ran bs=1 with 5 of 6 seats waiting (0 X-GATE,
    # 0 Prefill batch in 209 s), pdflip-0-18 (1132 tok) got its first token after 233 s. Off = as before.
    FLLIPER_PDFLIP_DUAL_D_PARK_OLDER_LIVE_FREE = EnvBool(False)
    # ENABLE_PARK_L3 (rc12s: D held 5213 of 5461 KV arena slots
    # by reference while it slept -- 2 parked + 3 held requests -- and P's
    # claims found "no free slot"): a request that does not run on D (parked,
    # in the dormant hold) holds NO arena reference over a flip. Its span is
    # kept by ORDER (pdflip.handoff_pending role "park"), copied to the L3 disk
    # store in the background (PARK_DEMOTE_S), and read -- reference, pin,
    # device load -- at the wake. False = the pre-hold read (reference
    # and pin during the sleep), byte for byte.
    FLLIPER_PDFLIP_ENABLE_PARK_L3 = EnvBool(True)
    # ENABLE_PARK_HOLD_YIELD (HY, NF y3w / y3u): a D park
    # whose forced host write-through the full arena refuses takes the pages
    # of a HELD (not running) request whose whole span has an L3 copy -- one
    # MIN vote over the TP group, the same give-back on every rank, the
    # refused backups again; the wake reads the held request from L3. Before:
    # the park's KV died with the sleep and P recomputed ~125k tokens (30 s).
    # False = the refusal stands (the marker line still counts need/held).
    FLLIPER_PDFLIP_ENABLE_PARK_HOLD_YIELD = EnvBool(True)
    # ENABLE_SHORT_READ_ANCHOR (SA, NF y3v 5327bdfa17, pdflip-46-98): a store
    # read whose KV ended short still reads the recurrent state (and the QSA
    # index pages) at the deepest anchor inside the landed pages; that anchor
    # is the rank's cut. Before: the extra pools were skipped for every
    # short read, the cut inserted 45824 KV tokens without a state, PP0's
    # walk refused them (#TF told=0) and P re-prefilled 54226 tokens. Only
    # where the rank decides its own cut (no attention-TP reduce). False = the
    # pre-SA skip, byte for byte.
    FLLIPER_PDFLIP_ENABLE_SHORT_READ_ANCHOR = EnvBool(True)
    # ENABLE_WAKE_READ_EARLY (F22, 29.09.): the hold read is issued at the
    # START of D's weight legs instead of after the kv resume, so the store
    # reads (aux threads, host only) run beside the ~1.5 s of legs. Measured
    # posten without it (#1471 SETTLE held_after_wake_s): z30w-park median
    # 0.60 s, z30x2-kvdemand 0.35 s; x178 (read during the flip) 0. The
    # reference exists from the wake's first RPC on -- P has drained by then
    # (the front drains before the sleep/wake pair), so the measured fault
    # (a reference over P's whole phase) stays closed. Model-neutral; default ON
    # since 03.10. (60 NF boots since 30.09., 99x '#248 WAKE-READ-EARLY issued='
    # on D; the 27B tree ships it ON). =0 restores the release-time read.
    FLLIPER_PDFLIP_ENABLE_WAKE_READ_EARLY = EnvBool(True)
    # TAIL-STAGE-EARLY (30.09., NF y4k/y4l P->D, pdflip/tail_adopt.stage_early):
    # the E2 tail staging of the dormant hold starts at the START of D's weight
    # legs (beside them, host-only) instead of at the first prefetch check
    # after the wake. Measured: PDFLIP-TAIL-READY waited_ms (the H45 hold on a
    # finished store read) median 291 ms (y4l, n=12) / 286 (y4k, n=14), up to
    # 757 at a wake cohort of 6 -- inside flip_first_work. Off until metal.
    FLLIPER_PDFLIP_ENABLE_TAIL_STAGE_EARLY = EnvBool(False)
    # TAIL-STAGE-AFTER-LEGS (30.09., NF y4s/y4s-tse P->D): with TAIL-STAGE-EARLY
    # on, start that staging after the LAST weight collect (legs end, before
    # the expert rearm) instead of at the legs' start. Measured y4s-tse vs y4l
    # at 5-6 seats: the staging threads (part read, digest, pin_memory per
    # layer) ran beside the collectors -- D collector issue_ms 202-286 ->
    # 359-1127 ms on TP0, P deposit credit waits 451-584 -> 951-2094 ms, legs
    # 1522 -> ~2030 ms median; the post-wake gain (TAIL-READY 291 -> 0 ms) is
    # kept in part, since the staging still starts before the first pass.
    # Off = the leg-start site of TAIL-STAGE-EARLY, unchanged.
    FLLIPER_PDFLIP_TAIL_STAGE_AFTER_LEGS = EnvBool(False)
    # TAIL-STAGE-WORKER (30.09., NF y4x/y4w P->D, pdflip/tail_adopt): the E2 tail
    # staging runs on ONE long-lived worker thread per rank (a queue, not a
    # thread per rid) and copies into ONE host arena pinned once (sized from
    # the form: D's seat cap x the held tail of one rid), never pin_memory()
    # per tensor. Measured: staged at the legs' start (y4w, 6 seats) the
    # per-rid threads slowed the D collectors (TP0 issue_ms 452 vs 247 in y4l,
    # P credit waits 1069 vs 457); staged behind the legs (y4x, TSAL) they
    # slowed the expert rearm (TP0 375 vs 90 ms) and TAIL-READY came back
    # (338 ms). Off = one thread and pin_memory() per rid, unchanged.
    FLLIPER_PDFLIP_TAIL_STAGE_WORKER = EnvBool(False)
    # WAKE_READ_ARENA_GATE (30.09., NF y4b ep18): the hold reads of
    # a wake are issued in hold (arrival) order only while their pages fit in
    # the KV arena together (its slot count -- no reserve); a younger read
    # whose pages would overrun it waits parked in the settle, by name,
    # and is issued as soon as the older reads leave the settle. y4b: three
    # hold reads of 1412 + 1728 + 3841 = 6981 pages against 6485 slots, and
    # pdflip-16-29's L3 fills evicted 449 of its OWN kept pages
    # ORDERED-EVICT) -- 4 re-reads, 4.5 s held after the wake.
    FLLIPER_PDFLIP_ENABLE_WAKE_READ_ARENA_GATE = EnvBool(True)
    # X_FLOOR_CREDIT (H98x, 30.09., NF y4b D pdflip-14-27): on a Form A
    # group the X gate credits the group's USABLE floor -- the depth every
    # rank admits (host: its admission match, workers: their KV reach) --
    # when it lies above the head/store terms. A Form A expert worker's head
    # walk is refused by its own absent mamba bytes (MambaComponent:
    # absent) and votes 0, so the head MIN was 0 and W31 priced the whole
    # prompt (110438) of a request whose 109440-token prefix sat on TP0's
    # device: W50, P re-prefilled it. Off = the pre-H98x pricing.
    FLLIPER_PDFLIP_ENABLE_X_FLOOR_CREDIT = EnvBool(True)
    # RVP_CAPACITY_PARK (30.09., NF y4b D pdflip-32-72):
    # a streamed request the X gate refuses right after a store read that ended
    # short although the store holds its context (P wrote it: delivered 39168
    # of deliverable 95104, total 95137) is kept parked on D and re-read when
    # the arena has room -- no P leg (P already has it), no attempt spent, no
    # W50 to the client. Bounded by this many seconds from its first capacity
    # park; past it the RESUME-VIA-P legs / the named end apply as before.
    # 0 = off. y4b: two needless P legs (p_ms 7712 / 7460, flips included),
    # then the third refusal ended the client's stream with W50.
    FLLIPER_PDFLIP_RVP_CAPACITY_PARK_S = EnvFloat(120.0)
    # WAKE_READ_EARLY_SPREAD (PDFLIP-S, 02.10.): the early hold reads are not
    # registered all at once before the first resume (PDFLIP-WAKE-TAIL read_early
    # p50 89 ms / max 319 in N4p, p50 301 / max 789 in N4f -- P's depositors
    # wait for D's first collect meanwhile), but one per weight tag, right after
    # that tag's collect went to the worker, the rest after the last tag:
    # beside the collects, still early. Same hold order on every rank, no other
    # collective in the loop. 0 = all at the legs' start (d1e5da09dc).
    FLLIPER_PDFLIP_WAKE_READ_EARLY_SPREAD = EnvBool(True)
    # WAKE_READS_FROM: ... and not behind the first ones: the tag (from 0) behind
    # which the first read stands. A read holds the loop's thread for 30-40 ms
    # (27B, three of them, 79-127 ms a change), and at the leg's start every lane
    # waits for this thread to map its pages: the first stage's lanes stood still
    # for 100-114 ms before their first tag. Behind the fourth tag as many
    # collects are under way as the loop may be ahead of (two workers and one
    # more): it would wait there anyway, and the copies run beside the read. The
    # front asks once a change, the switch file first (pdflip/change_switches.py),
    # and says it to every rank: the reads carry a collective. 0 = from the first.
    FLLIPER_PDFLIP_WAKE_READS_FROM = EnvInt(3)
    # CAPPARK-FLIP-HOLD (08.10., NF dauer10081045 D->P flip epoch 4->5): while
    # a flip park is open (park_running until the sleep / the awake re-queue)
    # the capacity re-queue does not run -- the capacity-parked requests
    # ride the flip and the wake's hold read takes them up. On metal the
    # re-queue ran three just-parked requests to their end while the front's
    # D->P quiesce waited 28180 ms for D. Off = the re-queue inside the park.
    FLLIPER_PDFLIP_ENABLE_CAPPARK_FLIP_HOLD = EnvBool(True)
    # PARK_DEMOTE_S: the tick of the background thread (D, attention
    # rank 0, never the scheduler thread) that copies the kept pages of
    # parked and waiting rids from the arena to HiCacheFile without freeing
    # them -- a claim may then free such a page without I/O (stage ii).
    # 0 = no demotion (every kept page stays copy-less: stage iii).
    FLLIPER_PDFLIP_PARK_DEMOTE_S = EnvFloat(1.0)
    # PARK_DEMOTE_BATCH: pages copied per write batch of the demoter.
    FLLIPER_PDFLIP_PARK_DEMOTE_BATCH = EnvInt(256)
    # FORM_A_DEADLOCK_STOP_S (H106, rc12z23 D): on a Form A
    # D group the attention host's admission verdict for the queue head has
    # refused with NOTHING running and an unchanged budget for this many
    # seconds -> every rank stops by name (FormAAdmissionDeadlock) instead of
    # standing still until the deadman. Decided on the host, carried by the
    # H105 verdict broadcast. 0 = never stop.
    FLLIPER_PDFLIP_FORM_A_DEADLOCK_STOP_S = EnvFloat(120.0)
    # ENABLE_FORM_A_STALE_VOTE_DEFER (H98d, NF xc D 07.10.,
    # pdflip-130-2092): the H98 group depth is a snapshot from the top of the
    # pass; an earlier admission of the SAME pass can evict the attention
    # host's tail (xsn285 load-back drain, P-FUND KV-ONLY drops the anchors),
    # so the host admits less than the planted depth. On: the host refuses
    # THIS admission through the H105 verdict (OTHER) -- every rank keeps
    # the request queued, the next pass votes again from the trees as they
    # are. The H98 stop (FormAHostBelowGroup) stays for the same
    # (local, group) three passes running and wherever no H105 verdict
    # channel exists. Off = the immediate stop (pre-H98d). Reached only
    # where that stop would have fired; everywhere else byte-identical.
    FLLIPER_PDFLIP_ENABLE_FORM_A_STALE_VOTE_DEFER = EnvBool(True)
    # ENABLE_FORM_A_ADMIT_ROOM_FIRST (H98e, the cause behind H98d, NF xc D
    # 07.10., pdflip-130-2093 -> pdflip-130-2092): a Form A load-back
    # whose group ADMIT is already taken (worker off the token cut, every
    # rank on it) decides its room from the LIVE pool with a shortfall-only
    # eviction on its FIRST attempt (H105c's follow-room). Off = the first
    # attempt goes through the pass-published floor, whose refusal runs the
    # xsn285 full drain (every evictable leaf, the voted-but-not-admitted
    # prefixes of the same pass included) before H105c retries from the
    # live pool. The host-first path (H105b/H106) is not touched.
    FLLIPER_PDFLIP_ENABLE_FORM_A_ADMIT_ROOM_FIRST = EnvBool(True)
    # POOLLEAK_INSTR (NF y9nf6 boot 3: "[full] ... withheld=92672
    # ... deficit of 128 row(s)" + 3 mamba slots on TP1/TP2 right after a D
    # park): LOG-ONLY instruments, no behaviour -- per-request pool holdings
    # and the pool ledger before/after the park's retract_all, a read-only
    # ledger line after every park, and in the leak report the enumerated
    # leaked full ids MINUS the KvRowCap-withheld ids (pdflip/poolleak_instr.py).
    FLLIPER_PDFLIP_POOLLEAK_INSTR = EnvBool(False)
    # L3_WRITE_BEHIND_S (L3-REUSE 0928, NF rc12z13: the first request after a
    # boot read 399 of 512 KV pages from L3 -- the rest had been in the
    # boot's /dev/shm arena only -- and the QSA index for 47): the tick of the
    # background thread (the persistent store's index owner, P PP0 and D TP0,
    # never a scheduler thread) that copies every COMPLETE L2 arena page
    # without an L3 copy to the persistent disk store, without freeing it. A
    # restart then resumes from L3 instead of re-prefilling. 0 = L3 is written
    # only when a page leaves L2 (the pre-0928 form).
    FLLIPER_PDFLIP_L3_WRITE_BEHIND_S = EnvFloat(2.0)
    # L3_WRITE_BEHIND_MIB: bytes copied per arena and pass (KV 786 KiB pages:
    # 325 per pass; mamba blobs 56 MiB: 4 per pass).
    FLLIPER_PDFLIP_L3_WRITE_BEHIND_MIB = EnvInt(256)
    # L3WB-SLICE (27B z30y10, dcdb9ab8f9, D TP0): ONE pass
    # after the P->D gate opened ran 17.6 s (cpu_ms=17574.6) over new=4092
    # stems for 8 pages written, and TP0 answered nothing in that window
    # (front W3). SLICE_MS bounds one uninterrupted burst of the pass (census,
    # stem read, stat, pair gate, write): when it is used up the pass stops at
    # a slice edge, remembers where (per-arena cursor) and the thread
    # continues after YIELD_MS instead of the full tick -- the work is
    # stretched, never dropped. 0 = the pre-slice form (one pass does
    # everything it finds).
    FLLIPER_PDFLIP_L3_WRITE_BEHIND_SLICE_MS = EnvFloat(25.0)
    FLLIPER_PDFLIP_L3_WRITE_BEHIND_YIELD_MS = EnvFloat(25.0)
    # 540 L3WB-ANCHOR-FIRST (27B y8r 55c95a89c7, D>P flush 2.9 s): the write-
    # behind visited the arenas in open order and the KV arena (720896 slots,
    # 50-150k new stems) never ended its cycle (cont=1 for minutes), so the
    # mamba anchor arena behind it (112 x 78 MiB) was NEVER reached. Every
    # anchor claim of the flip's FLUSH-PUBLISH then evicted a slot without an
    # L3 copy and wrote it synchronously (d, CRC + fsync of 78 MiB,
    # ~140-400 ms each; y8r TP1: 5 such writes, sweep 1039 ms; the
    # same passes with only on_disk drops: 89 ms). Arenas whose slot is at
    # least this many MiB (the anchor arenas; KV/QSA/draft pages are KiB) go
    # first (before QSA) and are revisited from slot 0 with a fresh byte
    # budget on EVERY pass, continuation or not. 0 = the open order.
    FLLIPER_PDFLIP_L3_WRITE_BEHIND_ANCHOR_MIN_MIB = EnvInt(1)
    # 540 PLAN-WARM-DEFER (pdflip/l15_restore.warm_plan_async): the L1.5 wake
    # plan's warm thread is started in D's sleep flush; it now waits until D
    # is dormant (kv paused) before its pure-Python walk over every held token
    # (~0.6-0.9 s at 150k rows), at most this many seconds, so it never
    # competes for the GIL with the rest of the D>P sleep leg. 0 = build at
    # once (the pre-540 form).
    FLLIPER_PDFLIP_L15_PLAN_WARM_DEFER_S = EnvFloat(5.0)
    # L15-POOL S1 (docs/L15-POOL-ENTWURF-1004.md sec 7): LOG-ONLY shadow of the
    # pooled L1.5 admission (pdflip/l15_pool.py) at the D sleep flush -- what a
    # hold against the SUM of all cards' segments (KV + end anchors, guests in
    # foreign segments) would keep vs what the per-rank path keeps today.
    # Emits L15-POOL-SHADOW and the launcher's L15-POOL line; changes nothing.
    # Only in the L15 path (FLLIPER_PDFLIP_L15=1, never --dual-layout: W-L15-DUAL).
    # The ranks read it through l15_pool.pool_shadow_on(os.environ) (1/true/on/yes),
    # like every FLLIPER_PDFLIP_L15* switch. Default off = today byte for byte.
    FLLIPER_PDFLIP_L15_POOL_SHADOW = EnvBool(False)
    # L15-POOL S2 (docs/L15-POOL-ENTWURF-1004.md sec 7, KV only, no anchor): the
    # pooled hold takes effect. A rank with no home segment (cap 0) is no longer
    # refused/refilled from L2 alone: the hold is admitted against the SUM of the
    # segments (its KV shards need guest room in the capped ranks' free hold
    # rows), the plan checks that room BEFORE the retain moves anything (a
    # request without room is dropped, never held half), the cap-0 rank's rows
    # park card to card in the capped ranks' segments (pdflip/l15_park.py, group
    # all_to_all) and come back at the wake; any pool failure = the group falls
    # back to today's L2 refill. Marks: L15-POOL-OUT / L15-POOL-BACK /
    # L15-POOL-CHECK. Only in the L15 path (FLLIPER_PDFLIP_L15=1, 27B, never
    # --dual-layout: refused by name). Read by the ranks through
    # l15_pool.pool_on(os.environ) (1/true/on/yes). Default off = today's
    # per-card path byte for byte.
    FLLIPER_PDFLIP_L15_POOL = EnvBool(False)
    # L15-POOL S3 (docs/L15-POOL-ENTWURF-1004.md sec 3.2-3.3/4.1/7, KV only, no
    # anchor): part switch ON TOP of FLLIPER_PDFLIP_L15_POOL (S3 without POOL is
    # refused by name, W-L15-POOL-S3-NEEDS-POOL). EVERY rank may overflow, not
    # only the rank without a home segment: what does not fit a rank's own hold
    # region lies as guest rows in the free rows of the other segments (Q3 rule:
    # home first; guests by free area x measured link rate of the barlink matrix,
    # the slowest card only as the last overflow), admission runs against the SUM
    # of the segments, the hold manifest becomes v2 (guest placement + caps in
    # the group fingerprint, so ranks that disagree on the placement fall back
    # together), the guest rows are sampled at the wake (L15-POOL-CHECK, L15-CHECK
    # with guest rows) and a failed park of a capped rank's overflow is a group
    # fallback. Q2: the cap-0 rank's L2 duty (post_vote) stays. Default off = the
    # S2 path (or today's per-card path when POOL is off) byte for byte.
    FLLIPER_PDFLIP_L15_POOL_S3 = EnvBool(False)
    # L15-POOL S4 (docs/L15-POOL-ENTWURF-1004.md sec 1.2/3.3/4.5/5.2 N4/7, KV AND
    # END anchor = a WHOLE request): part switch ON TOP of FLLIPER_PDFLIP_L15_POOL and
    # FLLIPER_PDFLIP_L15_POOL_S3 (S4 without them is refused by name,
    # W-L15-POOL-S4-NEEDS-S3). The anchor share (GDN head share, priced in bytes
    # from the MambaBlobSpec) of a rank WITHOUT a home segment lies as a byte guest
    # in the free KV hold rows of a host rank (same free rows as the KV guests; the
    # Mamba hold region is too small, zeroed by every flush and ledgered); admission
    # counts KV rows AND anchor bytes against the sum of the segments, a request
    # whose anchor finds no room is not held at all (no half hold), the manifest v2
    # carries the anchor guests, the pricing and the row bytes in the group
    # fingerprint, the source checksum covers the anchor bytes, and a wake whose
    # anchors came back from the pool loads none from L2 (no 'Mamba anchor missing'
    # re-prefill from a stale L2 generation). Q2: the L2 duty (post_vote, anchor L2
    # identity) is unchanged. Default off = the S3 path byte for byte.
    FLLIPER_PDFLIP_L15_POOL_S4 = EnvBool(False)
    # L15-POOL S4b (docs/L15-POOL-ENTWURF-1004.md sec 5.2 N4):
    # part switch ON TOP of FLLIPER_PDFLIP_L15_POOL,
    # _S3 and _S4 (S4b without S4 is refused by name, W-L15-POOL-S4B-NEEDS-S4; dual /
    # non-27B refuse it too). The anchor count is no longer capped at
    # FLLIPER_PDFLIP_L15_ANCHOR_CAP for the ranks WITH a home segment: the anchors
    # beyond the cap (their Mamba hold region is anchor_cap+1 slots) lie as bytes
    # in free KV hold rows -- first the rank's own home segment, then as a guest in
    # the foreign segments (Q3: home first, then free area x rate, never a card
    # name). Admission plans KV rows AND all anchor bytes of ALL ranks together
    # against the SUM of the free rows (whole requests, all or nothing, in the
    # candidate order): the anchor consumes rows, KV gets the rest (max KV shrinks
    # only as far as an anchor really displaces free rows). The anchor count, the
    # cap and the pricing ride the plan digest and the manifest v2 fingerprint; the
    # wake reads the overflow anchors back from the hold rows (source checksum),
    # nothing from L2. Default off = the S4 path byte for byte.
    FLLIPER_PDFLIP_L15_POOL_S4B = EnvBool(False)
    # L15-POOL S1b (pdflip/l15_pool_peak.py): the planner input P_AWAKE_PEAK_MIB
    # per card, built from measured PDFLIP-VRAM-PEAK windows (scripts/
    # l15_pool_peak_record.py): per card the MAXIMUM over boots/lines with its
    # origin, never a mean, never an estimate. On: with FLLIPER_PDFLIP_L15=1 the
    # pool record is the only source of the peaks (no record for a card = no
    # pool share there) and one ``L15-POOL-PEAK card=.. peak_mib=.. source=..
    # n=..`` line per card is printed. 0 = the planner byte for byte as before.
    # _FILE overrides pdflip/profile_records_data/l15_pool_peak_<profile>.json.
    FLLIPER_PDFLIP_L15_POOL_PEAK_RECORD = EnvBool(False)
    FLLIPER_PDFLIP_L15_POOL_PEAK_RECORD_FILE = EnvStr("")
    # L3FILL_JOIN_WAIT_MS (L3FILL-JOINED 30.09., NF y4a ep36 pdflip-36-74): how
    # long an L3 -> L2 fill waits for a stem another writer has CLAIMED to
    # become COMPLETE before it counts as a miss. A prefix read ends at its
    # first miss, so one JOINED page cut a 1070-page prefix at 146 (the rest
    # re-prefilled). Only on the prefetch io threads (hicache-prefetch-io-<k>);
    # the scheduler, flip and decode threads never wait. 0 = the pre-0930 form.
    # 5000 (NF h10
    # pdflip-4-82: 3 joined stems at the head of a 1024-page fill gave bound_ms=300 and cut a 127k prefix at 19k,
    # 108k re-prefilled ~25 s against ~1 s of read). The wait is NOT a budget for a live writer: it ends the moment
    # the writer completes, and only a writer that stopped is cut -- at the stale-claim age
    # (L3FILL_STALE_CLAIM_S, 5 s), the one rule for 'this writer is dead'. Floor = cap = that age.
    FLLIPER_PDFLIP_L3FILL_JOIN_WAIT_MS = EnvInt(5000)
    # STORE-SHORT (NF h6, pdflip-4-17): a claimer fills its whole
    # batch and completes it at once -- 385 stems took 460 ms (837 pages/s
    # under the read storm), so a flat 300 ms ended the prefix 160 ms early.
    # The wait is priced on the joined stems: max(JOIN_WAIT_MS, stems x
    # PER_PAGE_MS), at most JOIN_WAIT_MAX_MS. A dead or stalled writer is
    # still cut by L3FILL_STALE_CLAIM_S. PER_PAGE_MS=0 = the flat form.
    FLLIPER_PDFLIP_L3FILL_JOIN_WAIT_PER_PAGE_MS = EnvFloat(2.0)
    FLLIPER_PDFLIP_L3FILL_JOIN_WAIT_MAX_MS = EnvInt(5000)
    # ROOM-WAIT (NF h8, pdflip-0-10): an L3 -> L2 fill whose stems find
    # the shared arena FULL (every slot referenced by a read or pinned by a
    # running load-back) evicts + claims again every 25 ms for at most this
    # long instead of ending the prefix there. Prefetch io threads only.
    # 0 = the pre-1014 form (the prefix ends at the first FULL stem).
    FLLIPER_PDFLIP_L3FILL_ROOM_WAIT_MS = EnvInt(5000)  # 14.10.: as the join wait -- reading beats re-prefilling; a stuck arena is cut at the stale age
    # READ-ROOM 1015 (NF h16p, zero avoidable tokens; boots ..._226aad7105_1015_*, P, 46 PP0
    # ``PDFLIP-READ-DEPTH cause=arena_full`` cuts, pdflip-4-25: 977 stems, claimed=0 after the 5 s room
    # wait, ``tree=6478 tree_in_use=0``): a fill that finds the arena FULL after the clock posts its need next
    # to the arena; every PP rank's scheduler (check_hicache_events) hands back L3-backed tree copies
    # (``_w3_arena_spill``) for the deficit. Default ON; 0 = the old fill (no post, the 5 s room wait).
    # READ_ROOM_WAIT_MS = the room wait's idle bound while the request is armed (more than three scheduler rounds
    # of a 2-3 s chunk forward, below the told Frist cap of 12 s so a wait never outlives the group's patience);
    # REPOST_MS = pace of a fill's repeated posts.
    FLLIPER_PDFLIP_READ_ROOM = EnvBool(True)
    FLLIPER_PDFLIP_READ_ROOM_WAIT_MS = EnvInt(10000)
    FLLIPER_PDFLIP_READ_ROOM_REPOST_MS = EnvInt(1500)
    # L3FILL_STALE_CLAIM_S (L3FILL-JOINED (3), 30.09.): a claim whose writer is
    # alive but delivered no byte for this long is taken from its key
    # (arena_quarantine_stale, generation-safe: a late completion of the old
    # writer is refused by name, status 6) and the fill claims the stem fresh.
    # y4a: 29 stems JOINED for >= 6 s blocked D and P. 0 = never.
    FLLIPER_PDFLIP_L3FILL_STALE_CLAIM_S = EnvFloat(5.0)
    # JOIN-LIVENESS (NF h16, pdflip-10-86): the JOIN / ROOM waits
    # follow progress -- a completed stem or a claim taken over restarts the
    # idle clock; nothing moving for max(bound, STALE_CLAIM_S) ends the wait
    # (the stale reap then breaks the claim and reads the page itself);
    # JOIN_CAP_S is the emergency brake. 0 = the fixed bound.
    FLLIPER_PDFLIP_L3FILL_JOIN_LIVENESS = EnvBool(True)
    FLLIPER_PDFLIP_L3FILL_JOIN_CAP_S = EnvFloat(60.0)
    # SELF-EVICT / SELF-JOIN (NF h16, P PP1, pdflip-10-86): a fill
    # never evicts the stems of the read it is filling, and a JOINED stem this
    # process itself holds is taken over and read at once. 0 = off.
    FLLIPER_PDFLIP_L3FILL_PROTECT_READ = EnvBool(True)
    FLLIPER_PDFLIP_L3FILL_SELF_JOIN_TAKEOVER = EnvBool(True)
    # OWN-HOST-WRITE (formhp-cacheback3-1111, hf6o: SELF-JOIN own=808 taken=808 + STALE-CLAIM-REAP reaped=553 + 14x CHAINMISS ORPHAN-UNPROVEN): a claim this
    # process holds with the role host-write is its OWN pending write (the copier acks it later) -- not a stalled foreign writer. Taking it from its key makes
    # the ack come back 3..6 (A2 LOST-ROWS) and, when the fill's fresh slot is not COMPLETE yet, the node's rows ORPHANED (the CHAINMISS mark). The three takeovers
    # (SELF-JOIN, STALE-CLAIM-REAP, HOST-WRITE-TAKEOVER) leave an own host-write claim alone WHILE a pool of this process still has the write in flight (``pool._pending``:
    # popped by the ack or by a failure / release -- an event, no clock, no age limit: review of P, A1). 0 = off (the old takeover).
    FLLIPER_PDFLIP_L3FILL_OWN_HOST_WRITE = EnvBool(True)
    # H54 PARK-JOIN 1015 (NF h16h, 16 of 16 JOIN-WAIT tears after a park /
    # wake): a JOINED stem whose holder is a HOST-WRITE claim that did not
    # complete inside the join wait, on a page L3 holds, is taken from its key
    # whatever its references and byte progress (arena_quarantine_host_write)
    # and read from L3 by this fill; a stem a peer stage took over first is
    # awaited, not dropped. JOIN_HELD_LOG: one 'L3-FILL JOIN-HELD' line per
    # wait that ends with claims left -- refs, merged/joined writers, open,
    # coverage and the quarantine verdict of each held slot. 0 = off.
    FLLIPER_PDFLIP_L3FILL_HOST_WRITE_TAKEOVER = EnvBool(True)
    FLLIPER_PDFLIP_L3FILL_JOIN_HELD_LOG = EnvBool(True)
    # STORE_REFUSE_FS (W57): a
    # real boot whose store directory lives on one of these filesystems
    # (/proc/mounts) is refused by name -- the container layer (overlay) or
    # the ZFS pool instead of the told store disk. A dry run only warns.
    # Empty = no filesystem is refused.
    FLLIPER_PDFLIP_STORE_REFUSE_FS = EnvTuple(("overlay", "zfs"))
    # STORE_MLOCK (30.09., NF y3z/y4a D load 99 s: 6-8 store files per rank
    # whose registration stalled 4-17 s behind the host's direct compaction,
    # which isolates the pinned 4K shmem store pages and fails to migrate
    # them): mlock every expert-store mapping (layers/moe/shared_pinned.py)
    # BEFORE its cudaHostRegister, so the pages sit on the unevictable LRU.
    # Only effective together with the HOST sysctl
    # vm.compact_unevictable_allowed=0; OFF until that is set and the metal
    # shows it. A failed mlock is refused by name (PdFlipStoreMlockRefused).
    FLLIPER_PDFLIP_STORE_MLOCK = EnvBool(False)
    # RANK_STATE_DIR (IPC Phase 1): the
    # directory each rank writes its versioned RankState record into
    # (pdflip/rank_state.py). Set by the pdflip launcher per group, next to the
    # group log; unset = no record is written (a boot outside the launcher).
    FLLIPER_PDFLIP_RANK_STATE_DIR = EnvStr(None)
    # VRAM_ACTUAL (VRAM-Vertrag M2, 29.09.): each rank writes its VRAM actual
    # per PID and category as the block ``vram`` of its RankState
    # (pdflip/vram_actual.py): at the boot posts (flight_recorder.mark), each
    # flip leg and each PDFLIP-VRAM-PEAK window end, the window max per state key
    # in memory and a write only on a change (never per decode round).
    # Display and records only; nothing decides on it. Off = RankState as before.
    FLLIPER_PDFLIP_VRAM_ACTUAL = EnvBool(False)
    # RANKSTATS (DASHBOARD-AUS-IPC, 29.09.): each rank writes its cumulative
    # counters (forward_ct, prefill/decode tokens, spec, queue, errors, last
    # post-wake census) as <G>.tp<t>pp<p>.rankstats next to its RankState, from
    # one timer thread every PERIOD_S (pdflip/rankstats.py); the forward path
    # writes nothing. Off = no thread, no file. Display only.
    # 30.09. (progress_watch, 27B false alarm: a 62k P prefill 80 s without a
    # front.served step): an INSTRUMENT, on by default; its `progress` block
    # (fwd_ct, tokens_done) moves per forward / prefill chunk. 1 s cadence.
    FLLIPER_PDFLIP_ENABLE_RANKSTATS = EnvBool(True)
    FLLIPER_PDFLIP_RANKSTATS_PERIOD_S = EnvFloat(1.0)
    # PDFLIP_STATE_DIR (IPC §2.2, 27B B1/H5): the boot's own state directory
    # state/<boot_id>/ (state.json + events.jsonl), mounted into the container
    # by the arm, the host writer creates it. The launcher writes its fields
    # through pdflip/state_file.py; unset = the launcher writes no state. The
    # unprefixed name is the cross-component contract with the host scripts.
    PDFLIP_STATE_DIR = EnvStr(None)
    # IDLE_VOTE_FRESHNESS (fnFL2 H77): PP0 reads a landed idle lap as
    # the PP group's /flush_cache verdict only while the state it witnessed
    # holds -- the lap of PP0's latest stamp, PP0 neither asleep nor busy
    # since that stamp, younger than IDLE_VOTE_TTL_S seconds, and PP0 idle
    # itself at the read; any other lap is dropped ("#1268 IDLE-ROUND stale
    # ... dropped") and a new one is wanted. fnFL2x166/x169: the sleep leg's
    # own flush left a lap that the NEXT quiesce's first poll read minutes
    # later (x169, PP1/PP2 at hicache_backup(5)).
    # False = any landed lap answers, the 2026-09-24 form.
    FLLIPER_PDFLIP_ENABLE_IDLE_VOTE_FRESHNESS = EnvBool(True)
    FLLIPER_PDFLIP_IDLE_VOTE_TTL_S = EnvFloat(2.0)
    # QUIESCE_FAST (fnFL2 H111, Tail Accounting): the front's quiesce polls
    # /flush_cache every QUIESCE_FAST_POLL_MS instead of 50 ms, and PP0 no
    # longer WANTS a new idle lap from a poll that finds its lap still on the
    # ring. Measured x177/x178/h91v1, all 15 P->D flips: the last
    # write-through lands +19..+189 ms after P-end, /flush_cache answers 200
    # 95..189 ms later -- two polls at 50 ms per lap, and in 8 of 15 flips a
    # poll during the lap wanted a second one, so the first lap came home
    # "#1268 IDLE-ROUND stale ... round id mismatch" and cost one more poll.
    # Without the guard a poll faster than a lap would drop EVERY lap (a new
    # one is stamped at the harvest pass), so ONE switch arms both halves;
    # the launcher hands its own environment to the front and to every rank
    # (build_env / fenv = dict(os.environ)), so export it in the arm.
    # False = the 50 ms poll and the unconditional want, byte-identical.
    # Default per profile (pdflip/form.py ModelProfile.front_quiesce_fast,
    # SCHALTER-HALBPORT 1002): nextflash on (every NF boot set it); off for
    # qwen27b and without a form.
    FLLIPER_PDFLIP_QUIESCE_FAST = EnvBool(_profile_default("FLLIPER_PDFLIP_QUIESCE_FAST", False))
    # LS6 (30.09.): the profile-default contract entries of the two other env
    # switches of the six (UNIFY S2: one environ entry per registry switch).
    # Their rank-side readers keep their own parse of an explicit value and
    # ask the same registry when unset/blank: front._env_switch_on_or_profile
    # (DC_OFF_PATH, ModelProfile.front_dc_off_path) and layers/dcp/comm.
    # lse_merge_mode (DCP_LSE_MERGE, ModelProfile.d_dcp_lse_merge).
    FLLIPER_PDFLIP_DC_OFF_PATH = EnvBool(_profile_default("FLLIPER_PDFLIP_DC_OFF_PATH", False))
    FLLIPER_DCP_LSE_MERGE = EnvStr(_profile_default("FLLIPER_DCP_LSE_MERGE", "ar"))
    FLLIPER_PDFLIP_QUIESCE_FAST_POLL_MS = EnvInt(10)
    # SCHALTER-HALBPORT 1002: the registry's entries for switches whose readers
    # keep their own parse of an explicit value and take the same profile
    # default when unset (pdflip/form.py STATED_SWITCHES; nextflash on, off for
    # qwen27b and without a form): the front's flipfast pair
    # (pdflip/front._env_switch_on_or_profile: CTL_KICK_ARRIVAL/_AFTER_FLIP, F2/F3;
    # DC_OFF_PATH, F1), the D->P latch for P-only requests (front
    # vision_flip_urgent, xsn438), the load-back's async index copies
    # (mem_cache/pool_host/arena_pool.load_index_async) and the census O(1)
    # FIFO eviction (mem_cache/producer_phase_census.census_o1_evict_armed, KR).
    FLLIPER_PDFLIP_CTL_KICK_ARRIVAL = EnvBool(_profile_default("FLLIPER_PDFLIP_CTL_KICK_ARRIVAL", False))
    FLLIPER_PDFLIP_CTL_KICK_AFTER_FLIP = EnvBool(
        _profile_default("FLLIPER_PDFLIP_CTL_KICK_AFTER_FLIP", False))
    FLLIPER_PDFLIP_VISION_FLIP_URGENT = EnvBool(
        _profile_default("FLLIPER_PDFLIP_VISION_FLIP_URGENT", False))
    FLLIPER_HICACHE_LOAD_ASYNC_INDEX = EnvBool(
        _profile_default("FLLIPER_HICACHE_LOAD_ASYNC_INDEX", False))
    FLLIPER_PDFLIP_CENSUS_O1_EVICT = EnvBool(_profile_default("FLLIPER_PDFLIP_CENSUS_O1_EVICT", False))
    # QUIESCE-PENDING (02.10., N5t epoch 11 ..._012d1a161a_1002_153611: PP2's last
    # PASS-TAIL 51.319, the idle lap home ~51.327, the next poll only at 51.335 --
    # the 10 ms interval after a 'GROUP VERDICT PENDING' answer): while PP0 says
    # the idle vote is ON THE RING the front re-polls after this many ms instead
    # of the poll interval (never longer than it). Safe only with PP0's no-re-want
    # guard (H111 / FLLIPER_PDFLIP_IDLE_VOTE_NO_REWANT): a poll during the lap never
    # stamps a second one. Marker 'PDFLIP-QUIESCE-PENDING'. 0 = the interval, as before.
    FLLIPER_PDFLIP_QUIESCE_PENDING_POLL_MS = EnvInt(1)
    # IDLE_VOTE_NO_REWANT (27B rc12z21 park boot dkr27bparkdraftbar1w109281421,
    # flip epoch=5): the H111 guard ALONE, without the fast
    # poll. 27B profiles never set QUIESCE_FAST, so every poll (50 ms) that
    # found PP0's lap on the ring wanted a new one; the harvest pass stamped
    # it, and every landed lap read "#1268 IDLE-ROUND stale ... round id
    # mismatch" -- 293 laps dropped, the lap (~300 ms, the followers flushing
    # on every forwarded poll) never faster than the poll, W3 at the quiesce
    # deadline. A poll that finds its lap still on the ring does not want
    # another; the landed lap answers the next poll. ON by default (it only
    # removes a want that can never be read fresh); False = the pre-fix want.
    FLLIPER_PDFLIP_IDLE_VOTE_NO_REWANT = EnvBool(True)
    # DEPOSIT_LANE_LOOKAHEAD (fnFL2 H111b, Legs): the sleeper's pair lanes
    # (cross-card, BAR1 or host) leave the per-tag lockstep -- each runs in
    # its own worker over the tag order, at most DEPOSIT_LANE_AHEAD tag(s)
    # beyond the tag the loop pauses; the on-card lane, the pause and the
    # credit stay on the loop thread in their old order (pdflip/deposit_lookahead.py).
    # Measured x177/x178/h91v1: lockstep idle 42-156 ms and pause+credit
    # 5-7 ms x 10 tags per flip sit on PP0's chain above the 1.25 s copy-engine
    # floor. False = the lockstep, byte for byte.
    # The rows of nextflash and of qwen27b state it ON (pdflip/form.py
    # STATED_SWITCHES); without a form the default stays off. Each leg asks the
    # switch file first (pdflip/change_switches.py): on and off in one start.
    FLLIPER_PDFLIP_DEPOSIT_LANE_LOOKAHEAD = EnvBool(_profile_default("FLLIPER_PDFLIP_DEPOSIT_LANE_LOOKAHEAD", False))
    FLLIPER_PDFLIP_DEPOSIT_LANE_AHEAD = EnvInt(1)
    # DEPOSIT_LANE_OWN_PIECES: ... counted in the tags this rank has pieces of on
    # such a lane. Another stage's tag in between is no work of its lanes; counted
    # along, it held them for 22-45 ms. The switch file first, as above.
    FLLIPER_PDFLIP_DEPOSIT_LANE_OWN_PIECES = EnvBool(True)
    # The K/V rows and GDN states of what group P has just read go to group D from card to card (pdflip/direct_handover.py), first on the lanes of the
    # weights; what cannot is read from the L2 arena as before. The front asks it once a change, the switch file first (pdflip/change_switches.py).
    # The 27B's row states it on (pdflip/form.py): its two groups are the ones it was built and checked with.
    FLLIPER_PDFLIP_DIRECT_HANDOVER = EnvBool(_profile_default("FLLIPER_PDFLIP_DIRECT_HANDOVER", False))
    # DIRECT_BESIDE: the weights go on beside what goes from card to card: a
    # lane's own pieces wait for that lane, the on-card piece for none, and
    # group D's first pages are mapped on a thread (pdflip/direct_legs.py).
    # Off = the weights begin on either side when all of that is over. Asked
    # once a leg, the switch file first, as the two below.
    FLLIPER_PDFLIP_DIRECT_BESIDE = EnvBool(True)
    # WAKE_STATES_WHOLE, WAKE_STACK_FIRST: what a waking group takes of a card
    # at the beginning of its leg where the card has the room beside the weights
    # (pdflip/wake_room.py): the states' tables in one piece, its stack
    # reservation. Off = in two pieces a layer, and at the leg's end.
    FLLIPER_PDFLIP_WAKE_STATES_WHOLE = EnvBool(True)
    FLLIPER_PDFLIP_WAKE_STACK_FIRST = EnvBool(True)
    # STATIC_STASH_KEPT: a model's large buffers (the rotary tables) are copied to
    # the host at a sleep only when the numbers made of them on the card are others than
    # at the last copy (pdflip/sleep_staging.py). The switch file first, as above.
    # Off = all of them, every time.
    FLLIPER_PDFLIP_STATIC_STASH_KEPT = EnvBool(True)
    # DIRECT_BACK: what lies on group D's cards of a conversation goes to group P's from card to card, in the change that wakes P (pdflip/direct_back.py). The 27B's row states it on; the
    # switch file first, as above. Off = P reads all of it from the arena. BACK_TOKENS: where nobody waits for P, how many tokens the conversations that go along may have together; the one that
    # was used last goes whatever its length.
    FLLIPER_PDFLIP_DIRECT_BACK = EnvBool(_profile_default("FLLIPER_PDFLIP_DIRECT_BACK", False))
    FLLIPER_PDFLIP_DIRECT_BACK_TOKENS = EnvInt(65536)
    # ONCARD_STAGE_KEPT: the pieces of the weights that stay on their card go
    # through one staging a leg, which the other process opens once
    # (pdflip/weight_exchange_bounce.py). The switch file first, as above.
    # Off = a staging and an open handle for each of them.
    FLLIPER_PDFLIP_ONCARD_STAGE_KEPT = EnvBool(True)
    # ONCARD_OFF_RAM: a piece that stays on its card and finds no room for its staging waits for it, first in the queue, for at most five seconds of the leg; only then does it go over the host's RAM,
    # with an ERROR that names the piece, what is missing and who is on the card (pdflip/weight_exchange_bounce.py). The switch file first, as above. Off = it goes over the host at once.
    FLLIPER_PDFLIP_ONCARD_OFF_RAM = EnvBool(True)
    # WAKE_ROOM_CHECK: a change to group D does not begin where somebody else has taken so much of a card that D would not have all its room there at the end; group P stays awake, and the change goes on
    # as soon as the room is back (pdflip/front_room.py). The switch file first, as above. Off = the change begins, and the server ends where D's pool cannot be mapped.
    FLLIPER_PDFLIP_WAKE_ROOM_CHECK = EnvBool(True)
    # WAKE_RESERVE_LINE: a piece of the weights is mapped as soon as the card has room for it above the reserve that is set for the card, never less than 400 MiB; what is booked there and not
    # taken yet stays out of it (pdflip/wake_room.py). The switch file first, as above. Off = it waits for 1 024 MiB more, the corridor's floor.
    FLLIPER_PDFLIP_WAKE_RESERVE_LINE = EnvBool(True)
    # TAG-STALL-SENTINEL (30.09., NF y3z ep52: PP0 still 5.4 s process-wide at
    # the first tag of P's sleep): per sleep tag, faulthandler's C watchdog
    # dumps every thread's stack into <evidence>/pdflip_tagstall_*.txt when the
    # tag outlives this many seconds (pdflip/tag_stall_sentinel.py). 0 = off.
    FLLIPER_PDFLIP_TAG_STALL_SENTINEL_S = EnvFloat(1.5)
    # PDFLIP-GC warn (30.09.): > 0 arms the gen-2 GC warning in the scheduler
    # (pdflip/gc_instrument.arm_after_boot) when --gc-warning-threshold-secs is
    # 0; the launcher sets 0.5 for group P by default (--env-p states another).
    FLLIPER_PDFLIP_GC_WARN_SECS = EnvFloat(0.0)
    # D-IDLE-MAMBA-1007: group D runs the idle Mamba pool ledger
    # (invariant_checker._check_mamba_pool, rank-local, 20-120 ms measured on
    # NF D) only on every K-th idle pass. 1 = every pass, as before; every
    # other group ignores it, so the flip path keeps its check per pass.
    FLLIPER_PDFLIP_IDLE_MAMBA_CHECK_EVERY = EnvInt(1)
    # the sleeping group(s) that take the lookahead (comma list, default the
    # P->D direction only: P sleeps, PP0's chain is the Flipzeit's legs).
    FLLIPER_PDFLIP_DEPOSIT_LANE_LOOKAHEAD_GROUPS = EnvStr("P")
    # DEPOSIT_LANE_LOOKAHEAD_D: group D as well, with SLEEP_PAUSE_OVERLAP
    # below then idle. The 27B's row states it on (pdflip/form.py), the model it
    # was measured for; the switch file first, as LOOKAHEAD itself, which it needs.
    FLLIPER_PDFLIP_DEPOSIT_LANE_LOOKAHEAD_D = EnvBool(_profile_default("FLLIPER_PDFLIP_DEPOSIT_LANE_LOOKAHEAD_D", False))
    # SLEEP_PAUSE_OVERLAP (30.09., NF y4h/y4i, pdflip/pause_overlap.py): the
    # sleeper's pause(t)+credit(t) run on a worker beside deposit(t+1); at
    # most one pause in flight, joined before every on-card-lane deposit and
    # at the leg end. Measured: D's leg binds the D->P flip (TP1 37/39, TP2
    # 23/31) and pause_ms is 26-28 ms per tag on the 3080 D ranks (5090: 6)
    # with sync_ms=0 -- 465-517 ms per leg. Inert while H111b runs the leg.
    # False = the per-tag chain, byte for byte. METAL (y4k 09301110, y4l
    # rc12z30y4l 11e5db4370, profile -clk-po-pm-b1): 0 deaths, D->P
    # flip_first_work median 1757 (y4k) / 1588 ms (y4l) against 2002 (y4i) --
    # on by default since (a proven switch is on); off via env.
    FLLIPER_PDFLIP_ENABLE_SLEEP_PAUSE_OVERLAP = EnvBool(True)
    # L3-CSUM (N2, 01.10., hicache_storage.l3_csum_on): a blob's (arena slot
    # >= 1 MiB, the mamba anchor) disk copy carries a CRC32 sidecar, the L3
    # fill verifies it; a mismatch is a named MISS. False = no sidecar, no check.
    FLLIPER_PDFLIP_L3_BLOB_CSUM = EnvBool(True)
    # MAMBA-SNAPSHOT-FENCE (N2, 01.10., hybrid_cache_controller.start_writing):
    # a write op carrying a recurrent-state (mamba) transfer makes the compute
    # stream wait for the op's finish event, so no later forward can mutate the
    # state rows before the async D2H snapshot has read them. KV rows are
    # append-only and are not fenced. False = the old unordered tail.
    FLLIPER_PDFLIP_MAMBA_SNAPSHOT_FENCE = EnvBool(True)
    # the sleeping group(s) that take it (comma list; default the D->P leg).
    FLLIPER_PDFLIP_SLEEP_PAUSE_OVERLAP_GROUPS = EnvStr("D")
    # FLIPCYCLE H5 (02.10., pdflip/front._p_drain_pool cap_exempt): past the P
    # phase cap (H91 part C rule 1) a queued SHORT still rides P's batch; off =
    # the cap strands it and D prefills it after the P->D flip (y6z ep 2,
    # pdflip-1-7: 2.03 s with every seat stalled). Design law E2: on.
    FLLIPER_PDFLIP_ENABLE_P_PHASE_SHORT_RIDES = EnvBool(True)
    # FLIPCYCLE H5b (02.10., pdflip/front._d_direct_yields): a SHORT arrival does
    # not start a D-direct prefill while a P-bound request is queued (the D->P
    # flip is foreseeable; its park would wait the whole 1.2-3.8 s D pass). It
    # rides P's batch. Off = the D pass runs and the park waits behind it.
    FLLIPER_PDFLIP_ENABLE_D_DIRECT_YIELD = EnvBool(True)
    # FETCH-COST-YIELD (1369 draft, pdflip/front._d_direct_yield_fetch_cost): with NO
    # foreseeable flip, yield a SHORT whose own D prefill is fetch-dominated --
    # spill layers x per-fetch ms (1362: 48 fetches at 25..138 new tokens, 96 at
    # 191..3072; per-fetch median 12.7-17.2 ms) beyond the budget below. Off =
    # the H5b behaviour alone (flip foreseeability only).
    FLLIPER_PDFLIP_ENABLE_D_DIRECT_YIELD_FETCH = EnvBool(False)
    # Budget in ms for the line above. Default 600 sits AT the measured floor of
    # the class (48 x 13.2 ms = 634 ms, 1362(3)); raising it past 1248 exposes
    # only the two-wave SHORTs (>= ~190 uncached tokens).
    FLLIPER_PDFLIP_D_DIRECT_YIELD_FETCH_MS = EnvInt(600)
    # FLIPCYCLE H2 (02.10., expert_offload.DeferredRowsFill.tick): P's first
    # extend after the wake waits only for EACH layer's own deferred extra rows
    # (land_deferred_rows before that layer's MoE), not for all of them before
    # the forward starts. Off = the whole forward waits (y6z: 0.3-1.0 s on PP0).
    FLLIPER_PDFLIP_ENABLE_REARM_DEFER_PER_LAYER = EnvBool(True)
    # FLIPCYCLE H4 (02.10., pdflip/lane_priority.py): on a depositor with two or
    # more cross lanes into receivers of different PCIe bandwidth, the lane into
    # the widest receiver goes first on the card's one D2H engine, so the lane
    # into the narrow (x4) receiver -- the leg's critical path -- is not
    # time-multiplexed down to 4.3 GB/s (y6z P-PP0 p0 lane_ms 1198 for 5.22 GB).
    # Off = the engine's own time-multiplexing.
    FLLIPER_PDFLIP_ENABLE_LANE_FAST_FIRST = EnvBool(True)
    # FLIPCYCLE H1 (02.10., pdflip/front.drain): a flip whose ledger is already
    # empty (D->P after the park) skips the drain's blocking progress read.
    FLLIPER_PDFLIP_ENABLE_DRAIN_EMPTY_SKIP = EnvBool(True)
    # FLIPCYCLE marker (02.10.): the legs' physics floor printed beside the
    # measured stage (x4 link: ~6.6 GB each way / 6.6 GB/s; H111c says 1250).
    FLLIPER_PDFLIP_FLIPCYCLE_LEGS_FLOOR_MS = EnvInt(1000)
    # FLIPCYCLE H6 (02.10., pdflip/front.flip): the waker's kv_cache resume rides
    # its weights leg (late site, after the legs, with the z30y7 bounded fit wait)
    # instead of a second RPC the waker's scheduler picks up only after its
    # post-wake pass (y6z P->D wake-kv p50 158 ms on the front against 41 ms of
    # D-side work). Off = the separate kv RPC issued when the weights leg returns.
    FLLIPER_PDFLIP_ENABLE_WAKE_KV_FUSED = EnvBool(True)
    # PAUSE-MAPS (30.09., tms_csrc patch 5, pdflip/pause_overlap.arm_pause_maps):
    # the saver's pause releases a span-mapped (H95c) allocation with ONE
    # cuMemUnmap per contiguous run of extents instead of one per extent.
    # Measured y4i (PDFLIP-PAUSE-SUB): 3080 D tag = 10 allocations, 31-64
    # cuMemUnmap calls, 21-25 ms; the same tag before the first D phase (no
    # extents, 10 calls) 10.6 ms. False = the per-extent walk, call for call.
    # The driver may refuse a multi-mapping range: that run then falls back to
    # the per-extent walk and the line counts it. METAL (y4l): unmaps = allocs
    # 8172/8172, fallbacks 0, unmap time per tag line 14.9 ms against 17.9 in
    # y4k, calls per line 44.9 -> 13.4 -- on by default; off via env.
    FLLIPER_PDFLIP_ENABLE_PAUSE_COALESCE_UNMAP = EnvBool(True)
    # B1 (30.09., NF y4i, managers/pdflip_flush_nonblock.py): the HiCache
    # publish leaves the D->P flip's quiesce. Measured: the first quiesce
    # /flush_cache refused in 11/12 flips (hicache_backup), FLUSH-PUBLISH
    # waited 32-166 ms, begin -> quiesce done median 98 ms; D was idle
    # 137-333 ms before each flip. (1) D-IDLE-PUBLISH: the bubble publisher's
    # sweep from Scheduler.on_idle (nothing running/waiting, not dormant).
    # METAL (y4l): PDFLIP-D-IDLE-PUBLISH 117x, D quiesce median 10 ms (max 23)
    # against 98 ms; no "Cache not flushed", no STORE READ INCOMPLETE, no
    # W120 -- on by default; off via env.
    FLLIPER_PDFLIP_ENABLE_D_IDLE_PUBLISH = EnvBool(True)
    # nodes per idle pass (the sweep's max_issue). 1: a request that lands
    # during a pass waits at most one node's issue (y4i: ~23-48 ms per node
    # incl. arena claim + mamba write); the idle loop takes the next node
    # on its next iteration.
    FLLIPER_PDFLIP_D_IDLE_PUBLISH_MAX_ISSUE = EnvInt(1)
    # formhp-idlepump-1201 (456): an idle pass the arena refused for ROOM is asked again at the next event of that room (an L3 copy
    # published, a hand-over free, a write-through ack) instead of at the next forward -- Z1E84 01.12.: 191 of 196 nodes of a 524k session
    # stayed device-only although the write-behind stood idle 4 s later; sent again after a displacement it computed 523 264 tokens anew.
    # Single user (the detached Form B host) only. Default on; 0 = as before.
    FLLIPER_PDFLIP_D_IDLE_PUBLISH_PUMP = EnvBool(True)
    # (2) FLUSH-QUIESCE-NONBLOCK: the quiesce answers "quiesced" when the only
    # blockers on every rank are the group's own write-throughs / store
    # writes; the sleep leg's group drain + flush reset before the pause.
    # On by default with (1) (y4l: never needed to act, the idle publish left
    # nothing in flight at the quiesce); off via env.
    FLLIPER_PDFLIP_ENABLE_FLUSH_QUIESCE_NONBLOCK = EnvBool(True)
    # the groups both parts apply to (comma list; default the D->P sleeper)
    FLLIPER_PDFLIP_FLUSH_NONBLOCK_GROUPS = EnvStr("D")
    # PUBLISH-SWEEP-BG (04.10., INT8 boot 4cf740ad50, D->P flip layer 2.1 s ->
    # 3.4-5.6 s): after a long D wake phase 110-121 finished-request nodes sat
    # un-backed (D-IDLE-PUBLISH only runs when D is idle, one node per pass) and
    # the flip's flush paid 1.9-2.8 s of write_backup issue for them. True = the
    # same publish_unbacked_sweep also runs BETWEEN D decode rounds, every
    # _EVERY-th forward, at most _MAX_ISSUE node(s), only nodes no running
    # request references (device lock 0) whose parent is already backed, so the
    # flip finds the backlog small. False = the flush alone, as in 4cf740ad50.
    FLLIPER_PDFLIP_PUBLISH_SWEEP_BG = EnvBool(True)
    # EVERY 64 (review 1270 #5: a BG issue is synchronous in the TP lockstep, p90 54 ms,
    # 4.6 % of the issues > 100 ms): about one node per 2-4 s of D decode.
    FLLIPER_PDFLIP_PUBLISH_SWEEP_BG_EVERY = EnvInt(64)
    # BG only publishes nodes with len(key) <= this many tokens (replicated, so every rank
    # decides alike); a longer node (a P hand-over chain) is left to the flip's flush as
    # before. 0 = no size limit.
    FLLIPER_PDFLIP_PUBLISH_SWEEP_BG_MAX_TOKENS = EnvInt(8192)
    FLLIPER_PDFLIP_PUBLISH_SWEEP_BG_MAX_ISSUE = EnvInt(1)
    # 1403 (NF nf9 1004_105315): memoize the flush publish sweep's no-progress
    # round across quiesce polls -- while the in-flight write-through/store count
    # stands where that round left it, a repeat round cannot issue (kvs2 W3), so
    # the poll skips its ~1.2 s sweep (P.log 144297 sweep_ms=1221.1 per poll).
    # 17.10. (K22, S9): default ON per rule 'new features on' -- behind a full arena PP1/PP2 paid the
    # ~0.75 s no-progress sweep on every quiesce poll (P.log 1017_181001 sweep_ms=747.7); off via env.
    FLLIPER_PDFLIP_FLUSH_SWEEP_MEMO = EnvBool(True)
    # PR-ARENA (NF int22, P PP1, boot 1008_171755 @ 6b3bd1a6df): the
    # PP room vote's walk (pdflip/pp_room_vote.estimate_payable) priced a peel's
    # write_back backup at the KV host pool's available_size() -- on an arena
    # pool (slots - claimed) * P, complete slots counted free -- while every
    # claim was refused (no free slot): PP1's fact paid 195968 tokens the peel
    # could not (on_frontier=8192 behind_device_child=187776), PP0 launched
    # 16321 rows, PP1 'Prefill out of memory'. On: an arena-bound pool's backup
    # room is its FREE slots (slots - complete - claimed) times the slot's
    # tokens. Off = the available_size() reading, byte for byte.
    FLLIPER_PDFLIP_ENABLE_PP_ROOM_ARENA_FREE_ROOM = EnvBool(True)
    # SWEEP-FULL-ARENA (NF boot 1007_2142, P->D flip epoch 2: drain+quiesce
    # 41730 ms, sleep-kv 8883 ms, cards idle): once a publish sweep's backup
    # was refused for KV arena room (arena_claim), every later node
    # whose claim the arena provably cannot serve (ArenaMHAHostPool.
    # claim_would_refuse: free + reapable + unreferenced-complete room smaller
    # than its absent pages, W3 spill asked first) is counted refused without
    # the claim -- each such claim walked the hand-off keep list for nothing
    # (~70 ms, 58 per sweep = 4.1 s per PP loop pass and per quiesce poll).
    # Same nodes backed, same refusals; groups without the Form A shadow
    # (R12) only, never while a D park records its refusals (HY). Off = every
    # refused claim is made as before.
    FLLIPER_PDFLIP_ENABLE_SWEEP_FULL_ARENA_SKIP = EnvBool(True)
    # P0-SCHEDFREE (03.11., boot A: a futile publish loop in the scheduler thread, 830-970 ms per
    # sweep, effective decode round 31 -> 211 ms). Both switches default ON ("0" = the form before).
    # ROOM_SECURED_ONLY: ArenaMHAHostPool.claim_would_refuse counts as room only COMPLETE pages that nobody
    # references AND that have their L3 copy (the claim's own rule since S109d: every uncopied page is on the keep
    # list of every stage). Before it counted every unreferenced COMPLETE page, over-estimated the room, answered
    # "no refuse", and SWEEP-FULL-ARENA / MEMO-LITE never engaged while every real claim was refused.
    FLLIPER_PDFLIP_ROOM_SECURED_ONLY = EnvBool(True)
    # R12_SOLO_NO_LEDGER: on the detached Form B solo host (formhp_detach.host_is_detached(): a world of one, no
    # request broadcast ever again) nobody drains the R12 Form A host-shadow ledger -- request_receiver attaches it
    # only under wire_active (tp_size > 1). The shadow's role() still answers "host" there, so every refusal
    # (#1421, 350-440k per minute in boot A) walked to the root twice and appended an event nobody read (7.4 M
    # entries, ~60 % of the scheduler thread in 9 of 15 py-spy dumps). On: the host-shadow writes of that host are
    # skipped (record_state, the ledger appends), the skipped-refusal chain notes one node per node. A Form A
    # group (not detached) is unchanged. Off = the writes as before (the ledger is then bounded).
    FLLIPER_PDFLIP_R12_SOLO_NO_LEDGER = EnvBool(True)
    # P0B-F3 (03.11., boot A: the L3 write-behind wrote no KV page for 17 min -- pages == anchor_pages, on_disk 0 --
    # while the KV arena was full of uncopied pages and every claim of the scheduler thread was refused for want of a
    # copy): L3WB_URGENT_FIRST: the pass visits the arenas that hold slots a claim asked for (l3_secured.request ->
    # take_urgent) BEFORE an anchor arena without such a request, and an anchor arena and an arena with requested slots
    # spend a slice budget of their own: an anchor arena with a new 115 MB anchor per pass (one slice = 4+ anchors =
    # 600 ms) can no longer end the pass before the KV arena is reached (the budget was global, ``stop_all``), nor can
    # the KV arena's slice cost the anchors theirs. Anchors still go before ordinary KV pages (540); the other arenas
    # keep the pass's one budget (L3WB-SLICE). Off = anchors first, one global budget.
    FLLIPER_PDFLIP_L3WB_URGENT_FIRST = EnvBool(True)
    # W3-HOST-LEAF (NF int22, P, boot 1008_171755): the W3
    # spill found candidates=0 on all three stages -- it releases only host
    # copies of device-resident nodes; the full KV arena freed nothing for a
    # claim (ARENA-DROP freed=0). On (local-PP floor only, as UD-H): the 27B
    # line's Q-697c host-only spill, ported (pdflip/host_only_spill.py): host-only
    # H-leaves get their L3 copy for every page first (secure_rows_to_l3),
    # then leave the tree; aux host-only (anchor) / in-flight leaves stay. Needs
    # the spill's arena pool (on hybrid boots
    # FLLIPER_PDFLIP_ENABLE_W3_SPILL_ANCHOR_POOL). Default on;
    # 0 = the old spill.
    FLLIPER_PDFLIP_ENABLE_W3_SPILL_HOST_LEAVES = EnvBool(True)
    # formhp-l2passage-1129 (L2 is a passage to L3, a small L2 must never cost content): a turn end / chunk publish whose
    # stage-(i) room did not pay hands the L3-secured L2 copies of device-resident nodes back (UnifiedRadixCache._s108_l2_passage:
    # the W3 spill's device round in its write-free batch form) and claims again. Default on; 0 = stage (i) only (defer by name).
    FLLIPER_PDFLIP_TURNEND_L2_PASSAGE = EnvBool(True)
    # formhp-capwaitcomplete-1129 (367): the per-path anchor cap does not release an anchor whose host copy is written but
    # not completed yet (QSA-PAIR: the slots complete behind the index write) -- released there the arena slot was discarded
    # (ARENA-FREE reason=mamba_free_pending) and a later request recomputed the whole prefix (Z1E13: 125952 tokens).
    # Default on; 0 = the release as before.
    FLLIPER_PDFLIP_CAP_WAIT_COMPLETE = EnvBool(True)
    # formhp-capunwanted-1201 (455): a taken anchor whose state no path will ever copy (thin: the L3 path cap would take the file within a
    # minute, every claim sends the node down KV only; park_dropped) is released at once instead of waiting for that copy -- Z1E83 01.12.:
    # 46 such states held 5 GiB of pinned host RAM, the anchor zone grew 4 -> 9 groups. Default on; 0 = wait as before.
    FLLIPER_PDFLIP_CAP_RELEASE_UNWANTED = EnvBool(True)
    # W3-ANCHOR-POOL (NF int20 1008_135412, P PP0 13:58-14:01): the W3-ARENA
    # spill (UnifiedRadixCache._w3_arena_spill) stopped at its first gate on
    # every hybrid boot -- the KV host pool is a HostPoolGroup whose
    # __getattr__ forwards the claim calls but not secure_rows_to_l3, so
    # hasattr() said False and it returned 0 before its log line ('W3-ARENA'
    # 0x in 15 NF P logs; PUBLISH-SWEEP issued=0 refused=5130, every L3->L2
    # fill ended at the full arena: ARENA-GET MISS, prefetch completed=0 of
    # hit_pages=1318). On: the spill uses the group's anchor (arena) host
    # pool, the one alloc_write already forwards to -- the 27B dual line's
    # Q-697c (a), without its dual gate. Off = the old silent stop, byte for
    # byte.
    FLLIPER_PDFLIP_ENABLE_W3_SPILL_ANCHOR_POOL = EnvBool(False)
    # W3-GROUP-ORDER (NF arena fix 14.10., desk/nf-arenafix-1014): the W3 spill
    # ordered its candidates by node id and assumed the PP ranks' trees were
    # replicas -- they are not (P.log:15554 PP0 31 candidates x 64 pages, PP1 9
    # x 208-256), so every PP0 spill ended ARENA-DROP freed=0: a slot is free
    # only when every rank's reference is gone, and each rank let go of other
    # slots. On: the order is read from the shared arena -- fewest reader
    # references first (the pages a peer already let go), then the slot id (the
    # canonical page identity, equal on every rank), then the node id. No
    # collective, no reserve. Off = the node-id order, byte for byte.
    FLLIPER_PDFLIP_W3_SPILL_GROUP_ORDER = EnvBool(True)
    # ARENAFULL-1015 (NF h16n deaths, PP1): L3-DROP -- a write_back device leaf whose KV
    # is in L3 (l3_present: its arena copy spilled) leaves the device on the local-PP floor without a new
    # arena claim (UD drop, host-only children via UD-H). Off = the old claim-first path.
    FLLIPER_PDFLIP_L3_DROP = EnvBool(True)
    # L3-DROP: how long a host-only child held by its OWN store write may have its acks drained on this
    # rank before the drop is refused by name (ms; 0 = drain once, no wait).
    FLLIPER_PDFLIP_L3_DROP_ACK_WAIT_MS = EnvInt(2000)
    # H16P-NACHBESSERUNG E1 (review of ARENAFULL-1015, B3): L3-DROP only where the arena would refuse the
    # node's backup claim anyway (backup_room_tokens < tokens, no claim attempt). With room the node is demoted
    # to L2 as before (L2 hits stay, the peel agrees with the payable walk). Off = L3-DROP whenever l3_present.
    FLLIPER_PDFLIP_L3_DROP_ONLY_UNDER_PRESSURE = EnvBool(True)
    # H16P-NACHBESSERUNG A2 (review B2): l3_present is set only for a COMPLETE store write. _drain_backup sets it
    # only when operation.completed_tokens covers every page (a partial / stale-refused / skipped write does
    # not), and a W3 / host-only spill that sees unpaired pages (KV page without its QSA index, not written)
    # treats them like lost (no release, no l3_present). Off = every ack sets it, unpaired is ignored.
    FLLIPER_PDFLIP_L3_PRESENT_STRICT = EnvBool(True)
    # ARENAFULL-1015 W3-KEEP-PAYABLE: on the local-PP floor the W3 spill never releases the host copy of a
    # device node whose drop it would make impossible right now (a host-only descendant that UD-H could not
    # clear). Off = every written device node is a candidate, as before.
    FLLIPER_PDFLIP_W3_SPILL_KEEP_PAYABLE = EnvBool(True)
    # ARENAFULL-1015 ACK-ROOM-PAYABLE: a follower's told ack measures its load-back room as free rows plus
    # what ONE peel can pay (pp_room_vote walk), not the tree's reported evictable size (reported
    # 255040, paid 48192). Off = available + evictable_size, as before.
    FLLIPER_PDFLIP_ACK_ROOM_PAYABLE = EnvBool(True)
    # SETTLE-UNIFORM-1014 (NF h18 fe799c4d6e, D gloo 'op.preamble.length <= op.nbytes. 8 vs 4'):
    # the settle skipped the progress check (a collective) of a member whose rank-local writer
    # action was wait/decide. On: every rank checks every non-capwait member; the action only shapes the
    # vote. Off: the old skip.
    FLLIPER_PDFLIP_SETTLE_UNIFORM_CHECK = EnvBool(True)
    # PREFETCH-RID-NET-1014: the termination collective of a store read carries the rid's fingerprint
    # (two slots under the same MAX: h and -h). Ranks that reached it for DIFFERENT rids see max != min
    # alike, and the group STOPS by name on every rank (RuntimeError 'PREFETCH-RID-MISMATCH ... rids=...';
    # the rule raenge-nie-uneins-crash-stop, 29.08.: a detected rank disagreement is a stop, never a
    # 'not done' and on) -- instead of a reap that mixes two rids' numbers and a later gloo abort with no
    # name. Off: the 3-slot form.
    FLLIPER_PDFLIP_PREFETCH_RID_NET = EnvBool(True)
    # PPAUSE-FRAME-FIRST (27B rc35i4ar 23.10., boot ..._1023_144422 PP1 'CHAIN-RECV blocked 20660 ms'):
    # a follower with nothing to run took the INDEFINITE chain park even when the frame of a forward PP0 had
    # already launched was about to arrive (PP0 sends the proxy after its commit; the gate looked before).
    # PP0's next chain came only after its S82 park on a 20.8 s store read -- pdflip-1-3's PP1 half lost 20.5 s.
    # Seconds the idle follower polls the counters for 'chain posted' OR 'frame posted' (chain always first,
    # RULES R11: the follower executes PP0's row, it decides nothing) before it falls back to the blocking park.
    # 0 = the old immediate blocking park.
    FLLIPER_PP_FOLLOWER_FRAME_WAIT_S = EnvFloat(30.0)
    # PPAUSE-LOAD-FENCE (27B rc35i4ar 23.10., PP1 'PDFLIP-START-LOADING ... kv_issue_ms=2190' on a first chunk while
    # the same slot range loads in 12 ms on PP0): the instrument of the arena load's host block. 'kv.guard' (host ms of
    # the guard's device-index min/max sync), 'kv.l0' (host ms of layer 0) in START-LOADING components_ms, and
    # 'PDFLIP-LOAD-FENCE fence_wait_ms' (device ms the load stream waited at the forward/spill fence, CUDA events,
    # harvested by query() -- never a synchronize). Off: no events, no timing.
    FLLIPER_PDFLIP_LOAD_FENCE_PROBE = EnvBool(True)
    # WAKE-READ-SEAT-GATE (NF arena fix 14.10.): the gate held hold reads
    # up to the whole KV arena (6466 of 6485 pages pinned, 231 CAPACITY-WAIT in
    # one boot) -- D's own retain/park backup and its L3 fills found no slot.
    # On: beside the page gate a hold read is issued only for as many requests
    # as D has free seats for (seats = --max-running-requests, minus running
    # requests, minus the requests whose read already holds the arena and have
    # no seat yet), in hold/arrival order; the rest wait named in the
    # settle and read when a seat frees. No reserve. Off = the page gate alone.
    FLLIPER_PDFLIP_WAKE_READ_SEAT_GATE = EnvBool(True)
    # MAMBA-LAST-RESORT (NF int22, D TP0 boot 1008_171755): the D
    # mamba anchor arena (32 slots, 6 staging) held only END and deepest
    # anchors, so the flush / park-first spill found victim=none (`
    # ARENA-DROP ... slot_bytes=58834944 freed=0` x59, `PDFLIP-ANCHOR-LOST
    # at=flush n=15` incl. the END anchor 112896 of the parked pdflip-24-128).
    # On: with no victim by the old rules, the shallowest settled END/deepest
    # anchor OFF the claimer's park chain is secured to L3 first
    # (arena_secure_to_disk) and then released -- never one whose copy could
    # not be secured. Default on; 0 = the old answer,
    # byte for byte.
    FLLIPER_PDFLIP_MAMBA_SPILL_LAST_RESORT = EnvBool(True)
    # NEED0 (c, 30.09., NF y4k pdflip-0-4): the front's state.json field
    # front.d_park_stuck lists the rids parked in at least this many
    # consecutive D phases with no output in between (pdflip/park_stuck.py).
    FLLIPER_PDFLIP_PARK_STUCK_PHASES = EnvInt(3)
    # PRIORITY LANES 1008 (pdflip/lanes.py): a
    # request carries an integer `priority` (no number = lane 0, higher = higher lane, equal =
    # same lane); between lanes the rule is strict displacement. 1 = the front reads the field,
    # keeps lane_floor / lane_epoch / per-lane counters (state.json front.lane_floor,
    # front.lane_epoch, front.lanes) and the Anthropic adapter forwards `priority`.
    # DEFAULT ON since int24f5 (lanes;
    # NF line only -- this environ.py is the NF tree's). With every request in lane 0
    # (no `priority`, or 0) nothing displaces anything: no LANE-* action, no RPC to the groups,
    # no park, routing as without lanes (test_pdflip_lanes_default_on_1013). The only visible
    # differences with lane 0 only: state.json front.lane_floor / lane_epoch / lanes, a `lane`
    # key in request-book rows, a 48-byte progress beacon. =0 is the old path: the front does
    # not read `priority`, no lane field in state.json, the request book or a log line. Read by
    # the front and by both groups (the env is inherited; the code default reaches the ranks
    # without a profile line).
    FLLIPER_PDFLIP_LANES = EnvBool(True)
    # PRIO-AS-AGE 1014 (pdflip/prio_age.py): `priority` acts as AGE --
    # every age order/comparison (D seats, SEAT-AGE displacement, the KV rule "oldest first", decode
    # admission, the P queue and batch order, wake reads, D refill) uses the pair (priority desc,
    # arrival asc); every wait CLOCK keeps the real arrival. With it on, the lane FLOOR of 1008
    # (LANE-PREEMPT, LANE-RAISE/RESUME, LANE-WAITER-HOLD, the lane hold of P legs, D's lane park) is
    # never entered; a P-bound request with priority > 0 ends a DECODE-COLLECT window at once.
    # DEFAULT ON; acts only with FLLIPER_PDFLIP_LANES=1. =0 is the lane floor of 1008 unchanged.
    FLLIPER_PDFLIP_PRIO_AS_AGE = EnvBool(True)
    # PRIORITY LANES 1008: seconds between the keepalive comment lines (`: lane-hold floor=N`)
    # the front writes into a held SSE stream. Used only with FLLIPER_PDFLIP_LANES=1 (the sender
    # is part L4 of the plan; part L1 only declares the value).
    FLLIPER_PDFLIP_LANE_KEEPALIVE_S = EnvInt(15)
    # PRIORITY LANES 1008: the P-side prefill chunk size in tokens while a higher lane waits;
    # 0 = the normal chunk. Used only with FLLIPER_PDFLIP_LANES=1 (part L3 of the plan reads it;
    # part L1 only declares the value).
    FLLIPER_PDFLIP_LANE_PREEMPT_CHUNK_TOKENS = EnvInt(0)
    # TSDB (docs/TSDB-DELTA-27B-1001.md 1c): the front's
    # optional Influx-line push of one `weg2_req` point per finished request
    # to VictoriaMetrics (e.g. http://192.0.2.88:8428/write), bundled ~2 s in
    # the front's IPC writer thread. Unset = no push (default). The model tag
    # of every point (e.g. NF / 27B).
    FLLIPER_PDFLIP_METRICS_PUSH_URL = EnvStr(None)
    FLLIPER_PDFLIP_METRICS_MODEL = EnvStr(None)
    # RW-FINISH (30.09., NF y4k): the resume warm runs to the end instead
    # of being cancelled at the first decode (14/14 wakes: warm_layers=8
    # skipped_cancel=40; window-1 decode wall 38.4 ms vs 27-28.5 steady). The
    # rest goes on a side stream in layer order, each layer committed before a
    # forward once its event completed -- no host wait in the decode path.
    # Off until its own metal proof (layers/moe/expert_offload.ResumeWarm).
    FLLIPER_PDFLIP_RESUME_WARM_FINISH = EnvBool(False)
    # RW-AT-ARM (30.09., NF y4k/y4l P->D): the resume warm is planned,
    # reserved and copied on the side stream AT THE ARM (the weight legs are
    # over) instead of 8 layers per idle settle pass -- the settle ends first
    # (y4l 12/12 wakes: warm_layers=8, skipped_cancel=40). The copies land
    # during the kv leg and the first pass; deferred_rows_tick commits each
    # layer before a forward once its event completed (no host wait). Measured
    # target: the first decode round after every P->D wake, pool.fetch 104 ms
    # (y4l median, n=12; y4k 108, n=14) against the steady round. Rows per
    # layer: _ROWS (no new VRAM: free LRU rows only, below the seat block).
    # Off until metal.
    FLLIPER_PDFLIP_RESUME_WARM_AT_ARM = EnvBool(False)
    FLLIPER_PDFLIP_RESUME_WARM_AT_ARM_ROWS = EnvInt(16)
    # PFO (Hebel A, 30.09., layers/moe/expert_offload.PrefillFetchOverlap):
    # the expert-major multi-wave prefill copies wave k+1 on the rank's
    # prefetch stream while wave k computes; the scratch is split in two
    # halves (wave count ~doubles), events only, no host sync, no new VRAM.
    # Measured today: PP0 16k fetch 1.13-1.48 s fully serial (moe_fetch
    # segment == copy events). Byte-identical under the table partials; the
    # single-wave (decode) path is untouched. Off until metal.
    FLLIPER_PDFLIP_ENABLE_PREFILL_FETCH_OVERLAP = EnvBool(False)
    # P-PREWARM (30.09., NF y4k/y4l first P forward vs warm median): at boot,
    # beside H101/H103/P-COLD, (a) the PLE admission armed -- vocab range,
    # hash constants on the host, pread workers up (models/qwen4_exp_ple_admit
    # run_boot_prewarm; ple 334 vs 39 ms, 'admit ... skipped: no prefill
    # gather in this process yet') -- and (c) the MoE router's first call
    # (layers/moe/router_prewarm; gate +80-105 ms per stage). No forward, no
    # new RAM or VRAM. Off until metal.
    FLLIPER_PDFLIP_ENABLE_TARGETED_PREWARM = EnvBool(False)
    # P-HC-DYNROWS (30.09., NF y4k/y4l PP2 other_ms 1266 first / 329 second
    # forward): the GatedResidual torch.compile fallbacks (layers/
    # hyperconnection.py) mark the row count dynamic, so the first call
    # compiles once and a new prefill length never recompiles. Bytes equal to
    # the static compile. Off until metal.
    FLLIPER_ENABLE_HC_COMPILE_DYNAMIC_ROWS = EnvBool(False)
    # REARM_PREFETCH (H31, fnFL2x141): the Platztausch rows the exchange does
    # not carry (pad + D-extra rows, loaded from the host store) are issued on
    # a side stream right behind the resume of their layer's chunk tag, i.e.
    # DURING the legs; the expert-rearm after the legs only joins the stream
    # (PDFLIP-RESUME expert-rearm ... prefetched=N rows wait_ms=... overlap=...).
    # Same bytes from the same pinned store into the same buffers: no new host
    # RAM, no VRAM reserve. 0 = the serial rearm of the 2026-09-24 form.
    # DEFAULT OFF since x147 (H31b): the worker cards' input link is the pacer
    # of the legs (TP1 x4), the copies made them 286 ms longer and left the
    # arena's KV read short at the drain (+0.9 s to the first token).
    FLLIPER_PDFLIP_REARM_PREFETCH = EnvBool(False)
    # REARM_DEFER (H31b): on the waking DECODE group the extra rows of every
    # POOL layer are not loaded before the first token at all. The rearm puts
    # those experts into the tables as cold (a decode miss fetches them from
    # the same store slot), the first decode forward starts the load on a side
    # stream, later forwards promote the finished layers to the full layout;
    # an eager forward (extend) lands its layer first (PDFLIP-REARM-DEFER
    # fill-start / landed, expert-rearm ... deferred=N). 0 = serial as before.
    FLLIPER_PDFLIP_REARM_DEFER = EnvBool(True)
    # REARM_DEFER_HOST_GROUPS (D->P wake): waking groups whose MoE layers
    # plan on the HOST (P's prefill) take the same deferral in its early form:
    # the rearm does not wait for the extra rows, they load on a side stream
    # right behind it and the rank's NEXT forward (any mode) waits their events.
    # Measured x178/z30w-park/z30x2 (63/63 D->P wakes): PP1 ends the wake RPC
    # last with a serial rearm of ~7000 store rows (894-1068 ms, reload=895),
    # PP0 waits 474-538 ms in the fence; PP1's first forward comes after PP0's
    # first chunk. Comma list; empty = the serial rearm on P, byte for byte.
    FLLIPER_PDFLIP_REARM_DEFER_HOST_GROUPS = EnvStr("")
    # VRAM_PEAK (H55): one PDFLIP-VRAM-PEAK line per P chunk, per D round window
    # (VRAM_PEAK_ROUNDS decode/verify forwards or 5 s) and per flip leg: the
    # allocator peak of that window (memory_stats + reset_peak_memory_stats,
    # no device sync) and the card's free bytes at both ends, with ms wall
    # stamps for the NVML probe pdflip/tools/vram_hires.py. The since-pools peak
    # of [vram-peak]/PDFLIP-GRAPH-POOL is kept through a folded shadow. 0 = no
    # line and no re-base, the 2026-09-24 form.
    FLLIPER_PDFLIP_VRAM_PEAK = EnvBool(True)
    FLLIPER_PDFLIP_VRAM_PEAK_ROUNDS = EnvInt(64)
    # EXTEND_TRIM_MIB (rc12e): per-rank threshold "a,b,c" in MiB = the card
    # floor + the booked activation of the D form. Before an extend batch of
    # the target worker, a card with less free than that empties the caching
    # allocator (PDFLIP-EXTEND-CACHE-TRIM): rc12d's extends found 983 MiB cached
    # but not reusable and took +1174 MiB of new segments for a 621 MiB
    # transient. The launcher writes it into the D group env from the
    # card ledger (NF only); unset = no read, no trim, the 227ae1becd form.
    FLLIPER_PDFLIP_EXTEND_TRIM_MIB = EnvStr(None)
    # rc12g: per-rank measured reserved growth of a D extend per row (MiB/row,
    # CSV, "0" = no rate). Set by the pdflip launcher from D_EXTEND_GROWTH_PER_ROW_MIB;
    # the scheduler caps the extend chunk to floor((card_free_post - 300) / rate).
    FLLIPER_PDFLIP_EXTEND_GROWTH_PER_ROW_MIB = EnvStr(None)
    # EXTEND-KORRIDOR review 22.10. (planner): per-rank recorded START of the wide-extend per-row card
    # cost (MiB/row, CSV, "0" = none) -- the LEND-COST reading of target + draft extend / rows over extends of
    # >= 2048 rows. Written by the pdflip launcher from the profile record D_EXTEND_LEND_RATE_MIB (NF:
    # 0.7547,0,0); the width vote uses max(rc33 rate, this, the boot's own readings) so the FIRST wide
    # extend after the boot is priced at the recorded cost. The short-extend price never reads it.
    FLLIPER_PDFLIP_EXTEND_LEND_RATE_START_MIB = EnvStr(None)
    # Q-694b EXTEND-RATE (NF port 1003): the rank MEASURES its own extend
    # transient per row (allocator peak / reserved growth of every target
    # extend of >= 2048 rows) and votes with max(start rate, measured x 1.15),
    # a per-rank ratchet up only; the rate above is then only the start value.
    # Written by the pdflip launcher on the D group for the ranks whose profile
    # record has NO rate (NF: TP1/TP2); off = the rate above alone,
    # byte-identical.
    FLLIPER_PDFLIP_EXTEND_RATE_MEASURE = EnvBool(False)
    # Q-710 EXTEND-CAP-FLOOR (INT8 y8vb 03.10., 3905 one-token D
    # extends, ~150 ms each, 11x 'GROUP-NARROWED 4096 to 1'): the rc12g vote
    # floor((card_free_post - 300) / rate) is page-clamped to ONE row once a
    # card (the 3080, 72-290 MiB free in the D phase) sits under the 300 MiB
    # line, and an eager extend costs the same ~150 ms at 1 row as at 100. With
    # this on the vote never drops below a floor chunk (1/16 of the configured
    # width, bounded by what the free card physically funds at the priced
    # rate), and a fresh D-direct request longer than the group's width while
    # that width is under the floor is refused at the X gate so the front
    # routes it through P. Written by the pdflip launcher only where it wrote
    # the flip arm's rate (Q-694); off = byte-identical, P0 arm and dual never
    # set it.
    FLLIPER_PDFLIP_EXTEND_CAP_FLOOR = EnvBool(False)
    # CSV of the TP ranks the measurement above applies to; unset/empty = every
    # rank. NF: "1,2" -- TP0 keeps its recorded rate unchanged.
    FLLIPER_PDFLIP_EXTEND_RATE_MEASURE_RANKS = EnvStr(None)
    # CORRIDOR BOUND WAKE RESET (y3r Klasse E/A2, D TP1 3080): the
    # '#794 GROUP-NARROWED ... from 4096 to 64' right after every wake is the
    # Bounded-min window (5 s) of the gate still holding the
    # driver_free samples of the DORMANT phase -- 81.8 MiB while P owned the
    # card -- against 2444/2188/2100 MiB measured after the resume. The vote
    # priced the budget at -97..-188 MiB (81.8 + takeable cache - delta 256),
    # so every real extend of the next ~5 s ran in 64-token pieces (ep36 220
    # tokens: 64 + 156 = 2490 + 1922 ms). The window now starts at the wake
    # (scheduler._pdflip_last_wake_t): samples of the other group's phase are
    # dropped, every value still returned is a MIN over this phase's own
    # device readings. 0 = the window spans the flip (the old form).
    FLLIPER_PDFLIP_CORRIDOR_BOUND_WAKE_RESET = EnvBool(True)
    # DEGEN-SUSPECT (seen with the 27B: an endless generation
    # held the D->P drain): the detokenizer watches each request's decode tail
    # for an exact repetition (smallest period <= 256 tokens covering >= 8
    # repetitions and >= MIN_SPAN tokens of the last 2048) and logs it once per
    # rid and period (managers/degen_detect.py). Off the scheduler's decode
    # round by construction (separate process). STOP is the prepared stage 2
    # (abort the request): OFF -- stage 1 only logs.
    FLLIPER_PDFLIP_DEGEN_DETECT = EnvBool(True)
    FLLIPER_PDFLIP_DEGEN_STOP = EnvBool(False)
    FLLIPER_PDFLIP_DEGEN_MIN_SPAN = EnvInt(512)
    # TAIL DUMP (EG 28.09.: the text of pdflip-0-8 / pdflip-1-13 was never kept):
    # at a DEGEN-SUSPECT, and at the end of any request whose output reached
    # DUMP_LONG ids (0 = off), the detokenizer hands the part's last <= 2048
    # output ids to one background thread that writes ids + decoded text as
    # <DUMP_DIR or $FLLIPER_PDFLIP_EVIDENCE_DIR/degen>/degen_<pid>_<rid>_<reason>_<n>.json,
    # at most DUMP_MAX files per process (0 = off).
    FLLIPER_PDFLIP_DEGEN_DUMP_MAX = EnvInt(16)
    FLLIPER_PDFLIP_DEGEN_DUMP_LONG = EnvInt(16384)
    FLLIPER_PDFLIP_DEGEN_DUMP_DIR = EnvStr(None)
    # TAIL_HANDOFF (H18, E1 of H17, fnFL2x132): P ends the prompt's last-but-one
    # chunk at c = floor_r(N-1) (r = QSA compress ratio) instead of the page,
    # and hands the GDN state after c plus the KV/QSA rows of the partial page
    # [floor_page(c), c) to D through the arena dir (pdflip/tail_handoff.py);
    # D probes them at its load-back (PDFLIP-TAIL-READY). 0 = the 64-token cut
    # and no tail files, byte for byte the 2026-09-24 form.
    # UNIFY S3 (BLOCKER S2): the four TAIL switches are the profile field
    # ``end_anchor`` (pdflip/form.py END_ANCHOR_SWITCHES): nextflash tail_handoff
    # = on, qwen27b trim = off; no published form = on (the NF code default).
    # Set explicitly, the env always wins.
    FLLIPER_PDFLIP_TAIL_HANDOFF = EnvBool(_profile_default("FLLIPER_PDFLIP_TAIL_HANDOFF", True))
    # TAIL_ADOPT (H21, second half of E1): D takes the hand-off over -- the
    # TP group MIN-votes it in the prefetch-progress collective, every rank
    # grows the prefix by the partial page's rows [floor_page(c), c), the
    # rank(s) holding attention/GDN layers write the rows and the state at c
    # at the first GDN layer of the extend forward, and the extend is [c, N)
    # (1-4 tokens). Effective only under TAIL_HANDOFF; 0 = the H18 form
    # (extend from floor_page(c)).
    FLLIPER_PDFLIP_TAIL_ADOPT = EnvBool(_profile_default("FLLIPER_PDFLIP_TAIL_ADOPT", True))
    # TAIL_VERIFY (H21): D checks the part payloads against the publish
    # digests before its vote (a mismatch votes the group back to the page
    # resume) and reads the written rows/state back once per request for the
    # PDFLIP-TAIL-ADOPT line (digest=match|MISMATCH).
    FLLIPER_PDFLIP_TAIL_VERIFY = EnvBool(_profile_default("FLLIPER_PDFLIP_TAIL_VERIFY", True))
    # TAIL_SKIP_EXTEND (H24, E2): P also publishes its END state -- the KV
    # rows [floor_page(c), N), the QSA pending-ring rows of the open group,
    # the GDN state after all N tokens and the token it sampled -- and D,
    # when every rank of the group can serve it (vote 2 in the same MIN
    # slot), runs NO extend forward: the request enters the decode queue
    # with prefix N and P's token as its first output. Effective only under
    # TAIL_ADOPT; any refusal falls back to E1 (extend [c, N)), then to the
    # page resume. 0 = the H21 form.
    FLLIPER_PDFLIP_TAIL_SKIP_EXTEND = EnvBool(_profile_default("FLLIPER_PDFLIP_TAIL_SKIP_EXTEND", True))
    # SKIP_RESULT_NOW (nf-pd-post 01.10., y6o): the overlap loop processes a
    # skip-extend batch's result (P's token) in the iteration that launched
    # it, instead of after the NEXT batch's launch. The skip runs no target
    # forward, so there is nothing to overlap; deferred, the first token
    # waited for the next pass's TP recv broadcast (~175 ms behind the slowest
    # worker's load-back issue) and that pass's launch (531 ms on a boot's
    # first wake). Rank-uniform: the skip verdict is the group's vote. 0 =
    # the deferred order.
    FLLIPER_PDFLIP_ENABLE_SKIP_RESULT_NOW = EnvBool(True)
    # DCP_PREFIX_LENS_DEFER_SKIP (nf-pd-post 01.10., y6o): the prefix-lens
    # ballot of a skip-extend batch (no target forward) is issued in
    # prepare_for_extend as before but DECIDED after the batch's result, at the
    # latest before the next forward (layers/dcp/prefix_lens_check.py). TP0
    # waited there for TP1's load-back issue (prepare_ms 240-295) before it could
    # stream P's token. Read once at import. 0 = decide in prepare.
    FLLIPER_DCP_PREFIX_LENS_DEFER_SKIP = EnvBool(True)
    # TAIL_SKIP_CACHED_CREDIT (ANKER-D, rc28 boot ..._297198745d_1020_174205,
    # pdflip-18-315): an E2 skip admits the request with prefix c =
    # floor_r(N-1) and runs NO target forward over [c, N) (PDFLIP-HANDBACK
    # d_compute=0 path=skip; only the draft seeds over those rows) -- P's END
    # state is installed at N. The cached-token count still stopped at c
    # (prepare_for_extend books len(prefix_indices)), so the usage said
    # d_computed=4 / cached 78460 of 78464 and the monitor read an anchor miss
    # that never ran. The admission commit credits the skipped [c, N) as cached
    # (lifetime counter, or the re-admission counter of a parked request).
    # Reporting only; rank-uniform (the skip is the group's vote). 0 = count c.
    FLLIPER_PDFLIP_TAIL_SKIP_CACHED_CREDIT = EnvBool(True)
    # TAIL_WAIT_MS (H45, metal fnFL2x150/x151): P's PP ranks write their tail
    # parts from background threads; D's vote used to read the part list ONCE
    # at the first prefetch check and fell on a partial manifest (parts=1-2 of
    # 3 -> 'fa_layer_missing' on TP0 -> extend instead of adoption, flip 3.6-3.9
    # s instead of ~2 s). D now stages only a COMPLETE manifest (the header
    # names P's part count) and the group holds the prefetch termination -- the
    # vote's collective -- until every rank has staged, at most this many ms
    # after its first check (300 ms while no part exists at all). The hold is a
    # slot of the existing MAX, never a new collective. 0 = no hold (vote at
    # the termination on whatever is staged then).
    FLLIPER_PDFLIP_TAIL_WAIT_MS = EnvInt(1500)
    # TAIL_FIT_ON_COMPUTE (cold-round1, metal y3p ...dauer09292250, D TP0): right
    # after a wake the corridor narrows the prefill chunk to 64 tokens ('
    # GROUP-NARROWED ... from 4096 to 64'); a parked resume with an agreed END
    # tail but 112-211 uncached tokens then took the CHUNKED branch, where no
    # tail is taken -- a real extend of 64 + the rest, each an expert-major pass
    # of 1.9-2.4 s (ep44 5.97 s, ep54 5.16 s 5.77 s 5.66 s
    #  5.97 s from wake to the cohort's first decode). The whole-fit test
    # and the chunk charge now take what the forward COMPUTES with the tail (0
    # under the E2 skip, N - c under E1) instead of N - prefix; the KV charge is
    # unchanged. 0 = the old test on N - prefix.
    FLLIPER_PDFLIP_TAIL_FIT_ON_COMPUTE = EnvBool(True)
    # TAIL_FOLD_SHORT (metal y3r ...dauer09292330, P/D): under the H63 fold P
    # published NO part when c = floor_grain(N-1) sat on a page boundary
    # (N % page in 1..grain; 23 of 53 prompts, all N % 64 in {1, 2, 4}) and D
    # re-ran 1-65 tokens as a real extend (2 tokens 0.6-0.7 s, 65 tokens
    # 1.5-2.4 s, cold expert pass). On: the END-only part is published anyway
    # (tail_handoff.fold_spec, page_prefix = the reader's claim, E1 rows may be
    # 0) and D takes it as the E2 skip. 0 = spec_for (no part, D extends).
    FLLIPER_PDFLIP_TAIL_FOLD_SHORT = EnvBool(True)
    # TAIL_FOLD_PAGE_END (P-MINIFWD 0930, metal y3r ...dauer09292330 / y3t,
    # group P under the H63 fold): a page-multiple prompt (N % 64 == 0) still
    # took the END-ANCHOR split -- the last 4 tokens a PP0 forward of their
    # own (1.37-1.57 s), the body [.., N-4) truncated, so no waiting request
    # joined it and its 60/124-token remainder ran alone as well (pdflip-74:
    # 6 x 124 tokens at 1.1 s each). On: the fold applies wherever the CLAIM
    # ANCHOR track puts the anchor on the reader's claim N - page inside the
    # last chunk (tail_handoff.page_end_fold_applies); END-only part as for
    # every other fold. False = the split at N % page == 0, byte for byte.
    FLLIPER_PDFLIP_TAIL_FOLD_PAGE_END = EnvBool(True)
    # P_MINIFWD_TOLD_WAIT (P-MINIFWD 0930, group P PP0 under the told):
    # a carried request's final rest below 1000 tokens waits at the top of its
    # pass for the store read of a request already queued (held, read open),
    # so the told goes on this pass's wire and the rest runs in that request's
    # chunk 0 instead of alone (y3r pdflip-62-92: 66 tokens 1144.7 gpu-ms alone,
    # 93's told one pass later). Bound = the measured price of a lone rest on
    # this rank (pdflip/p_minifwd_hold.py), no waiter / a control request / a
    # co-admissible request / unmeasured -> no wait. False = no wait, ever.
    FLLIPER_PDFLIP_P_MINIFWD_TOLD_WAIT = EnvBool(True)
    # TAIL FOLD (fnFL2 H63, group P, only with TAIL_HANDOFF + TAIL_ADOPT +
    # TAIL_SKIP_EXTEND): the END-ANCHOR no longer splits the last chunk at
    # c = floor_r(N-1) when N is not a page multiple -- the tail [c, N) runs
    # inside the last chunk's forward instead of a forward of its own (x163:
    # 1-4 tokens, 125-903 ms on PP0, plus one more pipeline round per
    # request). The page anchor the tree keeps is the same (the extra_buffer
    # track lands on floor_page(N) == floor_page(N-1)); what is dropped is the
    # E1 state AT c, which only D's E1 fallback reads (TP0 logs x153b-x166:
    # 52 skips, 0 skip refusals, i.e. never read). P publishes END-only parts (header e1=False:
    # rows [floor_page(c), N), ring, GDN state after N, P's token); D votes 2
    # or 0 for them, a refused skip is the page resume. N % page == 0 keeps
    # the cut (the fold would track the anchor at N, one token too deep).
    # False = the H24 form, byte for byte.
    # LEISTUNGSSCHALTER: --profile nextflash defaults it ON per group (registry
    # group_switch_defaults, pdflip/form.py); this global default stays (27B).
    FLLIPER_PDFLIP_ENABLE_P_TAIL_FOLD = EnvBool(False)
    # TAIL KEEP (fnFL2 H63b, set on BOTH groups): the tail-part store
    # (<arena dir>/handoff, tmpfs = host RAM) as a bounded buffer between P
    # and D instead of an age window. 0 = the H42 count rule: P keeps the
    # parts of its capture_keep() (= its --max-running-requests) newest rids,
    # so a burst deeper than that loses its older parts before D reads them
    # (x163/x166: 4 of 8 burst requests no_parts/parts_partial on D, each
    # 0.6-0.9 s more serial D time, the first after the flip also up to the
    # 1.5 s H45 hold). >0 = P keeps, besides those, every older rid while all
    # parts together fit this many MiB (oldest out first), and D removes a
    # rid's parts once its group agreed on it (every rank has staged: the
    # consumption receipt), so the store holds only what D has not read yet.
    # Bound: max(KEEP_MIB, capture_keep() x one rid's parts) plus the parts
    # being written; one 97k rid (PP0+PP1+PP2) is 56.9 MiB folded (H63),
    # 113.8 MiB not (x166).
    # LEISTUNGSSCHALTER: --profile nextflash defaults it ON per group (registry
    # group_switch_defaults, pdflip/form.py); this global default stays (27B).
    FLLIPER_PDFLIP_TAIL_KEEP_MIB = EnvInt(0)
    # TAIL READ MMAP (29.09., z30w-park): a D rank reads a tail
    # part with torch.load(mmap=True) -- the tensors are views of the part
    # file's tmpfs pages (already charged as shmem, <arena dir>/handoff)
    # instead of an anonymous copy of the WHOLE bundle, and the digest hashes
    # the buffers without a bytes copy. Measured on z30w: each tail stage put
    # +250-390 MiB of glibc heap on a D rank (HOST-ANON-DELTA, pdflip-tail-stage
    # thread, malloc_inuse), returned only by the sleep's malloc_trim -- the
    # 1.5-2 GiB anon sawtooth under memory.max. Same bytes, same digests.
    # False = the torch.load copy, byte for byte.
    FLLIPER_OPT_PDFLIP_TAIL_READ_MMAP = EnvBool(False)
    # PLE STATE HAND-OFF (fnFL2 H63c, set on BOTH groups): the Qwen4-Exp PLE
    # side states of a request slot -- the n-gram history (NGramPool, the
    # last ngram_size-1 tokens) and the short-conv window (ShortConvPool, the
    # last (kernel-1)*ngram_size conv inputs, 9 on Qwen3.8-Flash-Next) --
    # travel with the GDN state on every P->D path: the E1 part (state at c),
    # the END part (state after N) and the arena anchors (a side table beside
    # the mamba arena, one row per arena slot, tagged with the slot's stem).
    # D installs them into the request's slot instead of the EOS history and
    # zero window a cleared slot starts from (the mamba host pool and the tail
    # parts carried the GDN state only: every P->D resume re-started the PLE
    # n-gram hash and short conv at the resume point). Rows are only written
    # and installed on the rank that runs the PLE layer. False = the H24/H63b
    # form, byte for byte.
    # LEISTUNGSSCHALTER: --profile nextflash defaults it ON per group (registry
    # group_switch_defaults, pdflip/form.py); this global default stays (27B).
    FLLIPER_PDFLIP_PLE_STATE_HANDOFF = EnvBool(False)
    # DECODE WARM FROM P (fnFL2 H29). P publishes what it saw at the END of
    # the prompt into the hand-off dir (<FLLIPER_HICACHE_ARENA_DIR>/handoff):
    # the routed experts of the last LRU_WARM_TOKENS tokens per MoE layer and
    # the PLE rows of its last prefill gather. D reads them after the wake.
    # Both groups need the switch (the launcher env is not the rank env).
    # PLE_DECODE_PREFETCH (H29a): D faults the published PLE rows' pages into
    # ITS OWN mapping of the checkpoint shards on a background thread (the
    # decode gather is an in-graph HMM kernel; P's pread gather does not fill
    # the mmap page cache on ZFS, so D's first reads of prompt n-grams are
    # cold). At most PLE_DECODE_PREFETCH_PAGES pages per wake.
    FLLIPER_PDFLIP_PLE_DECODE_PREFETCH = EnvBool(False)
    FLLIPER_PDFLIP_PLE_DECODE_PREFETCH_PAGES = EnvInt(16384)
    # DECODE PLE WAIT (fnFL2 H35, layers/ple_wait_span.py): time the PLE
    # layer's join on its n-gram gather as the clock family ``ple.wait``
    # (``spec_verify:ple.wait`` on ``Decode rank batch``, ``ple_ms`` on
    # DECODE-ROUND-COST). The gather reads the on-disk table through HMM
    # inside the verify graph; its cold-page faults otherwise sit in TP0's
    # ``compute``. Debug instrumentation, per rank env (set it in group D).
    FLLIPER_DEBUG_DECODE_PLE_WAIT = EnvBool(False)
    # DECODE/PP HOST PERIOD (fnFL2 H49, scheduler_components/host_round_cost.py):
    # every N decode rounds a DECODE-HOST-PERIOD line (host share of the
    # round: HiCache poll, its CPU all_reduce, result sync, the rest), every N
    # synced PP chunks a PP-HOST-PERIOD line (d2h sync wait vs host work).
    # perf_counter around existing calls only; 0 = no line.
    FLLIPER_DEBUG_DECODE_HOST_PERIOD = EnvInt(64)
    FLLIPER_DEBUG_PP_HOST_PERIOD = EnvInt(8)
    # DECODE HOST SPLIT (fnFL2 H58, scheduler_components/decode_host_split.py):
    # every N decode rounds a DECODE-HOST-SPLIT line -- H49's host_other split
    # into the device waits inside run_batch (seq_lens resolve, PLE sync, BAR1
    # abort-check waits) and the named host spans, plus six stream events per
    # round read late by query (GPU idle the host caused). perf_counter around
    # existing calls, no sync; 0 = no line and no events.
    FLLIPER_DEBUG_DECODE_HOST_SPLIT = EnvInt(64)
    # COLLECTIVE-CLOCK GRAPH READER (Register #52, utils/collective_clock.py):
    # lay the clock's event-record NODES into every captured decode graph
    # bind K event sets per graph (Task #52) and, before every
    # replay, swap the set (2 cudaGraphExecEventRecordNodeSetEvent per pair)
    # and record a launch fence. That is what makes a graphed
    # 'Decode rank batch' line carry a compute/wait split (and feeds
    # BARLINK-ROUND-CENSUS, H28). Measuring form only: x176 bound 192 pairs x
    # 8 sets per graph; 20.09. rounds/s 26,0 -> 24,4..27,1. Off: no node, no
    # set, no swap, no fence; graphed rounds print 'split unavailable:
    # graph-replay-reader-off'. Per rank env (set it in group D).
    FLLIPER_DEBUG_COLLECTIVE_CLOCK_GRAPH_NODES = EnvBool(False)
    # DECODE ROUND DEPTH (S3f A/B, 29.09.): the 'Decode rank batch' line
    # carries ', depth: min/median/max' -- the KV length of every running
    # request (prompt + output tokens, host-side lists only) -- so rounds
    # can be compared at equal bs AND depth ('#full token' of 'Decode batch'
    # is pool occupancy incl. the radix cache, not a request's depth). No
    # device work, no graph change; off: one attribute test per round.
    FLLIPER_DEBUG_DECODE_ROUND_DEPTH = EnvBool(False)
    # LRU_WARM_FROM_HANDOFF (H29b): after rearm_after_wake the free LRU rows
    # of every pool layer are filled with P's most-routed experts of the last
    # LRU_WARM_TOKENS prompt tokens (no new VRAM: only rows the reinit left
    # free, at most LRU_WARM_ROWS per layer, 0 = every free row). The copy is
    # synchronous in the wake: it moves bytes the first decode rounds would
    # fetch anyway from the rounds into the flip (measured by LRU-WARM ms=).
    FLLIPER_PDFLIP_LRU_WARM_FROM_HANDOFF = EnvBool(False)
    FLLIPER_PDFLIP_LRU_WARM_TOKENS = EnvInt(64)
    FLLIPER_PDFLIP_LRU_WARM_ROWS = EnvInt(8)
    # a published file older than this is another prompt's and is ignored
    FLLIPER_PDFLIP_DECODE_WARM_MAX_AGE_S = EnvFloat(600.0)
    # FLIP_ORDER_CREDIT (H14, fnFL2x114c/x114d): the front simulates the
    # D->P wake per card (pdflip/wake_credit.py) before it hands out the pause
    # order; an order that ends in the W109 credit cycle is replaced by one in
    # which a co-located sleeper always frees its waker's tag before its first
    # deposit without a collector. A cycle-free order is kept UNCHANGED (proven
    # on x104/x113/x115/x116), so the proven form flips byte-identically. The
    # planner refuses (W126) a form no order can fund. 0 = the round-robin as
    # before, and the planner then refuses every form whose given order cycles.
    FLLIPER_PDFLIP_FLIP_ORDER_CREDIT = EnvBool(True)
    # FLIP_ORDER_CREDIT_SEARCH (H54, dry fnFL2x162 at FR_P 0.410/0.712): the
    # credit order builds greedily over PREFIXES, and a prefix simulation
    # knows no sleeper run-ahead -- it reported "NO order funds the wake" for a
    # form whose full simulation finds a funded order (min headroom 263/8/5
    # MiB). On: when the greedy build finds none, credit_order searches over
    # FULL simulations (single-tag moves from the given order, steepest
    # ascent). The planner riegel (W126) and the front both ask credit_order,
    # and the planner marks its front table when its pass rests on the
    # search, so the front runs the same search. A cycle-free order stays
    # unchanged either way. Off by default: never run on metal.
    FLLIPER_PDFLIP_ENABLE_FLIP_ORDER_CREDIT_SEARCH = EnvBool(False)
    # FLIP_ORDER_LEAST_DEFICIT (02.10., NF y6u D->P 2->3 / 4->5): when no order
    # is funded at the measured free (greedy and, if on, H54 found none), the
    # front no longer keeps the given order -- at y6u's driver_free {0: 1281,
    # 1: 2212, 2: 1269} that order ran into its credit cycle (sleeper1
    # weights_15 -> waker2, sleeper2 weights_11 -> waker1) and stalled 1.6-1.9 s
    # until the W109b spill. It takes the order the model funds at the smallest
    # uniform free uplift per card (pdflip/wake_credit.least_deficit_order; the
    # given order needs +2048..3072 MiB, the reorder +512), the given one when
    # it is funded at the same step. Only the order changes: no reservation,
    # the planner's W126 riegel asks without it. 0 = the given order is kept.
    FLLIPER_PDFLIP_FLIP_ORDER_LEAST_DEFICIT = EnvBool(True)
    # FLIP_ORDER_LOCKSTEP (02.10., NF y7o D->P ep3/9/11/13): after the credit
    # order, the FIRST claim of every waker stands behind the co-located
    # sleeper pauses that fund it (pdflip/wake_credit.lockstep_claims). y7o's
    # PP2 weights_14 (4014 MiB) stood at position 3: D TP2 had published
    # 4292, 406 staged -> balance 3885, and the next TP2 pause (weights_10,
    # deposit to PP1) waited on PP1, PP1 on TP1, TP1 on PP2 -- a three-rank
    # convoy, 0.9-1.3 s on each P rank's first big tag. Only the order moves:
    # no reserve, no expert cap, no floor change; an order whose first claims
    # are funded stays byte-identical. D->P only. 0 = order as before.
    FLLIPER_PDFLIP_ENABLE_FLIP_ORDER_LOCKSTEP = EnvBool(True)
    # PD_TIMED_ORDER (H34, fnFL2x141): the planner times the P->D wake per card
    # in ms (pdflip/wake_credit_pd.py) and recommends a rearrangement of the
    # tightest card's own P bands when the credit wait there lengthens the leg
    # (x141, draft on P: D TP2 waited 466 ms at weights_6, PP0's chain paid
    # ~90 ms). With this on, the front replaces the pause order by that
    # recommendation -- only when its live order is exactly the one the
    # planner timed and the H14 fixpoint finds no credit cycle in it. Off by
    # default: modelled -90 ms (x141 form) / -52..-71 ms (H25 form with FR_D
    # 0.06,0.51,0.48, checked on x145's own flips) on the short P->D flips and
    # 0 on the 97k flip, never measured on metal; the proven H25 form
    # (FR_D 0.06,0.44,0.365) gets no recommendation.
    FLLIPER_PDFLIP_ENABLE_PD_TIMED_ORDER = EnvBool(False)
    # PD_CREDIT_REFUSAL (H34): the dry run refuses (W126) a form whose P->D
    # wake cannot finish on some card (after every pause of its P stage the
    # card still lacks free - floor - staging for the next D tag: W35 after
    # the 120 s credit budget). 0 = the lines are printed, the boot goes on.
    FLLIPER_PDFLIP_ENABLE_PD_CREDIT_REFUSAL = EnvBool(True)
    # WARM_MIN_DWELL (H34b, fnFL2x148): the front's min-dwell (K7) prices a
    # round trip with a measured flip. The boot's FIRST flip is not one: it
    # registers the on-card lanes' host staging buffers for the first time
    # (x148: cudaHostRegister 7.3/7.8/7.9/5.9 s, flip 24.6 s against 1.6-2.2 s
    # afterwards) and held the next D->P flip 24.6 s (TTFT 34 s instead of
    # 17). On: the dwell is the median of the last MIN_DWELL_WINDOW flips in
    # the same direction WITHOUT the boot's first flip, else the median of the
    # later flips of either direction, else 0. 0 = the last same-direction
    # flip, first flip included (the pre-H34b rule).
    # UNIFY S7: default per profile (ModelProfile.warm_min_dwell): nextflash on
    # (H34b, its metal), qwen27b off -- the 27B metal priced K7 with the last
    # same-direction flip (+ 27B DPWAIT FLLIPER_PDFLIP_MIN_DWELL_EXCLUDE_DRAIN);
    # on without a form (the NF code default). An explicit value always wins.
    FLLIPER_PDFLIP_ENABLE_WARM_MIN_DWELL = EnvBool(_profile_default("FLLIPER_PDFLIP_ENABLE_WARM_MIN_DWELL", True))
    FLLIPER_PDFLIP_MIN_DWELL_WINDOW = EnvInt(5)
    # SLEEP_RELEASE_LMEM (H15, fnFL2x120): a complete sleep lowers the context's
    # per-thread stack limit (cuCtxSetLimit), which frees the driver's
    # local-memory reservation (derived 255 MiB per process on the 5090,
    # 102 MiB on a 3080); the wake puts the saved limit back before its
    # kv_cache fit check (pdflip/sleep_lmem.py). 0 = the context keeps it.
    FLLIPER_PDFLIP_SLEEP_RELEASE_LMEM = EnvBool(True)
    # GRAPH_UPLOAD_AT_CAPTURE (27B b1 death 27.09., D TP0 OOM in the FIRST bs=3
    # replay at card_free 5 MiB): upload each full-graph exec right after its
    # capture (cuGraphUpload), not at its first replay under load; one
    # PDFLIP-GRAPH-UPLOAD line per shape (pdflip/graph_upload.py). Code default off;
    # the pdflip launcher sets it for group D (build_env), an explicit value wins.
    FLLIPER_PDFLIP_GRAPH_UPLOAD_AT_CAPTURE = EnvBool(False)
    # SLEEP_HEAP_CENSUS (H16, fnFL2x127): the gc walk of PDFLIP-SLEEP-HOST-HEAP
    # (sleeps 1, 2, 4, 8, ...) cost 505-639 ms INSIDE the sleep RPC, which the
    # front waits for before the wake -- on the flip's critical path (P PP0
    # tail 538/505 ms with the walk, 18/23 ms without). 1 = DEFER: the walk
    # runs 2 s after the sleep answered and logs PDFLIP-SLEEP-HOST-HEAP-CENSUS
    # with its own census_ms; 2 = INLINE (the old form); 0 = OFF.
    # DEFAULT OFF since fnFL2x131/x132: DEFER's walk (613 ms, 2 s after the
    # sleep) lands in D's post-wake extend and made the census flips 0.2-0.3 s
    # SLOWER (3.38/3.30 vs 3.18/3.01 s), OFF equals the pre-H16 flips; and once
    # the extend shrinks, an INLINE walk of 500 ms is back on the critical
    # path. The census is a leak instrument: switch it on by name when hunting.
    FLLIPER_PDFLIP_SLEEP_HEAP_CENSUS = EnvInt(PdFlipHeapCensus.OFF)
    # MEMRANK-1015: one PDFLIP-MEM-RANK line per process (P PP0-2, D TP0-2, front,
    # tokenizer manager, detokenizer) every FLLIPER_PDFLIP_MEM_RANK_S seconds: RSS /
    # RssAnon / RssShmem / VmLck / VmSwap, Python blocks vs glibc in-use/free,
    # pinned host bytes, the sizes of the long-lived per-request tables
    # (pdflip/mem_rank.py). Local (/proc + len()), no collective, never raises.
    # Default ON; 0 = off. Host MemAvailable 1.6-2.3 GiB at NF: the growth of
    # anon (~4 GiB in 2.5 h) had no per-process series before this line.
    FLLIPER_PDFLIP_MEM_RANK = EnvBool(True)
    FLLIPER_PDFLIP_MEM_RANK_S = EnvFloat(60.0)
    # MEMRANK-1015: the bounded idle malloc_trim of IdleCensus (>= 8 MiB of anon
    # growth over the lowest reading since the last trim, at most once per
    # census period, only while the group is idle). It was dead code (trimmed=0
    # in 378 lines of boot ...042125). Default ON; 0 = off.
    FLLIPER_PDFLIP_IDLE_TRIM = EnvBool(True)
    # MAMBA_ARENA_RID_ANCHORS (H19, fnFL2x130): arena mamba anchors one
    # request may hold per rank; its next, deeper anchor displaces its
    # shallowest one, and a node the full arena refuses releases one more
    # (pdflip/mamba_arena_displace.py) -- the hand-over reads the DEEPEST anchor
    # only, x130 kept the first 30 of 191 and lost the end anchor. -1 = auto
    # max(2, arena_slots // 4) (32 -> 8; chunk 16384 stays untouched),
    # N >= 2 = N, 0 = off (first-come as before).
    # UNIFY S3 (BLOCKER S2): default = the profile field ``mamba_anchor``
    # (pdflip/form.py MAMBA_ANCHOR_SWITCHES): nextflash deepest = -1 (auto),
    # qwen27b grid4096 = 0 (no displacement, first-come -- the displacement and
    # arena.c arena_drop_unreferenced are not reached); no form = -1. Set
    # explicitly, the env always wins.
    FLLIPER_PDFLIP_MAMBA_ARENA_RID_ANCHORS = EnvInt(
        _profile_default("FLLIPER_PDFLIP_MAMBA_ARENA_RID_ANCHORS", -1))
    # MAMBA_CARRIER_HOLD (H81, fnNV4f2): the flip's tree reset gives the
    # tree's arena references back (27B 479f6eccb0 on the NF line) -- except,
    # on group P, the END anchors (mark) of the phase: those stay
    # referenced across D's phase and are released at P's next wake, so no
    # claim D makes can drop a hand-over anchor D has not read yet. False =
    # the end anchors are released with the rest at the reset (the 27B A form).
    # UNIFY S2: default per profile (pdflip/form.py PROFILE_SWITCH_DEFAULTS:
    # qwen27b True since 29.09. -- the form every 27B boot ran --, nextflash
    # True), and the 27B line's switch FLLIPER_PDFLIP_MAMBA_INNER_ANCHOR_RELEASE
    # (which armed its hold, 27B arms =1) is read as its alias -- see
    # _mamba_carrier_hold_default.
    FLLIPER_PDFLIP_ENABLE_MAMBA_CARRIER_HOLD = EnvBool(_mamba_carrier_hold_default)
    # The 27B line's INNER-anchor release on group P (c255e10ddb,
    # mem_cache/unified_radix_cache._pdflip_inner_anchor_release_on): default per
    # profile since 29.09. (pdflip/form.py MAMBA_ANCHOR_SWITCHES: grid4096 = the
    # qwen27b row on, deepest/none off), off without a form; an explicitly set
    # value wins -- and, set, is also the carrier-hold alias above.
    FLLIPER_PDFLIP_MAMBA_INNER_ANCHOR_RELEASE = EnvBool(
        _profile_default("FLLIPER_PDFLIP_MAMBA_INNER_ANCHOR_RELEASE", False))
    # LANE_PARALLEL_COPY (H22, fnFL2x127/x132): a BAR1 deposit lane writes into
    # the peer's window as REGISTERED HOST memory, so cudaMemcpyAsync makes
    # every deposit copy a D2H on the card's ONE D2H copy engine
    # (asyncEngineCount 2 = one per direction): the 5090's two lanes run
    # time-multiplexed (x132: p0 alone 7.0, p1 alone 13.7 GB/s, together
    # 104-110 ms = 4.3-4.4 GB/s each). 1 = the depositor copies with an SM
    # kernel (pdflip/lane_sm_copy.py, NVRTC at the lane setup) on the lane's own
    # streams; slots, sync-before-full and credits unchanged. A refused build
    # stays on the copy engine with `mode=serial mode_why=` in the lane line.
    # 0 = the copy engine, byte for byte the 2026-09-24 form.
    FLLIPER_PDFLIP_LANE_PARALLEL_COPY = EnvBool(False)
    # LANE_SM_COPY_BLOCKS: blocks per SM-copy launch (x 256 threads), the cap
    # one lane takes of the card's SMs; the metal probe
    # (probe_lanes_parallel.py) sweeps it.
    FLLIPER_PDFLIP_LANE_SM_COPY_BLOCKS = EnvInt(64)
    # BAR1_SPILL_GRACE_S (W109b, NF y6u 01.10. epochs 2->3 and 4->5): the age
    # a blocked BAR1 depositor demands of every edge of a waker credit cycle
    # through its own deposit before it spills the rest of the tag to host
    # memory. Until 02.10. it was a third of the waker's W109 grace (1.0 s)
    # plus a 0.5 s poll on top of the 0.5 s `blocked` flag delay: y6u's two
    # cycled D->P wakes (sleeper1 weights_15 -> waker2, sleeper2 weights_11 ->
    # waker1) sat 1.6-1.9 s in deposit before the spill, 3.40/3.46 s gathered
    # legs against 1.31-1.45 s in the four uncycled ones. The chain is a
    # deadlock by construction (each waker's credit can only come from the
    # sleeper that is blocked on the other waker), so the grace only covers
    # flag-read skew. The waker's W109 refusal keeps its own grace
    # (FLLIPER_PDFLIP_BAR1_CYCLE_GRACE_S, 3 s).
    FLLIPER_PDFLIP_BAR1_SPILL_GRACE_S = EnvFloat(0.1)
    # y7z (02.10., A/B 7cwk87): the blocked depositor counts its OWN live
    # credit wait as a cycle edge from the wait's START, not from its
    # `blocked` flag (posted only after SLOW_WAIT_S = 0.5 s). The chain is the
    # same deadlock (D's serial tag deposit waits on a P collector that sits in
    # its own VRAM credit wait for its first claim, funded only by the pause
    # behind that deposit); the spill now comes ~0.1 s after the block, not
    # ~0.6 s. Needed before FLLIPER_OPT_PDFLIP_DRAFT_PARK_SKIP_UNCHANGED goes back
    # on (with the skip that cycle was the common case: D>P layer 3.5-3.8 s).
    # Default off until metal A/B: it also moves the spill on the skip-off path.
    FLLIPER_PDFLIP_BAR1_SPILL_OWN_EDGE = EnvBool(False)
    # Weg-2 load (H39, fnFL2x141-x145): the dense Marlin linears
    # (compressed_tensors_wNa16: GDN/attention/shared-expert 6->8 bit, HC
    # mixer, PLE, lm_head) keep their checkpoint-format tensors and the whole
    # repack working set OUTSIDE the private tag pools; only the survivors
    # (repacked weight, permuted scales, g_idx, workspace) are born in the tag
    # pool. On D-TP0 those dead blocks were 4.6 of the 4.9 GiB private-free
    # (weights pool 1.22 GiB = lm_head, bands 3.45 GiB). False = the
    # 2026-09-24 form, byte for byte (everything born in the tag pool).
    # UNIFY S2: ONE entry for both profiles, the DEFAULT per profile
    # (pdflip/form.py PROFILE_SWITCH_DEFAULTS): qwen27b True since the decision
    #  of 26.09. (the 27B port 3c9bfeff95 shipped it off, but every 27B
    # profile and arm set 1 and the RC9 metal ran with it), nextflash True;
    # no published form -> True (the NF line's default). Set explicitly, the
    # env always wins.
    FLLIPER_PDFLIP_DENSE_REPACK_OUTSIDE_POOL = EnvBool(_dense_repack_outside_pool_default)
    # SEQ_LANE_RING (H44, Task #17): the on-card HOST lanes (c0/c1/c2,
    # /dev/shm/pdflip-seq-<boot>/c<card>[_s1]_unit_buffer.bin) were sized to
    # the lane's biggest TAG, persisted and pinned per buffer slot -- 3.2 GiB
    # of tmpfs at depth 2 (x148: 646+346, 563+563, 647+647 MB), while 151 of
    # 152 tag transfers per boot rode the on-card IPC staging and never
    # touched them. 1 = a tag maps a host lane only when it really takes the
    # host path (IPC staging refused), and then as a RING of
    # RING_SLOTS x sync-batch slots (FLLIPER_PDFLIP_SEQ_SYNC_BATCH_MIB) with a
    # free handshake per batch -- IF the collector has announced it is
    # already inside its collect (resumed, draining unconditionally). A
    # collector that is not ready within RING_READY_MS gets the whole-tag
    # buffer as before (Option 1: on the diagonal the collector's
    # resume may wait for this depositor's pause, a blocking ring would be
    # the xsn30 deadlock). 0 = the eager whole-tag form byte for byte.
    FLLIPER_PDFLIP_SEQ_LANE_RING = EnvBool(True)
    FLLIPER_PDFLIP_SEQ_LANE_RING_SLOTS = EnvInt(4)
    FLLIPER_PDFLIP_SEQ_LANE_RING_READY_MS = EnvInt(50)
    # H46: the ring files (cards x depth x (4 KiB + RING_SLOTS x sync batch),
    # 3.0 GiB at 3 x 1 x 4 x 256 MiB, the 27B depth 1; NF depth 2 6.0 GiB) are created, populated and cudaHostRegister'ed
    # at boot on a daemon thread, not at the first host-path tag of a flip --
    # x148/x149/x151 paid 5.9-9.7 s per register in the first flip (same
    # bytes: 293-342 ms in x147/x150). False = mapped at first use (H44 form).
    FLLIPER_PDFLIP_SEQ_LANE_RING_PREREGISTER = EnvBool(True)
    # H46b: D's draft host image (pdflip/draft_park.DraftHostPark, 1.5 GB pinned,
    # ledger post d_draft_host) is allocated at scheduler init, not at the first
    # sleep's park -- x148/x151: cudaHostAlloc 7989/10442 ms inside TP0's first
    # sleep, TP0's first deposit 8.1 s behind TP1/TP2. False = first-park form.
    FLLIPER_PDFLIP_DRAFT_PARK_PREALLOC = EnvBool(True)
    # Creep seat 29.09. (z30w-park): that image is pinned at its EXACT size
    # (expert_offload.pinned_exact_empty) instead of torch.empty(pin_memory),
    # whose CachingHostAllocator rounds to the next power of two: 1522.8 MiB
    # image -> 2048 MiB block on D-TP0, 525 MiB of host RAM no ledger post
    # books. False = the torch.empty form, byte for byte.
    # S58 (19.10.): ON by default (new functions default
    # ON). Measured on NF rc15 1019_071429 D TP0: the 1522.8 MiB image still
    # held a 2048 MiB /dev/zero block with the switch off -- 525 MiB host RAM.
    FLLIPER_OPT_PDFLIP_DRAFT_PARK_EXACT_PIN = EnvBool(True)
    # S58 (19.10.): the tail-stage pin arena (pdflip/tail_adopt.PinArena) is
    # page-locked at its exact size, the same path. NF rc15 D TP0: 1386.2 MiB
    # arena -> 2048 MiB block, 662 MiB host RAM. False = torch.empty form.
    FLLIPER_OPT_PDFLIP_TAIL_STAGE_EXACT_PIN = EnvBool(True)
    # LAYER-REST-1002 (NF y7t D->P): the park skips its D2H when a device
    # digest (int64 sum per MiB) equals the digest of the image's last D2H --
    # the draft is static and every wake wrote the image back. y7t: the
    # 113 ms D2H on D TP0's pre-loop gated P PP0's first claim and TP1/TP2's
    # first deposits (~150 ms BAR1 wait each) in every D->P flip. 27B parks no
    # draft (draft_park=0). False = the D2H on every park, byte for byte.
    # DEFAULT OFF (y7v2 A/B 02.10.): with the skip D's sleep starts ~120 ms
    # earlier, its first deposits stall on P collectors still in their own
    # credit wait (D TP2 weights_0 deposit 838-868 ms vs 206-270 ms, P first
    # claims 787-1788 ms vs 143-562 ms) and the D->P layer grew 2,06-2,26 s
    # -> 3,52-3,76 s. On only once that credit cycle is broken.
    FLLIPER_OPT_PDFLIP_DRAFT_PARK_SKIP_UNCHANGED = EnvBool(False)

    # Model & File Download
    FLLIPER_USE_MODELSCOPE = EnvBool(False)
    # Controls weight-file ordering for load-time I/O optimization.
    #   -1 : no sorting, no staggering; preserves original file order.
    #    0 : sort files only; maximizes ordering but may reduce cross-rank I/O concurrency.
    #   k>0: sort files and stagger per-rank order with factor k.
    #        Files are processed in groups of (tp_size * k), and rank r starts each
    #        group at offset (r * k), improving multi-rank I/O concurrency while
    #        keeping access relatively ordered.
    FLLIPER_SORT_WEIGHT_FILES = EnvInt(0)
    FLLIPER_DISABLED_MODEL_ARCHS = EnvTuple(tuple())
    # Shard the Qwen4-Exp PLE n-gram embedding within each attention-TP group
    # instead of gathering DP tokens for a global-TP lookup.
    FLLIPER_USE_ATTN_TP_NGRAM = EnvBool(False)
    # Bitwise-exact, shape-guarded Qwen4 PLE decode fusion. Unsupported inputs
    # and phases fall back to the original implementation.
    FLLIPER_ENABLE_QWEN4_PLE_FUSION = EnvBool(True)
    # H125d (NF vision, transient): with images tokenized, Qwen4-Exp runs the
    # 3D mrope path only for an extend whose extent holds image positions;
    # decode and text extends take row 0 of the mrope positions (the 1D
    # positions plus the request's mrope delta) through today's 1D rotary.
    # Off = mrope on every batch of an image-tokenizing group (H125 8/n).
    FLLIPER_PDFLIP_ENABLE_MROPE_IMAGE_EXTENT_ONLY = EnvBool(False)
    # --ple-offload-backend file: where the sparse, file-backed PLE table lives
    # (deterministic name, reused across restarts), whether prefill-sized
    # gathers hint the page cache first, and an escape hatch for the device
    # attribute check (pageable host memory reachable through host page tables).
    FLLIPER_QWEN4_PLE_FILE_DIR = EnvStr(lambda: _default_cache_subdir("ple"))
    FLLIPER_QWEN4_PLE_FILE_PREFETCH = EnvBool(True)
    FLLIPER_QWEN4_PLE_FILE_SKIP_DEVICE_CHECK = EnvBool(False)
    # Faulting rows in maps whole page-cache folios, so the mapping creeps
    # towards full residency (~45 KB/token) and eats the free memory that
    # sizes the KV pool. Cap its resident set; 0 disables the trim.
    FLLIPER_QWEN4_PLE_FILE_RSS_BUDGET_GB = EnvFloat(8.0)
    FLLIPER_QWEN4_PLE_FILE_RSS_INTERVAL_S = EnvFloat(30.0)
    # fnFL2 H32 (checkpoint backend with FLLIPER_QWEN4_PLE_CKPT_GATHER=pread):
    # the prefill pread gather runs in worker PROCESSES, and the chunked
    # request's NEXT chunk is gathered while the current chunk's forward runs
    # (ring of two shared host slots). Off = the in-process serial gather.
    # formhp-pleresident-1107 (formhp_ple_resident.py; gpucore.789 / .788 / .1286: the GPU's first HMM read of a COLD page of the checkpoint-mapped PLE
    # table is the Xid 13 / 31): the mapping's pages are locked (mlock, 1 GiB slices) at the mmap -- fallback MADV_POPULATE_READ + a keeper -- lock | populate | off
    # default warm (07.11.): no whole-file lock/populate -- container memlock is unlimited, the host had 28.7 GB available
    FLLIPER_QWEN4_PLE_TABLE_RESIDENT = EnvStr("warm")
    # the host makes the pages of every HMM-bound gather (below the pread range) resident BEFORE the kernel (eager only, waits; skipped when fully locked)
    FLLIPER_QWEN4_PLE_WARM_BEFORE_GATHER = EnvBool(True)
    FLLIPER_QWEN4_PLE_WARM_THREADS = EnvInt(16)
    # formhp-plewarm-lock-1107: the pages of a warmed gather are mlock-ed in a LRU of gathers; a PLANNING target in MiB (0 = populate only), never a run-time gate
    FLLIPER_QWEN4_PLE_WARM_LOCK_MIB = EnvInt(1024)
    # ... and at most this many locked runs (each isolated locked page splits the mapping's VMA; vm.max_map_count)
    FLLIPER_QWEN4_PLE_WARM_LOCK_RUNS = EnvInt(8192)
    # the census thread: FORMHP-PLE-RESIDENT at boot and every N seconds; an unlocked cold mapping is re-populated there
    FLLIPER_QWEN4_PLE_RESIDENT_EVERY_S = EnvFloat(60.0)
    FLLIPER_QWEN4_PLE_RESIDENT_REPAIR = EnvBool(True)
    FLLIPER_QWEN4_PLE_PREFETCH = EnvBool(True)
    FLLIPER_QWEN4_PLE_PREFETCH_PROCS = EnvInt(4)
    FLLIPER_QWEN4_PLE_PREFETCH_THREADS = EnvInt(4)
    # formhp-pleahead-1027 PLE-AHEAD (qwen4_exp_ple_ahead.py): on a rank without the flip's first-chunk admission
    # (group D = Form B), a background thread reads the current chunk from its publish on, the next AHEAD_CHUNKS chunks
    # and the intake's first chunk into a ring of AHEAD_SLOTS page-locked slots, in pieces of AHEAD_PIECE_ROWS rows
    # (token order: the wavefront's range A first). FORMHP-PLE-WAIT names what the forward still waited.
    FLLIPER_QWEN4_PLE_AHEAD = EnvBool(True)
    FLLIPER_QWEN4_PLE_AHEAD_CHUNKS = EnvInt(2)
    FLLIPER_QWEN4_PLE_AHEAD_SLOTS = EnvInt(4)
    FLLIPER_QWEN4_PLE_AHEAD_PIECE_ROWS = EnvInt(16384)
    FLLIPER_QWEN4_PLE_AHEAD_ADMIT = EnvBool(True)
    # formhp-pleahead-1027 PLE-QD: the pread workers open the checkpoint files POSIX_FADV_RANDOM (no readahead around a
    # 160-320 B row) and announce a gather task's pages with POSIX_FADV_WILLNEED before their preads -- the NVMe then
    # sees the whole task as one deep queue instead of threads x 1 (formb101: 65536 cold rows 480-540 ms at QD 16)
    FLLIPER_QWEN4_PLE_PREAD_FADV_RANDOM = EnvBool(True)
    FLLIPER_QWEN4_PLE_PREAD_WILLNEED = EnvBool(True)
    # formhp-pledirect-1027 PLE-DIRECT: the
    # pread workers open the PLE table files O_DIRECT and read each row's aligned block through a per-thread bounce
    # buffer -- no table row enters the page cache (WILLNEED / FADV_RANDOM then do nothing). A filesystem that refuses
    # O_DIRECT falls back to buffered, named on stderr.
    FLLIPER_QWEN4_PLE_PREAD_DIRECT = EnvBool(True)
    # formhp-pledirect2-1027 PLE-NATIVE (qwen4_exp_ple_direct_reader.cpp, a port of basalt's PleReader, MIT): every pread
    # worker reads the table through a pool of NATIVE threads (QD threads per worker; 8 workers x 32 = basalt's 256),
    # pages deduplicated and scattered, plus a bounded set-associative row cache of ROW_CACHE_ROWS rows per worker
    # (262144 x 320 B = 80 MiB) -- no Python call per row. Built at first use with g++ into NATIVE_DIR (default
    # ~/.cache/torch_extensions/flliper_ple_direct, a persistent volume in the image); a build error is named once and
    # the Python O_DIRECT reader serves.
    FLLIPER_QWEN4_PLE_NATIVE = EnvBool(True)
    FLLIPER_QWEN4_PLE_NATIVE_QD = EnvInt(32)
    FLLIPER_QWEN4_PLE_ROW_CACHE_ROWS = EnvInt(262144)
    FLLIPER_QWEN4_PLE_NATIVE_DIR = EnvStr("")
    # formhp-plewake-1027 PLE-WAKE: the autonomous decode stage's round announcement is written into the pread workers'
    # pipes by a native host function on the GPU stream behind the mailbox copies (cuLaunchHostFunc) -- the workers
    # sleep on the pipe instead of polling the mailbox flag every 20 us (8 processes, up to 500 ms per round).
    FLLIPER_QWEN4_PLE_STREAM_WAKE = EnvBool(True)
    # formhp-plecpu-1027 PLE-CPU: the PLE-WAKE host function rides a SIDE stream behind an event recorded on the compute
    # stream (made once per process) instead of the compute stream itself -- the compute stream no longer stands until
    # the driver callback has written the ROUND message into the 8 workers' pipes. Off = the host function on the
    # compute stream as 8a0f2c6c3 shipped it.
    FLLIPER_QWEN4_PLE_WAKE_SIDE_STREAM = EnvBool(True)
    # fnFL2 H40 (checkpoint backend, qwen4_exp_ple_decode_pread.py): the
    # decode/verify-sized PLE gather takes its rows from a page-locked host
    # stage that pread worker PROCESSES fill between the draft and the verify
    # replay (the round's tokens are known then); a row whose staged id is not
    # its real id is read through HMM as before (bytes never depend on the
    # stage). BUDGET_MS bounds the host wait per round; rows not read by then
    # stay on the HMM path. LOG_EVERY rounds per PLE-DECODE-PREAD line. Off =
    # the captured kernel reads every row through HMM (the pre-H40 graph).
    FLLIPER_QWEN4_PLE_DECODE_PREAD = EnvBool(True)
    # LEISTUNGSSCHALTER: --profile nextflash defaults it ON per group (registry
    # group_switch_defaults, pdflip/form.py); this global default stays (27B).
    FLLIPER_QWEN4_PLE_DECODE_PREAD_PROCS = EnvInt(4)
    FLLIPER_QWEN4_PLE_DECODE_PREAD_THREADS = EnvInt(4)
    FLLIPER_QWEN4_PLE_DECODE_PREAD_BUDGET_MS = EnvFloat(8.0)
    FLLIPER_QWEN4_PLE_DECODE_PREAD_LOG_EVERY = EnvInt(32)
    # fnFL2 H69 (D, graphed verify rounds): the H40 stage is filled AFTER the
    # verify graph was launched instead of before it. The graph starts right
    # behind the draft; a one-warp gate kernel on the PLE prefetch stream
    # waits (bounded) for the host's "round staged" word while decoder layer
    # 0 runs on the forward stream, and the staged gather then reads the
    # stage (gate timed out: every row through HMM, bytes unchanged). Takes
    # the host's event wait + hash + pread (x168: gpu_gap_ple 1.7 ms per
    # round, all three cards idle) off the device's critical path. Off = the
    # H40 order and the H40 kernel, byte-identical.
    # LEISTUNGSSCHALTER: --profile nextflash defaults it ON per group (registry
    # group_switch_defaults, pdflip/form.py); this global default stays (27B).
    FLLIPER_PDFLIP_PLE_STAGE_BEHIND_REPLAY = EnvBool(False)
    # fnFL2 H73 (D, verify rounds): the pread WORKERS stage the round on their
    # own. The verify's windows are posted by the device into a mailbox of the
    # stage right behind the draft (D2H copy, then the round number into a
    # flag word, stream-ordered); the workers poll the flag, hash, pread their
    # share of the rows into the stage and publish one done word each; the
    # gate (H69, gated kernel) waits for every word. The scheduler thread
    # neither waits for the draft nor hashes nor preads (x172: ple_stage
    # 2.8-3.0 ms host, ple.wait 3.2-3.8 ms device per round), and the reads
    # start at the draft's end instead of after the verify replay returned.
    # Implies the gated kernel; supersedes BEHIND_REPLAY (no hook). Off = the
    # H40/H69 paths, byte-identical.
    # LEISTUNGSSCHALTER: --profile nextflash defaults it ON per group (registry
    # group_switch_defaults, pdflip/form.py); this global default stays (27B).
    FLLIPER_PDFLIP_PLE_STAGE_AUTONOMOUS = EnvBool(False)
    # fnFL2 H73 (with AUTONOMOUS): the NEXT round's first verify token is this
    # round's bonus -- after the accept its window [committed history | bonus]
    # is posted as well, and the workers read those rows (16 per request)
    # while the draft extend and the next draft run; the verify round then
    # keeps every row whose id is already staged. Off = only the verify post.
    # LEISTUNGSSCHALTER: --profile nextflash defaults it ON per group (registry
    # group_switch_defaults, pdflip/form.py); this global default stays (27B).
    FLLIPER_PDFLIP_PLE_STAGE_BONUS_EARLY = EnvBool(False)
    # fnFL2 H69b (Form A only, D's host): build the PLE n-gram table with the
    # full vocabulary (enable_tp=False), as F13 does for embed_tokens. Without
    # it the host holds the even TP=3 shard [0, V/3) of the n-gram ids and --
    # with the F12 reduce skipped and no worker holding the rest -- reads the
    # other two thirds (bigram heads 5-7, every trigram head) as zero rows
    # (x168: kernel_rows/rows 33.4 %). A correctness fix: it changes D's
    # numerics back to P's model and triples D's staged PLE rows per round
    # (21 -> 64 at bs 1). Off = the pre-H69b layout, byte-identical.
    # LEISTUNGSSCHALTER: --profile nextflash defaults it ON per group (registry
    # group_switch_defaults, pdflip/form.py); this global default stays (27B).
    FLLIPER_PDFLIP_FORM_A_PLE_FULL_VOCAB = EnvBool(False)
    # H68d (models/qwen4_exp_ple_fp8.py): how the PLE gathers read an fp8
    # (float8_e4m3fn) table -- the nvidia NVFP4 export's PLE is fp8, and Triton
    # refuses the fp8e4nv pointer below sm89 (NVFP4 slice smoke on a 3080:
    # "type fp8e4nv not supported in this architecture" at the first forward).
    # Grammar [smXX:]MODE[;...] with MODE native | exp2 | bits | ptx (the QSA
    # decoders of H65, bytes loaded as uint8); an arch group wins over a
    # generic one. Empty = native from sm90 on (the pre-H68d kernels; sm89
    # types fp8e4nv but cannot convert it to bf16), bits below. native below
    # sm90 and ptx below sm80 are refused by name. A bf16 table never reads it.
    FLLIPER_PDFLIP_PLE_FP8_DECODE = EnvStr("")
    # fnFL2 H43: the FIRST chunk's gather starts at the request's admission
    # (scheduler intake, or the front's hint while P still sleeps) into a third
    # shared slot, whenever the H32 ring is idle. Off = H32 alone. Never on
    # group D.
    FLLIPER_QWEN4_PLE_PREFETCH_ADMIT = EnvBool(True)
    # fnFL2 H43 (Weg-2 front): a BATCH arrival queued while P is not awake is
    # hinted to P (/pdflip/ple_prefetch_hint) so P's first-chunk PLE read runs
    # while P wakes. Off = P learns of the request at its leg 1 only.
    FLLIPER_PDFLIP_PLE_ADMIT_HINT = EnvBool(True)
    # H84 (Weg-2 front, live X): an r_D sample is D's own prefill time
    # (meta_info pdflip_prefill_s) over the uncached extent, and only from an
    # extent of at least this many tokens -- below it the fixed per-request
    # cost dominates (x177: 48-64 tokens took 0.87-1.23 s on D).
    FLLIPER_PDFLIP_X_RD_MIN_UNCACHED = EnvInt(2048)
    # H84 (Weg-2 front, X-SOLO): a request between the start X and the live X
    # goes to D only when nothing else arrives within this window and nothing
    # is in flight; otherwise it is routed with the start X (to P). NF D is
    # bs1, so a burst served serially on D would be slower than P's batch.
    FLLIPER_PDFLIP_X_SOLO_WINDOW_MS = EnvInt(250)
    # FRONT-X-MIT (15.10., NF boot 124245 report nf-core-dx-1015): the front's
    # decision X (+ what it priced) rides with the D-direct leg 2 in two request
    # headers and D's X gate (W31) checks the REALISED uncached extent against
    # min(static X, front X + one page) -- named refusal instead of a silent
    # compute between the front's X and the static 12288. Read on the front
    # (send) and on D (check). Off on either end = the static gate byte for byte.
    FLLIPER_PDFLIP_FRONT_X_CARRY = EnvBool(True)
    # X-SUM-PRICE on the arrival path: a D that is PREFILLING a
    # granted SHORT counts as busy for DECODE-COLLECT, and what it still has
    # to prefill is carried into the collected set's sum. Off = collect only
    # while D decodes (the sum of an arriving burst on an idle D is unpriced).
    FLLIPER_PDFLIP_ENABLE_DECODE_COLLECT_PREFILL_BUSY = EnvBool(True)
    # FLIPTIME-1023 (RULES R2): a short request D was granted
    # (D_NOW) prefills on D to its end BEFORE D quiesces for a D->P flip -- a flip verdict (R8/R4/R3/R6/R5) taken while such
    # a grant is open (granted, started or not, no first content yet) waits; once the kurz decodes, R4 decides again.
    # Boot 1023_140032: pdflip-20-119 (u=293, D_NOW 45,018) "unstarted" at the R8 FLIP_P, PARK-IMMEDIATE parked it,
    # its decode stood 49 s. 0 = the verdict as before (A/B only).
    FLLIPER_PDFLIP_R2_SHORT_GRANT_HOLD = EnvBool(True)
    # S49 D-EXTEND-BEACON (RULES v2 R6): every rank of group D records
    # in a mmap ring (<arena>/d_extend/D-pid<pid>.bin) the rids whose FIRST extend after their arrival began; the
    # the front's R6 only counts a granted D prefill into the set's S once D really computes it (granted-but-not-started
    # does not count, a big member waits its T_halb, R4). Read on D (write) and on the front (read). Off = no file,
    # R6 counts every granted, unfinished D prefill as before (pdflip/d_extend_beacon.py).
    FLLIPER_PDFLIP_D_EXTEND_BEACON = EnvBool(True)
    # NF-RC31-R6REST (21.10., expected R6 + R7 + R11): an R6 verdict over X stops the
    # running D prefill FIRST (abort now) and decides on the rest D really leaves for P -- the beacon's halt record of the
    # applied abort (pdflip/d_extend_beacon.py note_halt). S under X then: no flip (R7), the prefill goes back to D. Off = the
    # redirect is committed on the free read at the verdict (D may launch a chunk before the abort lands: live pdflip-6-401).
    FLLIPER_PDFLIP_R6_HALT_FIRST = EnvBool(True)
    # NF-RC31-R6REST review A1 (RULES R6/R7 +): on group D the abort of the running chunked prefill
    # (R6's stop) RETAINS what D computed -- the in-flight chunk lands and is inserted (is_insert=True, forced write-through),
    # like the park -- instead of upstream's discard (is_insert=False before the in-flight result). Off = upstream's discard;
    # the halt record then counts the tree-held prefix (scheduler._pdflip_halt_retain).
    FLLIPER_PDFLIP_D_HALT_RETAIN = EnvBool(True)
    # X_ROUTED_NEEDS_P (30.09., NF y4c ...dauer09300427 front):
    # a queued request needs P above the X it was ROUTED on, not only above the
    # live X. pdflip-22-37 / 22-38 (4447 / 4191 tokens) were routed LONG on the
    # X-SOLO band floor X_busy=4096 (D busy), but the ARRIVAL-SEAT step, the
    # park collect window and the immediate park asked needs_p() against the
    # live X 4964 -> no candidate, no verdict, no flip: D decoded one stream
    # with 5 free seats for 128 s (DP-WAIT hold_by=d-work) until it ended.
    # Off = needs_p() against the live X only, as before.
    FLLIPER_PDFLIP_ENABLE_X_ROUTED_NEEDS_P = EnvBool(True)
    # #49 rest (FS 26.09., desk/27b-frontspan2-0926 a561991382, inflight half
    # only: #49 itself runs unswitched in the unified tree since S7c): a D leg
    # 2 whose stream has delivered its first content event has PREFILLED its
    # whole prompt into D's radix -- the front credits that text for the rest
    # of the epoch at once, not only when the leg finishes. Closes the twin
    # gap (a Claude-Code turn's second request, +~155 tokens on the first,
    # arriving while the first decodes). Off = presence only at leg-2 finish.
    # RG 26.09.: a registry field (pdflip/form.py PREFIX_SWITCHES,
    # front_span_inflight): qwen27b on (dkr27brc10bar1agent09261821), nextflash
    # and no form off.
    FLLIPER_PDFLIP_FRONT_SPAN_INFLIGHT = EnvBool(_profile_default("FLLIPER_PDFLIP_FRONT_SPAN_INFLIGHT", False))
    # X-EXACT:
    # X holds EXACTLY for the pending tokens -- no 1.3*X band. On = the front
    # renders and tokenizes every /v1/messages, /v1/chat/completions and
    # /generate request with the group's own serving code, tokenizer and
    # template settings (read from its /get_server_info; pdflip/front_tokens.py)
    # and prices pending = tokens - the MEASURED cached-on-D token prefix; the
    # tokenizer runs in one worker thread, incremental per conversation
    # prefix. Every D leg 2 logs PDFLIP X-EXACT-ERR (priced vs realised). Off
    # = the chars/3 pricing byte for byte. Default per profile
    # (ModelProfile.front_exact_tokens: qwen27b on since the agent-load boot
    # w109290020 29.09., nextflash on since V1 27.09.); off without a form;
    # explicit wins (=0 turns the NF row off).
    FLLIPER_PDFLIP_FRONT_EXACT_TOKENS = EnvBool(_profile_default("FLLIPER_PDFLIP_FRONT_EXACT_TOKENS", False))
    # X-EXACT: longest wait for the count before the request is priced by the
    # chars/3 estimate instead (named: PDFLIP X-EXACT-FALLBACK reason=timeout).
    FLLIPER_PDFLIP_FRONT_EXACT_TIMEOUT_MS = EnvInt(3000)
    # PRICE-BARRIER (02.10., N5x ..._5ddc067a81_1002_162100: the SHORT
    # pdflip-0-1 was admitted to D 12 ms before its LONG sibling pdflip-0-2's verdict --
    # both released by the same BOOT-START HOLD -- and was parked after its first
    # extend for the whole P phase, wall 19.1 s; agent load 01./02.10.: ~1 per 1000
    # arrivals). A SHORT that D would admit now waits for the verdicts of the
    # arrivals still being priced beside it whose chars/3 estimate is a LONG
    # candidate (> X/2); one goes LONG -> the SHORT joins P's batch with it (no D
    # extend, no park); none does -> D as before, having lost at most their count
    # time (bounded by FLLIPER_PDFLIP_FRONT_EXACT_TIMEOUT_MS). Marker 'PDFLIP
    # PRICE-BARRIER'. 0 = the SHORT takes its D seat at once, as before.
    FLLIPER_PDFLIP_PRICE_BARRIER = EnvBool(True)
    # PARK-NO-DWELL (an arriving request is prefilled AT ONCE, no
    # grace for running decodes; N6d ..._ec4d492f58 epoch 4: 'PDFLIP
    # PARK-IMMEDIATE-DWELL awake_ms=310 min_dwell_ms=1974 floor_ms=2000' held the
    # LONG pdflip-4-6 142 ms until D's 2-token SHORT had finished): the immediate
    # park of D's running decodes for a queued request over X fires at once --
    # no K7 min-dwell, no park-cycle/decode dwell, no collect window, no fairness
    # floor -- and the D->P MIN-DWELL after that park does not hold either.
    # Marker 'PDFLIP PARK-NO-DWELL'. 0 = the dwell rules as before.
    FLLIPER_PDFLIP_PARK_NO_DWELL = EnvBool(True)
    # EARLY-FLIP (02.10., binding flip time = last D token -> first P chunk; N6d:
    # arrival -> verdict 194-224 ms = X-EXACT count 100-130 + PROBE-FAST ~100, all
    # of it before the flip could begin): with D IDLE (nothing running, no
    # hand-off, nothing prefilled waiting, empty queue) an arrival whose chars/3
    # uncached price is >= FLLIPER_PDFLIP_EARLY_FLIP_X_FACTOR x X begins the D->P flip
    # at once -- drain and D quiesce run beside the count and the store probe --
    # and the flip awaits the verdict before its first sleep RPC (sleep-kv): LONG
    # (and economics + MIN-DWELL say flip) -> it goes on; anything else -> ABORT,
    # D stays awake and serves (its quiesce flushed the radix; the prefix comes
    # back from L2). Measured 01./02.10.: 2x catches 597 of 1063 LONGs, 7 of 604
    # early begins end SHORT (1.2 %). Markers 'PDFLIP-EARLY-FLIP begin|go|abort'.
    # 0 = the flip waits for the verdict, as before.
    FLLIPER_PDFLIP_EARLY_FLIP = EnvBool(True)
    FLLIPER_PDFLIP_EARLY_FLIP_X_FACTOR = EnvFloat(2.0)
    # DECODE-COLLECT (both models):
    # while D decodes, every arriving prefill (SHORT
    # and P-bound alike) is held for this many seconds from the first one; D
    # decodes on. At the end the collected set goes as a whole: summed
    # uncached <= X and nothing P-only -> D, else the D->P flip and P takes
    # all of it. D not decoding (or it stops decoding inside the window) ->
    # at once, as before. While a window holds it wins over PARK-NO-DWELL,
    # PBOUND-FLIP-NOW, the ARRIVAL-SEAT flip_now and the SHORT seat on D.
    # Marker 'PDFLIP DECODE-COLLECT hold|dcheck|release'. 0 = the old path, byte
    # for byte (whatever D_CHECK_S says).
    # EXPECTED v2 (17.10.): DEPRECATED, default 0 = the old window is OFF and nothing reads it any more -- the set
    # scheduler (FLLIPER_PDFLIP_HALF_X_FRAC / FLLIPER_PDFLIP_HALF_FLIP_S below) replaced the 7.5 s / 15 s timers and the epoch
    # rule (R7). Kept so a profile that still names it parses.
    FLLIPER_PDFLIP_DECODE_COLLECT_WINDOW_S = EnvFloat(0.0)
    # DECODE-COLLECT D-CHECK:
    # at this many seconds into the window a set whose summed uncached
    # is <= X (and nothing P-only) goes to D at once; else it collects on to
    # WINDOW_S and then flips,
    # P takes all of it. 0 or >= WINDOW_S = no intermediate
    # check (the window routes the set by its amount).
    FLLIPER_PDFLIP_DECODE_COLLECT_D_CHECK_S = EnvFloat(7.5)
    # DECODE-COLLECT SEAT GATE (no prefill on P while D has
    # no room for it; filling prefills for free seats stay allowed): in the
    # ARRIVAL-SEAT branch the collect window's route P flips only while D has a
    # free seat after the flip back, and the P phase then dispatches at most
    # that many requests (oldest first). No free seat: the set keeps waiting;
    # AGE PLAN's displacement plan, else the ARRIVAL-SEAT wait bound (parks the
    # youngest running decode), frees one. Without ARRIVAL_SEAT (the 27B
    # classic path) the switch is never read. Marker 'PDFLIP DECODE-COLLECT
    # seat-gate'. 0 = route P flips at once, as before.
    FLLIPER_PDFLIP_DECODE_COLLECT_SEAT_GATE = EnvBool(True)
    # S56 D-MATCH-PROBE
    # (pdflip/d_match_probe.py): the arrival is priced from group D's EXACT numbers -- D tokenizes the prompt as its
    # POST will be, TP0 reads the tree read-only (device + host tier), the front asks the shared store with D's ids.
    # Default ON (new features on). S56r A1: a failed probe is named (PDFLIP D-PROBE-FAILED attempt=k) and
    # ASKED AGAIN -- never the front's own count; no exact number by the deadline = PDFLIP D-PROBE-UNPRICED: nothing
    # is classified, D's own admission measures the request (X-GATE W31 / W123 requeue with D's extent).
    FLLIPER_PDFLIP_D_MATCH_PROBE = EnvBool(True)
    # S56: the longest wait for ONE probe answer (ms); the store probe after it gets its own budget
    FLLIPER_PDFLIP_D_MATCH_PROBE_TIMEOUT_MS = EnvInt(8000)
    # S56r A1: the deadline for an exact D number, from the first probe POST (ms) -- retries run inside it
    FLLIPER_PDFLIP_D_MATCH_PROBE_DEADLINE_MS = EnvInt(16000)
    # S56r A1: the pause before a failed probe is asked again (ms)
    FLLIPER_PDFLIP_D_MATCH_PROBE_RETRY_MS = EnvInt(250)
    # EZ-S1 (plan nf-entscheidungszentrale-plan-1019): the arrival is classified on an EXACT
    # number only. No exact fresh u_d: u_p (P's store view) may only say "kurz" (u_p < halbX, D has the same store plus its
    # radix: u_d <= u_p); everything else is MEASURE_ON_D -- D measures and refuses what is not kurz with its exact extent
    # (the front hands D the measuring barrier halbX - 1). Media n is n_est (display), never exact; carrier_est is not set
    # from n_est. Default ON (new features on); off = the rc17 classification of an unpriced arrival.
    FLLIPER_PDFLIP_EXACT_CLASS = EnvBool(True)
    # EZ-S2a (plan nf-entscheidungszentrale-plan-1019, EXPECTED R1-R9, R11): ONE decision for the set/controller core --
    # ``phase_policy.decide(kind="set")``: one X per member (x_own), S from the members' own u, p_only only by R9, a kurz
    # member never in a set, the queue-sum second set and FLIP-ECONOMICS / VISION-FLIP-URGENT / _set_flip_foreseeable no
    # longer verdicts, the S49 hold inside the verdict. Default ON (new features on); off = the S1 code, which
    # stays reachable until S4.
    FLLIPER_PDFLIP_DECIDER = EnvBool(True)
    # EZ-S1 (plan A10): a background /server_info read of D's free KV at the end of every P->D flip and every this-many ms
    # while D is awake (never awaited in a tick, one in flight); 0 = off. Default ON.
    FLLIPER_PDFLIP_KV_REFRESH_MS = EnvInt(250)
    # EZ-S1 (plan A10): a KV / seat reading older than this (ms) counts as NOT PRESENT (kv=absent in the decision record),
    # never as a number. 1000 = the age the ARRIVAL-SEAT test has always accepted as "a reading".
    FLLIPER_PDFLIP_KV_FRESH_MS = EnvInt(1000)
    # S63 F1: a set verdict that flips
    # or assigns P (FLIP_P / PARK_NO_SEAT / REROUTE_P, also the queue-sum verdict) stands only on D's CURRENT numbers:
    # members whose probe answer is older than _FRESH_MS are probed again (D's tree read-only + the store, one
    # bundled round) and the verdict is made again on the new numbers. Default ON (new features on).
    FLLIPER_PDFLIP_SET_REPROBE = EnvBool(True)
    # S63 F1: a probe answer at most this old (ms) IS the number at the verdict -- a re-probe could not be younger (it
    # costs at least one D intake round); a burst's arrival probes flip at once (R3), unchanged
    FLLIPER_PDFLIP_SET_REPROBE_FRESH_MS = EnvInt(500)
    # S63 F2 TOK-AHEAD (pdflip/tok_ahead.py): one tokenization per group and request -- D's leg takes the D probe's
    # tokenization of its media prompt, P's leg takes the tokenization P's tokenizer ran AHEAD at the arrival (posted
    # by the front while D is awake, P's tokenizer idle: rc15 pdflip-12-340 spent 8.7 s in P's image processor inside
    # the flip). Identity = digest of text, ids and every media datum; a mismatch is named and tokenizes as before.
    # Default ON (new features on).
    FLLIPER_PDFLIP_TOK_AHEAD = EnvBool(True)
    # S63 F2: entries kept per tokenizer process (each holds one prompt's ids and processed media items)
    FLLIPER_PDFLIP_TOK_AHEAD_ENTRIES = EnvInt(8)
    # S63 F2: an entry no leg took within this many seconds is dropped
    FLLIPER_PDFLIP_TOK_AHEAD_TTL_S = EnvFloat(120.0)
    # S63r review: host-RAM cap of the entries per tokenizer process (MiB; oldest out, an entry larger than the cap is
    # not kept). P's entries hold the processed pixels (~19 KB per image token in fp32: 5 images / 20k image tokens
    # ~ 380 MB) and live through the flip's host-memory storm; a tower-less D caches no pixels at all. 0 = no byte cap.
    FLLIPER_PDFLIP_TOK_AHEAD_MAX_MIB = EnvInt(1024)
    # PARK-RETRACT-SPLIT (02.10., y7y FLIPCYCLE stage=park retract 34-277 ms):
    # one 'PDFLIP-PARK-RETRACT-SPLIT' line per flip park splits the retract phase
    # into each request's cache_finished_req, the write_backup calls inside it
    # and their cache_controller.write -- wall clock only, no device sync, the
    # wrappers live for the retract alone. 0 = the park as before.
    FLLIPER_PDFLIP_PARK_RETRACT_SPLIT = EnvBool(True)
    # PBOUND-FLIP-NOW (y8a
    # pdflip-10-22: an image request, P-only by the vision rule, waited 229 s on
    # 'ARRIVAL-SEAT verdict=wait_seat why=kv' while 17 younger requests were
    # admitted to D): under ARRIVAL-SEAT the oldest queued request that needs P
    # flips D->P at once -- no D seat/KV test (P prefills it; D's seat is the
    # P->D re-admission's business), no K7/MIN-DWELL hold -- and no younger
    # request is admitted to D past it. Marker 'PBOUND-FLIP-NOW' /
    # 'PBOUND-STALL'. 0 = the seat/KV verdict as before.
    FLLIPER_PDFLIP_PBOUND_FLIP_NOW = EnvBool(True)
    # SET SCHEDULER (RULES v2 R3):
    # T_halb, the half flip time in seconds -- how long a halb/big request waits for company while D decodes.
    # Never computed, only reported against the measured p90s (HALF-FLIP-CHECK, R10). 0 = no wait (decide at once).
    # 1.5 = half of p90 D->P 1.0 s + P->D 1.9 s (27B, 30 flips each way); 4.5 was half of nine seconds there and back.
    FLLIPER_PDFLIP_HALF_FLIP_S = EnvFloat(1.5)
    # SET SCHEDULER (RULES v2 section 2): F_halb, halbX = F_halb x X(depth). A request with halbX <= uncached < X is
    # "half" (collects, R3); below it is "short" (D at once, R2).
    FLLIPER_PDFLIP_HALF_X_FRAC = EnvFloat(0.5)
    # MIXED-D (S32): on the Weg-2 D group a SHORT prefill batch
    # (summed uncached u < halbX = F_halb x X (expected R2), nothing chunked) is folded together with the running decodes into ONE
    # MIXED forward instead of halting them; every running spec row degrades to a plain 1-token extend of its pending bonus token
    # (fLLiper PR #36933 mechanism), drafting resumes the next decode step. Big prefills (R3 set after the timer, R6 rest, any chunk
    # of a chunked request) are never mixed. New feature -> default ON; 0 = the old halt-the-decodes path, byte for byte.
    FLLIPER_PDFLIP_MIXED_D_SHORT = EnvBool(True)
    # MIXED-D SHORT-CHUNKED (S50): a request D
    # CHUNKS is still a SHORT D prefill when its whole uncached amount at its first D chunk (seqlen - prefix) lies under the
    # front's halbX (EXPECTED R2) -- D's chunk budget (512..2240 on rc13) split such requests, and the lifetime chunk stamp then
    # kept every chunk unmixed (rc13 D log: 44 of 57 chunk forwards with running decodes belonged to requests under halbX).
    # A request whose total is >= halbX stays BIG: none of its chunks mixes (R3 timer end, R6 rest), as before.
    # New feature -> default ON; 0 = any chunked request blocks the mix (S32 form), byte for byte.
    FLLIPER_PDFLIP_MIXED_D_SHORT_CHUNKED = EnvBool(True)
    # MIXED-D CENSUS (S50): every this many gate decisions one line "MIXED-D CENSUS" with the mixed share and the refusal
    # reasons (big_chunk / no_halfx / u_ge_halfx / e2_handoff / local_block / group_veto). 0 = no census line.
    FLLIPER_PDFLIP_MIXED_D_CENSUS_N = EnvInt(64)
    # W3-FORMA (h16q review A3): pages one FORMA-REQUEST may hand to the SYNCHRONOUS L3 write on D's TP0 scheduler
    # thread before the broadcast the workers wait at (128 x 768 KiB ~ 96 MB). A node larger than what is left is
    # passed over and counted (over_cap_nodes=). 0 = no bound (as on 1c337d79a3).
    FLLIPER_PDFLIP_W3_FORMA_SPILL_MAX_PAGES = EnvInt(128)
    # X-EXACT: tokenizer path override (tests, or a front without a group
    # reachable); empty = the group's own server_args.tokenizer_path.
    FLLIPER_PDFLIP_FRONT_TOKENIZER_PATH = EnvStr("")
    # FRONT-PREWARM (NF y7y, pdflip-0-1 'X-EXACT-HOLD waited_ms=4594';
    # every NF boot of 02.10. held its first arrivals 3.7-7.6 s, 27B N6i 8.5 s:
    # the front was up 3 s after group D, its tokenizer stack ~8 s later):
    # /pdflip/state reports ``state=warming`` until the X-EXACT load ended (the
    # tokenizer stack ready AND the L3 presence probe opened) or
    # X_EXACT_HOLD_MAX_S since the front's start passed, so a host that waits
    # for ``serving`` sends its first request into a warm front. The load also
    # ends with one dummy render + encode per chat path (the first count took
    # 142 ms for 25 tokens, a warm one 10 ms for 2711). The front's own state,
    # its /health and every route decision are unchanged; a client that does
    # not wait is held exactly as before. 0 = serving at once, no warm render.
    FLLIPER_PDFLIP_FRONT_TOKENIZER_PREWARM = EnvBool(True)
    # FRONT-SEND-IDS-1007 (Hebel 2b): a text-only /v1/chat/completions leg that
    # D prefills itself carries the front's exact X-EXACT ids as input_ids, so
    # D neither renders nor encodes it -- only when every segment of the render
    # passed the decode/encode round trip (pdflip/front_tokens.send_ids_eligible).
    # Enable only after the FRONT-IDS / D-IDS shadow lines matched on the metal.
    # TITO 22.10. (pdflip/front_tito.py): the shadow lines matched 494/494 on NF
    # rc32 and the carrier is ALWAYS ON for /v1/chat/completions and
    # /v1/messages, on every leg (P's leg 1, D's leg 2, D's probe) --
    # no off switch, guarded per request (send_ids_why). This name is NOT READ
    # any more; it stays declared only so the profile catalog keeps its entry.
    FLLIPER_ENABLE_PDFLIP_FRONT_SEND_IDS = EnvBool(True)
    # MM-PERSIST-1002 (y7t pdflip-10-10: the first image after a restart was
    # priced by chars/3, routed LONG and flipped D->P for 23 new tokens, the
    # image KV in the persistent L3 store): the front keeps the learned image
    # token counts and the store anchors of image prompts in
    # <store dir>/PDFLIP_FRONT_MM.json and reloads them at start. Off = the
    # RAM-only table of the boot, as before.
    FLLIPER_PDFLIP_ENABLE_FRONT_MM_PERSIST = EnvBool(True)
    # VISION-LOAD-WARM-1002: an image arrival warms the host cache (ZFS ARC)
    # with the tower's checkpoint extent in a front thread (during the D->P
    # flip, before the prefill); P's PP0 stage reads each chunk from that cache
    # when it holds it whole (RWF_NOWAIT), else O_DIRECT as before. Off = the
    # pure O_DIRECT read.
    FLLIPER_PDFLIP_ENABLE_VISION_LOAD_WARM = EnvBool(True)
    # VISION-GC-SKIP-1002: the vision stage's teardown skips the full
    # gc.collect (389-448 ms of the 398-459 ms teardown on y7o/y7t) when
    # every tensor of the stripped tower is already dead (weak references);
    # one alive, or a failed stage, still collects. Off = always collect.
    FLLIPER_PDFLIP_ENABLE_VISION_GC_SKIP = EnvBool(True)
    # RG 26.09.: the told/twin prefix switches as registry fields (pdflip/form.py
    # PREFIX_SWITCHES; their readers in managers/pdflip_store_told.py,
    # pdflip/p_twin_defer.py and managers/pdflip_told_fallback.py take the same
    # default through form.prefix_switch_armed). qwen27b on (TK, PX2, TW;
    # metal dkr27brc10bar1agent09261821), PF off everywhere (unproven);
    # nextflash and no form off. FLLIPER_PDFLIP_TOLD_ABSOLUTE follows TREE_KEY.
    FLLIPER_PDFLIP_TOLD_PROBE_TREE_KEY = EnvBool(_profile_default("FLLIPER_PDFLIP_TOLD_PROBE_TREE_KEY", False))
    FLLIPER_PDFLIP_TOLD_PACED = EnvBool(_profile_default("FLLIPER_PDFLIP_TOLD_PACED", False))
    # PP0 admits a paced told without waiting out its window when
    # nothing is in pipeline flight (managers/pdflip_store_told.pipeline_idle).
    # 1 = the window always runs, as before.
    FLLIPER_PDFLIP_DISABLE_TOLD_PACE_IDLE_SKIP = EnvBool(False)
    FLLIPER_PDFLIP_P_TWIN_DEFER = EnvBool(_profile_default("FLLIPER_PDFLIP_P_TWIN_DEFER", False))
    FLLIPER_PDFLIP_TOLD_GROUP_FALLBACK = EnvBool(_profile_default("FLLIPER_PDFLIP_TOLD_GROUP_FALLBACK", False))
    # S50 TOLD-ACK-EARLY (managers/pdflip_told_ack_early.py): a P follower reports a store read that ended inside its
    # model forward from that forward (a worker, woken by the read thread, runs the unchanged follower_pump while the
    # scheduler thread is inside the forward and holds no tree/told state) instead of at the next pass boundary --
    # S48 class 1 (pdflip-8-123: acks 2.5 s late, PP0's admission behind its commit block). Only on a follower running
    # the PF ack stream. New feature -> default ON; 0 = the pump only at pass boundaries, byte for byte.
    FLLIPER_PDFLIP_TOLD_ACK_EARLY = EnvBool(True)
    # formhp-a2-rest-1108: the early-ack worker parks on a PURE Event.wait() (woken only by poke() / the forward
    # window opening / stop()). The old form re-checked every 1 s through wait(timeout=1.0): ~60 idle wakes per
    # minute per follower process for a state every setter already announces. 0 = the old 1 s fallback cadence.
    FLLIPER_PDFLIP_TOLD_ACK_EARLY_EVENTS = EnvBool(True)
    # S53 L2-READ-AHEAD (pdflip/l2_read_ahead.py): the queue head the front's pool plan (H91c) holds while P is awake
    # is hinted to P, and PP0 fills its stored prefix (KV + QSA index pages of the store span) from L3 into the shared
    # arena once the running prefill has at most LEAD tokens left -- no reference, no room wait, one successor. The
    # request switch on P then reads L2 (~0.2 s) instead of the disk (2.4-3.0 s on rc14, pdflip-0-22). Front and P.
    # New feature -> default ON; 0 = no hint sent, a hint ignored, byte for byte.
    FLLIPER_PDFLIP_L2_READ_AHEAD = EnvBool(True)
    # S53: prefill tokens PP0 may still have left when the read-ahead starts (0 = two chunks, 2 * chunked_prefill_size)
    FLLIPER_PDFLIP_L2_READ_AHEAD_LEAD_TOKENS = EnvInt(0)
    # S55 P-POOL-FROM-P (phase_policy.resolve_p_pool_tokens): the front's H91c overlap budget is P's REALISED KV pool,
    # read once off P's /get_server_info (max_total_num_tokens, min-reduced across P's ranks) instead of the constant
    # 262144 -- a written --p-pool-tokens is kept but clamped to it. With a P pool that holds two legs, PP0 starts the
    # successor while PP1/PP2 finish the predecessor (rc14 epoch 1: 24.2 s output_commit drain). Front only.
    # New feature -> default ON; 0 = the configured value alone, byte for byte.
    FLLIPER_PDFLIP_P_POOL_FROM_P = EnvBool(True)
    # S69 OUTPUT-RELAY-NOW (scheduler_pp_mixin._pp_relay_output_now): a non-last PP rank on the contiguous ring
    # forwards a received output at the end of the pass that received it, not inside the NEXT pass's output commit
    # behind that pass's launch (rc16: PP0 had pdflip-30-41's output at .702, PP1 got it 1909 ms later,
    # behind PP0's 1787 ms launch; PP1 sat in the receive with its next proxy on the wire). Wire order unchanged,
    # the join of the send filed one lap later = the old join lap. Not on the last rank, the gapped wire (it has
    # its own lag removal), XPU, or pp_async_batch_depth > 0.
    # New feature -> default ON; 0 = the one-pass relay, byte for byte.
    FLLIPER_PP_OUTPUT_RELAY_NOW = EnvBool(True)
    # Prefix trace (IN 26.09., pdflip/prefix_trace.py): every prefix miss of an
    # agent-load boot gets a token receipt -- one #1420 WALK-STOP line per
    # (rid, stop depth) whose unmatched rest is >= the minimum below, full
    # rids and no 8/256 sampling in *, #1442 REG and #1040 EXTENT
    # unsampled, #1469 EVICT / #1427 ARENA-DROP uncapped with parent node and
    # page/slot keys. Never a line on the decode round path. Off = the
    # sampled instruments exactly as before.
    FLLIPER_PDFLIP_PREFIX_TRACE = EnvBool(False)
    FLLIPER_PDFLIP_PREFIX_TRACE_MIN_TOKENS = EnvInt(1024)
    # UNIFY S7 (27B RC7-X, 7f81f09daf/e28c450a0d/0e8faa7178): the front half of
    # the 27B busy/idle split beyond the shared X-SOLO band -- a band request
    # the singleton rule sent to P is marked deferred and served on D by the
    # idle re-grant once D is idle and quiet (no flip for it meanwhile); the
    # SHORT drain (--d-short-drain-tokens) is capped at X_busy while D decodes;
    # an X_busy overrun is counted. Default per profile (pdflip/form.py
    # ModelProfile.x_split): qwen27b on (the 27B line's form), nextflash off
    # (9e36e2185a: D bs1, min-work 4096); off without a form.
    FLLIPER_PDFLIP_X_IDLE_REGRANT = EnvBool(_profile_default("FLLIPER_PDFLIP_X_IDLE_REGRANT", False))
    # UNIFY S7 (27B xsn437 3453cc7766 / RC2-final B e34b90ffe8): the store-short
    # tail -- a short store read re-reads its tail below the prefetch threshold,
    # a standstill within X recomputes instead of W88 503, a remainder within X
    # settles at the wake. Default per profile (ModelProfile.store_short_tail):
    # qwen27b on (the 27B line's code default), nextflash off; on without a
    # form. The scheduler keeps the 27B parse of an explicit value
    # (0/false/no/off = off, anything else on); this entry carries the default.
    FLLIPER_PDFLIP_STORE_SHORT_TAIL = EnvBool(_profile_default("FLLIPER_PDFLIP_STORE_SHORT_TAIL", True))
    # UNIFY S7/S8 (27B 34965fc3fa, mamba_anchor=grid4096): group P's anchor
    # spacing and per-path cap. The readers are mem_cache/mamba_ckpt_utils
    # (pdflip_anchor_interval / pdflip_max_states_per_path, per-node path, cached per
    # form); these entries carry the profile default (qwen27b 4096 / 4, the 27B
    # arm's values; nextflash 0 = off). An explicit value always wins.
    FLLIPER_PDFLIP_MAMBA_ANCHOR_INTERVAL = EnvInt(_profile_default("FLLIPER_PDFLIP_MAMBA_ANCHOR_INTERVAL", 0))
    FLLIPER_PDFLIP_MAMBA_MAX_STATES_PER_PATH = EnvInt(_profile_default("FLLIPER_PDFLIP_MAMBA_MAX_STATES_PER_PATH", 0))
    # ankerlimit-1110 (Form B / group D): the per-path cap above also binds group D (unset: 2 on Form B, 0 = off) -- the newest round-end anchor and its
    # backup, the youngest earlier round-end anchor at least this many tokens before it (unset: 4096 on Form B, 0 = no distance); every other anchor of
    # the path loses device, L2 and L3 copies. Readers: mem_cache/mamba_ckpt_utils (pdflip_max_states_per_path / pdflip_min_anchor_gap).
    FLLIPER_PDFLIP_MAMBA_MIN_ANCHOR_GAP = EnvInt(4096)
    # formhp-kvfree-1112: a store-backed (l3_present) leaf with an unsecured device anchor leaves the device through the L3 drop only AFTER its anchor was copied
    # (K15 save, anchor-only: S25) instead of asking for a whole-KV arena claim and being UD-dropped with its anchor. 0 = the old protected route.
    FLLIPER_PDFLIP_L3_DROP_ANCHOR_SAVE = EnvBool(True)
    # formhp-kvfree-1112: the free-room keeper holds a leaf whose backup would have to make arena room (the admission pass makes it). 0 = the old keeper.
    FLLIPER_FORMHP_KVFREE_ROOM_HOLD = EnvBool(True)
    # UNIFY S7/S8 (NF fnFL2x76 c8e26de17d): exact bigram anchor keying -- the
    # retention key takes one more token so node units == tokens the recurrent
    # state consumed. Default per profile (ModelProfile.bigram_anchor_exact):
    # nextflash on (its metal), qwen27b off (upstream keying, the 27B metal);
    # on without a form (the NF code default).
    FLLIPER_PDFLIP_BIGRAM_ANCHOR_EXACT = EnvBool(_profile_default("FLLIPER_PDFLIP_BIGRAM_ANCHOR_EXACT", True))
    # HANDBACK N-1 claim (27B fe5c55041b, gated RELEASE-HEAD 1002): D claims N
    # raw tokens on an exact bigram tree. Profile row ``handback_claim_n``
    # (qwen27b on, nextflash off); on without a form (the 27B line's claim --
    # NF always runs with its form, whose row turns it off).
    FLLIPER_PDFLIP_HANDBACK_CLAIM_N = EnvBool(_profile_default("FLLIPER_PDFLIP_HANDBACK_CLAIM_N", True))
    # #49 (27B 196f6a8f57, S7c) behind a switch -- NF P49 c1988ff84f: agent
    # turns priced so that a short tail on a prefix D already holds stays on D.
    # On = (A) request_text renders tools FIRST (the Qwen3.8/Flash-Next template
    # order), (B) a 200 D serve records prompt_tokens as held for that epoch
    # while D is awake and serving, (C) a credited prefix is priced by its
    # measured prompt_tokens, only the unmatched tail by chars/3. The law is
    # unchanged: an uncached rest above X still routes LONG. Off = the pre-#49
    # pricing (NF rc2.1l + H100). Default per profile (pdflip/form.py
    # ModelProfile.agent_span): qwen27b on (its line ran #49
    # unswitched since RC9), nextflash on since X-CREDIT-1002 (02.10., NF line:
    # a finished D leg 2 credits its own end anchor); off without a form.
    FLLIPER_PDFLIP_ENABLE_AGENT_SPAN = EnvBool(_profile_default("FLLIPER_PDFLIP_ENABLE_AGENT_SPAN", False))
    # PREFILL-EINBRUCH-0929 K1 (Weg-2 front, X-EXACT): at the first content of
    # an after_p leg 2 -- P's publish is complete, D resumed from it -- the
    # prompt's END-ANCHOR (page floor of P's prompt_tokens) is recorded as a
    # store presence, so a follow-up turn on that prefix prices its real rest
    # and stays on D. Line 'PDFLIP P-ANCHOR-PRESENCE'. Off = no record (
    # P's leg 1 feeds no presence); A/B against the W50-REROUTE count.
    # Default per profile (ModelProfile.p_anchor_presence, SCHALTER-HALBPORT
    # 1002): nextflash on (built on NF z30u evidence, a59c95ae36); off for
    # qwen27b on this tree and without a form.
    FLLIPER_PDFLIP_ENABLE_P_ANCHOR_PRESENCE = EnvBool(
        _profile_default("FLLIPER_PDFLIP_ENABLE_P_ANCHOR_PRESENCE", False))
    # Q-711 SHORT-KEPT-BOUND (INT8 y8vb 03.10.): a SHORT kept for D waits in the
    # front's _ready_for_d, which no flip trigger reads (they read only the batch
    # queue) -- it had no upper bound (137 s and 152 s, p90 137 s against 1 s on
    # y8va). Past this many seconds in D's admission line WITHOUT a free seat it
    # moves to P's queue (_to_p_batch, arrival order) and the existing flip path
    # takes it. Profile row ``short_kept_max_wait_s`` (qwen27b 30 s, nextflash
    # 0); 0 = off, byte-identical (also the value without a form). Not read in
    # the dual layout.
    FLLIPER_PDFLIP_SHORT_KEPT_MAX_WAIT_S = EnvFloat(_profile_default("FLLIPER_PDFLIP_SHORT_KEPT_MAX_WAIT_S", 0.0))
    # RPC-STALL-WATCHDOG (30.09., hauenh P->D epoch 6: D TP0 silent 6 s inside the wake RPC):
    # faulthandler's C watchdog writes every thread's stack into its own file per rank when a sleep
    # (release) or wake (resume) RPC outlives this many seconds (pdflip/rpc_stall_watchdog.py). A normal
    # leg is 1.5-2.3 s; 0 = off. Costs nothing while nothing hangs.
    FLLIPER_PDFLIP_RPC_STALL_WATCHDOG_S = EnvFloat(3.0)
    # HOLD-RELEASE-AFTER-REPLY (30.09., z30y8 epoch 26: the hold release inside the kv resume RPC
    # took 15 s on TP0 -- TP1/TP2 waited in its hicache collective -- and the whole P->D flip with it).
    # On: the resume only marks the release due; it runs right after the resume's reply is sent, at
    # the same point of the same intake list on every rank. 0 = the old in-RPC release (A/B arm).
    FLLIPER_PDFLIP_HOLD_RELEASE_AFTER_REPLY = EnvBool(True)
    # #49 L2 (30.09., desk/27b-front-span-49-0930): at a D->P flip done (D's sleep leg published its tree
    # and joined the store queue) the texts D served in the ending epochs become store presences at D's own
    # #59 pdflip_resumable_depth, never the prompt (front_tokens.TokenSpans.promote_published). Front only;
    # default off until the first 27B flip boot proves it.
    FLLIPER_PDFLIP_ENABLE_D_EPOCH_PUBLISH_PRESENCE = EnvBool(False)
    # #49 L3 (30.09.): with the P-anchor presence witness, also credit the INNER mamba anchors P's
    # prefill donated (P's leg-1 sglext/meta_info pdflip_anchor_depths) -- the deepest one on a later
    # text's shared path. Front only, and only under --dual-layout: the flip form RELEASES inner anchors
    # at P's reset (FLLIPER_PDFLIP_MAMBA_INNER_ANCHOR_RELEASE, grid4096), so crediting them there would
    # over-credit. Default off.
    FLLIPER_PDFLIP_ENABLE_INNER_ANCHOR_PRESENCE = EnvBool(False)
    # X-CREDIT-INFLIGHT-1002 (Weg-2 front, X-EXACT): at the first content of
    # ANY D leg 2 (after_p, d_direct, d_single, a drained SHORT) the prompt's
    # page-floor anchor is recorded as a D presence of that in-flight leg
    # (presence_src=d_inflight), so a follow-up turn priced while its
    # predecessor still decodes on D is credited with it. Replaced by the
    # finish reading, capped by the #59b park depth, retracted when the leg
    # ends without one and by ANCHOR-LOST. Line 'PDFLIP PRESENCE-INFLIGHT'.
    # Off = no record (the 5b46b8842e price).
    FLLIPER_PDFLIP_ENABLE_D_INFLIGHT_PRESENCE = EnvBool(True)
    # The page grain of that end anchor (the store page, ArenaMHAHostPool).
    FLLIPER_PDFLIP_FRONT_ANCHOR_PAGE = EnvInt(64)
    # H102 (Weg-2 front): a per-request watcher sees the client's connection
    # close and cancels the work behind it -- dequeued while queued, aborted
    # on P (/abort_request, the intake-stall path) during leg 1, dropped
    # before D, a D-parked request aborted on D. One line PDFLIP-CLIENT-GONE
    # per request. Off = a dead client's leg 1 runs to its end (pre-H102).
    FLLIPER_PDFLIP_ENABLE_CLIENT_GONE_ABORT = EnvBool(True)
    FLLIPER_PREFETCH_BLOCK_SIZE_MB = EnvInt(16)
    # Weight loader: read safetensors tensors with pread() instead of mmap
    # page faults (ZFS: ~0.5 GB/s per rank through mmap, ~3 GB/s through
    # read(); fn1v/fn1w 2026-09-16), and let the model veto tensors before
    # they are read (weight_name_needed: PLE shards the checkpoint backend
    # only maps, experts and layers other ranks own).
    FLLIPER_WEIGHT_LOADER_PREAD = EnvBool(False)
    # NF-Bootzeit H2 (28.09.): group D does not read the expert rows group P
    # already published in the shared expert store (sentinel), and does not
    # rewrite them -- only its residents and the rows P did not write come from
    # the checkpoint (layers/moe/store_adopt.py). Active only on FLLIPER_PDFLIP_GROUP=D
    # with the store and a nested expert map; False = read everything (pre-H2).
    FLLIPER_PDFLIP_ENABLE_D_STORE_ADOPT = EnvBool(True)
    # Weight loader: how many threads consume the EXPERT shards a model's
    # load_weights hands to FusedMoE.weight_loader (Ladezeit 2, 23.09.).
    # Measured fnFL2x26 with FLLIPER_LOAD_PROFILE: 50 % of a 107 s rank load
    # was the per-shard `expert_data.copy_` (222720 strided host copies,
    # serial on the loader thread while the eight file workers waited).
    # The copy releases the GIL, the destinations are disjoint rows of a
    # stacked [E, ...] parameter, and the per-layer presplit trigger counts
    # under its own lock -- so the shards can land in parallel. 0 = the
    # serial form (A/B); the pool is bounded (2 x threads in flight) so the
    # sliding-window file buffer stays the only thing that holds mmaps.
    FLLIPER_LOAD_CONSUMER_THREADS = EnvInt(4)
    # BOOTZEIT 3 Stufe 2b (29.09.): the NON-expert tensors (dense, embed,
    # lm_head, norms, draft) read ONCE per boot. With the coalesced O_DIRECT
    # stream every group reads them from disk; here they go through the page
    # cache instead: "keep" (group P, the first reader) leaves them there,
    # "drop" (group D, the last reader) takes them from there and drops each
    # range after reading it. The expert rows are H2's (store adopt). Empty =
    # off (every run as before). The cache is clean and reclaimable; "keep"
    # stops keeping past FLLIPER_WEIGHT_LOADER_SHARED_CACHE_MAX_MIB.
    FLLIPER_WEIGHT_LOADER_SHARED_CACHE = EnvStr("")
    FLLIPER_WEIGHT_LOADER_SHARED_CACHE_MAX_MIB = EnvInt(6144)
    # W98 (z30u): the directory "keep" writes its kept ranges to, so the
    # launcher drops exactly those ranges once group D is ready
    # (pdflip/shared_cache_release.py). Set per group by the pdflip launcher;
    # empty = no manifest (the ranges stay until the kernel reclaims them).
    FLLIPER_WEIGHT_LOADER_SHARED_CACHE_MANIFEST = EnvStr("")
    # BOOTZEIT 3 (29.09., z30r3): the device -> store write of the presplit
    # in RUNS of consecutive rows, async into the registered store and one
    # stream sync per call, instead of one synchronous copy per expert row.
    # z30r3 PP0: store_write 16.7 s of a 51.1 s presplit (29 layers, ~1200
    # tiny sync D2H copies each, every one fighting 8 consumer threads for
    # the GIL). Same bytes, same rows. False = the per-row copy.
    FLLIPER_EXPERT_STORE_WRITE_RUNS = EnvBool(False)
    # BOOTZEIT 3 (29.09., z30r3): D's Marlin repack runs over the rank's whole
    # [E] window although H2 vetoed most of it (never read -- the store holds
    # P's bytes for those rows, and the presplit neither copies nor writes
    # them). Measured: TP0 reads 3171 of 9040 owned rows on 40 layers, TP1
    # 3320/6096, TP2 3120/7632; repack ~30 s per D rank. On: repack only the
    # rows that were read (+ the pad row). Same bytes for every row anyone
    # reads; the vetoed rows stay what they were -- unread garbage.
    # Default on (30.09.): every NF metal boot since z30r3 ran it, but only via
    # the instrument profile -- a release with FLLIPER_INSTRUMENTS=0 lost it.
    FLLIPER_MOE_REPACK_SKIP_VETOED = EnvBool(True)
    # BOOTZEIT 4 (29.09., z30w-park): the per-layer host reclaim at the end of
    # the presplit (PresplitGcMode). FULL: gc.collect() + malloc_trim(0) --
    # the collect was 7.8-9.6 % of the D loader thread, under the GIL, 48x
    # per D rank; TRIM: malloc_trim(0) only. The [ct-stream-presplit] line
    # prints gc= found= trim= either way, so one FULL boot says whether the
    # collect ever finds anything.
    FLLIPER_OPT_LOAD_PRESPLIT_GC = EnvInt(PresplitGcMode.FULL)
    # BOOTZEIT 5 (29.09., z30w-park): the expert-params mapping of a model's
    # load_weights as a dict index (model_loader/expert_mapping_index.py)
    # instead of a linear substring scan over all 3 x num_experts entries per
    # expert tensor. Same entries, same order -- the loop body is unchanged.
    # Measured on the rig's CPU with the identical loop: 10.8 s of loader-
    # thread GIL time for PP0's 133632 expert tensors (81 us each). False =
    # the scan (A/B only).
    FLLIPER_OPT_LOAD_EXPERT_MAPPING_INDEX = EnvBool(True)
    # BOOTZEIT 5 (29.09., z30w-park): DefaultModelLoader.load_model builds and
    # loads the model with the pre-load objects frozen (gc.freeze(), undone at
    # the end; model_loader/load_gc.py). The presplit's per-layer full
    # gc.collect() then walks only what the load created -- 1.5 ms instead of
    # 0.26-0.29 s measured on the import graph alone (801522 objects); on the
    # metal the fixed per-layer "repack" residual was 0.43 s (PP0, 29 layers)
    # and 0.49 s (D TP0, 48). Everything the load allocates stays collectible.
    # Only under expert offload (offload_active: the presplit and its collect
    # exist); a dense load (27B) freezes nothing. One collect before the
    # freeze, one after the unfreeze; the "BOOTZEIT5 LOAD-GC-FREEZE end" line
    # names reclaim gc s/layer, the cgroup anon+shmem peak of the load and
    # what the load-end collect freed. False = collect over the whole process.
    FLLIPER_OPT_LOAD_GC_FREEZE = EnvBool(True)
    # BOOTZEIT 5c (29.09., z30w-park): open the NEXT layer's expert-store
    # files (tmpfs ftruncate + mmap + cudaHostRegister) on one background
    # thread while this layer's shards are consumed, instead of inside the
    # presplit on the loader thread (layers/moe/store_prefetch.py). store_open
    # was 5.17 s on PP0 (29 x 4 files, 23.78 GiB), 2.90 s on D TP0 (48 x 4).
    # Same files, same bytes; a prefetch whose geometry is not the one asked
    # for is dropped. Off until the first metal series (then default on).
    FLLIPER_OPT_LOAD_STORE_PREFETCH = EnvBool(False)
    # BOOTZEIT 5d (29.09., z30w-park): the presplit's copy of a layer's [E]
    # host stack to the card moves only the rows this rank READ
    # (store_adopt.repack_rows -- all but the H2-vetoed; acts only where
    # FLLIPER_MOE_REPACK_SKIP_VETOED is on and something was vetoed, i.e. group
    # D). D TP0 read 29 of 201 rows per layer and copied all 201 (h2d 3.76 s).
    # The unread rows arrive as zeros, and nobody on the card reads them
    # (repack skips them, presplit neither keeps nor stores them). Every read
    # row is byte-identical. False = the full copy.
    FLLIPER_OPT_LOAD_H2D_READ_ROWS = EnvBool(True)
    FLLIPER_GEMMA_OUT_OF_PLACE_POSITION_MUTATION = EnvBool(False)

    # HTTP server
    # Decompress request bodies tagged with `x-body-compressed`.
    FLLIPER_ENABLE_REQUEST_DECOMPRESSION = EnvBool(False)
    # Override parsed request fields from headers.
    FLLIPER_ENABLE_REQUEST_HEADER_OVERRIDES = EnvBool(False)
    # REUSE-TEXT-IDS-1007 (upstream _can_reuse_text_only_prompt_ids): group D's
    # chat serving hands a text-only request's rendered ids to the tokenizer
    # manager instead of the decoded text it would encode again.
    FLLIPER_ENABLE_REUSE_TEXT_ONLY_PROMPT_IDS = EnvBool(False)

    # Logging Options
    FLLIPER_LOG_GC = EnvBool(False)
    FLLIPER_LOG_FORWARD_ITERS = EnvBool(False)
    FLLIPER_LOG_DECODE_GRAPH_KEY = EnvBool(False)
    FLLIPER_LOG_MS = EnvBool(False)
    # D-LEAD-MS-1007: every rank of group D logs, at a request's first extend,
    # its scheduler arrival and extend start in epoch ms (pdflip/d_lead_probe.py).
    FLLIPER_LOG_PDFLIP_D_LEAD_MS = EnvBool(False)
    # FRONT-SEND-IDS-1007 shadow comparison: the front logs PDFLIP FRONT-IDS (its
    # X-EXACT ids of a text-only request) and group D's tokenizer manager logs
    # PDFLIP D-IDS (the ids it hands the scheduler), each with length and digest,
    # joined by rid on the metal. Log only. TITO 22.10.: group P logs PDFLIP P-IDS too.
    FLLIPER_LOG_PDFLIP_PROMPT_IDS_DIGEST = EnvBool(False)
    # what the Anthropic front sends downstream for output_config.effort
    # == "xhigh". Default "xhigh" = pass the client's value through unchanged,
    # which is what the Qwen3.8 family's chat template accepts ('xhigh',
    # 'medium', 'low' -- anything else raises). Set to "max" to restore the
    # pre-fix collapse for a deployment whose template names its top tier
    # "max" instead; the collapse is then logged by name.
    FLLIPER_ANTHROPIC_XHIGH_EFFORT = EnvStr("xhigh")
    # Befund M (26.09., boots dkr27bnvfp4bar1agent09252328 / dkr27bbar1final09260145):
    # Claude Code sends mid-conversation ``role: "system"`` messages
    # (api_system: tool additions/removals, output_config). For a template
    # without inline-system support the front HOISTS them into the head system
    # turn, so the turn that first carries one re-renders every token behind
    # the system text: D's radix walk and the arena key chain both stop at the
    # end of the system turn (3.7-4.7k tokens), the match census reads
    # ``MambaComponent:absent`` there, and the turn goes W31 -> P. On: render
    # each NON-LEADING inline system message IN PLACE as a user turn wrapped in
    # <system-reminder>, so a turn stays a token-prefix of the next one. Leading
    # inline system messages (before any user/assistant turn) are still merged
    # into the head -- that position is prefix-stable. Set it identically on
    # P and D: the P->D handoff keys are P's tokenization of the same body.
    # RG 26.09.: a registry field (pdflip/form.py PREFIX_SWITCHES,
    # inline_system_in_place): qwen27b on, nextflash and no form off; the
    # launcher refuses an --env-p/--env-d split.
    FLLIPER_ANTHROPIC_INLINE_SYSTEM_IN_PLACE = EnvBool(
        _profile_default("FLLIPER_ANTHROPIC_INLINE_SYSTEM_IN_PLACE", False))
    FLLIPER_LOG_REQUEST_EXCEEDED_MS = EnvInt(-1)
    FLLIPER_LOG_REQUEST_HEADERS = EnvTuple(tuple())
    FLLIPER_LOG_SCHEDULER_STATUS_TARGET = EnvStr("")
    FLLIPER_LOG_SCHEDULER_STATUS_INTERVAL = EnvFloat(60.0)

    # IPC
    FLLIPER_USE_PICKLE_IPC = EnvBool(True)
    FLLIPER_LOG_PICKLE_IPC_OBJECTS = EnvBool(False)

    # fLLiper CI
    FLLIPER_IS_IN_CI = EnvBool(False)
    FLLIPER_IS_IN_CI_AMD = EnvBool(False)
    FLLIPER_CUDA_COREDUMP = EnvBool(False)
    # None = unset, letting get_dump_dir() resolve the base (RUNNER_TEMP in CI,
    # else /tmp); see debug_utils/cuda_coredump.py.
    FLLIPER_CUDA_COREDUMP_DIR = EnvStr(None)
    # NF (23.10.): with FLLIPER_CUDA_COREDUMP=1 every process importing
    # debug_utils/cuda_coredump adds skip_abort to CUDA_COREDUMP_GENERATION_FLAGS
    # -- effective for the scheduler ranks through the launch_server group
    # process, before it spawns them (a rank's driver latches the env it was
    # spawned with). The driver then writes the GPU dump and RETURNS the error
    # (the rank dies down its logged exception path) instead of calling abort(),
    # which drops the traceback/W113 lines and writes a CPU core of the rank.
    FLLIPER_CUDA_COREDUMP_SKIP_ABORT = EnvBool(True)
    FLLIPER_TEST_MAX_RETRY = EnvInt(None)

    # Constrained Decoding (Grammar)
    FLLIPER_GRAMMAR_POLL_INTERVAL = EnvFloat(0.005)
    FLLIPER_GRAMMAR_MAX_POLL_ITERATIONS = EnvInt(10000)
    FLLIPER_DISABLE_OUTLINES_DISK_CACHE = EnvBool(False)

    # Test & Debug
    FLLIPER_DETECT_SLOW_RANK = EnvBool(False)
    FLLIPER_TEST_STUCK_DETOKENIZER = EnvFloat(0)
    FLLIPER_TEST_STUCK_DP_CONTROLLER = EnvFloat(0)
    FLLIPER_TEST_STUCK_SCHEDULER_INIT = EnvFloat(0)
    FLLIPER_TEST_STUCK_TOKENIZER = EnvFloat(0)
    FLLIPER_TEST_CRASH_AFTER_STREAM_OUTPUTS = EnvInt(0)
    IS_H200 = EnvBool(False)
    FLLIPER_SET_CPU_AFFINITY = EnvBool(False)
    FLLIPER_ENABLE_CP_V2 = EnvBool(False)
    FLLIPER_PROFILE_WITH_STACK = EnvBool(True)
    FLLIPER_PROFILE_RECORD_SHAPES = EnvBool(True)
    FLLIPER_PROFILE_V2 = EnvBool(False)
    FLLIPER_ENABLE_NVTX_SCHEDULER = EnvBoolWithAlias(
        False, deprecated_name="FLLIPER_ENABLE_NVTX"
    )
    FLLIPER_ENABLE_NVTX_OPERATIONS = EnvBoolWithAlias(
        False, deprecated_name="FLLIPER_OPERATIONS_ENABLE_PROFILE"
    )
    FLLIPER_RECORD_STEP_TIME = EnvBool(False)
    FLLIPER_ENABLE_CUDA_GRAPH_CAPTURE_TRACE = EnvBool(False)
    FLLIPER_FORCE_SHUTDOWN = EnvBool(False)
    FLLIPER_DEBUG_MEMORY_POOL = EnvBool(False)
    # H13 (fnFL2x109, D-TP0 cgroup-OOM mid D-prefill, anon +7.4 GiB in 1 s):
    # debug_utils/host_anon_probe.py. RssAnon of the rank at every decoder
    # layer / MoE wave (fetch, apply) / Form A worker layer, and a sampler
    # thread; a move of >= DELTA_MIB logs HOST-ANON-DELTA with the site (and,
    # from the sampler, HOST-ANON-STACK per Python thread + HOST-ANON-VMAS),
    # one HOST-ANON-PASS line per extend pass. SAMPLE_MS=0: no sampler thread.
    FLLIPER_DEBUG_HOST_ANON_PROBE = EnvBool(False)
    FLLIPER_DEBUG_HOST_ANON_PROBE_DELTA_MIB = EnvInt(256)
    FLLIPER_DEBUG_HOST_ANON_PROBE_SAMPLE_MS = EnvInt(50)
    # the mamba carry-without-copy instrument. Its log line sits on
    # the prefill admission path (alloc <- alloc_for_extend <- prepare_for_
    # extend <- get_new_batch_prefill), where a WARNING that fires on ordinary
    # traffic is a cost every admission pays for a diagnosis nobody asked for.
    # Off in production; the counters behind it keep incrementing either way.
    FLLIPER_DEBUG_MAMBA_CARRY = EnvBool(False)
    FLLIPER_DSPARK_DEBUG_CONFIDENCE_PREFIX_SCHEDULER = EnvBool(False)
    FLLIPER_DSPARK_DEBUG_CONFIDENCE_METRICS = EnvBool(False)
    FLLIPER_DSPARK_DEBUG_DUMP = EnvTuple(tuple())
    FLLIPER_DSPARK_LOG_SPS_PRED_INTERVAL = EnvInt(0)
    FLLIPER_DSPARK_STS_COLLECT_PATH = EnvStr("")
    FLLIPER_DSPARK_BLOCK_ACCEPT_ESTIMATE_PATH = EnvStr("")
    FLLIPER_DSPARK_BLOCK_ACCEPT_ONLINE_INTERVAL = EnvInt(0)
    FLLIPER_DSPARK_ENABLE_SPS_RECORD = EnvBool(False)
    FLLIPER_DSPARK_FAST_KERNEL = EnvBool(True)
    FLLIPER_DSPARK_FP32_LM_HEAD = EnvBool(False)
    FLLIPER_DSPARK_FAST_SAMPLING = EnvBool(True)
    FLLIPER_DSPARK_OPT_MARKOV_W2_BF16 = EnvBool(True)
    FLLIPER_DSPARK_OPT_MARKOV_W2_TP_SHARD = EnvBool(True)
    FLLIPER_DSPARK_ENABLE_MULTI_STREAM = EnvBool(True)
    FLLIPER_DEBUG_REVERT_PR = EnvInt(0)
    FLLIPER_PHASE_CHECKER_DEBUG = EnvBool(False)
    FLLIPER_TEST_REQUEST_TIME_STATS = EnvBool(False)
    FLLIPER_DISABLE_TP_MEMORY_INBALANCE_CHECK = EnvBool(False)
    FLLIPER_SIMULATE_ACC_LEN = EnvFloat(-1)
    FLLIPER_SIMULATE_ACC_METHOD = EnvStr("match-expected")
    FLLIPER_SIMULATE_ACC_TOKEN_MODE = EnvStr("fixed")
    FLLIPER_SIMULATE_UNIFORM_EXPERTS = EnvBool(False)
    FLLIPER_SIMULATE_ROUND_ROBIN_EXPERTS = EnvBool(False)
    FLLIPER_TORCH_PROFILER_DIR = EnvStr("/tmp")
    FLLIPER_OTLP_EXPORTER_SCHEDULE_DELAY_MILLIS = EnvInt(500)
    FLLIPER_OTLP_EXPORTER_MAX_EXPORT_BATCH_SIZE = EnvInt(64)
    FLLIPER_NATIVE_MOVE_KV_CACHE = EnvBool(False)
    # Disable lazy compaction in the unified memory pool allocator and
    # fall back to the per-free eager compaction. Used for production
    # A/B and quick rollback. Default False (lazy compaction on).
    FLLIPER_DISABLE_LAZY_COMPACTION = EnvBool(False)
    # Sort the multi-ended allocator's free list after a merge (perf A/B knob).
    FLLIPER_SORT_FREE_LIST_AFTER_MERGE = EnvBool(False)
    # Periodically log lazy-compaction stats per sub-pool (observability only).
    FLLIPER_LOG_LAZY_COMPACTION_STATS = EnvBool(False)
    FLLIPER_LOG_LAZY_COMPACTION_STATS_INTERVAL_SEC = EnvInt(30)
    FLLIPER_ENABLE_TP_MEMORY_INBALANCE_CHECK = EnvBool(True)
    FLLIPER_TEST_DISAGG_FAILURE_PROB = EnvFloat(0.0)

    # HND KV layout folds (page, head) into one paged index for per-kv-head sparse
    # page tables (DP attn); paged backends like trtllm_mha consume it directly.
    FLLIPER_USE_HND_KVCACHE = EnvBool(False)

    # size the KV pool after CUDA-graph capture
    FLLIPER_ENABLE_POST_CAPTURE_KV_SIZING = EnvBool(False)

    # env twin of --kv-session-offload-resume-under-spec: let a spilled
    # session under speculative decoding wave back and rejoin the LIVE spec
    # decode batch instead of finishing on host. Either source turning it on
    # is enough (the flag ORs them), so a boot-matrix arm can arm it without
    # rewriting its command line. The bare `KVSO_RESUME` spelling predates the
    # flag and stays as a deprecated alias so existing arms and tickets keep
    # working. Default OFF is a named decision -- see the flag's help text.
    FLLIPER_KVSO_RESUME = EnvBoolWithAlias(False, deprecated_name="KVSO_RESUME")

    # --enable-vram-dial: physical commit chunk of the VMM-backed KV
    # pool in MiB. Smaller chunks = finer dial-down release granularity but
    # more driver handles (boot maps pool_bytes / chunk handles per rank).
    FLLIPER_VRAM_DIAL_CHUNK_MIB = EnvInt(16)

    # Measured KV-budget correction (two-boot convergence): after load +
    # capture each rank measures its ACTUAL leftover GPU memory and persists
    # `leftover - safety` per rank (config-fingerprinted cache); the next
    # boot adds that correction to the heuristic KV budget, replacing the
    # blind mem-fraction slack with a measured remainder. Fixed-point: once
    # leftover ~= safety the correction stops moving.
    FLLIPER_MEASURED_KV_BUDGET = EnvBool(False)
    # Scalar MiB or a comma list with one value per TP rank (roles differ:
    # the draft-solo host carries prompt-length-scaled serving transients).
    FLLIPER_MEASURED_KV_BUDGET_SAFETY_MIB = EnvStr("400")
    # how many MiB of this rank's device share may be used by things
    # outside its own allocator reservation (CUDA context, NCCL buffers)
    # before the leftover measurement is reported as contaminated by a
    # FOREIGN consumer -- e.g. a server from the previous boot that never
    # exited, which silently shrinks the persisted correction. Raise this on
    # a device that legitimately hosts a co-resident non-flliper consumer.
    FLLIPER_MEASURED_KV_BUDGET_CTX_ALLOWANCE_MIB = EnvInt(1024)

    # Scheduler: memory leak test
    FLLIPER_TEST_RETRACT = EnvBool(False)
    FLLIPER_TEST_RETRACT_INTERVAL = EnvInt(3)
    FLLIPER_TEST_RETRACT_NO_PREFILL_BS = EnvInt(2**31)
    # Scheduler: force lazy extra_buffer prealloc to fail at decode boundaries
    FLLIPER_TEST_MAMBA_LAZY_ALLOC_FAIL = EnvBool(False)
    # --mamba-checkpoint-interval: how many of the deepest on-grid mamba
    # checkpoints per radix path evict_mamba keeps live (best effort; a
    # second eviction pass ignores the window when the pool must yield).
    FLLIPER_MAMBA_CKPT_WINDOW = EnvInt(2)
    # (g)/(h): split `#cached-token: 0` into its three worlds --
    # NOT_PRESENT (nothing stored: the write-side null measured), DEAD
    # (evicted, no host backup) and REFUSED (bytes reachable, a component
    # validator declined them). Only the last two mean a row was loaded and
    # then invalidated before it could be read. 0 = off, and the walk builds
    # no census object at all; N = emit every Nth match, plus EVERY refusal.
    FLLIPER_MATCH_REFUSAL_CENSUS_EVERY = EnvInt(0)
    # --mamba-checkpoint-interval: resume only at the DEEPEST interval
    # boundary of the full-KV match (else recompute from 0) instead of the
    # deepest surviving on-grid checkpoint.
    FLLIPER_MAMBA_CKPT_STRICT_RESUME = EnvBool(False)
    # Upstream #31648 (opt-in here): on a unified-radix prefix hit refresh only
    # the CONSUMED node's mamba state in the mamba LRU (not the whole matched
    # chain), and leave the insert walk out of it. Changes which mamba states
    # the tree tombstones first under pool pressure, so it stays off until an
    # A/B boot has priced it against the fork's anchor/retention policy.
    FLLIPER_MAMBA_LRU_REFRESH_USED_ONLY = EnvBool(False)
    # PREFETCH ANCHOR ATTACH (NF y5a 30.09., pdflip-19-28): a store read whose
    # span is already in the tree (a sibling's load put the KV on the device
    # first) keeps the Mamba anchor it read -- attached to the existing node at
    # the read's end when that node carries no state -- instead of releasing it
    # (the node then matched KV to 43200 with no state: "#928 REFUSING").
    FLLIPER_PDFLIP_PREFETCH_ANCHOR_ATTACH = EnvBool(True)
    # ANCHOR-ONLY BACKUP (NF y5a 30.09., 16x PDFLIP-ANCHOR-LOST at=flush): a node
    # whose KV is already backed (backuped / l3_present) but whose Mamba anchor
    # lives on the device only gets the anchor alone copied D->H into the Mamba
    # arena (no KV copy); the publish sweep skipped such nodes and the flush
    # reset dropped the anchor.
    FLLIPER_PDFLIP_ANCHOR_ONLY_BACKUP = EnvBool(True)
    # S90b EVICT-ANCHOR-DEVICE-KV (NF rc16 bf9ca46f45, P PP0/PP1/PP2,
    # 17x PDFLIP-ANCHOR-LOST at=evict backuped=False l3_present=False
    # why=arena_claim): the device mamba eviction of an internal node whose KV
    # is on the device only asked for a FULL backup; the KV arena refused it
    # and the anchor was tombstoned although the mamba arena had room
    # (MAMBA-ARENA displaced=0 refused=0). The anchor alone now goes into its
    # mamba arena slot (detached, keyed by the node's last page hash -- not in
    # the tree, Full keeps no host copy) and from there to L3 (clock /
    # write-behind); the KV follows with the publish sweep. 0 = the old
    # tombstone.
    FLLIPER_PDFLIP_EVICT_ANCHOR_DEVICE_KV = EnvBool(True)
    # S90b FOLLOWER-STATE-AT-TOLD (same boot, PP2 pdflip-1-23
    # OVER-UNRESUMABLE told=19200 own=47808 resumable_at_told=3072 -> PF
    # TOLD-FLOOR 3072 for every rank): a follower whose device KV reaches past
    # PP0's told but holds no recurrent state AT told reads the anchor of told
    # from the store (arena slot / L3) and attaches it to its node at told --
    # as the node's host value when its KV has a host copy (e1, AUX-HOST-LAW),
    # else straight into a device mamba slot -- instead of acking the
    # shallower depth. PP0's told stays the one verdict (RULES R11). 0 = the
    # old ack.
    FLLIPER_PDFLIP_FOLLOWER_STATE_AT_TOLD = EnvBool(True)
    # PARK-END-ANCHOR-FIRST (NF y9nf4, item 1303): the chain of a
    # parked request (the node its retraction ended at and every ancestor)
    # outranks the Mamba anchors without park reference when the host arena
    # is full: its claim spills such an anchor to L3 (secured first), and a
    # chain INTERMEDIATE that still finds no slot goes down KV-only so the
    # END anchor behind it is not cut off by ``parent_unbacked``. Acts only on
    # nodes marked by ``park_running``; no park = byte for byte as before.
    FLLIPER_PDFLIP_PARK_END_ANCHOR_FIRST = EnvBool(True)
    # formhp-parkmark-1101: seconds an ABORT-set park mark (D-EXT-HALT RETAIN: a client cancelled the request, its session continues in a new rid) outranks the anchors
    # without park reference; a real park mark never expires. 0 = every mark lives as long as its node (the old behaviour). (NF 230t: 14 abort marks, chains of 27..1158 nodes.)
    FLLIPER_PDFLIP_PARK_MARK_ABORT_S = EnvFloat(60.0)
    # AUX-HOST-LAW (NF h17 38c6d40239, D TP0, "node 248/243/251
    # mamba host present but Full.host_value=None" killed D from on_idle):
    # construction, never repair -- the Full host copy leaving a node takes its
    # aux host states first also when the node holds no device KV (the
    # internal host-only node lives on for its children; a later insert
    # revived Full.value over a kept Mamba host state), and a read's anchor
    # never lands on a node without a Full host copy. The sanity check stays
    # fatal (raenge-nie-uneins-crash-stop). 0 = the old behaviour.
    FLLIPER_PDFLIP_AUX_HOST_LAW = EnvBool(True)
    # LANE-ANCHOR-RANK (NF h13 84e787ec96, D TP0, pdflip-24-181): a
    # lane park of lane-0 requests (LANE-PREEMPT for an arriving lane-1
    # request) spilled the arriving request's own resume anchor (MAMBA-ARENA
    # DISPLACE why=park_first depth=148992) to make room for lane-0 park
    # chains; D then refused the lane-1 request (MambaComponent absent,
    # X-GATE W31) and it went to P for a full prefill. A node carries the
    # highest lane that finished through it (pdflip_lane); a mamba-arena claim
    # (park chain, flush spill, last resort) may only displace anchors of a
    # lane at or below the claimer's, lowest lane first. Lanes off: every node
    # is lane 0, the order is the old one byte for byte. 0 = off.
    FLLIPER_PDFLIP_LANE_ANCHOR_RANK = EnvBool(True)
    # e1 ANCHOR-ONLY READ (NF h13, pdflip-24-181): the match reached
    # the KV but no node carried a Mamba state (the anchor sat in L3 only):
    # the GDN-holding rank reads only that anchor blob and attaches it as the
    # node's host Mamba value (MAMBA-HOST-RESUME). 0 = off.
    FLLIPER_PDFLIP_ANCHOR_ONLY_READ = EnvBool(True)
    # formhp-anchorl3-1101 (formb230p: a 207K-token session re-prefilled from 0 -- its anchors had left the host pool for L3
    # (turn-end spills, L3 copy proven), a sibling's turn end then extended the KV path to 207616 and the anchor-only read asked L3 for the node at
    # EXACTLY that depth: store_miss_unsecured, best_value_len=0). Two switches, default on: FALLBACK_READ = when the read at the match's
    # end depth finds nothing, the deepest ancestor whose anchor is marked L3-secured is read instead (resume there, not from 0);
    # END_LAST = the last-resort victim is an intermediate anchor before any turn-end (END) anchor. (The L3 obligation for every drop -- as
    # #1427 ARENA-DROP / #257 for KV -- already holds: the spills pick L3-secured victims, the H19 drop writes first; the DISPLACE line names copy=.)
    FLLIPER_PDFLIP_ANCHOR_FALLBACK_READ = EnvBool(True)
    FLLIPER_PDFLIP_ANCHOR_END_LAST = EnvBool(True)
    # formhp-anchorl3-1101 (a): a turn end that had to DEFER an anchor (no free slot, no L3-secured victim yet) asks the write-behind to secure the next
    # pending anchors of the tree NOW (intermediates first, turn-end anchors last, at most 4 per turn end): the retry finds a secured victim. 0 = off.
    FLLIPER_PDFLIP_ANCHOR_PRIME = EnvBool(True)
    # formhp-anchorretry-1101: the anchor-only read is re-armed (at most 4x per request and depth) when an anchor left the host pool since its last try (NF 230t 23:52:
    # a turn-end spill took the anchor the request had just re-read -> match 0 -> 374k tokens prefilled although the anchor was in L3). 0 = once per depth, as before.
    FLLIPER_PDFLIP_ANCHOR_RETRY = EnvBool(True)
    # formhp-spillprotect-1101: the resume anchor of a recent match (a waiting / just admitted request) is the LAST candidate of the turn-end spill (and of the flush
    # spill with _FLUSH): another L3-secured anchor goes first; the lane rule is a preference for turn-end claims. _S = seconds a match keeps its mark. 0 = as before.
    FLLIPER_PDFLIP_ANCHOR_PROTECT = EnvBool(True)
    FLLIPER_PDFLIP_ANCHOR_PROTECT_FLUSH = EnvBool(True)
    FLLIPER_PDFLIP_ANCHOR_PROTECT_S = EnvFloat(90.0)
    # formhp-orphan-1101: a host-only insert (prefetch tail) under a registration node that already left the tree is refused and its tail released
    # (NF 230p rank death: an unreachable chain's deepest node sat in evictable_host_leaves + the mamba host LRU). 0 = off.
    FLLIPER_PDFLIP_HOST_INSERT_DETACHED_GUARD = EnvBool(True)
    # formhp-anchorl3-1101 (a): every NEW turn-end (end) anchor slot is tracked and re-requested at the front of the L3 write-behind at each turn end until secured. 0 = off.
    FLLIPER_PDFLIP_ANCHOR_TURNEND_L3 = EnvBool(True)
    # formhp-anchorl3-1101 (b): a spill-type anchor drop whose L3 copy is NOT recorded (copy=writing) is refused (the H19 share/full drop writes first). 0 = off.
    FLLIPER_PDFLIP_ANCHOR_DROP_NEEDS_L3 = EnvBool(True)
    # formhp-anchorl3-1101 (Befund 4): an un-backed device leaf under a host lock is no D-leaf (never deleted under a prefetch / write in flight). 0 = off.
    FLLIPER_PDFLIP_DEVLEAF_HOSTLOCK = EnvBool(True)
    # S43 TF-ANCHOR-READ (NF rc12 1018, pdflip-3-186): PP0's
    # TOLD-FIDELITY floor search reads the Mamba anchor blob of a depth every
    # follower proved when PP0's tree holds the KV there but its anchor only
    # in the store (dropped from the arena to L3) -- instead of falling to a
    # shallow floor and recomputing ~90k tokens. PP0's one verdict for every
    # rank (RULES R11). 0 = off.
    FLLIPER_PDFLIP_TF_ANCHOR_READ = EnvBool(True)
    # S43: at most this many anchor reads per TF floor search (each one blob,
    # arena in place or one L3 fill on the scheduler thread).
    FLLIPER_PDFLIP_TF_ANCHOR_READ_MAX = EnvInt(3)
    # Per-request mamba checkpoint diagnostics: log match length, resume
    # length, checkpoint node/slot and cache-insert positions so a
    # nondeterministic resume (or a checkpoint at a wrong position) can be
    # attributed from server logs.
    FLLIPER_MAMBA_CKPT_DEBUG = EnvBool(False)
    # mamba pin trace: emit one line per rank every N scheduler ticks
    # with the transfer-queue depths, the outstanding write-through and
    # load-back pin counts, the protected/evictable sizes, and the
    # inc/dec_lock_ref traffic per call site since the previous line. 0 = off
    # (default; the traced path is not entered at all).
    FLLIPER_MAMBA_PIN_TRACE = EnvInt(0)
    # slot instrument: SUSTAINED lines per second for MAMBA-SLOT EVICT /
    # TRUNCATED. Successful mamba slot eviction and mamba-caused prefix
    # truncation were both silent, so slot pressure destroying reusable prefix
    # could not be read from a boot log. Per-event while pressure is
    # occasional; a SUPPRESSED rollup carrying the totals takes over above
    # this rate. The bucket's CAPACITY is decoupled (8) so a burst inside one
    # scheduler step is still reported in full. 0 turns the instrument off.
    FLLIPER_MAMBA_SLOT_LOG_RATE = EnvFloat(2.0)
    # Zero the attention KV data buffers on /flush_cache (default ON, set 0
    # to opt out): a flushed server must match a fresh boot bit-for-bit even
    # if some kernel folds residual bytes beyond the valid region into its
    # result. Idle-time only, cost irrelevant.
    FLLIPER_FLUSH_ZERO_KV = EnvBool(True)
    # Debug lever: after /flush_cache's empty_cache, claim + zero + release
    # the free device memory so allocator-recycled pages read as zeros like
    # the first-touch pages of a fresh boot. Discriminates kernels that are
    # sensitive to residual bytes in uninitialized activation scratch.
    FLLIPER_FLUSH_SCRUB_FREE_MEMORY = EnvBool(False)
    # Debug lever: fill pool DATA buffers (mamba states/intermediates/rings,
    # MHA KV) with NaN at boot instead of zeros. Any kernel that reads pool
    # bytes never written for the current request then surfaces as NaN
    # output immediately, instead of a silent traffic-dependent divergence.
    FLLIPER_POISON_POOL_DATA = EnvBool(False)
    # Debug lever (#50 campaign): after every finished request, walk the
    # process-persistent objects of the target/draft workers (model runners,
    # attn backends, cuda-graph runners, spec workers) and log a sha256 per
    # reachable tensor plus every plain int/float/bool attribute. Diffing the
    # dumps of two identical requests pinpoints exactly which persistent
    # state a request mutates (deterministic cross-request state evolution).
    FLLIPER_SPEC_STATE_HASH = EnvBool(False)
    # 0 = hash every tensor fully. >0 = tensors above this many MiB are
    # fingerprinted from a strided sample instead (faster, still detects
    # virtually any realistic mutation).
    FLLIPER_SPEC_STATE_HASH_MAX_MB = EnvInt(0)
    # Falsifier for stale-tail reads of persistent input buffers, eager AND
    # graph replay: (a) the draft-extend graph runner fills the padded tail
    # rows of its replayed input buffers with loud junk (token id 100 /
    # hidden 1024.0) instead of the neutral zero reset; (b) the
    # CudaGraphBufferRegistry poisons every slot-buffer element beyond the
    # current iteration's raw region (floats NaN, uint8 0xFF, ints 100)
    # before the semantic pad reset and head copy. If outputs differ from a
    # clean boot, some kernel reads beyond the active region (a KEEP_PAD /
    # FOREACH_COPY "tail is never read" claim is violated and the junk
    # localizes it); bit-identical output exonerates the stale-tail class
    # for the whole registry. Diagnostic boots only.
    FLLIPER_POISON_GRAPH_PAD = EnvBool(False)
    # Reset probe (#50 campaign, round 9): comma-separated families of
    # process-persistent state to hard-reset after every finished request.
    #   "flashinfer" — zero every tensor held by flashinfer/sgl_kernel
    #                  wrapper objects (plan/workspace/kv_lens buffers);
    #                  the next plan() must rebuild everything it consumes
    #                  from the current batch alone.
    #   "registry"   — zero every CudaGraphBufferRegistry slot buffer.
    # If the request-ordinal-dependent output sequence flattens under a
    # family, that family carries the cross-request state; if the sequence
    # continues unchanged, the family is exonerated wholesale. Diagnostic
    # boots only.
    FLLIPER_SPEC_RESET_PROBE = EnvStr("")
    # Bisection filter for the "flashinfer" reset-probe family: comma-
    # separated fnmatch globs on wrapper ATTRIBUTE names; only matching
    # tensors are zeroed (empty = all). Needed because in non-graph mode the
    # wrappers' _qo_indptr_buf / _paged_kv_*_buf are REFERENCES to
    # flliper-owned buffer slices (zeroing them perturbs more than wrapper
    # state — kv_last_page_len is init-ones and never refilled). The
    # wrapper-OWNED persistents are: _float_workspace_buffer,
    # _int_workspace_buffer, _pin_memory_int_workspace_buffer,
    # _kv_lens_buffer.
    FLLIPER_SPEC_RESET_PROBE_FILTER = EnvStr("")
    # KL tests: skip the cache-hit count assertion (e.g. when alloc failure reduces hits)
    FLLIPER_TEST_SKIP_CACHE_HIT_ASSERT = EnvBool(False)
    FLLIPER_ENABLE_STRICT_MEM_CHECK_DURING_BUSY = EnvInt(0)
    FLLIPER_ENABLE_STRICT_MEM_CHECK_DURING_IDLE = EnvBool(True)
    # Physical KV-page checks: committed<=allocated + no page alias.
    FLLIPER_CHECK_KV_PAGE_INVARIANTS = EnvBool(False)

    # Seconds a confirmed ADMISSION-WEDGE (invariant_checker.py) must
    # persist, on top of the report threshold, before the watchdog fires ONE
    # forced-admission recovery attempt for that episode. See
    # ADMISSION_WEDGE_RECOVERY_SECONDS in invariant_checker.py for the
    # default's derivation and rationale. Default per profile
    # (ModelProfile.admission_wedge_recovery_s, SCHALTER-HALBPORT 1002):
    # nextflash 2.0; -1 (= the 60 s code default) for qwen27b and no form.
    FLLIPER_ADMISSION_WEDGE_RECOVERY_SECONDS = EnvFloat(_admission_wedge_recovery_default)

    # (NF boot 1005_185049, two false ADMISSION-WEDGE alarms after idle): both verdicts age a request
    # from the LAST PROGRESS (first-token clock for the classic verdict, decode clock for PREFILL-LIVELOCK), so a
    # request that arrives after a long idle meets an old clock and the first 10 s poll that sees it alarms. 1 = the
    # age of BOTH verdicts (and of the recovery driver) is taken from max(last progress, the poll that saw the
    # queue/running set go from empty to non-empty): a request alarms only after 20 s of its OWN waiting; a stand
    # that begins while the box is busy alarms exactly as fast as before. 0 = off (default): the pre-fix verdict,
    # byte for byte, nothing written onto the scheduler. Same name as the 27B branch's switch; here
    # without the dual-layout gate.
    # 27b-flipverdict-1023 (boot 16, 23.10.: P alarmed 'NO first token for 103.6s' five seconds after the arrival, the
    # token clock ran through P's sleep and idle rest; WEDGE-STACK dumps + a corridor-relief post followed): default ON
    #  (new functions default on). 0 keeps the pre-fix verdict. The 27B line arms it only in
    # the dual layout (invariant_checker._wedge_queue_clock_armed).
    FLLIPER_ADMISSION_WEDGE_QUEUE_CLOCK = EnvBool(True)

    # Switches and thresholds for the watchdogs that STOP the group or the process
    # hard. Every default is today's behaviour byte for byte (switch on, threshold as before); an unset env changes
    # nothing. A switch set to 0 keeps the watchdog's detection, its logging and its dumps and removes only the
    # stop. WAIT_CAP_S of pdflip_store_told.py and the request-abort watchdogs (H102, W88, client liveness) are not
    # part of this block on purpose.
    #
    # Scheduler watchdog (WatchdogRaw, soft=False; --watchdog-timeout is its threshold): 1 = after the dump and 5 s,
    # SIGQUIT to the parent process (kill_process_tree) as before; 0 = the timeout is dumped and logged (as the
    # soft watchdog does) and the process lives on.
    FLLIPER_ENABLE_SCHEDULER_WATCHDOG_KILL = EnvBool(True)
    # SubprocessWatchdog (engine.py): 1 = a scheduler/detokenizer child that exited non-zero makes the watchdog send
    # SIGQUIT to its own process (cleanup, whole server down) as before; 0 = every death is still reported, nothing
    # is signalled.
    FLLIPER_ENABLE_SUBPROCESS_WATCHDOG_KILL = EnvBool(True)
    # Front W17 PdFlipGroupDead: 1 = a group whose /health failed for >= FLLIPER_PDFLIP_GROUP_DEAD_STREAK polls with a
    # dead process (or a held rank) stops the front (STOP, 503) as before; 0 = the PDFLIP-HEALTH lines and the /health
    # facts stay, the stop does not happen. Streak: consecutive failed polls (5 s apart) before W17 may fire
    # (minimum 1).
    FLLIPER_PDFLIP_ENABLE_GROUP_DEAD_STOP = EnvBool(True)
    FLLIPER_PDFLIP_GROUP_DEAD_STREAK = EnvInt(2)
    # Front W2 PdFlipDrainStuck: 1 = this many W1 DrainRefused in a row stop the front as before; 0 = every W1 still
    # refuses its flip and is logged, the stop never follows. Refusals: the "in a row" count (minimum 1).
    FLLIPER_PDFLIP_ENABLE_DRAIN_STUCK_STOP = EnvBool(True)
    FLLIPER_PDFLIP_DRAIN_STUCK_REFUSALS = EnvInt(3)
    # Front CONTROLLER-DEAD: 1 = an exception that escapes an OPEN flip stops the front by name as before;
    # 0 = the CONTROLLER-DEAD line and the traceback are written, the stop is not (the front then stays in
    # 'flipping': the controller skips every later iteration).
    FLLIPER_PDFLIP_ENABLE_CONTROLLER_DEAD_STOP = EnvBool(True)
    # Flip-stall detector (tier 3, feeds the deadman): a flip is named stalled after this many times the
    # boot's last measured flip. Non-positive reads as the default 4.0.
    FLLIPER_PDFLIP_FLIP_STALL_SLACK = EnvFloat(4.0)
    # Seconds without a first token (ADMISSION-WEDGE alarm; it feeds the wedge status file, the recovery and
    # the intake-stall handover) and seconds without a decode round (PREFILL-LIVELOCK, Q-698b). The poll cadence
    # stays 10 s. Non-positive reads as the default 20.0.
    FLLIPER_ADMISSION_WEDGE_SECONDS = EnvFloat(20.0)
    FLLIPER_PREFILL_LIVELOCK_SECONDS = EnvFloat(20.0)
    # ADMISSION-WEDGE: act (default) = alarm line + status file + recovery driver (as before); log = alarm line + status,
    # NO recovery attempt; off = the wedge watchdog thread does not start (no alarm, no status, no recovery; wedge_status
    # reads 'no measurement'). Unknown word = act.
    FLLIPER_ADMISSION_WEDGE_MODE = EnvStr("act")
    # PREFILL-LIVELOCK (report only, never recovery): log (default) | off (no livelock verdict). Unknown word = log.
    FLLIPER_PREFILL_LIVELOCK_MODE = EnvStr("log")
    # Host-RAM guards of the front: ON/OFF per guard, separately. off (default since RC4 fix round 1,
    # off/0/false/no) = the guard does not stop: HOST-RAM-WARN
    # episode lines, and the front start writes the WARNING line "HOST GUARD W22/W98 AUS ..." (host RAM is no longer protected). on
    # (on/1/true/yes, explicit only) = the do_stop of RC3. The thresholds (--host-guard-gib, host_ledger mark) are untouched.
    # A typo reads as on. W22 = HostWatermarkBreached (level), W98 = HostRateLatched (rate).
    FLLIPER_PDFLIP_HOST_GUARD_W22 = EnvStr("off")
    FLLIPER_PDFLIP_HOST_GUARD_W98 = EnvStr("off")

    # per-rank admission-verdict trace. OFF by default -- it exists to
    # convert a MECHANISM proof into a captured value on one instrumented
    # boot, not to run permanently. Under PP every rank re-derives the
    # admission verdict locally, and a rank that declines forwards the request
    # but can never send the proxy its downstream blocks on. This trace prints
    # each rank's verdict and the host-side inputs behind it so a divergence
    # is visible in one grep instead of a py-spy hunt. It logs ONLY host-side
    # integers: no device tensor may reach a log argument here, 
    # where exactly that stringification synced inside logging.emit and wedged
    # the scheduler for 25 minutes).
    FLLIPER_PP_ADMISSION_TRACE = EnvBool(False)

    # Load snapshot backend
    FLLIPER_LOAD_SNAPSHOT_USE_ZMQ = EnvBool(False)

    # Scheduler: new token ratio hyperparameters
    FLLIPER_INIT_NEW_TOKEN_RATIO = EnvFloat(0.7)
    FLLIPER_MIN_NEW_TOKEN_RATIO_FACTOR = EnvFloat(0.14)
    FLLIPER_NEW_TOKEN_RATIO_DECAY_STEPS = EnvInt(600)
    FLLIPER_RETRACT_DECODE_STEPS = EnvInt(20)
    FLLIPER_CLIP_MAX_NEW_TOKENS_ESTIMATION = EnvInt(4096)
    # how many times in a row a request may be the sole survivor of
    # retract_decode and still not fit before it is failed instead of
    # re-queued again. Ordinary extreme pressure (e.g. the
    # kv-session-offload spill budget running out) resolves within a couple
    # of scheduler iterations; a request still solo-OOMing past this many
    # retries is structurally too large for the pool, not merely contended.
    FLLIPER_RETRACT_SOLO_OOM_MAX_RETRIES = EnvInt(8)

    # Scheduler: recv interval
    FLLIPER_SCHEDULER_RECV_SKIPPER_WEIGHT_DEFAULT = EnvInt(1000)
    FLLIPER_SCHEDULER_RECV_SKIPPER_WEIGHT_DECODE = EnvInt(1)
    FLLIPER_SCHEDULER_RECV_SKIPPER_WEIGHT_TARGET_VERIFY = EnvInt(1)
    FLLIPER_SCHEDULER_RECV_SKIPPER_WEIGHT_NONE = EnvInt(1)

    # PD Disaggregation (runtime)
    # NOTE: For FLLIPER_DISAGGREGATION_THREAD_POOL_SIZE, the effective default is
    # computed dynamically at runtime based on cpu_count; see disaggregation backends.
    FLLIPER_DISAGGREGATION_THREAD_POOL_SIZE = EnvInt(None)
    FLLIPER_DISAGGREGATION_QUEUE_SIZE = EnvInt(4)
    FLLIPER_DISAGGREGATION_BOOTSTRAP_TIMEOUT = EnvInt(300)
    FLLIPER_DISAGGREGATION_HEARTBEAT_INTERVAL = EnvFloat(5.0)
    FLLIPER_DISAGGREGATION_HEARTBEAT_MAX_FAILURE = EnvInt(2)
    FLLIPER_DISAGGREGATION_WAITING_TIMEOUT = EnvInt(300)
    FLLIPER_DISAGGREGATION_NIXL_BACKEND = EnvStr("UCX")
    FLLIPER_DISAGGREGATION_NIXL_BACKEND_PARAMS = EnvStr("{}")
    FLLIPER_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX = EnvBool(True)
    FLLIPER_DISAGGREGATION_ALL_CP_RANKS_TRANSFER = EnvBool(False)
    FLLIPER_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK = EnvBool(False)
    # Restores the pre-behaviour: PD arms launched with a
    # speculative algorithm auto-DISABLE it and warn, instead of refusing.
    # The default is now the refusal, because the auto-disable is silent in
    # the only way that matters -- a decode arm asked for NEXTN comes up
    # without it and merely serves slower, which no smoke test catches. This
    # escape hatch exists for shared launch configs that pass one flagset to
    # both a PD and a non-PD server (the original design ruling's reason).
    FLLIPER_PD_AUTO_DISABLE_SPEC = EnvBool(False)

    # Scheduler: others:
    # Idle blocking poll. Turns the scheduler's (and the DP controller's)
    # true-idle busy spin into a blocking zmq poll with a stepped-up timeout,
    # without requiring the `--sleep-on-idle` server arg. Off by default: the
    # CPU win is proven hermetically, but the loaded-path A/B and the idle
    # wattage still need a card window (see IdleSleeper for the ladder and the
    # exact "loaded => unchanged" condition).
    FLLIPER_IDLE_BLOCKING_POLL = EnvBool(False)
    # in seconds. Set if you observe high memory accumulation over a long serving period.
    FLLIPER_EMPTY_CACHE_INTERVAL = EnvFloat(-1)
    FLLIPER_DISABLE_CONSECUTIVE_PREFILL_OVERLAP = EnvBool(False)
    # Force-enable the WAR (write-after-read) barrier for the overlap scheduler
    # even when is_cuda() is False (e.g. AMD/ROCm). On CUDA the barrier is
    # already enabled regardless of this flag (see start_event_loop).
    FLLIPER_ENABLE_WAR_BARRIER = EnvBool(False)
    # index-race guard (srt/debug_utils/index_race_guard.py). Sync-free,
    # non-fatal bounds + stability instrumentation for the index tensors of the
    # overlap / speculative-decode path. Default off; when off the guard costs a
    # single module-level bool test per call site.
    FLLIPER_INDEX_RACE_GUARD = EnvBool(False)
    # Clamp offending values back into range instead of letting the kernel
    # assert, so a run SURVIVES the first bad batch and keeps reporting.
    # Diagnostic only -- output is not trustworthy on a round that reports a hit.
    FLLIPER_INDEX_RACE_GUARD_CLAMP = EnvBool(False)
    # Poll the guard counters every N scheduler iterations.
    FLLIPER_INDEX_RACE_GUARD_POLL = EnvInt(1)
    # Directory for the guard's durable per-rank counter dump. A rank that HANGS
    # never reaches an exception handler and never logs again, so a log line is
    # not a record for that failure mode -- a file is.
    FLLIPER_INDEX_RACE_GUARD_DIR = EnvStr("")
    # Force the overlap scheduler's WAR barrier onto its CONSERVATIVE form
    # (full wait_stream on the forward stream) instead of the fast-path
    # read-done event. bisection arm: if the crash disappears with this
    # set, the fast-path event is published before the forward's last read of
    # the shared pool.
    FLLIPER_WAR_BARRIER_FASTPATH = EnvBool(True)
    # PP: skip output send/recv when the entire batch consists of non-final chunked prefill requests,
    # since process_batch_result_prefill discards next_token_ids for those anyway.
    FLLIPER_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM = EnvBool(False)
    # PP: log the stage-boundary traffic every N crossings (0 = off). Counts
    # bytes and wall time at the two chokepoints every crossing passes through,
    # which is the only way to put a number on a boundary that spans two hosts.
    FLLIPER_PP_BOUNDARY_STATS = EnvInt(0)

    # PP: how many CONSECUTIVE passes a non-first rank may void because its
    # upstream launched nothing, while still deriving a batch of its own, before
    # the loop is refused by name (#801-spin; 0 or less disables the refusal).
    # A voided pass runs no forward, so a streak is time in which this rank
    # cannot have served anybody: specimen boot_802f_staged1_0822_1716 spun
    # 2353 of them in five seconds. 512 is roughly one second of that spin and
    # two orders of magnitude above any burst this corpus has measured.
    FLLIPER_PP_IDLE_VOID_STREAK_BOUND = EnvInt(512)
    #: Cadence gate for the at-arm pool census. The census walks the pool
    #: and the KV row-ownership map, which was affordable when an arm was rare;
    #: the 0827 window measured 69 cutovers in five minutes and one boot died
    #: in a CPU spin on this frame. Either admission opens the gate; setting
    #: BOTH to 0 restores the unconditional behaviour.
    FLLIPER_PP_ARM_CENSUS_EVERY_N = EnvInt(16)
    FLLIPER_PP_ARM_CENSUS_MIN_INTERVAL_S = EnvFloat(30.0)

    # PP: how long an UNDECLARED tensor-dict kind may hold the phase flip's
    # presence gate before it is retired loudly. Deliberately shorter
    # than the flip's 60 s presence deadline: an escape that expires after the
    # abandonment it exists to prevent is decoration, not an actuator. Kinds
    # with a declared disposition are unaffected -- see pp_stash_disposition.
    FLLIPER_PP_STASH_ESCAPE_S = EnvFloat(20.0)
    # apply PP0's uniform pass geometry instead of each rank's own
    # HiCache-derived width. Ships OFF, per precedent -- an unset env is
    # byte-identical to the pre-tree, and the boot that turns it on is
    # the one that proves it. The producer, the pin and the MIN run either way,
    # so the reports are measurable before the apply is trusted.
    # PP: how long the presence gate may keep waiting once EVERY clause of its
    # withhold reason is one no armed service turn can clear. The gate
    # holds four actuators; a reason outside all four cannot change while the
    # rank is in the gate, so the outcome after the full 60 s presence deadline
    # is identical to the outcome available in the first round -- the wait just
    # costs the whole group 60 s of serving. Shortened, not removed: a small
    # bound keeps the existing withdrawal protocol (may_withdraw, the race
    # re-check, _abandon_no_quorum) doing the abandoning, unchanged. Set to 0
    # to disable and fall back to the full presence deadline -- the off-switch
    # a guard needs to be provable in both directions.
    FLLIPER_PP_PRESENCE_FUTILE_S = EnvFloat(2.0)
    # slice 3: cache the pickled tensor-dict METADATA at the pipeline
    # stage boundary. At bs=1 the gloo-pickled metadata costs MORE than the
    # hidden-state payload itself (measured slice 2: 249 us vs 142 us
    # one-way), and the shapes are static per batch geometry -- so a repeat
    # crossing sends a 16-byte reference instead of size+pickle. Mirrored
    # sender/receiver caches stay in lockstep over the FIFO p2p channel.
    # Off by default (byte-identical wire protocol unless set).
    FLLIPER_PP_SHAPE_CACHE = EnvBool(False)
    FLLIPER_SCHEDULER_MAX_RECV_PER_POLL = EnvInt(-1)
    FLLIPER_EXPERIMENTAL_CPP_RADIX_TREE = EnvBool(False)
    FLLIPER_RADIX_FORCE_MISS = EnvBool(False)
    # 27b-queue-evict-1029: radix_eviction_policy=lru becomes QueueAwareStrategy (evict_policy.py) --
    # what no waiting request needs leaves first, then the waiters' prefixes the queue needs LATEST.
    # Order of eviction only, nothing computed changes. Default ON: offline simulation
    # (devtools/evict_sim_queue_aware_1029.py) not worse than LRU in any cell. 0 = plain LRU.
    FLLIPER_EVICT_POLICY_QUEUE_AWARE = EnvBool(True)
    FLLIPER_DYNAMIC_CHUNKING_SMOOTH_FACTOR = EnvFloat(0.75)
    FLLIPER_SCHEDULER_SKIP_ALL_GATHER = EnvBool(False)
    FLLIPER_SCHEDULER_DECREASE_PREFILL_IDLE = EnvBool(False)
    FLLIPER_KILLPG_ON_SCHEDULER_EXCEPTION = EnvBool(False)
    FLLIPER_PREFILL_DELAYER_MAX_DELAY_PASSES = EnvInt(None)
    FLLIPER_PREFILL_DELAYER_TOKEN_USAGE_LOW_WATERMARK = EnvFloat(None)
    FLLIPER_DATA_PARALLEL_BUDGET_INTERVAL = EnvInt(1)
    FLLIPER_REQ_WAITING_TIMEOUT = EnvFloat(-1)  # in seconds
    FLLIPER_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH = EnvBool(False)
    FLLIPER_REQ_RUNNING_TIMEOUT = EnvFloat(-1)  # in seconds
    FLLIPER_DISAGGREGATION_BOOTSTRAP_ENTRY_CLEANUP_INTERVAL = EnvInt(120)
    # Decode batches between SWA out-of-window evictions.
    FLLIPER_SWA_EVICTION_INTERVAL = EnvInt(128)
    # For non-streaming requests, the scheduler still flushes intermediate
    # output batches to the tokenizer manager every N decoded tokens so that
    # `first_token_time`/TTFT can be recorded. Lower this (e.g. to 1) to get
    # an accurate TTFT for benchmarking; the upstream default of 50 trades
    # off some TTFT-metric accuracy for less IPC overhead.
    FLLIPER_FORCE_STREAM_INTERVAL = EnvInt(50)

    # Test: pd-disaggregation
    FLLIPER_TEST_PD_DISAGG_BACKEND = EnvStr("mooncake")
    FLLIPER_TEST_PD_DISAGG_DEVICES = EnvStr(None)
    FLLIPER_TEST_FORCE_OPTIMISTIC_PREFILL_RETRY_PROB = EnvFloat(0.0)

    FLLIPER_TEST_SCRIPTED_RUNTIME = EnvBool(False)
    FLLIPER_TEST_SCRIPTED_RUNTIME_IPC_ADDR = EnvStr(None)
    FLLIPER_TEST_SCRIPTED_RUNTIME_OUT_OF_BAND_ERROR_PATH = EnvStr(None)
    FLLIPER_TEST_SCRIPTED_RUNTIME_SYS_PATH_ENTRY = EnvStr(None)

    # Model Parallel
    FLLIPER_USE_MESSAGE_QUEUE_BROADCASTER = EnvBool(True)
    FLLIPER_ONE_VISIBLE_DEVICE_PER_PROCESS = EnvBool(False)
    # Uneven TP: per-family weight vectors ("a,b,c", one positive integer
    # per TP rank). Take precedence over --rank-mlp-ratio /
    # --rank-moe-ratio when both are set. Emitted by the KV-pool
    # self-calibration as a restart hint. MLP = dense-MLP/shared-expert
    # family, MOE = fused expert-weight family.
    FLLIPER_UNEVEN_MLP_VECTOR = EnvStr(None)
    FLLIPER_UNEVEN_MOE_VECTOR = EnvStr(None)
    # WP3a: shard MoE experts by INDEX (whole experts per rank, pad expert at
    # local 0) under an uneven plan for non-GGUF quant paths too.
    # LEISTUNGSSCHALTER: --profile nextflash defaults it ON per group (registry
    # group_switch_defaults, pdflip/form.py); this global default stays (27B).
    FLLIPER_UNEVEN_MOE_EXPERT_SHARD = EnvBool(False)
    # WP8 expert lookahead (slotstream +11 % decode): a MoE block runs the
    # router of the block N steps AHEAD on its own stream and that block's
    # offload cache prefetches the predicted spill experts while the current
    # block computes. 0 = off (default, byte-identical path); 1 or 2 = distance.
    FLLIPER_MOE_EXPERT_LOOKAHEAD = EnvInt(0)
    # Ratio-weighted vocab sharding vector ("a,b,c", one positive integer
    # per rank) for VocabParallelEmbedding/ParallelLMHead; overrides
    # --rank-vocab-ratio when both are set. Unlike MLP/MOE this family
    # NEVER falls back to the base --rank-tp-ratio plan -- without a
    # vector, vocab sharding stays even (the classic layout).
    FLLIPER_UNEVEN_VOCAB_VECTOR = EnvStr(None)
    # Uneven DCP token-axis split vector ("a,b,c", one positive integer per
    # DCP rank). Overrides the budget-estimate vector resolve_cp_token_ratios
    # would otherwise derive. Emitted by the KV-pool self-calibration as a
    # restart hint (measured optimal from the actual per-rank profiled token
    # capacity); feeding it back on the next boot converges the per-rank KV
    # pools to the profiled optimum. Model-type-agnostic (keys off measured
    # capacity, which is dtype-independent).
    FLLIPER_UNEVEN_TOKEN_VECTOR = EnvStr(None)
    # "pin" (the vector is an assertion) or "seed" (an estimate the
    # measured optimum may supersede in-process). Unset reads as "pin", so a
    # process that never sets it behaves exactly as before.
    FLLIPER_UNEVEN_TOKEN_VECTOR_ROLE = EnvStr(None)
    # where the token vector came from -- the investigation, task id or
    # tool that produced it ("planner", "measured"). An ACTIVE vector
    # whose provenance names a RETRACTED investigation is refused at boot
    # (planner/retracted.py). Unset falls back to matching the vector's VALUE
    # against the values each retraction recorded, which is what catches a
    # retracted vector nobody declared a lineage for.
    FLLIPER_UNEVEN_TOKEN_VECTOR_PROVENANCE = EnvStr(None)
    # Log one per-rank residency census line once everything permanent is
    # resident (planner/residency_census.py). Read-only instrument for
    # calibrating the cut gate against exclusively-owned, measured bytes
    # instead of a fit; unset, the boot is byte-identical.
    FLLIPER_RESIDENCY_CENSUS = EnvBool(False)
    # Directory the census also writes itself to as JSON, one file per rank.
    # A later boot points --pp-solve-cut at it to solve the layer cut against
    # these measured bytes. Requires FLLIPER_RESIDENCY_CENSUS.
    FLLIPER_RESIDENCY_CENSUS_DIR = EnvStr(None)
    # Override the location of the MEASURED card-rate library that
    # --pp-solve-cut prices its stages from. Unset, the pass and the solver
    # agree on ~/.cache/flliper/card_library.json, beside the card probe
    # the rates are projected from. Set it to point a boot at an artifact
    # measured elsewhere -- the rates are keyed by card UUID, so an artifact
    # from another rig is visibly not this rig's.
    FLLIPER_CARD_LIBRARY = EnvStr(None)
    # Override the location of the PER-STAGE measurement canon (second
    # half) that the stage table promotes solved candidates from: the
    # measured gain over the reference stage, the band that gain was taken
    # against, and the instrumented flip cost. Unset, the store sits beside
    # the card library above, and its EXISTENCE is the gate -- no file means
    # the old path, where an unmeasured candidate refuses the table by
    # name. Records are keyed by the sorted card-UUID set plus the checkpoint,
    # so a record from another rig or another model is refused rather than
    # borrowed. Written by planner/stage_measure_pass.py.
    FLLIPER_STAGE_MEASUREMENTS = EnvStr(None)
    # Record, per rank, the driver-visible free-memory MINIMUM reached in each
    # load state the rank actually serves (planner/transient_census.py), and
    # write it beside the residency census. The cut gate funds the WORST
    # measured state, because a transient measured under one load state does
    # not transfer to another -- a scalar measured at a prefill trigger
    # admitted cuts that broke the corridor under a mixed soak, twice. Uses
    # FLLIPER_RESIDENCY_CENSUS_DIR for its output. Unset: byte-identical.
    FLLIPER_TRANSIENT_CENSUS = EnvBool(False)
    # Sample one batch in this many for the transient census above.
    FLLIPER_TRANSIENT_CENSUS_STRIDE = EnvInt(8)
    # Force a fresh stage-0 hardware micro-probe for --rank-tp-ratio
    # auto-performance, ignoring the cached profile under ~/.cache/flliper.
    FLLIPER_PERF_REPROBE = EnvBool(False)
    # Wall-clock cap (seconds) on the WHOLE stage-0 probe subprocess.
    FLLIPER_PERF_PROBE_TIMEOUT_S = EnvFloat(600.0)
    # Wall-clock cap (seconds) on the NETWORK phase of the stage-0 probe (the
    # pairwise NCCL link matrix). The phase joins a process group, so it is
    # the one part of the probe that can wait on something other than this
    # rig's own hardware; without a cap it inherits torch's 600 s default
    # process-group timeout and charges it to every boot. On expiry the probe
    # keeps the per-card measurements, stores the reason next to the empty
    # link table, and returns.
    FLLIPER_PERF_PROBE_LINK_TIMEOUT_S = EnvFloat(45.0)
    # Skip the link matrix entirely (per-card measurements only).
    FLLIPER_PERF_PROBE_SKIP_LINKS = EnvBool(False)
    # Refit seam for the parse-time cost model (uneven_perf.PerfCalibration).
    # The stage-0 probe MEASURES per-card GEMM/membw/GEMV rates on every
    # machine; the four scalars below are the model's FITTED/ASSUMED
    # constants, fitted on the reference rig only. On other hardware they are
    # a hypothesis — refit them there (recipe in the PerfCalibration
    # docstring) and set the result here instead of editing code. Unset
    # (None) keeps the shipped reference-rig values.
    FLLIPER_PERF_DECODE_GEMV_RESIDUAL_EXP = EnvFloat(None)
    FLLIPER_PERF_DECODE_PEAK_COMPRESSION_EXP = EnvFloat(None)
    FLLIPER_PERF_DECODE_NONWEIGHT_FRACTION = EnvFloat(None)
    FLLIPER_PERF_PREFILL_INVARIANT_FRACTION = EnvFloat(None)
    # Override seam for the absolutely-free VRAM corridor (MiB per card)
    # as the PLANNER prices it in the fundability gate. Not a measurement and
    # not rig-fitted: it is the policy "a boot must leave this much
    # unallocated on every card". The single definition is
    # registry.ledger.DEFAULT_CORRIDOR_BYTES (400 MiB), which the ledger
    # daemon exposes as --corridor-mib; unset (None) reads that one.
    FLLIPER_PLANNER_CORRIDOR_MIB = EnvInt(None)

    # --- barlink: vendor-neutral host-staged collectives ---------
    # Route this group's TP collectives over barlink instead of NCCL. Needed
    # when a TP group spans GPUs with no common device collective library
    # (mixed NVIDIA + AMD); also forceable on a homogeneous group, where it
    # exercises the identical code path (on P2P-less consumer cards NCCL
    # already stages through the host, so the data movement is the same).
    # OFF by default -- with this unset the dispatch is byte-identical to
    # stock flliper.
    #
    # RANK-UNIFORMITY: every FLLIPER_BARLINK* variable below MUST be set to the
    # same value on every rank of the group. Divergence does not produce a
    # wrong answer, it deadlocks -- the transports agree on a per-chunk flag
    # protocol, and a rank that took a different branch never publishes the
    # flag its peers spin on.
    FLLIPER_BARLINK = EnvBool(False)
    # Data plane: "device" (GPU-driven DMA + spin kernels, CUDA-graph
    # capturable), "host" (GPU-driven zero-copy over ONE pinned, portable
    # host segment -- two kernels per op, no host sync, also capturable),
    # "shm" (CPU-orchestrated pinned staging), "gloo" (TCP, also multi-node)
    # or "ucx" (RDMA, multi-node; same host-staged semantics as gloo). The
    # CPU transports synchronize with the host and therefore require
    # --disable-cuda-graph.
    FLLIPER_BARLINK_TRANSPORT = EnvStr("device")
    # per-peer transport override, for A/B against the default per-link
    # policy (NCCL on fast edges where BAR1 is measured to lose, BAR1 on x4
    # edges where it wins). Comma separated, keys are RANKS -- never CUDA
    # ordinals: "all=nccl_sendrecv", "0>1=bar1_p2p", or both, with an explicit
    # pair beating "all". Unset -> the default policy, which on a tree without
    # a BAR1 p2p kernel degrades every BAR1 edge to NCCL and says so loudly.
    # Forcing bar1_p2p while that kernel is absent REFUSES rather than
    # degrading: a silent fallback would answer a different A/B than the one
    # asked. See barlink_peer_transport.py.
    FLLIPER_BARLINK_PEER_MAP = EnvStr(None)
    # path dispatcher (skeleton): size/load-aware path choice with
    # saturation overflow. Default off; even when on, decisions fall back to
    # the status-quo class choice until measured rate tables are loaded
    # (placeholder neutrality), so enabling it is byte-identical today.
    FLLIPER_BARLINK_PATH_DISPATCHER = EnvBool(False)
    # the ranks of one group build their extensions per CUDA toolkit: CUDA 13 has no code for a V100 any more, so a V100 beside newer cards has a build of its own, with CUDA 12 (barlink_device._arch_class).
    # 0 = one build for the cards of all ranks, as before, which needs a toolkit that knows them all. Read while the first extension is built.
    FLLIPER_BARLINK_BUILD_PER_TOOLKIT = EnvBool(True)
    # Per-rank shared-memory slot size (MiB) for payload staging.
    FLLIPER_BARLINK_SLOT_MIB = EnvInt(64)
    # Chunk size (MiB) of the gloo data-plane pipeline.
    FLLIPER_BARLINK_CHUNK_MIB = EnvInt(8)
    # -- what happens when the configured transport does not cover a
    # message class at its size: "warn" (log once per operation and size
    # class, answer on the inline host-staged gloo plane) or "refuse" (stop
    # the group). Published by --barlink-uncovered-class and read ONCE per
    # communicator at build time, so it is rank-uniform by construction.
    # "warn" stays the library default: a default that aborts on a new
    # operating point can brick a boot, and with the derived round bound a
    # fallback now only happens where bar1 genuinely would be slower.
    FLLIPER_BARLINK_UNCOVERED_CLASS = EnvStr("warn")
    # Chunk size (MiB) of the device transport's dual-stream pipeline.
    # Unset -> calibrated at startup (a collective sweep; see the
    # rank-uniformity note above -- set it on all ranks or on none).
    FLLIPER_BARLINK_PIPE_CHUNK_MIB = EnvStr(None)
    # Upcast half dtypes to fp32 for the gloo-plane reduction, to match
    # NCCL numerics.
    FLLIPER_BARLINK_FP32_REDUCE = EnvBool(True)
    # RS+AG chunk-ownership weights for world >= 3 ("a,b,c", one positive
    # integer per rank). Unset -> measured from per-rank slot DMA bandwidth
    # at startup, so a slow PCIe link owns fewer reduce-scatter chunks.
    FLLIPER_BARLINK_RSAG_SHARES = EnvStr(None)
    # --- host transport (pinned portable host memory, GPU-driven) ----------
    # Per-rank staging slot (MiB). Unset -> inherit FLLIPER_BARLINK_SLOT_MIB, so
    # there is one knob for the common case and a second only when the host
    # transport should differ. The segment holds TWO slots per rank (the
    # double buffering that removes a third kernel from every collective),
    # so it costs 2 x world x this.
    FLLIPER_BARLINK_HOST_SLOT_MIB = EnvStr(None)
    # Per-ordered-pair send/recv buffer (MiB), also double-buffered. 0
    # disables point-to-point, and the transport then DECLINES send/recv in
    # handles() rather than discovering the missing buffer later.
    FLLIPER_BARLINK_HOST_P2P_MIB = EnvInt(4)
    # Grid width of the host transport's two data kernels. Its payloads are
    # latency-bound; more blocks buy nothing below ~1 MiB and cost tail
    # latency. Rank-uniform like every knob in this block.
    FLLIPER_BARLINK_HOST_BLOCKS = EnvInt(32)
    # --- ucx transport (RDMA data plane) -----------------------------------
    # Which libucp to load. Unset -> the system "libucp.so.0". Point this at a
    # side-by-side install to satisfy the transport's version-parity check
    # when the hosts ship different UCX releases, e.g.
    # "/opt/ucx116/lib/libucp.so.0"; libucs/libuct are pre-loaded from the
    # same directory, so LD_LIBRARY_PATH is not additionally needed.
    # Mixed releases are REJECTED at rendezvous -- UCX's UCP wire address
    # format is not compatible across them and fails as "invalid bandwidth
    # 0.00".
    FLLIPER_BARLINK_UCX_LIB = EnvStr(None)
    # Largest single UCX transfer (MiB). Chunks of one collective step are
    # posted and progressed together, so this caps per-request footprint
    # without costing extra round trips.
    FLLIPER_BARLINK_UCX_CHUNK_MIB = EnvInt(4)
    # all_reduce payload (KiB) at or above which the one-step flat exchange
    # gives way to a ring. Below it latency beats bandwidth; above it the
    # flat exchange's (W-1) payloads per direction dominate. Measured
    # crossover on a cross-rig world-4 group is ~22 KiB (task), so a
    # speculative verify all-reduce sits on the ring side and a bs=1 decode
    # all-reduce on the flat side.
    FLLIPER_BARLINK_UCX_RING_KIB = EnvInt(24)
    # Deprecated MiB spelling of the same threshold; still honoured, and it
    # wins when both are set.
    FLLIPER_BARLINK_UCX_RING_MIB = EnvInt(None)
    # Same switch for all_gather (KiB); 0 disables the ring entirely. This
    # ring saves no bytes -- the flat exchange already moves the (W-1) * n
    # every rank must receive, in one round trip -- but it saves the single
    # UCX worker per rank from progressing 2(W-1) simultaneous requests.
    # Measured crossover cross-rig at world 4 is ~32 KiB (task), so a
    # bs=1 decode gather stays flat and a 4-token verify gather rings.
    FLLIPER_BARLINK_UCX_AG_RING_KIB = EnvInt(32)
    # Largest host-side pass in elements that stays on the calling thread;
    # above it torch dispatches a CPU->CPU copy_/add_ through at::parallel_for.
    # Co-located TP ranks enter their host passes together, so the OpenMP
    # region's join lands on a descheduled thread and the 128 -> 256 KiB step
    # cost milliseconds. 0 restores the unchunked passes.
    FLLIPER_BARLINK_UCX_GRAIN_ELEMS = EnvInt(32768)
    # Seconds before a pending UCX request is declared stuck. Guards against
    # a silent hang when a peer dies or the ranks disagree about the
    # collective sequence.
    FLLIPER_BARLINK_UCX_TIMEOUT_S = EnvInt(300)
    # Overlap the MLP all-reduce with the layer boundary: issue it
    # asynchronously at down_proj, complete it in the next layer's
    # prepare_attn (rides the fuse_mlp_allreduce seam). Requires the ucx
    # transport; rank-uniform like every other flag in this block.
    FLLIPER_BARLINK_UCX_OVERLAP = EnvBool(False)
    # Token-slice pipelining of the TP all-reduce. Splits a
    # row-parallel layer's token axis so slice i's transfer occupies the wire
    # during slice i+1's GEMM. Eager prefill only; the saving is bounded by
    # the layer's own GEMM time, never by the transfer term. Off by default:
    # when unset, RowParallelLinear.forward reads this bool and nothing else
    # changes. RANK-UNIFORM, like every flag in this block -- the slice count
    # is part of the collective sequence, so ranks that disagree deadlock.
    FLLIPER_TP_AR_PIPELINE = EnvBool(False)
    # Upper bound on the slice count. Caps the K*latency term that grows with
    # K and bounds the extra launch traffic per layer.
    FLLIPER_TP_AR_PIPELINE_MAX_SLICES = EnvInt(8)
    # Below this token count a forward stays unsliced. Keeps decode (and any
    # short extend) on the untouched path, where there is no transfer to hide
    # anything behind.
    FLLIPER_TP_AR_PIPELINE_MIN_TOKENS = EnvInt(256)
    # Force a fixed slice count instead of deriving it from the measured cost
    # model. 0 = derive. For A/B arms that need K held constant, not for
    # production tuning.
    FLLIPER_TP_AR_PIPELINE_SLICES = EnvInt(0)
    # Deferred join (task). Issues a layer's all-reduce on the comm
    # stream at the site that already owned it and joins at the first
    # consumer, so the transfer runs under everything in between. Independent
    # of FLLIPER_TP_AR_PIPELINE: that one hides a collective under the
    # producing GEMM, this one under the issue-to-join window. Window 8
    # showed the production model's dominant all-reduce is the MoE layer's
    # own reduce, which the in-call hook never sees. RANK-UNIFORM.
    FLLIPER_TP_AR_PIPELINE_DEFERRED = EnvBool(False)
    # Minimum token count for the deferred issue. Below it the collective is
    # too small for the handle bookkeeping to pay for itself.
    FLLIPER_TP_AR_PIPELINE_DEFERRED_MIN_TOKENS = EnvInt(256)
    # Number of independent UCX contexts/workers per rank for the collective
    # plane (task). 2 splits the flat exchange's peers over the two
    # workers by the symmetric (rank + peer) % ways rule, so no rank has all
    # 2(W-1) requests of a decode collective on one progress engine. Measured
    # cross-rig at world 4: -7.6 % all_reduce and -8.1 % all_gather at the
    # 20 KiB bs=1 decode size, neutral (within noise) at every ring size.
    # Default 1 -- the transport also runs single-host over loopback/shm,
    # where a second context has no peers to spread. RANK-UNIFORM and more
    # strictly so than most: a rank that disagrees posts where nobody is
    # listening, which hangs rather than returning a wrong answer. Checked at
    # rendezvous before any endpoint exists.
    FLLIPER_BARLINK_UCX_WORKERS = EnvInt(1)
    # Additionally run the RING half each way round, one direction per worker
    # (needs ..._WORKERS >= 2). Measured negative on this link -- a ring step
    # is two requests in lock step, so there is no concurrency for a second
    # worker to expose, and halving the bytes per hop buys nothing where the
    # bytes were never the cost. +17 % on an 80 KiB all_reduce.
    # Kept as the A/B control and for links where the bytes DO dominate.
    FLLIPER_BARLINK_UCX_RING_BIDIR = EnvBool(False)
    # --- peer liveness for the collective family ---------------------------
    # A rank that dies leaves its peers spinning: the gloo cpu_group every
    # barlink handshake runs on is built with a hardcoded 7200 s timeout, and
    # the BAR1 spin kernels carry only a rank-local cycle deadline whose
    # expiry writes a status word nothing reads. These four knobs bound both
    # sides. 0 restores the previous, unbounded behaviour exactly.
    #
    # Rank-uniform like the rest of this block, and more strictly so than
    # most: the deadline decides WHEN a rank gives up, and ranks that give up
    # minutes apart turn one clean group failure into a cascade.
    FLLIPER_BARLINK_PEER_LIVENESS = EnvBool(True)
    # Seconds a host-side wait may make no progress before it gives up. Scaled
    # by FLLIPER_JIT_COLD_BUILD_TIMEOUT_MULT while the cold-build window is
    # open, so a first boot on an empty kernel cache does not trip it.
    FLLIPER_BARLINK_PEER_TIMEOUT_S = EnvFloat(120.0)
    # How often a stalled wait, and the watchdog thread, may ask whether the
    # peer processes still exist. One kill(pid, 0) per peer, ~1 us.
    FLLIPER_BARLINK_PEER_PROBE_S = EnvFloat(1.0)
    # Whether the watchdog thread runs. It is what ends a DEVICE-side spin:
    # no host code runs inside a captured graph replay, so somebody outside
    # the collective has to write the abort word the kernels poll.
    FLLIPER_BARLINK_PEER_WATCHDOG = EnvBool(True)

    # --- per-message-class link selection ----------------------
    # Env spelling of --collective-net-small / --collective-net-bulk. Set
    # either directly or let server-args resolution export it; the flag and
    # the variable carry the same value, and a value already present in the
    # environment is never overwritten.
    #
    # NOT rank-uniform, unlike the FLLIPER_BARLINK* block above: the value is a
    # local device NAME, and the two ends of a link are normally called
    # different things (rocep4s0f1 on one host, rocep1s0f1 on the other).
    # What must match is the wire, not the string.
    #
    # SMALL pins the barlink UCX collective context (small AND large TP
    # collectives -- they share one context, see barlink_ucx.py), BULK reaches
    # the transfers that have a transport of their own: PD-KV / HiCache, by
    # seeding --disaggregation-ib-device when that is unset. On a host with
    # one line both are pointless; the payoff is a host with two, where a
    # FEC-free link wins on small-message latency while a wider one wins on
    # bulk bandwidth.
    FLLIPER_COLLECTIVE_NET_SMALL = EnvStr(None)
    FLLIPER_COLLECTIVE_NET_BULK = EnvStr(None)
    # Comma-separated bundle indices for Ray Custom PG mode (e.g., "0,1,2,7").
    FLLIPER_RAY_BUNDLE_INDICES = EnvStr("")
    # Override the distributed init method used by torch.distributed.init_process_group.
    # Set to "env://" to use an externally-created TCPStore via MASTER_ADDR/MASTER_PORT.
    FLLIPER_DISTRIBUTED_INIT_METHOD_OVERRIDE = EnvStr(None)
    FLLIPER_TCP_STORE_PORT = EnvInt(29600)

    # Base port hint for ephemeral sockets (ZMQ, SHM broadcaster, etc.).
    # When set, get_open_port() and shm_broadcast search upwards from this
    # value instead of asking the OS for a random port.  Useful to keep all
    # fLLiper ports in a predictable range behind a firewall.
    FLLIPER_PORT = EnvInt(None)

    # Tool Calling
    FLLIPER_FORWARD_UNKNOWN_TOOLS = EnvBool(False)

    # Native web search (Exa). EXA_API_KEY is the vendor BYOK credential
    # (kept as-is, not renamed to FLLIPER_*); the FLLIPER_EXA_* knobs tune the
    # request defaults for the built-in GPT-OSS web_search tool.
    EXA_API_KEY = EnvStr(None)
    FLLIPER_EXA_NUM_RESULTS = EnvInt(10)
    FLLIPER_EXA_SEARCH_TYPE = EnvStr("auto")
    FLLIPER_EXA_INCLUDE_HIGHLIGHTS = EnvBool(True)

    # Hi-Cache
    # Deadline (seconds) for the per-step HiCache control collectives. The gloo
    # cpu_group they run on defaults to a two-hour timeout, so a rank whose peer
    # died of OOM would otherwise sit in all_reduce for hours; on expiry the
    # surviving rank raises HiCacheCollectiveTimeoutError instead. <= 0 restores
    # the unbounded blocking wait.
    FLLIPER_HICACHE_COLLECTIVE_TIMEOUT_S = EnvFloat(600.0)
    # H62 (NF D rounds): cadence of the retired-prefetch agreement
    # (UnifiedRadixCache.drain_retired_prefetch, one gloo MIN all_reduce per
    # scheduler iteration on a multi-rank attention group, outside
    # check_hicache_events). 1 = every round (unchanged); N > 1 = every round
    # while any rank names a retired record, every N-th round while none does.
    FLLIPER_HICACHE_RETIRED_AGREE_EVERY = EnvInt(1)
    # the pin budget, 0 = unbounded. Read once when the store builds
    # its PinLedger; a checkpoint that would cross it is refused by name.
    FLLIPER_HICACHE_PIN_BUDGET_BYTES = EnvInt(0)
    FLLIPER_HICACHE_HF3FS_CONFIG_PATH = EnvStr(None)
    FLLIPER_HICACHE_DECODE_OFFLOAD_STRIDE = EnvInt(None)
    FLLIPER_HICACHE_FILE_BACKEND_STORAGE_DIR = EnvStr(None)
    # File-backend LRU eviction (opt-in; sizes accept SI/IEC suffixes, "0" disables).
    FLLIPER_HICACHE_FILE_BACKEND_MAX_SIZE = EnvStr(None)
    FLLIPER_HICACHE_FILE_BACKEND_EVICTION_RATIO = EnvFloat(0.9)
    # 29.09. (27B S1 dkr27browauthoritynopinbar1fs09291638, flip 13->14 7,05 s): the L3 cap eviction ran INSIDE
    # reserve() on the backup thread -- one run from the cap down to cap x ratio (6.3 GB, ~170k unlinks, 4.8 s) --
    # and the sleep flush's #1068 RESET JOIN waited for it. On: reserve() evicts only what ITS write needs, and a
    # background thread "l3_evictor" (never in the RESET JOIN set) brings the directory down to cap x ratio in
    # short lock-held batches, woken once the directory passes the midpoint between ratio and the cap.
    # Default ON since the metal proof (29.09. 27B dkr27browauthorityl3cap10bar1fs09292016, cap 10 GB: 22 background
    # runs ~1 s each off the reset-joined threads, 23 flips interleave max 2.34 s, needle MATCH; a
    # proven performance switch is default on). Off: byte-identical old path, the whole run stays in reserve().
    FLLIPER_HICACHE_FILE_BACKEND_EVICT_OFFPATH = EnvBool(True)
    # 30.09. (NF y3u 5bedac26f1, pdflip-0-5): the L3 LRU evicted the QSA index page of a KV page alone -- D's owner
    # unlinked 8 `{h}.qsa_indexer` files whose KV pages stayed on disk (index order: QSA, KV),
    # so D's resume and P's reroute both capped at 47 of 1996 pages and P re-prefilled 127813 tokens.
    # On: the QSA index page of a KV page that is on disk is never the victim; it leaves together with its KV page.
    # Off: byte-identical old path (every file its own LRU entry).
    FLLIPER_HICACHE_L3_SIDECAR_PAIR_EVICT = EnvBool(True)
    # L3-READ-RECENCY-1014 (NF h13, D.log TP0 'HiCacheFile EVICTION-BG reclaimed 7546953728 B'): the
    # storage owner rebuilds its LRU from snapshot + journal lines (C/E: write times) and, since the 28.09.
    # journal index, never walks st_mtime again -- so a page the SIBLING group only READS (P's leg-1 store
    # read of a prefix D serves from its device; utime lands on the inode only) stays at its write time and is
    # the first victim. On: every read hit also journals a ``T`` (touch) line, at most one per page and writer
    # per FLLIPER_HICACHE_L3_JOURNAL_TOUCH_S, and the owner's wake / attach move a touched page to MRU.
    # Off: byte-identical old journal (R/C/A/E only).
    FLLIPER_HICACHE_L3_JOURNAL_TOUCH = EnvBool(True)
    FLLIPER_HICACHE_L3_JOURNAL_TOUCH_S = EnvFloat(30.0)
    FLLIPER_HICACHE_FILE_BACKEND_MIN_FREE_SPACE = EnvStr("0")
    # Enable client-side metadata caching to optimize filesystem checks (e.g. for Lustre/NFS/FUSE)
    FLLIPER_HICACHE_FILE_BACKEND_ENABLE_METADATA_CACHE = EnvBool(False)
    # Positive cache TTL for filesystem metadata lookups (-1 disables positive expiration)
    FLLIPER_HICACHE_FILE_BACKEND_METADATA_TTL = EnvFloat(5.0)
    # age at which an orphaned canonical partial page/blob (.part706 and
    # its .slots706 marker) is reaped at attach. Must stay comfortably longer
    # than the time all writers of one page need, or a live partial is reaped
    # from under a stage that is still filling it.
    FLLIPER_HICACHE_CANONICAL_PARTIAL_TTL_S = EnvFloat(3600.0)
    # size of the reusable, budget-REGISTERED read-buffer ring per pool.
    # 0 (default) keeps today's per-read fresh pinned allocation, which the
    # joint budget cannot see. A positive value declares capacity x page bytes
    # to the registry at first use, so the read path's pinned footprint becomes
    # a number the budget can refuse.
    FLLIPER_HICACHE_READ_BUFFERS = EnvInt(0)
    # cap on the #969G key-trace, in LINES. 0 -> the built-in 20000.
    # Not a rate limit: past the cap the suppressed count is printed, so an
    # absence in the trace is always readable against a named denominator.
    FLLIPER_HICACHE_KEY_TRACE_CAP = EnvInt(0)
    # free-space floor, in bytes, below which the canonical write
    # protocol refuses rather than risking ENOSPC in the middle of a
    # multi-writer page assembly. 0 (default) keeps today's behaviour, where
    # the only protection is the LRU evictor's watermark -- which is disabled
    # unless --hicache-storage-backend-extra-config sets a cap or a min-free.
    FLLIPER_HICACHE_CANONICAL_MIN_FREE_BYTES = EnvInt(0)
    # slice 2: ceiling on bytes pinned by conversation checkpoints. Pinned
    # bytes are bytes eviction can never reclaim, so a checkpoint whose pins
    # would cross this is REFUSED with the numbers rather than quietly turning
    # the cache into a pin museum. 0 = no ceiling.
    FLLIPER_HICACHE_PIN_BUDGET_BYTES = EnvInt(0)
    # Cap on OUTSTANDING eviction-time demotions to the disk tier, and
    # the on/off switch (0 = off, today's behaviour). Eviction runs under
    # memory pressure, so demotion enqueues onto the existing backup queue and
    # DROPS beyond this cap rather than queueing without limit -- a dropped
    # demotion is a later miss, never corruption.
    FLLIPER_HICACHE_DEMOTE_ON_EVICT = EnvInt(0)
    # H2 (23.09.): issue a write op with its device indices left on the card
    # when every pool of the op can take them (arena KV/mamba, QSA page rows)
    # instead of the io_backend=direct normalisation, whose device_indices.cpu()
    # blocks the scheduler thread until the card's queued forward finished.
    # False restores the old normalisation for every op (the fallback form).
    FLLIPER_OPT_HICACHE_DEVICE_INDEX_WRITE = EnvBool(True)
    # H2: run the first N chunk publishes under torch's sync-debug "warn" mode
    # and log each implicit synchronising call site once (H2-SYNC-SITE). 0 = off.
    FLLIPER_DEBUG_HICACHE_SYNC_TRACE = EnvInt(0)
    # fnFL2 H74 (x172): each rank drains its OWN storage-write acks, the full
    # ready count -- no MIN over the TP group. The MIN presumed that every TP
    # rank issues the same store writes; Form A does not (TP0's arena staging
    # pool vs the workers' plain host pool, TP0's mamba pin budget), so a rank
    # with one write more than its peers kept that ack forever: ongoing_backup
    # never emptied, hicache_backup(1) refused every /flush_cache and the front
    # stopped with W3. The revoke and host-release drains keep the MIN. False
    # restores the MIN for the backup acks too.
    FLLIPER_PDFLIP_ENABLE_LOCAL_BACKUP_ACK_DRAIN = EnvBool(True)
    # S83 (rc18 boot ..._1019_200330, D: TP1/TP2 queue=4160 arena references in
    # host_mem_release_queue, TP0 queue=0; 1249 KV-arena slots pinned by those queued references
    # alone; #1470 ARENA-FULL-STOP FLUSH-UNBACKED nodes=16 tokens=8512): the
    # host-release drain counts the group MIN, and on Form A TP0 releases its arena references at
    # once while the workers queue theirs -- the MIN is 0, the workers' references wait for the
    # reset. True: after every group drain (and before each flush round) each rank gives back
    # the ARENA references still queued on it (an arena row names a reader reference, not an
    # allocation: no mirrored allocator to keep in step); the non-arena rows stay queued in place
    # for the MIN. False restores the MIN-only release.
    FLLIPER_PDFLIP_RELEASE_QUEUE_LOCAL_REFS = EnvBool(True)
    # S86 (rc19 boot ..._1019_230333, D: ARENA-REF-HOLDERS tree=6409 queue=0 -- the trees'
    # references alone pinned the KV arena; #1427 ARENA-DROP freed=0, arena_claim
    # ARENA-FULL-STOP, FLUSH-UNBACKED nodes=17 tokens=13632 with three park-end chains): at the sleep leg,
    # after the group drain and before the sleep flush (group D), every rank gives back the arena
    # references of its device-resident nodes whose every page has a proven L3 copy, agreed over the
    # group (MAX of the veto vector; digest + barrier after), so the flush finds room for the
    # nodes with no copy. A page without an L3 copy is never released (pdflip/sleep_l3_release.py).
    # False: the sleep flush as before.
    FLLIPER_PDFLIP_SLEEP_L3_RELEASE = EnvBool(True)
    # fnFL2 H74 (x172): on a TP group the publish split window is the
    # chunk (4096, page-aligned) on every rank instead of a quarter of the
    # rank's OWN host pool -- x172 split a 6080-token node into 4096 + 1984 on
    # TP0 (arena staging pool, 4096 rows) and not on TP1/TP2 (353,600-row host
    # pool, window 86,016): one node and one store write more on TP0, a tree
    # that no longer has the same nodes on every rank. Single-rank groups (P,
    # PP stages) keep the quarter-of-the-pool window. False restores the
    # per-rank window.
    FLLIPER_PDFLIP_ENABLE_TP_UNIFORM_PUBLISH_WINDOW = EnvBool(True)
    # H98 (rc2.1k, rc9l/rc9m): on a Form A group (--rank-role) the attention
    # host is the ONLY authority for prefix match, anchor verdict and resume
    # depth. The expert workers hold no KV, mamba or host bytes (0.00 GB pools,
    # null storage tier), so their radix tree is bookkeeping: in the RU/H97
    # usable-match reduce they vote their KV reach (MIN-neutral wherever they
    # can follow) and abstain in the MAX arm, and at admission they adopt the
    # group depth on the KV path without their own anchor rule
    # (tp_match_floor.follow_rematch, line 'RU FORM-A FOLLOW'). Only read when
    # a Form A role plan is installed; False restores the H97 votes, byte-
    # identical to 138d9df01c.
    FLLIPER_PDFLIP_ENABLE_FORM_A_TP0_FOLLOW = EnvBool(True)
    # Form B ("host + peers + RAM tier", nf-formb-design-1025.md, WP10). Set ONLY by the launcher's --formhp mode
    # (pdflip/formhp_launch.py publishes them into group D's env); every default below is the Form-B-off state, so a
    # tree that never passes --formhp is byte-identical. FLLIPER_FORMHP marks the layout (one group, no P, no
    # front, no flip, KV on the host); the others are the launch-time choices that profile nf-nvfp4-b makes by
    # default (DFlash2 drafter, dense set and head in checkpoint precision BF16 since formhp-densebf16-1030, KLD report on).
    # Consumers: WP3 tier map / WP8 dense quant / WP11 worker forward (not merged yet).
    FLLIPER_FORMHP = EnvBool(False)
    # FORMHP-WEIGHTS-POOL (pdflip_memory_saver.weights_never_sleep): 1 = the weights of a Form B server without a memory saver get an allocator pool of their own again, whose free blocks
    # (852 MiB on the 422B's 5090) never go back to the driver. Read at the start. The Qwen's server runs with a memory saver: no effect there
    FLLIPER_FORMHP_WEIGHTS_OWN_POOL = EnvBool(False)
    # "dflash2" | "mtp" (selected at launch, not at runtime)
    FLLIPER_FORMHP_DRAFTER = EnvStr("dflash2")
    # formhp-densebf16-1030: the dense set (self_attn, linear_attn) and lm_head stay in the ORIGINAL CHECKPOINT precision by
    # default.
    # The dealignai NVFP4 export lists
    # embed_tokens, mtp.*, *.self_attn.*, *.linear_attn.*, *.mlp.gate*, shared_expert(+gate), *hyper_connection*, *.ple.*,
    # visual and lm_head in quantization_config.ignore: all of it ships BF16 (the PLE n-gram table ships F8_E4M3 itself),
    # only the routed experts are NVFP4. So the default is "bf16" here and for the head; the plan books the BF16 dense post
    # and the full BF16 embed+head (formhp_plan.solve_form_hp: the host's expert slots shrink by the difference).
    # "bf16" (default, kept as shipped) | "fp8" (online FP8 E4M3 per channel of the BF16 dense set, W8A16; the pre-1030
    # default, now a MEASUREMENT switch) | "int8g32" (formhp-int8g32-1030, MEASUREMENT only:
    # INT8 + one bf16 scale per 32 weights (Q8_0 style), W8A16 in decode and
    # prefill on GPTQ-Marlin uint8b128 group 32; layers/quantization/formhp_dense_int8g32.py)
    FLLIPER_FORMHP_DENSE_QUANT = EnvStr("bf16")
    # "bf16" (default, formhp-densebf16-1030: the checkpoint's BF16 lm_head) | "fp8" | "int8g32" (measurement switches); the
    # launcher sets it to follow the dense switch unless named -- named, it is independent of the dense switch
    # (formhp-int8g32-1030: any pair, so the head and the dense set are measured apart)
    FLLIPER_FORMHP_HEAD_QUANT = EnvStr("bf16")
    # formhp-draftq-1030 (MEASUREMENT switch): the
    # DFlash2 drafter's linears online at load -- "bf16" (default, as shipped, nothing armed) | "fp8_w8a8" (cutlass
    # fp8_scaled_mm, per-token e4m3 act) | "fp8_w8a16" (Marlin FP8) | "int8_w8a16" (GPTQ-Marlin 8 bit) | "int8_w8a8"
    # (sgl int8_scaled_mm). Form B host only; boot line FORMHP-DRAFT-QUANT (formhp_draft_quant.py).
    FLLIPER_FORMHP_DRAFT_QUANT = EnvStr("bf16")
    # ---- D4-M1 formhp-mtpfmt-1104 (drafter
    # requantisation allowed; the MAIN model stays as the checkpoint ships it). The MTP drafter's
    # format on the Form B host (drafter=mtp only; formhp_mtp_basalt.py): "q2q8" (default: Basalt's drafter -- routed experts Q2_0 from
    # our BF16 experts, bit-identical to Basalt's mtp/experts section; projections Q8_0 from FLLIPER_FORMHP_MTP_DENSE) | "nvfp4"
    # (fallback: NVFP4 W4A16 on the main experts' Marlin path, dense BF16) | "ckpt" (the checkpoint's MTP as it ships: nvidia/...-NVFP4 =
    # FP8 experts in 128x128 blocks + BF16 rest; a BF16 export = BF16). "bf16" is ckpt's name until qwen-mtp-1224 and still means it.
    FLLIPER_FORMHP_MTP_FORMAT = EnvStr("q2q8")
    # q2q8 only: "basalt_tuned" (default: Basalt's self-distilled mtp/dense, sha256 dfe18647...) | "basalt_orig" (Basalt's Q8_0 of the
    # original MTP dense, c724dc0b...) | "own" (our Q8_0 of our checkpoint's MTP dense). A missing or mismatching file -> "own", named.
    FLLIPER_FORMHP_MTP_DENSE = EnvStr("basalt_tuned")
    # q2q8 only: "basalt" (default: the routed experts from Basalt's mtp/experts section, sha256 09398406...; needed for checkpoints that
    # ship the MTP experts quantised, e.g. nvidia/...-NVFP4's FP8 blocks) | "own" (our Q2_0 of the checkpoint's BF16 MTP experts)
    FLLIPER_FORMHP_MTP_EXPERTS = EnvStr("basalt")
    # the Q2_0 MoE of the MTP drafter runs its Triton mat-vec up to this many tokens; above it (eager prefill-sized forwards) the torch
    # reference (layers/moe/formhp_mtp_q2_moe.py)
    FLLIPER_FORMHP_MTP_Q2_TRITON_MAX_M = EnvInt(64)
    # the folder of the downloaded Basalt drafter sections (HF jesdga/Qwen3.8-Flash-Next-Basalt @ 21b8357, convert/mtp/rt/*)
    FLLIPER_FORMHP_MTP_BASALT_DIR = EnvStr("")
    # D4-M2a formhp-mtpring-1104: the MTP draft layer's K/V in a ring per seat (int8 + fp16 scale per 64 values, the int8-KV package's
    # row) with dense window attention (fp16 tensor cores, fp32 accumulation) on the Form B host's NEXTN worker (speculative/
    # formhp_mtp_ring.py); 0 = the draft KV pool + QSA indexer path. Window in cells (Basalt default 32768, mtp.hpp:65-66).
    FLLIPER_FORMHP_MTP_RING = EnvBool(True)
    # v100-1224: the cells of the 95B's and the 422B's MTP ring: "" / int8 = int8 codes + an fp16 scale per 64 values (as DFlash2's K/V and the target's own) | bf16 as before.
    # Read at the start (the plan's booking, the worker that makes the ring); Qwen's ring follows --kv-cache-dtype.
    FLLIPER_FORMHP_MTP_RING_CELLS = EnvStr("")
    # formhp-mtp-dvocab-1105 (D4 fix 3): the MTP draft head computes logits over Basalt's draft vocabulary only (<BASALT_DIR>/convert/mtp/rt/
    # draft_vocab.bin, 106 299 ids; speculative/formhp_mtp_draft_vocab.py); the target verifies with its full head. 0 = the full draft head.
    FLLIPER_FORMHP_MTP_DRAFT_VOCAB = EnvBool(True)
    # nemochonk-1219 (d1): a draft vocabulary of the operator's own (Basalt's format: int32 LE token ids). Empty (default) = the list of the
    # model: Basalt's for Qwen3.8-Flash-Next, the tree's speculative/draft_vocab/<tokenizer>.bin for any other (formhp_mtp_draft_vocab.source)
    FLLIPER_FORMHP_MTP_DRAFT_VOCAB_FILE = EnvStr("")
    FLLIPER_FORMHP_MTP_WINDOW = EnvInt(32768)
    # qwen-mtp-1224 (FORMHP-MTP-PREFILL, speculative/formhp_mtp_prefill.py): behind a prompt pass the MTP layer gives its ring the K/V of the rows a draft
    # may read and runs whole (attention, experts, head) for each request's last row only; 0 = every row of the pass through the whole layer. Switch file.
    FLLIPER_FORMHP_MTP_PREFILL_KV = EnvBool(True)
    # qwen-mtp-1224 (FORMHP-MTP-RULE, speculative/formhp_mtp_rule.py), all three from the switch file, read once a round: at most so many drafts of the MTP chain count
    # (0 = the chain's length); the threshold of Basalt's rule -- a draft stays while the estimated chance that all drafts up to it are accepted is at least this (0 = no
    # rule, Basalt: 0.35); 1 = the table tested / accepted by place and probability goes to the log at every request's end (waits for the card: a measurement)
    FLLIPER_FORMHP_MTP_CAP = EnvInt(0)
    FLLIPER_FORMHP_MTP_RULE = EnvFloat(0.0)
    FLLIPER_FORMHP_MTP_CALIB = EnvInt(0)
    # Start only (speculative/formhp_mtp_rule.asked_at_the_start): are the rule and its counts in the recorded rounds? "auto" (default) = when one of the three switches above is set at the start; 1 = in any
    # case, for a measurement with the switch file; 0 = never. They take 0.1 ms of a round, asked for or not
    FLLIPER_FORMHP_MTP_RULE_NODES = EnvStr("auto")
    # formhp-sharedhc-1030
    # (+~0.8 GiB on the 5090): "bf16" (default) = the shared experts (mlp.shared_expert.gate_up/down) and every
    # hyper-connection mixer (input_mix_weight_down/_up of attn_/mlp_hyper_connection and the top-level mixer) stay BF16
    # whatever FLLIPER_FORMHP_DENSE_QUANT says; the rest of the dense set follows DENSE_QUANT. "follow" = the pre-1030
    # behaviour (they are part of the DENSE_QUANT set) -- the kill switch / measurement arm. The plan books the difference
    # (formhp_plan shared_hc_precision; checkpoint census shared_hc_fp8_savings_gib); FP8-only fused HC paths (fused mix,
    # fused read) decline for BF16 mixers by name (FORMHP-SHARED-HC lines).
    FLLIPER_FORMHP_SHARED_HC_QUANT = EnvStr("bf16")
    # formhp-fp8 small-T lane (layers/quantization/formhp_fp8_gemv.py): FormhpDenseFp8LinearMethod.apply serves
    # T <= this many tokens W8A16 (tunable per-channel FP8 GEMV, BF16 activation; decode) and larger T W8A8 (backend
    # per shape / T bucket from the tune table, default cutlass). -1 = auto (the tune table's "small_t", else 16);
    # 0 = W8A8 always; capped at 16 (the GEMV's row tile).
    FLLIPER_FORMHP_FP8_SMALL_T = EnvInt(-1)
    # formhp-a16-1030 (dense W8A16 in decode AND prefill; W8A8 only as a switch):
    # the activation precision of the FP8 dense rows above small_t. "a16"
    # (default) = BF16 activations everywhere -- <= 64 rows the W8A16 GEMV (autotuner: GEMV tiles only), more rows the A16 GEMM
    # (FP8 weight slab dequantised exactly to bf16 + cuBLAS BF16 GEMM, formhp_dense_fp8.a16_gemm; expected +5-9 % prefill time);
    # "a8" = the pre-1030 lane (per-token e4m3 activation + cutlass fp8_scaled_mm), kill switch / measurement arm.
    FLLIPER_FORMHP_DENSE_PREFILL_ACT = EnvStr("a16")
    # formhp-a16-1030: byte cap (MiB) of the BF16 weight slab -- and of one output tile -- the A16 GEMM holds per call (96 = the
    # largest dense module, GDN in_proj 16384 x 2560 bf16 = 80 MiB, in one slab; the FP8 lm_head runs in slabs)
    FLLIPER_FORMHP_DENSE_A16_CHUNK_MIB = EnvInt(96)
    # path of the JSON the GPU smoke writes (scripts/formhp/formhp_dense_fp8_smoke.py --tune --tune-out): per-shape
    # GEMV tiles, per-(shape, T bucket) W8A8 backend, small_t. Empty = heuristic GEMV tiles, cutlass W8A8.
    FLLIPER_FORMHP_FP8_TUNE = EnvStr("")
    # a measurement boot reports KL / top-1 of its dense/head pair against BF16 (tools/formhp_kld_gate.py); a REPORT, never a refusal.
    # formhp-int8g32-1030: consumed by srt/formhp_kld_report.py after "ready to roll" (http_server._wait_and_warmup): the boot
    # dumps teacher-forced top-K log-probs of a fixed text set (/generate, max_new_tokens 1) to FLLIPER_FORMHP_KLD_DIR as
    # kld-dense_<d>-head_<h>.npz and logs "FORMHP-KLD dense=<d> head=<h> ref=bf16/bf16 n=.. mean=.. p90=.. max=.. top1=.."
    # against the bf16/bf16 reference dump (a bf16/bf16 boot that dumps WRITES the reference).
    FLLIPER_FORMHP_KLD_REPORT = EnvBool(True)
    # when the KLD dump runs: "auto" (default) = only when the dense/head pair is not the default bf16/bf16 (formhp-densebf16-1030;
    # a measurement boot -- fp8 / int8g32 -- dumps; the default boot sends no request of its own), "always" = every Form B boot
    # (e.g. a default bf16/bf16 boot that (re)writes the reference), "off"
    FLLIPER_FORMHP_KLD_DUMP = EnvStr("auto")
    # directory of the dumps ("" = /var/lib/htsglang/evidence/formhp-kld when that mount exists, else /tmp/formhp-kld)
    FLLIPER_FORMHP_KLD_DIR = EnvStr("")
    # top-K log-probs per position (the KLD is computed over the union of both top-K sets + one remainder bucket)
    FLLIPER_FORMHP_KLD_TOPK = EnvInt(20)
    # formhp-int8g32-1030: one FORMHP-PRECISION line per rank after the Form B runtime is built (shared / hc / embed / head /
    # dense / experts per card+phase / cpu tier / draft), read from the loaded tensors and the kernels in force -- an instrument
    FLLIPER_FORMHP_PRECISION_LINE = EnvBool(True)
    # path of the formhp.heat JSON (tools/formhp_basalt_profile.py output) used as the static heat prior; "" = none
    FLLIPER_FORMHP_HEAT_PRIOR = EnvStr("")
    # formhp-layerslots-1026 (formhp_layer_slots.py): the expert slots of every tier PER LAYER by the prior's heat (greedy
    # marginal allocation over the sorted heat curves, card capacity in bytes) instead of one count on every layer. Needs a
    # COUNTS prior (live schema meta or equal layer sums); without one the counts stay uniform, named. Default ON (rule
    # 14.10.); 0 = the uniform all-layer slot counts (A/B only).
    FLLIPER_FORMHP_LAYER_SLOTS = EnvBool(True)
    # formhp-slotcost-1026 FORMHP-TIER-COST (formhp_tier_cost.py): the JSON store of THIS rig's measured MoE window cost per tier
    # (fixed per request + per touched expert, at the measured decode rows) per (model fingerprint, card NVML totals, CPU),
    # written by the host rank from the GRAPHCLOCK stamps and read by the next plan's layer slots; "" =
    # $FLLIPER_PDFLIP_EVIDENCE_DIR (else /var/lib/htsglang/evidence, else tmp)/formhp-tier-cost.json. A plan input, never a gate.
    FLLIPER_FORMHP_TIER_COST_FILE = EnvStr("")
    # the host records the tier costs of this boot (default ON, rule 14.10.); 0 = the store is only read
    FLLIPER_FORMHP_TIER_COST_RECORD = EnvBool(True)
    # nemochonk-1220 (v16; formhp_rows.plan_rows): the decode rows the boot PLAN's window model prices (layer slots, class balance);
    # 0 = derived from the launch, --max-running-requests x verify width (8 x MTP 4 = 32) -- never the tier-cost store's rows (the last writer's); > 0 pins it
    FLLIPER_FORMHP_PLAN_ROWS = EnvInt(0)
    # formhp-p1v100class-1107 (formhp_class_cost.py): the boot placement per card class (3080 / V100 x16 / V100 x4), fed by the per-class costs of
    # FORMHP-TIER-COST. CLASS_COST: the external cards share the cold end by level modelled layer time from the neutral capacity split (each card in proportion to
    # what it buys, whatever its prefill role), and the planner's per-seat scales come from the measured classes (default ON; 0 = the neutral
    # capacity split and the link-rate scales). _US: explicit seed
    # "<class>=<fixed_us>,<per_expert_us>[,<unit>];..." (class names as the FORMHP-CLASS-COST ON line prints them). _STEP (0.25): at most this share
    # of the first external card's capacity-fill count of the NEUTRAL capacity split moves per plan (the x4's prefill hits cross a 3.3 GB/s link; 0.5 only after the first boot
    # confirms PREFILLCLOCK / PFCOMPACT and PEERSKEW; 1.0 = the balance alone). _MIN_R2 (0.3): the centred r2 an offline class fit needs.
    # SEAT_HITS: FORMHP-SEAT-HITS samples every this many drained decode rounds (per seat and layer: distinct active experts + routed
    # lookups); 0 = off.
    FLLIPER_FORMHP_CLASS_COST = EnvBool(True)
    FLLIPER_FORMHP_CLASS_COST_US = EnvStr("")
    FLLIPER_FORMHP_CLASS_COST_STEP = EnvFloat(0.25)
    FLLIPER_FORMHP_CLASS_COST_MIN_R2 = EnvFloat(0.3)
    # v100-1225 (formhp_tier_cost.slope_of_starts, live): what a lookup costs on a class of partner cards is taken from the fits of all the starts in the store, each weighted by its error; every start keeps
    # its own fixed part. 0 = this start's own fit alone, whatever its error, as before
    FLLIPER_FORMHP_CLASS_COST_STARTS = EnvBool(True)
    # v100-1225 FORMHP-SEEN-THERE (formhp_graphclock.seen_there_on, live): whether a partner's answer lay there when the 5090 looked for it or came while it waited is what the kernel's stamp says itself. It
    # decides which stamps count as arrivals in what the partner cards are priced by. 0 = by the 2 us from the start of the wait to the stamp, as before: every answer counts as waited for
    FLLIPER_FORMHP_SEEN_THERE = EnvBool(True)
    # the prefill share of the load's wall time the balance weighs the external cards' compact-row link cost with (initial constant 0.15 with source in
    # formhp_class_cost.PREFILL_SOURCE; the agent load is more prefill-heavy -- raise it); 0 = decode only
    FLLIPER_FORMHP_CLASS_COST_PREFILL_SHARE = EnvFloat(0.15)
    # the online class seed's OWN file ("" = formhp-class-seed.json beside the tier-cost store): the tier-cost entry belongs to its recorder
    FLLIPER_FORMHP_CLASS_COST_SEED_FILE = EnvStr("")
    FLLIPER_FORMHP_SEAT_HITS = EnvInt(16)
    # tuisignal-1109: FORMHP-TIER-HITS (formhp_tier_hits.py) -- one line per this many drained decode rounds with the decode lookups each tier served; 0 = off
    FLLIPER_FORMHP_TIER_HITS = EnvInt(64)
    # residency-1109: FORMHP-RESIDENCY (formhp_residency.py) -- one line per this many committed swap jobs (event-driven) with the cover of the host-resident
    # experts among the top-K by DECODE heat per layer, resident_pct vs obergrenze_pct and the moves since the last line; 0 = off
    FLLIPER_FORMHP_RESIDENCY = EnvInt(16)
    # formhp-partnerbal-1108 (formhp_partner_balance.py): the decode partner balance -- ONE step per PEERSKEW
    # window on the plan thread moves experts by the MEASURED per-layer finish time of the partner cards (4-cycle slow partner -> 5090 -> fast partner
    # -> CPU row -> slow partner, every leg an existing route), each cycle paid back by the measured pair price within the horizon. Default ON;
    # 0 = off. PER_LAYER = cycles per layer and step (the rate bound; the payback gate and the overshoot rule end a layer earlier).
    FLLIPER_FORMHP_PARTNERBAL = EnvBool(True)
    FLLIPER_FORMHP_PARTNERBAL_PER_LAYER = EnvInt(2)
    # formhp-ladder-1109 (formhp_v100_room.py ladder_pairs): the 3080 ladder of the room's victims -- a hot victim takes the
    # home of the coldest 3080 expert, which moves over the peer relay to the free V100 home (every V100 home stays in use). Default ON;
    # 0 = off (bisect only). Read by ``formhp_v100_room.switch_on_ladder`` (os environment, like FLLIPER_FORMHP_V100_ROOM).
    FLLIPER_FORMHP_V100_LADDER = EnvBool(True)
    # formhp-ringback-1108 (A): the ring's GPU parks (a 5090 expert parked on a free partner home, one-way since formhp-ringgpu-1107) come
    # back with the V100-ROOM 'back' job into free 5090 rows ABOVE the ring's landing target, hottest first (230v7m: 72.9 host experts per layer against
    # 103.1 in 230v7h with the same booked VRAM). Default ON; 0 = the parks stay (A/B). Read via the cascade's _env_flag.
    FLLIPER_FORMHP_RING_BACK = EnvBool(True)
    # formhp-backheat-1110: the room's 'back' job ranks the lent experts and the refill candidates in ONE list by heat x
    # price (no precedence for the lend ledger); a lent expert that does not make it stays on its V100 as a park, never on the CPU. A per-layer V100 QUOTA
    # (min(free rows, lent experts)) keeps the V100 homes a return frees at the old lent-first level and the ring target undershot at most as far as before; the
    # hottest V100 residents are one-way candidates inside the quota (review residency2/backheat A1/A1b). Default ON;
    # 0 = the lent experts first (bisect only). Read via the cascade's _env_flag.
    FLLIPER_FORMHP_BACK_BY_HEAT = EnvBool(True)
    # formhp-ringback2-1108: CPU -> 5090 refills per back job (host-local copies on the staging threads; the rate bound of one job)
    FLLIPER_FORMHP_RING_BACK_CPU_PER_JOB = EnvInt(512)
    # formhp-ringback3-1108 (nocpu-victims-1108 Nachtrag 3): the refill takes the 3080s' hottest experts ONE WAY into free 5090 rows (UP item of the flip job,
    # no swap back, the 3080 home becomes a spare). Default ON; 0 = no 3080 source (A/B of the peer traffic).
    FLLIPER_FORMHP_RING_BACK_3080 = EnvBool(True)
    # formhp-vision-lease-1026 (formhp_vision.py, pdflip/vision_victim_formhp.py): how the Form B host serves image requests.
    # "lease" = the tower is NOT resident; per image request the host borrows rows of its own resident expert arena for the
    # tower's weights (VictimLease: host image, encode, restore, checksum), the launcher's default for an unset
    # --pdflip-vision (published as --pdflip-vision transient under --formhp). "" = not a lease boot (resident / off).
    FLLIPER_FORMHP_VISION = EnvStr("")
    # formhp-swaps-1026 (layers/moe/formhp_swap_cascade.py): the ONLINE expert cascade 5090 > 3080s > CPU by live heat
    # (hot CPU expert -> a 3080 slot, that 3080's coldest -> CPU; a 3080 expert hotter than the 5090's coldest swaps
    # with it). Default ON (new features on); 0 = the boot placement stays for the whole run.
    FLLIPER_FORMHP_SWAPS = EnvBool(True)
    # formhp-accepttail-1028: the greedy accept of the DFLASH decode round (argmax + Triton accept/bonus + GDN step math,
    # dflash_worker_v2 a_acc + a_mamba) as ONE native formhp_round_tail call into the fused accept slot, and the round's
    # target_predict broadcast dropped (the fused slot broadcast carries every decision, the GDN steps included). Needs
    # FLLIPER_DFLASH_ACCEPT_SYNC_FUSED=1. Default ON (rule 14.10.); 0 = the torch/Triton chain with its two broadcasts.
    # Read by formhp_round_tail.enabled("accept") (os.environ, like its siblings _TRANSLATE / _TAIL / _COMPACT and the
    # master switch FLLIPER_FORMHP_ROUNDTAIL_CPP) -- declared here for the registry.
    FLLIPER_FORMHP_ROUNDTAIL_ACCEPT = EnvBool(True)
    # formhp-tailgather-1028: the window pool's per-round draft prep (dflash_solo_pool clear_window_tail_for_rows + rebuild_window_
    # rows_sync_free: the per-request window-tail clear with lookback and the sync-free row rebuild, 42 torch ops per round) as
    # ONE native formhp_round_tail launch, bit-identical (CPU sim + on-device self-test at first use; a failed self-test names
    # itself once and the eager calls run). Default ON (rule 14.10.); 0 = the eager calls. Read by
    # formhp_round_tail.enabled("tailgather") (os.environ, like its siblings) -- declared here for the registry.
    FLLIPER_FORMHP_ROUNDTAIL_TAILGATHER = EnvBool(True)
    # formhp-commitgraph-1028 (FORMHP-COMMITGRAPH): the post-verify GDN/mamba commit (HybridLinearAttnBackend.
    # update_mamba_state_after_mtp_verify, DSTEP a_mamba) captured once per (bs, track rows, pool geometry) and replayed as ONE
    # graph launch; boot self-test on a synthetic pool, a failing key stays eager. Default ON (rule 14.10.); 0 = the eager
    # chain. Read by hybrid_linear_attn_backend._formhp_commit_graph_on (os.environ) -- declared here for the registry.
    FLLIPER_FORMHP_COMMIT_GRAPH = EnvBool(True)
    # qwen-v100-1223 (layers/attention/formhp_gdn_aside.py, FORMHP-GDN-ASIDE): the accepted rows of a decode round go into the GDN states on a stream of their own beside the draft of the next round.
    # 0 = in front of it on the round's stream, by the old kernel; also in the switch file, between two rounds.
    FLLIPER_FORMHP_GDN_ASIDE = EnvStr("1")
    # how many blocks do it (0 = sixteen a session, 32 at the least); read when a commit is recorded
    FLLIPER_FORMHP_GDN_FOLD_BLOCKS = EnvStr("0")
    # FORMHP-COMMITGRAPH coverage line every N commits (graph vs eager by cause); 0 = no line.
    FLLIPER_FORMHP_COMMIT_GRAPH_EVERY = EnvInt(256)
    # formhp-selaccgraph-1028 (FORMHP-SEGGRAPH name=selacc): the DFlash2 selector accept (q-guard scatter, target probs,
    # torch.rand rows, chain sampling, bonus gather; DSTEP a_acc on sampled rounds) as ONE graph replay per key, live
    # self-test (eager vs replay on the round's own inputs, RNG offsets compared) before each key's first capture.
    # Default ON (rule 14.10.); 0 = the eager body. Read by formhp_segment_graph (os.environ) -- declared for the registry.
    FLLIPER_FORMHP_SELACC_GRAPH = EnvBool(True)
    # qwen-uebertrag-1223 q8 (FORMHP-SELECTOR-ACCEPT): a sampled DFlash2 round whose requests all have a top-k of at most 64 accepts on the kept tokens alone
    # (kernels/ops/sampling/selector_accept.py), no [rows, vocabulary] matrices. Read by speculative/formhp_selector_accept (os.environ); 0 = the accept
    # over the dense matrices.
    FLLIPER_FORMHP_SELECTOR_ACCEPT = EnvBool(True)
    # formhp-samplerparity-1029 (FORMHP-SAMPLER-PARITY): the spec verify's target distribution is the normal sampler's (min_p applied,
    # joint top-k/top-p; speculative/formhp_sampler_parity.py). Default ON; 0 = the pre-1029 construction (A/B).
    FLLIPER_FORMHP_SAMPLER_PARITY = EnvBool(True)
    # FORMHP-SEGGRAPH coverage line per segment every N calls; 0 = no line.
    FLLIPER_FORMHP_SEGGRAPH_EVERY = EnvInt(256)
    # formhp-bs6-1026 FORMHP-KVELASTIC:
    # the host's KV pool is born at the top stage (--max-total-tokens) with only
    # the boot stage's pages; KV demand grows it stage by stage and the host's coldest expert slots go to the CPU tier for
    # the pages (and come back, hottest first, when it shrinks). Default ON (rule 14.10.: new features on); 0 is a
    # diagnostic stop only (then the pool is the fixed boot size). Acts under FLLIPER_FORMHP on group D.
    FLLIPER_FORMHP_KV_ELASTIC = EnvBool(True)
    # formhp-kvint8-1102 FORMHP-KVINT8
    # (PLAN-ABEND-1029 S6): the Form B host stores the QSA layers' K/V as int8 codes with one fp16 scale per
    # 64 values (Basalt's kv_q8 format: 1056 B per cell and layer, 13440 B/token with the indexer key, +2.9 % over fp8's 13056)
    # formhp-kvdtype-1105: THE switch is now
    # ``--kv-cache-dtype int8_g64``. This env is only an ALIAS read once by ServerArgs (formhp_kvint8.reconcile_kv_format): set
    # to 1 with --kv-cache-dtype unset ("auto") it SETS the arg to int8_g64 (logged); 1 against another explicit dtype, or 0
    # against int8_g64, stops the boot by name. Unset = the arg alone decides. Nothing at runtime reads it (its default is moot).
    FLLIPER_FORMHP_KV_INT8 = EnvBool(True)
    # formhp-kvdtype-1105: the RESOLVED --kv-cache-dtype as ServerArgs published it for the processes it starts (an internal
    # mirror of the arg, written only by ServerArgs._handle_kv_int8_format -- never set by hand): "int8_g64" = the int8 cell.
    FLLIPER_FORMHP_KV_FORMAT = EnvStr("")
    # formhp-kvstream-1102 FORMHP-KVSTREAM (02.11., Basalt's way
    # taken over): the QSA layers' K/V live in pinned host RAM and the 5090 holds a resident ring of pages (Basalt
    # --kv-resident, kv_stream.cu, MIT); a resolve step between the selection and the attention makes the named blocks resident (formhp_kvstream.py).
    # Default ON (rule 14.10.); 0 = the K/V whole on the card as before. Acts only under FLLIPER_FORMHP on a QSA model, on the host (the attention rank).
    FLLIPER_FORMHP_KV_STREAM = EnvBool(True)
    # formhp-attnstage-compact-1103: the staged extend (an extend WITH a prefix on the streamed pool) stages only the UNIQUE cells its top-k indices name (plus nothing
    # else the kernel reads) instead of the whole sequence per QSA layer and chunk: bit-identical kernel output (same values, same order), uplink bytes |R| x 1 KiB
    # instead of seq x 1 KiB. Default ON (rule 14.10.); 0 = the whole-sequence staging as before. formhp-attncompact-always-1103: on whenever the index width is
    # known (buffer min(n, m x width), the bitmap path for many lanes) -- the old gate "buffer <= half the sequence" kept it off at every short pass.
    FLLIPER_FORMHP_KV_STAGE_COMPACT = EnvBool(True)
    # formhp-stagepersist-1103 (Basalt prefill.cpp take_stage, MIT): the staged extend's K/V buffers are ONE pair of tensors per prompt, allocated once for the prompt's
    # END length (capacity = staged_cells(end, rows left)) and reused by every QSA layer and chunk of it, instead of two torch.empty per sequence, layer and chunk
    # (the kept pass pool crept by ctx x 1 KiB per pass, 463-470 MiB measured, boot 230av). The CHUNK-FIT price books the capacity. Default ON (rule 14.10.);
    # 0 = the per-call buffers as before. An unknown end length falls back to the per-call buffer, named with its reason.
    FLLIPER_FORMHP_KVSTREAM_STAGE_PERSIST = EnvBool(True)
    # nemochonk-1222 (v100): a prompt's K / V cells stay on the card for the whole prompt
    # -- one arena PER QSA LAYER in identity layout (cell p of the sequence at row p), written by the chunk's own store beside the host copy, the
    # cached prefix loaded ONCE per prompt and layer; the attention reads its picks by position from it (Basalt sdsa.cu:484-503 reads its VRAM
    # cache the same way). No per-chunk gather from the host copy: the cold 59k took ~2.2 GB over the uplink and 3.4 ms/1k of SM time for it.
    # CHUNK-FIT admits it only BESIDE the width it decided (never fewer rows for it), booked in the pass's hold. Default ON (rule 14.10.).
    FLLIPER_FORMHP_KVS_ARENA = EnvBool(True)
    # the arena's largest prompt (cells): longer prompts (the 1-Mio. prefixes) keep the per-chunk staging, named (main)
    FLLIPER_FORMHP_KVS_ARENA_MAX_CELLS = EnvInt(262144)
    # slots (pages of 4 cells) of the resident ring PER LAYER; 0 = the safe rule n_q_max x (ceil(cap/4) + 2) = 48 x 515 = 24720 (never an overflow). A smaller
    # value is the stepwise reduction by the measured max_need (FORMHP-KVSTREAM line), never a blanket guess; below 1024 the resolve kernel refuses.
    FLLIPER_FORMHP_KV_STREAM_SLOTS = EnvInt(0)
    # v100-1224 (formhp_kvstream.many_on): a decode pass's selected cells found on many blocks of the card instead of one, its new cells stored in one launch
    # instead of six (after Basalt v0.10.0's kv_stream). Read when a graph is recorded; 0 = the kernels of 02.11.; a failed check at boot puts them back, named.
    FLLIPER_FORMHP_KVS_MANY = EnvBool(True)
    # seconds between the periodic FORMHP-KVSTREAM line (calls / lookups / misses / hit / max_need / overflow, summed over the layers, read on a private
    # stream: no sync of the forward); 0 = no line. max_need is the measurement that shrinks the ring stepwise (OOM rule 24.10.).
    FLLIPER_FORMHP_KV_STREAM_LOG_S = EnvFloat(20.0)
    # formhp-d2b1-1104 (plan v8 D2b-1, H5a counter, D2b strand): split the FORMHP-KVSTREAM misses into NEW (block never, or longer than the window, out of the
    # ring -- fresh rows of this round or long-dead context: overlapping copy and attention pays for those) and EVICTED (block left the ring within the last k
    # resolves -- space pushed it out although it was wanted again soon: a bigger ring pays for those). One int32 stamp per block, counted in ctl per layer, no
    # sync on the hot path; shown in the periodic FORMHP-KVSTREAM line (misses_new / misses_evicted / ev_share / avg_set / resolve~us / copy~us).
    # Default ON (rule 14.10.); 0 = the plain misses counter only (no stamp array, new fields stay 0).
    FLLIPER_FORMHP_KV_STREAM_MISS = EnvBool(True)
    # k of the H5a window "Block war vor <= k Calls resident"; the epoch step is one resolve of the layer (~one decode round). Read when the ring is built.
    FLLIPER_FORMHP_KV_STREAM_MISS_K = EnvInt(8)
    # one FORMHP-KVSTREAM line per N decode rounds (calls per layer; LOG_S stays the ceiling for sparse traffic); 0 = time-based emission only (old line).
    FLLIPER_FORMHP_KV_STREAM_LOG_ROUNDS = EnvInt(64)
    # the KV stages (tokens, rising; "" = the default ladder: 4096, 8192, 16384, 32768, then 65536 steps to 524288 --
    # FLLIPER_FORMHP_KV_SMALLSTART=0: 65536 steps only). The FIRST is the planner's start value: the plan books that much KV
    # and gives the rest of the host card to expert slots.
    FLLIPER_FORMHP_KV_STAGE_TOKENS = EnvStr("")
    # formhp-statecache-1029: the default KV ladder starts at
    # Basalt's batch floor (basalt-ref src/program/generate.cpp:2612 kKvElasticFloorBatch = 4096) and doubles to the first
    # 65536 step; the boot stage never sizes below it (a budget a few MiB short takes the stage from the soft corridor).
    # Default ON (rule 14.10.); 0 = the 65536-step ladder of 26.10. Read by formhp_kv_elastic (os.environ).
    FLLIPER_FORMHP_KV_SMALLSTART = EnvBool(True)
    # formhp-statecache-1029: the stage machine's air follows the demand (running seats x verify rows x (decode steps + 1)
    # + the chunked request's next chunk) instead of the static 16432 tokens that held a 4096 stage at 32768 on an idle
    # card; KV-AHEAD keeps the static air as its look-ahead. Default ON; 0 = the static air. Read by formhp_kv_elastic.
    FLLIPER_FORMHP_KV_AIR_DEMAND = EnvBool(True)
    # formhp-statecache-1029 FORMHP-STATECACHE: the Form B host keeps only the ACTIVE GDN states in VRAM (ids 0..seats +
    # spare); track snapshots, donations, checkpoints and anchors live in pinned host RAM behind the same addresses (CUDA
    # VMM, cuMemCreate HOST_NUMA). Default ON (rule 14.10.); 0 = the all-VRAM pool (elastic anchors of 26.10.).
    # Read by formhp_statecache (os.environ, every rank alike: the pool size must agree world-wide).
    FLLIPER_FORMHP_STATECACHE = EnvBool(True)
    # hot ids beyond the seats (rounded up so the hot range ends on a 2 MiB granule): a chunked request beside full seats,
    # an admission before a finished request's slot is back
    FLLIPER_FORMHP_STATECACHE_SPARE = EnvInt(1)
    # the KV depth the host-RAM anchors cover (0 = the KV ceiling --max-total-tokens)
    FLLIPER_FORMHP_STATECACHE_ANCHOR_TOKENS = EnvInt(0)
    # FORMHP-STATECACHE RECLAIM: a tree state that took a VRAM id (only when every host-RAM id was taken) moves to a free
    # host-RAM id again (d_seat_compact's move: copy, re-point, free), at most once per this many seconds and only when
    # the lagged free-id census says a VRAM id is held outside the active states -- in IDLE rounds only (its survey and
    # move wait on the device). 0 = off.
    FLLIPER_FORMHP_STATECACHE_RECLAIM_S = EnvFloat(2.0)
    # formhp-seats-1109 FORMHP-SEATS (stages 2a / 2b / 3): the Form B host's decode seats are DYNAMIC -- a seat's pages (GDN SSM in the growth zone, the
    # seats' pinned host-RAM track slots, the spec ring and req_to_token rows, 2b: KV ring + draft window rows) are booked from the Hauptverteiler at the
    # request's admission and given back after the end fence. Default ON (rule 14.10.); 0 = every seat mapped from the boot as before.
    # Read by formhp_seats / formhp_gdn_state (os.environ, every rank alike: the plan prices the zones).
    FLLIPER_FORMHP_SEATS_DYN = EnvBool(True)
    # Bestandsschutz: seats up to this number are booked whatever the price (the cap the boot always had); above it only gain > price (stage 3)
    FLLIPER_FORMHP_SEATS_BASE = EnvInt(6)
    # formhp-seatgivewait-1130 (428, read by formhp_vram_haus through os.environ): a Bestandsschutz seat waits for EVERY refusal of the experts' give-back
    # that ends by itself (not only the named ones), at most WAIT_MAX asks in a row
    FLLIPER_FORMHP_SEAT_BESTAND_WAIT_ANY = EnvBool(True)
    FLLIPER_FORMHP_SEAT_BESTAND_WAIT_MAX = EnvInt(400)
    # formhp-capturerung-1111 (formhp_capture_rung.py): the decode graph capture maps the growth-zone pairs PER RUNG, only the pairs the rung's rows index
    # (boot 092534 OOM at 32 seats: the whole-runner window mapped 30 pairs at once). Default ON (rule 14.10.); 0 = the old whole-runner formhp_seats.capture_window.
    # Read by formhp_capture_rung.enabled() (os.environ).
    FLLIPER_FORMHP_CAPTURE_RUNG = EnvBool(True)
    # formhp-holdpartial-1111 (formhp_seats.hold_partial_on): the warm hold asks the arena for each candidate place from the cap's pair count down one pair at a time, so a
    # card that cannot carry the cap's seats (32 seats on the 5090) still holds the most pairs that fit. Default ON; 0 = the cap's pair count only (all-or-nothing).
    # Read by formhp_seats.hold_partial_on() (os.environ).
    FLLIPER_FORMHP_SEATS_HOLD_PARTIAL = EnvBool(True)
    # formhp-seats-1109: the bytes a PF2b episode or an unmapped seat pair returns go to the
    # decode in the SAME event (``BOSS.redistribute``: waiting seats, then the room's expert rows via the KV elastic's hand-back). Default ON; 0 = only the seat waiters.
    FLLIPER_FORMHP_PF2B_REST = EnvBool(True)
    # formhp-surplus-1109: the 5090's measured free VRAM over the plan line (~1 GiB, a plan target, no runtime gate) goes to expert rows at the
    # Hauptverteiler's events (prefill end, request end, swap commit, episode end, seat release, REBOOK, episode trim); a pass / a seat takes it back first (shrink_ceiling / the room).
    # Default ON; 0 = the bytes stay free (bisect only).
    FLLIPER_FORMHP_SURPLUS_EXPERTS = EnvBool(True)
    # formhp-surplus-1109 F1: the host's expert module is born with H virtual rows behind the plan's slots (tail unmapped at birth: addresses only), the ceiling the surplus grows into.
    # H = ceil((the plan's top-KV booking + FLLIPER_FORMHP_VA_HEADROOM_MIB) / one row of every layer), at most FLLIPER_FORMHP_VA_HEADROOM_MAX_ROWS. Default ON; 0 = the arena as booked.
    FLLIPER_FORMHP_VA_HEADROOM = EnvBool(True)
    FLLIPER_FORMHP_VA_HEADROOM_MIB = EnvInt(2048)
    FLLIPER_FORMHP_VA_HEADROOM_MAX_ROWS = EnvInt(48)
    # FORMHP-STATECACHE STRICT (review Q1 MUSS-1): after the peer detach a snapshot / track / donation draw evicts the
    # tree's LRU state instead of taking a VRAM id, so every active state keeps a VRAM id in steady operation (a full
    # tree). Default ON; 0 = the pure count (the snapshot takes a free VRAM id, the RECLAIM cleans up when idle).
    FLLIPER_FORMHP_STATECACHE_STRICT = EnvBool(True)
    # formhp-ankerzone-1130 (431): the anchor / checkpoint ids' pinned host RAM follows the demand (measured Z1E59: 11 232 MiB pinned at the birth, the
    # boot's peak used 75 of 128 host ids). Groups of GROUP_IDS ids (8 = 864 MiB), BOOT_IDS pinned at the birth, the next group is pinned when fewer than
    # HEADROOM_IDS are free; under host pressure free top groups go back to the OS in an idle round. 0 = every anchor id pinned at the birth (as before).
    FLLIPER_FORMHP_STATECACHE_ANCHOR_ELASTIC = EnvBool(True)
    FLLIPER_FORMHP_STATECACHE_ANCHOR_GROUP_IDS = EnvInt(8)
    FLLIPER_FORMHP_STATECACHE_ANCHOR_BOOT_IDS = EnvInt(16)
    FLLIPER_FORMHP_STATECACHE_ANCHOR_HEADROOM_IDS = EnvInt(8)
    # formhp-kvgrow-fix-1026 (no request may hang silently): seconds a queued request that fits a free seat
    # may wait for KV while the ladder is at its TOP stage before it is answered with HTTP 503 and a named line
    # (FORMHP-KVELASTIC ADMIT-REFUSED). Start value; a request that can NEVER fit the top stage is answered at once (400),
    # and while a grow is still possible nothing is refused (the wait is logged every 10 s instead).
    FLLIPER_FORMHP_KV_ADMIT_WAIT_S = EnvFloat(120.0)
    # qwen-1224 (start 16e, 24.12.: a prompt stood 349 s behind table record 2768): the K/V grows only with the answers of all partner cards to the last table record. A card that has been rung for again
    # for this many seconds while nothing runs ends the waiting request by name (HTTP 503, FORMHP-KVELASTIC NO-ANSWER); 0 = it waits on.
    FLLIPER_FORMHP_NO_ANSWER_S = EnvFloat(30.0)
    # formhp-kvdb-1026 DEADBAND (prior art #255 D-GROW-DEADBAND / REGROW_HOLD_S of the 27B dual D, htsglang bde2aed99):
    # formb66 flapped 221 grow/shrink in 30 min (agent turns: an end event shrank the stage, the next turn grew it back
    # 0-8 s later; every prefill's chunk room was given back and taken again). No shrink (stage or chunk transient) for
    # this many seconds after the last grow; the chunk room grows only when it saves at least
    # FLLIPER_FORMHP_KV_ROOM_MIN_SAVED_CHUNKS prefill chunks (a short need is not grown for). 0 = the old form.
    FLLIPER_FORMHP_KV_SHRINK_HOLD_S = EnvFloat(30.0)
    # qwen-1228 FORMHP-KV-REST (formhp_kv_rest): under the lean stage an event stands where this clock, that of the room below and the ten minutes of an idle server stood: while nobody asks, the K/V of one conversation keeps
    # its place, that of the others leaves as soon as it is kept elsewhere. 0 = the clocks
    FLLIPER_FORMHP_KV_REST = EnvBool(True)
    FLLIPER_FORMHP_KV_ROOM_MIN_SAVED_CHUNKS = EnvInt(2)
    # formhp-kvback-1030 Hebel 1 (KALT-UNTER-AGENTENLAST-1030 Punkt 2, formb204pd: KV 4096 -> 327680, the
    # 5090's expert slots 187 -> 135 per layer, never back although used+queued fell to 195k-248k): the KV gives a stage back
    # to the experts. (a) only a grow that RAISED the KV tokens starts the stage deadband -- a chunk-room grow (KV unchanged)
    # no longer re-arms it ("shrink held 9.3/30 s" behind the room grow); (b) a shrink the live floor
    # holds after FORMHP-KV-DOWN's demotion (pages a RUNNING request locks above the wanted stage: the agents' shared prompt,
    # "locked/kept 17472" to the end) moves those pages DOWN (d_kv_compact page move, single rank, draft rows
    # carried by the DFlash mapper's alias) -- the shrink and the expert fill then run unchanged. 0 = the pre-1030 form.
    FLLIPER_FORMHP_KV_BACK = EnvBool(True)
    # a refused page move is not repeated for the same (stage, wanted stage, reason) for this long (an end event retries)
    FLLIPER_FORMHP_KV_BACK_RETRY_S = EnvFloat(5.0)
    # formhp-kvahead-1027
    # (formb101: three chunk-room grows of 1509 / 5507 / 4401 ms on the prefill's path, 88-90 % of it
    # the copy-down of 576 / 1000 / 935 victims, 7 grow/shrink in 11 s). KV-AHEAD: the victims of the PREDICTED next grow
    # (queue + chunked prompt at arrival, the decode one reaction ahead) are copied down in the background beside the rounds;
    # a grow converts at most AHEAD_SYNC_MAX victims on the scheduler thread (the rest waits for the copy-down -- the chunk
    # runs at the width that fits, decode keeps running); the running requests' own KV is never deferred. Default ON.
    FLLIPER_FORMHP_KV_AHEAD = EnvBool(True)
    FLLIPER_FORMHP_KV_AHEAD_SYNC_MAX = EnvInt(48)
    # a predicted victim a 3080 expert is colder than waits this long for the cascade's ladder (victim -> 3080, the 3080's
    # coldest -> 5090 -> CPU by the grow) before it is copied down for a direct demotion (5090 > 3080 > CPU)
    FLLIPER_FORMHP_KV_AHEAD_LADDER_WAIT_S = EnvFloat(3.0)
    # formhp-kvahead-1027 ROOM HOLD (Kubernetes HPA scale-down stabilization window, KEP-853): a chunk room is given back only
    # down to the largest room taken or asked for in the last this-many seconds (counted from a grow's END), and not at all
    # while a further grow is predicted. formb101: grow / give-back / grow / give-back /
    # grow -- the 5 s linger ran out INSIDE the 5.5 s grow. 0 = the old form.
    FLLIPER_FORMHP_KV_ROOM_HOLD_S = EnvFloat(10.0)
    # formhp-roomstand-1028 STANDING ROOM (formhp_kv_elastic.predict_room): with no long prefill pending, KV-AHEAD keeps the
    # victims of the largest room lent in the last FLLIPER_FORMHP_KV_ROOM_STANDING_S (before the boot's first lend: one
    # full-cap chunk's room) copied down and their copies kept from the RESERVE release, so the first chunk of the next long
    # prompt flips them. formb154 / formb111: 8-9 chunks of 1088-2624 rows at 1291-2032 tok/s
    # ("KV-AHEAD: 705 of 769 victim(s) have no CPU copy yet") before the room stood. It holds no give-back, no KV shrink and
    # drives no ladder swap. 0 = the target follows the pending prefill only (the old form).
    # formhp-roomcredit-1102 (230v OOM at the stage grow): the KV's credit from an OWED chunk room counts only bytes that
    # can be mapped -- the room outside the kept pass pool plus what the pool's release measurably returns to the driver (no
    # release during a pass: the pool bytes are no credit, the experts pay the rest). 0 = the old booking.
    FLLIPER_FORMHP_ROOM_CREDIT_PHYS = EnvBool(True)
    FLLIPER_FORMHP_KV_ROOM_STANDING = EnvBool(True)
    FLLIPER_FORMHP_KV_ROOM_STANDING_S = EnvFloat(1800.0)
    # formhp-standyield-1028 (formhp_kv_elastic.standing_yield_on): a STANDING room starts no copy-down while a decode runs and
    # the swap cascade is behind (saturated or inversions_sig > FLLIPER_FORMHP_KV_STANDING_YIELD_INV). formb154 (no standing
    # room): 89 MiB copied per 90 s bs6 probe, inversions_sig 7, cold 79; formb155-168: 6-14.6 GB copied beside the decode,
    # inversions_sig 1225-13763, cold 106-135. 0 = the standing room copies beside the decode as before.
    FLLIPER_FORMHP_KV_STANDING_YIELD = EnvBool(True)
    FLLIPER_FORMHP_KV_STANDING_YIELD_INV = EnvFloat(64.0)
    # formhp-standpause-1028 (formhp_kv_elastic.standing_pause_on): while a request decodes, the STANDING room copies nothing
    # (a copy-down started in a pause stops after its current batch); a target whose stage part predicts a small grow (GDN
    # 34 -> 35 slots before the first grow) copies only that stage part's victims, and the cascade's ladder sees only those.
    # formb170 boot_..._6f9e1d2941_1028_224300 (TP0): 563 copy-downs / 12651 rows / 37.3 GiB beside the decode,
    # all BEFORE the first grow (gdn_slots 34->35, the stage alone predicting k-1 = no standing target, so standyield
    # never applied; first "standing yield"), ladder_total 42608 vs 251 without the copy; bs6 41.0 vs 34.3 ms, peer_wait
    # 8.2 vs 2.5, cold 127 vs 84. The room still stands before the first chunk: it is copied in the decode pauses
    # (-> first grow "victims=768 standby=768 converted=0"). 0 = standyield's form.
    FLLIPER_FORMHP_KV_STANDING_PAUSE = EnvBool(True)
    # formhp-chunk64-1029 (formhp_kv_elastic.room_copy_wait_on): a chunk-room grow whose victims lack CPU copies beyond the sync
    # bound converts them on the scheduler thread when that is cheaper than the narrow chunks the copy-down leaves the prefill to
    # (formhp_chunk_fit.copy_wait_price; line FORMHP-ROOM-COPY-WAIT). formb196: "KV-AHEAD: 939 of 2304 victim(s) have
    # no CPU copy yet (at most 48 ...)" beside a decode -> ten 64-row chunks back to back (3.3 s for 640 rows) while the
    # copy-down wrote 1470 rows in 3.66 s; converting the 939 costs ~1.3 s. 0 = the bound alone (refuse, run narrow).
    FLLIPER_FORMHP_ROOM_COPY_WAIT = EnvBool(True)
    # formhp-chunk64-1029 (formhp_chunk_fit.room_small_rest_on): a rest below ROOM_MIN_ROWS (1024) that does not fit gets its
    # chunk room under the same deadband / measured balance / decode balance (cause=prefill-small). formb196: agent
    # turns with a 100-1000-row rest ran as 4-15 chunks of 64 rows (463 chunks / 145 s of the boot). 0 = no room below 1024 rows.
    FLLIPER_FORMHP_ROOM_SMALL_REST = EnvBool(True)
    # formhp-lendcopy2-1030 FORMHP-ROOM-RAM-COPY (formhp_room_copy): every host expert a chunk room of
    # the lend ceiling would demote keeps a permanent CPU copy, built from host storage only (CPU-tier store pread, checkpoint
    # second) on a background thread -- a lend is a tier flip (no D2H), the band is re-picked at every cascade commit, its copies
    # never go to the RESERVE release (Basalt expert_source.cpp:912-918/1204 "lendable slots keep their experts in RAM too").
    # formb196: "939 of 2304 victim(s) have no CPU copy yet" -> ten 64-row chunks. 0 = the old form (Notaus).
    FLLIPER_FORMHP_ROOM_RAM_COPY = EnvBool(True)
    # formhp-int4gil-1031: checkpoint nibble codes -> ggml 64-blocks in ONE C call outside the GIL (layers/quantization/ggml_blocks_cpp.py;
    # byte-equal to the torch chain, which stays as fallback and oracle). Notaus 0.
    FLLIPER_FORMHP_GGML_CPP = EnvBool(True)
    # formhp-lendcopy-1029 FILL HOLD PENDING ONLY (reverted with the formb187b reset 4cf36229e; back with this A/B switch,
    # formhp-handback-1030): only a PENDING prefill's room holds the hand-back's fill, never a stage target's standing room.
    # formb205 bcf569c18 "fill stopped by a a pending chunk room (... stage 196608 standing room 5760 MiB)" ->
    # FORMHP-ROOM-HANDBACK ms=5466.9 with fill_wall 551 ms. 0 = any target naming a room holds it.
    FLLIPER_FORMHP_FILL_HOLD_PENDING_ONLY = EnvBool(True)
    # formhp-handback-1030 FILL FIRST: with the room RAM copy covering the band (a re-lend flips), a pending room does not hold
    # the fill either (formb205: 5 s hold, 1536 lent experts on the CPU tier beside 3 decoding seats). 0 = holds.
    FLLIPER_FORMHP_HANDBACK_FILL_FIRST = EnvBool(True)
    # formhp-handback-1030 GROW KEEPS FILL: a grow without a demotion / move / row change (a stage paid by the owed room) leaves
    # the in-flight hand-back fill running (formb205: 695 issued experts thrown away). 0 = every grow stops it.
    FLLIPER_FORMHP_GROW_KEEPS_FILL = EnvBool(True)
    # formhp-handback-1030 HAND-BACK BEFORE CASCADE: while lent experts wait for their slots, the cascade starts no new job, at
    # most this many s from the prefill's end (formb205: elsewhere=628, lent_back=0). 0 = off.
    FLLIPER_FORMHP_HANDBACK_CASCADE_HOLD_S = EnvFloat(2.0)
    # formhp-handbacktick-1030 HAND-BACK EAGER: the open hand-back advances at the last safe point of EVERY iteration -- right
    # before the forward launches (formhp_scheduler_hooks.handback_pre_run) -- not only at the next round tick: a fill whose
    # copies have landed (fill event done, ready() incl. the peers' ack, no round in flight: the SAME fences as at the tick)
    # flips there, an owed rest starts its copies there, the line closes there. formb206 12725d3289:
    # FORMHP-ROOM-HANDBACK ms=2701.8 with fill thread_ms=464 -- the flip waited for the tick behind the next request's
    # 1609 ms prefill forward. 0 = the tick only (Notaus).
    FLLIPER_FORMHP_HANDBACK_EAGER = EnvBool(True)
    # formhp-handback-mapup-1107 HAND-BACK WAITS FOR ITS MAP-UP: while a give-back's map-up runs on the map thread (committed at the next
    # round boundary), the open hand-back is not closed as displaced / owed (the rows have no pages YET); the commit's fill restores the
    # lend victims first. boot_..._c88eb111a8_1107_065248: lent_back=0 displaced=4574 fills=0 beside the submitted map-up.
    # 0 = the close beside the map-up as before (Notaus).
    FLLIPER_FORMHP_HANDBACK_WAIT_MAPUP = EnvBool(True)
    # formhp-handback-owedledger-1107 OWED REST KEEPS ITS LEDGER: a hand-back closed as owed keeps the lend ledger's entries still on CPU /
    # RESERVE rows (the unpaid rest's victims); the repay's fill restores them first (not the hottest by the prefill's heat), an OWED-TAIL
    # line accounts the repay. 0 = the ledger cleared at the owed close as before (Notaus).
    FLLIPER_FORMHP_HANDBACK_OWED_LEDGER = EnvBool(True)
    # formhp-round-stamp-1111 ROUND STAMP: a COMMIT carries "applies from round R" in header bytes 24-31 (uint64 LE, cursor
    # units -- the peers' own round count). Held records apply + ack before layer 0 of round R; stamp 0 applies immediately
    # as before. 0 = send ignores the stamp entirely (the old pause way). See formhp_control.round_stamp_on.
    FLLIPER_FORMHP_ROUND_STAMP = EnvBool(True)
    # v100-1225 (formhp_control, FORMHP-TABLE-ROUND): every change of the expert table names the round from which it holds, every card answers with the round before which it took it over; compared, counted, named where they differ
    FLLIPER_FORMHP_TABLE_ROUND = EnvBool(True)
    # formhp-handback-gate-1107 THE DECODE WAITS FOR THE RETURN, EVERY STEP A SAFE-POINT EVENT: before a decode / verify batch launches
    # while a hand-back is open (the prefill ended, the room goes back) the scheduler thread drives the return itself -- the side
    # empty_cache result -> the room's second phase -> the map-up's commit -> the fill's land -- each step the moment its thread /
    # event is done (waits on events, never on a scheduler tick), until every lent victim is back (lent_back == lent_rows) or the
    # budget below runs out (named fallback; the old tick path goes on).
    # boot_..._c88eb111a8_1107_065248: give-back 10 s, map-up commit 9 s, land 12 s after the step before (31 s with
    # cold experts). 0 = the tick path only (Notaus).
    FLLIPER_FORMHP_HANDBACK_GATE = EnvBool(True)
    # ... formhp-handback-nowait-1107: the EMERGENCY BRAKE of that wait (ms), no budget: the wait itself is decided by the measured price
    # (HostKvElastic.gate_price: predicted rest of the return against the cold rounds the decode would pay without the pending experts) and ends far
    # below this; unmeasured = no wait. A timeout is named (FORMHP-ROOM-HANDBACK GATE TIMEOUT) and the return goes on at the
    # next safe point (map-up / copy / side-result events ask the C++ RUN to end), never a stand-still.
    FLLIPER_FORMHP_HANDBACK_GATE_MS = EnvFloat(30000.0)  # The decode ALWAYS waits for the whole return (30 s = the emergency brake of a wedge only; was 1.5 s)
    # formhp-handback-pipe-1107 MAP-UP AND FILL OVERLAP: the give-back's map-up reports each layer as soon as it has pages, the fill (planned at the
    # submit for the target rows) copies a layer's victims while the map thread maps the next ones; commit and the ONE tier-map flip stay whole
    # at the safe point. boot_..._c88eb111a8_1107_065248: map-up 685 ms (setAccess 440 ms of it), THEN the copy. 0 = serial (Notaus).
    FLLIPER_FORMHP_HANDBACK_PIPE = EnvBool(True)
    # ... and before an EXTEND forward (a prefill: the next tick is a whole forward away, 1-3 s on Form B) the scheduler waits at
    # most this many ms for a fill thread that is predicted to finish within it (its own progress: batches issued / thread ms),
    # then flips -- never before the fill event; a decode / verify round never waits. 0 = no wait (the eager check only).
    # 500 (was 300 in d91ae606d): with ROOM SNAPSHOT FAST the batch build of formb206 shrinks from 1060 to ~420 ms, the
    # forward launches ~380 ms before the 464 ms fill thread ends -- 300 missed it (the flip behind the 1609 ms forward again),
    # 500 catches it and the forward still starts ~250 ms earlier than before both changes.
    FLLIPER_FORMHP_HANDBACK_EAGER_WAIT_MS = EnvFloat(500.0)
    # formhp-handbacktick-1030 ROOM SNAPSHOT FAST: the hand-back's resident-cache credit (formhp_chunk_fit.
    # resident_cache_free_bytes, after its empty_cache, BEFORE the shrink) reads the allocator's segments WITHOUT the trace ring
    # (torch.cuda.memory_snapshot(include_traces=False)) and is capped by reserved - allocated; no snapshot at all when the eager
    # keep parts it could serve are 0. formb205 bcf569c18 snapshot 3.6-4.4 ms before FORMHP-OWED-ALLOC armed the
    # allocation history (ring 200000, python stacks), 218-264 ms after it; formb206 12725d3289 471.4 + 215.7 ms in one
    # give-back. Same segments, same credit. 0 = the full snapshot as before (Notaus).
    FLLIPER_FORMHP_ROOM_SNAPSHOT_FAST = EnvBool(True)
    # formhp-lendcopy2-1030: the room bytes whose victims keep a copy; 0 = the chunk room's own lend ceiling
    # (FLLIPER_FORMHP_ROOM_LEND_PCT of the boot arena, formhp_chunk_fit.room_ceiling_bytes). Host RAM: named, never a refusal.
    FLLIPER_FORMHP_ROOM_RAM_COPY_MIB = EnvFloat(0.0)
    # Q1-1029 SOLL 4 (formhp_kv_elastic.room_copy_wait_max_ms): a priced wait converts at most this many ms of victims on the
    # scheduler thread; beyond it a partial room at that many conversions, the rest copied beside the rounds. 0 = no bound.
    FLLIPER_FORMHP_ROOM_COPY_WAIT_MAX_MS = EnvFloat(2000.0)
    # formhp-aheadkeep-1028 KEEP BAND (formhp_kv_elastic.ahead_keep_band): while a KV-AHEAD target stands, the copies of the
    # coldest band x n_drop host experts per layer are kept from the RESERVE release, not only the current victims' -- formb156
    # 72410cec5: victims re-picked by heat every second, a copy-down of ~140 rows/s and a release of 220-390 rows per 5 s
    # beside the decode (fresh bs6 38.7 vs 36.1 ms). At least 1 (= the victims alone, the old form).
    FLLIPER_FORMHP_KV_AHEAD_KEEP_BAND = EnvFloat(2.0)
    # formhp-kvgrow-standby-1029: a grow / chunk room takes its victims from the coldest band x n_drop host experts of a layer, those
    # with a standby CPU copy first (flip, no device-to-host copy on the scheduler thread). formb183l: down_ms 116-450 of the
    # 265-795 ms KV-WAIT per 4k request. 1 = off (the strictly coldest victims, converted on the spot).
    FLLIPER_FORMHP_KV_GROW_STANDBY_BAND = EnvFloat(2.0)
    # formhp-kvdb-1026 (host RAM holds only what does not fit on the cards): no standby copies of the
    # host experts at boot (formb66: standby=5057, ~13 GiB of the 28.82 GiB CPU tier); their CPU rows are reserved
    # (uncommitted private mapping) and a demotion copies an expert down once (card re-layout, FORMHP-KVELASTIC grow
    # "down=... bytes=... down_ms="). Default ON; 0 = the old standby copies.
    FLLIPER_FORMHP_KV_LAZY_RESERVE = EnvBool(True)
    # nemochonk-1219 (e27):
    # the RESERVE rows that fit above the host account's floor are page-locked at
    # boot INSIDE the shared cold file (one region per layer, right behind its CPU rows), so an expert the K/V ladder demotes at runtime
    # is computed zero-copy by the 5090 / the 3080s instead of the CPU door (Leiter-Boot ncl12: ZC off, door_wait 17-51 ms a round).
    # The rest stays lazy, named (FORMHP-RESERVE-PIN boot). Default ON; 0 = every reserve row lazy (the form of 26.10.).
    FLLIPER_FORMHP_RESERVE_PIN = EnvBool(True)
    # formhp-awqpf-1031: the KV-elastic grow / fill / KV-AHEAD copy-down re-lay on the card through the expert format's own batched
    # device converters (ExpertLayoutMover.fdev: grouped/AWQ/GPTQ, int4, GGUF), not only through the NVFP4 layout kernels.
    # formb225 AWQ: without it every chunk room ran on the host converters' 16 conversions per change -> 2176-row chunks. 0 = old gate.
    FLLIPER_FORMHP_KV_FILL_FMT_DEVICE = EnvBool(True)
    # formhp-chunkfit-1031 (desk/formhp-chunkfit-1031): Notaus of the three generic chunk-width fixes, each default ON --
    # CHUNK_DEMAND_LINE: the small-chunk price's per-row demand = the measured line a + b*rows at the priced width (never above the
    #   old max(growth/rows), so never narrower) instead of max(growth/rows) alone (formb225 AWQ: 0.40 -> 0.56 MiB/row self-raising);
    # PFPOOL_LINE: the pool pass price = min(max ratio x rows, upper line a + b*rows of the measured passes) inside 2x their rows;
    # ROOM_INFLIGHT_WAIT: a chunk-room lend whose victims lack only copies a RUNNING copy job is writing joins that job (bounded)
    #   or converts them on the card -- never the KV-AHEAD refusal;
    # KV_FMT_TRANSIENT: the KV-elastic fill / copy-down transient of a format's device converters from the format's counted peak
    #   (ExpertFormat ops hook device_convert_peak_bytes), not NVFP4's 2x / 3x payload (NVFP4 keeps its factors).
    FLLIPER_FORMHP_CHUNK_DEMAND_LINE = EnvBool(True)
    FLLIPER_FORMHP_PFPOOL_LINE = EnvBool(True)
    # formhp-pfcreep-1031: context-sized buffers (QSA indexer prefill logits [rows, compressed keys]) in power-of-two size classes
    # while the kept prefill pass pool routes them (formhp_pfpool.context_buffer): a long prompt's chunks re-use one segment per class
    # instead of stranding one per chunk in the kept pool (AWQ boot 31.10.: +102..128 MiB per 2624-row pass). 0 = exact as before.
    FLLIPER_FORMHP_PFPOOL_SIZE_CLASS = EnvBool(True)
    # formhp-widen-1031: a fresh-pool pass (a lend's first pass / a WIDEN) is priced at least at the learned fresh-pool peak per row
    # (pool + outside, side books apart); the WIDEN credit is the share of the old pool a WIDEN measurably gave back. 0 = old price.
    FLLIPER_FORMHP_PFPOOL_WIDEN_PRICE = EnvBool(True)
    # formhp-oom229d-1101 (formb229d NVFP4 1101_041320 / INT4 1101_042407, both OOM in the PF58 prompt; formhp_pfpool.price_parts):
    # CONTEXT_PRICE: the pool price adds the QSA indexer's prefill logits at the pass's context end beyond the smallest of the measured
    # fresh passes (<= one 128 MiB class; ChunkFit.decide hands the first request's prefix). 0 = no context term.
    FLLIPER_FORMHP_PFPOOL_CONTEXT_PRICE = EnvBool(True)
    # formhp-outtrace-1101: the OUTSIDE SEED of formhp-oom229d-1101 (2048 MiB from 7168 rows) is removed -- a blanket reserve against the rule
    #  of 24.10.; the outside is learned per prefill form (formhp_pfpool.outside_price_bytes), FORMHP-PFPOOL OUTTRACE roots it.
    # FRESH_CORROB: a fresh pool of a width no measured fresh pass >= 0.75 x its rows corroborates is priced at least at the pool seed
    # (0.9 MiB/row): the first wavefront pass after sequential ones (INT4 229d: 0.72 priced, 0.763 in the pool alone). 0 = Notaus.
    FLLIPER_FORMHP_PFPOOL_FRESH_CORROB = EnvBool(True)
    # qwen-1224 (formhp_pfpool.arm_seed): the first wide pass of a boot is priced at the largest share a row this model's last 8 boots on this card measured (formhp-boot-measure.json, x 1.1), else at the
    # model's own measured figure, instead of the 0.9 MiB a row of October. A wider pass than those boots ran, and a model nobody measured, keep the old price. 0 = 0.9 for everybody, as before
    FLLIPER_FORMHP_PFPOOL_BOOT_SEED = EnvBool(True)
    # CREDIT_CAP: the kept pool's free bytes are credited only up to the pass's pool price, never against its outside term. 0 = Notaus.
    FLLIPER_FORMHP_PFPOOL_CREDIT_CAP = EnvBool(True)
    # formhp-outtrace-1101 OUTSIDE TRACE (instrument, log lines only): torch's allocator history restricted to segment_alloc / segment_free
    # (cudaMalloc / cudaFree, no stacks) from a pool pass's start to its outside reading -- FORMHP-PFPOOL OUTTRACE names which stream (by
    # formhp-streamdrop-1102 (230y OOM): a pass on a CUDA stream other than the one that cut the kept shared pass pool drops that pool like a WIDEN (the pool's
    # free blocks serve only their own stream: 2834 MiB sat idle beside a second cut of ~2866 MiB). 0 = the pool is kept beside the new cut.
    FLLIPER_FORMHP_PFPOOL_STREAM_DROP = EnvBool(True)
    # its creator) grew the card beside the pool, when (pass-relative, which wavefront range held the baton) and what stood at the peak.
    FLLIPER_FORMHP_PFPOOL_OUTSIDE_TRACE = EnvBool(True)
    # nemochonk-1224: behind the first eight passes of a boot the trace runs on one pass in so many (1 = on every pass, as before)
    FLLIPER_FORMHP_PFPOOL_OUTTRACE_EVERY = EnvInt(16)
    FLLIPER_FORMHP_PFPOOL_OUTSIDE_CLEAN = EnvBool(True)  # formhp-outclean-1102: in-pool passes priced with the outside of passes without an empty
    # formhp-outnet-1102 (review of 15913e71a): an emptied pass's outside is recorded NET of the cache its empty returned (reserved before - after) and that
    # net figure is learned by the in-pool (clean) price too; 0 = gross, an emptied pass never learned by the in-pool price.
    FLLIPER_FORMHP_PFPOOL_OUTSIDE_NET = EnvBool(True)
    # formhp-pfroom-1113 (default ON): the outside price is never below the outside allocation an OOM observed in a pass; the kept pass pool's surplus goes back before CHUNK-FIT
    FLLIPER_FORMHP_PFPOOL_OUTSIDE_OOM_FLOOR = EnvBool(True)
    FLLIPER_FORMHP_PFPOOL_SURPLUS_TRIM = EnvBool(True)
    # formhp-pfroom-1113 (default ON): CHUNK-FIT returns the posten it holds beyond the chunk's need before it prices (alias outside cut booking, cold MCP pool, kept pool surplus)
    FLLIPER_FORMHP_PFROOM_RETURN = EnvBool(True)
    FLLIPER_FORMHP_ALIAS_OUTSIDE_BRIDGE_ONLY = EnvBool(True)
    FLLIPER_FORMHP_COLD_MCP_TRIM = EnvBool(True)
    # formhp-outtrace-1101 PLAN LINE (~1 GB free per card is the PLAN target of planners / budgets / admission sizing; at
    # runtime the line is soft, hard is only near-OOM < 400 MiB): CHUNK-FIT's width, the room's lend cap / surplus and the virtual window
    # plan to this line (the one plan margin: the pool price books none of its own). 400 = the old plan to the hard line.
    FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB = EnvInt(1024)
    # formhp-outtrace-1101 KEPT RELEASE CREDIT: the room's give-back estimate at the lend's end (prefill-done) counts the kept pass pools'
    # wholly free segments (release + empty_cache return them in that call); before, the room waited for VRAM the pool held (INT4 230a). 0 = off.
    FLLIPER_FORMHP_ROOM_KEPT_RELEASE_CREDIT = EnvBool(True)
    # formhp-widen-1031: the chunk floor never lifts a width whose own price does not fit avail above the near-OOM line (plan rule).
    FLLIPER_FORMHP_CHUNK_PRICE_GUARD = EnvBool(True)
    # formhp-i4layout-1031: INT4 g128 experts move through the NVFP4 layout kernels (nvfp4_expert_layout_kernels SCALE_I4) -- cold ring,
    # swap mover mode gpu with the engine's native units, KV-elastic card mover; 0 = torch gathers + the fdev mover (A/B only).
    FLLIPER_FORMHP_I4_LAYOUT_KERNELS = EnvBool(True)
    FLLIPER_FORMHP_ROOM_INFLIGHT_WAIT = EnvBool(True)
    FLLIPER_FORMHP_KV_FMT_TRANSIENT = EnvBool(True)
    FLLIPER_FORMHP_KV_TAIL_KEEP = EnvBool(True)  # formhp-kvgrp-1031: re-map a field with live blocks in its allocator slack (staged + restored)
    FLLIPER_FORMHP_KV_MID_KEEP = EnvBool(True)  # formhp-kvmid-1031: re-map a field that sits INSIDE a bigger saver allocation (shared lattice plan per allocation)
    FLLIPER_FORMHP_KV_GROUP = EnvBool(True)  # formhp-kvmid-1031: the host tier's small per-expert fields are born in ONE granule-aligned allocation per module
    # formhp-hostram-1027 RESERVE RELEASE: a filled RESERVE row (a demoted host expert's CPU copy) that no CPU expert used,
    # no grow flipped into and no write touched for this many seconds is unpinned and MADV_DONTNEED'd (formb91: 7975 MiB
    # stayed committed after the shrink + fill put the experts back on the 5090). Looked at every *_EVERY_S. 0 = never.
    # formhp-hostram2-1027: 300 -> 5 s, 30 -> 5 s: formb94 (5e3fb5873) held kv_reserve=8106 MiB from the fill to the
    # release, and all four KV grows of that boot were standby=0 converted=N -- the hold bought not one flip. A row
    # unreferenced for 5 s (the fill put its expert back on the card, or it moved) goes back at the next quiet tick.
    FLLIPER_FORMHP_KV_RESERVE_RELEASE_S = EnvFloat(5.0)
    # formhp-hostkonto-reserve-1130 (425): the RESERVE rows are a post of the host account (kv_reserve) and GIVE: while MemAvailable is
    # below the account's floor, standby copies of experts the 5090 holds are released first (the standing target, the room hold
    # and hold_s do not protect them then), at most ..._HOST_GIVE_MS a pass, the shortfall + ..._STEP_MIB; no NEW standing copy is
    # made while MemAvailable is below the floor + step (+ ..._STANDING_HEADROOM_MIB for two minutes behind such a give). 0 = the copies stay whatever the host has left
    FLLIPER_FORMHP_KV_RESERVE_HOST_GIVE = EnvBool(True)
    FLLIPER_FORMHP_KV_RESERVE_HOST_GIVE_STEP_MIB = EnvFloat(1024.0)
    FLLIPER_FORMHP_KV_RESERVE_HOST_GIVE_MS = EnvFloat(50.0)
    FLLIPER_FORMHP_KV_RESERVE_HOST_POKE_S = EnvFloat(5.0)
    FLLIPER_FORMHP_KV_RESERVE_STANDING_HEADROOM_MIB = EnvFloat(3072.0)
    FLLIPER_FORMHP_KV_RESERVE_RELEASE_EVERY_S = EnvFloat(5.0)
    # nemochonk-1224: the part of the scheduler's thread the release takes while rows are left (a row's unpinning is some 11 ms beside a decoding card, and one row is the least there is). Below 1 a host give
    # of no more than a step waits behind somebody's first token as well. 1 = as before. May change in the running server (formhp_kv_elastic.release_share)
    FLLIPER_FORMHP_KV_RESERVE_RELEASE_SHARE = EnvFloat(0.1)
    # formhp-absturz-1027 FORMHP-PINCACHE (formb66): torch's pinned-host cache on the Form B host grew to 67.5 GB
    # (PDFLIP-MEM-RANK pin_torch_held_mib) and pushed the host into swap; above this many GiB the cached (unused) pinned
    # blocks go back to the OS at the next scheduler tick (checked every FLLIPER_FORMHP_PIN_CACHE_EVERY_S). 0 = off.
    FLLIPER_FORMHP_PIN_CACHE_MAX_GIB = EnvFloat(6.0)
    FLLIPER_FORMHP_PIN_CACHE_EVERY_S = EnvFloat(5.0)
    # formhp-hostmem-1027 FORMHP-HOSTMEM (formb75: TP0 malloc in use 1 -> 118 GB, pinned and shmem flat): the
    # host's RAM per minute split by cause -- heap in use / free (arenas), glibc's mmapped chunks with the size of the new
    # ones (the allocation's fingerprint), pinned cache, shmem, named regions (kv_reserve, cpu_arena), the rest; malloc_trim
    # when the free heap is above TRIM_GIB; a torch CPU tensor census (owner chain of the biggest group) when malloc in use
    # grew CENSUS_GIB since the last one (at most every CENSUS_EVERY_S). Reads only, refuses nothing. 0 = off.
    # The census is on request only (CENSUS_GIB=0): gc.get_objects() from a second thread takes a reference to a tuple the
    # scheduler is still filling, and the scheduler ends with "SystemError: ... bad argument to internal function".
    FLLIPER_FORMHP_HOSTMEM = EnvBool(True)
    FLLIPER_FORMHP_HOSTMEM_EVERY_S = EnvFloat(60.0)
    FLLIPER_FORMHP_HOSTMEM_TRIM_GIB = EnvFloat(1.0)
    FLLIPER_FORMHP_HOSTMEM_NAME_MIB = EnvFloat(256.0)
    FLLIPER_FORMHP_HOSTMEM_CENSUS_GIB = EnvFloat(0.0)
    # formhp-hostram2-1027: 600 -> 60 (formb94: the +20 GiB minute came 3 min after the first census and
    # went unnamed; one census measured cost_ms=6) -- and the census line now lists the big anonymous blocks (anon_blocks)
    FLLIPER_FORMHP_HOSTMEM_CENSUS_EVERY_S = EnvFloat(60.0)
    # formhp-kvplatz-1027 (a) (formb71: 3 of 4 KV grows were for prompts whose prefix a RUNNING request held -- 62 new
    # tokens priced as 168766): the Form B census counts a prompt prefix two requests hold in one set of tree pages ONCE
    # (D-MEM-SHARE's trie arithmetic + NO_TOKEN guard, without the front header Form B does not have). Default ON; acts only
    # while FLLIPER_PDFLIP_D_MEM_SHARE (the guard's switch) is on; 0 = every prompt counted whole.
    FLLIPER_FORMHP_KV_SHARE = EnvBool(True)
    # formhp-kvplatz-1027 (b): a KV grow for the QUEUE takes host expert slots only when it pays in total tokens/s
    # (n running seats x the demotion's added window ms <= the round ms, the demotion priced by heat x TIER-COST); else the
    # queued request waits for a turn end, at most this many seconds. The running requests' own KV is never deferred.
    # 0 = every admission grow goes at once (the pre-1027 form).
    # formhp-int2-1027: 0 -- a request is admitted by seat and K/V and its prefill starts at once (26.10.); deferring an admission
    # up to 10 s contradicts it. The prefix census (FLLIPER_FORMHP_KV_SHARE) stays on; the defer has to be asked for.
    FLLIPER_FORMHP_KV_GROW_DEFER_S = EnvFloat(0.0)
    # formhp-kvfloor-1101
    #  (the word the formhp-int2-1027 comment above asked for; formb230q: five
    # running ~140k sessions + the 6th admitted grew the stage 458752->851968, slots_per_layer 65->32, prefill 101 tok/s):
    # the queue HEAD's KV (lifetime price) does not take host expert slots below FLOOR_SLOTS per layer while a request runs; the
    # running requests' own KV, a lone request (also 1M tokens) and a head that fits the mapped stage are never held. The hold
    # ends at a turn end or after FLOOR_WAIT_S (a plan target, never a stall). FLOOR=0 = the pre-1101 form (every admission
    # grows at once); FLOOR_SLOTS stays off when even the first stage gives fewer slots (named once). Default ON.
    FLLIPER_FORMHP_KV_FLOOR = EnvBool(True)
    FLLIPER_FORMHP_KV_FLOOR_SLOTS = EnvInt(100)
    FLLIPER_FORMHP_KV_FLOOR_WAIT_S = EnvFloat(30.0)
    # formhp-stagefallback-1101 (formb230t rid 8c0515ca: 128 x "deferred 786432->917504: ... needs more KV + GDN anchor bytes than every
    # host slot frees" until the client aborted -- the grow asked for the top stage (two queue heads) and
    # booked the 3003 MiB pending chunk room with it; 41 slots pay the stage, none the pair): a stage grow nobody pays tries the stage
    # ALONE (the room asks again at its chunk), then the lower stages that hold running need + queue head. Default ON; 0 = refuse as before.
    FLLIPER_FORMHP_KV_STAGE_FALLBACK = EnvBool(True)
    # formhp-demandheads-1102 (230t grow 786432->917504, slots/layer 113->42, for a second queue head while the first alone
    # fitted the mapped stage; the stage-fallback would now REALIZE such an over-ask): the KV census counts only the queue heads the
    # next prefill pass can start (queue order, pass budget = chunked_prefill_size / max_prefill_tokens; the first head always; a head
    # behind a pass-filling prefill is counted when it becomes the first). Default ON; 0 = every free seat's head as before.
    FLLIPER_FORMHP_KV_HEADS_NEXT_TICK = EnvBool(True)
    # heat window: re-rank a layer every N observed rounds; heat kept per re-rank; a candidate must be HYSTERESIS
    # (relative) AND MIN_GAIN lookups (absolute) hotter than its victim; at most MAX_PER_LAYER pairs per layer per
    # re-rank; a layer is ranked only after MIN_OBS lookups
    # formhp-cascadetune-1026: 64 rounds x decay 0.75 = an effective window of 256 rounds (~45 s at formb15's 5.5 rounds/s);
    # was 32 x 0.5 (64 rounds, 3-5 lookups per boundary expert: the cascade shuffled on sampling noise)
    FLLIPER_FORMHP_SWAP_PERIOD_ROUNDS = EnvInt(64)
    FLLIPER_FORMHP_SWAP_DECAY = EnvFloat(0.75)
    # formhp-cascadegrow-1027: the cascade's FRESH heat (wall-time half-life, s) for the KV grow's victims and the repair plan;
    # the repair window after a KV grow (s, 0 = off: next job at once, fresh blend, unpaced staging); the staging's minimum
    # wall-time share when rounds are slower than its per-round budget (0 = wait for the boundary as before)
    FLLIPER_FORMHP_SWAP_FRESH_HALF_S = EnvFloat(3.0)
    FLLIPER_FORMHP_SWAP_URGENT_S = EnvFloat(8.0)
    FLLIPER_FORMHP_SWAP_WALL_DUTY = EnvFloat(0.5)
    # formhp-cascadegrow-1027 (formb77b): the repair window also opens when the fresh DECODE share on the CPU tier exceeds
    # max(DRIFT_ABS, DRIFT_RATIO x the usage's planned CPU share) -- a traffic shift, not only a KV grow (0 = off)
    FLLIPER_FORMHP_SWAP_DRIFT = EnvBool(True)
    FLLIPER_FORMHP_SWAP_DRIFT_ABS = EnvFloat(0.02)
    FLLIPER_FORMHP_SWAP_DRIFT_RATIO = EnvFloat(3.0)
    # formhp-kvback-1030 Hebel 2 (KALT-UNTER-AGENTENLAST-1030 Punkt 3, formb204pd: prefills every ~2 s, heat 42-46
    # rounds ~1.6 s -> 19k-27k moves/min without a gain): a PREFILL window's routing (a window wider than the decode door,
    # FormhpHostRuntime) no longer feeds the decode placement's heat -- not the usage, not the fresh decode heat, not the
    # round count that decays the usage, not the tuner's decode lookups; it is kept apart (``heat_prefill``, instrument) and
    # enters the usage / fresh heat only with weight PREFILL_HEAT_W (0 = not at all). The prefill arena and the cold ring are
    # not on this path. 0 = the pre-1030 form (prefill rows feed the decode heat as before).
    FLLIPER_FORMHP_SWAP_HEAT_SPLIT = EnvBool(True)
    FLLIPER_FORMHP_SWAP_PREFILL_HEAT_W = EnvFloat(0.0)
    # formhp-kvback-1030 Hebel 3 (Punkt 4: urgent=1 in 80-90 % of the jobs, the backlog trigger fed 100 % by
    # defer_why=mailbox/no_spare -- missing spare homes, not bandwidth): the repair window's backlog trigger counts only the
    # pairs NOT refused by the spare/lane admission (``mailbox``, of it ``no_spare``). 0 = every deferred pair counts.
    FLLIPER_FORMHP_SWAP_BACKLOG_NET = EnvBool(True)
    # formhp-heatfix-1030 (HOSTEXP-31-8-1030: under HEAT_SPLIT the tuner's blocks were thin bs1 decode blocks -> decay 0.64,
    # memory 2.8 rounds, cost_lookup_host an average > peer, gap_host_peer inf, host_experts_med 31 -> 8). HEATFIX = master
    # Notaus of the parts below (0 = all of them off, the 12725d328 form); each part has its own switch for a bisect:
    # TUNE_BLOCK_MIN = the tuner's decay is estimated over DECODE blocks of at least this many lookups per expert and layer
    #   (one common mask over the three blocks; 0 = every re-rank block, the old form);
    # TUNE_DECAY_FLOOR = the measured decay never below the named seed (seed_decay ** (1 / seed_decay_rounds), 0.9147);
    # TUNE_MARGINAL = cost per lookup as the MARGINAL price (FORMHP-TIER-COST fit, us per touched expert; else the mean),
    #   projected onto the tier order c_host <= c_peer <= c_cpu, a gap never inf (dc <= 0 -> the route's seed gap);
    # TUNE_JOB_FLOOR = the staging overhead per pair is charged over at least adapt_swaps pairs per job (a 1-6 pair job no
    #   longer inflates swap_cost 20-30x);
    # PROMPT_FLOOR = the prompt threshold never below the decode door's rows x top_k (a multi-seat decode window is never a
    #   prompt);
    # VICTIM_PREFILL_W = the prefill windows' routing (heat_prefill) as a PRIOR in victim_heat with this weight on its share
    #   (KV-grow / chunk-room victims and the refill's hottest; 0 = off).
    FLLIPER_FORMHP_SWAP_HEATFIX = EnvBool(True)
    FLLIPER_FORMHP_SWAP_TUNE_BLOCK_MIN = EnvFloat(2.0)
    FLLIPER_FORMHP_SWAP_TUNE_DECAY_FLOOR = EnvBool(True)
    FLLIPER_FORMHP_SWAP_TUNE_MARGINAL = EnvBool(True)
    FLLIPER_FORMHP_SWAP_TUNE_JOB_FLOOR = EnvBool(True)
    FLLIPER_FORMHP_SWAP_PROMPT_FLOOR = EnvBool(True)
    FLLIPER_FORMHP_SWAP_VICTIM_PREFILL_W = EnvFloat(0.1)
    # formhp-cascadegrow-1027 (formb79): a KV grow / chunk room waits this long for the cascade's staging thread to finish
    # its unit (then the job is dropped and the room granted in the same tick); 0 = refuse at once (the 1026 behaviour)
    FLLIPER_FORMHP_SWAP_YIELD_WAIT_S = EnvFloat(0.5)
    # formhp-swappace-1027 (formb82 bs6: t_round 17 ms vs 113-124 ms wall rounds): the swap staging's work per round boundary is
    # at least this share of the measured wall round, and one COMMIT part's budget at least the second share
    FLLIPER_FORMHP_SWAP_PACE_WALL_FRAC = EnvFloat(0.25)
    # formhp-linkpace-1028 (formhp_link_pace): beside the decode the staging skips its per-boundary pace wait while every PCIe
    # direction the stage uses is measured (NVML PcieThroughput, one daemon thread) below LINK_FREE_FRAC x the link's
    # capacity -- DOWN = the 5090's TX, UP = the 5090's RX + the 3080s' TX; busy or unmeasured = the pace above. formb169:
    # moves_per_round 0.9-1.2 (~70 MB/s) at bw_host_peer 6.82 GB/s measured, deferred up to 1411. 0 = the wall pace always.
    FLLIPER_FORMHP_SWAP_LINK_PACE = EnvBool(True)
    FLLIPER_FORMHP_SWAP_LINK_FREE_FRAC = EnvFloat(0.5)
    # formhp-transhost-1029 (formhp_swap_cpu_gov): beside running decode rounds the swap staging units wait (GIL released, bounded) while
    # the swap / plan threads' thread-CPU exceeds DUTY cores (token bucket, burst BURST_MS). formb183l bs1 Latte: swap threads 11.4-14.1 ms
    # CPU per round (warm 3.5-6.3), scheduler sleep_ms 7.2-9.5 (warm 1-3.8), wall 24 vs 16-17 ms. 0 = no budget (A/B)
    # formhp-restore-1030 (new features ON, weaknesses fixed not switched off): default ON with the govfix-1029 window bucket
    # at WINDOW_MS=1000 -- a formb187-shaped load replay (test_formhp_swap_cpu_gov_1029) waits 0 there (200 ms: 3 % of the wall,
    # the pre-fix 12 ms bucket of formb187: bs6 35.6 vs 32.5 ms/round). Notaus: 0 = no budget (formb187b's state)
    FLLIPER_FORMHP_SWAP_CPU_GOV = EnvBool(True)
    FLLIPER_FORMHP_SWAP_CPU_DUTY = EnvFloat(0.35)
    FLLIPER_FORMHP_SWAP_CPU_BURST_MS = EnvFloat(12.0)
    # formhp-govfix-1029: the bucket holds max(BURST_MS, DUTY x WINDOW_MS) -- the CPU cap is an average over the window (formb187 A/B:
    # a 12 ms bucket under 10-30 ms staging units waited 87 s at 0.28-0.32 cores average use, bs6 +4.4 ms/round, cold +30 %). 0 = BURST_MS only.
    # formhp-restore-1030: 1000 (was 200) -- bucket 350 ms at duty 0.35; the formb187-shaped replay waits 0 (200: 110 waits / 1.9 s in 60 s)
    FLLIPER_FORMHP_SWAP_CPU_WINDOW_MS = EnvFloat(1000.0)
    FLLIPER_FORMHP_SWAP_COMMIT_WALL_FRAC = EnvFloat(0.05)
    FLLIPER_FORMHP_SWAP_HYSTERESIS = EnvFloat(0.25)
    FLLIPER_FORMHP_SWAP_MIN_GAIN = EnvFloat(4.0)
    FLLIPER_FORMHP_SWAP_MAX_PER_LAYER = EnvInt(8)
    FLLIPER_FORMHP_SWAP_MIN_OBS = EnvInt(64)
    # shared mailbox slots per peer and direction (= pairs per peer per cascade job; 2.7 MiB each, x4 in /dev/shm)
    # formhp-swaplfu-1026: 0 = derived from the plan's host-RAM ledger line for the mailbox (formhp_plan.host_ram_ledger
    # mailbox_gib), > 0 = that many slots
    FLLIPER_FORMHP_SWAP_SLOTS = EnvInt(0)
    # formhp-nocpu-1108: a KV / room grow's lane hold never waits for a NON-room ('pair') cascade job in flight;
    # a room 'back' job is dropped, a room 'out' job is waited for. 0 = the old wait (bisect only)
    FLLIPER_FORMHP_LANE_FOREIGN_NOWAIT = EnvBool(True)
    # formhp-stepwait-1110 L1b (residency-luecken-design-1110): ONE lend target per lane episode -- the wait's key no longer carries the pass width
    # (tokens_to / k); a back job is dropped at most once per episode. Default on; 0 = the old per-width key (bisect only)
    FLLIPER_FORMHP_LANE_EPISODE_KEY = EnvBool(True)
    # formhp-cascadetune-1026 (formhp_swap_cascade.CascadeSettings): a pair must also be SIGNIFICANT (gain >= Z * sqrt(h_c + h_v),
    # Poisson sigmas) and WORTH IT (heat gap in lookups/s >= COST_MS / (SAVING_US * HORIZON_S): the move pays for itself
    # within HORIZON_S of decode); an expert that moved is frozen COOLDOWN_PERIODS periods and does not move back for
    # MOVEBACK_PERIODS; background staging takes at most STAGE_BUDGET_MS per round boundary (0 = unpaced)
    FLLIPER_FORMHP_SWAP_Z = EnvFloat(3.0)
    FLLIPER_FORMHP_SWAP_HORIZON_S = EnvFloat(60.0)
    FLLIPER_FORMHP_SWAP_COST_MS_HOST_PEER = EnvFloat(1.0)
    FLLIPER_FORMHP_SWAP_COST_MS_PEER_CPU = EnvFloat(5.0)
    FLLIPER_FORMHP_SWAP_SAVING_US_HOST_PEER = EnvFloat(10.0)
    FLLIPER_FORMHP_SWAP_SAVING_US_PEER_CPU = EnvFloat(300.0)
    FLLIPER_FORMHP_SWAP_COOLDOWN_PERIODS = EnvFloat(1.0)
    FLLIPER_FORMHP_SWAP_MOVEBACK_PERIODS = EnvFloat(8.0)
    FLLIPER_FORMHP_SWAP_STAGE_BUDGET_MS = EnvFloat(20.0)
    # main-1224 (FORMHP-STAGE-WHEN-USED, layers/moe/formhp_swap_cascade.stage_unused, every booking): the 256 MiB for the exchange's packets, and its line of 512 MiB instead of 400, are kept from the first packet on
    # that lies on the host card, not from the start: where the buffer exchange moves experts from card to card none ever does. 0 = from the start, as before; also in the switch file
    FLLIPER_FORMHP_STAGE_WHEN_USED = EnvBool(True)
    # formhp-swaplfu-1026 (formhp_swap_cascade + formhp_swap_tune): POLICY "decayed_lfu" (default) -- decayed
    # least-frequently-used ranking, pairs ordered by gain, the 5090 swaps with the CPU directly; EVERY parameter (pairs per
    # job, gaps / host margin, decay, prompt seeding, ping-pong damping, staging pace, re-layout batch) is derived at
    # runtime from this boot's measurements (FORMHP-SWAP-TUNE names measured|seed per value). "gated" = the
    # formhp-cascadetune-1026 gates above (A/B).
    FLLIPER_FORMHP_SWAP_POLICY = EnvStr("decayed_lfu")
    # the ggml <-> Marlin re-layout of a CPU <-> card move runs on the 5090 (nvfp4_expert_layout_kernels, raw bytes over
    # DMA); 0 = the CPU converters (the old path)
    FLLIPER_FORMHP_SWAP_GPU_CONVERT = EnvBool(True)
    # formhp-swapbw-1026: scheduler iterations without a running batch drive the cascade (no round boundaries needed) and
    # plan jobs bounded only by the mailbox -- the post-boot re-placement in one push; 0 = round boundaries only (old)
    FLLIPER_FORMHP_SWAP_IDLE_PUSH = EnvBool(True)
    # formhp-p2p-1026: host <-> 3080 swap moves card to card over barlink BAR1 (a directed region 'formhp-swap' on each 3080,
    # FLLIPER_FORMHP_SWAP_P2P_SLOTS DOWN + as many UP slots, booked in the plan's peer dispatch post); the mailbox keeps the
    # moves with the CPU tier. 0 = every move through the host mailbox (the old path). A failed region open falls back by name.
    FLLIPER_FORMHP_SWAP_P2P = EnvBool(True)
    # formhp-peerpost-1028 (formhp_plan.peer_runtime_gap_mib): the peer runtime post adds the measured planned-vs-NVML gap of
    # formb170g (411 MiB idle: 656/694 MiB free on the 3080s against ~1067 planned) -- the 1-GB corridor is the idle plan
    # again (~4 expert slots per layer less per 3080). 0 turns off only this measured gap: the ladder entry (formhp-ladder3080b-1110) and the prefill pieces seed
    # (formhp-v100set-1110) stay booked, so the post is then the formb16/18 post plus those items.
    FLLIPER_FORMHP_PEER_POST_GAP = EnvBool(True)
    # formhp-peeroom-1029 (barlink_abort_gate.make_private_poll_stream): the barlink watchdog's status copy runs on a driver-made
    # stream of its own, never on one of torch's 32 pooled streams -- a pooled one was the MOE-LEAN capture stream of the same
    # rank (formb190 / formb188c TP2: cudaErrorCapturedEvent, invalidated capture, its private pool never released). Read by
    # name in barlink_abort_gate.poll_private_stream_enabled. 0 = the pooled torch.cuda.Stream (old).
    FLLIPER_BARLINK_POLL_PRIVATE_STREAM = EnvBool(True)
    # formhp-peeroom-1029 (layers/moe/formhp_peer_scratch): a 3080's prefill sub-chunk Marlin caches (cache13 + cache2, 125 MiB at
    # 2048 rows) are HELD from the peer's construction on -- the plan's transient post, never a fresh allocation at the prefill
    # spike (formb190 TP2 OOM, 100 MiB) -- and the plan's ring post books the 3 blobs a row the runtime holds. Read by
    # name in formhp_peer_scratch.peer_pf_book_enabled. 0 = per-call caches and the 2-blob ring post (old).
    FLLIPER_FORMHP_PEER_PF_BOOK = EnvBool(True)
    # formhp-peercache-1028 (formhp_peer_graph.trim_after_capture): after the peer graph capture the eager warm-ups' blocks go
    # back to the driver (empty_cache before the engine loop starts). formb171: 910 / 861 MiB reserved-but-free on the 3080s
    # (allocated non-expert ~281 MiB) -- the unbooked peer post. 0 = keep the cache.
    FLLIPER_FORMHP_PEER_CAPTURE_TRIM = EnvBool(True)
    # formhp-p2pcheck-1028 (rig task #174: P2P over the PEX switch delivered wrong data without ACS redirect): every
    # FLLIPER_FORMHP_SWAP_P2P_CHECK_EVERY-th expert moved over BAR1 is checked bit-exact -- DOWN read back over BAR1 and
    # compared byte for byte, UP by a payload checksum the 3080 writes into the slot header -- plus a boot self-test of the
    # DOWN slots (FORMHP-SWAP-P2P-CHECK selftest). A mismatch is never landed: re-read/rewritten once, then the BAR1 lanes
    # fall back to the mailbox for every later plan; a second mismatch disables the cascade by name. 0 = no checks.
    # formhp-p2pdirect-1028:
    # host <-> 3080 moves straight into the 3080's expert slots -- the 3080s move their arena into exportable VMM
    # allocations (one per layer), the 5090 maps them through each 3080's BAR1, DOWN writes the spare slot, UP reads the
    # occupied slot; no 'formhp-swap' slot region (booked: allocation rounding + self-test tail), no UP zone on the 5090, no
    # LAND / PREPARE copies on the 3080s. Boot self-test FORMHP-SWAP-P2P-DIRECT selftest. 0 = the slot region as before.
    FLLIPER_FORMHP_SWAP_P2P_DIRECT = EnvBool(True)
    # formhp-p2pborn-1029: a Form B 3080 peer creates its expert arena INSIDE the exportable allocations at load (the four big
    # Marlin fields as views of one VMM allocation per MoE layer, kept by the in-place repack) -- no move, no per-layer peak.
    # formb175: the move afterwards needed 553 MiB per layer against 661 MiB free - 400 near-OOM; both 3080s fell back to the
    # mailbox. 0 = load into torch memory and move at the open (a layer as peak).
    FLLIPER_FORMHP_SWAP_P2P_DIRECT_BORN = EnvBool(True)
    FLLIPER_FORMHP_SWAP_P2P_CHECK = EnvBool(True)
    FLLIPER_FORMHP_SWAP_P2P_CHECK_EVERY = EnvFloat(16.0)
    # formhp-p2pslots-1028: slots per 3080 of the 'formhp-swap' region (> 0 = that many, BOOKED in the peer dispatch post: the
    # plan pays them with that 3080's expert slots); AUTO (default on) grows them from the 3080's measured free VRAM beyond
    # the peer runtime post and the keep (max(1-GB line, near-OOM 400 + user reserve)), never below the booked count. The
    # 5090's UP zone stays at the booked 32 per 3080 (UP slots beyond it are read over BAR1). formb169: 32 + 32 slots = the
    # 64 host<->peer pairs per job every job hit; the 3080s run at 180-202 MiB free (NVML) in steady state.
    FLLIPER_FORMHP_SWAP_P2P_SLOTS = EnvInt(0)
    FLLIPER_FORMHP_SWAP_P2P_SLOTS_AUTO = EnvBool(True)
    # formhp-mailoverflow-1028 (formhp_swap_cascade.half_lane): a 5090 <-> 3080 half whose seat's BAR1 lane is full goes
    # through the host-RAM mailbox (193 slots per seat and direction) instead of being deferred (Basalt: swap spares in RAM,
    # generate.cpp:4389). formb169: host<->peer=64 per job = 2 x 32 BAR1 slots, deferred up to 1411. 0 = BAR1 only.
    FLLIPER_FORMHP_SWAP_MAIL_OVERFLOW = EnvBool(True)
    # formhp-cpuswap-1026: moves with the CPU tier as bulk DMAs -- 5090 slots -> CPU rows of all layers per conversion batch,
    # card -> CPU staging as ONE D2H into pinned rows, the commit's CPU-row writes as one parallel copy on the CPU tier's pools
    # (FORMHP-SWAP-PATH names the path per job). 0 = the old path (per-layer units, pageable D2H, per-row copies).
    FLLIPER_FORMHP_SWAP_CPU_BULK = EnvBool(True)
    # formhp-cpuswap-1026: an idle-push job stages its up half (mailbox -> 5090 / CPU) beside its down half on a second
    # stream once the PREPARE is acked, each half sized from half the staging room. 0 = down, then up (the old order).
    FLLIPER_FORMHP_SWAP_OVERLAP = EnvBool(True)
    # formhp-cpuswap-1026 (commit = flip): incoming experts are written into SPARE homes (unreferenced 5090 / 3080 slots of a
    # small ring, unreferenced CPU rows = the KV-elastic standby rows) while the old ones serve; the 3080s land theirs on
    # their swap thread (LAND record); the COMMIT is one table flip, no budgeted parts. 0 = land at the commit in parts.
    FLLIPER_FORMHP_SWAP_FLIP = EnvBool(True)
    # spare slots per layer the cascade keeps free on the 5090 and on each 3080 for the flip (its coldest experts go to
    # the CPU tier once; VRAM: ring x layers x one expert per card, mapped already -- 2 x 48 x 2.77 MB = 266 MB per card)
    FLLIPER_FORMHP_SWAP_RING_SLOTS = EnvInt(2)
    # formhp-hwing-1104 (plan v8 D1-d, package W H-W1; 230br: no_spare = 99.2 % of the mailbox refusals, 379615 of 382606): the ring target of
    # each (layer, card) follows the arrivals its flip commits land there -- max(RING_SLOTS, ceil(EWMA)+1), capped at 6 (RING_ADAPT_MAX), extra
    # spares <= 48 per card (RING_EXTRA_BUDGET; homes are not returned), raises bundled every 8 pair commits. It only empties existing homes
    # (their coldest experts go to CPU rows), it adds no VRAM state place. Default ON; 0 = RING_SLOTS everywhere.
    FLLIPER_FORMHP_SWAP_RING_ADAPT = EnvBool(True)
    # formhp-nospare-b5-1113 (NS2B5; PR2B3 / BASIS-5 live: 5090|3080 no_spare 79-93 % of the candidates, 95 % of them lacking the ARRIVAL home on the 5090):
    # a flip-form pair plan needs a spare home per arrival and layer (the ring keeps 2-6), so a plan carries ~20-40 pairs although host_cap is 384. A swap of two
    # occupied homes needs none: the in-place form is the pair form's
    # old commit (``check_permutation``, the landing into the vacated homes at the COMMIT parts, measured 1.5-2.5 ms for 8-27 lane items, ~50 ms for 170-1270).
    # When the last flip plan was starved (no_spare refusals >= STARVE_RATIO x its pairs and >= STARVE_MIN) the NEXT pair hand-over plans in that form
    # (5090 / 3080 / V100 exchanges only: no CPU tier, no partner<->partner pair, at most MAX_PAIRS pairs), then the flip form returns. Default ON.
    # FLLIPER_FORMHP_SWAP_INPLACE (the in-place gates' switch, default ON) switches it off with the rest of the in-place work.
    FLLIPER_FORMHP_PAIR_INPLACE_FORM = EnvBool(True)
    FLLIPER_FORMHP_PAIR_INPLACE_MAX_PAIRS = EnvInt(64)
    FLLIPER_FORMHP_PAIR_INPLACE_STARVE_MIN = EnvInt(16)
    FLLIPER_FORMHP_PAIR_INPLACE_STARVE_RATIO = EnvInt(4)
    # the hunger verdict is a WINDOW of the flip plans taken (default one FEATURE-EFFECT window, 60 s) and counts only the refusals the in-place form can take
    # (no V100 lack, no CPU tier, no partner<->partner pair); the K1F boot after READY is 63 % V100 x16 lack, which in-place cannot cure (the V100 LAND needs a FREE slot)
    FLLIPER_FORMHP_PAIR_INPLACE_WINDOW_S = EnvFloat(60.0)
    # formhp-nospare-b5-1113: the ring's extra spares per card above the seed (RING_EXTRA_BUDGET, 48) as a knob, so a boot can step the arrival buffer of the card that
    # binds (spare_probe / no_spare_lack name it) without a code change -- the stepwise rule for a reserve (small steps, only where it binds). Default = the old 48.
    FLLIPER_FORMHP_SWAP_RING_EXTRA_BUDGET = EnvInt(48)
    # formhp-nospare-b5-1113 (NS3B5; K1F after READY: t4 = V100 x16 is 63 % of the no_spare lacks while the V100 x4 holds 63 free homes per layer idle): a V100 short of ring spares parks
    # its coldest expert on a free home of a SLOWER V100 over the existing ``job.v2v`` path (source UP slot -> destination DOWN slot, the destination LANDs) instead of on a CPU row.
    # Default ON; 0 = the CPU row as before.
    FLLIPER_FORMHP_RING_V2V_PARK = EnvBool(True)
    # formhp-nospare-b5-1113 (review A1, NS3B5): the in-place pair form stages the incoming experts of a Marlin card in a DEVICE buffer at the LAND (the peer's swap thread, beside the
    # decode; bounded by the card's staging room) and the COMMIT copies device to device; 0 = the COMMIT lands from the mailbox at the round start (0.24 ms per expert on a 3080)
    FLLIPER_FORMHP_PAIR_STAGE = EnvBool(True)
    # per-peer ceiling of the device buffer of one in-place plan (the plan's pair cap = this / the mailbox row size, at most MAX_PAIRS); the peer's own LAND still refuses past the card's
    # staging room (``staging_room_bytes``: the booked staging room above the corridor floor) -- the card decides, this only keeps a plan inside what one card can be asked
    FLLIPER_FORMHP_PAIR_INPLACE_STAGE_MIB = EnvInt(96)
    # formhp-coldstart-1029 stage 1 (placement by a MEASURED cost model per card -- GEMM time, not datasheet bandwidth):
    # host <-> 3080 exchanges are decided by formhp_place_cost (max over the cards of fixed + touched x t_expert(rows), bs1 and bs6 separately); the
    # strict 5090 > 3080 order for those pairs is off. PLACE_COST = a JSON file / string with the measured tables (see formhp_place_cost.py; unset = the
    # documented seeds). 0 = the strict order as before (A/B).
    # vorerst AUS bis der Peer-Weg auf D2D-Physik ist (A/B formb192 vs 192e: an = bs6 37,4 / aus = 32,4 ms,
    # peer_rtt 15-18 ms statt <= 8). WIEDER EINSCHALTEN, sobald peer_rtt <= 8 ms und peer_wait bs6 <= 3 ms am Metall belegt sind
    # (it is to be switched on again then).
    FLLIPER_FORMHP_PLACE_COST_ON = EnvBool(False)
    # formhp-coldstart-1029: the former FLLIPER_FORMHP_SWAP_COPY_SM (stage 2a, the SM descriptor-table copy for DOWN field runs) is GONE as a
    # switch (stage 2b review, Q1 SOLL-5): the kernel stays and is chosen by ONE route decision for the moves and the op path --
    # FLLIPER_FORMHP_SWAP_LARGE_ROUTE (auto = the D2D probe measures CE vs COPY_SM per boot and checks the SM bytes; sm / ce force).
    # formhp-coldstart-1029 stage 2b: the host <-> 3080 direct units as MOVES -- the swap engine builds the copies (per-field runs merged across
    # consecutive slots and adjacent fields, ONE copy-engine call per large run, the small words gs13 / gs2 / the exact sidecars in ONE small-op
    # launch with no read of the 3080's word, ONE fence, the device time of the job). 0 = the op path (Python builds one op per field run, the
    # sidecars copy-merge-copy over a temp) as before.
    FLLIPER_FORMHP_SWAP_MOVES = EnvBool(True)
    # runs of >= CE_MIN_BYTES go to the copy engine, smaller ones to the small-op launch (D2D bench: a copy-engine call costs 4.7-10 us at 64 B)
    FLLIPER_FORMHP_SWAP_CE_MIN_BYTES = EnvInt(16384)
    # auto = the boot probe's measured choice (FORMHP-SWAP-D2D-PROBE: one expert by CE vs COPY_SM, 64 small runs by CE vs one small-op launch);
    # ce / sm force a route (A/B)
    FLLIPER_FORMHP_SWAP_LARGE_ROUTE = EnvStr("auto")
    FLLIPER_FORMHP_SWAP_SMALL_ROUTE = EnvStr("auto")
    # the jobs of one link direction (5090 TX = DOWN, 5090 RX = UP) run one after the other ON THE GPU (engine link order): two seats never split
    # the 5090's one x16 link, each job runs at the link's rate. 0 = parallel lanes share the link as before.
    FLLIPER_FORMHP_SWAP_LINK_SERIAL = EnvBool(True)
    # the named warning FORMHP-SWAP-D2D-SLOW: a direct job of >= WARN_MIN_BYTES whose device rate is below MIN_GBPS (a slower D2D
    # path is implemented wrong; 70 % of the 28.8 GB/s posted-write payload rate of Gen4 x16)
    FLLIPER_FORMHP_SWAP_D2D_MIN_GBPS = EnvFloat(20.0)
    # formhp-coldstart-1029 stage 2c: the card leg of a CPU <-> 3080 move (flip job, direct lanes) goes straight over BAR1 -- CPU -> 3080:
    # the 5090 converts and writes the 3080's spare slot (was: D2H of the converted run into the host mailbox + the 3080's H2D + LAND copy);
    # 3080 -> CPU: the 5090 reads the 3080's slot and converts into the spare CPU row (was: the 3080's D2H into the mailbox, the 5090's
    # H2D of it, the conversion's D2H). 0 = through the host mailbox as before.
    FLLIPER_FORMHP_SWAP_PEER_CPU_DIRECT = EnvBool(True)
    # stage 2c: CPU -> 5090 of a flip job -- the converted run lands in the spare 5090 slots as ONE local moves job (formb194 down_cpu_to_host
    # 0.35 GB/s: with little VRAM above the floor it went D2H into pinned host rows and H2D back). 0 = the staging rows as before.
    FLLIPER_FORMHP_SWAP_LOCAL_LAND = EnvBool(True)
    # formhp-coldstart-1029 stage 2d (down_cpu_convert 2.6 ms per unit = 3.48 GB/s, formb194): a flip job's CPU-sourced items to every 3080
    # and to the 5090 in conversion BUNDLES (one conversion instead of one per seat + one for the 5090); 0 = per destination as before
    FLLIPER_FORMHP_SWAP_CPU_BUNDLE = EnvBool(True)
    # stage 2d: the conversion's small words (exact fp32 + processed bf16 global scales) ride in the arena -> card engine job from a
    # page-locked ring block of the thread (no torch pin_memory + H2D op per conversion); 0 = the torch H2D as before
    FLLIPER_FORMHP_SWAP_CONVERT_SMALL_IN_JOB = EnvBool(True)
    # stage 2d (down_host_to_cpu 8.9 ms per unit = 1.88 GB/s, formb194): a flip job's 5090 -> CPU landing leaves its host wait to the lane's
    # end (the scales are read at the flip); 0 = one stream sync per unit as before
    FLLIPER_FORMHP_SWAP_H2C_NOWAIT = EnvBool(True)
    # stage 2d (prefill cold load): a peer's cold share -> card copy of a window as ONE swap-engine job of raw addresses instead of a torch
    # _foreach_copy_ of 2n views on the prefill thread (formb194 peer cold_begin 17-126 ms per round of host-thread issue); 0 = the foreach
    FLLIPER_FORMHP_PEER_COLD_ENGINE = EnvBool(True)
    FLLIPER_FORMHP_SWAP_D2D_WARN_MIN_BYTES = EnvInt(2 << 20)
    FLLIPER_FORMHP_PLACE_COST = EnvStr("")
    FLLIPER_FORMHP_PLACE_COST_MAX_PAIRS = EnvInt(2)
    FLLIPER_FORMHP_PLACE_COST_MIN_GAIN = EnvFloat(0.01)
    # formhp-coldstart-1029 stage 1b: while the planner's own cold share (decayed heat on the CPU tier) is >= COLD_BARE_HI (steady state 0.004-0.006, the
    # first Latte jobs of formb184/190b 0.08-0.23) the pair test is Basalt's bare rule (no z-sigma noise margin; Basalt generate.cpp:5895 has none). 0 = always the margin.
    # vorerst AUS bis der Peer-Weg auf D2D-Physik ist (A/B formb192 vs 192e: an = bs6 37,4 / aus = 32,4 ms,
    # peer_rtt 15-18 ms statt <= 8). WIEDER EINSCHALTEN, sobald peer_rtt <= 8 ms und peer_wait bs6 <= 3 ms am Metall belegt sind
    # (it is to be switched on again then).
    FLLIPER_FORMHP_SWAP_COLD_BARE = EnvBool(False)
    FLLIPER_FORMHP_SWAP_COLD_BARE_HI = EnvFloat(0.05)
    # formhp-ladderhold-1028 (formhp_swap_cascade._ladder_hold_on): both experts of a committed KV-AHEAD ladder pair stay pinned
    # for the LFU and further ladder pairs while a target stands (at most LADDER_HOLD_S) -- formb171 ~510
    # jobs / 30 s, 49 % reversals, inversions_sig frozen at 12722: the LFU undid every ladder job. 0 = the old pin (victims only).
    FLLIPER_FORMHP_SWAP_LADDER_HOLD = EnvBool(True)
    FLLIPER_FORMHP_SWAP_LADDER_HOLD_S = EnvFloat(30.0)
    # formhp-lfunoise-1028 (formhp_swap_cascade.lfu_noise_heat): the decayed-LFU pair test asks candidate - z sigma >= victim +
    # z sigma (+ the gaps as before), sigma = sqrt(H / (1 + d)) of the decayed Poisson count -- formb171 bs6: 10.6 % reversals,
    # gap_peer_cpu 0.43 / gap_host_peer 17 lookups against sigma ~15. 0 = the old pair test.
    FLLIPER_FORMHP_SWAP_LFU_NOISE_Z = EnvFloat(2.0)
    # formhp-cpuswap-1026: MiB of the swap's ONE pinned staging ring (0 = the plan ledger's swap_pin_ring_gib); every
    # host-side swap staging copy comes out of it, beyond it pageable -- torch's pinned host cache no longer grows
    FLLIPER_FORMHP_SWAP_PIN_RING_MIB = EnvInt(0)
    # formhp-swapbw-1026 FORMHP-CPU-PLACE (formhp_cpu_store): the packed CPU tier store (ggml experts per layer, keyed by the
    # checkpoint identity; only the difference is packed and written) -- "" / "off" = no store (the experts are packed
    # from the checkpoint every boot, still in parallel straight into the arenas); the build starts in the background
    # right after the boot plan (FLLIPER_FORMHP_CPU_PREFETCH) and overlaps the GPU weight load
    # The directory must EXIST (a bind of a host directory on the XFS, e.g. /var/lib/flliper/cpu-store): it is never
    # created (an unbound path would land in the container's file system) and it is deliberately NOT under the HiCache L3
    # tree (L3-ROOT-CAP counts every byte under /var/lib/flliper/l3 against the 150 GB in total).
    FLLIPER_FORMHP_CPU_STORE_DIR = EnvStr("/var/lib/htsglang/formhp-cpu-store")
    # named start value: no store write when the file system would keep less than this share free
    FLLIPER_FORMHP_CPU_STORE_MIN_FREE_FRAC = EnvFloat(0.05)
    FLLIPER_FORMHP_CPU_STORE_THREADS = EnvInt(0)  # 0 = min(16, allowed cpus)
    FLLIPER_FORMHP_CPU_PREFETCH = EnvBool(True)
    # live heat dump (the SAME counts that drive the cascade) in the FLLIPER_FORMHP_HEAT_PRIOR schema, every N s and at
    # exit; "" = $FLLIPER_PDFLIP_EVIDENCE_DIR (else /var/lib/htsglang/evidence, else tmp)/formhp-heat-live.json
    FLLIPER_FORMHP_HEAT_DUMP = EnvStr("")
    FLLIPER_FORMHP_HEAT_DUMP_EVERY_S = EnvFloat(60.0)
    # Form B host-only heads (formhp-u-1025, formhp_heads.py): under --formhp the target embed_tokens / lm_head are built FULL-VOCAB
    # on the host (tp_size 1, no mask, no collective) and no peer builds them, whether or not a Form A role plan is installed
    # (the peer-detached TP=1 host world has none); the DFlash2 solo draft then samples / selects candidates against that local
    # head with no vocab collective. Default ON; read only when FLLIPER_FORMHP is set.
    FLLIPER_FORMHP_HOST_ONLY_HEADS = EnvBool(True)
    # Form B host KV / mamba pool sizing (formhp-hostplan-1026, formhp_plan.HOST_POST_POOL_ITEMS): MiB the host card still
    # spends AFTER the pools exist (attention backends + workspaces, the draft verify graph, post-capture runtime) and the
    # pool budget therefore leaves free. -1 = the measured items (842 MiB, formb11); >= 0 overrides. A plan input, not a gate.
    FLLIPER_FORMHP_POST_POOL_RESERVE_MIB = EnvInt(-1)
    # Form B allocator-cache post (formhp-planer-1026, formhp_plan.allocator_cache_post_mib): comma-separated boot D logs whose
    # host-rank PDFLIP-VRAM-PEAK lines (reserved_mib - allocated_mib) give the measured cache; "" = the plan's table of
    # measured boots (formhp_plan.ALLOC_CACHE_MEASUREMENTS). A plan input, never a runtime gate.
    FLLIPER_FORMHP_ALLOC_CACHE_LOGS = EnvStr("")
    # formhp-planer-rig-1026 FORMHP-BOOT-MEASURE (formhp_boot_measure.py): the JSON store of THIS rig's host prefill transient +
    # allocator cache per (model fingerprint, host card NVML total, seats, chunk rows), written by the host's PEAK instrument and
    # read by the next plan; "" = $FLLIPER_PDFLIP_EVIDENCE_DIR/formhp-boot-measure.json (else the temp dir). A plan input.
    FLLIPER_FORMHP_BOOT_MEASURE_FILE = EnvStr("")
    # Form B door runtime + CPU tier (WP15c, layers/moe/formhp_door_runtime.py; read only when FLLIPER_FORMHP is set, via
    # DoorConfig.from_env / install_from_env). 0 / "" = the protocol constant of formhp_door.py or the auto choice.
    # "shared" (one door, one poller, one CpuTier spanning every CCD, rows byte-split inside each expert) | "per_pool"
    # (one door + poller + CpuTier per CCD; the producer masks ids by an owner table)
    FLLIPER_FORMHP_DOOR_TOPOLOGY = EnvStr("shared")
    # rows per door request (T of a window); 0 = derived from the launch (formhp-bs6-1026, formhp_rows.decode_rows:
    # --max-running-requests x verify width, 6 x 8 = 48 for DFlash2; clamped to [8, 256] = formhp_rows.DOOR_ADAPTER_MAX_ROWS, the one row cap); a value > 0 pins it
    FLLIPER_FORMHP_DOOR_MAX_ROWS = EnvInt(0)
    # poller wait deadline inside a round, ns; 0 = FORMHP_DOOR_DEADLINE_REQ_NS (1 s since formhp-o-1025; the 50 ms guess aborted soaks)
    FLLIPER_FORMHP_DOOR_DEADLINE_REQ_NS = EnvInt(0)
    # poller spin window after a request / idle back-off sleep, ns; 0 = FORMHP_DOOR_POLLER_SPIN_NS / _SLEEP_NS
    FLLIPER_FORMHP_DOOR_POLLER_SPIN_NS = EnvInt(0)
    FLLIPER_FORMHP_DOOR_POLLER_SLEEP_NS = EnvInt(0)
    # cpu list the poller thread is pinned to ("8,9" / "16-17"); "" = a cpu of the first pool's CCD that is no pool worker
    FLLIPER_FORMHP_DOOR_POLLER_CPUS = EnvStr("")
    # nice of the poller thread (positive = yields to the scheduler threads, WDSPIN-1023); 0 leaves it
    FLLIPER_FORMHP_DOOR_POLLER_NICE = EnvInt(5)
    # SCHED_FIFO priority of a PINNED poller thread (0 = off; falls back to the nice above when the container may not set it), so a CFS hog on its
    # core cannot starve it past the in-round deadline (formhp-o-1025)
    FLLIPER_FORMHP_DOOR_POLLER_RT_PRIO = EnvInt(1)
    # 1: a pinned poller never naps inside a round (it spins until the in-round deadline); 0: nap after FORMHP_DOOR_POLLER_SPIN_NS (the WP15 policy)
    FLLIPER_FORMHP_DOOR_INROUND_SPIN = EnvInt(1)
    # 1: the poller writes the response rows back out of its core's cache (clwb) before DONE; 0 (default): off. 25.10. door window
    # (80 KiB stub tier): flush ON is a net loss, 5090 28.4 vs 21.1 us, 3080 30.8 vs 27.7 us (formhp-s flipped the default to off)
    FLLIPER_FORMHP_DOOR_RESP_FLUSH = EnvInt(0)
    # ring of the last N per-request poller records (CLOCK_MONOTONIC ns), read through DoorRuntime.poller_trace; 0 = off
    # formhp-winfix-1102: default 4096 (160 KiB, three clock reads the loop takes anyway): FORMHP-GRAPHCLOCK door_prep_us / door_pub_us / door_turn_us split the CPU tier's window protocol
    FLLIPER_FORMHP_DOOR_POLLER_TRACE_CAP = EnvInt(4096)
    # cache dir of the compiled door poller library; "" = <tmp>/flliper_formhp_door_lib
    FLLIPER_FORMHP_DOOR_LIB_DIR = EnvStr("")
    # cache dir of the compiled AVX2 NVFP4 CPU-tier library (formhp_cpu_nvfp4_avx2.py); "" = <tmp>/flliper_formhp_cpu_lib
    FLLIPER_FORMHP_CPU_LIB_DIR = EnvStr("")
    # CpuTier: worker threads per CCD (0 = one per physical core), SMT siblings as workers, pools per CCD
    FLLIPER_FORMHP_CPU_THREADS_PER_CCD = EnvInt(0)
    FLLIPER_FORMHP_CPU_SMT = EnvBool(False)
    FLLIPER_FORMHP_CPU_POOLS_PER_CCD = EnvInt(1)
    # CPU tier dispatch/kernel knobs (formhp-r, A/B switches, all default ON/tuned):
    # worker spin window in microseconds before a pool thread sleeps on a condvar (0 = always sleep)
    FLLIPER_FORMHP_CPU_SPIN_US = EnvInt(2000)
    # 1 = one pool launch per call (gate/up, spin barrier, down inside the workers); 0 = two launches
    FLLIPER_FORMHP_CPU_FUSE = EnvInt(1)
    # formhp-cpuw4a16-1029 FORMHP-CPU-W4A16 (experts compute W4A16 everywhere, no int8 activations): the CPU
    # tier's kernel keeps the activations fp32 (bf16 x widened exactly, the SwiGLU intermediate never rounded) and dots the exact
    # decoded NVFP4 weights with fp32 FMAs -- door, standby, prefill CPU share, cold-wave fall-back AND the zero-copy assist on
    # the GPUs (same arithmetic, bit-equal). Boot self-test vs a float64 oracle (one FORMHP-CPU-W4A16 line). 0 = Notaus: the
    # Q8_0 kernel below (A/B only; the prefill CPU share / PFHYB then stay off).
    FLLIPER_FORMHP_CPU_W4A16 = EnvBool(True)
    # formhp-zca16-1029 (both selectable): the CPU tier's arithmetic, w4a16 (default) | q8.
    # q8 only by this explicit choice (or the legacy FLLIPER_FORMHP_CPU_W4A16=0); a FAILED W4A16 self-test stops, never switches to q8.
    # Any other value is refused by name. The 3080s' zero-copy assist captures with the same word (formhp_zc.env_arith).
    FLLIPER_FORMHP_CPU_ARITH = EnvStr("w4a16")
    # formhp-expfmt-1030: the routed-expert format of the checkpoint (formhp_expert_format): auto (default, read from config.json /
    # hf_quant_config.json) | nvfp4 | int4g128 -- a forced value that contradicts the checkpoint is refused by name (a wrong slot
    # size would corrupt every arena). Every Form B stage (arenas, Marlin call, swap payload, CPU rows / kernel, zero-copy, cold
    # ring, CPU store, plan bytes) follows it.
    FLLIPER_FORMHP_EXPERT_FORMAT = EnvStr("auto")
    # formhp-expfmt-gguf-1030: the GGUF entry of the expert-format layer (expfmt/formats/gguf.py): 1 (default) | 0 = kill switch (a
    # GGUF checkpoint is then refused by name -- never booted as the format its sibling config.json names)
    FLLIPER_FORMHP_GGUF = EnvBool(True)
    # formhp-expfmt-gguf-1030: llama (default: llama.cpp's
    # number handling -- q8_1 / q8_K / q8_0 activations, mmvq / mmq / ggml vec_dot) | a16 (MEASUREMENT: exact fp32 weights x fp32
    # activations, eager-only on the cards)
    FLLIPER_FORMHP_GGUF_ARITH = EnvStr("llama")
    # gguf-cpu-1229 (kernel_impl/gguf_cpu.py, csrc/formhp_gguf_rows32.cpp): how many values share a factor in the processor's q8 activations of IQ1_S / IQ2_XXS experts: 32 (default: as the cards, an expert is the same wherever
    # it lies) | 256 (ggml's q8_K; twice as far from the exact product, 2 % from the cards)
    FLLIPER_FORMHP_GGUF_CPU_ROUND = EnvInt(32)
    # gguf-cpu16-1229 (kernel_impl/gguf_cpu.py prompt_arith, csrc/formhp_gguf_rows16.cpp): the activations of a prompt's IQ1_S / IQ2_XXS experts in host RAM: 16 (default: 15 bits and their sign, 2e-4 from the exact result; every card has
    # fp16 there) | 8 (as in an answer's rounds, 1e-2). Read when the pool registers the kernel
    FLLIPER_FORMHP_GGUF_CPU_PROMPT = EnvInt(16)
    # formhp-ggufops-1031 (kernel_impl/gguf_fuse.py): the ~50 small torch kernels around the GEMMs of one GGUF tier call (routing prep, alignment
    # sanitiser, lane wheres, SwiGLU, weighted sum over K + scale / add / cast) as four Triton launches, bit-identical (the card's load-time self-test
    # compares against the torch chain; a mismatch = the old chain for the process). 1 (default) | 0 = the old chain (A/B only)
    FLLIPER_FORMHP_GGUF_FUSE = EnvBool(True)
    # formhp-ggufdec-1031 (gguf_arena.decode_mmq_on; registered by formhp-review2-1031): a GGUF tier call WITH dead lanes takes the lane-skipping
    # IQ-MMQ JIT for an I-quant projection at every m (not the wheel mmvq, which computes every lane). 1 (default) | 0 = the old rule (A/B only)
    FLLIPER_FORMHP_GGUF_DECODE_MMQ = EnvBool(True)
    # formhp-awqpf-1031 (grouped_common.fastpack_on; registered by formhp-review2-1031): the loader's byte-wise pack / unpack for bit widths that
    # divide 8 (same bytes as the bit-plane reference). 1 (default) | 0 = the reference
    FLLIPER_FORMHP_LOADER_FASTPACK = EnvBool(True)
    # formhp-fmtinv-1031 (layers/quantization/fp8.py; registered by formhp-review2-1031): the FP8 expert module of a Form B tier module runs the Marlin
    # W8A16 form (the arena of every expert format is a Marlin form) on every card. 1 (default) | 0 = the stock resolution (auto / triton only)
    FLLIPER_FORMHP_FP8_TIER_MARLIN = EnvBool(True)
    # formhp-fp8t-1031 (marlin_utils_fp8.fp8_pertensor_exact_enabled; registered by formhp-review4-1031): under --formhp a per-tensor FP8 expert module run
    # as Marlin keeps the SEPARATE gate / up tensor scales of the checkpoint (broadcast to Marlin channel scales) instead of the stock
    # "max of the two, dequantise, scaled_fp8_quant" requantisation. 1 (default) | 0 = the stock max-requant (A/B only)
    FLLIPER_FORMHP_FP8_EXACT_SCALES = EnvBool(True)
    # formhp-ctmx-1031 (layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a16_mxfp4_moe.py, selected by compressed_tensors.py
    # get_moe_scheme): compressed-tensors MXFP4 experts (``mxfp4-pack-quantized``: fp4 e2m1, E8M0 scales, group 32; llm-compressor MXFP4A16 / MXFP4)
    # run as Marlin W4A16 with the checkpoint's codes and scales (W4A4 exports drop the fp4 activation quantisation = bf16 activations, more precision;
    # log FORMHP-CTMX-W4A4-AS-W4A16). No other runner of the tree computes this format. 1 (default) | 0 = the scheme is skipped, the old refusal returns
    FLLIPER_FORMHP_CT_MXFP4 = EnvBool(True)
    # formhp-ctnv-1031 (layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a16_nvfp4_moe.py + expfmt/loaders/ct_nvfp4.py, selected by
    # compressed_tensors.py get_moe_scheme): compressed-tensors NVFP4 experts (``nvfp4-pack-quantized``: fp4 e2m1, e4m3 scales g16, ``weight_global_scale`` in the
    # QUANTISE direction; llm-compressor NVFP4 / NVFP4A16, RedHatAI exports) run as Marlin W4A16 with the checkpoint's codes and scales and the global scale
    # inverted in fp32 (= the ModelOpt ``weight_scale_2`` convention, the same record and the same stages as the ModelOpt export). W4A4 exports drop the fp4
    # activation quantisation outside the stock Blackwell W4A4 scheme (log FORMHP-CTNV-W4A4-AS-W4A16). 1 (default) | 0 = the load adapter and the scheme are
    # skipped, the old behaviour returns (weight-only export: refused at detection; W4A4 export: the stock native scheme / its refusal)
    FLLIPER_FORMHP_CT_NVFP4 = EnvBool(True)
    # formhp-ggufpf-1031 (expfmt/formats/gguf.py prefill_tier_transient_bytes): the planner prices a GGUF tier call at the fused chain's peak
    # (201 200 B per token at H 2560 / I 640 / k 10, the old chain 343 040) only while the card's fused-chain self-test PASSED; no verdict / a
    # FAILED verdict / FLLIPER_FORMHP_GGUF_FUSE=0 price the old chain. 1 (default) | 0 = always the old chain's price
    FLLIPER_FORMHP_GGUF_FUSE_PRICE = EnvBool(True)
    # formhp-ggufpf-1031 (jit_kernel/gguf_llama_mmq.py): prefill-size GGUF tier calls (128..24576 tokens, eager) take llama.cpp's MoE MMQ (int8 MMA,
    # 128-column expert tiles, vendored 0ec4027a2a) instead of the dp4a 4-assignment kernels; checked once per card and type against the old kernel
    # on the real data (a mismatch = the old kernel for that card / type). 1 (default) | 0 = the old kernels at every size
    FLLIPER_FORMHP_GGUF_LLAMA_MMQ = EnvBool(True)
    # formhp-ggufpeer-1031 (jit_kernel/gguf_llama_mmq.py "live-lane MMVQ", gguf_arena.mv_race): decode / verify-window GGUF tier calls (<= 1024 lanes)
    # take the kernel the card's load-time race picks per (type, form, size) -- llama.cpp's mmvq loop over a compacted live-lane list, or llama.cpp's
    # MoE MMQ at tile width 8 -- if it equals the old kernel (rel_fro 2e-3 on finite-scale random blocks of the real format) and is faster (cold
    # weights, gate 0.95x); otherwise the old kernel serves. 1 (default) | 0 = the old kernels at decode sizes
    FLLIPER_FORMHP_GGUF_LIVE_MMVQ = EnvBool(True)
    # formhp-ggufpad-1031 (expfmt/kernel_impl/gguf_arena.guard_rows): GGUF slot stacks whose K is no whole number of the llama.cpp MMQ K step
    # (256 values -- the NF down projection, K = I = 640) carry zeroed guard rows behind every slot (tier arenas, cold ring, peer shares), so
    # their prefill GEMM takes llama.cpp's MoE MMQ too. 1 (default) | 0 = the old layout (such a field keeps the dp4a kernel)
    FLLIPER_FORMHP_GGUF_ROW_PAD = EnvBool(True)
    # formhp-ggufpf-1031 (formhp_swap_cascade.ExpertLayoutMover._fdev_slots_direct): card slots -> CPU rows of a format whose arena IS its CPU rows
    # (GGUF) as one gather per field + one pinned D2H per mover batch (KV-elastic grow / KV-AHEAD copy-down, cascade demotions). 1 (default) |
    # 0 = the per-expert copies + pageable .to("cpu") path
    FLLIPER_FORMHP_SWAP_FDEV_SLOTS_DIRECT = EnvBool(True)
    # formhp-rowscpu-1031 (formhp_swap_cascade.ExpertLayoutMover._fdev_rows_to_cpu / _fdev_slots_into_rows / _fdev_direct_groups /
    # _fdev_rows_to_marlin): the other swap-codec legs of the non-NVFP4 formats bundled as NVFP4's are -- mailbox run -> CPU rows as ONE H2D +
    # one gather per field + one pinned D2H per batch (was per-expert field copies + a pageable .to("cpu")), card slots -> spare CPU rows as
    # one foreach D2H straight into the arena rows, the slots of several layers as one landing per batch, grouped / int4 card -> CPU rows through
    # the same direct gather as GGUF, CPU rows -> card stacks without the pageable host stack. 1 (default) | 0 = the per-expert paths
    FLLIPER_FORMHP_SWAP_FDEV_ROWS_BUNDLE = EnvBool(True)
    # the Q8_0 kernel when FLLIPER_FORMHP_CPU_W4A16=0: 1 = fast path (pre-permuted activations, vector scale decode); 0 = Basalt
    # kernels as adopted (2 = W4A16, the same as FLLIPER_FORMHP_CPU_W4A16=1)
    FLLIPER_FORMHP_CPU_KERNEL = EnvInt(1)
    # software prefetch distance in bytes ahead of the weight stream (0 = off)
    FLLIPER_FORMHP_CPU_PREFETCH_BYTES = EnvInt(1024)
    # token-group size from which gate/up run as two single-row passes (register pressure at T>=3)
    FLLIPER_FORMHP_CPU_R1_MIN_NT = EnvInt(3)
    # 1 = place() maps the cold arena with 2 MiB pages (mmap + MADV_HUGEPAGE), 0 = ordinary torch allocation
    FLLIPER_FORMHP_CPU_HUGEPAGES = EnvInt(1)
    # formhp-cpucold2-1026: 1 = stealing run (chunk claims, the calling poller computes too, per-item phase order instead of a
    # barrier over all workers: a worker whose cpu is shared with another thread no longer stalls the request); 0 = the
    # fused static-slice run (A/B only). CHUNK_BYTES = weight bytes per claimed chunk (0 = 48 KiB).
    FLLIPER_FORMHP_CPU_STEAL = EnvInt(1)
    FLLIPER_FORMHP_CPU_STEAL_CHUNK_BYTES = EnvInt(0)
    # cpu-input-1228: an external kernel with row blocks (EXL3: DeepSeek-V4.1, the 422B) turns the activations into its own form at the head of
    # every call; 1 = a run is cut into large pieces first and small ones last, so with many experts the input is turned once a phase and not
    # once a row block; 0 = a row block a piece. GGUF experts, too: a lone one's first pieces are 64 rows (gate and up) and 160 (down), the last
    # ones 16, for there the others wait (kernel_impl/gguf_cpu.LAST_ROWS); 0 = CHUNK_BYTES a piece. Follows the switch file while the server runs.
    FLLIPER_FORMHP_CPU_BIG_PIECES = EnvBool(True)
    # .. and 1 = a run of few rows (a decode round) is cut along its experts' input, tqLLM's way: every thread takes a stretch of it, turns that
    # alone, reads the trellis in one piece and adds to sums of its own, which are added at the end; 0 = in blocks of 128 output rows.
    FLLIPER_FORMHP_CPU_ALONG_INPUT = EnvBool(True)
    # formhp-cpucost-1026: SCHED_FIFO priority a PINNED CPU-tier worker holds only while it claims and computes chunks of a
    # door run (back to SCHED_OTHER before it idles), so no SCHED_OTHER thread on its cpu can preempt it inside a chunk and
    # stall the whole request. Boot self-test logs FORMHP-CPU-RT; refused (no CAP_SYS_NICE) -> plain CFS. 0 = off (A/B).
    FLLIPER_FORMHP_CPU_RT_PRIO = EnvInt(1)
    # formhp-cpuwarm-1026: Basalt's CpuWarm -- after a door request of layer l the CPU tier's pool workers apply layer l+1's
    # int8 router to the request's rows and read the likeliest CPU-held experts of layer l+1 into each CCD's L3 while the GPU
    # computes (FORMHP-CPU-WARM lines). WARM_MAX = experts read per job, 0 = auto (half the L3 per CCD / expert size).
    FLLIPER_FORMHP_CPU_WARM = EnvBool(True)
    FLLIPER_FORMHP_CPU_WARM_MAX = EnvInt(0)
    # formhp-cputuer-1027: predictor threads of the warm-up (pinned on free SMT siblings of the worker cores, spread over the
    # CCDs): layer l+1's router runs on them WHILE layer l's request computes, so the reads start the moment the run ends.
    # 0 = none (the pool workers predict after the run, the 1026 order). Fewer free cpus -> fewer threads (named in the line).
    FLLIPER_FORMHP_CPU_WARM_PRED_THREADS = EnvInt(4)
    # formhp-cascadegrow-1027 (f): the warm-up runs only while it shortens the ROUND (A/B blocks of _CTL_BLOCK rounds on / off,
    # pairwise median round times, the winner holds _CTL_HOLD blocks; ON must save _CTL_MARGIN_PERMILLE of the round).
    # formb75 bs1: reads on -> host stretch +3 ms per round for 0.08-0.26 ms saved. 0 = always on (the 1027 behaviour).
    FLLIPER_FORMHP_CPU_WARM_CTL = EnvBool(True)
    FLLIPER_FORMHP_CPU_WARM_CTL_BLOCK = EnvInt(24)
    FLLIPER_FORMHP_CPU_WARM_CTL_HOLD = EnvInt(8)
    FLLIPER_FORMHP_CPU_WARM_CTL_MARGIN_PERMILLE = EnvInt(10)
    # formhp-e1-cpuwarm-1103 (Paket E1): the predictor's router in 4 bit (Basalt CpuWarm, verify.cpp:74-79; 8 = the int8 copy; a
    # 4-bit table that ranks below the self-test's floor installs the int8 one BY NAME); GAP_SEL: the experts a job reads follow
    # the measured gap / read time per expert within [1, WARM_MAX cap] (0 = always the cap); RECENT_GATE: the previous request's
    # experts are read only while requested at least as often per pick as the router's (0 = always read); ADAPT_JOBS = gap
    # samples per decision, ADAPT_MIN = picks of each kind a recent decision needs. All decided on the door poller.
    # ROUTER_BITS=4 means: 4 bit while its measured top-k agreement is within 0.02 of int8's on the real routers, else int8 by name
    # (review E1 (2)); ROUTER_FORCE=1 keeps the configured width regardless (an A/B boot of the 4-bit path only).
    FLLIPER_FORMHP_CPU_WARM_ROUTER_BITS = EnvInt(4)
    FLLIPER_FORMHP_CPU_WARM_ROUTER_FORCE = EnvBool(False)
    FLLIPER_FORMHP_CPU_WARM_GAP_SEL = EnvBool(True)
    FLLIPER_FORMHP_CPU_WARM_RECENT_GATE = EnvBool(True)
    FLLIPER_FORMHP_CPU_WARM_ADAPT_JOBS = EnvInt(512)
    FLLIPER_FORMHP_CPU_WARM_ADAPT_MIN = EnvInt(64)
    # formhp-cpucold2-1026: background threads of the host rank (swap staging) move OFF the CPU tier's worker/poller cpus
    # (FORMHP-BG-PIN line) and raise their nice value to BG_NICE (0 = keep). 0 = leave them unpinned (A/B only).
    FLLIPER_FORMHP_BG_PIN = EnvBool(True)
    FLLIPER_FORMHP_BG_NICE = EnvInt(5)
    # formhp-pinning-1027: the same placement for the NON-thread runners. PEER: the detach-path peer processes move ALL their
    # threads onto the cpus the host did not reserve (the host publishes its reservations on the detach board). PLE: the PLE
    # pread worker processes (qwen4_exp_ple_pread_worker) get the free cpus + nice in their config and are re-pinned when the
    # reservations change. Both need FLLIPER_FORMHP_BG_PIN too; 0 = unpinned (A/B only).
    FLLIPER_FORMHP_BG_PIN_PEER = EnvBool(True)
    FLLIPER_FORMHP_BG_PIN_PLE = EnvBool(True)
    # formhp-pfhost-1028: one FORMHP-BG-PIN thread=scheduler-main cpus=<affinity> psr=<cpu> line for the host rank's main
    # thread (TP0's forward, the prefill's long pole: formb135 3080s wait 78-84 %) at construction and every
    # FLLIPER_FORMHP_BG_PIN_WATCH_S seconds, plus a WARN line when it sits on a CPU-tier cpu or a BG-PIN cpu. Instrument
    # only (one /proc read a minute, never per round). 0 = off.
    # formhp-mainpin-1028: TP0's main thread (the prefill's long pole and the decode's host round) keeps off the CPU tier's
    # cpus, where the SCHED_FIFO pool workers spin (a SCHED_OTHER thread there waits up to 8 ms per 10 ms): its affinity is
    # the BG-PIN set (allowed minus the CPU tier), re-applied when the reservation changes; threads it starts inherit it
    FLLIPER_FORMHP_MAIN_PIN = EnvBool(True)
    # formhp-schedcore-1104 (H4): the host rank's scheduler-main (scheduler loop + verify prep /
    # launch, one thread) owns ONE WHOLE physical core -- both SMT siblings, topology from sysfs at run time -- claimed (flock per
    # core) before the CPU tier is built; the tier gives exactly that core, the door poller / predictors / background threads /
    # PLE workers / peers keep off it (it is reserved + published). One FORMHP-SCHED-CORE claim/on line (or fallback=<why>).
    # 0 = the old placement (scheduler-main on the FORMHP-BG-PIN set, no RT). _ID forces a core (lscpu CORE column, -1 = auto:
    # last CCD, the first one with FLLIPER_FORMHP_CPU_SEAT set, highest core id); _AVOID = cpulist a foreign load runs on (e.g. a
    # container's cpuset): preferred away from; _MIN_CORES = fewer usable cores -> fallback; _LOCK_DIR = the flock files.
    FLLIPER_FORMHP_SCHED_OWN_CORE = EnvBool(True)
    FLLIPER_FORMHP_SCHED_OWN_CORE_ID = EnvInt(-1)
    FLLIPER_FORMHP_SCHED_OWN_CORE_AVOID = EnvStr("")
    FLLIPER_FORMHP_SCHED_OWN_CORE_MIN_CORES = EnvInt(4)
    FLLIPER_FORMHP_SCHED_OWN_CORE_LOCK_DIR = EnvStr("/dev/shm")
    # every _SWEEP_MS the guard thread moves any thread / child process that inherited the core from scheduler-main off it (0 = off)
    FLLIPER_FORMHP_SCHED_OWN_CORE_SWEEP = EnvBool(True)
    FLLIPER_FORMHP_SCHED_OWN_CORE_SWEEP_MS = EnvInt(1000)
    # the 1-s sweep checks only NEW tids / child pids; every _FULL_S seconds it checks every thread again
    FLLIPER_FORMHP_SCHED_OWN_CORE_SWEEP_FULL_S = EnvInt(30)
    # FEATURE-EFFECT sched-own-core: > 0 replaces the before-H4 run-queue table (bs1 0.27 / bs2 0.41 / bs3 0.54 / bs6 0.67 ms)
    FLLIPER_FORMHP_SCHED_OWN_CORE_RQ_REF_MS = EnvFloat(0.0)
    # RT of scheduler-main on its own core: fifo | rr | off, priority, SCHED_RESET_ON_FORK always (nothing it starts inherits RT).
    # Duty guard: on-CPU share >= _DUTY_PCT over _WINDOW_MS (a spin or a long prefill) -> SCHED_OTHER until it falls below again,
    # at least _COOLDOWN_MS, sampled every _GUARD_MS; every sweep tick also checks the thread is still on its core (else
    # SCHED_OTHER, rt=lost-core). Needs FLLIPER_FORMHP_MAIN_PIN=1 (0 -> fallback=main-pin-off, no core claimed).
    FLLIPER_FORMHP_SCHED_RT = EnvStr("fifo")
    FLLIPER_FORMHP_SCHED_RT_PRIO = EnvInt(1)
    FLLIPER_FORMHP_SCHED_RT_GUARD = EnvBool(True)
    FLLIPER_FORMHP_SCHED_RT_GUARD_MS = EnvInt(50)
    FLLIPER_FORMHP_SCHED_RT_WINDOW_MS = EnvInt(500)
    FLLIPER_FORMHP_SCHED_RT_DUTY_PCT = EnvInt(90)
    FLLIPER_FORMHP_SCHED_RT_COOLDOWN_MS = EnvInt(2000)
    FLLIPER_FORMHP_BG_PIN_WATCH = EnvBool(True)
    FLLIPER_FORMHP_BG_PIN_WATCH_S = EnvInt(60)
    # formhp-cpucold-1026: 1 = the eager CPU engine serves a layer request with ONE C call (miss union, kernel, routing
    # combine in C++, GIL released); 0 = the Python loop over experts (A/B only)
    FLLIPER_FORMHP_CPU_ENGINE_DIRECT = EnvBool(True)
    # formhp-cpucold-1026: 1 = a decode window whose cold count exceeds the overflow threshold stays on the CPU door
    # (overlapped with the host tier and the peers) when the wave executor is the CPU engine itself; 0 = the old
    # synchronous CPU wave on the critical path (A/B only). A wave executor that is NOT the CPU (H2D) still takes overflow.
    FLLIPER_FORMHP_OVERFLOW_STAYS_ON_DOOR = EnvBool(True)
    # formhp-dense-1026 (lever A, layers/moe/formhp_window_prep.py): the captured window's casts + classify + tier_inputs + stats chain
    # (~33 tiny graph nodes per layer before the put kernel) as ONE kernel, bit-equal to the torch chain, validated by a boot self-test
    # (a mismatch falls back to the chain with a log line). ON by default; 0 = the torch chain (A/B only).
    FLLIPER_FORMHP_WINDOW_PREP = EnvBool(True)
    # formhp-dense-1026 (lever C, layers/attention/linear/verify_conv_seed.py): the 7 torch ops that seed the request-private conv window of a
    # GDN TARGET_VERIFY (per GDN layer) as one kernel, bit-equal, boot self-test + fallback like the window prep. ON by default.
    FLLIPER_GDN_VERIFY_CONV_SEED = EnvBool(True)
    # formhp-gdnfuse-1101 (layers/attention/linear/verify_conv_direct.py): the GDN target verify's conv reads the pool's conv window in place
    # (causal_conv1d_update write_state=False) -- no seeded private copy (the seed kernel, one graph node per GDN layer) and no shifted-window
    # write-back; outputs / intermediate windows bit-identical (live-device self-test before the first capture, else the seed path).
    # 1 (default) | 0 = the seeded request-private window of before. Tree drafts keep the seed path.
    FLLIPER_FORMHP_GDN_VERIFY_CONV_DIRECT = EnvBool(True)
    # formhp-gdnconvfold-1101 (layers/gdn_conv_fold.py): the GDN target verify's causal conv folded into the ReplaySSM verify kernel's prologue (the
    # kernel reads the pre-conv packed rows and the pool window, computes each channel's 4 taps itself, writes the intermediate windows of its own
    # channels) -- one graph node less per GDN layer; bit-identical to the pair (live-device self-test per geometry before the first capture, else
    # the pair). 1 (default) | 0 = conv node + verify node as before.
    FLLIPER_FORMHP_GDN_CONV_FOLD = EnvBool(True)
    # formhp-densegemv-1101 (layers/quantization/formhp_bf16_gemv.py): BF16 dense GEMVs of <= 64 rows run a deterministic split-K Triton GEMV where a per-shape
    # race on the live card (cold graph timing, accuracy vs the fp32 oracle at least cuBLAS's, gate 0.95x) beat cuBLAS; no winner = cuBLAS. 1 (default) | 0 = cuBLAS
    FLLIPER_FORMHP_BF16_GEMV = EnvBool(True)
    FLLIPER_FORMHP_BF16_GEMV_BUDGET_S = EnvFloat(150.0)
    # pd-v100 1223 (FORMHP-BF16-ROWS, jit_kernel/bf16_rows): the kernel that streams BF16 rows from memory into registers takes part in the same race, once per shape and number of rows; 0 = the race as before
    FLLIPER_FORMHP_BF16_ROWS = EnvBool(True)
    # qwen-v100-1223 (layers/attention/qsa/beside.py): that kernel also for a product with a branch beside it that the chain waits for (the attention's projections beside its cell selection); 0 = there the kernel
    # the older race picked: the new one's blocks hold the card until they are through, and the selection comes late
    FLLIPER_FORMHP_BF16_ROWS_BESIDE = EnvBool(False)
    # qwen-v100-1223 (formhp_pdconc.branch_first_on): in a recorded decode round the branches the chain waits for (Qwen's cell selection, Mistral Large 5's mixers beside the experts) have the greatest priority,
    # the chain one below; 0 = the chain the greatest, its branches the least, as before. Read when a graph is recorded
    FLLIPER_FORMHP_BRANCH_FIRST = EnvBool(True)
    # formhp-determ-1101 (b): one BF16-GEMV decision for ALL decode buckets <= 64 rows. Today the per-shape race records a
    # winner per bucket ((<=16, BM 16, timed at 8) / (<=64, BM 64, timed at 48)); a verify round whose row count crosses
    # the bucket border therefore changes BLOCK_M/candidate and with it the bits of the dense GEMVs -- one source of the
    # gate's "greedy not deterministic". Unified: every m <= 64 uses one bucket and the race picks the candidate with the
    # best AVERAGE of its times at rows 8 and rows 48 (the two representatives), accuracy gate per representative; no
    # other precision change. Expected cost: one of the two bs sizes runs the other's slightly-less-optimal tile (BM 16
    # vs 64 differ only by masked tile rows; weights streamed once either way). FORMHP-BF16-GEMV lines name the winner.
    FLLIPER_FORMHP_BF16_GEMV_UNIFY = EnvBool(True)
    # formhp-dense-1026 (step 4, formhp_denseclock.py): FORMHP-DENSECLOCK -- the GRAPHCLOCK `dense` term split into mixer / GDN-or-attention
    # block / mixer / router / shared expert / window preamble from CUDA event nodes captured into the verify graph, in a few sampled layers
    # (auto = the first 2 layers >= 2 of each block kind; all; a csv of layer ids; off). ON by default (auto).
    FLLIPER_FORMHP_DENSECLOCK = EnvStr("auto")
    # formhp-densefine-1026: FINE marks inside the FORMHP-DENSECLOCK segments (kernel boundaries; second line FORMHP-DENSECLOCK-FINE). ON by
    # default (~12 more event nodes per sampled layer, ~50 us per window); 0 = the coarse segments only.
    FLLIPER_FORMHP_DENSECLOCK_FINE = EnvBool(True)
    # formhp-hcread-1026 (layers/hc_read_fused.py, port of Basalt's hc_fused_read, MIT): each hyper-connection READ of the Form B host
    # (previous combine folded in + hc_norm + down + up + mix + inject dots; the FFN read also router + top-k + shared gate) as ONE
    # persistent kernel -- 2 launches per layer instead of ~10. Boot self-test against today's chain, fallback with a log line. ON.
    FLLIPER_FORMHP_HC_READ = EnvBool(True)
    # qwen-v100-1223 (FORMHP-HC-PROMPT, layers/hc_read_prompt.py): the hyper-connections of a PROMPT pass (more than 64 rows) through Basalt's kernels, MIT -- the finished half written, the streams
    # normed and the injection dots taken in one kernel, silu + up + gate + mean in another; no normed copy outlives the down product. Qwen 23.12.: they were 30 ms of card time per 1000 rows, the
    # largest part of the 5090's own work. The boot tests the way by the tolerance contract and times it against today's chain at four widths; auto = the faster one at a pass's width | 1 = always,
    # once it passed | 0 = today's chain. The switch file changes it while the server runs.
    FLLIPER_FORMHP_HC_PROMPT = EnvStr("auto")
    # qwen-uebertrag-1223 (FORMHP-HC-DOWN, jit_kernel/hc_prompt_down.py): the prompt's read of the hyper-connections and the mixer's down product as one kernel, no normed copy of the four streams.
    # Judged and timed at the boot beside the prompt kernels, taken at the widths where it is the fastest; 0 = never (at the boot: not looked at). Also in the switch file.
    FLLIPER_FORMHP_HC_DOWN = EnvBool(True)
    # qwen-uebertrag-1223 (FORMHP-DENSE-H, layers/dense_prompt.py): the wide BF16 products of a prompt pass (Qwen's mixer and attention projections) with FP16 sums folded into FP32 -- the same values to
    # within the result's own rounding, faster alone and, at the card's power limit of 400 W, slower in a row (23.12.2026). auto (default) = the weight shapes and widths a race without a pause gave to
    # them at the boot (none, as long as the limit stands), 1 = every shape that is exact, 0 = cuBLAS (FP32 sums), no race. Read at every product (switch file)
    FLLIPER_FORMHP_DENSE_H = EnvStr("auto")
    # qwen-1224: that race run at the boot, beside the other prompt kernels' tests. 0 = by the first wide pass of every shape, as before: 6 s inside the first prompt behind a start
    FLLIPER_FORMHP_DENSE_H_BOOT = EnvBool(True)
    # qwen-uebertrag-1223 (FORMHP-GDN-PROMPT, layers/gdn_prompt.py): the linear mixer of a prompt pass between its projections through Basalt's kernels -- auto (default) = where the boot's self-test
    # passed and its timing found them faster, 1 = at every width once the self-test passed, 0 = the conv, chunk rule and norm kernels of before. Read at every mixer (switch file)
    FLLIPER_FORMHP_GDN_PROMPT = EnvStr("auto")
    # qwen-1225 (FORMHP-PFGRAPH-GDN): a recorded prompt pass of the Form B host (formhp_pfgraph) takes those kernels as well, where a pass from Python of its width does; 0 = today's chain (set before the start: the
    # pass is recorded as it was before). Read at every mixer of a recorded pass (switch file)
    FLLIPER_FORMHP_PFGRAPH_GDN_PROMPT = EnvBool(True)
    # ... and 0 here runs every prompt pass from Python, the recorded ones stay as they are: a comparison in one start (formhp_pfgraph.replay_on, read at every pass; switch file)
    FLLIPER_FORMHP_PFGRAPH_REPLAY = EnvBool(True)
    # qwen-v100-1223 (FORMHP-ROPE-ROWS, layers/rotary_embedding/window_rows.py): a forward fetches the rows of the RoPE table its tokens need once, into the card's memory, and every layer reads them there.
    # The table is managed memory the driver may push to the host, and nothing brings it back: 12 attention layers x 26 heads read it over PCIe from then on (34 -> 80 us a layer at 8 rows, 42 -> 190 at
    # 64; 2.1 ms of a round of eight sessions, 23.12.). 1 | 0 = every head reads the table itself, as before. Read at the boot (captured graphs keep it).
    FLLIPER_FORMHP_ROPE_ROWS = EnvStr("1")
    # ... the same for a prompt's passes (1.1 GB read out of the table in a pass of 14336 rows, for 3.7 MB of values). 1 | 0, also in the switch file; the captured small passes keep it from the boot.
    FLLIPER_FORMHP_ROPE_ROWS_PROMPT = EnvStr("1")
    # ... and with its readers served that way the managed table goes to the host for good (it lay on the 5090 in no plan: 16 MiB of the target, 32 of the draft). 1 | 0 = where the driver puts it.
    FLLIPER_FORMHP_ROPE_HOST = EnvStr("1")
    # qwen-v100-1223 (FORMHP-HC-QUEUE, layers/hc_read_decode.py): the hyper-connection reads of a DECODE window (96 a round, 30 us each at 8 rows, 46 at 64) through one queued kernel that sends for
    # both weight matrices at once and waits for nothing it could have asked for earlier (after Basalt's hc_fused, MIT; BF16 mixers). The boot tests it eagerly and captured by the tolerance contract
    # and times it against the Triton read with cold weights at 8 / 16 / 32 / 64 rows; auto = the faster one | 1 = wherever it passed | 0 = the Triton read. Read at the boot (captured graphs keep it).
    FLLIPER_FORMHP_HC_QUEUE = EnvStr("auto")
    # ... and for one of the two places alone, "" = as the common word says (a common 0 is off for both): _ATTN the read in front of the GDN / attention block, _FFN the one in front of the experts
    FLLIPER_FORMHP_HC_QUEUE_ATTN = EnvStr("")
    FLLIPER_FORMHP_HC_QUEUE_FFN = EnvStr("")
    # qwen-uebertrag-1223 (FORMHP-PFEXPERTS, layers/moe/formhp_pfexperts.py): a tier's routed experts over a prompt's rows (256 and more) through a W4A16 kernel of their own on the 5090 and the
    # 3080s: only the pairs this card owns, sorted by expert, tiles that end with an expert's last group of 16 rows, FP16 sums folded into FP32 every 64 values. Each card's boot tests it against an
    # FP32 form beside Marlin and times both; auto = the faster one at a call's width | 1 = always once it passed | 0 = Marlin. The switch file changes it while the server runs.
    FLLIPER_FORMHP_PFEXPERTS = EnvStr("auto")
    # nemochonk-1224: rows of a call from which that kernel may compute it: 65 = a short pass, too, where it won the boot's race of such calls; 256 = wide passes only, as before. May change in the running server
    FLLIPER_FORMHP_PFEXPERTS_MIN_ROWS = EnvInt(65)
    # qwen-1223 (FORMHP-COLD-BESIDE, layers/moe/formhp_pfexperts.py + formhp_cold_stream.py): the experts a wide pass streams from host RAM are computed in the card's own tier call, as a second block of
    # weights, not in seven calls of their own a layer (start 12b: 62 - 130 ms of the 5090 and 53 - 75 of its host thread a pass). The host card's start tests it and races both forms without a pause;
    # auto = the winner | 1 = in one call once it passed | 0 = in calls of their own. The switch file changes it while the server runs.
    FLLIPER_FORMHP_COLD_BESIDE = EnvStr("auto")
    # qwen-1223 (FORMHP-COLDSTREAM, layers/moe/formhp_cold_stream._plan_first_on): the 4 KB table of a layer whose experts are copied ahead goes to the card in front of them, on the copy stream. 0 = behind
    # them, on the compute stream, which stood until they were there: 1.4 to 4.4 ms a layer, 60 to 175 ms a pass (start 14, FORMHP-PFLINE comp>ahead). The switch file changes it while the server runs.
    FLLIPER_FORMHP_COLD_PLAN_FIRST = EnvBool(True)
    # qwen-uebertrag-1223 (FORMHP-SEATPUT, layers/moe/formhp_seat_put.py): the 5090 finds the rows a compact seat takes for a whole range of a prompt's pass with one kernel and packs each sub-chunk
    # into the seat's slot with one more, instead of some twenty small ones a sub-chunk out of Python. The boot compares both with the reference byte by byte and times the host thread; 0 = as before
    # (also in the switch file).
    FLLIPER_FORMHP_SEATPUT = EnvBool(True)
    # FORMHP-SEATPUT-BLOCKS: how many blocks of the 5090 write such a sub-chunk across the bus. A block that writes there stands and keeps its place: one for eight rows was one on every SM,
    # and the card's own work beside a sending lost 0.66 ms a ms. auto = what the boot found to cost that work least | 0 = one for eight rows | a number (also in the switch file).
    FLLIPER_FORMHP_SEATPUT_BLOCKS = EnvStr("auto")
    # qwen-1226 (layers/moe/formhp_router_f32): 1 = the experts of a row are picked from the router's scores in float32, as they were summed; 0 (default) = from the scores rounded to BF16, like the published
    # model code. It changes which experts compute: to be measured and wanted before it is on. In the switch file; the recorded rounds follow, a recorded prompt pass runs from Python meanwhile
    FLLIPER_FORMHP_ROUTER_F32 = EnvBool(False)
    # FORMHP-FLAG-VIEW, layers/moe/formhp_exchange.py take_flag_view: a 3080's thread reads the words of its own window with the processor, through the card's BAR1. The copy off the card it
    # took before lines up behind the card's own answers (one copy engine): the 3080s stood 153 and 161 ms a wide pass with their next request already there. Proven in the window at the boot, else the
    # copies stay; 0 = the copies (also in the switch file).
    FLLIPER_FORMHP_FLAG_VIEW = EnvBool(True)
    # qwen-uebertrag-1223 (FORMHP-PFSEND-ASIDE, layers/moe/formhp_exchange._aside): a partner card's answers in a prompt's window are copied to the 5090 on a stream of their own while the card
    # computes the next sub-chunk; 0 = on its compute stream, as before (also in the switch file).
    FLLIPER_FORMHP_PFSEND_ASIDE = EnvBool(True)
    # v100-1224 (FORMHP-FLAG-WORD, layers/moe/formhp_transport.flag_word_on): "your rows are read", 4 bytes a sub-chunk, is written by a partner card's compute stream itself; as a copy it waited at the
    # card's copy engine behind the 10 MB of the answer before it, and the next sub-chunk with it (0.5 ms each). 0 = as a copy, as before (also in the switch file).
    FLLIPER_FORMHP_FLAG_WORD = EnvBool(True)
    # qwen-uebertrag-1223 (FORMHP-DRAFT-TAIL, speculative/formhp_draft_tail.py): under DFlash's window pool a prompt hands the draft the features of the rows within its last so many draft windows
    # only, instead of every row it has (which the pool drops again a piece later); 0 = every row, as before (also in the switch file).
    FLLIPER_FORMHP_DRAFT_TAIL = EnvInt(2)
    # v100-1224 (FORMHP-DRAFT-CELLS, formhp_draft_cells.py): the format of the DFlash draft's K/V cells on Form B's solo host. "" = int8 codes with an FP16
    # scale per 64 values, as the target's, where the draft's attention can read them | int8_g64 = the same, or no start | fp8_e4m3 = raw FP8 with scale 1 and FlashInfer, as until then.
    FLLIPER_FORMHP_DRAFT_CELLS = EnvStr("")
    # v100-1224 (FORMHP-DRAFT-VOCAB, speculative/formhp_draft_vocab.py): the DFlash draft picks its candidates with the rows of the target's head that our texts are made of (draft_vocab/, 105,600 of 248,320
    # of the Qwen's), not with all: 0.75 ms of a round are that read. A session whose last tokens lie outside gets the whole head in the same recording. The boot holds it against today's way and times both.
    # The Qwen starts with 0 (formhp_model_switches) until whole rounds on code, tool calls and German were measured in the server. In the switch file 0 / 1 turns a server that armed it. _FILE: an operator's own list.
    FLLIPER_FORMHP_DRAFT_VOCAB = EnvStr("1")
    FLLIPER_FORMHP_DRAFT_VOCAB_FILE = EnvStr("")
    # qwen-v100-1223 (FORMHP-QSA-PROMPT, layers/attention/qsa/prompt_rows.py): a prompt's rows attend to their int8 K/V cells through Basalt's prompt kernel, MIT -- every warp its own cells, the next
    # ones loading while it works, the codes straight into the tensor cores -- instead of the Triton rows kernel (193 ms of card time in every Qwen pass of 14336 rows, 23.12.). The boot tests it by
    # the tolerance contract and times both at some widths. 1 = always, once it passed (short passes, too: today's kernel rounds the cells to BF16) | auto = the faster one at a call's width |
    # 0 = today's kernel. Also in the switch file.
    FLLIPER_FORMHP_QSA_PROMPT = EnvStr("1")
    # formhp-routerfold-1101: the HC-READ router self-test also holds the folded router (GEMM + top-k + weights) against today's UNFUSED router
    # chain (moe.gate + moe.topk on the same mixed input): logits no worse vs the fp64 oracle, identical expert sets, weights no worse. 0 = off.
    FLLIPER_FORMHP_HC_ROUTER_CHAIN_CHECK = EnvBool(True)
    # formhp-fenster2-1027 (ROUTER-SPLIT): the fused FFN read's router GEMM in K splits so its items fill the card (32 blocks x 10 serial
    # K tiles -> 32 x 5 items of 2 tiles; the last arriver of a block folds in split order: deterministic). Checked by the FORMHP-HC-READ
    # self-test's fp64 logit contract; 0 = one item per expert block (A/B).
    FLLIPER_FORMHP_HC_READ_ROUTER_SPLIT = EnvBool(True)
    # formhp-fenster2-1027 (HC-READ-TUNE): after the FORMHP-HC-READ self-test the boot measures the read with 1..4 persistent CTAs per SM
    # on the card (CUDA events, the layer's own weights, bit-equal outputs required) and keeps the fastest; 0 = one CTA per SM (A/B).
    FLLIPER_FORMHP_HC_READ_TUNE = EnvBool(True)
    # formhp-hcgrid-1029: the HC read's CTAs-per-SM verdict is kept per read kind (attention / FFN); formb186: attention tune x2 228.7 us vs x1
    # 273.1 us was overwritten by the FFN tune's x1. 0 = the process-wide value of the last tune
    FLLIPER_FORMHP_HC_READ_GRID_PERKIND = EnvBool(True)
    # formhp-dense-1026 (lever B, layers/hc_mix_fp8_fused.py): the hyper-connection MIX over the FP8 mixers (11-15 graph nodes) as hc_norm + 2 kernels,
    # boot-validated against the fp32 oracle and the unfused path, fallback with a log line. ON by default. MAX_ROWS = rows up to which it
    # serves (default 64 = every captured decode window; 16 = keep the W8A8 mixers above 16 rows exactly as before: the fused kernels use the
    # W8A16 numerics at every row count, i.e. no per-token activation quantisation above 16 rows).
    FLLIPER_FORMHP_HC_FUSED_MIX = EnvBool(True)
    FLLIPER_FORMHP_HC_FUSED_MAX_ROWS = EnvInt(64)
    # formhp-hcbf16-1030 (layers/hc_read_fused.py WQ=False, hc_mix_fp8_fused.fused_hc_mix_bf16): the BF16 mixers of
    # FLLIPER_FORMHP_SHARED_HC_QUANT=bf16 take the fused HC read and the fused mix (same kernels, BF16 weight tiles, no scale) instead of
    # the unfused chains; boot self-tests as for FP8, one FORMHP-HC-BF16 line per path names what runs. ON by default; 0 = Notaus (unfused).
    FLLIPER_FORMHP_HC_FUSED_BF16 = EnvBool(True)
    # formhp-hcfuse-1031 (layers/hc_mix_fp8_fused.py ``hc_fused_on``, hc_read_fused.selftest): the self-tests of the BF16-mixer fused paths
    # (FORMHP-HC-READ, fused mix) accept a fused result that is as ACCURATE as today's unfused chain against the fp32 oracle (mean / max
    # absolute error, max ulp, tol_use <= 1; rows 1..64, three seeds) instead of >= 99 % bit-equal elements. Today's cuBLAS BF16 chain itself
    # is only ~79 % bit-equal to the oracle (formb227: "equal=0.785 tol_use=0.632"), so the old quota switched the fused HC read off in
    # every BF16 boot. 0 = the old strict criterion (the fused paths then stay off for BF16 mixers, as before).
    FLLIPER_FORMHP_HC_FUSED = EnvBool(True)
    # formhp-hcfuse-1031 (hc_mix_fp8_fused.fused_hc_mix_bf16): the fused BF16 mix's K2 (silu + up GEMM + sigmoid + gate + mean, one kernel) also
    # serves prefill-size row counts (> 64) with 32 x 32 tiles; the self-test covers rows 65 / 300 / 2048 against the fp32 oracle (as accurate as
    # the unfused chain). Needs FLLIPER_FORMHP_HC_FUSED. 0 = the unfused prefill mix (up GEMM, sigmoid, mul, mean as separate kernels).
    FLLIPER_FORMHP_HC_PREFILL_FUSED = EnvBool(True)
    # formhp-dense-1026 (lever D, layers/quantization/formhp_fp8_gemv.py): split-K FP8 GEMVs in ONE launch (last-arriving CTA folds the partials,
    # casts and stores; was zeros + kernel + cast), boot self-test (run-to-run bit equality + fp64 reference) with fallback. ON by default.
    FLLIPER_FORMHP_GEMV_SK = EnvBool(True)
    # formhp-dense-1026 (formb22 OOM, layers/hc_mix_transient.py): the hyper-connection mix of a PREFILL chunk runs in row blocks whose transient peak
    # stays under this many MiB (default 32; 0 = one block = the whole chunk). Bit-identical to the unblocked chain; the plan books the block's peak.
    FLLIPER_FORMHP_HC_MIX_BLOCK_MIB = EnvInt(32)
    # formhp-hcmix-1031 (review 3, M4): switches that were READ with os.environ at their site but never registered here (the registry is the
    # list the operator and the boot-env audit look at). Registration only: every reader keeps its own parse and default (the parsers differ in
    # the spellings they accept -- "off" -- so the reader, not this field, decides at run time).
    # expfmt/kernel_impl/gguf_arena.py: the MMQ families skip dead lanes (ids -1); default ON, 0 = Notaus (formhp-coldh2d-1031).
    FLLIPER_FORMHP_GGUF_LANE_SKIP = EnvBool(True)
    # expfmt/kernel_impl/marlin_grouped_batch.py: the grouped expert converters run batched; default ON, 0 = the per-expert reference converters.
    FLLIPER_FORMHP_GRPCONV_BATCH = EnvBool(True)
    # formhp-awqway-1031 (expfmt/kernel_impl/grouped_cpu.nvfp4way_on): the 4-bit integer group formats (AWQ / GPTQ int4: int-zp / int-sym,
    # groups channel / 32 / 64 / 128, no act_order) take the NVFP4 way -- q4w16 CPU rows (the NVFP4 block shape, the checkpoint's own
    # scales / zeros as header), the W4A16 CPU driver, the Triton layout kernels, the swap engine's native units, the cold ring's Triton
    # converter. 1 (default) | 0 = grouped-blk rows and the format's own converters (the way of before)
    FLLIPER_FORMHP_GROUPED_NVFP4WAY = EnvBool(True)
    # same file: MiB of transient one conversion chunk may hold (default 64).
    FLLIPER_FORMHP_GRPCONV_CHUNK_MB = EnvFloat(64.0)
    # same file (desk/formhp-wna8-1031): MiB of GPTQ-layout copy one repack launch transposes at a time (default 8; 0 = the whole wave, the
    # formhp-grpconv-1031 form) -- the Notaus of the sub-batching.
    FLLIPER_FORMHP_GRPCONV_REPACK_SUB_MB = EnvFloat(8.0)
    # same file (formhp-chunkfit-1031, registered by formhp-review6-1031): rows -> arena (rows_to_marlin) runs in chunks of at most
    # FLLIPER_FORMHP_GRPCONV_UP_CHUNK_MB transient (or 1/4 of the card's available memory) written into one preallocated block;
    # default ON, 0 = Notaus (the whole batch in one pass). The module reads the variables itself (os.environ).
    FLLIPER_FORMHP_GRPCONV_UP_CAP = EnvBool(True)
    FLLIPER_FORMHP_GRPCONV_UP_CHUNK_MB = EnvFloat(256.0)
    # formhp-plepeak-1028 (models/qwen4_exp.py ``Qwen4ExpPLELayer._forward_lowpeak``): the PLE layer frees every [rows, hc*hidden]
    # intermediate after its last use, hands the short conv's input over (released once the conv input is built), multiplies the
    # gate product, adds the conv output and zeroes the invalid rows IN PLACE on tensors the forward itself created -- the same
    # operations in the same order, bit-identical; peak 3 x [rows, 10240] bf16 instead of 9.5 (measured, CPU harness). ON by default; 0 = the previous
    # forward verbatim (A/B).
    FLLIPER_FORMHP_PLE_LOWPEAK = EnvBool(True)
    # formhp-dbuild-1028 (speculative/dflash_solo_pool.py): the window pool's per-round draft prep (d_build: window-tail clear,
    # sync-free row rebuild, padded translate) with fewer small torch calls -- cached index ramp, in-place masks on the call's
    # own tensors, index_select/index_copy_ on the row block instead of a 2-D advanced read + index_put. Bit-identical rows
    # and mapper state. ON by default; 0 = the previous bodies verbatim (A/B).
    FLLIPER_FORMHP_DBUILD_LEAN = EnvBool(True)
    # formhp-drafter-1029 (speculative/dflash_solo_pool.py solo_pool_draft_slots): the Form B DFlash window pool booked by its
    # real need, 1 + chunk + max_running x (W + block) rows -- ONE prefill forward writes at most --chunked-prefill-size rows in
    # all (PrefillAdder.rem_chunk_tokens), not that many per running request. Before: 1 + (chunk + W + block) x max_running =
    # 110641 rows x 10240 B = 1081 MiB (boot 190b); now 28721 rows = 280 MiB on the host card, the rest goes to expert slots.
    # Applies only while no HiCache draft load can write a prefix in one call (draft tier off, or no HiCache). The draft
    # pool only holds draft KV: output is unchanged, at worst a retained radix prefix loses its draft rows sooner (accept
    # only). ON by default; 0 = the previous formula verbatim (A/B, Notaus).
    FLLIPER_DFLASH_WINDOW_POOL_EXACT = EnvBool(True)
    # formhp-dense-1026 (the > 16-row strand, layers/quantization/formhp_fp8_autotune.py): the FP8 dense GEMMs at 17..64 rows (bs6 x verify 8 = 48) pick
    # their kernel per (N, K, row tile) from CUDA-graph timings on the live card during the eager warm-up (W8A8 backends and the W8A16 GEMV at BLOCK_M
    # 32/64); the default lane is replaced only at >= 5 % gain. ON by default. _GEMV=0 searches the W8A8 backends only (numerics unchanged: a GEMV winner
    # serves the rows with W8A16 numerics, i.e. without the per-token e4m3 activation quantisation). _BUDGET_S caps the total tuning time.
    FLLIPER_FORMHP_FP8_AUTOTUNE = EnvBool(True)
    FLLIPER_FORMHP_FP8_AUTOTUNE_GEMV = EnvBool(True)
    FLLIPER_FORMHP_FP8_AUTOTUNE_BUDGET_S = EnvInt(120)
    # formhp-fp8cold-1028: the tuner times every lane with the L2 flushed before each call (a read pass over FLUSH_MIB, its own time subtracted):
    # the decode graph reads each layer's weight cold, the warm timer ranked L2 hits (formb154: 20.3 us on a 23.4 us DRAM floor). False = warm.
    FLLIPER_FORMHP_FP8_AUTOTUNE_COLD = EnvBool(True)
    FLLIPER_FORMHP_FP8_AUTOTUNE_FLUSH_MIB = EnvInt(128)
    # formhp-prefill-1026 (layers/moe/formhp_cold_stream.py, Basalt's prefill layout on our kernels): a PREFILL window's cold
    # (CPU-tier) experts stream host->device out of the CPU tier's own arena (registered = pinned, DMA without a CPU copy) into a
    # ring of WAVE slots on the host card, are converted ggml -> Marlin there (nvfp4_expert_layout_kernels) and run through the
    # host tier's Marlin call, overlapped with the peers; the CPU door computes NOTHING in prefill. 0 = the old synchronous CPU
    # cold wave (A/B only). ALL_MIN = chunk size from which every cold expert of the layer streams in fixed order without
    # waiting for the routed set (Basalt stream_all_min 6144); PIN 1 = cudaHostRegister the cold arenas at construction.
    FLLIPER_FORMHP_COLD_STREAM = EnvBool(True)
    # ds41-1227 (layers/moe/formhp_tier_calls.py, every window of a wide prompt pass; also in the switch file): the rows the host card gives its expert kernel in one call, for its own experts and for the streamed
    # ones, where that kernel takes any number (EXL3). 0 = a call a sub-chunk (2 048 rows), as before
    FLLIPER_FORMHP_TIER_CALL_ROWS = EnvInt(8192)
    # formhp-coldplan-1102 (LEVER 3, review 49): the cold stream's cross-layer prefetch walk builds the host plan (position LUT +
    # scales) of every layer it queued during the running window's copies; the layer's call reads it when rows AND the scale
    # snapshot match (else it replans inline: plans_stale). Bit-identical either way. Default ON (rule 14.10.); 0 = inline plans.
    FLLIPER_FORMHP_COLD_PLAN_AHEAD = EnvBool(True)
    # nemochonk-422b-1225 (layers/moe/formhp_copy_gate.py, FORMHP-COPY-GATE): the experts a wide pass streams go to the card in pieces a copy of another stream gets in between -- a partner's answer, a
    # request's rows, the experts a layer turns out to need; until now each stood behind a whole wave (32 experts, 20 to 27 ms on the 422B). 1 = a partner card by "event", the 5090 shows once a process which way does it, "event" /
    # "word" = that way on every card, 0 = a wave in one go. MS = a piece's time on the link. The switch file changes both while the server runs.
    FLLIPER_FORMHP_COPY_GATE = EnvStr("1")
    # 422b-1227: the gate on a partner card whose requests do not come over its own link (a 3080), too: the header, the flag and the fence of its answers need the same copy engine
    # (formhp_peer_cold._in_pieces); 0 = there a wave in one go, as before (also in the switch file)
    FLLIPER_FORMHP_COPY_GATE_ANSWERS = EnvBool(True)
    FLLIPER_FORMHP_COPY_GATE_MS = EnvFloat(0.7)
    # formhp-copyahead-1103 (P3 step 1, layers/moe/formhp_copy_ahead.py): a ROUTED prefill window computes the ESTIMATE of layer + 1's
    # experts -- the router of L+1 on the MoE input of L, top-k of the logits (EM-PREFETCH's estimator) -- and window L+1 compares it with
    # its real top-k: one FORMHP-COPYAHEAD-EST line per window (hit rates, the selection Basalt's copy_ahead would copy: hits, wasted MiB,
    # saved / wasted H2D ms at the uplink rate). An instrument (nothing is copied). Default ON (rule 14.10.); 0 = off. MIN_HIT = the
    # FEATURE-EFFECT copy-ahead-estimate target (selection hit rate a later copy would need; break-even 0.5 on a saturated uplink).
    FLLIPER_FORMHP_COPY_AHEAD_EST = EnvBool(True)
    FLLIPER_FORMHP_COPY_AHEAD_MIN_HIT = EnvFloat(0.6)
    # formhp-copyahead2-1104 (P3 step 2): the estimate of layer + 1 is not only measured, it FED the copy stream -- the selection
    # FORMHP-COPYAHEAD-EST prices (heavy cold experts >= R*) is copied host -> card into a small per-layer pool (<= half a wave
    # of slots) when the window's own copies and collect are done, so the next window finds its heaviest cold experts already on
    # the card while the dense half and the peer collects still run (each routed window's exposed copy prefix is what keeps
    # h2d_gbps ~14 against the ~25 the shared uplink delivers). Gated per window by the measured selection hit against the
    # round's break-even (break_even_hit), so a bad estimate costs nothing. Bit-identical either way: the pool holds the same
    # bytes, only WHEN they crossed the link differs. Default ON (rule 14.10.); 0 = step 1 only (measure, never copy).
    FLLIPER_FORMHP_COPY_AHEAD = EnvBool(True)
    # formhp-copyahead-1103 (Paket 2c, review B2): the instrument measures every STRIDE-th layer pair only and widens the stride when its own
    # HOST DISPATCH cost per routed round exceeds BUDGET_US (event waits count separately, sync_us in the copy_ahead= line): it runs in the
    # scheduler's main thread.
    # P-f2 v2 (review 05.11.): 13/1000 self-collapsed on 230bu (13 -> 26 -> 47 within 84 s: the waits sat in py_us, "last round 3975/2068 us")
    # and left one layer pair of 48 -- the pool stayed empty, wait_copy unchanged. New: START 7, widening 7 -> 13, cap 13. Both are odd (coprime to
    # the 3 x GDN + 1 x attention PERIOD 4): stride 7 targets 1/8/15/22/29/36/43, stride 13 targets 1/14/27/40 -- every layer type, never fewer
    # than the four type-complete pairs the boot ran before (6/12 would sample only types {1,3} / {1}). Budget from the 230bu per-pair table
    # (0.77 ms dispatch without a fill, 1.27 with): 7 pairs x ~0.8 ms dispatch ~= 5.6 ms -> 6000 us.
    FLLIPER_FORMHP_COPY_AHEAD_STRIDE = EnvInt(7)
    FLLIPER_FORMHP_COPY_AHEAD_BUDGET_US = EnvFloat(6000.0)
    # §73 (formhp_copy_ahead.rows_per_slot): rows of the chunk per copy-ahead slot, ahead_n = min(64, T / this, wave / 2). 32 (default) = Basalt's ahead_slots,
    # unchanged; the small agent passes (T p50 212) select 6 experts a window at 32, up to wave / 2 = 16 at <= 13. A/B knob of prefill-fixkosten-230eb Hebel 1.
    FLLIPER_FORMHP_COPY_AHEAD_ROWS_PER_SLOT = EnvInt(32)
    # §76 (formhp_copy_ahead.AheadLearner, default ON): the copy-ahead's breadth is LEARNED from the boot's own rounds -- experts per window (rows_per_slot above is only the
    # seed), which layers are covered (stride / rotating offset) -- by the measured h2d_exposed_ms, the marginal hit rate of the next / last expert slab against the round's
    # break-even, the instrument's own dispatch cost against what it can win, and the card's free room. 0 = the fixed §73 rule.
    FLLIPER_FORMHP_COPY_AHEAD_LEARN = EnvBool(True)
    FLLIPER_FORMHP_COLD_STREAM_WAVE = EnvInt(32)
    FLLIPER_FORMHP_COLD_STREAM_ALL_MIN = EnvInt(6144)
    # formhp-prefill3-1026: the stream-all threshold is measured per boot (layers/moe/formhp_cold_stream.StreamAllPolicy): a prefill
    # window streams every live cold row (no device read, prefetched one layer ahead on all three cards) from the chunk size whose
    # routed fraction of the live cold rows reaches FRAC; ALL_MIN above is the cap and the start value. 0 = the fixed ALL_MIN.
    FLLIPER_FORMHP_COLD_STREAM_ALL_AUTO = EnvBool(True)
    FLLIPER_FORMHP_COLD_STREAM_ALL_FRAC = EnvFloat(0.5)
    # the start q of that fit until this boot measured a routed round (measured formb40/41: 0.000368-0.000443 -> threshold ~1792);
    # 0 = start at ALL_MIN (the formb40/41 behaviour: the first chunk ran routed, no prefetch)
    FLLIPER_FORMHP_COLD_STREAM_ALL_Q_SEED = EnvFloat(0.0004)
    # formhp-streamprice-1103 (Paket 2a, StreamAllPolicy): where the model above (FRAC) and the measured PASS PRICE disagree the price decides --
    # per log2 width bucket the mode with the lower measured ms/row (both modes measured in a prefix class), the model everywhere else. EXPLORE = at
    # most 2 passes per bucket without data of the other mode, only in [256, 1300) rows, at most 2 % of the prefill wall (the policy's EXPLORE_*
    # constants). Default ON (rule 14.10.); PRICED=0 = the model alone (the old rule); EXPLORE=0 = prices only from what runs anyway.
    FLLIPER_FORMHP_COLD_STREAM_ALL_PRICED = EnvBool(True)
    FLLIPER_FORMHP_COLD_STREAM_ALL_EXPLORE = EnvBool(True)
    # ds41-1227 (layers/moe/formhp_stream_learn.py, read at the start): what a prompt's windows took either way decides which way the next ones go -- a model whose pass costs its distinct experts learns it from
    # every window, no request is tried out on; the others keep the price of passes above. Both lie in formhp-stream-price.json for the next start of the same build. 0 = nothing read, kept or learned, as before
    FLLIPER_FORMHP_STREAM_LEARN = EnvBool(True)
    FLLIPER_FORMHP_COLD_STREAM_PIN = EnvBool(True)
    # formhp-pffp4-1026 (layers/moe/formhp_pffp4.py, Basalt's FP4 prefill expert kernels, MIT): on the host card (sm_120a, RTX 5090) a
    # prefill window's streamed cold experts are computed STRAIGHT FROM THE RING SLOT's NVFP4 bytes on the FP4 tensor cores (W4A4,
    # the 5090 prefills W4A4) -- no ggml -> Marlin conversion per wave. Boot self-test (FORMHP-PFFP4 selftest=PASSED|
    # FAILED) against fp64 on the same FP4 rounding and against convert + Marlin; FAILED / a refused call / a sampled A/B over
    # REL_RMS_MAX = named fall-back to convert + Marlin. AB = one wave per prefill round also through convert + Marlin (timed and
    # compared, FORMHP-PFFP4 round line). 0 = convert + Marlin (A/B only). Peers (sm_86) never take it.
    # The decision 29.10. (supersedes the 25.10. order): experts compute W4A16 everywhere, prefill included --
    # W4A4 here deviated rel_rms 0.075-0.09 per wave from convert + Marlin W4A16 (formb190b) and is an intelligence
    # regression. Default off; 1 only for an explicit A/B.
    # formhp-exprec-1029 (supersede): the 5090 prefills its experts in the
    # arithmetic FLLIPER_FORMHP_EXP_PREFILL_5090 names (default w4a4). This switch is now only the KERNEL choice of the cold ring under
    # w4a4: 1 = PFFP4 on the FP4 tensor cores (attached only while the 5090 prefill arithmetic is w4a4), 0 = convert + the exprec
    # int8 chain with the same activation rounding. Under w4a8 / w4a16 PFFP4 never attaches.
    # desk/formhp-prefill-w4a16-1030: FLLIPER_FORMHP_EXP_PREFILL_5090 defaults to w4a16, so this kernel switch is inert in serving;
    # the cold ring computes convert + the arena's tier call (Marlin W4A16). Measuring PFFP4 = EXP_PREFILL_5090=w4a4 explicitly.
    FLLIPER_FORMHP_PFFP4 = EnvBool(True)
    FLLIPER_FORMHP_PFFP4_AB = EnvBool(True)
    FLLIPER_FORMHP_PFFP4_REL_RMS_MAX = EnvFloat(0.3)
    FLLIPER_FORMHP_PFFP4_LIB_DIR = EnvStr("")
    # formhp-exprec-1029 (layers/moe/formhp_exprec.py): expert precision PER CARD and PER PHASE, values w4a4 | w4a8 | w4a16.
    #  (same for prefill); clarification: the ZC share a card computes follows that card's switch. The CPU stage
    # is not part of it (W4A16). The card is its compute capability (12.x = 5090, 8.6 = 3080), never an NVML index. Every path that
    # computes experts on a card follows: host tier (verify graph), peer graph, eager peer windows, host/peer prefill, cold-stream
    # apply, ZC. w4a4 / w4a8 run the exprec int8-TC chain straight from the Marlin arena (5090 prefill w4a4: PFFP4 FP4-TC); w4a16 =
    # Marlin. Defaults, decode W4A16 on both cards; prefill 5090 W4A4, 3080 W4A16 until the bench shows
    # a W4A8 gain; ZC follows card and phase.
    FLLIPER_FORMHP_EXP_DECODE_5090 = EnvStr("w4a16")
    # desk/formhp-prefill-w4a16-1030 -- the rule 29./30.10. (precision as in the original checkpoint): the routed experts compute
    # W4A16 in decode AND prefill on every card and every path; W4A4 / W4A8 are only MEASURED, never the serving default. Was "w4a4":
    # with the arena switch already w4a16 that default still put the PFFP4 cold ring (FLLIPER_FORMHP_PFFP4, NVFP4 activations) in
    # force in serving (formb208 "FORMHP-PFFP4 ... path=fused"). "w4a4" here is now the explicit measurement switch of that cold ring.
    FLLIPER_FORMHP_EXP_PREFILL_5090 = EnvStr("w4a16")
    FLLIPER_FORMHP_EXP_DECODE_3080 = EnvStr("w4a16")
    FLLIPER_FORMHP_EXP_PREFILL_3080 = EnvStr("w4a16")
    # Notaus: 0 = every card w4a16 on Marlin, PFFP4 off, ZC in the CPU tier's arithmetic (the line before formhp-exprec-1029)
    FLLIPER_FORMHP_EXPREC = EnvBool(True)
    # the kernel of w4a16: marlin (default) | exprec (the same chain with bf16 activations: separates chain/launch effects from int8)
    FLLIPER_FORMHP_EXP_W4A16_KERNEL = EnvStr("marlin")
    # 5090 prefill w4a4 of the RESIDENT experts on the FP4 tensor cores (PFFP4 engine over a ggml scratch converted per wave, booked
    # in the plan's exprec_host_gib); 0 = the int8-TC chain (same activation rounding). PF_WAVE = experts per scratch wave.
    # formhp-pffp4decode-1030: default OFF -- measured slower than the int8 chain at every prefill size (exprec bench 29.10.,
    # 160 resident experts: 1024 rows 2510 vs 1104 us, 4096 4838 vs 3474, 8192 9486 vs 6945; per-row slope 1.13 vs 0.85 us) and on
    # the metal (formb202pd host_tier 556 ms per 16k chunk, 5476 tok/s, vs formb199c chain 5780). The cold ring keeps PFFP4
    # (FLLIPER_FORMHP_PFFP4: there FP4 wins, cold_compute ~105 ms per 16k chunk).
    FLLIPER_FORMHP_EXPREC_PF_FP4 = EnvBool(False)
    # formhp-pffp4decode-1030: the arithmetic of the 5090's MARLIN-ARENA expert calls in prefill (resident host tier + cold-stream
    # apply) when it should differ from FLLIPER_FORMHP_EXP_PREFILL_5090, which keeps governing the PFFP4 cold ring. (1030 meaning of ""
    # was "follow it"; since formhp-prec12-1030 that is the explicit value "follow", see below.) "w4a16" = the formb187 form (resident Marlin W4A16, cold ring PFFP4
    # W4A4; prefill >= 8k 6437 tok/s) -- not reachable before: PREFILL_5090=w4a16 also turns the PFFP4 cold ring off.
    # formhp-prec12-1030: DEFAULT w4a16 (Marlin) --
    #  Unset or "" = w4a16;
    #  = FLLIPER_FORMHP_EXP_PREFILL_5090 (the pre-1030 meaning of ""). Measurement values (explicit only, never a default):
    # w4a4_cutlass (flashinfer cutlass_fused_moe NVFP4 on the FP4 tensor cores, per-wave Marlin->native scratch), w4a8_marlin
    # (vendored vLLM Marlin W4A8-int8, H88-A/B, over a per-wave NVFP4->int4-g32 requantised scratch), w4a4 / w4a8 (the old
    # exprec int8 chain). Unknown value = hard error.
    FLLIPER_FORMHP_EXP_PREFILL_5090_ARENA = EnvStr("w4a16")
    # formhp-prec12-1030: the same for the 3080's prefill arena calls; unset or "" = follow FLLIPER_FORMHP_EXP_PREFILL_3080 (default
    # w4a16). w4a8_marlin runs on sm_86 (the sm_80 SASS of the vendored source); w4a4_cutlass is refused (no FP4 tensor cores).
    FLLIPER_FORMHP_EXP_PREFILL_3080_ARENA = EnvStr("")
    # formhp-prec12-1030: experts per conversion wave of the two measurement kernels (scratch booked in exprec_*_gib)
    FLLIPER_FORMHP_EXP_MEASURE_WAVE = EnvInt(32)
    # formhp-prec12-1030: w4a4_cutlass's GEMM2 activation global scale is static in cutlass_fused_moe; it is calibrated once per arena
    # block from the exact SwiGLU output of a sample of real lookups, times this headroom (an over-estimate costs only the lowest
    # block scales' mantissa, an under-estimate saturates). GEMM1's scale is dynamic per call (amax of the input / 2688).
    FLLIPER_FORMHP_EXP_CUTLASS_IN2_HEADROOM = EnvFloat(4.0)
    FLLIPER_FORMHP_EXPREC_PF_WAVE = EnvInt(32)
    # a failed boot self-test: abort (default; the boot stops by name) | w4a16 (that card + phase runs Marlin, named by an ERROR line); where there is nothing to judge it is Marlin either way
    FLLIPER_FORMHP_EXPREC_ON_FAIL = EnvStr("abort")
    FLLIPER_FORMHP_EXPREC_LIB_DIR = EnvStr("")
    # formhp-prefill2-1026: in a stream-all chunk the ring persists for the round and the first two waves of layer L+1 are copied
    # while layer L finishes (the copy engine keeps working through the dense layers). 0 = per-call ring (A/B only).
    FLLIPER_FORMHP_COLD_STREAM_PREFETCH = EnvBool(True)
    # formhp-pfbw-1026 (Basalt prefill.cpp 83-88 kPrefillRing 256 / kPrefillRingDeep 384 from 16384 rows, MIT): the stream-all ring's
    # slots (experts) on the host card; the copy engine runs that far ahead ACROSS layers (fixed order: layer + 1, + 2, ...). Groups of
    # COLD_STREAM_WAVE slots. Booked in the chunk's plan need (formhp_chunk_fit: the room lends expert slots when it lacks).
    # 0 = the two-wave ring of formhp-prefill2 (A/B only).
    FLLIPER_FORMHP_COLD_STREAM_RING = EnvInt(256)
    FLLIPER_FORMHP_COLD_STREAM_RING_DEEP = EnvInt(384)
    # formhp-coldh2d-1031 (formb214 c95f46966, TP0: 66 prefill rounds with a PFHYB MISS RESCUE carried 199678 tokens in 105.6 s
    # = 1891 tok/s, h2d exposed 16.8 s, ~807 GB of prefetched copies thrown away; the 51 rounds without one 4534 tok/s, exposed
    # 1.1 s): a SECOND cold-stream call on a layer of the running ring round (the hybrid's miss rescue, its fall-back, a failed
    # peer's share) runs as a SIDE CALL: its own per-call buffers of at most COLD_SIDE_WAVE experts (double buffered) on its own
    # copy stream -- it never takes a ring group, never drops the cross-layer prefetch (was: every rescue dropped the whole
    # look-ahead, up to 8 waves of ~88 MB, and re-copied it) and never queues behind it. Same bytes, same kernels, same sums.
    # 0 = the old path (the second call goes through the ring: A/B only).
    FLLIPER_FORMHP_COLD_SIDE_CALL = EnvBool(True)
    FLLIPER_FORMHP_COLD_SIDE_WAVE = EnvInt(16)
    # formhp-coldh2d-1031 GROUPED LAYER (formb218 GGUF: cold_compute
    # 10395 ms for 6554 experts = 1.6 ms/expert, 251 tok/s, vs NVFP4 ~0.06): a format whose cold converter is the identity (ring
    # rows = arena rows, ``convert.grouped``: GGUF) computes a stream-all layer's cold experts in ONE call of its arena kernel over
    # the whole ring (one tensor, global slot ids). 0 = one call per wave (A/B only). Master switch: it gates every format, also the
    # NVFP4 gate below and the ring geometry.
    FLLIPER_FORMHP_COLD_GROUPED = EnvBool(True)
    # formhp-coldgroup-nvfp4-1104 (package G, + §5): the grouped layer call for NVFP4 too.
    # The wave path spends 0.12-0.20 ms of rank 0's HOST THREAD per cold expert (COLDISSUE wave_ms 831 ms at 8k, 1193 ms at 16k =
    # 36-38 % of the critical path): the grouped call gathers the layer's used ring slices + their scales, converts them ONCE and
    # runs ONE tier call per sub-chunk over all cold experts of the layer (same bytes, same kernels; sum order follows the call's
    # slot order -- rule 04.11: a computation order, not a precision change). Hypothesis -0.6 ... -1.0 s per 16k pass.
    # 0 = NVFP4 keeps the per-wave path (A/B only; GGUF is unaffected either way).
    FLLIPER_FORMHP_COLD_GROUPED_NVFP4 = EnvBool(True)
    # formhp-pfbw-1026: 1 = in a stream-all window the 3080s take no cold experts, the host card streams every live cold row
    # (Basalt's rule for a peer WITHOUT direct access, prefill.cpp:343). 0 = the three-card split of formhp-peercold.
    # formb49: the peers' partials cross the switch P2P over barlink BAR1 (switch_direct, 20.45 GB/s), not
    # the host uplink -- Basalt's host-only rule applies "WITHOUT DIRECT ACCESS" (prefill.cpp:343). The 3080s keep their share.
    FLLIPER_FORMHP_STREAM_ALL_HOST_ONLY = EnvBool(False)
    # formhp-pfbal-1026: a prefill window's cold experts are WATER-FILLED over the three cards by
    # measured per-card terms, re-solved per window with its own T: t = fixed + n x per_expert; fixed = residents (+ the host's
    # dense layers inside the window, + a 3080's measured round trip); per_expert = convert + copy stall + compute at T. One
    # FORMHP-PFBAL line per prefill round (rates, fixed terms, shares, predicted vs measured per card, the round trip, the P2P
    # evaluation of moving resident experts). 0 = the pfbw LPT split, no line.
    FLLIPER_FORMHP_PFBAL = EnvBool(True)
    # formhp-pfbal-1026: price the 3080s' measured round trip (window start -> partial usable on the host, minus their SM work) in
    # their fixed term. formb52: host_late=0 peer_late=48 in every round, collect 1690-2036 ms. 0 = residents only.
    FLLIPER_FORMHP_PFBAL_RT = EnvBool(True)
    # formhp-pfbal-1026: the copy in the per-expert cost: "stall" = the measured compute-stream stall on late copies (formb52:
    # wait_copy 4.5-14 ms a round on every card -- the copies are hidden), "serial" = the whole copy time per expert.
    FLLIPER_FORMHP_PFBAL_COPY = EnvStr("stall")
    # formhp-pfbal-1026: the share of the host's dense layers that runs INSIDE a window (0 = before it, today: the 3080s wait for
    # the host's dense anyway). The chunk wavefront sets it from its overlap instrument (HostPeerCold.bal.dense_overlap).
    FLLIPER_FORMHP_PFBAL_DENSE_OVERLAP = EnvFloat(0.0)
    # formhp-pfbal-1026: the P2P rate the FORMHP-PFBAL evaluation prices an expert blob at (measured barlink BAR1 switch-direct
    # wire, p2p_rebar_1023_0909.B_switch_direct.json: 20.45 GB/s). An instrument value, no gate.
    FLLIPER_FORMHP_PFBAL_P2P_GBPS = EnvFloat(20.45)
    # formhp-prefill4-1027 HOST-SIDE (the cards are idle in prefill): the host's own read of the 3080s'
    # partials, its thread's issue ms per streamed expert and that expert's ingress are priced in the HOST's terms; a window whose
    # partials were in before the host looked is a bound for rt, not a sample. formb83: spin ~0, pull 517/565 ms, rt 21 ms booked
    # on the 3080s -> 95.8 % of the cold experts on the 5090. 0 = the old model (FORMHP-PFBAL host_side=off).
    FLLIPER_FORMHP_PFBAL_HOSTSIDE = EnvBool(True)
    # formhp-prefill4-1027: the 5090 ingress rate a streamed expert blob costs the partials' read (bl/hw1027_cges3g: 25.7 GB/s)
    FLLIPER_FORMHP_PFBAL_INGRESS_GBPS = EnvFloat(25.7)
    # formhp-pfbal-1026 R1 (P2P over BAR1 in prefill): a 3080's prefill partial stays in its own BAR1 region
    # and the 5090 READS it across the switch (byte-checked at boot, group vote) -- not D2H + H2D over the one host uplink
    # behind the cold stream. FORMHP-TRANSPORT shows to_host=bar1 to_host_path=pull_bar1_read. 0 = host-staged (the fallback,
    # also taken by name when the read check fails).
    FLLIPER_FORMHP_TO_HOST_PULL = EnvBool(True)
    # formhp-push-1026 (H1): peer -> host by POSTED WRITES into a directed BAR1 region owned by the 5090
    # (3080 -> 5090 over dma-buf works: BYTE_BELEG_DMABUF bad_bytes=0, pdflip lane p1 16-19 GB/s); the region's bring-up byte
    # check decides, the R1 pull and host-staged stay the named fallbacks. FORMHP-TRANSPORT to_host_path=push_bar1_write.
    FLLIPER_FORMHP_TO_HOST_PUSH = EnvBool(True)
    # qwen-uebertrag-1223 q16: in a world with V100 members (they reach the host only through its staged window) the BAR1 partners write their answers straight
    # into the host card all the same (formhp_transport.SplitHostRoute), decided per partner by the region's byte check. 0 = one member sends everybody's answers the
    # other way, as before: the 3080s' prefill graphs and the card-side collect are off for the boot. FORMHP-TRANSPORT PARTNER rank=.. answers=..
    FLLIPER_FORMHP_TO_HOST_PUSH_MIXED = EnvBool(True)
    # v100-direkt-1228 (layers/moe/formhp_member_windows.py): what the experts compute with goes between the 5090 and a V100 card to card in both directions, as with a 3080: the V100's inbox is a window in its
    # own memory, pinned into its BAR1, its answers go into a region of the 5090. Every byte of both ways is proved at the start; a pair that fails keeps the RAM, loudly (FORMHP-TRANSPORT PARTNER,
    # FORMHP-V100-WINDOWS). 0 = through the host's RAM, as before.
    FLLIPER_FORMHP_V100_WINDOWS = EnvBool(True)
    # v100-direkt-1228 (formhp_construct._short_peers_of): a 3080's exchange window ends behind its request slots and the control inbox, not where the host's ends (with four partners 117 of 160 MiB of it were empty);
    # the plan gives the rest to its experts. Not where a prompt's relief lays its block there (the Qwen). 0 = as long as the host's.
    FLLIPER_FORMHP_SHORT_WINDOWS = EnvBool(True)
    # formhp-pfbal-1026 R2: the host puts a 3080's next request as soon as THAT 3080's partial of chunk - depth arrived (from its
    # collect spin), not after the host's own read + add of it (formb52: the 3080s waited 1711 ms a round for requests). 0 =
    # requests only after each collect.
    FLLIPER_FORMHP_EAGER_PUTS = EnvBool(True)
    # formhp-pfbal-1026 R3 (Basalt prefill.cpp :756-760 kPeerInFlight = 16, MIT): experts of cold-ring prefetch queued on the
    # host's copy engine while the 3080s' partials still have to come in (rounded up to whole waves); the host refills from its
    # collect spin and deep once the window's partials are in. 0 = no cap (the pfbw ring).
    FLLIPER_FORMHP_COLD_STREAM_INFLIGHT = EnvInt(16)
    # formhp-pfbal-1026 (the 3080s sit at ~50 % each): a pulled prefill chunk is collected in ARRIVAL order -- both
    # 3080s' arrival flags polled, each read + consumed flag on its own seat stream, so neither 3080 waits for the other's
    # pull; the adds stay in seat order (bit-identical sums). 0 = seat order on one inbox stream.
    FLLIPER_FORMHP_COLLECT_ARRIVAL = EnvBool(True)
    # formhp-pfcollect-1107 (230v7e: coll_spin 612 / 64 / 286 / 285 ms of a 15-16k pass = the SUM of the seats' spins, the 3080 peers ~900 ms in
    # send_credit): a PUT-mode prefill chunk is collected in READY order -- one C++ wait over all open seats' flags, the seat in first is read
    # first and its consumed flag (credit) written before the next seat is read. Same rows, same contributions, each seat exactly once; only
    # the order of the additions over seats changes. 0 = the serial seat-order loop (A/B).
    FLLIPER_FORMHP_COLLECT_READY = EnvBool(True)
    # formhp-pfcollect-1107: FORMHP-PFCOLLECT instrument (pfcollect=... in the host's FORMHP-PREFILLCLOCK) and FEATURE-EFFECT pf-collect-ready.
    FLLIPER_FORMHP_PFCOLLECT_CLOCK = EnvBool(True)
    FLLIPER_FORMHP_PFCOLLECT_EFFECT = EnvBool(True)
    # formhp-pfcollect-1027 FORMHP-PULL-AHEAD: a pulled prefill chunk's BAR1 read is queued as soon as its arrival flag is seen
    # -- at the window's start before the host queues its own MoE, before range A's hand-off, and while the host spins on an
    # earlier chunk -- so the read runs under the host's own work instead of serially inside the collect (formb94 round 3005:
    # seat0 pull 423.7 ms, seat1 474.4 ms of a 1792-ms round, the flags were in). 0 = a read is issued only in the collect.
    FLLIPER_FORMHP_PULL_AHEAD = EnvBool(True)
    # formhp-pfbal-1026: one prefill request-put stream per 3080 (a peer's request never queues behind the other's put).
    # 0 = the one shared put stream.
    FLLIPER_FORMHP_PER_PEER_PUT_STREAMS = EnvBool(True)
    # nemochonk-1222 (v100, profiles kalt0026/0131/0225 of the 5090): a put stream is a driver stream of its OWN (formhp_devorder.own_stream) --
    # torch's pool stream of one peer WAS the forward stream (its 918 MiB of request copies per 3 passes queued in the compute stream, no kernel
    # running for 34.2 ms). 0 = a torch pool stream as before. FORMHP-PUTSTREAM names both handles.
    FLLIPER_FORMHP_PUT_OWN_STREAM = EnvBool(True)
    # formhp-pendfree-1104 (formhp_pendfree.py): the prefill put payload is released in stream order by an event of its put streams instead of record_stream
    # (torch < 2.13 parks record_stream frees for the whole pass while the pass pool routes: 230bq pending 0.376 MiB/row); 0 = record_stream
    FLLIPER_FORMHP_PENDFREE = EnvBool(True)
    # formhp-prefill-1026: one FORMHP-PREFILLCLOCK line per prefill window (round): tokens, wall, tok/s and the time of every stage
    # (classify / put / host tier / peer collect / cold stream h2d+convert+compute / door), CUDA events read once at the window end.
    # 0 = off.
    FLLIPER_FORMHP_PREFILLCLOCK = EnvBool(True)
    # formhp-rmcp3-1104 (P-e, H2 v3): the cold stream's ggml -> Marlin converts are cached per (layer, CPU row, ROW GENERATION, scales)
    # and reused by the later waves / rounds of the SAME row content. The generation (formhp_row_gen) is an integer every CPU-row
    # write path stamps; there is no byte probe and no clock in the key. A row without a usable generation (a peer's view of the shared
    # file, a row mid-write) always takes the plain convert. The value is the CEILING of the pool in MiB; the real size is measured
    # per process against this card's free bytes (plus the pool's own bytes) minus the ledger's keep line, re-measured every second,
    # and what is held is booked in the VRAM ledger under its own name; at budget 0 the pool is freed and the hold reset to 0.
    # 0 = off (the plain per-wave convert).
    FLLIPER_FORMHP_COLD_MCP_MIB = EnvInt(256)
    # formhp-rmcp3-1104 (H2 v6): the convert cache's SHADOW LRU (the key-only hit-rate meter that arms / frees the pool) probes only the rows whose
    # (layer, row) hash falls in 1 of N classes while the cache is NOT armed (capacity scaled by 1/N, the rate read as hits / sampled rows: an
    # unbiased estimate; sampling WAVES would miss every reuse whose period is not a multiple of N). Armed: every row. 1 = every row.
    FLLIPER_FORMHP_COLD_MCP_SHADOW_EVERY = EnvInt(4)
    # formhp-pfovl-1026 (formhp_pf_overlap.py): a prefill chunk runs as TWO consecutive token ranges A | B of its request in a
    # wavefront over the layers -- the 5090 computes attention/dense of one range while the 3080s compute the other range's MoE
    # (each MoE window = ONE protocol window, A's sub-chunks put early; the peers are unchanged). Exact by construction: per layer
    # A's attention/GDN/PLE state is final before B reads it (the order of two chunked-prefill chunks). A chunk it cannot take runs
    # sequentially, named (FORMHP-PFOVERLAP FALLBACK reason=...). One FORMHP-PFOVERLAP line per prefill round. 0 = off.
    FLLIPER_FORMHP_PF_OVERLAP = EnvBool(True)
    # qwen-uebertrag-1223 q9 (FORMHP-PFRELIEF): the prefill relief of the slow-link seats works in the windows of a wavefront pass too
    # (layers/moe/formhp_pf_relief.overlap_on reads os.environ at every pass); 0 = only in a sequential pass, as before
    FLLIPER_FORMHP_PF_RELIEF_OVERLAP = EnvBool(True)
    # qwen-uebertrag-1223 q14: a relieved seat whose experts the partner cards compute ALL, in every layer of a prefill pass, takes no part in that pass
    # (layers/moe/formhp_pf_relief.sit_out_on reads os.environ at every pass); 0 = it is asked for its empty answers, as before
    FLLIPER_FORMHP_PF_RELIEF_SIT_OUT = EnvBool(True)
    # qwen-1223 (q19, formhp_pf_relief.sit_out_part_on, read at every pass): where not all relieved seats can sit a prefill pass out, the one behind the slowest link still does and the fastest computes its
    # own experts; 0 = then none sits out, as before (7 200 instead of 9 300 tok/s, 23.12.2026)
    FLLIPER_FORMHP_PF_RELIEF_SIT_OUT_PART = EnvBool(True)
    # qwen-1224: all of them sit it out only where that leaves the host card no cold expert a part of them would have spared it (0 = whenever all can). Read at every pass (switch file)
    FLLIPER_FORMHP_PF_RELIEF_SIT_OUT_COLD = EnvBool(True)
    # ... and how many cold experts a layer, on the average, the host card may keep for that (1 = none to speak of; formhp_pf_relief.sit_out_cold_n, read at every pass)
    FLLIPER_FORMHP_PF_RELIEF_SIT_OUT_COLD_N = EnvInt(8)
    # a partner card's block of two shares is laid as two halves where more of it then fits into the idle part of its exchange window (formhp_pf_relief.MarlinLander, read when the block is made)
    FLLIPER_FORMHP_PF_RELIEF_HALVES = EnvBool(True)
    # qwen-1225 (FORMHP-RELIEF-PRICE, layers/moe/formhp_relief_price): the rows from which on all of them sit a pass out; in a narrower one the seats with the faster links compute their own experts and the one
    # behind the slowest link alone sits out. 0 = no limit, all wherever they can, as before. Read at every pass (switch file)
    FLLIPER_FORMHP_PF_RELIEF_ALL_ROWS = EnvInt(12000)
    # ... and the rows from which on a pass is relieved at all; 0 = FLLIPER_FORMHP_PF_RELIEF_MIN_CHUNKS alone says it (that one stays the least there can be). Read at every pass (switch file)
    FLLIPER_FORMHP_PF_RELIEF_FROM_ROWS = EnvInt(0)
    # ... that is where the limits start, and they follow what the passes of this run take either way; 0 = they stay there. Read at every pass (switch file)
    FLLIPER_FORMHP_PF_RELIEF_PRICE = EnvBool(True)
    # ... and the lower one is held against what the card behind the slowest link is going to compute, the pass's rows times its part of the lookups; 0 = against the rows alone. Read at every pass (switch file)
    FLLIPER_FORMHP_PF_RELIEF_BY_SHARE = EnvBool(True)
    # FORMHP-PFRELIEF-COLD (formhp_pf_relief.cold_from): a narrower pass, or one its width says nobody is relieved in, hands its experts of host RAM to the partner cards all the same where that spares the host
    # card at least so many of them; 0 = never, the host card loads them, as before. Read at every pass (switch file)
    FLLIPER_FORMHP_PF_RELIEF_COLD_FROM = EnvInt(128)
    # ... and 0 here: such a pass copies ahead what the last relieved one had left the host card, as before (to compare). Read at every pass (switch file)
    FLLIPER_FORMHP_PF_RELIEF_AHEAD = EnvBool(True)
    # qwen-uebertrag-1223 q17: a prefill pass asks the host's ONE form ring for its CPU-stage experts' records too, so the partner cards can compute them
    # (layers/moe/formhp_pf_relief.want_cold_on reads os.environ at every pass); 0 = only the relieved seats' records are asked for, as before
    FLLIPER_FORMHP_PF_RELIEF_WANT_COLD = EnvBool(True)
    # ... and 0 here gives the CPU stage of a pass back to the host card (read at the boot and at every pass)
    FLLIPER_FORMHP_PF_RELIEF_CPU = EnvBool(True)
    # qwen-uebertrag-1223 q18: a partner card loads the next layer's relieved experts beside the ones it computes when both shares fit its block
    # (layers/moe/formhp_pf_relief.two_shares_on reads os.environ at every sub-chunk); 0 = behind the window's last sub-chunk, as before
    FLLIPER_FORMHP_PF_RELIEF_TWO = EnvBool(True)
    # qwen-1226: a prompt pass in which no partner card computes for another one (too narrow, FORMHP-RELIEF-PRICE) is announced as such before its first request; the 3080s then run it from their recordings, not by hand.
    # 0 = they are not told, as before. Read once per pass (switch file)
    FLLIPER_FORMHP_PF_RELIEF_TELL = EnvBool(True)
    # formhp-layerpf-1031: layer-by-layer prefill of long prompts (formhp_layerpf: planner of a virtual window of K ranges); 0 = today's chunk path
    FLLIPER_FORMHP_LAYER_PREFILL = EnvBool(True)
    # formhp-layerpf2-1031: the most ranges a virtual window is cut into (children built: 2-4, formhp_pf_overlap.AUTO_RANGES_MAX)
    FLLIPER_FORMHP_LAYER_PREFILL_MAX_K = EnvInt(4)
    # main-1224: once its model is fitted to this boot's rounds the virtual window (and the pipeline below) is taken for any gain it predicts (formhp_layerpf.gain_needed, 23.12.2026); 0 = from 10 % on
    # (the pipeline: 5 %), as before
    FLLIPER_FORMHP_LAYERPF_ANY_GAIN = EnvBool(True)
    # formhp-pf2-1107 PF2a (default ON): the prefill of a long prompt runs as a pipeline of micro-batches (the LAYERPF
    # wavefront, K <= FLLIPER_FORMHP_LAYER_PREFILL_MAX_K) inside a FIXED room instead of leasing ~12 GiB of host expert slots (the lease streams 12.8 GiB
    # by itself, refills 389 ms and leaves a ~2 min cold decode). The windows are >= stream_all_min rows (the wavefront needs it): STREAM-ALL passes, so
    # the CPU-tier experts still stream to the 5090 once per window -- priced and counted (FORMHP-PF2 plan, FEATURE-EFFECT pf2-prefill stream_gib_est).
    # The decision is asked BEFORE the lease, only with PF1 carrying the V100 flag; the cost model prices the lease from the lease planned. 0 = the lease.
    FLLIPER_FORMHP_PF2 = EnvBool(True)
    # formhp-pf2-1107: the fixed room (MiB) the pipeline may take from the host expert slots (the lease is capped to it)
    FLLIPER_FORMHP_PF2_GIVE_MIB = EnvInt(2048)
    # formhp-pf2-1107 PF2a: the most the fixed room may GROW to when the wavefront finds no window in FLLIPER_FORMHP_PF2_GIVE_MIB (plan acceptance: ROOM give <= 2.5 GiB):
    # the room is sized by the window's own price (LAYERPF short_mib), once, within this ceiling -- else the lease as before (named FALLBACK)
    FLLIPER_FORMHP_PF2_GIVE_MAX_MIB = EnvInt(2560)
    # formhp-pf2-1107 FEATURE-EFFECT pf2-prefill (formhp_pf2_effect): prefill tok/s per pass size against the Soll (> 5000 tok/s, >= 9000 at 16k).
    FLLIPER_FORMHP_PF2_EFFECT = EnvBool(True)
    # formhp-pf2-1107: the x4 V100 (slow link, "lazy seat" without prefill) takes prefill rows too -- compact (only the rows whose top-k hit its experts,
    # i.e. by its class cost: it holds the coldest experts) instead of the experts being mirrored / computed elsewhere. 0 = the card string as written.
    FLLIPER_FORMHP_PF2_X4_PREFILL = EnvBool(True)
    # formhp-layerpf-boot-1102 (formb230t, 2517 FORMHP-LAYERPF plans: 202 x children:no_children + 3 x no_measured_pass until the first wavefront round,
    # then 2122 x no_window_fits): the planner may start from a SEQUENTIAL pass's sample (price base: largest range = all rows, +25 % on its
    # transient part until a wavefront pass measured it) and builds the wavefront's child attention backends itself (their bytes leave that pass's
    # budget) -- a boot whose chunks stay below two 2048-row sub-chunks never ran a wavefront, so it never planned one. The plan line of a refusal
    # names need_mib (the smallest window's price) and short_mib (what a lend would have to find). Default ON; 0 = the planner waits for a measured
    # wavefront pass and for children built by a wavefront round, as before.
    FLLIPER_FORMHP_LAYERPF_BOOTSTRAP = EnvBool(True)
    # formhp-layerpf-seq-1102 v2 (230w OOM, first bootstrap window priced 443 MiB, measured 7165): a sample of ONE range (sample_ref k < 2,
    # not only None) is a bootstrap basis (transient x2, one window in flight). LEARN_BASIS: learn() compares the pass's tensor demand and the
    # price on one basis (credit cancelled), not the reserved peak incl. the whole start cache; 0 = the old pair. MARGIN_DECAY: the learned margin
    # steps down 256 MiB per 64 decisions without a trip and per window measured under its price; 0 = it never falls.
    FLLIPER_FORMHP_LAYERPF_LEARN_BASIS = EnvBool(True)
    FLLIPER_FORMHP_LAYERPF_MARGIN_DECAY = EnvBool(True)
    # formhp-paketr-1103 (package R, boot ..._1103_124411 OOM):
    # CHUNK_PROBE_CLEAN: CHUNK-FIT's measured sample is what the pass took -- max(tensor growth, reserved growth of the pass), never the whole
    # allocator cache it started with (peak_reserved - allocated_at_decision: 7391 MiB "at 4096 rows" for a pass whose reserved grew 3670 MiB);
    # 0 = the old basis. PFPOOL_CREDIT_USABLE: the kept pass pool's credit counts its wholly free segments and only those free blocks of a segment
    # with a live block that can take the pass's largest allocation (the pool's largest segment scaled to the width); 0 = every free byte.
    # VRAMLEDGER_CACHE_REST: the host ledger books the measured general allocator cache beyond the "allocator cache" post as an opportunistic
    # scope (an instrument: the remainder learns as before; CHUNK-FIT's physical room leaves it out, the chunk prices that cache itself); 0 = unbooked.
    FLLIPER_FORMHP_CHUNK_PROBE_CLEAN = EnvBool(True)
    # formhp-roomsmall-1104: small chunks (< 1024 rows) are priced from this boot's MEASURED small passes (upper hull of their card growth, after 8
    # passes, never beyond the widest measured one, never above the old price) instead of SMALL_SLACK x demand + SMALL_FIXED_MIB + ring; 0 = the old
    # price (230bh: p50 320-row chunks lent p50 1513 MiB of expert slots)
    FLLIPER_FORMHP_CHUNK_SMALL_MEASURED = EnvBool(True)
    # qwen-1223 (FORMHP-CHUNK-SHORT, formhp_chunk_fit.short_pass_bytes): a pass that runs in the decode window (64 rows at the most) is priced by the last ones of its kind -- it takes 10 MiB, not the 465
    # of the formula, for which 144 experts went to the CPU in front of a 46-token question -- and the hard line is mended behind it, not in front (formhp_vram_haus). 0 = as before
    FLLIPER_FORMHP_CHUNK_SHORT = EnvBool(True)
    # qwen-1224: what the 5090 keeps free when its spare VRAM goes to expert rows, so that a follow-up's pass finds its bytes (formhp_chunk_fit.small_pass_room_mib): "auto" = that pass's own price, 0 = nothing, a number = MiB
    FLLIPER_FORMHP_SMALL_PASS_ROOM = EnvStr("auto")
    # qwen-1224 (formhp_chunk_fit.soft_line_on; the ~1 GB is a target, never a gate at run time): a pass whose price is known may use the card down to its hard line (near-OOM + OOM step +
    # reserve): its width where that saves a pass, what is lent in front of it, a short request's place in it, the kept pool. 0 = the plan line stays free beside every pass; also in the switch file
    FLLIPER_FORMHP_SOFT_LINE = EnvBool(True)
    # nemochonk-1223 (FORMHP-OUTPUT-FIRST, scheduler_components/output_first.py): the tokens of a result go to the detokenizer before the result is booked in the prefix tree, a request's last ones before its
    # release. The 95B, 23.12.: 13 to 15 ms of the 154 ms to a follow-up question's first token stood behind the booking. 0 = book first, as before; also in the switch file
    FLLIPER_FORMHP_OUTPUT_FIRST = EnvBool(True)
    # FORMHP-FIRST-TOKEN-AT-ONCE (formhp_prefill_first.first_token_at_once): a pass that ended a prompt hands its first token over before the next iteration's planning; 0 = behind it, as before; also in the switch file
    FLLIPER_FORMHP_FIRST_TOKEN_AT_ONCE = EnvBool(True)
    # nemochonk-1223 (FORMHP-IDLE-CHECKS, Scheduler._idle_checks_due): the pools' ledger and the tree's sanity check of the idle step wait until the loop has had no work for this long (0 = at once, as before)
    # -- they stood right behind every answer, 25 ms in which the next question waited -- and run after LATEST_S at the latest in the next idle step, also where the questions follow each other without a pause
    FLLIPER_FORMHP_IDLE_CHECK_AFTER_MS = EnvInt(300)
    FLLIPER_FORMHP_IDLE_CHECK_LATEST_S = EnvInt(60)
    # qwen-1224 (FORMHP-TOOK-PRICE, formhp_chunk_fit.took_price_bytes): a prompt pass of 65 to 4 096 rows is priced by what such passes took in this run -- after three of them, at the most any of
    # them took and 64 MiB, never above the price of before unless one took more than that -- and held against the card's own reading, not the book's room. 0 = as before; read at every price, also in the switch file
    FLLIPER_FORMHP_TOOK_PRICE = EnvBool(True)
    # qwen-1229 (FORMHP-PRICE-LEAST, formhp_chunk_fit.least_price_bytes): no prompt pass is priced further under what such passes of the model took in the starts before than what stays free beside a pass for one that misses its
    # price: a server that begins with cheap passes had 3 008 rows at 1 169 MiB, and they took 1 454. 0 = a price may fall as low as the passes of this run say; read at every price, also in the switch file
    FLLIPER_FORMHP_PRICE_LEAST = EnvBool(True)
    # FORMHP-SHORT-REST (formhp_scheduler_hooks.short_rest_width): a pass that reads 128 rows at the most (512 where no prompt pass is recorded) goes without working out its width when such passes fit what the card has, and a wide pass is measured while
    # nobody waits. 0 = every pass is sized, and the one before it measured in front of it, as before; in the switch file
    FLLIPER_FORMHP_SHORT_REST = EnvBool(True)
    # FORMHP-SAME-AGAIN (formhp_scheduler_hooks.same_again_width): the passes of a long prompt between its first and its last take the width and the room that were worked out for one of them, as long as
    # nobody came or went, no room changed hands and every card has what it had. Every eighth is worked out anew. 0 = every pass is; also in the switch file.
    FLLIPER_FORMHP_SAME_AGAIN = EnvBool(True)
    # qwen-1224 (FORMHP-L3-OWN, mem_cache/l3_own_requests): the beginnings of the rids that are measurements of our own, with commas: what they compute stays off the disk store while
    # qwen-1224 (FORMHP-MATCH-AGAIN, formhp_scheduler_hooks.match_again): a request that waited behind another one's pass is matched against the tree again before its width and its loan are
    # decided -- a short question behind a prompt with the same beginning borrowed 3.8 GB for 7 728 rows and computed 240. 0 = the match of its arrival counts, as before; also in the switch file
    FLLIPER_FORMHP_MATCH_AGAIN = EnvBool(True)
    # qwen-1224 (FORMHP-TWIN-ROOM, formhp_scheduler_hooks.twins_behind): of two waiting prompts with the same beginning the second waits behind the first one's pass
    # (FLLIPER_PDFLIP_D_TWIN_PASS) -- the room, the width and the price of that pass are decided without it (6 080 MiB were lent for both, one computed). 0 = for both, as before; in the switch file
    FLLIPER_FORMHP_TWIN_ROOM = EnvBool(True)
    # qwen-1224 (pdflip/d_twin_pass): ZR-4's rule -- of two prompts with the same beginning in one admission pass the second waits a pass -- and what it needs beside an
    # overlapped loop: the first one's result is taken in before the next pass is planned. 0 = no such rule / planned beside it (and nothing matched), as before; both in the switch file
    FLLIPER_PDFLIP_D_TWIN_PASS = EnvBool(True)
    FLLIPER_PDFLIP_D_TWIN_RESULT_FIRST = EnvBool(True)
    # .. and a request that COMES while the pass on the card computes its beginning is planned when that pass is in the tree (R2z of the scheduler's rules); everybody else is planned beside it. In the switch file
    FLLIPER_PDFLIP_D_TWIN_RUNNING = EnvBool(True)
    # nemochonk-422b-1226 (entrypoints/openai/serving_chat._process_messages, every chat request): the tools stand in the prompt in the order of their names, whatever order the client sent. A client with
    # several MCP servers sends them in changing order, and behind the first tool that stands elsewhere no cache knows the conversation. 0 = in the client's order
    FLLIPER_TOOLS_SORTED = EnvBool(True)
    # nemochonk-422b-1226 (entrypoints/openai/tools_seen): a line CHAT-TOOLS whenever the tools or the system text differ from the request before: what is missing, new or changed, in salted check values, never
    # a name or a text. 0 = no lines
    FLLIPER_TOOLS_SEEN = EnvBool(True)
    # qwen-1224 (pdflip/turn_anchor.system_state_pos): a prompt that starts from nothing leaves ONE recurrent state inside its system message -- behind the tool list, else half-way
    # -- so the next conversation that parts from it inside that message goes on there instead of computing all of it again. 0 = no such state, as before; also in the switch file
    FLLIPER_FORMB_SYSTEM_STATE = EnvBool(True)
    # qwen-1224 (layers/moe/formhp_live_audit): the audit of the live experts against host storage takes one home at a time, the exchange stands while that one is read. 0 = the whole
    # audit in one go (0.5 to 1 s without an exchange), as before. Every live expert of the 5090 / of the other tiers comes once in so many minutes. Both in the switch file, with _S (30) and _N (2)
    FLLIPER_FORMHP_LIVE_AUDIT_SLICE = EnvBool(True)
    FLLIPER_FORMHP_LIVE_AUDIT_SWEEP_MIN = EnvStr("30,120")
    # FLLIPER_FORMHP_L3D_PERSIST is 1 (0 = nothing goes there, 2 = everything). Unset = the module's list (probe-, pdv100-, formhp-, boot-warmup-, flush-, HEALTH_CHECK); also in the switch file
    FLLIPER_FORMHP_L3_OWN_RIDS = EnvStr("")
    # qwen-1226 (FORMHP-L3-ROOM, mem_cache/l3_secured.note_taken): a page in host RAM whose file the disk store's cap took is written again once; taken again, it stays off the disk until a conversation
    # goes through it. 0 = written again every time, as before (a store smaller than the RAM tier then writes in circles); also in the switch file
    FLLIPER_FORMHP_L3_ROOM = EnvBool(True)
    # qwen-1226 (FORMHP-L3-PASS-FIRST, mem_cache/l3_pass_first): the write-behind and the background evictor of the disk store stand while a request waits for its first token (10 s at most, and not
    # when host RAM or the directory is full; with FORMHP-L2-ROOM as long as nothing without a copy has to leave the card). 0 = they come whenever they are through, as before; also in the switch file, read
    # before every piece of their work
    FLLIPER_FORMHP_L3_PASS_FIRST = EnvBool(True)
    # qwen-1226 (FORMHP-L2-ROOM, mem_cache/l2_room): who needs places in host RAM -- a chunk of a prompt, a turn's end, a node that leaves the card -- gets them from pages whose copy lies on the disk: the conversation that
    # has rested longest first, the running one last. The write-behind works beside a prompt only when something without a copy has to leave the card for it. 0 = a chunk takes free places only and a turn's end asks nodes
    # on the card alone, as before; also in the switch file, read whenever somebody needs places
    FLLIPER_FORMHP_L2_ROOM = EnvBool(True)
    # qwen-1226 (formhp_pin_lock): the page-locked shared host memory of a Form B server is locked for the kernel as well (mlock2, on fault: no page is made for it), so its memory compaction steps over these
    # pages instead of trying to move each of them (kcompactd at a full core for 35 s of every 67, a prompt's pass 31 % longer meanwhile). 0 = as before; also in the switch file, both ways
    FLLIPER_FORMHP_PIN_LOCK = EnvBool(True)
    FLLIPER_FORMHP_PFPOOL_CREDIT_USABLE = EnvBool(True)
    # formhp-coldfree-1108: the kept pass pool's EXPANDABLE segments count their free bytes as packed (they are not one allocation each; 230v7u: 14 of
    # 4210 MiB credited -> the room lent 4.4 GiB of expert slots more, onto the CPU); 0 = packed like a fixed segment
    FLLIPER_FORMHP_PFPOOL_PACK_EXPANDABLE = EnvBool(True)
    FLLIPER_FORMHP_VRAMLEDGER_CACHE_REST = EnvBool(True)
    # formhp-sidepool-1102 v3 (review 5): a LAYERPF window whose pass starts a FRESH pass pool is priced at least at the pool's fresh / WIDEN floor at its
    # width (the fresh-pool peak per row the boot measured; 230w 0.9169 MiB/row). 0 = the range price alone.
    FLLIPER_FORMHP_LAYERPF_FRESH_FLOOR = EnvBool(True)
    # formhp-pbmin-1104: a fresh width beyond the WIDEN ratchet is priced by the measured envelope (not the 2^60 sentinel); a LAYERPF window's
    # peak is measured gross (max(allocated, reserved) growth, the kept pool's credit added back to the price) and, until the first window is
    # measured, its transient is the measured tensor demand per row (>= the geometry's 0.15 MiB) instead of the doubled sequential pool price;
    # the window's fresh floor is taken at its largest range. 0 = the old rule each (bisect only).
    FLLIPER_FORMHP_PFPOOL_WIDEN_BEYOND = EnvBool(True)
    # formhp-roomalias-1111: the pool price of a pass is calibrated at the MEASURED peak of same-width passes (PFPOOL PASS grow / WIDEN-PEAK); the fresh-width floor and the WIDEN fallback stay for unmeasured widths. 0 = the old pricing.
    FLLIPER_FORMHP_POOL_CALIBRATE = EnvBool(True)
    FLLIPER_FORMHP_LAYERPF_GROSS_PEAK = EnvBool(True)
    FLLIPER_FORMHP_LAYERPF_RANGE_FLOOR = EnvBool(True)
    # formhp-pbmin-1104 review S1: the Paket-S hold on the seed until measured + a measured 0 cold per round counts (0 = wait for the measurement)
    FLLIPER_FORMHP_ROOM_HOLD_SEED = EnvBool(True)
    # formhp-pbmin-1104 v3 (230bn OOM): a LAYERPF window is never priced below the measured chunk peak per row x the rows its wavefront holds live
    FLLIPER_FORMHP_LAYERPF_MEASURED_FLOOR = EnvBool(True)
    # formhp-harmfloor-1104 (230bq chunk-width HARM 1.08 / 1.19): the outside of a prefill form not yet run is priced at least the boot's measured max
    # (not the nearest wider form's 0); the HARM check holds a fresh pass's net less its KV staging against the price its decision booked
    FLLIPER_FORMHP_PFPOOL_OUTSIDE_NEW_FORM_BOOT_MAX = EnvBool(True)
    FLLIPER_FORMHP_CHUNKWIDTH_HARM_BOOKED = EnvBool(True)
    # formhp-pbmin-1104 v4 (review V3-1): until a fresh-pool window of this boot is measured (learn without a trip, a reserved-growth reading), a window at
    # least as wide as the sample pass costs gross at least the sample's measured peak (the wavefront's "2 ranges live" is unmeasured in a fresh pool)
    FLLIPER_FORMHP_LAYERPF_SAMPLE_PEAK_FLOOR = EnvBool(True)
    # formhp-pbmin-1104 v4 (review SOLL): a fresh-pool LAYERPF window takes the WIDEN credit at the full measured return share only from 2 drops; before, min(share, 0.8)
    FLLIPER_FORMHP_PFPOOL_WIDEN_CREDIT_TWO_SAMPLES = EnvBool(True)
    # formhp-paket-b-1104 FORMHP-PF-LAYERMEM: the allocator's host counters at each MoE window entry of a prefill pass, one line per pass (no sync)
    FLLIPER_FORMHP_PF_LAYERMEM = EnvBool(True)
    # formhp-pfree-1104: every Nth prefill pass the LAYERMEM line adds pending (active - allocated), inactive_split and reserved per window entry
    FLLIPER_FORMHP_PF_LAYERMEM_STATS_EVERY = EnvFloat(4.0)
    # formhp-statsus-1104: a sampled pass reads memory_stats at this many window entries (first / middle / last; 0 = every entry)
    FLLIPER_FORMHP_PF_LAYERMEM_STATS_POINTS = EnvFloat(3.0)
    # formhp-statsus-v2-1104: every Nth sampled pass reads EVERY window entry (profile=full; the first sampled pass too); pending_kind only from those
    FLLIPER_FORMHP_PF_LAYERMEM_STATS_FULL_EVERY = EnvFloat(8.0)
    # formhp-pfree-1104: the room RAM copy advises the kernel of every store record of a job before its serial preadv (posix_fadvise WILLNEED)
    FLLIPER_FORMHP_ROOM_RAM_COPY_READAHEAD = EnvBool(True)
    # formhp-embedhost-1102 (formhp_embed_host.py): the Form B host's target embed_tokens table (BF16, 1.184 GiB) lives in pinned host RAM, gathered by
    # a UVA Triton kernel (graph capturable, bit-exact rows); the plan books it as 0 on the card and the expert arena takes the ~9.6 slots (every GiB
    # of 5090 expert space was worth 11-18 ms of the bs6 round in 230t). Quantised / sharded / non-16-bit tables stay resident. Default ON; 0 = resident.
    FLLIPER_FORMHP_EMBED_HOST = EnvBool(True)
    # formhp-embedoffcard-1104 (D1): the host's embed_tokens module is BUILT on meta when the plan took its table off the card -- the table is never
    # cut on the card (it left a 1214 MiB segment reserved in the 'weights' tag pool, 1202 MiB of it free, every boot since 02.11.). 0 = cut + freed as before.
    FLLIPER_FORMHP_EMBED_HOST_META_BUILD = EnvBool(True)
    # formhp-pfovl-1026: sub-chunks of range A (A = this many x prefill_sub_chunk_rows, at most half the chunk's sub-chunks and at
    # most the exchange's buffer depth: those are put before B's dense runs). 0 = min(buffer depth, n_chunks // 2).
    FLLIPER_FORMHP_PF_OVERLAP_A_CHUNKS = EnvInt(0)
    # nemochonk-1223 (formhp_pf_overlap.a_chunks): without a number above, a prompt pass in two ranges is cut at the sub-chunk nearest its middle (4 + 4 for 16 192 rows, 2 + 2 for 8 000). 1 = its front range
    # is never the longer one (3 + 5, 1 + 3): the default until 26.12., 2 % slower a row on the Qwen (bea1fae7ff, 200 000 tokens, two runs each: 22 of 26 passes against the same pass)
    FLLIPER_FORMHP_PF_OVERLAP_SHORT_A = EnvBool(False)
    # formhp-pfpipe-1027 XWIN-CREDIT (formhp_exchange.send_partial + FormhpHostRuntime._pfo_slot_free): the next window's early
    # range chunks go to a 3080 as soon as that 3080 READ the previous occupant of their request slot (its partial of that chunk
    # arrived), not only after the host collected it; the 3080 in turn never writes a partial over one the host has not consumed
    # (consumed flag, also across the window boundary). formb111/112: every early put of range A waited for range B's collects
    # (deferred_puts = 2 x 47 per 8k round), i.e. for the host thread's hand-off. 0 = the old rule (collected only).
    FLLIPER_FORMHP_PF_XWIN_CREDIT = EnvBool(True)
    # formhp-collect-1029 FORMHP-XCHG-RING (formhp_construct.exchange_geometry): the exchange's credit ring -- request / partial
    # slots per peer (``buffer_depth``). formb183l (boot_..._f49a81e1a6_1029_065234.D.log, 16384-row chunk, round 12583): with 2
    # slots each 3080 waited send_credit_ms=338 for the host to consume a partial slot, the host put_credit_ms=90 for a request
    # slot, range A held only 2 of 8 sub-chunks (a_rows 4096 / b_rows 12288: a_chunks = min(depth, n // 2)) and while the host
    # thread ran range A's dense (handoff_ms 804 a round) the 3080s had 2 sub-chunks queued -- FORMHP-PFBAL late_ms 1064,
    # collect_ms 644. 4 = range A takes half a 16k chunk, every B chunk is out before A's hand-off; 2 = the old ring (Notaus).
    FLLIPER_FORMHP_PF_XCHG_DEPTH = EnvInt(4)
    # formhp-collect-1029: the host's partial slots are sized at the partials' wire precision (prefill_partial_bytes, bf16 on a
    # CUDA rank) instead of always fp32 -- the 4-deep ring then needs the same 80 MiB window as the 2-deep fp32 one (no VRAM on
    # any card). 0 = fp32-sized slots (with depth 4: +80 MiB window on every card).
    FLLIPER_FORMHP_XCHG_WIRE_SLOTS = EnvBool(True)
    # formhp-pfpipe-1027 (formhp_pf_overlap.range_chunks): the prefill wavefront runs a chunk as K consecutive token ranges -- ranges
    # 0 .. K-2 put their MoE sub-chunks to the 3080s as soon as their router ran and yield; the last range runs the window and
    # hands each earlier range its rows as their last chunk returns (that range then runs its dense of the next layer on the 5090
    # while the 3080s compute the later ranges). 0 = the rule (formhp-pfhost-1028 F2, FLLIPER_FORMHP_PF_RANGES_ADAPT below).
    # > 0 = that many ranges, hard. 2 = the formhp-pfovl-1026 A | B wavefront. Exact by construction (consecutive chunked-prefill
    # chunks).
    FLLIPER_FORMHP_PF_OVERLAP_RANGES = EnvInt(0)
    # formhp-greenwf-1101 (formhp_pf_overlap.Wavefront): the ranges of a wavefront chunk switch as greenlets on the CALLING thread
    # (greenlet, MIT, in the image) instead of persistent child threads handing a Condition baton: one cuBLAS handle + workspace
    # (the plan's "prefill wavefront cuBLAS" post-pool item and the construction prewarm drop to 0), no GIL / Condition wake-up in
    # the hand-off, each range keeps its own contextvars copy (the forward context). Step C1 of the layer-wise prefill
    # (experts once per prompt): more ranges cost no thread. 1 (default) | 0 = the child threads of before.
    FLLIPER_FORMHP_PF_GREENLET = EnvBool(True)
    # formhp-pfhost-1028 F2 (formhp_pf_overlap.RangePolicy): with FLLIPER_FORMHP_PF_OVERLAP_RANGES=0 a chunk runs as 2 ranges; 3 or
    # 4 only while this boot's FORMHP-PFOVERLAP rounds show the extra range's handoff_ms grows less than host_idle_ms + peer_idle_ms
    # shrink (per 1000 tokens, last 8 rounds per K). formb135 (no load, >= 8k chunks): auto 3-4 ranges 4748 tok/s handoff 886 ms,
    # 2 ranges 5260 tok/s handoff 436 ms -- each range beyond 2 cost ~225 ms handoff per 11k chunk and saved nothing.
    # 0 = the old auto rule (2 below 4 sub-chunks, 3 from 4, 4 from 8).
    FLLIPER_FORMHP_PF_RANGES_ADAPT = EnvBool(True)
    # formhp-pfhost-1028 F2: one wavefront round in this many observed rounds runs with K + 1 ranges, so the rule has K + 1
    # measured at all (a probe: ~225 ms once per this many chunks when K + 1 is worse). 0 = never probe (K stays 2).
    # v100-1224: 0 (was 32). The rule's figure is waiting, not time, and it went by it: after one prompt with three ranges set by hand every pass behind it ran with three, although
    # they are no faster (16 000 rows: 105.0 / 107.2 us a row, 3 + 5 sub-chunks 107.0 / 108.5, 4 + 4 104.7 / 104.8). No model has shown a pass of up to 16 384 rows that three ranges make faster.
    FLLIPER_FORMHP_PF_RANGES_PROBE_EVERY = EnvInt(0)
    # formhp-pfsmall-1028 (formhp_pf_overlap.range_cuts): every wavefront range holds at least this many rows; a cut that leaves a
    # smaller range takes fewer ranges, and a chunk whose two ranges cannot both have it runs sequentially (named small_range).
    # formb137-139 (6 agents, 1-4k chunks, 104 rounds 1.5-3.5k): two ranges cost +469 ms a round (se 201) against sequential at
    # the same size; by B range (A was always one 2048-row sub-chunk): B < 256 rows +620 ms, 256-767 +310 ms, >= 768 +-0 --
    # the hand-off (350-435 ms a round) eats the overlap until B is about one sub-chunk. v100-1224: -1 = HALF an exchange sub-chunk
    # (prefill_sub_chunk_rows 2048 -> 1024); a whole one sent every pass of 3 072 to 4 095 rows one part behind the other, and an even
    # split of a prompt makes just those (422B: 4 095 rows 3 817 ms, 4 096 rows 2 656). 2048 = that rule; 0 = any size.
    FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS = EnvInt(-1)
    # formhp-latte-1029 WAVEFRONT MULTI (formb178d 77a94990f: the ten latte-bs6 chunks of 4197-4388 rows -- the rest
    # of one 4k prompt + the head of the next -- ran "mode=sequential reason=batch_size" at 1252-1384 ms; the wavefront has cut
    # one-request chunks only since formhp-pfovl-1026): a multi-request extend chunk is cut inside its FIRST request -- the
    # ranges before the last are its consecutive chunks, the last continues it and carries the other requests whole.
    # Default ON; 0 = such a chunk runs sequentially (reason=batch_size) as before (A/B).
    FLLIPER_FORMHP_PF_OVERLAP_MULTI = EnvBool(True)
    # formhp-pfgap-1110 (7xc5b: 5 of the 27 chunks >= 4096 rows ran sequentially, reason=multi_first_short, 4332-4641 ms against
    # 3263-3656 ms of the wavefront chunks of the same size): a multi-request chunk whose FIRST request is too short for a cut
    # moves its longest request to the front (the rows of the requests before it go behind), runs the usual multi wavefront cut
    # inside it and puts the output rows back. Default ON; 0 = such a chunk runs sequentially (reason=multi_first_short) as before.
    FLLIPER_FORMHP_PF_OVERLAP_MULTI_FRONT = EnvBool(True)
    # nemochonk-1224: the cut of a wide chunk takes the tracked state's length and mask from the scheduler's lists; 0 = one read from the card a cut, as before
    FLLIPER_FORMHP_PF_OVERLAP_TRACK_LISTS = EnvBool(True)
    # qwen-1225 (formhp_pf_overlap.logprob_on): a wide pass of a request that asks for probabilities (logprobs) runs in overlapping ranges like every other request's. 0 = in one piece
    # (mode=sequential reason=logprob): it holds more memory than the plan books for a pass, and whoever checks a build with probabilities checks a pass that no other prompt of that length runs.
    # Live by the switch file, so that one server computes the same prompt both ways.
    FLLIPER_FORMHP_PF_OVERLAP_LOGPROB = EnvBool(True)
    # formhp-pfpool-1029 (formb178d/179: after every prefill 236-2208 MiB of the chunk room stayed OWED -- the give-back's
    # empty_cache could not return the general cache other threads' allocations pinned inside the freed transient segments,
    # correlation 0.85 between the rest and "general cache left"): an extend pass of >= FLLIPER_FORMHP_PF_POOL_MIN_ROWS rows runs
    # its layer loop (host thread + every wavefront child) in its own torch.cuda.MemPool, released whole after the pass;
    # FORMHP-CHUNK-FIT books the general pool's split-free bytes a pool allocation cannot take. Default ON; 0 = the general pool.
    # formhp-pfpool2-1029 (formb182: a fresh pool per pass cost the latte prefill 48 % and its demand was priced by the allocated
    # hull -> CUDA OOM): the pools are kept across the passes of a lend and dropped at the give-back after the last long
    # prefill; a chunk is priced at max(hull, measured pool MiB/row x rows) (seed 0.9 MiB/row).
    FLLIPER_FORMHP_PF_POOL = EnvBool(True)
    # formhp-pfpool-fix-1030 SHARED (release boot c62f1add8 30.10.: a 7360-row chunk left 3754 + 2092 + ~520 MiB in the host's and
    # the children's own pools for an allocated transient of 2211 MiB -- per-thread pools hold the SUM of the threads' peaks, the
    # wavefront runs one range at a time on one stream): the pass's threads share ONE kept pool, routed by the pass's stream
    # (torch._C._cuda_beginAllocateCurrentStreamToPool; torch refuses a second thread entry on one pool). Default ON; 0 = one pool
    # per thread as before (also taken by itself on a torch without the stream route or on the legacy default stream).
    # 0 is an EXPENSIVE FALLBACK, not an A/B of equals (formb211 16e34ba40 SHARED=0, 30.10.: the 58k prompt's follow-up
    # chunks at 1344 rows, ~900 tok/s, against 9.4-10.7k with the switch on): the per-thread pools keep the SUM of the threads'
    # peaks (pool-kept-free 6963-8660 MiB) and get no credit on the chunk price (formhp_pfpool.kept_credit: a thread's free blocks
    # serve only that thread), so CHUNK-FIT takes those bytes out of avail (~1.7 GiB left) until the room's give-back.
    FLLIPER_FORMHP_PF_POOL_SHARED = EnvBool(True)
    # formhp-pfpoolsnap-1102: the kept pools' MemPool.snapshot() is read WITHOUT allocation traces (torch's default include_traces=True
    # cost 218-492 ms with the OWED-ALLOC history armed, per chunk-fit decision and in pass_scope; only sizes/states are read).
    # 0 = the old call with traces.
    FLLIPER_FORMHP_PFPOOL_SNAP_NOTRACES = EnvBool(True)
    # formhp-pdconc1b-ts-1029 (stage 1b-T of PD-GLEICHZEITIG-ENTWURF-1029 section 4):
    # two forwards at once in the host process -- the prefill side thread gets its own attention backend + workspace (side lane),
    # a private ForwardFlags plain-slot overlay, the caller's context variables and torch state (formhp_pdconc_tsafe), and the
    # runtime path's device-wide torch.cuda.synchronize() becomes a sync of the current stream (PrefillClock, chunk-room give-back,
    # card lease, prefill dense sampler, DFlash audit). Default ON; 0 = the device syncs as before and no side thread is offered
    # (the read runs serially).
    FLLIPER_FORMHP_PDCONC_TSAFE = EnvBool(True)
    # formhp-arenaregrow-1029 (formb183/183k: after the hand-back the arena stayed at 148/143/135 of 156 slots while the owed step
    # had already repaid down to the physical floor -- card free 1065-1069 MiB against 400 + 640): FORMHP-ARENA-REGROW names, per
    # owed give-back (every 15 s while a rest stays), slots now / boot, the rest, card free against the floor, the slots the card
    # still pays, and the holders (live growth since the lend, general cache left); after 10 s without a prefill ONE snapshot diff
    # names the blocks born during the lend that stay alive (GROWTH lines). Default ON; 0 = no lines, no snapshot.
    FLLIPER_FORMHP_ARENA_REGROW = EnvBool(True)
    # formhp-arenaregrow-1029 RING DROP: the host cold stream's persistent prefill ring (the deep ring ~675 MiB at >= 8k-row chunks)
    # was only dropped by a later ROUTED prefill window -- after the last long prefill it stayed allocated through the decode and
    # the arena could not grow back into it. The room's give-back after the last long prefill drops it. Default ON; 0 = kept.
    FLLIPER_FORMHP_PF_RING_DROP = EnvBool(True)
    # formhp-holder2-1029 STAGE DROP: every PLE layer's eager prefetch buffer (``Qwen4ExpPLELayer._eager_prefetch_buffer``,
    # lookup rows x ple_embed_dim bf16, grow-only: the largest sequential prefill's size, 80 MiB at 5k rows in formb188) is dropped at
    # the room's give-back after the last long prefill, after its device sync -- the same stage pdflip's sleep frees
    # (pdflip/sleep_staging.free_staging); the next prefill allocates it again. Default ON; 0 = kept for the boot.
    FLLIPER_FORMHP_PF_STAGE_DROP = EnvBool(True)
    FLLIPER_FORMHP_PF_POOL_MIN_ROWS = EnvInt(1024)
    # formhp-latte-1029 WAIT MEASURED (formb179/180: the boot's first stream-all window -- since the first-pass room lend a 3.4-3.8k
    # first pass -- dropped 52 % of the live cold rows to the CPU on a cold heat with no card cap: door_collect_ms 1666 / 1721,
    # cpu_ms 1973; formb179h1 with a small first pass: 99.8): FORMHP-PFHYB drops no row before the cards' time of a stream-all
    # window is measured. Default ON; 0 = drop from the first round on (A/B).
    FLLIPER_FORMHP_PFHYB_WAIT_MEASURED = EnvBool(True)
    # formhp-pfhost-1028 F4a (formhp_prefill_cpu_split.PrefillCpuSplit.run): a CPU part (PFHYB residual / routed CPU split) that
    # ran longer than its prediction sets the CPU price scale to measured / predicted at once (downwards the EWMA stays).
    # formb135 A-log: the price was 1.49x too low and the EWMA lagged; the host waited for the CPU part in every window.
    # 0 = the EWMA in both directions.
    FLLIPER_FORMHP_CPU_SCALE_FAST_UP = EnvBool(True)
    # formhp-smallpf-1030 (formhp_prefill_cpu_split.PrefillCpuSplit, formb205 ..._1030_080901): the CPU price scale of the routed
    # CPU split / PFHYB residual reached its bound 8 after one 5.2x window (round 22) and stayed there -- above the uplink rule's
    # candidate bound no expert was a candidate, so no CPU part ran and nothing re-measured it: every small prefill streamed every
    # cold expert (167 tokens: 1641 experts, 4.3 GB, 375 ms). On: one window moves the scale by at most x2 / /2, and a prefill
    # round without a CPU part pulls it 30 % back toward 1.0 (the store's measured price). 0 = the old update (no clip, no decay).
    FLLIPER_FORMHP_PF_SPLIT_SCALE_RECOVER = EnvBool(True)
    # formhp-peerwall-1028 (formhp_pfbal.PfBal._peer_wall_update): each 3080's resident and per-expert terms in the prefill split
    # carry a factor = EWMA of its measured SM ms of a round (resident + convert + compute + copy stall, its board row) over the
    # split's prediction of them, within [1, 3], start 1 (the round trip rt stays apart: RoundTripEstimator). nf_68: 3080 time /
    # prediction 1.63 (best-value boot) and 1.47 (formb154) at ~1450 cold experts per 3080 and chunk since pfsmall, the 5090
    # waiting 690 ms in the collect (504 at the best value). FORMHP-PFBAL peer_wall_scale= names it. 0 = the old prices (off).
    FLLIPER_FORMHP_PF_PEER_WALL_SCALE = EnvBool(True)
    # formhp-rtsplit-1106 (formhp_rtsplit.py, plan-1106 P2 measurement): FORMHP-RTSPLIT stamps the five instants of a prefill window per partner
    # seat (host put / collect, peer wake / send / flag, one CLOCK_MONOTONIC) and prints p50/p90 of put / land / launch / gpu / slack every
    # 20 s plus FEATURE-EFFECT pf-rt-split (rt_share_ms per small pass). A measurement, no behaviour; 0 = no stamps, no file, no line.
    FLLIPER_FORMHP_RTSPLIT = EnvBool(True)
    # rows at or under which a prefill pass counts as SMALL for FORMHP-RTSPLIT (230eb: PREFILLCLOCK klein <= 1024).
    FLLIPER_FORMHP_RTSPLIT_SMALL_ROWS = EnvInt(1024)
    # formhp-pfcard-1106 (formhp_pf_cardstamp.py, budget-architekt L4): five CUDA-event seams per MoE window of a SMALL prefill pass cut the 5090's moe_card span into
    # prep | tier | cpu | collect | join | tail, so the ~250-490 ms of the small agent pass nobody could name are named (FORMHP-PFCARD every 20 s, FEATURE-EFFECT pf-card). A
    # measurement; 0 = no seams, no line.
    # qwen-1226 (FORMHP-PASS-END, layers/moe/formhp_pass_end.py): behind a prompt pass's last answer no card has anything to do until the host is through with its books. They are kept while the pass runs: the
    # records' slots in the ring go back window by window, the counts come over beside the compute stream, the answers' headers are looked at in one piece. 0 = all of it behind the last answer. Read at every
    # window (switch file)
    FLLIPER_FORMHP_PASS_END = EnvBool(True)
    # qwen-uebertrag-1223 (FORMHP-PFLINE, formhp_pf_line.py): one wide prompt pass in this many is marked step by step on the host card's clock (dense of each range, requests, own and cold experts, each
    # answer): where the card works, where it stands dry behind the host thread. 0 = never. Read at every pass (switch file)
    FLLIPER_FORMHP_PFLINE = EnvInt(12)
    FLLIPER_FORMHP_PFCARD = EnvBool(True)
    FLLIPER_FORMHP_PFCARD_SMALL_ROWS = EnvInt(1024)
    # formhp-peerearly-1106 (formhp_peer_early.py, L4 / FORMHP-RTSPLIT 230ej: a 3080 spends 4.5-5 ms a prefill window in "launch" -- its cold copy -> convert -> gemm chain
    # starts only when the request lands): the peer copies + converts its cold share from the host's owners STAMP (written before the requests are put), polling the stamp
    # for at most POLL_MS. Same bytes, same code, earlier. 0 = the old order (stage at the request).
    FLLIPER_FORMHP_PEER_EARLY = EnvBool(True)
    FLLIPER_FORMHP_PEER_EARLY_POLL_MS = EnvFloat(50.0)
    # formhp-ctxoutside-1106 (formhp_pfpool.context_buffer, 230ej died: the QSA logits class block (128 MiB) could not be cut from the fragmented kept pass pool while the
    # general pool held 426 MiB blocks): a routed pass allocates its big context buffer OUTSIDE the route (the stream's route is suspended around the one allocation).
    # Same bytes, another place. 0 = the old class block in the kept pool.
    FLLIPER_FORMHP_CTX_OUTSIDE_ROUTE = EnvBool(True)
    # formhp-ctxpost-1112 (hf7d3 boot, OOM qsa-context-buffer need 126 free 107 on the 5090 after a ROOM_ALIAS lend): when the class block and the exact size both lose outside the route
    # (the card has no driver-free bytes; the lend's room is none), the buffer is cut inside the route from the kept pass pool, whose price carries it -- no 2 s wait, no OOM death.
    # 0 = the old wait outside the route, then the OOM.
    FLLIPER_FORMHP_CTX_OUTSIDE_POOL_FALLBACK = EnvBool(True)
    # formhp-cause-1106 §94 (formhp_copy_ahead.UseGate; 230ej: ca_pool_hit_rate 0.01 at ahead_n 32, 0.00-0.02 at 2-11, wasted_mib 838 a round): the copy-ahead is judged by what the cold
    # stream really TOOK from the pool (rows used / rows copied) against the round's break-even, closes (no estimate, no copy) for a doubling number of rounds below half of it and probes
    # with 4 experts a window; experts per window never exceed the cold rows the host streams per window. 0 = no gate (the learner alone, as §76).
    FLLIPER_FORMHP_COPY_AHEAD_USE_GATE = EnvBool(True)
    # formhp-anlauf-1106 §95 (plan-1106 item 3): FORMHP-ANLAUF (formhp_anlauf: the card time per minute against its steady level, per batch width, with the lent-room share) and
    # the decode's cold lookups priced PER BATCH WIDTH (formhp_chunk_fit.decode_cold_per_width: the lent / free / after / held classes were compared over different widths).
    # 0 = off / raw cold per round as before.
    FLLIPER_FORMHP_ANLAUF = EnvBool(True)
    FLLIPER_FORMHP_DECODE_COLD_PER_WIDTH = EnvBool(True)
    # formhp-densechunk-1106 §96 (5-card form 230v5h: the eager verify's dense sampler filter sorted every row at once, 116 MiB unbooked, OOM): the dense filter goes through the rows
    # in chunks whose transient (32 bytes per element) fits this many MiB, one output matrix; bit for bit the one-shot rows. 0 = one shot.
    FLLIPER_FORMHP_SAMPLER_DENSE_CHUNK_MIB = EnvFloat(48.0)
    # formhp-capturepool-1106 §96 (VRAM ledger UNBOOKED +256..288 MiB at the first prefill of the 5-card form: the shared decode capture pool (selacc / commit graphs) grew 160 -> 322 MiB
    # after READY, booked nowhere): the plan books it by name (formhp_plan.decode_capture_pool_mib: sampling verify copies + one dense chunk + 8 MiB). 0 = unbooked as before.
    FLLIPER_FORMHP_CAPTURE_POOL_BOOK = EnvBool(True)
    # formhp-caslots-1106 §97 (V5 of vram-budget-5090-1106.md): the copy-ahead's 3 persistent slot pairs (253 MiB on the 5090, §93) are a named plan item ("copy-ahead slots", a host side item
    # beside the kv-ahead pool); 0 = unbooked as in 230ek.
    FLLIPER_FORMHP_COPY_AHEAD_SLOT_BOOK = EnvBool(True)
    # formhp-routeexit-1106 §98 (Fix 4 of vram-budget-5090-1106.md; all three 3-card deaths of 06.11. were ROUTED allocations: the kept pass pool had no block, the general pool had one, a routed
    # allocation goes to cudaMalloc): formhp_oom_retry.alloc tries once outside the route (the general pool) before it waits. 0 = the wait only, as before.
    FLLIPER_FORMHP_OOM_ROUTE_EXIT = EnvBool(True)
    # formhp-capturedefer-1106 §99 (Fix 5 of vram-budget-5090-1106.md): a capture sample that fell into a prefill pass ("NOT learned") is taken again at the first idle decode round (no
    # prefill scope, no pass, no kept pool) and learned as the capture phase, named by allocated / cache / outside-torch growth. 0 = not learned, as before.
    FLLIPER_FORMHP_VRAMLEDGER_CAPTURE_DEFER = EnvBool(True)
    # formhp-expandable-1106 §100 (Fix 2 of vram-budget-5090-1106.md; general pool 589-1133 MiB free with 0-22 wholly free, largest block 82 MiB against a 116 MiB request): torch's
    # expandable_segments switched on AFTER the boot's allocations (first serve self-test of the host card), probes (takes effect, graph in a private pool, MemPool route,
    # saver region, CUDA IPC) switch it back off NAMED, off around every later saver region. 0 = never tried.
    FLLIPER_FORMHP_EXPANDABLE_AFTER_BOOT = EnvBool(True)
    # formhp-poolorigin-1106 §101 (V2 of vram-budget-5090-1106.md): FORMHP-POOLS / FORMHP-OOM-POOLS name the CALLER that made each private pool (graph_pool_handle / MemPool / capture_begin), not the
    # stream creator (barlink poll stream). 0 = off.
    FLLIPER_FORMHP_POOL_ORIGIN = EnvBool(True)
    # formhp-pfbundle-1028: a prefill that does not
    # fill a chunk waits beside a running decode for more prefills to join it, at most the measured fixed cost of a chunk (the
    # ChunkFit line's a over FORMHP-PREFILLCLOCK, formb154 744 ms); FORMHP-PF-BUNDLE names every release. 0 = no wait (off).
    FLLIPER_FORMHP_PF_BUNDLE = EnvBool(True)
    # formhp-pfbundle2-1103 (decision;
    # 230ao3: 3 holds, 0 joins, waited 1332/1373/1544 ms against fixed
    # 1113/1028/970 ms): the fixed cost stays the CAP, the hold runs only while the measured arrival rate of small prompts beside a
    # decode pays it (lambda x fixed_ms >= 1, Poisson: P(join within F) x F >= E[wait]); unmeasured = release at once; the release
    # is predicted so the wait ends at the cap, not one scheduler pass after it. Default ON (rule 14.10.); 0 = the plain cap wait.
    FLLIPER_FORMHP_PF_BUNDLE_ADAPTIVE = EnvBool(True)
    # formhp-pfjoin-1106 (item 13a; queue-wartezeit-1106: 81.5 % of the agents' wait sat on pass phases of ONE request's chunk series while a seat was free,
    # reqs=1 in 76-89 % of the passes): while a chunk continuation fills the whole width, a small waiting request that would take a free seat gets
    # its rows reserved out of that width (the continuation's chunk is cut by them) and joins the SAME pass -- the fixed cost is shared, the chunk
    # loses the reserve (its marginal cost, bounded by the measured fixed cost a/b rows); 0 = the continuation takes the whole width (bisect only)
    FLLIPER_FORMHP_PF_JOIN = EnvBool(True)
    # formhp-pdconc-1b-1029 (Basalt generate.cpp:9535-9666): a prompt read beside the
    # decoding seats runs each chunk's target forward on a side thread (own stream, own prefill backend) while the scheduler
    # thread keeps running decode rounds; draft KV / FutureMap / output run as mailbox jobs between two rounds. Needs the second
    # protocol lane (layers/moe/formhp_lane.ready) and the side-thread context (thread safety); without them stage 1 (decode
    # between the chunks) stays, named once (FORMHP-PDCONC side=off why=...). 0 = stage 1 always (emergency off).
    FLLIPER_FORMHP_PDCONC_SIDE = EnvBool(True)
    # formhp-pfhost-1028 F4b (formhp_pfhyb.HybridColdSet.select): the CPU part of a stream-all window stops at the cards' MEASURED
    # time of that window in the previous round (submit of the CPU part -> last partial collected, per token row, scaled to the
    # round's T): the host never waits longer for the CPU than the cards compute. formb135 A-log: 889 experts / 7763 rows /
    # 295 ms CPU per chunk, light 15.6 ms per 1000 tokens. FORMHP-PFHYB card_capped= names the layers it stopped. 0 = no cap
    # (FLLIPER_FORMHP_PFHYB_CPU_MS_MAX stays a separate fixed cap).
    FLLIPER_FORMHP_PFHYB_CARD_CAP = EnvBool(True)
    # formhp-pfhost-1028 F4c (formhp_pfhyb.HybridColdSet): an expert the PFHYB dropped and the window then routed with >= 16 token
    # rows (a heat MISS: misses= on the FORMHP-PFHYB line) is not dropped again for this many rounds, re-armed by every new
    # miss -- it streams to the cards. formb135 A-log: misses=124 per round (best value 0-3), dropped_pct 18 %. 0 = off.
    FLLIPER_FORMHP_PFHYB_MISS_HOLD_ROUNDS = EnvInt(8)
    # formhp-pfgapfix-1029 MISS RESCUE (formb188 round 10748: the first prefill after a 290 s decode phase dropped 2838
    # experts on the decode's heat, the router routed 217451 lookups onto them, cpu_ms=4024 -> an 8353-row chunk took 5618 ms
    # against 1462 ms for the next one): after the router, a dropped row whose ROUTED count makes its CPU price exceed the
    # select's own bound kappa x t_s streams on the host card instead (the _hyb_fallback path). Default ON; 0 = all on the CPU.
    FLLIPER_FORMHP_PFHYB_RESCUE = EnvBool(True)
    # ds41-1227: the CPU's part of such a window goes to its worker right behind the copy it reads, before this card's own experts and its stream are launched (0 = behind them, as until 27.12.).
    FLLIPER_FORMHP_PFHYB_AHEAD = EnvBool(True)
    # ds41-1228 (formhp_pfhyb.LightByRange, every wide pass in ranges; also in the switch file): the CPU's part of a window is a job a range, begun behind the range's own router; the first range gets its rows as
    # soon as ITS job is in, no longer behind the one over all rows. 0 = one job a window, as before
    FLLIPER_FORMHP_PFHYB_RANGES = EnvBool(True)
    # formhp-pfumbau-1029 P1.2 (S6-U5): a stream-all window of at least this many rows drops no row to the CPU (Basalt
    # stream_all_min 6144, prefill.cpp:79/2173: from there every non-resident expert streams, the CPU pool computes nothing).
    # formb188: 8353 rows, cpu_ms=4024 (decode-phase heat, misses=1381), chunk 5618 ms vs 1462 ms the next one; 16k
    # windows cpu_ms 25-35 against ~10 ms of uplink saved. 0 = no limit (the old rule).
    FLLIPER_FORMHP_PFHYB_CPU_MAX_ROWS = EnvInt(6144)
    # formhp-pfcpp-1026: one FORMHP-PFPY line per prefill round per rank: host-thread ms of every Python section of the MoE windows
    # (host: classify / put / collect / ...; peer: await / classify / send / ...), split into orchestration, waits and the cold
    # stream timed from outside; names the sections the C++ extension ran. 0 = off.
    FLLIPER_FORMHP_PFPY = EnvBool(True)
    # formhp-pfgil-1028 (formhp_gilclock): FORMHP-PFPY carries per prefill round the ms each rank's threads waited for the GIL back
    # after the C++ flag waits (gil_*) and at the wavefront's baton hand-overs (baton_*), plus the round's thread census; a round
    # that measured gil + slow baton >= FLLIPER_FORMHP_PF_GIL_ENGAGE_MS caps the following prefill rounds' switch interval at
    # FLLIPER_FORMHP_PF_GIL_SWITCH_US (sys.setswitchinterval, restored at every round end; 0 = never touch it). 0 = all off.
    FLLIPER_FORMHP_PF_GIL = EnvBool(True)
    # formhp-pfglue-1028 (formhp_exchange / formhp_transport): a prefill put carries its arrival flag in the same C++ call (host
    # request, peer partial -- the peer no longer concatenates header + partial), a flag wait reads the slot header in the same
    # C++ call (host collect, peer await). 0 = the separate calls.
    FLLIPER_FORMHP_PF_GLUE = EnvBool(True)
    FLLIPER_FORMHP_PF_GIL_ENGAGE_MS = EnvFloat(5.0)
    FLLIPER_FORMHP_PF_GIL_SWITCH_US = EnvFloat(250.0)
    # formhp-pfbw-1026: the H2D ceiling all three cards share (ONE PEX880xx Gen4 switch under root port 00:03.1, 16 GT/s x16 =
    # 31.5 GB/s nominal per direction); FORMHP-PREFILLBW prints all cards' cold bytes per wall against it (uplink_pct).
    # An instrument value, no gate.
    FLLIPER_FORMHP_UPLINK_GBPS = EnvFloat(31.5)
    # formhp-pfcpp-1026: the prefill MoE window's per-layer control in C++ (layers/moe/formhp_pfcpp.py): one fused classify call per
    # layer (host) / request chunk (peer) without a device->host read, the exchange's flag spins and header reads off the compute
    # stream. A build / load failure or an input it does not take runs the Python path, named (FORMHP-PFCPP FALLBACK python).
    # 0 = the Python path everywhere.
    FLLIPER_FORMHP_PF_CPP = EnvBool(True)
    # formhp-pfwarm-1030: every kernel of libformhp_pf is loaded (cudaFuncGetAttributes) and launched once, synchronized, when the library
    # loads -- before any armed spin exists (FORMHP-PF-WARM line per rank). A first launch inside a window is a lazy module load
    # (CUDA_MODULE_LOADING=LAZY, the default) that may wait for the context to drain: behind a peer's idle armed spin a deadlock
    # (formb211 1030_225003/230702: lane P in cuLaunchKernel of fhpf_classify_kernel, lane D in the driver's read lock, host
    # FormhpPeerDeadline). Default ON; 0 = the Notaus (the lazy first launch inside the first prefill window again).
    FLLIPER_FORMHP_PF_WARM = EnvBool(True)
    # formhp-pfwarm-1030: how long the serving gate (formhp_pfcpp.warm_gate, before a peer's first serving round) waits for a cuda
    # library still building in the background; a library that is not ready by then is not loaded in this process (Python path, named).
    FLLIPER_FORMHP_PF_WARM_WAIT_S = EnvFloat(60.0)
    # formhp-cppswap-1027: the swap
    # engine's copies (staging gathers, slot <-> mailbox rows, landings, exact-scale NaN rule, pad zeroing) as ONE plan per call on
    # C++ lane threads with their own CUDA streams / events (layers/moe/formhp_swap_engine.py) -- no Python per copy, no GIL held
    # while bytes move. A build / load / selftest failure or an input it does not take runs the Python path, named
    # (FORMHP-SWAPCPP FALLBACK python). Default ON; 0 = the Python path everywhere (the A/B).
    FLLIPER_FORMHP_SWAP_CPP_ENGINE = EnvBool(True)
    # formhp-engstage2-1028: a non-blocking engine job is one ctypes call (submit with FORMHP_SWAP_F_AFTER: issue, order the
    # caller stream after it, release the ticket) instead of submit + stream_after + release. Default ON; 0 = three calls (A/B).
    FLLIPER_FORMHP_SWAP_ENGINE_FOLD = EnvBool(True)
    # formhp-pkgh-1028: ONE failed swap-engine job no longer switches the engine off for the rest of the boot. The call re-runs on
    # the Python path, the engine pauses RETRY_AFTER calls and reopens (FORMHP-SWAPCPP REOPENED); it stays off only on a sticky
    # CUDA error / a setup error (EBROKEN) or after RETRY_MAX failed jobs. Default ON; RETRY_MAX=0 = the
    # old behaviour (the first failed job switches it off).
    FLLIPER_FORMHP_SWAP_CPP_RETRY_AFTER = EnvInt(256)
    FLLIPER_FORMHP_SWAP_CPP_RETRY_MAX = EnvInt(16)
    # formb55 (26.10.): the chunk-fit room takes host expert slots for a long prefill's transient (122 -> 80 slots/layer,
    # the demoted experts land on the CPU tier) -- decode after the prefill then waited 27-72 ms per step on the
    # CPU door. Switch to stop the room; default ON, off only.
    FLLIPER_FORMHP_CHUNK_ROOM = EnvBool(True)
    # formhp-vramledger-1029 FORMHP-VRAMLEDGER:
    # one exact VRAM booking per card -- the plan keeps only user reserve + near-OOM 400 + the card's OOM step free (q1 MUSS 4: additive), books
    # the runtime items the 1-GB corridor carried by name (host: KV-AHEAD pool, swap staging room, sampling verify) and the
    # measured remainder of the previous boots; boot self-test per phase + runtime watch, deviation > TOL_MIB = named line; an
    # OOM raises only that card's step (128-256 MiB), a clean boot lowers it by 128. Default ON;
    # 0 = Notaus (the old reserve + corridor 1.00 GiB plan, no ledger lines).
    FLLIPER_FORMHP_VRAMLEDGER = EnvBool(True)
    FLLIPER_FORMHP_VRAMLEDGER_TOL_MIB = EnvInt(64)
    # formhp-sidepool-1102: a hold that makes the ledger's booked MiB exceed the card's NVML total is a loud OVERBOOKED warning (230w:
    # booked=33260 > 32607 before the OOM), once per prefill pass (and again when the excess grows by 256 MiB). 0 = silent.
    FLLIPER_FORMHP_VRAMLEDGER_OVERBOOK = EnvBool(True)
    # formhp-peerbusy-1102: a peer card's round starts credit the ledger's busy_s (it was 0.0 on the peers in every boot: the only peer watch call sat
    # seconds apart, so the remainder / OOM step could never lower on a peer). 0 = the old recording.
    FLLIPER_FORMHP_VRAMLEDGER_PEER_BUSY = EnvBool(True)
    # formhp-vraminv-1102: one measured FORMHP-VRAMLEDGER INVENTORY line per card per minute of load (worst used/free/margin of the window, the
    # ledger's posts by name against what the card holds: driver-reserved / torch allocated / cache / outside-torch). 0 = off.
    FLLIPER_FORMHP_VRAMLEDGER_INVENTORY = EnvBool(True)
    # formhp-ledgerratchet-1102 (230x..230z2: host remainder 3520 -> 6528 MiB in 6 boots, 56 expert slots per layer at boot): HEALTHY_ONLY = only boots that served
    # >= 300 s (and did not OOM) raise or lower the remainder; CAPTURE_IDLE_ONLY = a capture sample taken at a first prefill pass is not learned (it holds the pass's
    # pool); STEP_DOWN_LOOSE = the OOM step goes down 128 MiB per loaded OOM-free boot whose free stayed 256 MiB above the hard line. 0 = the old rule each.
    FLLIPER_FORMHP_VRAMLEDGER_HEALTHY_ONLY = EnvBool(True)
    FLLIPER_FORMHP_VRAMLEDGER_CAPTURE_IDLE_ONLY = EnvBool(True)
    # formhp-capscope-1104 (D1): a capture sample with an open prefill-chunk hold / chunk-room lent scope is not learned either (a narrow pass outside
    # the kept pool; every card-0 remainder raise 03.11.-04.11. was one: 1408 -> 1856 MiB on +410 with "prefill chunk 797" open). 0 = the pool counter alone.
    FLLIPER_FORMHP_VRAMLEDGER_CAPTURE_SCOPE = EnvBool(True)
    FLLIPER_FORMHP_VRAMLEDGER_STEP_DOWN_LOOSE = EnvBool(True)
    # formhp-fillgrow-1112 (boot B2 20a05b29fc: 24-64 s admission waits at free seats, 38 fill jobs started and stopped in 10 s): a KV grow that the fill thread's batch refused keeps the fill from
    # starting a NEW job until the grow's retry has passed the settle (bounded, FILL_GROW_HOLD_S). 0 = the old behaviour.
    FLLIPER_FORMHP_FILL_GROW_HOLD = EnvBool(True)
    # FORMHP-FILL-KEEP (formhp_kv_elastic.fill_keep_on): a prompt that stops the fill behind the one before it no longer throws away what the fill has copied: the finished batches go onto the map with the
    # grow's own table record. The fill goes over all layers in turn, rows with pages first, and a grow with no decode beside it waits up to 30 ms for the batch under way. 0 = as before.
    FLLIPER_FORMHP_FILL_KEEP = EnvBool(True)
    # formhp-refillfix-1112 / seat-hold (13.11. 'FORMHP-SEATS MAP FAILED ... rc=-12'): PEND_EXPIRY = a decode start releases the chunk hold of a pass that is not running (the ledger's 'open prefill chunk need' lifted the
    # driver-room line of every mapping in the decode: floor 656 + 462 = 1118 refused an 8 MiB seat page beside 925 MiB free) and expires its decision. 0 = the old behaviour (the hold stands until the next decide).
    FLLIPER_FORMHP_PEND_EXPIRY = EnvBool(True)
    # formhp-seatmap-1113 (K1F 0952ba6f47_1113_144518: 29 x FORMHP-SEATS STRANDED, 26 of them by TRACK ids only, 184 lines = 92 x SEATS MAP FAILED rc=-12 on the seat posts): SEAT_ZONE_ORDER = the allocator draws host ids OUTSIDE the
    # seat pairs' track zone first (a freshly mapped pair's track ids sat at the back of the free list and were the first a snapshot / anchor / ping-pong draw took -- they then held the pair's VRAM
    # at the next shrink); 0 = the old order. SEAT_POSTS_BOOKED = the seat posts (req_to_token + spec rings, part of the booked seat pair) are judged on a seat job's map thread against the card's hard floor
    # only (user reserve + near-OOM + OOM step), not floor + the open prefill chunk need beyond the room (the pair's own pages are mapped without a line check, so the posts were judged after the pair had taken its room: 54 refusals of 8-127 MiB beside beyond 462; each waiver that changes a verdict is counted, booked_beyond_waived);
    # 0 = the old line.
    FLLIPER_FORMHP_SEAT_ZONE_ORDER = EnvBool(True)
    FLLIPER_FORMHP_SEAT_POSTS_BOOKED = EnvBool(True)
    # formhp-oomstep-1112 (review of 84e21ebabc): the OOM step goes down 128 MiB only on EVIDENCE -- the last KEEP_BOOTS (3) loaded boots
    # of the form that ran at THIS step, each without OOM / caught OOM / NEAR-OOM and with its lowest free >= 128 MiB above the BASE floor (user reserve + 400). 0 = the STEP_DOWN_LOOSE rule.
    FLLIPER_FORMHP_VRAMLEDGER_STEP_DOWN_EVIDENCE = EnvBool(True)
    FLLIPER_FORMHP_VRAMLEDGER_WATCH_MS = EnvInt(250)
    FLLIPER_FORMHP_VRAMLEDGER_FILE = EnvStr("")
    # q1 SOLL 5 / MUSS 5: the watch's evaluation, its lines and every store write run on one background thread (the forward /
    # peer-serve path keeps the throttle check and the one reading the peak needs); 0 = Notaus (all inline as before)
    FLLIPER_FORMHP_VRAMLEDGER_ASYNC = EnvBool(True)
    # q1 SOLL 3: the A/B arm of this boot (the launcher sets it from FORMB_EXTRA_ENV) -- the remainder learns only from boots of the
    # same arm; the code revision is recorded beside it
    FLLIPER_FORMHP_VRAMLEDGER_ARM = EnvStr("")
    FLLIPER_FORMHP_VRAMLEDGER_REV = EnvStr("")
    # formhp-ledgerarm-1101 (formb230p): an arm item that sets a REGISTERED switch to its CODE DEFAULT (e.g.
    # FLLIPER_FORMHP_HC_SYNC=0 after 230o made 0 the default) is not an A/B arm -- norm_arm() drops it from the boot tag AND from every
    # stored record, so the learned remainder of the line keeps serving the boot instead of falling back to the formb192 seed
    # (peers 832/1024 -> 320, host 1344 -> 0; boot 230p: +2 peer slots, peer1 free 391/33 MiB, 263 NEAR-OOM lines).
    # Default ON; 0 = Notaus: the old spelling-sensitive comparison.
    FLLIPER_FORMHP_VRAMLEDGER_ARM_NORM = EnvBool(True)
    # formhp-roomseat-1027 (formb117: the room was lent four times for a queued 18276-row prompt the adder did
    # not take -- no seat, the shorter cached turns ahead of it in priority order took the one seat -- 1344 experts demoted and
    # refilled per lend, ~600 ms each, 70 grow/shrink/fill per minute): the room's target counts only the running chunk and the
    # waiting requests the adder can seat THIS pass (queue order, free seats). Default ON.
    FLLIPER_FORMHP_ROOM_SEATED = EnvBool(True)
    # formhp-roomgate-1028 (formb135: 121 grow / 124 shrink of the chunk room, 126 D-ADMIT-REFUSED gate=lifetime --
    # the room was lent for a queued 180k-context request BEFORE the adder priced it, the adder refused it, the round tick gave
    # the room back; bs6 170.7 ms/round, scheduler 116 ms/round): the admission's lifetime KV price (extend incl. host load-back
    # + max_new + page against free + evictable - the running reservation) is asked before the room; a request it refuses
    # lends no room and holds none (formhp_room_gate). Default ON; 0 = the room counts it as before (A/B).
    FLLIPER_FORMHP_ROOM_ADMIT_GATE = EnvBool(True)
    # formhp-roomgate-1028: a request the admission refused (D-ADMIT-REFUSED), or whose room went back without a prefill
    # forward (FORMHP-ROOM-PAIR), lends no room again until a seat frees / a request ends / the KV stage or its match changes
    # (event driven, no timer). Default ON; 0 = no memo (A/B).
    FLLIPER_FORMHP_ROOM_REFUSAL_MEMO = EnvBool(True)
    # formhp-longctx-1109 (230v7w2 D.log, 6 agents 150k-370k context, KV 1048576): 341 chunk-room grows, 259 of them given back
    # with no prefill forward (FORMHP-ROOM-PAIR / DSTALL boot_empty_lends 109 -> 368), 330 x FORMHP-KV-WAIT kind=chunk why=room (28.4 s on the
    # scheduler thread), decode rounds of bs 3-5 at card 31-43 ms + rungap 130-215 ms. The room was lent for SHORT turns (930 uncached rows on a
    # ~128k context, "remaining 958") that the starvation guard then held (D-ADMIT-REFUSED gate=starve_hold head=a86570c4 head_need=353422
    # running=804879 pool=1048576): the gate below ROOM_MIN_ROWS was never asked, and nothing asked the guard.
    # ROOM_GATE_ALL_ROWS: every seatable request of the room's rest passes the room gate (not only >= ROOM_MIN_ROWS) and is a pair-memo subject.
    # ROOM_STARVE_GATE: a request the starvation guard holds behind its head (managers/admission_starvation.would_hold, read-only) lends no room.
    # Default ON; 0 = the room counts it as before (A/B).
    FLLIPER_FORMHP_ROOM_GATE_ALL_ROWS = EnvBool(True)
    FLLIPER_FORMHP_ROOM_STARVE_GATE = EnvBool(True)
    # formhp-admitlife-1028 (formb137: the refused head 0cd46ef3 priced 1882 times in 105.4 s -- one X-GATE + match per
    # pass, KV at the top stage 524288, nothing could change until a running request ended; FORMHP-HOSTCLOCK sched_ms 15-23 ms
    # per decode round against 1.6-2.3 ms with an empty queue): DQH (pdflip/d_head_hold.py) holds the admission pass on the
    # Form B host too -- a pass that built nothing is not rebuilt until the head, the waiting / running set, a landed prefetch,
    # the KV stage or the seat limit changes, and at the latest every REEVAL_EVERY_PASSES passes. Default ON;
    # 0 = every pass prices the queue as before (A/B, diagnostic stop).
    FLLIPER_FORMHP_DQH = EnvBool(True)
    # formhp-qskip-1028: on a held Form B pass, a KV-funds rise (allocator free + evictable - decode reserve) of at least the
    # smallest refusal margin (price - budget) of the armed pass prices the queue at once -- a request that fits after the
    # decode reserve shrank or a write-through ack made pages evictable no longer waits for the 16-pass bound. Default ON;
    # 0 = DQH without the funds term (A/B).
    FLLIPER_FORMHP_DQH_FUNDS = EnvBool(True)
    # formhp-pkgg-1027 (py-spy formb125 TP0 28.10., 40 s under 6 agents: set_transient = 20 % of the scheduler thread --
    # the give-back's FILL 12 % (cpu_to_marlin_stacked + one store.write per expert + a host sync per batch + device syncs before /
    # after, up to FILL_HANDBACK_MAX_MS = 2000 ms in ONE tick), the lend's grow 6 %): the chunk room's both directions leave the
    # scheduler thread. The FILL runs as a job on its own CUDA stream (after an event of the current stream), issued in slices of at
    # most FLLIPER_FORMHP_HANDBACK_SLICE_MS per tick while a decode runs (all at once when nothing decodes), each batch landed with
    # one byte-exact index copy per field + the exact-scale NaN rule on the card (no .tolist(), no per-expert write); the tier map
    # flips and the record goes out only after the job's event completed (the map never points at a slot whose bytes have not
    # landed -- Basalt peer_experts.cpp apply_pending). A new lend stops an in-flight fill (its slots stay free, nothing flips).
    # The lend's moves / map edit are batched per layer. FORMHP-ROOM-HANDBACK closes once every restorable lent row is back (a
    # residue the card cannot pay is named owed_mib, it no longer holds the line open until the next lend).
    # Default ON; 0 = the old synchronous fill / per-move copies everywhere (the A/B).
    FLLIPER_FORMHP_HANDBACK_ASYNC = EnvBool(True)
    # formhp-rowseq-1028: the FORMHP-KVELASTIC fill (sync and async) compares each source CPU row's write sequence (a seqlock in
    # HostSwapStore: odd while a byte copy into the row runs) before its read and after its land; a row written meanwhile is
    # not flipped (FORMHP-FILL-SRC-TORN) -- its slot stays free and owed. Default ON; 0 = no check (A/B).
    FLLIPER_FORMHP_FILL_SRC_CHECK = EnvBool(True)
    # formhp-pkgg-1027: the async fill's issue budget on the scheduler thread per tick while a decode round runs (ms); 0 = no cut
    FLLIPER_FORMHP_HANDBACK_SLICE_MS = EnvFloat(8.0)
    # formhp-fillthread-1028 (formb127: FORMHP-ROOM-HANDBACK mean 3.9 s, ms ~= fill_wall_ms -- the sliced issue put out ~10 ms per
    # ~112 ms tick): the async fill's batches are issued by a helper thread back to back on the fill stream; the scheduler thread
    # starts, asks the event, flips. Default ON; 0 = issued on the scheduler thread in slices (package G's form).
    FLLIPER_FORMHP_HANDBACK_FILL_THREAD = EnvBool(True)
    # formhp-pkgg-1027: experts per conversion launch of the async fill (the mover's own batch when 0). 16 x ~2.6 MiB in + out =
    # ~85 MiB transient on the fill stream -- the give-back leaves only near-OOM + the decode cache free (handback_keep_bytes)
    FLLIPER_FORMHP_HANDBACK_FILL_BATCH = EnvInt(16)
    # formhp-hbtail-1028 (formb129: FORMHP-ROOM-HANDBACK ms=7752 with lent_rows=0, the fill landed after 706 ms --
    # handback_check ran only on ticks without a chunked request, so a following short prompt in 64-row chunks held the closed
    # work open for 7 s, and no "still open" line came): an open hand-back is checked at EVERY round tick, also while a chunked
    # prefill runs (its refill ask included). Default ON; 0 = checked only without a chunked request (A/B).
    FLLIPER_FORMHP_HANDBACK_TICK_CHECK = EnvBool(True)
    # formhp-srest-1028 (s_rest = the scheduler round between two forwards, FORMHP-DSTEP; 3.3 ms short / 6.7 ms loaded /
    # 12-13 ms under GIL contention): the overlap branch of run_batch hands out batch_result.copy_done from a ring of re-recorded
    # events instead of a new torch.cuda.Event per round (whose dealloc releases the GIL); a slot is re-used only after its
    # event's synchronize() returned (srest_fastpath.CopyDoneRing). Default ON; 0 = a new event per round.
    FLLIPER_SREST_COPY_DONE_RING = EnvBool(True)
    # formhp-srest-1028: round_tick (Form B host) binds its six tick modules once instead of six function-level imports per
    # round, and the TPn tag once per scheduler. Default ON; 0 = the imports per round as before.
    FLLIPER_SREST_ROUND_TICK_BIND = EnvBool(True)
    # formhp-srest-1028: the #997d OUTPUT-FILL probe (per request per decode round, a pipeline-parallel divergence instrument)
    # runs only with pp_size > 1, and its #997d line only there. Default ON; 0 = the probe always as before.
    FLLIPER_SREST_997D_PP_ONLY = EnvBool(True)
    # formhp-hbtail-1028 (formb129: fill_waits on "the last table record is not acked by both peers yet" -- a COMMIT is acked
    # at the peers' next round start, one round = 0.4-3.7 s while a prefill chunk runs): the async fill STARTS its copies into
    # free slots without waiting for the last record's ack (the copies touch no map and no record); the flip + its record still
    # wait for the ack (one record outstanding). Default ON; 0 = the start waits for the ack too (A/B).
    FLLIPER_FORMHP_HANDBACK_FILL_BEFORE_ACK = EnvBool(True)
    # formhp-hbtail-1028 (formb129: 947 lent rows back in one fill, then "restorable=4" held the line 4 s while
    # three refills put hotter others in: lent experts the staging swap job moves itself -- kvprotect, the fill plans around
    # them): a lent expert the swap job staging now owns is the cascade's to place -- not restorable, named protected=N.
    # Default ON; 0 = counted restorable (the line waits for the job) (A/B).
    FLLIPER_FORMHP_HANDBACK_PROTECTED_REST = EnvBool(True)
    # formhp-hbtail-1028 (review rg B1 of 87c7239b8): after a fill batch OOM the halved batch cap is doubled again after
    # this many async fill jobs landed at the full capped batch, up to the planned batch (the OOM rule: only as much reserve as
    # needed, lowered step by step later). 0 = the cap stays for the boot (the old form).
    FLLIPER_FORMHP_FILL_OOM_REGROW_JOBS = EnvInt(4)
    # formhp-keepverify-1028 (formb130 e4be11ce3 TP0: "give 566 MiB (was 3941) ... keeps 912 = line 400 + decode cache
    # 512", then "card free 360 MiB", FORMHP-SWAP job 1468 staging_down "Tried to allocate 152.00 MiB ... 63 MiB free", scheduler
    # dead on a 46 MiB torch.zeros_like in build_dflash_verify_target_probs = 6 seats x 8 verify rows x 248320 vocab x 4 B): the
    # chunk room's hand-back keeps the PLAN bookings of everything that runs beside the decode right after it -- the DFLASH
    # sampling verify (geometry: seats x verify rows x vocab x fp32 x VERIFY_PROB_COPIES) and the swap staging's booked room
    # (swap_stage_book_mib) -- besides the near-OOM line and the decode's cache. Default ON; 0 = the formb130
    # keep (near-OOM + decode cache) (A/B).
    FLLIPER_FORMHP_HANDBACK_KEEP_VERIFY = EnvBool(True)
    FLLIPER_FORMHP_HANDBACK_KEEP_STAGE = EnvBool(True)
    # formhp-stagedyn-1106 (plan-1106 item 2, builder (a)): the swap staging's booked room (swap_stage_book_mib, 256 MiB) and the swap's
    # hard line above near-OOM (SWAP_HARD_MIB 512 vs 400) are held in the hand-back keep / the room's floor only while the staging can
    # need them: a swap job in flight, planned (plan future / backlog / urgent window / ladder due), a prefill waiting, or within the
    # LEARNED hold after the last of those (p90 of the gaps at which a job surprised a released stage; FLLIPER_FORMHP_STAGE_HOLD_S is
    # only the first value before three surprises were seen). Otherwise the bytes are expert slots. Default ON;
    # 0 = the booked room always (A/B).
    FLLIPER_FORMHP_STAGE_DYNAMIC = EnvBool(True)
    FLLIPER_FORMHP_STAGE_HOLD_S = EnvFloat(20.0)
    # formhp-keepverify-1028: the async fill's batch leaves the same side bookings (sampling verify + swap staging) free beside
    # the near-OOM line (was the near-OOM line alone: the fill took the decode's bookings). Default ON; 0 = near-OOM line (A/B).
    FLLIPER_FORMHP_FILL_KEEP_SIDE = EnvBool(True)
    # formhp-latte-1029 FILL STAGE FREE (formb176 eb24ec838, latte bs1: the hand-back's async fill ran at
    # "batch=1/16 pool_mib=5.3", 0.77-1.19 GB/s, FORMHP-ROOM-HANDBACK ms=3524.8 / 2605.3 -- batch >= 3 ran 3.2-5.1 GB/s): the
    # fill line booked the swap staging's 256 MiB although no swap job was in flight (the fill holds the cascade, a job staging
    # beside it re-sizes its units to the room it has NOW); the hand-back keep (1408 MiB, the pre-lend card) sits BELOW that line
    # (1432 MiB), so the fill could never take more than the one expert its stream pool held. The line books the staging only
    # while a swap job is between plan and commit. Default ON; 0 = the staging booked always (A/B).
    FLLIPER_FORMHP_FILL_STAGE_FREE = EnvBool(True)
    # formhp-latte-1029 OWED STEP AFTER FILL (bisect formb156 72410cec5 -> formb157 7808f74c2 / formb158 3ea0dfc4a: the owed
    # step of formhp-ackroom-1028 drove the card to 1040-1175 MiB driver-free right after the shrink -- fill batches 10-16/16
    # (pool 52-84 MiB) became 1-6/16, FORMHP-ROOM-HANDBACK p50 581 -> 1400-1570 ms): an owed rest repays below the staging floor
    # only after the hand-back's fill job has landed (it maps MORE rows the fill then has to fill), at most
    # FLLIPER_FORMHP_OWED_STEP_FILL_WAIT_S after the first deferral. Default ON; 0 = the step beside the fill (A/B).
    FLLIPER_FORMHP_OWED_STEP_AFTER_FILL = EnvBool(True)
    FLLIPER_FORMHP_OWED_STEP_FILL_WAIT_S = EnvFloat(3.0)
    # formhp-latte-1029 ROOM TAIL SLACK (formb176 "give 2506 MiB ... for a 4096-row chunk" -> "widens it: 64 -> 4032
    # rows (remaining 4066)" 576 -> 3520 (remaining 3553): the lent room priced the page-ceiled rest exactly, the
    # card after the grow had 34-64 MiB less than lent (GDN +54 MiB, the fill/ahead pools), the width fell one page short and
    # the 33/34-row rest ran as its own pass -- PDFLIP-VRAM-PEAK window 464 ms of TTFT): a room for the WHOLE rest is priced one
    # page wider plus FLLIPER_FORMHP_ROOM_TAIL_DRIFT_MIB. Default ON; 0 = the exact price (A/B).
    # formhp-pfgaps-1029 FORMHP-PFGAP (log only): one line per Form B host prefill pass splitting the scheduler pass before its run
    # (round tick, chunk fit, room, KV-elastic grow, re-fit, prepare_for_extend, other) + the new request's queue wait; the
    # KVELASTIC grow line gains parts=pre,plan,settle,sync1,move,publish,sync2,unmap,down,map. Default ON; 0 = quiet.
    FLLIPER_FORMHP_PFGAP = EnvBool(True)
    # formhp-f2gil-1109 (formhp_f2gil): MEASUREMENT ONLY, its own switch. How much of other_ms / tick_ms is
    # the GIL and how much is the L3 write-behind thread: FORMHP-PREFILLCLOCK gains between_host_gil_ms / _gil_share / between_host_thr (the gil
    # clock's growth over the gaps between the MoE windows + the round's thread census), FORMHP-PFGAP gains other_gil_ms (wall - on-CPU, the upper
    # bound) / gil_lo_ms (gil clock) / other_l3wb_ms (overlap of the write-behind slices with the pass) / l3wb_slice_max_ms (its error bound), and
    # FEATURE-EFFECT name=f2-gil-l3wb carries the window's shares. No behaviour, no tick, no new hook. Default ON; 0 = the lines as before.
    FLLIPER_FORMHP_F2GIL = EnvBool(True)
    # formhp-pfsockel-1108 (other_ms ~25 ms p50 of a 47 ms prefill pass, "gloo-MIN-collectives + empty ack
    # scan"): SOLO COLLECTIVE SKIP -- on the detached Form B host (a world of one) a torch.distributed all_reduce / reduce / broadcast /
    # barrier on a SINGLE-RANK gloo group is the identity; the guard answers it without entering gloo (counted, FORMHP-PFGAP collectives_n /
    # coll_skipped). Multi-rank groups still raise as before. Default ON; 0 = every call enters gloo as before.
    FLLIPER_FORMHP_SOLO_COLL_SKIP = EnvBool(True)
    # formhp-pfsockel-1108 ACK EMPTY SKIP: ``writing_check`` / ``loading_check`` (rank-local since the MIN was removed) return at once
    # when their ack queue is empty -- the same result as the scan of an empty queue (one length read instead of the scan and its
    # bookkeeping); counted on the FORMHP-PFGAP ON line. Default ON; 0 = the scan as before.
    FLLIPER_FORMHP_ACK_EMPTY_SKIP = EnvBool(True)
    # formhp-drainwait-1108 DRAIN-GPU-WAIT: the eviction tail (``UnifiedRadixCache.evict``) keeps each OPEN write-back
    # write-through-locked until its ack at the ordinary ack poll instead of finish_event.synchronize() on the scheduler thread (no
    # slot it reads is handed out before; no card edge -- review edd19ebc9 B2); a later walk that ends short joins them first (B1).
    # Form B solo host only. Default ON; 0 = the blocking drain-all as before.
    FLLIPER_FORMHP_DRAIN_GPU_WAIT = EnvBool(True)
    # PIN-STUCK: seconds after which an OPEN evict-tail pin (never acked) is named -- once per
    # ack id -- by a WARN and by pin_open_oldest_ms on the #1465 line. Meldend only, no action, gate stays DRAIN-GPU-WAIT.
    # Vorgabe 30.
    FLLIPER_FORMHP_PIN_STUCK_S = EnvFloat(30.0)
    FLLIPER_FORMHP_PFPAUSE = EnvBool(True)
    FLLIPER_FORMHP_ROOM_TAIL_SLACK = EnvBool(True)
    # formhp-roomneed-1110 (7xc4e 184343: room 6738 -> 11749 beside a need of ~6200, kept pool credited ~307 of 2872 MiB): the household is asked for the width the pass can really run
    # (the wish cut to what the room ceiling can pay), not for the wish. Default ON; 0 = the wish width as before (bisect only).
    FLLIPER_FORMHP_ROOM_RUNWIDTH = EnvBool(True)
    # formhp-roomalias-1111 (a): the household prices the room at the CHUNK-EVEN width the pass really RUNS (min(run, even)), not at the decided
    # width -- a decided 16384 above the lend pool's rows_max reads as WIDEN although the pass runs at the even width. Default ON; 0 = price the decided width as before.
    FLLIPER_FORMHP_ROOM_EVENWIDTH = EnvBool(True)
    # formhp-gszero-1110: the one-time idle audit of every 5090 slot for zero / non-finite global scales (a finding is taken out of the table and re-landed). Default ON.
    FLLIPER_FORMHP_GS_AUDIT = EnvBool(True)
    # formhp-gszero-1110: the globals guard also refuses ZERO scale words (not only non-finite). Default ON; 0 = the finite-only rule.
    FLLIPER_FORMHP_ZERO_GLOBALS_GUARD = EnvBool(True)
    # formhp-vramnext-1111 C2: the chunk fit reads the plan line SOFT at runtime; hard only the caller's hard budget (near-OOM 400 MiB + user reserve +
    # OOM step). Default ON; 0 = search against the plan line as before.
    FLLIPER_FORMHP_CHUNK_FIT_SOFT_PLAN = EnvBool(True)
    # formhp-return-after-pass-1111 C(b), prefill and decode run serially -- the whole prefill room goes back after a pass as soon
    # as a decode round runs, also between the chunks of one prompt; nothing is held over decode. Default ON.
    FLLIPER_FORMHP_RETURN_AFTER_PASS = EnvBool(True)
    # formhp-kv-stage-lean-1111: under FORMHP-KVSTREAM the stage machine
    # runs again for the QSA index keys only; grow on demand by event, the boot books the start stage only. Default ON; 0 = fixed top.
    FLLIPER_FORMHP_KV_STAGE_LEAN = EnvBool(True)
    # formhp-hostram-1111: the streamed K/V HOST copy grows with the KV stage (VMM chunks on a reserved VA) instead of standing pinned whole at boot. Default ON.
    FLLIPER_FORMHP_KV_HOST_STAGED = EnvBool(True)
    # formhp-lean-evict-1111 (formhp_kv_elastic.lean_evict_step, called from scheduler._formhp_run_full_pass beside KVFREE): the lean shrink evicts the evictable cache leaves above
    # the wanted stage on the SCHEDULER thread (never a side thread). Default ON (rule 14.10.); 0 = the shrink stays held. Read through os.environ.
    FLLIPER_FORMHP_KV_LEAN_EVICT = EnvBool(True)
    # formhp-lean-evict-1111: the budget (ms) of ONE eviction slice on the scheduler thread, a thin slice beside KVFREE.
    FLLIPER_FORMHP_KV_LEAN_EVICT_MS = EnvFloat(2.0)
    # formhp-lockcensus-1111 LOCK-OWNER-CENSUS (boot a7f886e52c: pool #full at 1.9-2.0M of 2.097M with 6-8 running requests, the rest behind lock_ref>0):
    # one line per >=30 s beside KVFREE names the locked device tokens PER OWNER CLASS (running / chunked / waiting_held / preload / write-through / load-back / parked / session / aux / unattributed).
    # One walk on the scheduler thread, Form B solo host only (srt/mem_cache/lock_owner_census.py). Vorgabe AN (rule 14.10.); 0 = no line. Read through os.environ.
    FLLIPER_FORMHP_LOCK_OWNER_CENSUS = EnvBool(True)
    # formhp-pfseatdecouple-1111: the window's put of chunk k+1+depth goes before the device collect of chunk k is finalized. Default ON.
    FLLIPER_FORMHP_PF_SEAT_DECOUPLE = EnvBool(True)
    # formhp-downpack-1111: DOWN mailbox put-seam read-back + named repair of zero/non-finite gs words. Default ON.
    FLLIPER_FORMHP_SWAP_PUT_VERIFY = EnvBool(True)
    # formhp-h2-1111: idle load-back starts its budget at the idle cap; the room gate counts the expected next-pass budget. Default ON.
    FLLIPER_FORMHP_LB_IDLE_START = EnvBool(True)
    # formhp-downgate-1110 source quarantine TTL of the swap cascade (s).
    FLLIPER_FORMHP_SWAP_SRCQ_TTL_S = EnvInt(600)
    FLLIPER_FORMHP_GIVEBACK_DRVLINE = EnvBool(True)   # formhp-7xb5-1109 (g): the give-back's budget is capped at the driver-room floor line (floor + open chunk need), not all-or-nothing
    FLLIPER_FORMHP_MAPUP_COMMIT_PRIORITY = EnvBool(True)   # formhp-7xb5-1109 V69: a return's finished map-up commits at the first safe point, not after the pipelined fill's copies
    FLLIPER_FORMHP_FILL_OWED_EVENT = EnvBool(True)   # formhp-stepwait-1110 L2: owed host rows go to the cascade's refill AT THE EVENT and the fill's steps are served at the RUN's iteration (no tick); 0 = the tick (bisect only)
    FLLIPER_FORMHP_MAPUP_WAITED_COMMIT = EnvBool(True)   # formhp-stepwait-1110 L3: a finished stage map-up a refused prefill waits for commits at the RUN's iteration, not at the next tick; 0 = the tick (bisect only)
    FLLIPER_FORMHP_ROOM_TAIL_DRIFT_MIB = EnvFloat(64.0)
    # formhp-basaltpf-1029 EVEN CHUNKS (Basalt b9f9b125 src/program/multi_gpu_plan.cpp:322 prompt_one_card_chunks + the
    # generate.cpp lend() comment "the fewest equal parts of at most this size, never a small tail"; formb183l:
    # the 32803-row prompt ran 16384 + 15296 + 1123 rows -- the greedy "largest that fits now" width shrank with the card
    # (avail 5873 -> 5586 MiB) and the 1123-row tail paid 928 ms + 251 ms gap; rep0 ran 12480 + 9728 + 10560 + 35): a request
    # whose rest exceeds the chunk that fits is read in ceil(rest / fit) EQUAL page-ceiled parts, except when the greedy tail is
    # at most FLLIPER_FORMHP_CHUNK_EVEN_TINY_ROWS rows (it rides the prefill graph buckets: 35-row tails 194-280 ms against
    # 452-928 ms for 93-1123-row eager chunks, formb183l "Prefill rank batch" / FORMHP-PREFILLCLOCK). Default ON; 0 = greedy (A/B).
    FLLIPER_FORMHP_CHUNK_EVEN = EnvBool(True)
    # qwen-uebertrag-1223 (FORMHP-CHUNK-NEED, formhp_chunk_need.py): a wide pass is priced by what the LAST ones took, each remembered with the cold experts it streamed, and the next boot begins with the
    # last boot's price. 0 = by the worst pass of the boot, for good (one bad first pass held every later prompt 4 - 5 % back, start 12b)
    FLLIPER_FORMHP_CHUNK_NEED = EnvBool(True)
    FLLIPER_FORMHP_CHUNK_EVEN_TINY_ROWS = EnvInt(256)
    # formhp-basaltpf-1029 ROOM TOP-UP (Basalt lends a prompt's buffers ONCE for its chunk, generate.cpp lend(): the layout is
    # carved from the loan, so the next chunk never shrinks): a room already lent (held > 0) grows by at most
    # FLLIPER_FORMHP_ROOM_TOPUP_MAX_MIB to keep the planned width when that saves at least one chunk (a tiny graph tail counted as
    # none) -- past the 2-chunk deadband and the full-lend balance, which price a NEW lend (formb183l "stay at 6726 MiB
    # for a 16384-row chunk (fits 15296, remaining 16419): saves 0 chunk(s) < 2"). The decode balance still applies. Default ON;
    # 0 = the deadband for every grow (A/B).
    FLLIPER_FORMHP_ROOM_TOPUP = EnvBool(True)
    FLLIPER_FORMHP_ROOM_TOPUP_MAX_MIB = EnvFloat(2048.0)
    # formhp-basaltpf-1029 ROOM FOR THE SUM (P3 finding: formb183l bs6 burst 6 x 4132 rows ran six 4.6-4.9k-row passes, 6.83 s,
    # because the room was lent for the LONGEST seatable request; the adder fills one pass with all of them up to the width):
    # the chunk room's rest is the sum of the chunked rest and the seatable, ungated waiting requests' rows, at most
    # --max-prefill-tokens, never below the longest single rest (formhp_scheduler_hooks.room_rest_sum). Default ON; 0 = max (A/B).
    FLLIPER_FORMHP_ROOM_SUM = EnvBool(True)
    # formhp-seatbundle-1108 Fix 2b (230v7m pass 243-246: rest for the sum 128/96/64 rows of 32-row prompts, room_ms 0 -- the room counted the rows unrounded while the
    # adder charges every whole-fit request page-CEILED (or, with Fix 2a, its computed rows): saved_chunks gave 1 < 2 and no lend was asked): the room's rest sum and its
    # saved-chunks test count each request in the adder's own chunk charge (formhp_scheduler_hooks.adder_chunk_rows). 0 = the uncached rows as before.
    FLLIPER_FORMHP_ROOM_SUM_ADDER_UNITS = EnvBool(True)
    # formhp-seatbundle-1108 Fix 2a (230v7m pass 242-246: five passes of reqs=1 rows=32 at a 64-row width with 5-9 waiting -- the adder charged each 32-row request a whole
    # page, 64, to rem_chunk_tokens): a request that fits WHOLE (no chunk split, no end-anchor split) charges the chunk budget its COMPUTED rows; the KV budgets
    # (rem_total / cur_rem / rem_input with page_overhead) stay page-ceiled. 0 = the page-ceiled chunk charge as before.
    FLLIPER_FORMHP_CHUNK_CHARGE_COMPUTED = EnvBool(True)
    # formhp-latte-1029 READ CREDIT BY PROBE (formb177 3fb5fc7ba: every fresh prompt is read from the store, the probe
    # answered 0 -- "#1472 READ-TRACE asked=64 readable=0 why=no-file" -- yet uncached_rows counted the read's whole span as
    # cached, so the first pass of every 4k prompt lent no room and ran 256-1152 rows ~0.5-0.8 s; the room came one pass later):
    # a store read's span counts as cached only up to the probe's claim once it answered (waited for at most
    # FLLIPER_FORMHP_ROOM_PROBE_WAIT_MS once per request). Default ON; 0 = the whole span (formb143 form) (A/B).
    FLLIPER_FORMHP_ROOM_READ_PROBE = EnvBool(True)
    # formhp-nearoom-1102 CACHE TRIM (230t, 6 NEAR-OOM on the host card, driver free 205 ... 1 MiB while CHUNK-FIT saw
    # "avail 1796 = free + cache - graph-private" unchanged): under the hard line + HEADROOM the whole-free general cache goes back
    # to the driver (empty_cache). Default ON; 0 = off (A/B). HEADROOM_MIB: measured 640-row chunk transient 440-507 MiB.
    FLLIPER_FORMHP_CHUNK_CACHE_TRIM = EnvBool(True)
    FLLIPER_FORMHP_CHUNK_CACHE_TRIM_HEADROOM_MIB = EnvFloat(512.0)
    # formhp-c1streams-1104 (D1 C1): FORMHP-CHUNK-FIT STREAMS -- the general allocator cache per stream (own pass stream vs the rest, whole / split,
    # streams that grew), one segment walk every PERIOD_S (no device sync; stats_us on the line). Default ON; 0 = off; PERIOD_S <= 0 = off.
    FLLIPER_FORMHP_CHUNK_STREAMS = EnvBool(True)
    FLLIPER_FORMHP_CHUNK_STREAMS_PERIOD_S = EnvFloat(5.0)
    # formhp-c1fix-1104 (D1 C1): a general-pool pass whose width relies on cache counts only what its stream can take -- the other streams'
    # whole-free cache is trimmed to the driver first (width kept), else taken out of avail. Default ON; 0 = every stream's cache as before.
    FLLIPER_FORMHP_CHUNK_STREAMS_FIX = EnvBool(True)
    # formhp-om1-1113 (BC1B5 164531 / 161217: both died in the PFGRAPH bucket-96 replay with the graph / tag pools 192 MiB above the record the fit subtracted):
    # the graph-private term of the fit is max(last PDFLIP-GRAPH-POOL record, the live graph / tag free of the stream census, kept pools left out).
    # Default ON; 0 = the record alone. MAX_AGE_S = how old the census may be.
    FLLIPER_FORMHP_CHUNK_FIT_LIVE_GRAPH_MAX = EnvBool(True)
    FLLIPER_FORMHP_CHUNK_FIT_LIVE_GRAPH_MAX_AGE_S = EnvFloat(10.0)
    # formhp-om1-1113: a driver cuMemCreate OOM (tms_set_spans rc=2) raises the card's OOM step like a torch OOM (the torch observer cannot see it). Default ON.
    FLLIPER_FORMHP_VRAMLEDGER_DRIVER_OOM = EnvBool(True)
    # formhp-peerdeadlock-1103 (230be: both peers PEER-DEAD after the peer swap thread's empty_cache -> cudaFree hung beside the prearmed round):
    # on a Form B peer process the swap staging never trims, plans to the plan line and gets 0 beside a prefill round. Default ON; 0 = as before.
    FLLIPER_FORMHP_SWAP_PEER_SIDE_RULES = EnvBool(True)
    # formhp-verifyfit-1104 (230bh card 0 NEAR-OOM in decode: the per-expert DOWN read-back of e1fix v5a held 2 x k x eb for the whole unit, ~280 MiB
    # per seat on two parallel lanes): the read-back runs in pieces the swap staging room pays; every expert is still checked. Default ON.
    FLLIPER_FORMHP_SWAP_VERIFY_FIT = EnvBool(True)
    # slotquar-1104 (230bm: nine SCALE-NONFINITE drops on the same two 3080 spare slots, then FORMHP-SWAP DISABLED): the slots of a drop leave the
    # spare pick for the rest of the boot, the disable limit counts only drops with a new slot. Default ON; 0 = as before.
    FLLIPER_FORMHP_SWAP_SLOT_QUARANTINE = EnvBool(True)
    # formhp-chunkhold-1104 (230bh: the CHUNK-FIT hold of the last pass stayed booked through ~2 min of decode and hid as much UNBOOKED): an extend pass's
    # hold leaves the ledger at the pass end on every exit (its peak read first, the persistent K/V staging booked on its own). Default ON; 0 = as before.
    FLLIPER_FORMHP_CHUNK_HOLD_DROP = EnvBool(True)
    # formhp-overbook-1107 (230v7d 36c5913ee: NEAR-OOM 309/291 MiB free and a torch OOM 44 MiB with 1 MiB free on the 5090, booked 36928 / 33983 /
    # 40446 MiB over the card's 32607): the chunk room's give-back step taken in handback_pre_run keeps the price of the extend batch in hand free (chunk_need), the
    # pass's CHUNK-FIT hold is rebooked to the rows that run, and the hold of a chunk the room was lent for but that never ran is released at the give-back. Default ON; 0 = as before.
    FLLIPER_FORMHP_GIVEBACK_PASS_NEED = EnvBool(True)
    # formhp-overbook-1107: the OOM steps an image without the fix raised for the overbooked prefill go
    # back to their pre-raise value at the first arming of an image that carries the fix (VRAM ledger OOM_FIX_ID). Default ON; 0 = the stepwise lowering only.
    FLLIPER_FORMHP_VRAMLEDGER_OOM_FIX_RESET = EnvBool(True)
    # formhp-a0-allocsync-1104 (review 3b, 230bo: prep_ms=7993.4 in one prepare_for_extend, py-spy on the scalar slot write of the
    # mamba allocator behind the walk's own D2H chain): Form B gets the allocator's existing index_fill_ path through its OWN switch (same bits in the
    # ledger, no blocking scalar H2D). Only MambaSlotAllocator reads it; cache_path_nosync_on's other sites keep their group switches. Default ON; 0 = the blocking write again.
    FLLIPER_FORMHP_ALLOC_NOSYNC = EnvBool(True)
    # nemochonk-1224 (FORMHP-PREPARE-NOSYNC): preparing the next piece of a prompt waits for no stream -- the mapping's row list and the tracked states' three lists go over pinned memory (the way P-NOSYNC
    # built for group P), the track slots of a request are read from the card once. The schedule stream stands behind the running forward (_apply_war_barrier), so each of these waits held the scheduler until
    # the pass had ended. Default ON; 0 = the blocking copies and the read at every piece, as before.
    FLLIPER_FORMHP_PREPARE_NOSYNC = EnvBool(True)
    # formhp-alloc-door-1112: the paged allocator's range door (running min/max of the page ids handed out and the indices freed, read one stats line late). 0 = off (no GPU op).
    FLLIPER_ALLOC_DOOR = EnvBool(True)
    # v100-1224 FORMHP-FREE-SEGMENT (allocator/paged.free_segment, after SGLang #32701): a tree node's rows go back to the K/V pool without asking the card how many pages they are. The scheduler
    # waited for that number once a leaf while it made room for the next piece of a long prompt (6 to 14 ms of a pause). 0 = as before; also in the switch file. On once a card has shown it;
    # only where the planner's stream is known (paged.segment_ordered): that wait also kept rows cleared on another stream from being read after their memory had a new owner.
    FLLIPER_FORMHP_FREE_SEGMENT = EnvBool(False)
    # FORMHP-KV-FEW-PIECES (allocator/paged.few_pieces_first): an order of pages comes off the free list in the fewest pieces -- the smallest free stretch that holds it whole, else the
    # longest first -- and not off the front of a list nobody sorts, where the leaves given up last lie. A prompt's keys and values then lie in few stretches of the host copy, which is what the
    # loads that run ahead of its attention need. Placement only. 0 = as before; also in the switch file.
    FLLIPER_FORMHP_KV_FEW_PIECES = EnvBool(True)
    # formhp-sc-syncs-1104 (plan v8 S-c, review 3b (c)): the row check's int(rows.max())/int(rows.min()) on every HiCache write()/load() with KV
    # rows takes its existing P/D branch (deferred device bound check, identity rows only) through this OWN switch. v2 (review sc-hw1-1104 MUSS-2):
    # only HiCacheController._refuse_unaddressable_kv_rows reads it; move_indices keeps its .cpu() in Form B. Default ON; 0 = the blocking host read again.
    FLLIPER_FORMHP_CACHE_NOSYNC = EnvBool(True)
    # formhp-peerreserved-1103: the peer's prefill price = max(allocated peak, MEASURED driver-free drop of the round). Default ON; 0 = allocated.
    FLLIPER_FORMHP_PEER_VRAM_PRICE_RESERVED = EnvBool(True)
    # formhp-peerroom-1104 (package C; 230bl 212 peer_cap refusals, the peer priced 0.17 MiB per chunk row against ~0.035 physics): the peer price is
    # a + ring_cap x staging + b x min(rows, sub-chunk knee) -- both terms of a peer round saturate -- and the peer sizes its cold ring to the room left
    # beside a full sub-chunk above the plan line (ST_CAP), so the staging never narrows a chunk. Default ON; 0 = the linear price (bisect only).
    FLLIPER_FORMHP_PEER_ROOM = EnvBool(True)
    # formhp-a3width-1110 (b): a peer's chunk width is planned to the plan line, but the plan line is SOFT at run time: when the plan line does
    # not carry the whole width and the hard line (near-OOM 400 + user reserve) carries more, the hard line serves (A3 boot 154037: peer2 held to 64 rows for a
    # 1.5 M-token prefill by a 4 MiB budget over the plan line). Default ON; 0 = the plan-first arithmetic of formhp-peervram-1102 (bisect only).
    FLLIPER_FORMHP_PEER_SOFT_PLAN = EnvBool(True)
    # qwen-uebertrag-1223: a partner card over its hard line with a full sub-chunk narrows a pass only as far as the pass's own rows make room: the widest one whose rows leave half of what they take free,
    # said aloud; and its peer room is asked for what the pass lacks above the HARD line, not above the 1-GB plan line. Default ON; 0 = 64 rows / the plan line, as before.
    FLLIPER_FORMHP_PEER_SHORT_HALF = EnvBool(True)
    FLLIPER_FORMHP_PEER_ROOM_HARD_LINE = EnvBool(True)
    # formhp-peerdeadlock-1103 (review S4): PeerPrefillClock.end waits for its own stream, not the device (lane D's prearmed round). Default ON.
    FLLIPER_FORMHP_PEER_PFCLOCK_STREAM_SYNC = EnvBool(True)
    # formhp-peernearoom-1103: a peer death (hang / kill / OOM error, not the host's shutdown) <= 15 s after the NEAR-OOM the peer stamped on its board
    # row raises THAT card's OOM step one 128-256 MiB step and marks the boot an OOM boot (the rule 24.10. OOM strategy). Default ON; 0 = named only.
    FLLIPER_FORMHP_VRAMLEDGER_NEAR_DEATH_STEP = EnvBool(True)
    # formhp-ledgerlive-1110 (V159): the host ledger books the seat-scaled posts (the K/V ring + the GDN hot zone of the seat pairs) by the seat pairs that are
    # MAPPED, not by the configured seat cap (7xc3c: 8 seats booked, <= 7 ever live, over-booked -2397 MiB at serve). Default ON; 0 = booked at the cap as before.
    FLLIPER_FORMHP_VRAMLEDGER_SEAT_LIVE = EnvBool(True)
    # formhp-sideread-1102 SIDE-READ BOOK (stage 1b-S runs a chunk and a decode round at once; 230t round transient p50 122 / p90 423 /
    # max 1272 MiB was unbooked in CHUNK-FIT): the measured rolling p90 of the round windows' transient is booked into the chunk fit
    # while a read runs (or is about to run) beside the seats; unmeasured the side read waits (stage 1). Default ON; 0 = off (A/B).
    FLLIPER_FORMHP_SIDE_ROUND_BOOK = EnvBool(True)
    FLLIPER_FORMHP_ROOM_PROBE_WAIT_MS = EnvFloat(30.0)
    # formhp-latte-1029 ADAPTIVE LEND (formb176: every 8k-32k rest lent 3897 MiB = the 0.25 arena cap, widths 6.4k-8.8k
    # rows, 32k in 6 passes; Basalt serve/loans.cpp plan_lend lends up to kAutoLendPct 85 % of the expert cache, keeping 128
    # slots): the room's cap is priced -- the chunk count whose prefill line ms + lent MiB x measured cost per MiB (grow,
    # hand-back, the decode's extra cold share after the prefill) is cheapest, under a ceiling of FLLIPER_FORMHP_ROOM_LEND_PCT %
    # of the boot arena keeping FLLIPER_FORMHP_ROOM_KEEP_SLOTS slots per layer; never below the old 0.25 cap. Default ON; 0 = the
    # 0.25 cap (A/B).
    FLLIPER_FORMHP_ROOM_ADAPTIVE_CAP = EnvBool(True)
    FLLIPER_FORMHP_ROOM_LEND_PCT = EnvFloat(85.0)
    FLLIPER_FORMHP_ROOM_KEEP_SLOTS = EnvFloat(8.0)
    # seed until a lend is measured: formb176 32k lends (grow 129-149 ms, shrink ~70 ms, fill ~20 ms, 0.32 x hand-back
    # ~900 ms) for 3897 MiB = 0.13-0.15 ms per lent MiB
    FLLIPER_FORMHP_ROOM_COST_MS_PER_MIB = EnvFloat(0.15)
    # formhp-roomholdwin-1101 HOLD-WINDOW COLD COST (boot 230o 19:14-20:23: 53 lends, each passing its own one-shot gate while the
    # arena's cold share grew to 4.6x the no-lend level and stayed there): the lend balance prices the extra cold share over the
    # WHOLE hold window (hand-back ms + the miss-held rounds at the measured round length, all measured values), not once per
    # chunk; the hold term reads its own after-refill cold class (disjoint from the one-shot's hand-back window, no double count);
    # a stale cost names its return path once. formhp-roomkeep-1103 (strand 4, merged; review delta review): no decode branch of its
    # own (the decode facts reach the room through decode_live and the measured DECODE BALANCE) and no width gain on the savings
    # side (it counted the fixed part twice). Default ON (rule 14.10.); 0 = the one-shot balance alone (Notaus).
    FLLIPER_FORMHP_ROOM_HOLD_COST = EnvBool(True)
    # formhp-holdprice-1108 HOLD ROUND PRICE = THE EFFECTIVE DECODE ROUND (230v7n: the lend window's wall clock over its 1-2
    # decode rounds priced a round at 5524 -> 5958 -> 4358 ms against 20-50 ms real rounds; zero-round lends never re-measured it and
    # it refused 706 lends for the rest of the boot, prefill fell to three-digit tok/s): the round length of the hold term AND the
    # bound of the one-shot's hand-back cold term come from FORMHP-DSTEP's effective round (merge_tor's eff, idle + prefill out),
    # the window figure is a fallback only (>= 8 decode rounds, expires on its own clock). Default ON; 0 = the window figure as
    # before (bisect only).
    FLLIPER_FORMHP_ROOM_HOLD_ROUND_EFF = EnvBool(True)
    # formhp-vramhaus-1108 FORMHP-VRAMHAUS: ONE VRAM household per card decides the
    # prefill room (room = measured need - free above the plan line - the held pass pool's measured free bytes, signed) and its return at the pass
    # end (stands only until the next scheduler event and only for an admitted next pass; a decode batch / an event without a pass gives it back).
    # In this mode Paket-S hold, Pass-Hold, linger, LONGREST (ceiling lend + episode hold), the lend / decode balances and the packed pool credit
    # are bypassed. Default ON; 0 = the old deciders as before.
    FLLIPER_FORMHP_VRAMHAUS = EnvBool(True)
    # formhp-vramhaus-1108 S5a (PF2b needs the household on the 3080s): households for the partner cards in the HOST process,
    # mirrored from the peer board (free + trimmable, published at every peer round start), asked by PF2b's stage booking; lending of peer expert rows
    # stays off until S5b unmaps them. Default ON; 0 = formhp_vram_haus.get(card != 0) is None as before.
    FLLIPER_FORMHP_VRAMHAUS_PEER = EnvBool(True)
    # formhp-vramboss-1109 HAUPTVERTEILER: ONE decider with ONE lock for every card's VRAM (the
    # per-card households are its accounts); its global decisions -- relocation target order by measured price, PF2b stages of all cards in one booking,
    # every card's standing room back in one decision. Default ON; 0 = a lock per card, no global decision (the per-card rules are the same).
    FLLIPER_FORMHP_VRAMBOSS = EnvBool(True)
    # formhp-vramboss-1109 EFF-GUARD: a decode batch inside an open prefill episode
    # gives the standing room back once the measured effective round beside a lent room (DSTEP windows) is worse than without one. Default ON; 0 = episode rule.
    FLLIPER_FORMHP_VRAMBOSS_EFFGUARD = EnvBool(True)
    # formhp-vramboss-s4-1109 S4a WIDTH: a pass must fit on EVERY card -- the 5090 lends only for the width the
    # narrowest peer (3080) carries, min(target, peer width), not for a width the peer cuts anyway (230bl: 212 peer cuts). Default ON; 0 = the 5090 prices the target as before.
    FLLIPER_FORMHP_VRAMBOSS_WIDTH = EnvBool(True)
    # formhp-vramboss-s4-1109 S4b TICK: the 5090's episode rule (episode open / decode batch / pass end) lives in the Hauptverteiler (``tick``); the hook only gathers
    # the facts. With it ON an episode's end also returns the peer rooms of the running episode in the SAME decision (S4d fills them). Default ON; 0 = the same rule
    # without the cross-card return.
    FLLIPER_FORMHP_VRAMBOSS_TICK = EnvBool(True)
    # formhp-vramboss-s4-1109 S4c/d PEER ROOM: the Hauptverteiler may decide a prefill room on a 3080 peer (the expert tails above the peer's rows -> a pool for the
    # sub-chunk transient) when the measured pass gain beats the measured price (relocation out + back + cold decode). Needs the mechanism of S4d. Default ON;
    # 0 = the 5090 is priced at the narrowest peer's width (S4a) and nothing lends on a peer.
    FLLIPER_FORMHP_VRAMBOSS_PEER_ROOM = EnvBool(True)
    # formhp-vramboss-s4d-1109 D3 PEER BACK: after the RETURN's ack the CPU victims of a peer room (3080 tail) return into the freed tail homes as a one-way DOWN job
    # (CPU -> the 3080); the V100 victims stay on their GPU (no V100 -> 3080 path). Default ON; 0 = the CPU victims stay until the ring / the pair rule swap them by heat.
    FLLIPER_FORMHP_VRAMBOSS_PEER_BACK = EnvBool(True)
    # formhp-vramboss-s4d-1109 D2: the tail's per-layer minimum range (MiB) until the peer's largest single allocation (``fhpr_maxreq`` in its FORMHP-PEER-ROWS line / FE
    # peer-rows ``maxreq_mib``) is read off a boot: the first extension of a layer is at least this, so the biggest allocation of a round fits into ONE range.
    FLLIPER_FORMHP_VRAMBOSS_PEER_MIN_RANGE_MIB = EnvInt(256)
    # formhp-vramboss-s4d-1109 TEST ONLY (device test, <= 15 min, no load test): > 0 forces a peer room of this many MiB on card 1 at the first prefill with a rest >= 8192
    # rows (the cost verdict bypassed, the mechanism the same). 0 = off (default).
    FLLIPER_FORMHP_VRAMBOSS_PEER_ROOM_FORCE_MIB = EnvInt(0)
    # formhp-vramhaus-1108 S2 WAIT (Notweg): the physical wait of a refused room (the prefill held back over the landing bell). Default ON;
    # 0 = haus_room_wait never holds (the narrow pass runs as before S2), the rest of the household stays.
    FLLIPER_FORMHP_VRAMHAUS_WAIT = EnvBool(True)
    # formhp-vramhaus-1108 EPISODE: while a prefill waits the room stands across decode rounds (no return + re-lend per pass); it goes
    # back at the episode's end or after the measured return + re-lend price without a pass. Default ON; 0 = the one-event rule of S1.
    FLLIPER_FORMHP_VRAMHAUS_EPISODE = EnvBool(True)
    # formhp-roomoom-1110 (7xc4d d15fc67a6, OOM of the 5090): a room lend's victims are DISCARDED to their existing CPU / partner copy at once
    # -- the prefill does not wait for a copy over the lane first; the hottest come back in the background. Default ON;
    # 0 = the lane hold of formhp-lendnocpu-1108 (copy first, then free), the bisect path.
    FLLIPER_FORMHP_ROOM_DISCARD = EnvBool(True)
    # formhp-roomoom-1110 (V215-A): the bound of the mamba COW copy's intermediate, MiB (default 8; 0 = the old single gather ``temporal[:, dst] = temporal[:, src]``, 108 MiB at 7xc4d).
    FLLIPER_FORMHP_COW_CHUNK_MIB = EnvFloat(8.0)
    # formhp-roomoom-1110: the longest the household holds a pass whose NARROW width does not fit the card now (avail < its price) instead of running it into the OOM
    # (7xc4d: 64 rows, need 585 MiB, avail 0 MiB, driver-free 27 MiB). Bounded: after it the pass runs as before (a hold never stops the prefill for good). ms; 0 = off.
    FLLIPER_FORMHP_VRAMHAUS_PHYS_HOLD_MS = EnvFloat(3000.0)
    # formhp-roomoom-1110 (c): the L3-STATE-FINITE device check is an OPTIONAL scratch (a 64 MiB gather slab): it arms only when the card keeps the near-OOM line (400 MiB +
    # the user reserve) beside it; else the writer's host check decides (never unchecked). Default ON.
    FLLIPER_FORMHP_STATE_FINITE_VRAM_GUARD = EnvBool(True)
    # formhp-haus3080-1109 EPISODE-DECODE (230v7x6: a 10441 MiB room the last grant had cut to 4272 stood beside 6 decoding seats, cold ratio
    # 15x): a decode batch beside a standing episode room ABOVE the last pass_start's grant ends the episode -- the surplus goes back to the
    # decode. Default ON; 0 = the episode keeps any room across decode batches as before.
    FLLIPER_FORMHP_VRAMHAUS_EPISODE_DECODE = EnvBool(True)
    FLLIPER_FORMHP_VRAMHAUS_DECODE_RETURN = EnvBool(True)   # formhp-7xb5-1109 F5: no room above the decode's need stands before a decode round
    # formhp-f5bedarf-1110 F5-1 (7xc3c: target/need p50 2.11, 52 % of the lent MiB over the need -- the pass start added the need to a room that STANDS and whose
    # bytes are already taken in NVML free): a STANDING room is sized NET (target = need - free above the plan line - pool); the surplus goes back through the
    # existing "surplus back" branch. Default ON; 0 = the old formula (room + need - free - pool).
    FLLIPER_FORMHP_HAUS_ROOM_NET = EnvBool(True)
    # formhp-f5bedarf-1110 F5-2: the pass end that leaves the room STANDING trims it to the last net target (the rest goes back, the stand and the open chain stay).
    # Default ON; 0 = the whole room stands as before.
    FLLIPER_FORMHP_HAUS_STAND_TRIM = EnvBool(True)
    # formhp-haus3080-1109 PF2B-REGIONS-REBOOK: the PF2b stage regions' ledger booking follows what boot_open really opened on this rank (0 when the
    # regions did not open: 230v7x6 booked 2146 MiB on the 5090 / 1058 on each 3080 for regions that failed to open -> SELFTEST over-booked -2279 / -1363,
    # CHUNK-FIT "physical room 173 / 10 MiB" while 3088 MiB were free). Default ON; 0 = the plan's booking stands as before.
    FLLIPER_FORMHP_PF2B_REGIONS_REBOOK = EnvBool(True)
    # formhp-vramhaus-1108 S5b-P: a 3080's field tails emptied by PF2b's place swap become that peer's stage pool (MemPool over a pluggable
    # allocator, formhp_peer_rows) by an acked ROWS record -- never unmapped (the born arena is BAR1-exported into the 5090). Default ON; 0 = nothing registered,
    # every ROWS of this tier refused, the household lends nothing on a peer.
    FLLIPER_FORMHP_PEER_ROWS = EnvBool(True)
    # formhp-peerrows-merge-1130 (432, read by formhp_peer_rows through os.environ): the field tails of a layer lent WHOLE are one contiguous pool range (the fields
    # of one allocation follow each other 4-KiB aligned). Measured Z1E59 30.11.: the K buffer of a QSA layer at 524k tokens (266 MiB) fitted no single field
    # (largest ~239 MiB) although 13 whole layers (~359 MiB each) were lent. 0 = per field as before.
    FLLIPER_FORMHP_PEER_ROWS_MERGE = EnvBool(True)
    # formhp-born-adjacent-1201 (438, both read through os.environ): a 3080's layer arenas are asked to lie back to back in the address space
    # (formhp_swap_direct._default_born_alloc: cuMemAddressReserve with the previous arena's end as the asked address; every layer keeps its own handle),
    # and two neighbouring layers lent whole are ONE range of the stage pool (formhp_peer_rows.tail_ranges). Needed above ~716k token rows: the K buffer
    # of a QSA layer is 410 MiB at 786k and 543 MiB at 1M, the largest whole layer 380-401 MiB. 0 = as before.
    FLLIPER_FORMHP_BORN_ADJACENT = EnvBool(True)
    # formhp-born-region-1201 (440, read through os.environ): GiB of ADDRESSES (no memory) reserved per 3080 at the first layer arena; every arena is mapped
    # into it right behind the previous one. Z1E67: the asked address alone ((438)) was followed for 1-2 of 47 neighbours. 0 = own addresses as before.
    FLLIPER_FORMHP_BORN_REGION_GIB = EnvFloat(32.0)
    FLLIPER_FORMHP_PEER_ROWS_MERGE_LAYERS = EnvBool(True)
    # formhp-yarn-deadpath-1201 (433, read by formhp_rope_deadpath through os.environ): at a YaRN stage crossing the session's old path (keys with the old
    # rotation) is evicted FIRST and without a backup. Measured Z1E60: it stayed as the most recently used cache, PF2b's 245 760-token extends found no room,
    # the KV stage grew 589 824 -> 851 968 and further grows failed on pinned host RAM (6 x), "Prefill out of memory" 3 x. 0 = LRU order + write-back as before.
    FLLIPER_FORMHP_YARN_DEAD_PATH = EnvBool(True)
    # formhp-pf2b-stagerope-1201 (434, read by layers/attention/qsa/qsa_indexer through os.environ): the QSA indexer of a PF2b stage layer does not grow the
    # stage's RoPE cache by the pass's device maximum -- the stage filled it at ARM. Measured Z1E60 / Z1E61: once per episode and 3080 "VRAMLEDGER OOM ...
    # tried 642 MiB" (2 629 632 rows x 256 B = the whole staged table) with 71-179 MiB free. 0 = the read and the growth as before.
    FLLIPER_FORMHP_PF2B_STAGE_ROPE_NOGROW = EnvBool(True)
    # formhp-pf2b-ropewindow-1201 (441, read by formhp_pf2b_stagesvc through os.environ): a PF2b stage of a staged-YaRN stage >= 2 builds its RoPE table
    # for the rows of the episode only (max_ctx + 1 rows in the stage pool, read without the offset) instead of filling the worker's lazy table from row 0
    # (576 MiB at stage 4; Z1E68: 3080b died with a raw CUDA out-of-memory error in the first pass, the server went down). 0 = as before.
    FLLIPER_FORMHP_PF2B_STAGE_ROPE_WINDOW = EnvBool(True)
    # (441, read by formhp_pf2b_stagesvc through os.environ, meant for the switch file) a TEST's stage pass failure: "<card>#<valid until, epoch seconds>"
    # -- the named card's next stage pass raises once (the pass-fail path of (166) / (166d) run on the device without a real out-of-memory error).
    FLLIPER_FORMHP_PF2B_PASS_FAIL_INJECT = EnvStr("")
    # formhp-pf2b-passfail-1124 (166) / (166d), DEFAULT ON since (442) (read by formhp_pf2b_stagesvc through os.environ): a stage card whose pass
    # FAILED (an out-of-memory error of a 3080 in a pass: Z1C72, Z1C79, Z1E68) ends the EPISODE by name and serves on -- the host reads its FAILED
    # verdict and aborts the request; before, the rank left and the whole server stopped. Run on the device Z1E69 01.12. 0 = as before.
    FLLIPER_FORMHP_PF2B_PASS_FAIL_KEEPS_MEMBER = EnvBool(True)
    # formhp-pf2b-othershold-progress-1201 (443, read by formhp_pf2b_exec through os.environ): the bound of (291) -- other requests wait behind a
    # PF2b attempt at most FLLIPER_FORMHP_PF2B_OTHERS_HOLD_MAX_S (120 s) -- counts from the attempt's LAST host forward event, not from its start;
    # the whole hold ends after _TOTAL_S. Z1E69 01.12.: a 1 008 559-token episode was ended after 181 s by a 40-token request of another
    # client ("OTHERS-HOLD ends ... longer than 120 s", "END reason=break: more than 1 requests in the episode"): 459 s instead of ~290 s.
    FLLIPER_FORMHP_PF2B_OTHERS_HOLD_PROGRESS = EnvBool(True)
    FLLIPER_FORMHP_PF2B_OTHERS_HOLD_TOTAL_S = EnvFloat(1800.0)
    # formhp-pf2b-mappin-1201 (444, read by formhp_pf2b_exec through os.environ): the host's registration of a peer region that fails for HOST memory
    # ("peer regions not mapped: Bar1Unavailable: cudaHostRegister -> cudaError 2", Z1E71 01.12.: two 786k prefills went today's way, 309 s
    # instead of 219) is repeated after the host account's givers were asked for _ROOM_MIB (up to 4 tries, 5 s in all). 0 = refused at once, as before.
    FLLIPER_FORMHP_PF2B_MAP_PIN_RETRY = EnvBool(True)
    # formhp-pf2b-lendopen-bound-1201 (446, read by formhp_pf2b_exec through os.environ): seconds a PF2b attempt may stand in phase lendopen while the
    # 5090's household does not cover its region (Z1E72 01.12.: 368 s, 148 asks "warte=victims-moved", today's path beside it 60 s slower);
    # then it ends by name and today's path takes its full room. 0 = no bound, as before.
    FLLIPER_FORMHP_PF2B_LENDOPEN_MAX_S = EnvFloat(15.0)
    # formhp-pf2b-verdictwatch-1201 (449): the host reads the stage cards' FAILED verdict beside its pass (0 = behind the collects only)
    FLLIPER_FORMHP_PF2B_VERDICT_WATCH = EnvBool(True)
    FLLIPER_FORMHP_PF2B_VERDICT_WATCH_STEP_MS = EnvFloat(50.0)
    # formhp-pf2b-abortcheckpoint-1201 (450, read through os.environ): a V100 stage's abort word is set at the checkpoint that sees the host's ABORT
    # inside a pass, not only by the close thread (Z1E78: the close thread stood 29.8 s in front of it). 0 = as before.
    FLLIPER_FORMHP_PF2B_ABORT_AT_CHECKPOINT = EnvBool(True)
    # formhp-pf2b-keptlate-1201 (451, read through os.environ): the regions every card keeps for a FAILED episode are freed once every rank
    # has written the STOP of a later episode (Z1E79: two kept regions left the 3080a 443 MiB, today's path ran 64-row passes,
    # 130 tokens/s). 0 = kept for the rest of the boot, as before.
    FLLIPER_FORMHP_PF2B_KEPT_LATE_RELEASE = EnvBool(True)
    # formhp-pagedpeelwait-1201 (452, read through os.environ): ms a failed paged extend peels again (every 10 ms) before the KV elastic's
    # relief grows the pinned host KV (Z1E77 / Z1E80: the pass after the refused grow found 159 360 tokens payable in the same second).
    # 0 = the relief at once, as before.
    FLLIPER_FORMHP_PAGED_PEEL_WAIT_MS = EnvFloat(300.0)
    # formhp-pf2b-v100padshape-1201 (447, read through os.environ): (a) a V100 stage spec lists graph shapes for one request MORE than its request
    # slots (a padded block = its requests + one scratch segment), so the boot pools can be sized for ONE request of the full length
    # (FLLIPER_FORMHP_PF2B_FIXED_REQS=1, _FIXED_PREFIX=1048576: five cards above 270 336 tokens); (b) when the planner finds no stage plan with a
    # boot-captured V100 in its pool, the plan without a V100 stage is taken. 0 = as before.
    FLLIPER_FORMHP_PF2B_V100_PAD_SHAPE = EnvBool(True)
    FLLIPER_FORMHP_PF2B_NO_CUT_WITHOUT_V100 = EnvBool(True)
    # (447c) the planner charges the 5090's room only with the 3080s' displaced experts; a V100's lent rows stand in its own form copies. Z1E75:
    # 783 MiB of v100a on top of 2 x 5901 MiB made the five-card cut "no cut fits" at 524k (limit 12 396). 0 = every lending card.
    FLLIPER_FORMHP_PF2B_V100_SWAP_NOT_HOST = EnvBool(True)
    FLLIPER_FORMHP_PF2B_MAP_PIN_ROOM_MIB = EnvInt(2048)
    # (444, meant for the switch file) a TEST's failed registration: "<valid until, epoch seconds>" -- the next episode's first map raises that error once.
    FLLIPER_FORMHP_PF2B_MAP_PIN_INJECT = EnvStr("")
    # formhp-oomstack-1201 (435, read by formhp_vram_ledger through os.environ): one line with the allocation's Python call path beside each VRAMLEDGER OOM
    # line (at most 12 per boot and process, a size named twice is not named again). 0 = off.
    FLLIPER_FORMHP_VRAM_OOM_STACK = EnvBool(True)
    # formhp-vramboss-s4d-1109 D0b (7xa 230v7x6-class boot ``boot_..._696afd4447_1109_134956``: "FORMHP-PEERCOLD off ... the CPU tier holds no shared row", KONTO card=1/2
    # "frei=0 (-, alt)" for the whole boot): the peers' VRAM figures (free / trimmable / price line / pool) lived ONLY on the cold share's board, so a boot without a
    # cold share never published them. With it ON that boot opens a board-only share (no expert region, inactive) the peers publish on and the host reads
    # (formhp_peer_vram attach_host / attach_peer). Default ON; 0 = the 7xa state (no peer figure without a cold share).
    FLLIPER_FORMHP_PEER_VRAM_BOARD = EnvBool(True)
    # formhp-vramhaus-1108 V100 HOUSEHOLD: the V100 cards' households in the host process, mirrored from the peer's board slot word 7
    # (free / swap room / PF2b stage, written by the peer's heartbeat thread). Default ON; 0 = get(v100 card) is None, the peer writes no word.
    FLLIPER_FORMHP_VRAMHAUS_V100 = EnvBool(True)
    # formhp-v100vramask-1110 (M1 VRAM-ASK): the V100 seat answers the host's ask with a FRESH NVML measurement of its card
    # (abstract unix socket, one blocking peer thread, host deadline 20 ms, fallback = board word 7 with the heartbeat age check). Default ON; 0 = no socket on the peer, no
    # ask_sock in the join reply, the host keeps the board word (the peer reads the same variable).
    FLLIPER_FORMHP_V100_VRAMASK = EnvBool(True)
    # v100-1225 (formhp_v100_bytes): seconds in which a V100 holds the bytes of every expert at home on it against his record, one home at a time; 0 = none; 60 in the switch file = the whole card in a minute
    FLLIPER_FORMHP_V100_BYTES_S = EnvStr("7200")
    FLLIPER_FORMHP_PF2B_FRESH_BOOKING_ASK = EnvBool(True)   # formhp-pf2bfresh-1113: the booking asks every V100 stage card FRESH (default ON; 0 = the planning event's reading with the age limit only)
    # formhp-pf2brun-b5-1113 (forced PF2b test, read by formhp_pf2b_gate through os.environ, registered here so the defaults are in ONE place): the first N episodes of >= MIN_TOKENS rows run as PF2b whatever
    # the planner says, the first THREE_FIRST of them with 5090 + 3080a + 3080b only; CARDS (comma list, must hold the 5090) wins over both; EFFECT = FEATURE-EFFECT pf2b-forced-run (Soll: >= 1 RAN, share >= 0.5)
    FLLIPER_FORMHP_PF2B_FORCE_FIRST_N = EnvInt(6)
    # formhp-pf2b-forcelapse-1130 (409, read by formhp_pf2b_switches through os.environ): a FORCE_FIRST_N > 0 named by the switch FILE is a test's force and ends by itself -- written
    # before the process started (another boot's), older than TTL_S (0 = no limit), or past the file's own "valid_until"; it then counts as 0. LAPSE=0 = a force stands as long as the file names it.
    FLLIPER_FORMHP_PF2B_SWITCH_FORCE_LAPSE = EnvBool(True)
    FLLIPER_FORMHP_PF2B_SWITCH_FORCE_TTL_S = EnvFloat(1800.0)
    # formhp-pf2b-denseowed-surplus-1130 (410): the dense weights the 5090 released for a PF2b episode are booked in the Hauptverteiler's surplus measurement (formhp_chunk_fit.measure_event_avail):
    # no surplus event hands their bytes to the experts / a seat while they are owed. 0 = only the room's give-back leaves them ((74)).
    FLLIPER_FORMHP_PF2B_DENSE_OWED_SURPLUS = EnvBool(True)
    # formhp-pf2b-yarnstage4-1130 (406, read by formhp_pf2b_stages / formhp_pf2b_qsa through os.environ): a V100 stage computes its QSA layers for a staged-YaRN stage >= 2 with the host's
    # angles of that stage (sent in the ARM, cells -17 / -18). 0 = a V100 gets no QSA layer in a stage >= 2 (the plan of (403)). The stage's row limit is the start chain's
    # FLLIPER_FORMHP_PF2B_STAGE_TOKENS (chain g25zr38ky: 327680).
    FLLIPER_FORMHP_PF2B_V100_YARN = EnvBool(True)
    # formhp-image-refs-1130 (414, read by formhp_image_route through os.environ): the reference images one /v1/images/edits request may carry. 2 = measured
    # (15 124 MiB on the 5090 with the image part's two sections one after the other); 3 is the image part's extrapolation (18 756).
    FLLIPER_FORMHP_IMAGE_MAX_REFS = EnvInt(2)
    # formhp-vram-yield-1130 (416, read by formhp_vram_yield through os.environ; default ON): POST /vram/yield {card, mib}
    # gives a card's VRAM to another user of the card and pauses the text server until POST /vram/resume -- no deadline.
    # 0 = every yield is refused by name.
    FLLIPER_FORMHP_VRAM_YIELD = EnvBool(True)
    FLLIPER_FORMHP_PF2B_FORCE_THREE_FIRST = EnvInt(3)
    FLLIPER_FORMHP_PF2B_FORCE_MIN_TOKENS = EnvInt(8192)
    # formhp-pf2b-pendingfloor-1130 (429, read by formhp_pf2b_gate through os.environ): an unforced PF2b episode needs this many PENDING tokens
    # (the uncached rest, not the context depth); 0 = no floor
    FLLIPER_FORMHP_PF2B_MIN_PENDING_TOKENS = EnvInt(100000)
    FLLIPER_FORMHP_PF2B_FORCE_CARDS = EnvStr("")
    FLLIPER_FORMHP_PF2B_FORCE_EFFECT = EnvBool(True)
    FLLIPER_FORMHP_PF2B_FORCE_EARLY = EnvBool(True)   # formhp-pf2brun-b5-2-1113: the plan of a three-card forced episode is published BEFORE the natural 5-card plan (0 = as before)
    FLLIPER_FORMHP_PF2B_GAIN = EnvBool(True)   # formhp-pf2b-pf5a-1113: the MEASURED gain of a stage episode against today's rounds (FORMHP-PF2B-PIPE, synced stage wall; 0 = the old zero baseline)
    FLLIPER_FORMHP_PF2B_CALIB = EnvBool(True)   # formhp-pf2b-pf5b-1113: the planner's verdict reads the gain calibrated by the boot's measured stage episodes (0 = the raw price)
    FLLIPER_FORMHP_PF2B_ROWS_BOOK = EnvBool(True)   # formhp-pf2b-pf5l2-1113: a FORCED stage episode books 5090 rows above the plan for its place swap, in the room decision, before the lend (0 = never)
    FLLIPER_FORMHP_PF2B_ROWS_BOOK_MIB = EnvInt(4096)   # the size of that booking (the household cuts it to what its guards allow)
    FLLIPER_FORMHP_PF2B_ROWS_NEED_CHECK = EnvBool(True)   # formhp-pf2b-pf5k-1113: a place swap whose dense need cannot fit the 5090's MAPPED free rows is refused (named) before its plan (0 = the plan refuses later)
    FLLIPER_FORMHP_PF2B_HOSTROWS_MAPPED = EnvBool(True)   # formhp-pf2b-pf5j-1113: the place swap takes only host rows that have memory behind them (rows lent to the chunk room are left out; 0 = every free row)
    FLLIPER_FORMHP_PF2B_SKIP_WARMUP = EnvBool(True)   # formhp-pf2b-pf5j-1113: no PF2b attempt starts on a boot warm-up request (formhp-cxxwarm-*; 0 = as before)
    FLLIPER_FORMHP_PF2B_TRACK_CARRY = EnvBool(True)   # formhp-pf2b-pf5h-1113: the host copies the home state into the track slots at a cut that is the pass end (extra_buffer; 0 = every tracked pass refused as before)
    FLLIPER_FORMHP_PF2B_TRACK_SKIP_INSERT = EnvBool(True)   # formhp-pf2b-pf5g-1113: a FORCED test episode's pass with extra_buffer-tracked requests runs with their radix insert off (no stage carries the track snapshot yet; 0 = refused as before)
    FLLIPER_FORMHP_PF2B_PREFILTER = EnvBool(True)   # formhp-pf2brun-b5-3-1113: an episode bracketed by two clearly-pf2a plans of this boot is answered from the memo, no exact plan (0 = every episode plans)
    # formhp-smallbook-1108 ROUTED RING MEASURED (230v7n: 64-row passes booked "+ 256 + ring 168" with avail ~490 MiB -> one 64-token request per
    # pass; the <= 64-token passes staged 6.8 cold experts per PASS, max 352 over 48 layers): below the stream-all threshold the ring term is
    # the routed buffers at the measured cold rows of one call per width bucket x 1.25 (formhp_cold_stream.routed_measured_rows, >= 480 calls),
    # a call above every measured one takes a narrower wave (FORMHP-COLDSTREAM ROUTED SHORT) instead of an OOM. Default ON; 0 = the geometry ring.
    FLLIPER_FORMHP_RING_ROUTED_MEASURED = EnvBool(True)
    # formhp-smallgraph-1108 (230v7s: 108 of ~140 passes at 64 rows, the measured small price BLOCKED all boot -- graph replays gave no point,
    # cache-served passes waited for 3 fresh ones): a pass that replays a prefill graph is priced at the measured growth of its bucket's replays
    # (x 1.25, inherited linearly from the widest measured lower bucket), never above the old price; the booked split-free general bytes on the
    # pass's OWN stream are credited to unpooled small passes (fresh stream census). Neither while a give-back map-up runs. Default ON; 0 = off.
    FLLIPER_FORMHP_CHUNK_GRAPH_PRICE = EnvBool(True)
    FLLIPER_FORMHP_CHUNK_SPLIT_CREDIT = EnvBool(True)
    # formhp-latte-1029 COPYDOWN DOUBLE (formb176 grow "down=332 mib=875.4 down_ms=585.5 via=card" = 1.5 GB/s, the
    # bulk of FORMHP-KV-WAIT 791 ms before the first chunk): the grow's copy-down (slots_to_cpu_into) runs two staging pairs --
    # batch i+1 converts and copies on the card while batch i is written into its CPU rows. Default ON; 0 = one pair, convert ->
    # D2H -> sync -> write strictly in turn (A/B).
    FLLIPER_FORMHP_COPYDOWN_DOUBLE = EnvBool(True)
    # formhp-keepverify-1028 (formb130 job 1468: the conversion batch was sized ONCE per job from the free VRAM at its start --
    # before the hand-back mapped 3382 MiB back -- and every unit then converted that many experts against 360 MiB free): a
    # staging unit re-reads the staging room right before its conversion and splits itself when the room shrank (never below
    # one expert, never a refusal). Default ON; 0 = the job-start batch for every unit (A/B).
    FLLIPER_FORMHP_SWAP_UNIT_RESIZE = EnvBool(True)
    # formhp-gilbatch-1028 (formb155 after agent load: down_cpu_convert 3220 calls for 3220 experts while the
    # conversion batch was 6-21 -- the CPU -> 3080 units were cut at every break of the mailbox slot run, and the CPU experts of
    # a seat sit between its 5090 experts, so every run was ONE expert, each through the whole Python / Triton conversion
    # chain on the staging thread): ONE conversion per seat chunk of the batch over all its slot runs, then one mailbox put per
    # run from slices of the converted fields. Same bytes, same slots, same order. Default ON; 0 = one unit per slot run (A/B).
    FLLIPER_FORMHP_SWAP_CPU_MULTIRUN = EnvBool(True)
    # formhp-convnative-1028 (formb169 bs1 py-spy, the swap staging thread 40.6 % busy, ~8.5 ms per 21-ms round: cpu_mail_run
    # 3.4 ms, rows_into_rows 2.7 ms; formb170 bs6: ~41 peer<->cpu pairs per job, GIL wait 6.4 ms a round): a conversion unit
    # (CPU experts -> Marlin fields, a mailbox run -> spare CPU rows) issues its copies as ONE C++ engine job built from a few
    # data_ptr (no tensor view per expert), takes the global / exact scales on the host from the floats and pinned bytes it
    # already has (no ~20 small device ops a unit) and converts only the codes. Same bytes. Default ON; 0 = the torch path (A/B).
    FLLIPER_FORMHP_SWAP_CONVERT_NATIVE = EnvBool(True)
    # formhp-ggufident-1031: a layout_identity format (GGUF) moves its CPU rows into arena payloads as ONE engine COPY/ZERO plan; 0 = the fdev chain
    FLLIPER_FORMHP_SWAP_IDENT_ENGINE = EnvBool(True)
    # formhp-putruns-1029 (formb169 bs1: put_runs 1.8 ms of a 21-ms round on the staging thread -- per chunk a torch.zeros, a header
    # tensor + H2D + slice copy and a ctypes put from Python; the host <-> peer unit keeps the seat lanes serial beside the decode,
    # formhp-unitgate-1028): the BAR1 DOWN write of a job is ONE C++ swap-engine job (zero, pack, headers, the chunk writes, the
    # read-back fence). Same bytes and slots. Default ON; 0 = the Python put path (A/B).
    FLLIPER_FORMHP_SWAP_PUTRUNS_NATIVE = EnvBool(True)
    # formhp-hostpeer-1029 (the seat lanes stay serial beside the decode until every unit kind is native, formhp-unitgate-1028;
    # last load boot before p2pdirect: down_cpu_mailbox_seat 15.3 s, up_mailbox_to_cpu_seat 32.0 s lane CPU): the mailbox units --
    # put_block_runs / put_fields_run (staged: zero, pack, one copy per chunk), the UP landings and the non-flip mailbox -> CPU
    # rows -- as engine jobs, headers written in the host mapping. Same bytes. Default ON; 0 = the torch path (A/B).
    FLLIPER_FORMHP_SWAP_HOSTPEER_NATIVE = EnvBool(True)
    # formhp-directnative-1029 (since p2pdirect every host <-> 3080 BAR1 move of a flip job runs DirectLanes.write_runs
    # (down_direct_seat) / read_runs (up_direct_to_host_seat) in the seat lanes: per (layer, field, run) a tensor slice + a ctypes
    # cudaMemcpyAsync, the sidecars per expert an index tensor + .float().cpu() (implicit sync) / empty_like + read + spinning
    # sync -- Python units keep the lanes serial beside the decode, formb171 parallel Python units: GIL wait 10.1 vs 6.4 ms a
    # round): each call is ONE C++ swap-engine job built from raw slot addresses (field runs, sidecars as copy-merge-copy over a
    # local temp, the read-back fence), one parked wait. Same bytes and slots, same sampled read-back check. Default ON; 0 = the
    # Python path (A/B).
    FLLIPER_FORMHP_SWAP_DIRECT_NATIVE = EnvBool(True)
    # formhp-h2cnative-1029 (the last serial lane stage: the 5090 -> CPU rows units slots_to_cpu / slots_to_cpu_groups /
    # slots_into_rows ran convert_block by slot ids -- an index tensor, four launches, ~20 device scale ops -- then a view, a
    # copy and a scale copy per expert, so their stage stayed serial beside the decode, python_stages > 0): the slots' fields
    # and global scales by raw address in ONE engine job, one conversion launch, the landing in ONE engine job, one parked
    # wait; the scales on the host by convert_block's rule. Same bytes, same scales. Default ON; 0 = the torch path (A/B).
    FLLIPER_FORMHP_SWAP_H2C_NATIVE = EnvBool(True)
    # formhp-expfmt-1030 4/n: a format without the NVFP4 Triton layout kernels (INT4 g128) converts its swaps ON the card with its
    # own batched gathers (ExpertFormat.device_mover, bit-equal to the reference); 0 = the per-expert reference converters (Notaus)
    FLLIPER_FORMHP_SWAP_FMT_DEVICE = EnvBool(True)
    # formhp-plantail-1028 (bench 48 x 512: the 3080 step of plan_lfu ranked 2441 candidates, took 192, and walked ~2250 cap
    # rejects one take_raw call each on the scheduler thread -- FORMHP-SWAP-DIR plan_ms p50 24 / p90 52 / max 161 on formb156):
    # once every destination is at its cap the rest is counted in one numpy pass (same deferred / cap counts, same programs).
    # Default ON; 0 = one take_raw call per candidate (A/B).
    FLLIPER_FORMHP_PLAN_PEER_TAIL = EnvBool(True)
    # formhp-planasync-1028 (formb156: the IDLE plan in the length wait 1401 x, 29.4 ms mean / 163.7 ms max on the scheduler
    # thread -- whatever outlasted the card's wait lengthened the round): the wait hands the plan to the plan thread, the tick
    # takes it when ready (same checks, up to 8 boundaries late) and plans nothing itself while one is in flight. Default ON;
    # 0 = the plan in the wait on the scheduler thread (A/B).
    FLLIPER_FORMHP_PLAN_ASYNC = EnvBool(True)
    # formhp-auxkey-1108 (boot f2579097c: aux stale 474 of 532 hand-overs, aux_stale_by fp:363, pair_wait_aux ~ stale, sched_key_us p50 95-111 us): the aux key's
    # placement field is the mirror's generation (no crc over the whole tables at a boundary); a result WITH moves survives a placement-only change and is
    # re-checked at the take per TOUCHED layer (rows compared with the plan thread's copy) plus the live spare / source checks; a result WITHOUT moves is kept
    # and revalidated on the plan thread. FORMHP-SWAP-SUMMARY aux_keep= aux_reval= recheck_reject= recheck_remap=. Default ON; 0 = the whole-table crc as before.
    FLLIPER_FORMHP_AUX_KEY_LOCAL = EnvBool(True)
    # formhp-pairkey-1108 (_tables_fp = crc over the whole mirror 2x per pair-plan cycle on the scheduler thread, ~61k calls per
    # boot, 30-90 us each): the hand-over passes (id(tables), gen); the plan thread copies the rows of the layers its programs touch and the movers' homes;
    # the take checks the movers' homes live (O(movers)), skips the row compare while the generation stands and compares the touched layers otherwise.
    # FORMHP-SWAP-SUMMARY pairkey_local= pair_recheck_skip= pair_rows_reject= pair_src_reject=. Default ON; 0 = the exact crc as before.
    FLLIPER_FORMHP_PAIR_KEY_LOCAL = EnvBool(True)
    # formhp-tierinv-1110: heat inversions, the admission's refusals by reason and the applied
    # moves PER CARD BOUNDARY (5090|3080, 3080|v100a, v100a|v100b, peer|cpu) -- FEATURE-EFFECT tier-inversions and tier_inv= at the end of FORMHP-SWAP-SUMMARY; the
    # inversion count runs on the plan thread at each plan (an event), never in the round path. Default ON; 0 = off (bisect only).
    FLLIPER_FORMHP_TIER_INV = EnvBool(True)
    # formhp-placer-1113 (Stufe 1 of the central placer): the SHADOW -- Soll stage per expert from heat + the real card rooms, the line
    # FORMHP-PLATZ (P / G / K per card, Soll vs Ist, |D|, reasons); it executes nothing and no other site reads it. Events, no clock; the computation on the plan thread.
    # Default ON; 0 = off (bisect only: the A/B of the round wall and stale_answer the design asks for).
    FLLIPER_FORMHP_PLACER = EnvBool(True)
    # formhp-placer-1113 Stufe 2+4 first slice: the ring's CPU park asks the placer's NVML-measured P of the 5090 first (18:43); default ON, 0 = off.
    FLLIPER_FORMHP_PLACER_EXEC = EnvBool(True)
    # formhp-placer-1113 ZP6B5x (14.11.): the decode's pair plan takes its CANDIDATES from the placer's Soll (D) instead of its own LFU ranking; 0 = the old source (bisect only)
    FLLIPER_FORMHP_PLACER_DECIDES = EnvBool(True)
    # nemochonk-1222 (the placer's idle brake): a placer job whose INPUT (mode, tier table, mapped rows, lent rows, the job in flight,
    # static tiers, buffer rows, G per card, the waiting seat) equals the last computed one does not compute again within this many seconds (the heat alone
    # drifts slowly; 3966f2b9c4 DEC gate bs1 pass 2: 24 identical results a second, d980a03d27 with the lend 55-62 at 7.9 ms each -- the round turned into
    # host work). 0 = every job computes, as before.
    FLLIPER_FORMHP_PLACER_SAME_INPUT_S = EnvFloat(1.0)
    # nemochonk-1222 (plan point 6): while the buffer-swap
    # executor makes the exchange (driver._bufswap) NOTHING reads the placer's result -- it computes at most once in this many seconds, for its line. The
    # agent load of 77940b7d7f: 86183 computations of 6.7 ms, one per exchange commit (a commit changes the tier table, so the same-input brake above never
    # held), decide plans:0, park asked:0; the scheduler thread waited ~3 ms a round for the interpreter (db629b87f7 bs1). 0 = a job at every hard event.
    FLLIPER_FORMHP_PLACER_LINE_S = EnvFloat(60.0)
    # formhp-cold-ts-1110 (swap T0.1, the decision about shadow copies): once per MINUTE the coldest K experts per (layer, 3080 tier) as one jsonl line to the
    # evidence dir (with the overlap against minute m-1 / m-10), plus the distinct refused (layer, expert) pairs of the ending minute (all reasons / only
    # why=no_spare). Runs behind the tier-inv hook on the PLAN THREAD, one numpy round per minute, never in the round path. Default ON; 0 = off (bisect only).
    FLLIPER_FORMHP_COLD_TS = EnvBool(True)
    FLLIPER_FORMHP_COLD_TS_K = EnvInt(64)  # the coldest K experts per layer and 3080 tier
    FLLIPER_FORMHP_COLD_TS_PATH = EnvStr("")  # "" = <evidence dir>/formhp-cold-ts.jsonl (FLLIPER_PDFLIP_EVIDENCE_DIR, else /var/lib/htsglang/evidence, else temp)
    # formhp-shadow-1110 (Tausch T1): Schatten- und Vormerk-Tabelle des Expertentauschs. Ein abgelehntes no_spare-Paar
    # (Schicht, Promote-Experte) wird vorgemerkt statt in jedem Plan neu gezählt (nur Planer-Thread, kein Kartenzugriff, kein Rundenpfad); freie Heime der
    # tieferen Stufe halten Schattenkopien der kältesten Experten der Stufe darüber, ein Tausch auf einen bereiten Schatten ist ein Null-Byte-Flip.
    # Vorgabe AN; 0 = nur zum Bisektieren.
    FLLIPER_FORMHP_SHADOW = EnvBool(True)
    FLLIPER_FORMHP_SHADOW_K = EnvInt(8)  # höchstens so viele Schatten je (Schicht, Stufe); 8 x 48 Schichten = 384 Schatten, etwa 1 GiB je Format (2,64 MiB je Experte); vorläufig, die Zeitreihe aus FORMHP-COLD-TS setzt den Wert neu. Die Schattenzahl bestimmt am Ende der Hauptverteiler; dies ist nur die Angebotsgrenze des Planers.
    FLLIPER_FORMHP_SHADOW_PENDING_MAX = EnvInt(4096)  # höchstens so viele vorgemerkte (Schicht, Promote-Experte)-Paare; die ältesten fallen heraus (Zähler pending_dropped)
    # formhp-tickplan-1029 (formb178d py-spy: MainThread in _round_start -> tick -> _plan before the replay; formb177all Latte
    # v_tick max 19.8-48.7 ms per 64 rounds, PREWAIT plans 35 ms mean / 136 ms max): beside running decode rounds a tick without
    # a ready plan hands it to the plan thread (a later boundary takes it under the same checks) instead of computing it inline
    # before the replay; past PLAN_ASYNC_MAX_LAG boundaries without a taken plan the tick plans inline again (lag_inline).
    # FORMHP-SWAP-SUMMARY prewait= ... inline_plans= tick_async= lag_inline=. Default ON; 0 = inline as before (A/B).
    FLLIPER_FORMHP_TICK_PLAN_ASYNC = EnvBool(True)
    # formhp-draftclock-1029 (formb178d: the round is card-bound, verify span 91 % / 88 % of it; the draft's own card time was
    # only bounded from above): a CUDA event pair around the draft forward + selection, read without a sync rounds later, into
    # FORMHP-DSTEP draft_gpu_ms=med/max (TP0, while DSTEP is on). Events only. Default ON; 0 = off.
    FLLIPER_DFLASH_DRAFT_GPU_CLOCK = EnvBool(True)
    # formhp-keepverify-1028 (formb130 boot with --rank-user-reserve-mib 640,0,0: "keeps 912 = line 400 + decode cache
    # 512", 15 MiB free at the staging OOM -- the user reserve was a plan deduction only): the hand-back's keep, the async fill's
    # line and the swap staging's soft line stand above the user reserve (the reserve must work in
    # principle). Default ON; 0 = the reserve is a plan deduction only (A/B).
    FLLIPER_FORMHP_HANDBACK_KEEP_RESERVE = EnvBool(True)
    # formhp-hostfill-1028 FORMHP-OWED-ALLOC (formb145/147: +1.7-2.2 GB torch-allocated during the long prefills, the chunk
    # room owed 2366-2806 MiB for good, host_slots median 739-1206 vs 1474 in the night): the first chunk-room lend arms the
    # allocation history, the first owed rest >= 512 MiB logs the live allocation sites and dumps the snapshot to the evidence
    # dir, then the recording stops (one shot per process). Default ON; 0 = off.
    FLLIPER_FORMHP_OWED_ALLOC = EnvBool(True)
    # formhp-handbacktick-1030 OWED-ALLOC LEAN (default): the instrument records only the CURRENT allocations' python stacks
    # (_record_memory_history enabled="state", context="state") -- exactly what its site summary and pin lines read -- and no
    # alloc/free history ring; the window (600 s) is enforced at every lend and full give-back too. 1 = the old full mode
    # (enabled="all", ring 200000): formb205 bcf569c18 the room's allocator snapshot 3.6-4.4 ms before arming, 218-264 ms after;
    # formb206 12725d3289 armed and still recording (no owed event: the window never closed it).
    FLLIPER_FORMHP_OWED_ALLOC_FULL = EnvBool(False)
    # formhp-keepverify-1028 (formb130 "FORMHP-SWAP DISABLED (state staging_up, job 36): OutOfMemoryError" -> jobs=0
    # for the rest of the boot): a CUDA OOM while a swap job stages drops that job (layers stay due) and halves the staging room
    # of the following jobs instead of switching the cascade off (VRAM rule 24.10.: never a standstill). Default ON; 0 = the
    # disable (A/B). The room halves back after FLLIPER_FORMHP_SWAP_OOM_REGROW_JOBS committed jobs (0 = never).
    FLLIPER_FORMHP_SWAP_OOM_RECOVER = EnvBool(True)
    FLLIPER_FORMHP_SWAP_OOM_REGROW_JOBS = EnvInt(4)
    # formhp-zcpeer-1027: the ZC plan's existing load of a 3080 = its measured compute per layer (board), not the seat leg
    FLLIPER_FORMHP_ZC_PEER_COMPUTE_BASE = EnvBool(True)
    # formhp-zcpeer-back-1028: a READY 3080 the ZC plan gives nothing takes this many CPU-door experts a layer while the door binds
    FLLIPER_FORMHP_ZC_PEER_PROBE_ROWS = EnvInt(1)
    # formhp-chain-1027: the KV grow's ladder compares the cascade's plan heat (lookups) instead of victim_heat shares (A)
    FLLIPER_FORMHP_LADDER_LOOKUPS = EnvBool(True)
    # formhp-chain-1027: under a held prefill room the repair window stays open PEERS-ONLY (CPU <-> 3080) (B)
    FLLIPER_FORMHP_SWAP_ROOM_PEERS = EnvBool(True)
    # formhp-roomwindow-1027: a prefill chunk ROOM (KV stage unchanged) and the cascade job it drops open NO repair window -- the
    # room's victims come back by the FORMHP-KVELASTIC fill at the hand-back; formb120: 78 of 96 windows were room churn, 869/992
    # jobs ran unpaced on 3 threads during decode (swap 76 ms CPU / round, scheduler GIL wait 26-37 ms). A stage grow still opens it.
    FLLIPER_FORMHP_SWAP_ROOM_NO_WINDOW = EnvBool(True)
    # formhp-decodepaced-1027: while decode rounds run, a repair / ladder / backlog job stages PACED on one thread (no lanes, the
    # round gate before every unit) -- urgent changes the plan, never the decode's host time. formb123 A bs6 kurz: 378/393 jobs
    # urgent (ladder=64 on every job), GIL wait 11.1 ms vs Bestwert 4.2, swap threads 26.5 ms vs 12, 56.7 vs 48.2 ms/round.
    FLLIPER_FORMHP_SWAP_DECODE_PACED = EnvBool(True)
    # formhp-decodelanes-1028 (formhp_swap_cascade._decode_lanes_on): beside running decode rounds a job's card lanes (5090<->CPU,
    # each 3080 seat) stage in parallel, each paced; FORMHP-SWAP-LANES counts parallel/serial stages and the lanes' CPU per
    # round (the formb123 GIL risk). 0 = serial beside the decode (decodepaced-1027). Coupled (formb171): parallel beside the
    # decode only while the lane units are GIL-free (driver.lane_units_native, set by the native lane-unit path).
    FLLIPER_FORMHP_SWAP_DECODE_LANES = EnvBool(True)
    # formhp-plancpp-1027: the swap cascade's per-layer plan (plan_lfu_layer) runs in C++ (csrc/formhp_plan.cpp, bit-exact);
    # py-spy formb124 TP0: 40 % of the scheduler thread's GIL time was the plan. 0 = the Python rule.
    FLLIPER_FORMHP_PLAN_CPP = EnvBool(True)
    # formhp-plancpp-1027: the cascade re-ranks at most every N round boundaries (CascadeSettings.adapt_every; Basalt multi-GPU
    # adapt_every 4, generate.cpp:492/1704). 1 = every idle boundary (unchanged default); repair / ladder plans bypass it.
    FLLIPER_FORMHP_SWAP_ADAPT_EVERY = EnvInt(1)
    # formhp-zc-1027: the zero-copy assist -- the 5090 computes part of the CPU tier's experts straight from the pinned arena (default
    # ON; boot self-test against the CPU tier's arithmetic); at most ZMAX owned rows per layer; owners re-planned every
    # PLAN_EVERY rounds from the swap cascade's heat
    FLLIPER_FORMHP_ZC = EnvBool(True)
    FLLIPER_FORMHP_ZC_ZMAX = EnvInt(16)
    # nemochonk-1219 (e29): the format path's stage buffer -- a call's distinct CPU rows are copied into VRAM once (wide loads, booked
    # as the ledger hold "zc format stage", ZMAX rows) before the format's kernel computes them; 0 = the mapped rows are read in place
    FLLIPER_FORMHP_ZC_FMT_STAGE = EnvBool(True)
    FLLIPER_FORMHP_ZC_PLAN_EVERY = EnvInt(32)
    # formhp-zcstage-1103 (package Z, Basalt staged share verify.cpp:742-786): per decode window the 5090 also reads k of the door's m
    # distinct CPU misses zero-copy (k balances the door's DRAM time against the 5090's link time, both measured; the 3080s' planned
    # zero-copy bytes count on the shared uplink). Inside the captured split kernel from a per-layer cost row (no graph change, no host
    # decision per round). Default ON (rule 14.10.), boot self-test kernel vs host twin (FORMHP-ZC-STAGE); 0 = the owner-table split only
    FLLIPER_FORMHP_ZC_STAGE = EnvBool(True)
    # the least saving per layer (us) a window must gain before it stages anything (hysteresis against uplink churn for nothing)
    FLLIPER_FORMHP_ZC_STAGE_MIN_GAIN_US = EnvInt(20)
    # formhp-zc-1027 stage C2: the emergency brake -- host RSS +N GiB since the ZC attach turns the 5090's share off by name (0 = never)
    FLLIPER_FORMHP_ZC_HOSTMEM_BRAKE_GIB = EnvInt(16)
    # formhp-zcbrake-1102 (host RAM never refuses, it warns): 0 (default) = the brake above only WARNS once and the decode assist keeps running; 1 = the old brake that turns it off
    FLLIPER_FORMHP_ZC_HOSTMEM_BRAKE_ENFORCE = EnvBool(False)
    # formhp-hostram-sweep-1102 (host RAM warns, it never refuses / parks / defers): 0 (default) = the host-RAM verdict is a WARNING and the action
    # goes on; 1 = the old gate. DUAL_P_SLEEP_HOST_ENFORCE: the dual front's stage-2 P sleep needs MemAvailable - weights >= 6 GiB;
    # FLIP_HOST_HEADROOM_ENFORCE: the phase flip's host-headroom verdict defers a flip (up to FLIP_HOST_RAM_MAX_DEFERS times) on MemAvailable.
    FLLIPER_PDFLIP_DUAL_P_SLEEP_HOST_ENFORCE = EnvBool(False)
    FLLIPER_FLIP_HOST_HEADROOM_ENFORCE = EnvBool(False)
    # formhp-zc3-1027: the 3080s compute CPU-tier experts zero-copy too (shared board, per-card self-test, READY) -- default ON
    FLLIPER_FORMHP_ZC_PEERS = EnvBool(True)
    # formhp-reviewm-1031 (H1, narrower emergency brake than ZC_PEERS): 0 = the 3080s compute no CPU-tier expert ONLY on the generic FORMAT
    # path of the zero-copy kernel (zc_wfmt() < 0: every format but NVFP4 / INT4 g128); the slot-kernel formats keep their peer ZC.
    # Default ON (formhp-peerzc-1031).
    FLLIPER_FORMHP_ZC_PEERS_FMT = EnvBool(True)
    # nemochonk-422b-1225 (FORMHP-RAM-SHARE, layers/moe/formhp_ram_share.py): in a decode round every layer deals its experts in host RAM between the processor and one of the two partner cards that compute host
    # rows as they are, by the times this server measures. Also in the switch file: 0 = the processor keeps them all, 1 = again; a start with 0 deals nothing for as long as it runs. Built only where FLLIPER_FORMHP_ZC is off.
    # _MAX: the most experts a layer a partner takes; 0 = not built at all. _LOOK (also in the switch file): some are given away only where that ended such layers earlier, looked at in the same rounds; 0 = by the table alone
    FLLIPER_FORMHP_RAM_SHARE = EnvBool(True)
    FLLIPER_FORMHP_RAM_SHARE_MAX = EnvInt(4)
    FLLIPER_FORMHP_RAM_SHARE_LOOK = EnvBool(True)
    # formhp-roomhold-1027 (formb82: the room went back between two queued long prompts -- the idle give-back saw no
    # chunked request for one pass -- FILL refilled the slots and the next 34k prompt's grow cost 1.1-1.9 s of demotion or was
    # refused): a give-back of the chunk room waits this many seconds after the last prefill that wanted the room
    FLLIPER_FORMHP_CHUNK_ROOM_LINGER_S = EnvFloat(5.0)
    # formhp-paket-s-1103 S1: beside decoding seats the chunk room stays lent after a prefill while the measured break-even says holding is cheaper
    # than giving back and lending again (re-lend cost / decode cold share, measured; gap EMA prefill-done -> next room need); 0 = give back after
    # every prefill as before (230bd: 726 grows / 20.7 min on the scheduler thread, fill 22.6 GiB/min over the uplink)
    FLLIPER_FORMHP_ROOM_HOLD_BESIDE = EnvBool(True)
    # formhp-passhold-1106 (06.11.: prefill-agent-pass finding 230dy -- 91 ms grow + a give-back on the scheduler thread per small pass,
    # KV-WAIT why=room 34.5 s in 12 min): the room the small passes lend stays held over consecutive passes beside decoding seats; it goes back only
    # when the decode needs the space (named: kv-stage / near-oom / no-passes / decode-idle). 0 = the Paket-S break-even alone decides (bisect only)
    FLLIPER_FORMHP_ROOM_PASSHOLD = EnvBool(True)
    # formhp-paket-p-1104 LONG-REST ROOM: an uncached rest (chunked rest + the seatable queue) >= FLLIPER_FORMHP_ROOM_LONGREST_MIN_ROWS that does not
    # fit gets the room of its widest priced chunk at once (Basalt plan_lend ceiling, not the narrow price / kLendCapDecoding) and keeps it until
    # prefill-done; the decode's extra cold share is its measured price (FEATURE-EFFECT prefill-room-longrest). 0 = the old gates (bisect only).
    FLLIPER_FORMHP_ROOM_LONGREST = EnvBool(True)
    FLLIPER_FORMHP_ROOM_LONGREST_MIN_ROWS = EnvFloat(6144.0)
    # formhp-room-floor §83 (plan-1106 item 3): beside decoding seats the long-rest lend stops at the level whose measured prefill gain still outweighs
    # the decode's measured extra cold price (episode points persisted across boots; no points / no line = the plan_lend ceiling as before). 0 = the
    # ceiling always (bisect only). FLLIPER_FORMHP_ROOM_PRICE_FILE: the points' store ("" = $FLLIPER_PDFLIP_EVIDENCE_DIR/formhp-room-price.json).
    FLLIPER_FORMHP_ROOM_FLOOR = EnvBool(True)
    FLLIPER_FORMHP_ROOM_PRICE_FILE = EnvStr("")
    # formhp-promptsplit-1104 (W2-1, Basalt prompt split, MIT): one FORMHP-PROMPT-SPLIT would_cost line per long-rest episode -- the episode today
    # (its passes on the measured wide-pass line) against Basalt's layer pipeline over the 5090 + both 3080s per stage count, priced from our
    # measurement lines (formhp_prompt_split.py). price = the line only (default); on = the line + the decision (the stage runner is W2-2: a split
    # decision is named, the part is read as today); off = no line.
    FLLIPER_FORMHP_PROMPT_SPLIT = EnvStr("price")
    # a 3080's dense ms per row against the 5090's measured dense fit (no dense runs on a 3080 in Form B): BF16 GEMM 51 vs 204-232 TFLOPS (card
    # probe evidence-631) -- DERIVED, named on the line, replaced by the W2-0 measurement
    FLLIPER_FORMHP_PROMPT_SPLIT_PEER_DENSE_X = EnvFloat(4.0)
    # one layer's dense weights image of a stage (BF16; ~2.0 GiB for 14 layers, sec. 3.3)
    FLLIPER_FORMHP_PROMPT_SPLIT_DENSE_LAYER_MIB = EnvFloat(146.0)
    # a stage's transients per chunk row on its 3080 (1.1 MiB/row today, ~0.3 after P-b): with the image it must fit the 3080's lend ceiling
    FLLIPER_FORMHP_PROMPT_SPLIT_STAGE_MIB_PER_ROW = EnvFloat(1.1)
    # ms of one full-attention (QSA rows path) layer per 16k prefix chunk on a 3080 (x162 ATTN-TIMING-PREFILL 428-435 vs 57 on the 5090: the sm86
    # build spills, qsa/sparse_attn.py H58) -- set lower after an FLLIPER_FORCE_QSA_ROWS_CONFIG=sm86:inf=32/8/2 measurement
    FLLIPER_FORMHP_PROMPT_SPLIT_PEER_ATTN_MS_16K = EnvFloat(430.0)
    # the same layer on the 5090 (x162: 57 ms; the 3080's attention layer is priced as its dense x the host's plus (peer - x host) per row) --
    # set from the W2-0 bench's 5090 run (w2_0_bench.py qsa table variant); the line tags every one of these inputs env / its default's source
    FLLIPER_FORMHP_PROMPT_SPLIT_HOST_ATTN_MS_16K = EnvFloat(57.0)
    # the host's bandwidth to every card at once (GB/s); 0 = FLLIPER_FORMHP_UPLINK_GBPS x 0.80 (the link model of formhp_cold_stream)
    FLLIPER_FORMHP_PROMPT_SPLIT_HOST_GBPS = EnvFloat(0.0)
    # formhp-pf2b-1107 PF2b (default ON): the long-rest episode line carries the OWNERS price -- tokens go to the expert owners
    # instead of expert weights streaming to a stage card, dense layers cut over the 5090 / 3080 A / 3080 B, micro-batches of 4096 in a pipeline
    # (formhp_prompt_split.price_owners). A price only: the stage runner (dense weights on the 3080, a split forward) is not built.
    FLLIPER_FORMHP_PF2B_OWNERS_PRICE = EnvBool(True)
    # formhp-pf2b-1107 FEATURE-EFFECT pf2b-owners-price (formhp_pf2b_effect): the priced tok/s per pass size against the Soll (> 5000, >= 9000 at 12k+)
    FLLIPER_FORMHP_PF2B_EFFECT = EnvBool(True)
    # formhp-pf2b-runner-1108 (S1a, default ON): FORMHP-PF2B-STAGES -- every long-rest episode priced as a STAGE
    # pipeline (every card owns one layer range incl. its attention/GDN, micro-batches through the stages, tokens to the expert owners; flow shop of
    # pdflip.p_chunk_policy), plus FEATURE-EFFECT pf2b-stages. Read by formhp_pf2b_stages via os.environ (kept here for the register).
    FLLIPER_FORMHP_PF2B_STAGES = EnvBool(True)
    # A partner card keeps memory of a PF2b episode: 1 = its LEFTOVER line also names the tensors and who holds them. On request only, like
    # FLLIPER_PDFLIP_TAG_POOL_NAME_KEPT (the same for a tag pool that stays after the load): the search walks gc.get_objects(), and that can
    # end another thread of the process ("SystemError: tupleobject.c:909").
    FLLIPER_FORMHP_PF2B_LEFTOVER_SCAN = EnvBool(False)
    FLLIPER_PDFLIP_TAG_POOL_NAME_KEPT = EnvBool(False)
    # formhp-pf2b-runner-1108: the stage runner (S1e-S1g). Default ON; until it is built the plan line says runner=not_built
    FLLIPER_FORMHP_PF2B_RUNNER = EnvBool(True)
    # formhp-pf2b-runner-1108: the stage order (cards, comma list); "" = searched over the five cards (five stages, one per card)
    FLLIPER_FORMHP_PF2B_STAGE_ORDER = EnvStr("")
    # formhp-pf2b-runner-1108: JSON files of the V100 GRAPH bench (comma list); measured V100 layer rates replace the planner's estimate (src E -> G)
    FLLIPER_FORMHP_PF2B_V100_GRAPH_JSON = EnvStr("")
    # formhp-pf2b-runner-1108: several non-contiguous segments per card when they pay (default ON, the planner decides by price)
    FLLIPER_FORMHP_PF2B_SEGMENTS = EnvBool(True)
    # formhp-pf2b-runner-1108: Option 2 (hot experts 5090 -> V100 during the episode) PRICED in the episode line; not built
    FLLIPER_FORMHP_PF2B_OPT2_PRICE = EnvBool(True)
    # formhp-paket-p-1104: a chunk-room give-back waits (deferred, never a blocking wait) while a forward runs on the PDCONC side thread
    FLLIPER_FORMHP_ROOM_RELEASE_ORDERED = EnvBool(True)
    # formhp-pfcpp-1026 etappe 4: a flag word in the host-staged window (peer -> host: partial arrival, request consumed) is written in
    # stream order WITHOUT blocking the issuing thread: auto = the driver's stream write (cuStreamWriteValue32, fence before the write),
    # else a host function on the stream; memop / hostfunc = only that; off = the Python path (a host->host cudaMemcpyAsync, which is
    # synchronous to the host: the peer thread waited for its partial's compute + D2H per send, formb51 send_flag 80-230 ms/round)
    FLLIPER_FORMHP_PF_STREAM_FLAG = EnvStr("auto")
    # formhp-prefill2-1026: the host copies a peer's partial out of the host-staged inbox on its own stream and waits only for
    # that copy (was: a synchronous copy behind every kernel queued on the compute stream, incl. the prefill cold stream).
    # 0 = the old synchronous copy (A/B only).
    FLLIPER_FORMHP_INBOX_ASYNC = EnvBool(True)
    # formhp-pf1-1107 (PF1): the host's prefill puts to an external V100 seat (layers/moe/formhp_v100_host.PeerBar1Mapping) go through the C++
    # put ring (formhp_pfcpp.put: payload + read-back fence + flag in ONE call, in stream order, never blocking the issuing thread) instead of
    # a cudaMemcpyAsync from PAGEABLE ctypes memory, which the driver runs host-synchronous behind the compute stream (230v5k: 1152 puts x
    # 0.9-3.2 ms = 1.35 s of a 3.23 s pass). 0 = the old per-put Python copies (A/B and Notaus only).
    FLLIPER_FORMHP_PF1_RING = EnvBool(True)
    # formhp-pf1-1107: the read-back fence (a 4-byte DEVICE-side read of the V100 window behind a payload, ahead of its flag, as the 3080
    # route's region.fence does). DEFAULT ON: the 5090 runs with PCIe Relaxed Ordering enabled (lspci 15:00.0 DevCtl RlxdOrd+), so posted
    # writes of ONE stream may overtake each other and stream order alone does not put the payload before its flag. The old V100 flag was
    # ordered by a host-synchronous host-to-host copy issued long after the payload (a time gap, not stream order); the asynchronous path
    # needs the fence instead. (Boot 2e8632409d died in _gather_ple_embedding_gated_kernel, not in the fence: gpucore.789.) 0 = no fence (A/B only).
    FLLIPER_FORMHP_PF1_FENCE = EnvBool(True)
    # formhp-pf1-1107: the host's "request slot consumed" flag to a V100 seat is written on the INBOX stream (the slot's read retired there,
    # the host waited for that copy) instead of behind the compute stream. 0 = the compute stream (the peer's credit returns late).
    FLLIPER_FORMHP_PF1_CONSUMED_INBOX = EnvBool(True)
    # formhp-pf1-1107 FEATURE-EFFECT pf1-v100-flag (formhp_pf1_effect): put_flag / coll_flag ms per >= 8k pass of the host against the Soll.
    FLLIPER_FORMHP_PF1_EFFECT = EnvBool(True)
    # formhp-se5-1108 (S-E5 stage 2, shared with PF2b): the stream ops of formhp_pf.cu -- formhp_pf_stream_wait_u32 (the STREAM waits for a flag
    # word: cuStreamWaitValue32 GEQ + FLUSH, else a spin kernel with a budget) and formhp_pf_stream_write_u32 (a credit / flag on the stream, host or
    # device word), used by formhp_devorder.DevOrderChain (WAIT -> LAND -> CREDIT -> event). 0 = se5_available() is False: every caller keeps its
    # host path (the collect's spin, PF2b's host hand-over).
    FLLIPER_FORMHP_SE5_STREAM_OPS = EnvBool(True)
    # formhp-se5-1108 (S-E5 stage 3, DEVCOLLECT): a put-mode PREFILL chunk is collected DEVICE-ORDERED instead of by the host's spin -- per seat
    # its own stream: WAIT (stream_wait_u32 on the arrive flag) -> the slot out into a device buffer (compact seat: scattered) -> CREDIT (the
    # consumed flag on that stream) -> event; the adds into the accumulator on the compute stream behind the events. The host thread returns
    # at once and queues on; the round's end (formhp_exchange.devcollect_round_end) blocks on the events with the peers' liveness + deadline,
    # checks the deferred headers and books the seats' arrivals ON THE CARD (pfcollect mode=device). Off by itself (named once in
    # FORMHP-SE5-DEVCOLLECT): stream ops unavailable, the boot self-test failed, a pulled seat, a route without a stream-writable consumed
    # flag, an unpinned host window. 0 = the ready-order host collect (formhp-pfcollect-1107).
    FLLIPER_FORMHP_SE5_DEVCOLLECT = EnvBool(True)
    # formhp-dcgate-1109 (DEVCOLLECT's field of use, by measured benefit): the device collect runs on a prefill PASS of at least this many rows; a
    # smaller pass keeps the ready-order host collect of 7w5 (formhp-pfcollect-1107). The way is chosen ONCE per pass (round), never per chunk.
    # Default 641 = the measured break-even (devtools/dcgate_breakeven.py over the 7w5 / 7xa / 7xb2 boots of 09.11., PREFILLCLOCK collect_ms per width
    # class: from 641 rows up the host collect costs more than the ~50 ms the device collect's queueing costs per pass, in median AND mean; below, the host
    # collect is as cheap or cheaper). DEVCOLLECT itself stays ON by default (FLLIPER_FORMHP_SE5_DEVCOLLECT); 0 here = the device collect on every
    # prefill pass (the 7xb2 behaviour, no gate). Reported once per window by FEATURE-EFFECT se5-dcgate (formhp_dcgate_effect).
    FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS = EnvInt(641)
    # nemochonk-1223 FORMHP-COLLECT-WINDOW (layers/moe/formhp_collect_window.py): a prefill round's answers are queued with its requests, one C call for all chunks and seats of a window, and
    # added range by range; the host thread waits for a partner only to keep its lead at one window. 0 = a chain per answer (DEVCOLLECT as it was). Read once per round: it may change in the
    # running server. Off by itself where something does not fit (named once): the library, its self-test on this card, a seat whose consumed word has no address, no room for the landing areas.
    # OFF since 23.12. (main): measured without a gain (Qwen, start 12b, 73bcc007f2: 9 623 tok/s with it, 9 652 without), and the server ended in the first pass of three ranges
    # behind it ("the event of a link could not be asked: code 1001"). 24.12.: found (a seat joined, the collector was opened anew and the old one closed under the links of the round before) and has a test;
    # stays off until it is measured on a card that no longer computes cold experts.
    FLLIPER_FORMHP_COLLECT_WINDOW = EnvStr("0")          # 0 / 1 = every pass / <n> = passes of up to n rows
    # nemochonk-1224 (FORMHP-SEND-WINDOW, layers/moe/formhp_send_window.py): the requests of a prefill window to the partners are queued by one C call for a whole range -- every chunk, every seat, the
    # seats of hit rows included -- instead of request by request out of Python (Qwen 16g2: 36 ms of a pass of 200 rows, 147 of one of 14 000). It takes the requests the thread does not have to wait
    # for: the first ``depth`` of a window, all of them with FLLIPER_FORMHP_COLLECT_WINDOW. The boot sends rows both ways and compares every byte. 0 = as before. Read once per round (switch file).
    FLLIPER_FORMHP_SEND_WINDOW = EnvStr("1")          # 0 / 1 = every pass / <n> = passes of up to n rows
    # nemochonk-1224: how many windows the host thread may be ahead of the partners in such a round (1 .. 3; read once per round). 2 = the request rows of one more window (80 MiB on the Qwen at 16 384 rows).
    FLLIPER_FORMHP_COLLECT_LEAD = EnvInt(1)
    # nemochonk-1224: 1 = the landing book asks the card what is free before every post, as from 11.11. to 24.12.2026 (0.65 ms, some 250 a wide pass); read at every post.
    FLLIPER_FORMHP_LAND_BOOK_ASK = EnvBool(False)
    # main-1224 (mem_cache/kv_vmm_backing, every page of a Form B rank's memory it maps itself): torch's unused blocks go back to the driver when the page does not fit any more beside what gets no second try
    # (cublasCreate's pool, 56 MiB on the 5090); 0 = at the VRAM ledger's runtime line (1 836 MiB there), as before.
    FLLIPER_FORMHP_KV_VMM_LATE_RETURN = EnvBool(True)
    # nemochonk-422b-1224 (formhp_chunk_fit._series_width, every piece of a long prompt behind its first): inside the kept pass pool, up to the width it was cut for, the piece is as wide as its price leaves the
    # near-OOM line and the user's reserve; 0 = the plan line's gigabyte stays free beside it, as before.
    FLLIPER_FORMHP_CHUNK_SERIES_WIDTH = EnvBool(True)
    # nemochonk-422b-1224 (formhp_pfpool.tail_scope, behind every piece of a prompt's last 32 768 tokens): the MTP head's extend allocates in the pass pool the piece has just left; 0 = in the general pool, 590 MiB
    # of new segments beside it on the 422B, as before.
    FLLIPER_FORMHP_PFPOOL_DRAFT_TAIL = EnvBool(True)
    # main-1224 (formhp_chunk_fit._over_hard, every width decision under FLLIPER_FORMHP_SOFT_LINE): a wide prompt pass is held against the card's own reading, what stays free is what such passes ever took over
    # their booking (formhp_vram_rest), and every width is asked; 0 = 400 MiB, the book's room, and only up to the widest pass that was measured.
    FLLIPER_FORMHP_SOFT_LINE_REST = EnvBool(True)
    # main-1224 (formhp_lend_rows, every tick and in front of every prompt's pass): what stays free beside the expert rows a decode is lent is what passes and decodes have really taken beside their bookings
    # (formhp_vram_rest); 0 = the plan line's 1 024 MiB, as before.
    FLLIPER_FORMHP_LEND_ROWS_REST = EnvBool(True)
    # ds41-1229 (formhp_lend_rows, every tick while nobody writes, also in the runtime switch file): the lent levels the next prompt is likely to need, by the last three, go back in the pause in front of it; 0 = when
    # its first pass is about to launch, which waits for them, as before
    FLLIPER_FORMHP_LEND_PAUSE = EnvBool(True)
    # v100-1225 (formhp_answer_guard, live): an answer that was computed without one of its experts (his row of the 5090 had no memory), or with numbers that are none, ends with an error; nothing of it
    # goes into a cache. 0 = nobody looks (and a start with 0 records the decode without the sum it takes)
    FLLIPER_FORMHP_ANSWER_GUARD = EnvBool(True)
    # v100-1226 (formhp_wrong_sum, live): an answer in which an expert counted twice or not at all (FORMHP-PASS-TALLY, FORMHP-ROUND-TALLY) ends with an error, nothing of it stays in a cache or on the disk. 0 = it is said, the answer goes on
    FLLIPER_FORMHP_WRONG_SUM = EnvBool(True)
    # qwen-1224 (FORMHP-STATE-SPREAD, mem_cache/pool_host/arena_mamba_pool, every write of a recurrent state into the host arena, also in the runtime switch file): 1 (default) = the state's pieces are shared
    # out among all workers of the copy kernel; 0 = one worker carries them all, as before (115 MB in 115 to 130 ms on the Qwen, the compute stream of the 5090 waits for it).
    FLLIPER_FORMHP_STATE_WRITE_SPREAD = EnvBool(True)
    # formhp-landbook-1111: each landing buffer of the DEVCOLLECT is BOOKED at the VRAM distributor BEFORE it allocates (the hold post
    # "devcollect-land", one per card, refreshed at chunk end / round end / window change, freed with the buffer by its finalize). 0 = the
    # old way: the landing allocates without a post and only the FORMHP-OOM-RETRY stages help it. The counters of the round line
    # (land_peak_mib / land_open_mib) run either way.
    FLLIPER_FORMHP_DEVCOLLECT_LANDBOOK = EnvBool(True)
    # formhp-v100-visibility-1107 FORMHP-RDMA-VIS: the receiver's VISIBILITY step of a BAR1 transfer with a V100 end (cudaDeviceFlushGPUDirectRDMAWrites
    # ToOwner after the record / flag, before the first read of the payload: the swap lane's LAND / UP check, the eager prefill round; Fix A part 2 of
    # pdflip/bar1_lanes) and the one re-read behind it before a header / checksum is refused. DEFAULT ON. 0 = the named Notbremse (no flush; the counters run).
    FLLIPER_FORMHP_RDMA_VIS = EnvBool(True)
    # formhp-v100-directlane-1107: slots per direction of ONE V100 seat's lane (staging in the V100's VRAM, zone in the 5090's); each slot is one
    # Marlin expert (2.64 MiB + header, 4-KiB aligned). The cascade's admission caps a job's halves per seat at this count.
    FLLIPER_FORMHP_V100_LANE_SLOTS = EnvInt(16)
    # formhp-prefill2-1026: a peer's partial of a PREFILL window
    # travels in BF16, the experts' own arithmetic precision (the Marlin call's output), not widened to fp32; the host still
    # accumulates in fp32. Decode-size windows keep fp32 (captured window kernels). 0 = fp32 everywhere (A/B only).
    FLLIPER_FORMHP_PARTIAL_BF16 = EnvBool(True)
    FLLIPER_FORMHP_PARTIAL_BF16_DECODE = EnvBool(True)  # formhp-peerrtt-1026 G: decode-window partials in bf16 too (0 = fp32, A/B only)
    FLLIPER_FORMHP_PEER_BF16_SRC = EnvBool(True)  # formhp-peerrtt-1026 G: the peer's put kernel reads the Marlin bf16 output as is (0 = widen to fp32 first, A/B only)
    # formhp-prefill2-1026: Form B's --chunked-prefill-size (pdflip/formhp_launch.prefill_chunk_tokens); 0 = the server's prefill
    # ceiling --max-prefill-tokens (16384), rounded down to whole exchange sub-chunks. The plan books its transient.
    FLLIPER_FORMHP_PREFILL_CHUNK_TOKENS = EnvInt(0)
    # formhp-prefill2-1026: a streamed prefill window classifies on the card without a host read (cold count, range verdict and
    # heat counts read once per round); its request puts run on their own stream behind a rows-ready event. 0 = old (A/B only).
    FLLIPER_FORMHP_PREFILL_NOSYNC = EnvBool(True)
    FLLIPER_FORMHP_PREFILL_PUT_STREAM = EnvBool(True)
    # planner value for one CCD's read bandwidth in GB/s; 0 = the design guess (30 GB/s, flagged design-guess in capacity())
    FLLIPER_FORMHP_CPU_CCD_GBPS = EnvFloat(0.0)
    # guest seat state told = a seat runs (CPU tier shrinks to CCD0), "0" = none, "" = not told
    FLLIPER_FORMHP_CPU_SEAT = EnvStr("")
    # formhp-q (formhp_hostclock.py): the host rank writes one FORMHP-HOSTCLOCK line (host ms per step of the
    # speculative window -- MoE phases, dense, scheduler leaf spans -- and the GPU span) every N decode windows.
    # 0 = off. Read only when FLLIPER_FORMHP is set.
    FLLIPER_FORMHP_HOSTCLOCK_EVERY = EnvInt(64)
    # formhp-dstep-1026 (formhp_dstep.py): the host rank writes one FORMHP-DSTEP line every N decode rounds -- the
    # decode round's host time cut at named marks (draft prep / length wait / draft plan / replay / selector / verify
    # plan / heat drain / swap tick / replay launch / accept parts / draft-KV append / scheduler rest), medians. 0 = off.
    FLLIPER_FORMHP_DSTEP_EVERY = EnvInt(64)
    # formhp-dstep-1026: the DFlash2 candidate selector folded into the draft cuda graph on the Form B solo host with a
    # host-only vocabulary (no shadow joins any vocab collective there, so the "draft-solo" reason for the eager selector
    # does not hold). 0 = the eager selector after the replay (named fallback).
    FLLIPER_FORMHP_DRAFT_SELECTOR_FOLD = EnvBool(True)
    # formhp-draftgraph-1029: on the Form B solo host the draft decode capture is gated at the near-OOM line (400 MiB)
    # instead of upstream's 1.0 GB, which sat on the corridor line and dropped the drafter to eager whenever the boot left
    # 0.28-0.99 GB free (bs1 +1.5-2.5 ms per round). A capture that does not fit falls back eager, named. 0 = the 1.0 GB gate.
    FLLIPER_FORMHP_DRAFT_GRAPH_FLOOR = EnvBool(True)
    # formhp-bootfix-1110 (boot ...090623 "FORMHP-DRAFT-GRAPH FALLBACK EAGER ... Tried to allocate 256 MiB ... 155 MiB free", then Xid 13): the Form B solo host's draft
    # capture never ends silently eager (never eager). An OOM releases the place and captures again (RETRIES more attempts, each after a bounded wait of
    # PLACE_WAIT_S for the free bytes to cover the failed allocation + the near-OOM line); what still fails is a NAMED DraftGraphCaptureDefect that ends the boot.
    # EAGER_OK=1 is the explicit user switch for the old named eager fallback (default off).
    FLLIPER_FORMHP_DRAFT_GRAPH_RETRIES = EnvInt(2)
    FLLIPER_FORMHP_DRAFT_GRAPH_PLACE_WAIT_S = EnvFloat(10.0)
    FLLIPER_FORMHP_DRAFT_GRAPH_EAGER_OK = EnvBool(False)
    # formhp-bootfix-1110: the same for the Form B host's TARGET decode/verify capture (formhp_capture_place): an OOM retries after the place release, then a named TargetGraphCaptureDefect; 1 = the old named eager fallback (the decision only)
    FLLIPER_FORMHP_GRAPH_EAGER_OK = EnvBool(False)
    # formhp-window-1026 (formhp_graphclock.py): the CAPTURED host window's kernels stamp %globaltimer into two VRAM trace
    # tables (wired before capture); every N replays one async copy + event pair is read late and one FORMHP-GRAPHCLOCK line
    # is written every LINE samples (dense / put / host tier / peer wait / door wait / peer + CPU round trips). 0 = off
    # (the tables are then not wired at all).
    FLLIPER_FORMHP_GRAPHCLOCK_EVERY = EnvInt(16)
    FLLIPER_FORMHP_GRAPHCLOCK_LINE = EnvInt(8)
    # formhp-moewin-1029 (layers/moe/formhp_hostsplit.py): FORMHP-GRAPHCLOCK splits host_tier into host_marlin / host_zc / host_shared /
    # host_add (ms) from three %globaltimer stamps per stamped layer of the CAPTURED window (after the shared expert, after the host
    # Marlin call, after the cast + add; the ZC share ends at the wait kernel's stamp), scaled to the exact host_tier; plus
    # host_experts_med/max (distinct host experts per layer, TierCostRecorder). Measurement only (bit-identical). 0 = no table, no stamp.
    FLLIPER_FORMHP_HOSTSPLIT_CLOCK = EnvBool(True)
    # formhp-moewin-1029: every N-th layer carries the three stamps (offset N/2; default 8 = 6 of 48 layers, 18 graph nodes per replay)
    FLLIPER_FORMHP_HOSTSPLIT_STRIDE = EnvInt(8)
    # formhp-peerchain-1029 (formhp_peersplit.py, P2.6 step 1): FORMHP-PEERGRAPH splits the 3080 peer's compute_layer_us into classify /
    # where / align / gemm1 / act / gemm2 / epilog / tail (us per layer) from up to seven %globaltimer stamps per stamped layer of the
    # CAPTURED peer round graph (the MOE-LEAN stages from a hook inside the call; the old chain = one 'chain' term); split_stamp_us prices
    # the stamp node itself (stamped vs unstamped layers). Measurement only (bit-identical). 0 = no table, no stamp.
    FLLIPER_FORMHP_PEERSPLIT_CLOCK = EnvBool(True)
    # formhp-peerchain-1029: every N-th layer carries the stamps (offset N/2; default 12 = 4 of 48 layers, 28 graph nodes per round)
    FLLIPER_FORMHP_PEERSPLIT_STRIDE = EnvInt(12)
    # formhp-peerskew-1104 (formhp_peerskew.py): FORMHP-PEERSKEW puts the two 3080 partners PER LAYER against each other -- the host
    # (rank 0) from the seat stamps, per layer the two partners' arrivals (med/p90) and |seat1-seat0|, per round the UPPER BOUND
    # of a balancing gapdyn_mean_ms = 1/2 x SUM_l mean|seat1-seat0|, and the gain of a STATIC redistribution gapsum_med_ms
    # (max - mittel of the medians, <= gapdyn, review 1105); each peer its OWN per-layer compute. Aggregates existing vectors, no
    # new stamp / no sync (bit-identical). Default ON; off = no accumulator, no line.
    FLLIPER_FORMHP_PEERSKEW = EnvBool(True)
    # one PEERSKEW line per this many GRAPHCLOCK / PEERGRAPH lines (default 8 = ~1024 decode rounds = ~64 per-layer samples, a real p90)
    FLLIPER_FORMHP_PEERSKEW_LINES = EnvInt(8)
    # formhp-roundclock-1107 (A): with N > 2 partners the N-partner exchange endpoint gets a per-seat seen table [L, 6] (one %globaltimer
    # word per seat and layer, written by thread 0 of the tier-skip wait / the tail's leader beside the two GRAPHCLOCK seat words);
    # FORMHP-PEERSKEW then carries seatK_med_us for EVERY seat (not "seat1 = the latest of seats 1..N-1") + last_share (which seat the
    # host waited for last). Two partners: no table, the legacy kernels, the line as before. Default ON; 0 = no table.
    FLLIPER_FORMHP_SEAT_TRACE = EnvBool(True)
    # formhp-roundclock-1107 (B): FORMHP-PEER-ROUNDCLOCK of every partner process (3080 peer graph loop, V100 peer serve loop): one line per
    # this many rounds with wait / compute / put ms (p50/p90) and rows per round; 0 = off. The V100 peer reads the same name from its env.
    FLLIPER_FORMHP_PEER_ROUNDCLOCK = EnvInt(256)
    # formhp-v100-formats-1107: the V100 partner's expert path of any checkpoint format (formhp_v100_forms; the V100 peer reads the same names from
    # its env). ACT_PRECISION = the activation precision per format and card class: one value (fp16 | q8_1), pairs (gguf=q8_1,nvfp4=fp16) and
    # an optional card-class prefix (v100:gguf=fp16); empty = the format's default (GGUF q8_1 like llama.cpp, the rest fp16; the V100 has no bf16).
    # V100_ACT = the old name of the same switch (still read when ACT_PRECISION is empty). V100_FORM: auto | grouped (force the generic NVFP4 form).
    # V100_BW_GBS = the HBM bandwidth the FEATURE-EFFECT floor of the V100 expert pass uses (datasheet 900 GB/s).
    FLLIPER_FORMHP_ACT_PRECISION = EnvStr("")
    FLLIPER_FORMHP_V100_ACT = EnvStr("")
    FLLIPER_FORMHP_V100_FORM = EnvStr("auto")
    FLLIPER_FORMHP_V100_BW_GBS = EnvFloat(900.0)
    # formhp-roundclock-1107 (D): FORMHP-COLD-SOURCE -- every this many drained decode rounds the cold experts (tier CPU, routed > 0) are
    # split by the source of their CPU row: lent (chunk-room lend victims) / reserve (other RESERVE rows) / cpu / copy (S5e prefill copies);
    # one line per 64 samples + FEATURE-EFFECT cold-source. 0 = off.
    FLLIPER_FORMHP_COLD_SOURCE = EnvInt(16)
    # formhp-peerchain-1029 (formhp_xchg_kernels.cu formhp_xchg_peer_wait_cls_kernel, FORMHP-PEERCLS, P2.6 step 2a): the peer round graph's
    # classify (Triton) and weight mask (torch.where) run inside the wait kernel that just copied the request: 2 graph nodes fewer per layer,
    # same integers / float bits (boot self-test against classify_lookups + where on every layer; a failure = the separate kernels, named).
    # 0 = the separate classify + where (A/B).
    FLLIPER_FORMHP_PEER_CLS_FOLD = EnvBool(True)
    # formhp-d2d-1029 (formhp_xchg_kernels.cu formhp_xchg_peer_putgrid_kernel, FORMHP-PEERPUTGRID): the 3080 peer's partial put into the 5090's
    # BAR1 as a grid of up to 32 blocks instead of ONE block (formb187b: ~10-12 GB/s from one SM against a ~28.8 GB/s Gen4 x16 posted-write
    # ceiling). Same 16-B stores, same header and flags; armed by a
    # boot self-test against the one-block put in a local window (FORMHP-PEERPUTGRID line). 0 = the one-block put (A/B).
    # vorerst AUS bis der Peer-Weg auf D2D-Physik ist (A/B formb192 vs 192e: an = bs6 37,4 / aus = 32,4 ms,
    # peer_rtt 15-18 ms statt <= 8). WIEDER EINSCHALTEN, sobald peer_rtt <= 8 ms und peer_wait bs6 <= 3 ms am Metall belegt sind
    # (it is to be switched on again then).
    FLLIPER_FORMHP_PEER_PUT_GRID = EnvBool(False)
    # formhp-d2d-1029: the grid put's block cap (formhp_peer_graph.putgrid_block_cap; 1..32, default 8: a few blocks reach the link, 30
    # only add fences and done counts -- formb192 payload_us 29-43 at 30 blocks vs 12-15 at one)
    FLLIPER_FORMHP_PEER_PUT_GRID_BLOCKS = EnvInt(8)
    # formhp-d2d-1029 (formhp_graph_ops.kernel_no_readback_on): the captured decode kernels' puts (host request put, peer partial put) order
    # payload -> flag by the system fence + release.sys flag alone, without the extra non-posted read-back (~1-2 us per put across the
    # switch); the copy-engine / prefill path keeps it. 0 = read-back. Basis (Q1 review 29.10., corrected): visibility on this topology is
    # established (barlink-visibility-1023 section 9: 98 tries with RO on, slot complete at the first scan after the flag; the old "flag
    # before payload" signature was a geometry bug, fix a3b96b9376); the D2D bench 29.10. 13:32 is a smoke result only (16 000 valid rounds,
    # 5090<->3080B 64 B invalid, stand-in Triton kernel with a fence per warp, <= 64 KiB, last word only, no parallel load, RO not recorded).
    # Per boot: FORMHP-PEER-ORDER (FLLIPER_FORMHP_PEER_ORDER) probes the real puts and gives a failing edge its read-back back.
    FLLIPER_FORMHP_KERNEL_NO_READBACK = EnvBool(True)
    # formhp-d2d-1029 (layers/moe/formhp_peer_order.py, FORMHP-PEER-ORDER): before the captures, the real put kernels (FENCE_ONCE, no
    # read-back) run on all four production edges at once (8 rows ~41 KB, max decode rows ~250 KB), every payload word checked after the
    # flag; a failing edge gets the read-back back for exactly that edge (named), rank 0 decides, every rank applies. 0 = no probe (named:
    # the puts run UNTESTED). Rounds per row size / deadline of one wait:
    FLLIPER_FORMHP_PEER_ORDER = EnvBool(True)
    FLLIPER_FORMHP_PEER_ORDER_ROUNDS = EnvInt(4096)
    FLLIPER_FORMHP_PEER_ORDER_DEADLINE_MS = EnvInt(250)
    # formhp-quiet-1224 (formhp_exchange.silent_s, formhp_devorder._Scan): seconds a prompt pass waits for the next answer of any partner card before it ends by name, once the boot's warm phases have
    # their verdict (0 = FLLIPER_FORMHP_PEER_DEADLINE_S, as until then); seconds after which the silence is said in the log (0 = never)
    FLLIPER_FORMHP_PEER_SILENT_S = EnvFloat(60.0)
    FLLIPER_FORMHP_PEER_QUIET_S = EnvFloat(10.0)
    # formhp-d2d-1029 (formhp_graph_ops.kernel_fence_once_on): the captured put kernels order payload -> flag / done count by the block barrier
    # + ONE system fence of thread 0 instead of a membar.sys per thread (formb192 peer grid put at 48 rows: payload 29-43 vs 12-15 us one
    # block, peer_wait bs6 7.4-10.3 vs 2.2-3.0 ms). Bytes unchanged. 0 = a fence per thread.
    FLLIPER_FORMHP_KERNEL_FENCE_ONCE = EnvBool(True)
    # formhp-d2d-1029 (formhp_zc.PeerZc.add_bf16, FORMHP-ZC-FOLD): a 3080 adds its ZC share into its bf16 partial with ONE kernel instead of
    # acc.zero_() + the fp32 combine + part.add_(acc) (formb194 PEERGRAPH split_tail 15.4 / 18.4 us a layer at bs1 / bs6, every layer, owned
    # or not). Bit-identical (fold_selftest on the card before the capture; a failure keeps the three steps, named). 0 = the three steps.
    FLLIPER_FORMHP_ZC_FOLD = EnvBool(True)
    # formhp-moewin-1029 (layers/moe/formhp_moe_lean.py, FORMHP-MOE-LEAN): the captured windows' tier call (host call_add, peers
    # call_bf16_masked) runs the Marlin chain without the second weight mask (ids>=0 / zeros_like / where), with ONE zeroed lock workspace
    # for every captured call (no memset per call) and one epilog kernel for cache3.zero_ + moe_sum_reduce (+ host: fp32 widen + shared
    # add). Bit-identical, boot self-test against fused_marlin_moe_impl (a mismatch = the old chain, logged). 0 = the old chain.
    FLLIPER_FORMHP_MOE_LEAN = EnvBool(True)
    # v100-1223 (FORMHP-WINDOW-ONE, layers/moe/formhp_window_one.py): the experts of a decode window on a 3080 and on the 5090 in ONE kernel start instead of align / two products / activation / sum.
    # Each card's boot tests it against FP64 and times both ways in recorded graphs, row count by row count: auto = the faster one | 1 = every window once it passed | 0 = today's chain. Read when a
    # window is recorded.
    FLLIPER_FORMHP_WINDOW_ONE = EnvStr("auto")
    # v100-1225 (a search, empty by default; read at the start): the row count up to which a card takes the one start, one number a rank ("45,64,45" = the 5090 and two 3080s), instead of the border
    # its race measured, which moves from start to start. An empty place = the race.
    FLLIPER_FORMHP_WINDOW_ONE_UPTO = EnvStr("")
    # FORMHP-PF-OWN, layers/moe/formhp_pf_own.py: in a wide prompt pass the partner cards compute some of the host card's own experts too, for the window only (nothing moves):
    # auto = as many as the passes' own times say | 0 = none, as before | <n> = that many a layer. Read at every pass.
    FLLIPER_FORMHP_PF_OWN = EnvStr("auto")
    # v100-1223: a partner's window hands the expert pass's sums to the put kernel in the precision they are in (FP32 from FORMHP-WINDOW-ONE and from a V100's passes); the put rounds them to the
    # wire's BF16. 0 = rounded in front of it, on a V100 by a start of its own, as before.
    FLLIPER_FORMHP_PEER_OWN_PRECISION = EnvBool(True)
    # v100-1224 (a measurement, off by default): the row counts a partner card records TWICE, its experts in one kernel start and in today's chain ("8,64" = one session and eight). The switch file's
    # FLLIPER_FORMHP_PEER_ONE_START = 0 | 1 then picks the recording from the next round on: both ways in ONE running server. Each costs one more recorded round of the card's memory; the plan books them
    # with the other recordings (formhp_construct.peer_ladder_rungs_for). GGUF experts: as many side by side as the start has chosen for the card (expfmt/kernel_impl/gguf_side), and eight.
    FLLIPER_FORMHP_PEER_BOTH_ROWS = EnvStr("")
    # v100-1226 (FORMHP-PLAIN-ROUND, formhp_peer_graph): a partner card records the rounds of 1 to 8 whole answers once more without the steps for experts in host RAM (five kernel starts a layer), and
    # replays that recording where the host's announcement gives it none. 0 at the boot = no second recording; 0 in the switch file = the steps in every round, as before.
    FLLIPER_FORMHP_PEER_PLAIN_ROUND = EnvBool(True)
    # v100-1226 (FORMHP-ZC-BESIDE, layers/moe/formhp_zc.arm_beside): the host card's kernels for experts in host RAM (four starts a layer, in every round) run on the shared expert's stream and add into its
    # update, not behind the card's own experts. Read once, before the rounds are recorded. 0 = behind them, as before.
    FLLIPER_FORMHP_ZC_BESIDE = EnvBool(True)
    # formhp-reviewm-1031 (H1, narrower emergency brake than MOE_LEAN): 0 = the lean chain serves ONLY NVFP4 and INT4 sym g128 (its scope
    # before formhp-leanfmt-1031); every other expert format (zero points, act_order, int8, fp8, other group sizes) takes the
    # fused_marlin_moe_impl chain. Default ON (formhp-leanfmt-1031: one generic path).
    FLLIPER_FORMHP_MOE_LEAN_FMT = EnvBool(True)
    # formhp-p3-1107: the lean chain's silu_and_mul and the cache3 zero_ are ONE launch (formhp_moe_lean._act_zero_kernel):
    # one graph node less per layer on every peer and the host tier. Default ON (new feature); 0 = the two launches.
    FLLIPER_FORMHP_MOE_LEAN_ACT_FUSE = EnvBool(True)
    # formhp-p3-1107 FEATURE-EFFECT p3-peer-chain (formhp_p3_effect): PEERGRAPH turn_layer_us at bs1 against 55 us. Default ON.
    FLLIPER_FORMHP_P3_EFFECT = EnvBool(True)
    # formhp-moewin-1029 (FORMHP-SHARED-SIDE): the late shared expert of a CUDA window runs on a side stream (fork after the put / door
    # requests, join right before the host tier's epilog adds it; Basalt verify.cpp sh_stream / ev_join_). Same ops, same inputs, same
    # sum order: bit-identical. Whether it pays depends on SMs left beside the host Marlin grid: GRAPHCLOCK host_split_order=side shows
    # host_shared overlapping host_marlin. 0 = the shared expert in line, as before.
    FLLIPER_FORMHP_SHARED_SIDE = EnvBool(True)
    # formhp-d1overlap-1031 (D1b, srt/formhp_l2pf.py + jit_kernel/csrc/l2_prefetch.cuh; Basalt verify.cpp:2904-2937): at the end of each window the NEXT layer's dense
    # weights go into L2 (cp.async.bulk.prefetch.L2, side stream forked inside the capture, joined once per round) while the DRAM is idle -- a cache hint,
    # bit-identical. Default ON (D1 "Ja" 31.10.); 0 = Notaus. MIB: bytes per layer (0 = a third of the card's L2); CTAS: issuing CTAs
    # (one thread each); MIN_KIB: tensors below this are not prefetched.
    FLLIPER_FORMHP_L2PF = EnvBool(True)
    FLLIPER_FORMHP_L2PF_MIB = EnvInt(0)
    FLLIPER_FORMHP_L2PF_CTAS = EnvInt(8)
    FLLIPER_FORMHP_L2PF_MIN_KIB = EnvInt(256)
    # nemochonk-1221 (k49) + qwen-v100-1223: the fork right before the window's tail wait instead of behind the window (0 = as before, a switch of the boot), the requests a step at a time until the wait
    # is over, and a second fork beside the layer's block. MIB (above): the most bytes beside the wait -- 0 = two thirds of the card's L2 where a layer begins with a hyper-connection read, else a third; MID_MIB: beside the block, 0 = a third; below 0 = none; LEAD_US: how long the
    # requests go on behind the wait (-1 = 20 where a layer begins with a hyper-connection read, else 0). These three also in the switch file: the recorded rounds read them on the card.
    FLLIPER_FORMHP_L2PF_AT_TAIL = EnvBool(True)
    FLLIPER_FORMHP_L2PF_MID_MIB = EnvInt(0)
    FLLIPER_FORMHP_L2PF_LEAD_US = EnvInt(-1)
    # formhp-pdldense-1029 (FORMHP-PDL-DENSE): the dense Triton kernels (W8A16 GEMV, GDN in_proj, GDN gnorm+out_proj, hc mix K2) launch with the
    # programmatic attribute and wait first, graded by the boot self-test FORMHP-PDL-SELFTEST (layers/formhp_pdl.py). Default ON again since
    # formhp-d1overlap-1031: it was OFF from formb191 (29.10.)
    # -- the root was very probably the atomics-aligned moe_align_block_size; determinism of the inference is not
    # a goal, so the metal gate judges coherence. 0 = plain launches, no self-test (Notaus). devtools/pdl_ab_check.py stays the metal gate
    # (whole-round COHERENCE over N greedy runs + GRAPHCLOCK dense_ms). The Triton router stays off on sm_12x ([nan-49], FLLIPER_PDL_ON_SM12).
    FLLIPER_FORMHP_PDL_DENSE = EnvBool(True)
    FLLIPER_FORMHP_PDL_TRIGGER = EnvStr("early")  # early | end | off: where the dense kernels hint their dependents (A/B bisect)
    FLLIPER_FORMHP_PDL_KINDS = EnvStr("")  # comma list gemv,gdn_in,gdn_out,hc_up carrying the attribute; empty = all (A/B bisect)
    # formhp-pdldense-1029 (Q1 condition): the weight L2-prefetch ahead of the PDL wait in the dense kernels (columns clamped to K - 1). Default ON;
    # 0 = wait without the preload (A/B against the preload).
    FLLIPER_FORMHP_PDL_PRELOAD = EnvBool(True)
    # formhp-window-1026: each peer's flag loop writes one FORMHP-PEERCLOCK line every N rounds (spin / deliver / classify /
    # experts / send per round, CUDA events around the expert pass on sampled rounds). 0 = off.
    FLLIPER_FORMHP_PEERCLOCK_EVERY = EnvInt(64)
    # formhp-peerdev-1026 (formhp_peer_graph.py): each Form B PEER serves a decode round as ONE captured graph (device spin on the
    # request flag, classify, Marlin, zero-copy partial put, x48 layers); Python only arms + replays it per round. ON by default; 0 = the
    # eager Python flag loop (A/B). Captured at construction (before the boot agreement), any failure = named eager fall-back.
    FLLIPER_FORMHP_PEER_GRAPH = EnvBool(True)
    # formhp-pf3080-1110 (formhp_peer_pfgraph.py): the peers' PREFILL windows (several chunks / more rows than a decode window) as graph PIECES
    # (wait_pf -> classify -> Marlin at a fixed width -> put_pf, the V100's piece pattern and kernels), captured behind the decode graphs. ON by
    # default; 0 = the eager Python flag loop serves every prefill window (A/B). Any refusal is named and counted (eager_prefill).
    FLLIPER_FORMHP_PEER_PFGRAPH = EnvBool(True)
    # formhp-peerdev-1026: row counts the peers capture ("" = the host's decode buckets, formhp-bs6-1026: bs x verify width for every
    # --cuda-graph-bs-decode size, e.g. 8,16,..,48; else e.g. "4,8"); other counts run eagerly
    FLLIPER_FORMHP_PEER_GRAPH_ROWS = EnvStr("")
    # formhp-peerdev-1026: FORMHP-PEERGRAPH line (per-layer device stamps of the peer window): one sample every N rounds, one line per
    # LINE samples. 0 = off (the trace table is then not wired).
    FLLIPER_FORMHP_PEERGRAPH_EVERY = EnvInt(16)
    FLLIPER_FORMHP_PEERGRAPH_LINE = EnvInt(8)
    # formhp-peerpipe-1026 (Basalt multi-GPU decode pattern, formhp_graph_window.py): the shared expert of a captured decode window runs
    # AFTER the requests to the peers and the CPU door are out, i.e. on the 5090 while the 3080s and the CPU compute (Basalt runs it on a side
    # stream; here the 5090 would only spin there). Same op, same inputs, same sum order: bit-identical. ON by default; 0 = before the put (A/B).
    FLLIPER_FORMHP_SHARED_LATE = EnvBool(True)
    # formhp-peerpipe-1026 (D2a, Basalt dec_moe "wait only where the layer has entries"): the captured window waits on a peer seat / the CPU
    # door only in layers where that tier HAS lookups (the host counts them from its tier-map row on the device; a skipped wait is settled
    # by the next layer's store, the last layer always waits). Boot self-test of the device count (FORMHP-TIERSKIP), failure = the
    # always-wait kernels with a named line. ON by default; 0 = always wait (A/B).
    FLLIPER_FORMHP_TIER_SKIP = EnvBool(True)
    # formhp-fenster-1027 (DOOR-ROWS): the captured window's door tail as ONE kernel -- after the CPU's DONE only the rows with a
    # CPU-tier lookup are read over PCIe (the CPU writes +0.0f into the others), added into the window sum and cast to bf16 (formb75:
    # add 2.76 ms a window, all 16 rows x 2560 f32 copied, then total.add_ and the cast as two more kernels). Armed after its boot
    # self-test (FORMHP-DOOR-ROWS line); 0 = wait+copy, add, cast.
    FLLIPER_FORMHP_DOOR_ROWS = EnvBool(True)
    # formhp-barput-1029 (FORMHP-PUTGRID, formhp_xchg_kernels.cu): the fused put+door of a captured MoE window as a GRID -- h is read once
    # from VRAM (`unroll` loads in flight per thread) and stored to every destination of the layer (both peers' request slots, the door)
    # from many SMs; byte-identical to put_skip + store_credit (formb178d: put 1.55 ms a bs6 round = 32 us a layer: one block walked h
    # once per seat with one dependent L2 round trip per 4 KiB step, the door block a third time). Armed after FORMHP-PUTDOOR and its own
    # boot self-test (FORMHP-PUTGRID line); 0 = the two-block put+door launch.
    FLLIPER_FORMHP_PUT_GRID = EnvBool(True)
    # v100-1224 (FORMHP-DOOR-EARLY, formhp_door_kernels.cuh formhp_door_settle_ask): the grid put's leader asks for the CPU's answer to the layer before (the flag and the slot's trailer, in the host's
    # memory) at its first step instead of one after the other when it settles the door: 3.1 us of every put behind a layer without CPU lookups (Qwen, start 16: 47 of 48). Armed after its boot
    # self-test, where it is quicker (FORMHP-DOOR-EARLY line); 0 = as before.
    FLLIPER_FORMHP_DOOR_EARLY = EnvBool(True)
    # formhp-barput-1029: the grid put stores the h of a door row only where the CPU reads it -- the first 16 rows of every request (the
    # CPU's warm predictor, kWarmMaxTok) and every row with a CPU-tier id (tier_run reads no other row): at bs6 (48 rows) and the usual few
    # cold lookups ~2/3 of the door's 240 KiB a layer stay off the 5090's link. The window output is unchanged (the CPU reads the same
    # bytes). Where the CPU has no such predictor (FORMHP-CPU-WARM off: DeepSeek-V4.1), only the rows with an id, whatever their number. 0 = every door row (the byte-identical slot).
    FLLIPER_FORMHP_PUT_GRID_DOOR_SPARSE = EnvBool(True)
    # v100-1224 (FORMHP-TAIL-SHARED, formhp_graph_ops.bind_tail_shared): the grid tail below adds the shared expert's update with the partners' partials; before, the 5090 added it in a kernel of its own
    # behind its experts (11.7 us of every layer at 8 rows, 23 at 64 on the Qwen, host_add_ms). Armed after its boot self-test (FORMHP-TAIL-SHARED line); 0 = as before.
    FLLIPER_FORMHP_TAIL_SHARED = EnvBool(True)
    # FORMHP-GC-QUIET (pdflip/gc_instrument.Quiet): in a Form B server's processes the garbage collector's full pass runs where nobody waits for it (0.3 s without work; every 120 s at the most when there
    # is work all the time) and freezes what is left, so it stays as short as at the start. 0 = CPython's own schedule, with at most FLLIPER_FORMHP_GC_REFREEZE_MAX freezes behind long ones.
    FLLIPER_FORMHP_GC_QUIET = EnvBool(True)
    # v100-1224 (FORMHP-TAIL-QUICK, formhp_xchg_kernels.cu formhp_tail_quick): a block of the grid tail reads every word of the exchange at once and then the partials, instead of one read behind the other in
    # the first block and a word to the rest (12 us a layer with every answer there: peer_wait + door_wait + add). Layers with an expert of the CPU's and a round's last one go the old way.
    # Armed after its boot self-test and a race with the tail as it was (FORMHP-TAIL-QUICK line); 0 = as before.
    FLLIPER_FORMHP_TAIL_QUICK = EnvBool(True)
    # FORMHP-ARRIVED (layers/moe/formhp_arrived.py, formhp_xchg_kernels.cu): a partner card that does not promise to see other cards' writes in their order (a 3080, a V100 with its window in its own
    # memory) looks whether every byte of a decode request is there behind its flag, waits for what is not and counts it; of a request whose rows were not all sent, whether every row that was. Armed after
    # its self-test on the card (FORMHP-ARRIVED line); 0 = it goes by the flag alone.
    FLLIPER_FORMHP_ARRIVED = EnvBool(True)
    # formhp-barput-1029 (FORMHP-TAIL): peer wait + door wait + ONE add pass + bf16 cast of a captured MoE window as one GRID launch -- the
    # same fp32 adds in the same order (host, peer seat 0, seat 1, CPU row or +0.0f), total read and written once (formb178d: add 1.77 ms a
    # bs6 round = 37 us a layer in two one-block kernels with serial trips). Armed after DOOR-ROWS and its own boot self-test
    # (FORMHP-TAIL line); 0 = wait_add_skip + wait_add_rows.
    FLLIPER_FORMHP_TAIL_GRID = EnvBool(True)
    # qwen-v100-1223 (FORMHP-SEATROWS, layers/moe/formhp_seat_rows.py): in a decode round a partner card (until 29.12.: the V100s alone) gets, and answers, only
    # the rows with a lookup in its tier -- Qwen 23.12., a V100 on Gen3 x2: 326 us a layer for the way there and back at 48 rows, the last card in 84 % of the layers. Armed after
    # FORMHP-PUTGRID and FORMHP-TAIL and its own boot self-tests on both cards; auto | 0 = every row (armed all the same) | a comma list of seats; the switch file changes it while the
    # server runs, whatever the boot began with. off at the boot = neither tested nor armed. In a start with FORMHP-RAM-SHARE on seats 0 and 1 get every row whatever stands here.
    FLLIPER_FORMHP_SEAT_ROWS = EnvStr("auto")
    # qwen-v100-1223: the way there of the same rule: a partner fetches only the rows that were sent (its window lies in the host's memory: 222 us a layer at 64 rows over x2 with the rule and without,
    # until the evening of 23.12.) | 0 = every row, as before. Read by the partner while it runs (switch file).
    FLLIPER_FORMHP_SEAT_ROWS_FETCH = EnvStr("1")
    # qwen-v100-1223 (formhp_plan.v100_rank_graph_mib_per_rung): the MiB the plan books for one decode graph of a V100 world member. "" = by what the card's graphs hold: 6.25 with one kernel start a
    # stage (measured 5.28 in every Qwen boot since 18.11.), else 16; a number = that price for every V100 (16 = the booking of before).
    FLLIPER_FORMHP_V100_RUNG_MIB = EnvStr("")
    # qwen-v100-1223 (formhp_construct._host_layer_floor): the fewest experts the plan leaves on the 5090 in any layer. "" = as many as the arena's virtual headroom needs to be unmapped at its birth
    # (formhp_va_head.layer_floor; Qwen: 75); 1 = no bound, the plan as before.
    FLLIPER_FORMHP_HOST_LAYER_FLOOR = EnvStr("")
    # formhp-fenster-1027: a swap COMMIT part lands at least as many experts per lane as its measured fixed cost (sync, CPU-row
    # bookkeeping, flip, record; each 3080 applies the record before its layer 0) would land at the measured rate (formb75: 64
    # parts a job x 2.4 ms fixed, a control record in ~77 % of the rounds, layer-0 peer wait 2.6-2.9 ms). 0 = budget alone (A/B).
    FLLIPER_FORMHP_SWAP_COMMIT_AMORTISE = EnvBool(True)
    # formhp-peerpipe-1026 (D2b, Basalt: the peer kernel is started BEFORE the host graph and waits per layer on the doorbell): a detached
    # peer launches its round graph (predicted row count = the last round's) as soon as it is at a round boundary; layer 0 spins on the device
    # until the host's request lands (no Python poll + header read + launch after it: formb31 arm_us ~427). Rows / prefill / a pending control
    # record decline unconsumed -> the classic arm. Boot self-test (FORMHP-PEERPREARM) of the mirror release. ON by default; 0 = classic.
    FLLIPER_FORMHP_PEER_PREARM = EnvBool(True)
    # formhp-peerpipe-1026: an armed peer spin with no request for this long is released (soft, never inside a started round): an idle server
    # does not keep a resident kernel on the 3080s; the first round after it arms classically. 0 = never release.
    FLLIPER_FORMHP_PEER_PREARM_IDLE_S = EnvFloat(0.5)
    # formhp-pfwarm-1030: the CUDA-free release of an idle armed spin. The armed round's poll thread is its only releaser (mirror words);
    # when that thread sits inside a CUDA call that waits for the driver lock (another thread's lazy module load waiting for the context to
    # drain -- which waits for this very spin: formb211 1030_225003), a watchdog thread writes the soft IDLE word into the mapped mirror (a
    # plain host store) once the poll thread has not iterated for FLLIPER_FORMHP_PEER_IDLE_WATCHDOG_S. Same verdict as the idle release (the
    # next round arms classically). Default ON; 0 = off.
    FLLIPER_FORMHP_PEER_IDLE_WATCHDOG = EnvBool(True)
    FLLIPER_FORMHP_PEER_IDLE_WATCHDOG_S = EnvFloat(1.0)
    # formhp-peerrtt-1027: a pre-armed round that meets a pending control record DECLINES, and the armed 48-layer graph then DRAINS (every
    # layer's classify / Marlin nodes still run) before the classic arm can relaunch -- ~2.7-4 ms on the host's layer-0 peer wait per declined round
    # (formb69: 77 % of the rounds carry a cascade record, peer_wait 4.4 ms vs 1.7 ms of the pre-arm-less 12:37 boot). The peer therefore arms only
    # while the EWMA of "a record was pending at the round start" is below this share (break-even ~9 %: a decline costs ~3 ms, an armed
    # round saves ~0.3 ms); every round, armed or classic, feeds the EWMA, so a quiet cascade re-arms by itself. ON by default (the pre-arm
    # stays on); 1.0 = arm every round (the old behaviour, A/B); 0 = never arm.
    FLLIPER_FORMHP_PEER_PREARM_CTRL_MAX = EnvFloat(0.10)
    # formhp-decodeutil-1026: FORMHP-CARDLOAD line (formhp_cardload.py) -- load of every card per decode-window phase (busy / spin /
    # outside the verify graph), written next to each FORMHP-GRAPHCLOCK (host) and FORMHP-PEERGRAPH (peer) line. ON by default; 0 = off.
    FLLIPER_FORMHP_CARDLOAD = EnvBool(True)
    # formhp-v-1025 (formhp_graph_window.py): the Form B HOST captures its decode / verify windows into CUDA graphs (device-only window
    # program: put / door / wait kernels, device round counter). ON by default; 0 = the eager Python flag/door window (A/B, no CUDA).
    FLLIPER_FORMHP_GRAPH = EnvBool(True)
    # formhp-pfgraph-1026 (formhp_pfgraph.py): the Form B HOST captures its small prefill chunks as breakable CUDA graphs (dense layers
    # replayed, every MoE window / attention / GDN core / QSA indexer / PLE layer an eager break on the live rows). Boot self-test per
    # bucket (replay vs eager on other token ids, and the replay must be measurably faster), a failing bucket or
    # capture runs eager by name (FORMHP-PFGRAPH lines). ON by default; 0 = every prefill eager as before (A/B). Needs FLLIPER_FORMHP_GRAPH.
    FLLIPER_FORMHP_PFGRAPH = EnvBool(True)
    # formhp-pfgraph-1026: captured prefill token buckets (csv, ascending; a chunk pads up to the next one, larger chunks stay eager)
    FLLIPER_FORMHP_PFGRAPH_BUCKETS = EnvStr("64,96,128,192,256,384,512")
    # formhp-pfgraph-1026: a bucket is served by its graph only when the boot self-test measured replay < (1 - this) x eager. 0 since 23.12.2026 (no minimum gain of our own): any gain that
    # stands out of the clock's scatter, less what the bucket's memory costs in experts (formhp_pfgraph.paired, worth_their_memory).
    FLLIPER_FORMHP_PFGRAPH_MIN_GAIN = EnvFloat(0.0)
    # formhp-v-1025: cache dir of the built libformhp_graph_kernels.so ("" = <tmp>/flliper_formhp_graph_lib)
    FLLIPER_FORMHP_GRAPH_LIB_DIR = EnvStr("")
    # #31468 metal check: run the first N DFLASH decode rounds under torch's
    # sync-debug "warn" mode; logs DFLASH-SYNC-ROUND (count per round) and each
    # implicit host-sync call site once (DFLASH-SYNC-SITE). 0 = off.
    FLLIPER_DEBUG_DFLASH_SYNC_TRACE = EnvInt(0)
    # R12 (fLLiper release table row 12, mem_cache/form_a_host_shadow.py): on
    # a Form A D group every rank keeps the same host and anchor entries. A
    # worker keeps its byteless host rows as long as TP0 holds them (no transit
    # release at the store ack or after a load-back, no host eviction of its
    # own); TP0's own host drops (failed arena rebind, H19 displacement, its
    # evict_host, a refused backup) ride the tp<-reqs request broadcast and
    # every rank applies them before the pass's requests; a worker's 0-byte
    # anchor pool gets 2 x FLLIPER_HICACHE_ARENA_MAMBA_SLOTS rows. Only read
    # with an installed Form A role plan whose host is TP rank 0; False =
    # byte-identical to d1c7094ba6.
    # UNIFY: default per profile (qsa_forma D = nextflash on, qwen27b off); on
    # without a form (the NF code default).
    FLLIPER_PDFLIP_ENABLE_FORM_A_HOST_SHADOW = EnvBool(
        _profile_default("FLLIPER_PDFLIP_ENABLE_FORM_A_HOST_SHADOW", True))
    FLLIPER_HICACHE_NIXL_BACKEND_STORAGE_DIR = EnvStr(None)
    # Enable O_DIRECT when opening NIXL POSIX backend files (bypasses OS page cache).
    # Disable with FLLIPER_HICACHE_NIXL_USE_DIRECT_IO=0 or via the
    # "use_direct_io": false key in --hicache-storage-backend-extra-config.
    FLLIPER_HICACHE_NIXL_USE_DIRECT_IO = EnvBool(True)
    FLLIPER_HUGEPAGE_SIZE = EnvStr("")
    # Staging buffer for heterogeneous TP KV transfer
    FLLIPER_DISAGG_STAGING_BUFFER = EnvBool(False)
    FLLIPER_DISAGG_STAGING_BUFFER_SIZE_MB = EnvInt(64)
    FLLIPER_DISAGG_STAGING_POOL_SIZE_MB = EnvInt(4096)
    # TODO(yangminl): remove FLLIPER_STAGING_USE_TORCH and the torch fallback in
    # staging_buffer.py once Triton kernels are fully validated in production.
    FLLIPER_STAGING_USE_TORCH = EnvBool(False)
    # Mooncake KV Transfer
    FLLIPER_MOONCAKE_CUSTOM_MEM_POOL = EnvStr(None)
    ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE = EnvBool(False)
    ASCEND_NPU_PHY_ID = EnvInt(-1)
    FLLIPER_MOONCAKE_SEND_AUX_TCP = EnvBool(False)
    FLLIPER_ENABLE_FAILED_SESSION_PROBE = EnvBool(False)
    FLLIPER_FAILED_SESSION_PROBE_INTERVAL_S = EnvFloat(30.0)

    # Mooncake Store
    FLLIPER_HICACHE_MOONCAKE_CONFIG_PATH = EnvStr(None)
    FLLIPER_HICACHE_MOONCAKE_REUSE_TE = EnvBool(True)
    MOONCAKE_MASTER = EnvStr(None)
    MOONCAKE_CLIENT = EnvStr(None)
    MOONCAKE_LOCAL_HOSTNAME = EnvStr("localhost")
    MOONCAKE_TE_META_DATA_SERVER = EnvStr("P2PHANDSHAKE")
    MOONCAKE_GLOBAL_SEGMENT_SIZE = EnvStr("4gb")
    MOONCAKE_PROTOCOL = EnvStr("rdma")
    MOONCAKE_DEVICE = EnvStr("")
    MOONCAKE_MASTER_METRICS_PORT = EnvInt(9003)
    MOONCAKE_CHECK_SERVER = EnvBool(False)
    MOONCAKE_STANDALONE_STORAGE = EnvBool(False)
    MOONCAKE_ENABLE_SSD_OFFLOAD = EnvBool(False)
    MOONCAKE_OFFLOAD_FILE_STORAGE_PATH = EnvStr(None)

    # MoRI KV Transfer
    # Send CPU-resident AUX data via RDMA instead of ZMQ TCP (default: TCP).
    FLLIPER_MORI_SEND_AUX_RDMA = EnvBool(False)
    # Number of RDMA Queue Pairs (QPs) used per transfer operation. Higher
    # values can increase parallelism and bandwidth utilization.
    FLLIPER_MORI_QP_PER_TRANSFER = EnvInt(4)
    # Number of RDMA work requests posted in a single batch to each QP. Larger
    # batch sizes reduce per-operation overhead and improve throughput at the
    # cost of higher latency. -1 selects automatic sizing based on the number
    # of merged work requests and available endpoints.
    FLLIPER_MORI_POST_BATCH_SIZE = EnvInt(-1)
    # Number of worker threads in the RDMA executor thread pool. More workers
    # can improve parallelism for large batch transfers across multiple QPs,
    # but excessive threads may cause contention.
    FLLIPER_MORI_NUM_WORKERS = EnvInt(4)
    # Number of sharded synchronous worker threads that drain KV transfers.
    # Also the bound on outstanding (posted-but-not-completed) transfers, so it
    # is the primary throttle keeping the RDMA send queue from overflowing.
    FLLIPER_MORI_TRANSFER_SHARDS = EnvInt(8)
    # Poll cadence (ms) at which a transfer worker wakes to check the SLA while
    # waiting for completion; real completion still wakes it immediately.
    FLLIPER_MORI_WAIT_POLL_MS = EnvInt(1000)
    # Per-transfer SLA (ms) before a KV transfer is failed; 0 disables the SLA
    # and relies on the RDMA retry-exceeded timeout only.
    FLLIPER_MORI_TRANSFER_TIMEOUT_MS = EnvInt(0)

    # AMD & ROCm
    FLLIPER_USE_AITER = EnvBool(False)
    FLLIPER_USE_AITER_AG = EnvBool(True)
    # Use reduce_scatter (instead of all_reduce + dp_scatter) for the equal-chunk
    # MAX_LEN DP-MoE combine. Default ON for ROCm/HIP (uses the aiter custom
    # symmetric-memory kernel), OFF elsewhere (would fall back to RCCL); override
    # explicitly to force on/off on any platform.
    FLLIPER_DP_USE_REDUCE_SCATTER = EnvBool(_default_hip)
    FLLIPER_USE_AITER_UNIFIED_ATTN = EnvBool(False)
    # Select the gate/up tile layout for AITER MoE: True -> interleave
    # (matches FlyDSL `gate_mode="interleave"` kernels), False -> separated
    # (matches `gate_mode="separated"`, the layout used by gptoss_fp4 tuned
    # configs and by Mxfp4MoEMethod's post-fix weight shuffle).
    FLLIPER_USE_AITER_MOE_GU_ITLV = EnvBool(True)
    # Fuse the `residual_add + RMSNorm + zero-pad` triplet that appears
    # before the MoE block for models whose MoE input hidden_size must be
    # padded up to a stride (e.g. GPT-OSS MXFP4 needs pad to multiple of
    # 256). When False (default) the pad runs as a separate
    # torch.nn.functional.pad call inside the MoE method. When True, the
    # aiter Triton kernel `fused_add_rmsnorm_pad` produces a padded
    # post-attention layernorm output in one launch and the MoE method
    # skips the explicit pad. Currently only takes effect on the
    # post_attention_layernorm path with aiter backend and TP=1.
    FLLIPER_AITER_FUSE_RMSNORM_PAD = EnvBool(False)
    # Physical layout for MHA KV cache. "nhd" (default) keeps the existing
    # (size, head_num, head_dim) per-token storage that
    # `aiter.mha.mha_batch_prefill_func`/`unified_attention` consume directly.
    # "vectorized_5d" allocates K as (num_blocks, H_kv, head_dim/x, page_size, x)
    # and V as (num_blocks, H_kv, page_size/x, head_dim, x) (x = 16 / dtype_size),
    # matching the SHUFFLE layout that aiter's CK FmhaBatchPrefill kernel and
    # `aiter.ops.triton.gluon.pa_decode_gluon` both consume natively. This is
    # the SHUFFLE KV layout that enables pa_decode_gluon for full-attn
    # decode without runtime permutes.
    FLLIPER_AITER_KV_CACHE_LAYOUT = EnvStr("nhd")
    FLLIPER_ROCM_FUSED_DECODE_MLA = EnvBool(False)
    FLLIPER_ROCM_DISABLE_LINEARQUANT = EnvBool(False)
    USE_ROCM_AITER_ROPE_BACKEND = EnvStr("0")
    FLLIPER_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK = EnvInt(4096)
    # Enable dual-stream MoE (shared experts vs routed experts) on the
    # ROCm/AITER path. Requires GPU_MAX_HW_QUEUES>=5 to avoid HW-queue serialization.
    FLLIPER_ROCM_USE_MULTI_STREAM = EnvBool(False)
    FLLIPER_HACK_FLASHMLA_BACKEND = EnvStr("tilelang")

    # MPS (Apple Silicon)
    FLLIPER_USE_MLX = EnvBool(False)
    FLLIPER_MLX_USE_CUSTOM_ROPE = EnvBool(False)
    FLLIPER_MLX_FUSE_SWIGLU = EnvBool(False)
    # Number of decode steps between periodic mx.clear_cache() calls.
    # Set to 0 to disable cache clearing entirely.
    FLLIPER_MLX_CLEAR_CACHE_STEPS = EnvInt(256)

    # NPU
    FLLIPER_NPU_DISABLE_ACL_FORMAT_WEIGHT = EnvBool(False)
    FLLIPER_NPU_USE_MULTI_STREAM = EnvBool(False)
    FLLIPER_NPU_USE_MLAPO = EnvBool(False)
    # Forward native implementation for activation gelu tanh for model Skywork-Reward-Gemma-2-27B-v0.2
    FLLIPER_NPU_FORWARD_NATIVE_GELUTANH = EnvBool(False)
    # Forward native implementation for gemma rms norm for model Skywork-Reward-Gemma-2-27B-v0.2
    FLLIPER_NPU_FORWARD_NATIVE_GEMMA_RMS_NORM = EnvBool(False)
    # Delay all-gather after qlora for better performance for Deepseek v3.2
    FLLIPER_USE_AG_AFTER_QLORA = EnvBool(False)
    # Master switch for the experimental TRT-LLM LoRA fast path; when OFF (default) every
    # fine-grained opt switch reads False, keeping non-experimental paths byte-identical.
    FLLIPER_EXPERIMENTAL_LORA_OPTI = EnvBool(False)
    # Quantize x to int8 in the dispatch operator
    DEEP_NORMAL_MODE_USE_INT8_QUANT = EnvBool(False)  # This argument is deprecated
    FLLIPER_NPU_FUSED_MOE_MODE = EnvInt(1)

    # MTHREADS & MUSA
    FLLIPER_MUSA_FA3_FORCE_UPDATE_METADATA = EnvBool(False)

    # Quantization
    FLLIPER_INT4_WEIGHT = EnvBool(False)
    FLLIPER_CPU_QUANTIZATION = EnvBool(False)
    FLLIPER_USE_DYNAMIC_MXFP4_LINEAR = EnvBool(False)
    FLLIPER_FORCE_FP8_MARLIN = EnvBool(False)
    # Marlin experts: how the thread blocks that share a slice bring their parts together. Off (default) = one after the other under a lock,
    # on every card. "1" = the atomic accumulate, on every card; no accepted run took it. MXFP4 experts never do. Read once per process
    # (layers/moe/fused_moe_triton/fused_marlin_moe.py resolve_atomic_add); the log names the branch and who chose it ("source=").
    FLLIPER_MOE_MARLIN_ATOMIC_ADD = EnvBool(False)
    # --fp4-gemm-backend native-mixed (Backlog #38): the kernel of an sm_8x rank.
    # "w4a8" (default): the registered W4A8 INT8 kernel on the
    # native bytes (N4D decode GEMV M<=48, N4A GEMM above; main model and draft).
    # "marlin" (opt-in): Marlin W4A16 on the SHARED native layout, content
    # permuted in place at every flip (nvfp4_marlin_inplace.py). BARRED since
    # 26.09. (wrong output), see FLLIPER_FP4_ALLOW_BROKEN_SM8X_MARLIN below.
    # Per-architecture expert backend of an NVFP4-expert checkpoint (ModelOpt
    # NVFP4 / MIXED_PRECISION with NVFP4 experts): sm_12x computes the experts
    # natively (flashinfer_cutlass W4A4), sm_8x/sm_90 through the Marlin FP4
    # repack (W4A16), each rank for its own card. Default ON; "0" keeps the
    # old single --moe-runner-backend value on every card. See
    # layers/quantization/nvfp4_moe_per_arch.py.
    FLLIPER_NVFP4_MOE_PER_ARCH = EnvBool(True)
    FLLIPER_FP4_NATIVE_MIXED_SM8X = EnvStr("w4a8")
    FLLIPER_FP4_NATIVE_MIXED_SM12X = EnvStr("flashinfer_cutlass")
    # NVFP4-SM8X-MARLIN-GUARD (26.09.): SM8X=marlin serves wrong output on the
    # current line and is refused; "1" runs it anyway, for DIAGNOSIS ONLY.
    FLLIPER_FP4_ALLOW_BROKEN_SM8X_MARLIN = EnvBool(False)
    # --moe-act-int8 on (H88, PLAN-H88-W4A8-1007): the compressed-tensors int4
    # (WNA16) MoE experts take int8 activations (W4A8) instead of 16-bit ones
    # (W4A16). Env form of the flag, either of the two switches it on; default
    # off = the W4A16 Marlin path, argv and env unchanged. This tree has the W4A8
    # MoE scheme (CompressedTensorsWNA16A8MoE, H88-B): with the switch on, the MoE
    # scheme dispatch picks it for the int4 expert layers on CUDA; a tree without
    # the scheme stops with: MOE-ACT-INT8 requested but no W4A8 MoE scheme in this tree.
    FLLIPER_MOE_ACT_INT8 = EnvBool(False)
    # Opt-in BIT-DETERMINISM for fp8 linears on sm80..sm88.
    #
    # WHAT IS BROKEN. On sm80..88 an fp8 checkpoint has exactly one GEMM
    # available -- Marlin (can_auto_enable_marlin_fp8: 80 <= sm < 89) -- and
    # gptq_marlin_gemm is NOT run-to-run reproducible there. Measured on an RTX
    # 3080 at the real 27B shape (N=8704, K=5120), repeating one
    # apply_fp8_marlin_linear call on bit-identical inputs: 0/1200 mismatching
    # iterations for M <= 109, then 1/1200 at M=128, 4/1200 at M=256, 12/1200 at
    # M=512, worst per-element |delta| ~1e-1. The cause is the accumulation order
    # across K-slices inside the kernel (falsified: not the atomic-add path, not
    # use_fp32_reduce, not a stale workspace) -- a CUDA-kernel defect, not a
    # config flip. The same shape on sm120 is 0/2000; sm89+ is unaffected.
    #
    # WHAT THIS FLAG DOES. On sm80..88 ONLY, it forces the fp8 Marlin path off
    # for the dense linears that have a paired fallback, which routes them to the
    # dequant W8A16 lane (fused dequant-GEMV for small-batch decode,
    # materialise + F.linear for prefill). sm89+/sm90/sm120 are untouched -- the
    # native / flashinfer fp8 paths there are already clean, and this flag is not
    # a global "no fp8".
    #
    # WHAT IT COSTS. A large decode penalty, and how large depends on how much
    # of the model sits on sm8x ranks:
    #   * anchor, Qwen3.6-27B block-fp8, TP=3 (5090 + 2x 3080), the
    #     5090 carrying its share on the native path: 91.5 tok/s Marlin against
    #     27.6 (uncached dequant) to 37.3 (fused GEMV) on the fallback -- roughly
    #     a factor 2.5, and that is the OPTIMISTIC end;
    #   * this flag's own A/B, same checkpoint but TP=2 across the two 3080s so
    #     every layer is on sm8x: 36.4 -> 5.8 tok/s on a short single request.
    # Prefill is only mildly affected (-8% at the anchor) -- the fallback
    # expands the weight once per FORWARD, so batch-1 decode pays the whole
    # thing for one token while prefill amortises it over the prompt.
    # This is deliberately opt-in: pay it when byte-reproducibility is the
    # product (CI byte gates, bisecting a numerical regression, debugging), not
    # in normal serving.
    #
    # COVERAGE GAPS, on purpose. fp8 MoE experts, FBGEMM fp8 and the
    # multimodal_gen runtime keep Marlin on sm8x because they have no fallback
    # there -- switching them off would leave no fp8 GEMM at all. Each logs a
    # warning when this flag is set. Under mixed-arch TP (5090 + 3080s) the flag
    # is rank-local by construction: only the sm8x ranks change lane, so ranks
    # stop agreeing numerically -- that is the #50 broadcast family's problem,
    # not this flag's.
    FLLIPER_DETERMINISTIC_FP8_GEMM = EnvBool(False)
    FLLIPER_MOE_NVFP4_DISPATCH = EnvBool(False)
    # MoE expert-offload (M-B/M-C, feat/moe-expert-offload). Fraction of each
    # layer's local routed experts kept resident on GPU (1.0 = no offload =
    # default, byte-identical). <1.0 activates the pinned-host pool + LRU
    # H2D-fetch cache so the resident-fraction-vs-tok/s curve can be swept on a
    # model that otherwise fully fits (A3B-FP8). Cold experts are FETCHED to
    # GPU and computed on GPU (NOT CPU-computed — this AMD box has no AMX).
    # May be a single float (uniform, the original behaviour) or a comma-list
    # with one entry per TP rank. A vector exists because the fraction is the
    # GPU-resident / host-pinned split WITHIN a rank's own expert shard, and on
    # a heterogeneous group the right split differs per card: on this rig a
    # 5090 rank had ~4.0 GiB of VRAM idle while both 3080 ranks were 32 MiB
    # short of fitting their scratch region. Lowering the fraction only on the
    # small cards frees exactly the VRAM that binds, and raising it on the big
    # card pays the resulting host-pinned-pool growth back. See
    # --rank-moe-resident-fraction and docs/dev/PLAN_MOE_RESIDENT_FRACTION_PER_RANK.md.
    FLLIPER_MOE_RESIDENT_EXPERT_FRACTION = EnvFloatVector(1.0)
    # When set to a path, log per-layer routed expert IDs (topk_ids) to that
    # file for offline routing-locality / cache-hit-rate simulation (M-C).
    FLLIPER_MOE_OFFLOAD_TRACE = EnvStr("")
    # Form B WP16: arithmetic of the host card's routed experts in prefill,
    # "w4a4" (native NVFP4 MMA, default) or "w4a16" (Marlin). Empty = use
    # --formhp-host-prefill-arith. Decode is W4A16 on every tier regardless.
    FLLIPER_FORMHP_HOST_PREFILL_ARITH = EnvStr("")
    # Form B WP16 wiring (layers/moe/formhp_host_prefill_moe.py): experts of native
    # scratch per prefill wave (0 = the whole host tier at once), and a process-wide
    # mark that makes every MoE layer a Form B host-tier layer (first-window
    # measurement on a plain Marlin boot; WP11 marks layers individually).
    FLLIPER_FORMHP_HOST_PREFILL_WAVE_EXPERTS = EnvInt(0)
    FLLIPER_FORMHP_HOST_TIER = EnvBool(False)
    # Form B WP11c (layers/moe/formhp_transport.py): the exchange link. TRANSPORT = auto (default: host-staged
    # windows always, host -> peer upgraded to the barlink BAR1 landing zones when they open and pass their byte
    # check) | bar1 (same, named) | host_staged (never touch barlink). Never a refusal for a missing barlink.
    # SHM_DIR = where the shared pinned host window file lives (default /dev/shm, unlinked after mapping).
    # BAR1_FENCE = read-back fence between a payload put and its flag put on the BAR1 route (default on).
    FLLIPER_FORMHP_TRANSPORT = EnvStr("auto")
    FLLIPER_FORMHP_SHM_DIR = EnvStr("")
    # formhp-peercold-1026 (layers/moe/formhp_peer_cold.py; tiers 5090 > 3080 > CPU in EVERY path): the cold (CPU-tier)
    # experts of a PREFILL window are split over all three cards (longest processing time first, measured link / conversion /
    # compute rates, the 3080s first on ties, all three finishing together); each card streams its share out of the CPU tier's
    # arena -- one shared file in FLLIPER_FORMHP_SHM_DIR mapped by every rank -- over its OWN link, converts and computes it, and
    # a peer's share rides in its partial. Default ON (rule 14.10.); 0 = the host card streams every cold expert (A/B only).
    FLLIPER_FORMHP_PEER_COLD = EnvBool(True)
    # qwen-1225 (FORMHP-PEERCOLD-PASS, layers/moe/formhp_peer_cold.pass_way): does a prompt's pass deal its cold experts over that file? auto = not where the host's Marlin ring is shared with the partner cards
    # (the prefill relief hands them those experts from it), nor while no expert lies in host RAM; 1 = every pass; 0 = none. The file stays: a decode round's partner cards compute from it. Read at a pass's
    # first window (switch file)
    FLLIPER_FORMHP_PEER_COLD_PASS = EnvStr("auto")
    # formhp-pfbal2-1031: the 3080s' BOOKED cold-ring wave (rows a 3080 stages per prefill window; the host's split is capped by it). formb227
    # PFBAL round 9/10: cap_bound=40/48, peers 14 % of the cold experts at the wave of 32 (FORMHP-PEERCOLD RING "lend 2 of 254 MiB": the
    # peers' lender grants nothing above the booked line), peers waiting 75 % of a 1.9 s chunk. 64 = the ring_max the design always had; booked
    # in the peer runtime post (peer_cold_ring_mib: wave x 3 blobs x expert bytes, +253 MiB per 3080 at 64); 0 = follow FLLIPER_FORMHP_COLD_STREAM_WAVE
    FLLIPER_FORMHP_PEER_COLD_WAVE = EnvInt(64)
    # formhp-pfbal2-1031: the per-expert copy-stall rate is folded only from stream-all-like rounds (>= MIN_RATE_ROWS rows, >= 4 cold experts a window);
    # 0 = the old fold from every round (the 64-row rounds' exposed copy priced the hidden copies of an 8960-row window)
    FLLIPER_FORMHP_PFBAL_STALL_FIX = EnvBool(True)
    # formhp-pfbalwarm-1101 (layers/moe/formhp_peer_cold.RateModel.update): a prefill round during which the process sat in a JIT
    # cold-build window (> 0.05 s; jit_cold_build.cold_build_seconds) is not folded into the per-card rates -- the first measured
    # round set a 3080's rate to a compile time and the water-fill gave the peers ~0.5 % of the cold experts for the boot. Named
    # line FORMHP-PFBAL JIT-SKIP. 1 (default) | 0 = fold every round as before.
    FLLIPER_FORMHP_PFBAL_JIT_SKIP = EnvBool(True)
    # formhp-prefill3-1026: the host stamps layer + 1's cold owners one window early (stream-all prefill) and each 3080 copies its
    # share of layer + 1 over its own link while layer l runs. 0 = copy at the window's first request (the old order).
    FLLIPER_FORMHP_PEER_COLD_PREFETCH = EnvBool(True)
    # formhp-pfcold-1028: a 3080's cold share goes host -> card as ONE _foreach_copy_ per layer (2n per-row copy_ before) and
    # its scales as one numpy gather. 0 = the per-row loop.
    FLLIPER_FORMHP_PEER_COLD_FOREACH = EnvBool(True)
    # formhp-pfsplit-1028: the routed prefill window's CPU split (PrefillCpuSplit.decide) decides in numpy on the window's bincount
    # arrays -- identical rows and predicted ms. 0 = the per-expert Python loop.
    FLLIPER_FORMHP_PF_SPLIT_VEC = EnvBool(True)
    # formhp-pfuplink-1028: the routed prefill window's CPU split prices a streamed cold expert by its bytes over the SHARED uplink
    # (the FORMHP-PFHYB terms: FLLIPER_FORMHP_PFHYB_UPLINK_GBPS, FLLIPER_FORMHP_PFHYB_KAPPA) and balances the CPU part against the
    # uplink time of the rest (Fiddler / HybriMoE). 0 = the per-card rule (host h2d + convert, CPU part <= GPU side / 3).
    FLLIPER_FORMHP_PF_SPLIT_UPLINK = EnvBool(True)
    # formhp-pflearn-1106 (item 11c): the routed split of a small prefill pass prices a streamed expert by THIS boot's measured uplink time (cold h2d ms per
    # streamed expert over all three cards) and bounds the CPU part by the measured balance alone (no fixed kappa); 0 = the static t_s and kappa
    FLLIPER_FORMHP_PF_SPLIT_LEARN = EnvBool(True)
    # nemochonk-422b-1225 (FORMHP-PFLEVEL, layers/moe/formhp_pflevel): the experts in host RAM of a routed prompt window (a follow-up question: fewer rows than the stream-all threshold) are
    # split over the CPU and all cards in one step, at prices their own arrivals give, so that every side ends at one time. 0 = the CPU split and then PFBAL's, as before; also in the switch file
    FLLIPER_FORMHP_PF_LEVEL = EnvBool(True)
    # ... and the CPU's part starts when the split is known, on a thread of its own. 0 = on the host thread, behind the requests and this card's copies, as before; also in the switch file
    FLLIPER_FORMHP_PF_LEVEL_CPU_ASIDE = EnvBool(True)
    # ... and this card loads its share so many experts at a time (two buffers), so it computes the first while the next are on the link; 0 = 128 MiB of them; also in the switch file
    FLLIPER_FORMHP_PF_LEVEL_WAVE = EnvInt(0)
    # ... and such a pass makes no copies ahead of its next layer (their host thread time is what they save, and 760 MiB of slots); 1 = as before; also in the switch file
    FLLIPER_FORMHP_PF_LEVEL_COPY_AHEAD = EnvBool(False)
    # ds41-1228 (layers/moe/formhp_pflevel, A PRICE FOR THE NEXT PASS): a pass of a few rows does not set what an expert costs in a long one, and this card's price is held apart from what the partner cards load
    # beside it. 0 = the prices of the pass before as they are; also in the switch file
    FLLIPER_FORMHP_PF_LEVEL_BESIDE = EnvBool(True)
    # a partner card on a slow link pays for the part of an expert's copy that does not run beside its work. 0 = for the whole copy; also in the switch file
    FLLIPER_FORMHP_PFBAL_COPY_HIDES = EnvBool(True)
    # nemochonk-422b-1225 (FORMHP-SHORT-ROOM, formhp_short_room): in front of a prompt pass of fewer than 1 024 rows lent expert rows go back only for what the card lacks: the pass's price less what
    # the passes before left in torch's cache, beside the physical line. 0 = the plan line's gigabyte stays free beside it and nothing is counted, as before; also in the switch file
    FLLIPER_FORMHP_PF_SHORT_ROOM = EnvBool(True)
    # formhp-ackrel-1028: an idle pre-armed peer round is released when a table record waits for its ack (COMMIT / LAND, or a finished
    # async copy) -- the ack goes out at once instead of with the next request (formb168: 6 of 8 chunk rooms refused "not acked").
    # 0 = the record waits in the armed peer for the next request.
    FLLIPER_FORMHP_PEER_ACK_RELEASE = EnvBool(True)
    # formhp-taktfix-1108 ACK-BELL: the host's wait for the peers' ack of a
    # table record (formhp_kv_elastic.await_prepare_ack) sleeps on a process-shared sem_t in the detach board, posted by every ack writer once
    # its flag landed (3080: fence + cudaLaunchHostFunc(sem_post); V100: read-back + sync + sem_post) -- instead of a 1-ms poll of the ack
    # words. Read through os.environ (formhp_ack_bell.bell_on; the V100 peer reads the same name). 0 = no bell page, no post, the poll.
    FLLIPER_FORMHP_ACK_BELL = EnvBool(True)
    # qwen-1224: the bell on the split way to the host (SplitHostRoute). A switch of the live file: 0 = the 3080s' answers ring nobody, as from 23.12. to start 16e, to measure what their ring is worth
    # (table-ack: host_lag_ms = the last answer -> the host knows, seen_ms = the send -> the host knows).
    FLLIPER_FORMHP_ACK_BELL_SPLIT = EnvBool(True)
    # formhp-pf2b-end2-1109 A12.16 (Vorgabe AN; read like the bell through os.environ -- declared here for the docs): the two-phase END of a PF2b
    # episode (STOP word after fence + unmap, FREE at the quorum of every writer; 0 = A11 + B1: no board page, END without the flag), and every
    # control ack posting the bell (the one switch FLLIPER_FORMHP_ACK_BELL_ALL below)
    FLLIPER_FORMHP_PF2B_END2 = EnvBool(True)
    # ONE switch for the ack bell's kinds (7xc): FLLIPER_FORMHP_ACK_BELL_ALL, default ON = every control ack of a table record
    # posts the bell (PREPARE, LAND, COMMIT, ROWS, STAGE, a NACK); 0 = PREPARE acks only (taktfix review B2). Replaces A12's ..._ALL_KINDS and relocev S1a's
    # own name. Read through os.environ (host formhp_ack_bell.bell_all_on, V100 peer formhp_v100_peer.ack_bell_all_on) -- declared here for the docs.
    FLLIPER_FORMHP_ACK_BELL_ALL = EnvBool(True)
    # review-vramhaus-s1-1108 A15: the host's ONE consumer of the board's ack semaphore (a blocking sem_wait thread, no timeout, no
    # period): every post raises a generation the cascade's ack wait sleeps on and rings a prefill held for an ack at the ack's arrival. Default ON; 0 =
    # every ack wait sleeps on the semaphore itself as before, a held prefill is rung at the cascade's next acked().
    FLLIPER_FORMHP_ACK_BELL_DISPATCH = EnvBool(True)
    # formhp-cascadewake-1109 (nothing in the scheduler thread between RUNs but events, never a clock or a poll): the swap cascade's
    # idle advance runs only on events (staged / ack / plan / round / gate released / progress; one-shot deadlines for time gates), the scheduler loop
    # parks between them (an eventfd in its idle poller). Default ON; 0 = the per-iteration tick that held the idle poll at its zero rung.
    FLLIPER_FORMHP_CASCADE_EVENTS = EnvBool(True)
    # formhp-sidebook-1029: FORMHP-CHUNK-FIT books the side streams beside a prefill pass -- the KV-AHEAD copy-down's card
    # conversion and the swap staging's booked room (formb173 TP0 OOM in the 3776-row pass); 0 = only the fill
    FLLIPER_FORMHP_CHUNK_FIT_SIDE_BOOK = EnvBool(True)
    # formhp-ceiling-1112: a pessimistic ledger ceiling (the booking stands above the card's real use by more than CEILING_PESSIMISTIC_GAP_MIB) is overruled by the MEASURED card
    # (driver free - the card's floor + the plan line; the book's cap stays the floor of the cap). hf7e: free 4249, book room -163 -> 64-row chunk -> 11 GB lent. Default ON.
    FLLIPER_FORMHP_CHUNK_FIT_CEILING_MEASURED = EnvBool(True)
    # formhp-adoptundo-1029: a 3080 arena adoption that does not open the direct lanes moves its layers back into torch
    # storage and frees their VMM allocations (formb175: layers 0/1 stayed moved, ~1.1 GiB per 3080 paid twice); 0 = keep them
    FLLIPER_FORMHP_SWAP_DIRECT_UNDO = EnvBool(True)
    # formhp-prefill3-1026 (formb43: a 57-token prefill at 552 ms streamed ~19 whole cold experts per layer for ~3 rows each):
    # in a routed prefill window a cold expert whose measured CPU cost (FORMHP-TIER-COST per expert, per row, scaled by this boot's
    # CPU wall) is below its stream cost (the host card's measured h2d + convert + compute) is computed by the CPU engine while the
    # cards work. 0 = every cold expert is streamed (the 26.10. order "the CPU does not compute in prefill" as written).
    # The decision 29.10. (W4A16 everywhere): on again since the CPU tier computes W4A16 (formhp-cpuw4a16-1029,
    # FLLIPER_FORMHP_CPU_W4A16); a CPU tier on Q8_0 (W4A16=0 or a failed self-test) never takes a prefill share.
    FLLIPER_FORMHP_PREFILL_CPU_SPLIT = EnvBool(True)
    # formhp-prefill-1027 FORMHP-PFHYB (formb69 round 4281: a 2517-row chunk streamed 8008 live cold expert-layers, 20.6 GiB over
    # the ONE shared uplink, >= 0.70 s for a 0.36 s budget at 7000 tok/s): a stream-all window streams only the live cold rows
    # worth their uplink bytes (expected rows from the cascade's heat, CPU price <= KAPPA x the stream price, CPU part balanced
    # against the uplink time of the rest); the dropped rows' routed lookups run on the CPU engine while the cards work
    # (layers/moe/formhp_pfhyb.py). 0 = every live cold row streams (the old rule). Needs FLLIPER_FORMHP_PREFILL_CPU_SPLIT.
    # The decision 29.10. (W4A16 everywhere): on again since the CPU tier computes W4A16 (formhp-cpuw4a16-1029,
    # FLLIPER_FORMHP_CPU_W4A16); a CPU tier on Q8_0 (W4A16=0 or a failed self-test) never takes the dropped rows.
    FLLIPER_FORMHP_PFHYB = EnvBool(True)
    # ds41-1227 (formhp_peer_cold._first_rows, every pass; also in the switch file): the first piece of a prompt, whose experts nobody has seen yet, streams as many as all cards' rings hold and the link brings in 0.8 of
    # a window's measured time, before one is left to the processor by the heat of other texts. A model whose pass costs its distinct experts (DeepSeek-V4.1, the 422B); 0 = by the heat alone, as before
    FLLIPER_FORMHP_PFHYB_FIRST = EnvBool(True)
    # formhp-prefill2-1027 FORMHP-PFPULL (formb74 round 194: the 5090's copy-engine READ of the 3080s' prefill partials ran at
    # 2.35 GB/s per seat, collect 1844 of 3400 ms): auto = on the first pulled chunk of each 3080 the out-slot is read both ways
    # (copy engine / an SM conversion kernel loading the BAR1 window directly), timed and compared; sm is used when the bytes are
    # equal and it is >= 1.2x faster. 1 = sm (bytes still checked), 0 = the copy engine.
    FLLIPER_FORMHP_PULL_SM = EnvStr("auto")
    FLLIPER_FORMHP_PFHYB_KAPPA = EnvFloat(3.0)
    # 0 = no cap; else the CPU part of one stream-all window stays below this many ms (it runs on the host thread)
    FLLIPER_FORMHP_PFHYB_CPU_MS_MAX = EnvFloat(0.0)
    # formhp-prefill4-1027 TIER ORDER (5090 > 3080 > CPU): the shared uplink rate a streamed row is priced at when the cards'
    # window budget is known (bl/hw1027_cges3g: ~26 GB/s CE); a row goes to the CPU only while the uplink binds
    FLLIPER_FORMHP_PFHYB_UPLINK_GBPS = EnvFloat(26.0)
    # formhp-peerring-1027: the most cold rows a 3080 stages per prefill window; the ring in use grows to it from the host's
    # wave (FLLIPER_FORMHP_COLD_STREAM_WAVE) only out of VRAM above the 1104 MiB plan line (3 blobs a row), published as its cap
    FLLIPER_FORMHP_PEER_COLD_RING = EnvInt(64)
    # formhp-pfdense-1027: FORMHP-PFDENSE samples every n-th host prefill pass >= 1024 rows (per decoder-layer child: card ms by
    # CUDA events / host-thread ms; one synchronize at the pass end); 0 = off
    FLLIPER_FORMHP_PFDENSE_EVERY = EnvInt(8)
    FLLIPER_FORMHP_BAR1_FENCE = EnvBool(True)
    # Form B peer detach (formhp-t, formhp_detach.py; read only when FLLIPER_FORMHP is set). PEER_DETACH (default
    # ON): after the boot agreement the peers leave the scheduler and serve the exchange (serve_forever); the host
    # scheduler is a world of one (no request / draft / accept broadcasts, no HiCache agreement). DRAFT_HEAD =
    # auto (structural check: every vocab module of the draft path full-vocab on the host) | host (the host-only
    # full-vocab head of wip/formhp-u-1025 declares itself) | sharded (refused while detach is on).
    # DETACH_PEER_STALE_S = host names a peer dead after this heartbeat silence; DETACH_HOST_TIMEOUT_S = a peer
    # exits after this host heartbeat silence (a gone host pid / shutdown record ends it at once).
    FLLIPER_FORMHP_PEER_DETACH = EnvBool(True)
    # formhp-pdconc1b-lane-1029 (layers/moe/formhp_lane.py): a SECOND window lane for decode (lane D: own exchange, cursor and
    # flags behind the control tail; lane P = the prefill exchange, served by a second peer thread) so a prefill chunk and decode
    # rounds can be open at the same time. Default ON; 0 = one lane (the path before). Needs PEER_DETACH (the peers serve both
    # lanes in serve_forever); a lane that cannot be built is a named one-lane fallback by group vote (FORMHP-PDCONC-LANE FALLBACK).
    FLLIPER_FORMHP_PDCONC_LANE = EnvBool(True)
    # formhp-blocksync-1027 (formhp_blocking_sync.py; no wait mode was set anywhere: Auto = spin, proc_cpu 320-427 ms per
    # decode round): PEER_BLOCKING_SYNC (default ON) = a Form B peer's primary context gets cudaDeviceScheduleBlockingSync
    # before it exists (run_scheduler_process); BG_BLOCKING_WAIT (default ON) = the swap / staging threads (host and peers)
    # and every wait of a peer park on cudaEventBlockingSync events instead of spinning. The host's (TP0) scheduler thread
    # keeps its spinning waits (wake latency on the decode's critical path; an A/B is open).
    FLLIPER_FORMHP_PEER_BLOCKING_SYNC = EnvBool(True)
    FLLIPER_FORMHP_BG_BLOCKING_WAIT = EnvBool(True)
    # formhp-hybwait-1028 (formhp_blocking_sync.py HYBRID): every blocking wait above is SPIN-THEN-BLOCK -- a cuEventQuery
    # + pause spin in C++ (no GIL, never sched_yield) for a per-site budget (2 x EWMA of the short waits + FLOOR, capped at
    # CAP; FLOOR only for sites whose waits mostly outlast CAP; shrunk linearly to 0 between 50 % and 100 % runnable/cpus;
    # at most MAX_SPINNERS spinning threads per process), then parked on the blocking event. 0 = park at once (1027).
    # Measured 1027 (park at once) vs off: bs2 39.2 vs 28.2 ms/round, prefill <1024 429 vs 504 tok/s; bs6 56.1 vs 64.1.
    FLLIPER_FORMHP_HYBWAIT = EnvBool(True)
    FLLIPER_FORMHP_HYBWAIT_CAP_US = EnvFloat(150.0)
    FLLIPER_FORMHP_HYBWAIT_FLOOR_US = EnvFloat(5.0)
    FLLIPER_FORMHP_HYBWAIT_MAX_SPINNERS = EnvInt(2)
    FLLIPER_FORMHP_HYBWAIT_P_LO = EnvFloat(0.5)  # runnable/cpus (CPU-tier cpus excluded): full budget up to here
    FLLIPER_FORMHP_HYBWAIT_P_HI = EnvFloat(1.0)  # ... linearly down to 0 here
    FLLIPER_FORMHP_DRAFT_HEAD = EnvStr("auto")
    FLLIPER_FORMHP_DETACH_PEER_STALE_S = EnvFloat(5.0)
    FLLIPER_FORMHP_DETACH_HOST_TIMEOUT_S = EnvFloat(120.0)
    # formhp-teardown-1108 PEER-TERM-HOLD (formhp_detach): docker stop / drei_init SIGTERMs the whole process group at once; a detached
    # peer that died at once left the host's still running GPU work on its windows (230v7w stop: 354x Xid 13 + Xid 31 on the
    # 5090, the next process hung on the card). The peer now HOLDS its SIGTERM until the host left (shutdown record / host state / host
    # pid gone) or HOLD_S passed, then ends by SIGTERM as before. Acts only at the stop. 0 = the old immediate death.
    FLLIPER_FORMHP_PEER_TERM_HOLD = EnvBool(True)
    FLLIPER_FORMHP_PEER_TERM_HOLD_S = EnvFloat(8.0)  # < docker stop's 10 s grace (no --stop-timeout in mk_create_args_formb.sh)
    # formhp-hang1135-1030 FORMHP-DEADLINE-DUMP (formhp_deadline_dump): before a FormhpPeerDeadline is raised, the waiting rank
    # names the silent rank's GPU-coredump state and dumps its threads (faulthandler signal + py-spy --native). 0 = Notaus.
    FLLIPER_FORMHP_DEADLINE_DUMP = EnvBool(True)
    FLLIPER_FORMHP_DEADLINE_DUMP_PYSPY_S = EnvFloat(30.0)
    # Stage-1 hot-expert residency (offload-speed bundle). When True (and offload
    # is active, fraction<1.0), the resident GPU set is FROZEN to the R most-
    # frequently-routed experts per layer -- observed over the first
    # FLLIPER_MOE_HOT_CALIB_STEPS forwards (a deterministic calibration pass), then
    # never changed. Cuts H2D spill traffic (real MoE routing is heavily skewed;
    # the default static [0,R) set captures only ~uniform R/E). BYTE-IDENTICAL to
    # the static-residency path at the same fraction: residency only changes WHICH
    # experts are physically resident vs fetched, not the per-token math (same
    # GEMM, same buffer size R+C, per-expert token sets unchanged). Frozen-after-
    # calibration => self-deterministic. Default False = static [0,R) (unchanged).
    FLLIPER_MOE_HOT_RESIDENCY = EnvBool(False)
    # Stage-2 heat migration: keep re-ranking the resident set against a
    # DECAYED window of live router traffic instead of freezing it once. Stage-1
    # above improves the choice but keeps the one-shot shape; this reacts to a
    # workload that drifts after calibration. Swaps are EQUAL-COUNT pairs, so
    # residency size -- and every VRAM figure derived from it -- is unchanged.
    # Eager offload path only (refused under FLLIPER_MOE_OFFLOAD_CUDA_GRAPH: a
    # captured gather's LUTs pin the layout). Default False = unchanged.
    FLLIPER_MOE_HEAT_MIGRATION = EnvBool(False)
    # Forwards between two re-rank decisions, per layer. Small = re-ranks on
    # noise and pays PCIe for it; large = tracks a drifting workload slowly.
    FLLIPER_MOE_HEAT_PERIOD = EnvInt(512)
    # longer-horizon miss budget for the heat re-rank. 0.0 = OFF and the
    # OFF path is byte-identical. When > 0, a window whose miss rate is at or
    # below this is left alone instead of re-ranked, so a swap is spent only
    # where the miss rate says it is needed. Simulation on the recorded
    # series favours 0.04; nothing here has run on metal.
    FLLIPER_MOE_HEAT_MISS_BUDGET = EnvFloat(0.0)
    # Decay multiplied into every expert's count at each round boundary.
    # 1.0 = whole-run heat, 0.0 = only the last period counts.
    FLLIPER_MOE_HEAT_DECAY = EnvFloat(0.5)
    # A candidate must be (1+x) times hotter than the victim it would displace.
    # This is the anti-thrash term: without it a one-activation difference
    # swaps back and forth every round.
    FLLIPER_MOE_HEAT_HYSTERESIS = EnvFloat(0.25)
    # Absolute companion to the margin above, in observed activations. A purely
    # relative margin is scale-free and churns on sampling noise down in the
    # tail of the routing distribution, where "40 % hotter" is three
    # activations. A swap costs two expert-row transfers; both conditions must
    # hold before it is taken.
    FLLIPER_MOE_HEAT_MIN_GAIN = EnvFloat(8.0)
    # Upper bound on swaps per layer per round; the burst is swaps x expert
    # bytes and lands between two forwards.
    FLLIPER_MOE_HEAT_MAX_SWAPS = EnvInt(4)
    # Minimum activations observed in a window before it is allowed to re-rank.
    FLLIPER_MOE_HEAT_MIN_OBS = EnvInt(32)
    # offload register (DESIGN_201 Nachtrag-13 Erg. 7/7b/7c): enable the
    # generic VRAM item register's ADAPTERS (registration + size/access
    # bookkeeping at the item creation sites: capture rungs, drafter heads,
    # lane workspaces, input-buffer pools). Default False = the adapters are
    # no-ops and the default path stays byte-identical. CPU phase: bookkeeping
    # only, no movement.
    FLLIPER_OFFLOAD_REGISTER = EnvBool(False)
    # Number of offload forwards to observe (accumulating per-expert routing
    # counts) before the hot-set is computed, physically installed, and FROZEN.
    # Default 1: freeze right after the first forward (a prefill sees ~all prompt
    # tokens => rich frequency signal in one shot). The freeze happens at the TOP
    # of the triggering forward, so that forward's own output already uses the
    # frozen hot-set (no intra-run residency drift => self-det holds).
    FLLIPER_MOE_HOT_CALIB_STEPS = EnvInt(1)
    # Stage-3 CUDA-graph-compatible offload. When True (opt-in), the decode MoE
    # offload uses the on-device index math (prepare_capturable) + a captured
    # gather instead of the per-layer topk_ids.tolist()+Python-planning path, so
    # decode can be CUDA-graph captured (removing the launch-overhead that
    # dominates single-token decode). Requires a residency layout frozen BEFORE
    # capture (static [0,R) or FLLIPER_MOE_HOTSET_FILE); live hot-calibration is
    # rejected on this path. Default False = eager run_waves (unchanged).
    #
    # REFUTED on hardware and refused by name at boot
    # (moe/offload_capture_gate.refuse_capturable_offload_decode). Setting this
    # to True aborts the launch unless the override below is also set.
    FLLIPER_MOE_OFFLOAD_CUDA_GRAPH = EnvBool(False)
    # Development override past the refusal, for a card window that wants
    # to localise B2 or measure a candidate fix. Not a performance option: the
    # measured operating point is 6.60x slower than the eager offload path and
    # decodes different text.
    FLLIPER_MOE_OFFLOAD_CUDA_GRAPH_UNSAFE = EnvBool(False)
    # Path to a per-layer frozen hot-set file (produced offline from the M-C
    # routing trace). Enables hot-residency under CUDA-graph capture by freezing
    # the resident set from the file before capture, instead of live calibration.
    FLLIPER_MOE_HOTSET_FILE = EnvStr("")
    # Max decode batch size eligible for the captured offload path. Buckets with
    # bs*top_k > scratch (would need >1 wave) fall back to eager. 0 = no cap.
    FLLIPER_MOE_OFFLOAD_MAX_GRAPH_BS = EnvInt(0)
    # H12: the wave order of an EAGER forward under the device-planned pool
    # (FLLIPER_MOE_OFFLOAD_GRAPH_MODE=pool: D's extend after the flip, an eager
    # verify). True (default): expert-major -- each spill expert crosses PCIe
    # ONCE per forward and lands in exactly one pool row. fnFL2x104 (90k
    # needle): D ran the 49-token extend token-major because the arm sets
    # FLLIPER_MOE_OFFLOAD_WAVE_ORDER=expert only for P; TP0 (12 residents, 181
    # spill rows) re-fetched the hot experts in every wave, 3 waves / 0.27 GiB
    # H2D per layer, and the extend's gpu-ms (1069) was that stream. False:
    # the pool's eager forwards follow FLLIPER_MOE_OFFLOAD_WAVE_ORDER again.
    # Rank-uniform: every rank reads the same launcher env.
    FLLIPER_OPT_MOE_POOL_EAGER_EXPERT_MAJOR = EnvBool(True)
    # H107: the expert-major eager forward under the pool (D's extend) reads a
    # routed spill expert from the LRU row that already OWNS it instead of
    # fetching it again into the scratch rows, and fetches only the misses into
    # rows that hold no hit. The pool's hot_phys map crosses in the SAME D2H as
    # the routed ids (no extra sync per layer); the decode step and its graph
    # are untouched. Output bit-identical (a row choice never changes what the
    # apply computes). rc12z26 D TP0: 110 of 193 experts on the card, every
    # extend still moved 0.20 GiB/layer in 3 waves (~1.6 s gpu-ms) and wiped
    # the decode LRU. False: the plan before H107. Rank-uniform: every rank
    # reads the same launcher env; the waves are rank-local (no collective).
    FLLIPER_OPT_MOE_POOL_EAGER_LRU_HITS = EnvBool(True)
    # S44/H107c (18.10.): H107 also arms on a MAPPED residency -- a frozen
    # load-time layout whose residents sit at slots other than their own id,
    # as long as ``resident_slot`` maps the R residents one-to-one onto
    # [0, R). The NF D pool runs on the slot-swap card (v2), whose buffer
    # order is [prefix | pad | extra] (``_local_map_layout``): local pad 0 sits
    # BEHIND the prefix, so ``slot != id`` on every D rank and H107 never armed
    # on the metal (rc12 1018_153151 D: 0x 'H107 EAGER-LRU' against 1587x
    # 'expert-major prefill, 3 waves, 0.33-0.44 GiB H2D'; every D extend
    # 1.5-2.5 s, decode stood 33-40 %). Wave 0 reads each resident at
    # ``resident_slot[e]`` instead of ``e``; nothing else changes. Bit-identical
    # (a row choice never changes what the apply computes). False: H107 only
    # on the identity layout (H107b). Rank-uniform launcher env; the waves are
    # rank-local (no collective).
    FLLIPER_OPT_MOE_POOL_EAGER_LRU_MAPPED = EnvBool(True)
    # S44/H107d (18.10.): when the H107 misses would need MORE waves than the
    # plain plan + 1 (the warm LRU holds most scratch rows, so few rows are
    # writable), the coldest hit rows are RECLAIMED: their experts are read in
    # the fetch-free wave 0, and only then (same stream, write-after-read) do
    # later miss waves overwrite those rows. Waves stay <= plain + 1, the H2D
    # stays misses-only, the decode LRU keeps its hottest rows. Writable rows
    # are also taken coldest first (free/staging rows, then the oldest
    # ``row_use``), which rides the same D2H as the routing. Without it a big
    # extend under a warm LRU fell into dozens of tiny waves (or, with no
    # writable row left, back to the plain plan). False: H107's plan as before.
    FLLIPER_OPT_MOE_POOL_EAGER_LRU_RECLAIM = EnvBool(True)
    # D-Mini-Extend (30.09., y3u): an eager forward under the pool whose routed
    # ids fit the widest CAPTURED decode step (graph form: max graph bs x MTP
    # verify rows x top-k, and the step's wave bound min(ids, E - R) <=
    # waves x (LRU + staging) with waves <= FLLIPER_OPT_MOE_POOL_OVERFLOW_WAVES)
    # runs the decode graph's device-planned step instead of the host plan:
    # prepare_pool / run_pool_waves, eager. No per-layer D2H of the routing,
    # no host plan, no sync_pool_from_host (its 4-5 device reads per layer);
    # the misses are those of the decode step, promoted into the LRU by its
    # own rule. y3u D TP0: extends of 2-6 new tokens cost 403-739 gpu-ms,
    # every MoE layer serialized CPU launch and H2D behind its syncs. Single
    # wave: bit-identical to the host plan (one apply over the same lanes on
    # rows holding the same bytes). False: every eager forward plans on the
    # host as before. Rank-local choice, no collective inside the MoE.
    FLLIPER_OPT_MOE_POOL_EAGER_DEVICE_STEP = EnvBool(True)
    # y6o (01.10.): the host-planned eager forward (D's extend of more ids
    # than the device step takes) republishes each layer's pool tables
    # (check_pool_error + sync_tables, device reads) right after that layer's
    # waves -- a drain of the stream at EVERY MoE layer, so the next layer's
    # attention is launched only after this layer's experts finished
    # (y6m slot 2 py-spy: check_pool_error 18.8 % of D TP0). True: inside a
    # model forward the per-layer republish is queued and run once at the end
    # of the layer loop (eager_pool_sync_scope), in layer order, before the
    # forward returns -- a sticky pool error still stops the forward by layer
    # name before its output is used. Outside such a scope (any other caller)
    # the republish runs at once as before. False: per layer as before.
    # Rank-local, no collective.
    FLLIPER_OPT_MOE_POOL_DEFER_EAGER_SYNC = EnvBool(True)
    # Metal instrument for FLLIPER_OPT_MOE_POOL_EAGER_DEVICE_STEP: the first N
    # device-planned eager forwards PER LAYER also run the plain host plan
    # (history-free, H107 off: every spill expert fetched fresh from the host
    # store) as the reference and compare the MoE outputs. One line
    # 'EAGER-DEVICE-STEP CHECK ... verdict=MATCH' per check; a deviation
    # beyond fp rounding stops the rank by name ('EAGER-DEVICE-STEP
    # MISMATCH'). 1 (default) = the first mini extend of the process proves
    # all 48 layers once (one extra MoE pass); 0 = off.
    FLLIPER_DEBUG_MOE_POOL_EAGER_DEVICE_CHECK = EnvInt(1)
    # S51 EAGER-DEVICE-EM (18.10., NF D rc13): an eager forward PAST the
    # D-Mini-Extend graph form (every D extend of more than ~24 tokens) runs a
    # device-planned EXPERT-MAJOR pass instead of the host plan. rc13 D TP0:
    # extends of 64-255 tokens cost 1.33 s median (PDFLIP-VRAM-PEAK chunk
    # window) for ~0.40 s of expert bytes at the 5090's link (Gen4 x8, 14.4
    # GB/s card probe) -- the rest is the host plan's per-layer routing D2H,
    # the Python plan and the per-wave launch chain, during which the GPU
    # idles (y3u: 2-6-token extends 403-739 gpu-ms on the host plan, ~25 ms
    # on the device step). The pass: the pool step plans the forward's
    # DISTINCT experts (one lane per local expert, <= the step width, so the
    # captured kernel is reused as is), copies its misses on the device, and
    # every (token, k) pair is computed exactly once as its own top_k=1 row
    # into the [T*K, H] partials table in the wave whose step served its
    # expert; the top-k reduction runs once at the end (combine_topk_partials)
    # -- the host expert-major path's arithmetic, so the output is the host
    # plan's (same rows, same bytes, same combine). No routing D2H, no host
    # plan, no sync_pool_from_host. False: every forward past the graph form
    # plans on the host as before. Rank-local choice, no collective inside the
    # MoE (R11). Needs FLLIPER_OPT_MOE_POOL_EAGER_DEVICE_STEP.
    FLLIPER_OPT_MOE_POOL_EAGER_DEVICE_EM = EnvBool(True)
    # EM-PREFETCH (21.10., D prefill, rc30 D ..._1021_063252: the EAGER-DEVICE-EM row copies are 297 of 674 s
    #   EM forward time on the critical rank, every byte serial on the forward stream). An EAGER-DEVICE-EM
    #   forward predicts layer L+1's experts with L+1's router on layer L's MoE input (Mixtral-Offloading's
    #   cross-layer trick, the decode-graph pool prefetch's predictor) and copies the predicted misses into
    #   L+1's LRU rows on the pool prefetch side stream, right after L's own last row copy -- so they move
    #   while L applies and L+1 runs attention (the workers idle in the Form-A tp/dcp waits, their links too).
    #   L+1 joins on ONE event before it plans; a right guess is then a plain hit, a wrong one a miss as
    #   before. No collective, no host read, output unchanged (a hit and a miss compute the same rows).
    #   Every rank decides by the same band (graph limit < T x K <= EM_MAX_IDS); a rank whose layer has a
    #   resume-warm plan or deferred rows pending skips it (only that rank's copies stay synchronous).
    #   EM-FETCH carries pf_layers/pf_predicted/pf_fetched/pf_hits/pf_copy_ms. False = byte-identical before.
    FLLIPER_MOE_POOL_EM_PREFETCH = EnvBool(True)
    # EM-PREFETCH: how many of the next router's top-k each token predicts (0 = all top-k). A prefill's
    #   union over T tokens is what is fetched, so the full top-k is the default.
    FLLIPER_MOE_POOL_EM_PREFETCH_TOPK = EnvInt(0)
    # EM-PREFETCH-SM (21.10., rc31b D ..._1021_202608: with the 32-program copy the rest of a mixed D pass grew
    #   170-230 ms at equal rows_on, the MoE apply ~2x at T 512-1023 -- each copy block closes its SM to every
    #   prefill-sized Marlin block, 99 KB opt-in + 1 KB reserved = the SM's 100 KB): persistent programs of the
    #   prefetch's SIDE-STREAM row copy (clamped to [1, 32]; the synchronous copies keep 32). The copy is
    #   link-bound, so a few programs keep its rate. EM-FETCH carries pf_programs / pf_gbps.
    FLLIPER_MOE_POOL_EM_PREFETCH_PROGRAMS = EnvInt(4)
    # EM-PREFETCH-SM: while such a copy is in flight (host order: fork behind layer L's last row copy .. layer
    #   L+1's join), every Marlin GEMM (dense + MoE) launches sms - programs blocks: one full wave beside the copy
    #   instead of a second wave for the blocks the copy's SMs refuse. Never under graph capture; outside a
    #   window the grid is the one before. False = Marlin always takes every SM (the copy grid stays narrow).
    FLLIPER_MOE_POOL_EM_PREFETCH_SM_SHARE = EnvBool(True)
    # S51: the most routed ids (T x top-k) one EAGER-DEVICE-EM forward takes;
    # longer extends keep the host plan. 20480 = 2048 tokens at top-k 10 =
    # 97 % of rc13's D extends (837 of 863 on TP0). Every wave runs over all
    # lanes (the unserved ones on the zero row), so the extra zero-row GEMM
    # grows with T: ~0.95 x T x K rows per extra wave, ~0.2 s per extend on
    # a 3080 at T=2048 against the ~0.7 s of host-plan overhead it removes.
    # The workspace stays sliced (FLLIPER_OPT_MOE_POOL_EAGER_DEVICE_EM_SLICE).
    # 0 = no bound.
    FLLIPER_OPT_MOE_POOL_EAGER_DEVICE_EM_MAX_IDS = EnvInt(20480)
    # S51: at most this many pool waves per EAGER-DEVICE-EM forward (the bound
    # min(E_local, E - R) <= waves x (LRU + staging) must hold; NF D: 2 on
    # every rank). A layer that needs more keeps the host plan.
    FLLIPER_OPT_MOE_POOL_EAGER_DEVICE_EM_WAVES = EnvInt(4)
    # S51: (token, k) pairs one grouped GEMM of an EAGER-DEVICE-EM wave takes
    # at once (every wave runs over all T x K lanes, the unserved ones on the
    # zero row at weight 0, so the slice bounds the per-wave workspace).
    FLLIPER_OPT_MOE_POOL_EAGER_DEVICE_EM_SLICE = EnvInt(4096)
    # S51 metal instrument for EAGER-DEVICE-EM: the first N EM forwards PER
    # LAYER also run the plain host plan (H107 off) as the reference, one line
    # 'EAGER-DEVICE-STEP CHECK ... waves=W ...' each (own budget, apart from
    # the D-Mini-Extend check). S51r (review 18.10.): a deviation beyond fp
    # rounding does NOT stop the rank -- the reference IS the host plan, so
    # that extend is served by it, one ERROR line 'EAGER-DEVICE-EM
    # MISMATCH-FALLBACK layer N ...' names it, and that layer plans every
    # later extend past the graph form on the host (a defect report; the
    # default stays on, the other layers keep EM). 1 (default) = the first EM
    # extend of the process proves all layers once; 0 = off.
    FLLIPER_DEBUG_MOE_POOL_EAGER_DEVICE_EM_CHECK = EnvInt(1)
    # S51: the expert-major host loop stages each wave slice's pair indices
    # through PINNED host memory (_h2d_i64) instead of a pageable
    # ``torch.from_numpy(...).to(device, non_blocking=True)`` -- pageable ->
    # device is host-blocking (fn3g, the _build_lut note), so every wave of
    # every layer waited for its own fetch before the host could launch the
    # apply. Same values, same tensor. False: the pageable copy as before.
    FLLIPER_OPT_MOE_OFFLOAD_PINNED_WAVE_IDX = EnvBool(True)
    # H95: the captured decode step of the device-planned pool
    # (FLLIPER_MOE_OFFLOAD_GRAPH_MODE=pool) in up to N OVERFLOW WAVES. 0 or 1
    # (default) = off, the Task #40 worst case: a captured batch needs
    # min(bs x verify x top_k, E - R) <= LRU + staging rows, so the scratch
    # grows with the seats (Form A D bs2: 80 rows, residency 0.29 on the 3080
    # workers; bs6: 240 ids). N >= 2: the bound is min(ids, E - R) <= N x
    # (LRU + staging) -- wave 1 is the ordinary step, the experts it cannot
    # hold are served by the next wave over exactly their lanes (weight 0 in
    # every other wave), so the scratch stays that of bs1 and a step that fits
    # computes exactly as without waves. A graph whose batch fits one wave
    # captures no second one. Rank-uniform: every rank reads the launcher env;
    # the wave count itself is rank-local (no collective inside the MoE).
    FLLIPER_OPT_MOE_POOL_OVERFLOW_WAVES = EnvInt(0)
    # H95 probe: every N decode graph replays, one line per rank
    # 'MOE-POOL-DEMAND (H95)' with, per MoE layer since the last line, the
    # MAXIMUM number of distinct non-resident expert ids one step routed and
    # how many steps exceeded LRU + staging -- the measured demand the pool
    # bound is about, instead of its worst case. 0 (default) = off; the pool
    # tables then carry no demand counters and the step kernel is unchanged.
    FLLIPER_DEBUG_MOE_POOL_DEMAND = EnvInt(0)
    # heat record: a directory turns it on. Every pool layer keeps a
    # device histogram of the routed LOCAL expert ids of its captured decode
    # steps (one index_add_ in the step, no host read); D writes one JSON
    # record per rank at its sleep ('MOE-HEAT wrote ...') and zeroes
    # the counters at the wake. Unset (default) = off: no tensor, no op, the
    # captured graph is unchanged. Input of the planner's hot-set stage.
    FLLIPER_DEBUG_MOE_HEAT = EnvStr(None)
    # S3f miss record (layers/moe/pool_miss_cost.py): the records root
    # of the line (``.../records/<line>``, IPC plan section 2.2 req. 7 / VRAM
    # contract M3) turns it on. PR2 (30.09.): each D rank pairs, per timed
    # prefill forward, the device ms of its host-plan expert fetches
    # (``pool.host_fetch`` spans) with the rows THE SAME fetches loaded (a
    # window at the prefill timer's bracket; only a #691-paired, split-known
    # duration whose span count equals its fetch count counts), and writes
    # one JSON record per rank at its
    # sleep into ``<root>/<model_id>/owned_miss/`` (next to the heat
    # record). The launcher sets it for group D by default (evidence
    # ``records/pdflip``; --env-d names another root, empty = off); its owned
    # solve reads RECORD from K paired forwards per rank, else the seed.
    # Unset = off: one None test per fetch.
    FLLIPER_PDFLIP_OWNED_MISS_RECORD = EnvStr(None)
    # Owned cut from the profiles (the expert split on D
    # comes from the planner, not from a hand vector in the profile). The
    # owned solve weights its round over the decode batch-size mix the line
    # runs, "<bs>:<weight>,..." (unset = the measured default bs1 0.107 / bs2
    # 0.446 / bs3 0.447 of y6k -dres 01.10.; "bs1" = the old bs1-only solve).
    FLLIPER_PDFLIP_OWNED_BS_WEIGHTS = EnvStr(None)
    # Form-A base of the owned solve: "derive" (default) = the planner derives
    # the ownership that minimises the weighted round, the profile's
    # --rank-moe-ratio only seeds the search; "stated" = the stated vector is
    # the base (the old hand base, explicit override).
    FLLIPER_PDFLIP_OWNED_BASE = EnvStr("derive")
    # S54 (19.10.): the D extend in the owned solve. The objective adds
    # extends-per-decode-round x the extend's expert copy at the slowest
    # rank's link (card probe pinned H2D per card); unset = the rc14 seed
    # (256 new tokens per extend, 0.0256 extends per round, boot 1019_010742);
    # _PER_ROUND=0 switches the term off.
    FLLIPER_PDFLIP_OWNED_EXTEND_TOKENS = EnvStr(None)
    FLLIPER_PDFLIP_OWNED_EXTEND_PER_ROUND = EnvStr(None)
    # H95c:
    # D's per-seat posts are PHYSICALLY backed only for the seats
    # the phase occupies (n = d_seats.phase_seats of the wake's handoff_n); the
    # rest of the same VRAM backs extra expert-LRU rows on the attention host
    # (Form A TP0). Mechanism (pdflip/d_seat_vram.py): the Mamba/GDN temporal
    # state and the expert buffers keep their FULL virtual range (CUDA graphs
    # keep their addresses), the saver's span map (tms_csrc patch 3) maps only
    # slots(n) per layer resp. rows(cap) + k(n) per expert tensor, the slot
    # allocator hands out slots(n), the pool tables enable k(n) rows as device
    # values, D admits at most n. False (default) = byte-identical to H95 B;
    # the Next-Flash launcher profile writes it True into --env-d.
    # Rank-uniform: every rank of D reads the same launcher env.
    FLLIPER_OPT_PDFLIP_D_SEAT_VRAM = EnvBool(False)
    # D-SEAT-REWAKE:
    # D's phase seat count n moves LIVE at a
    # round boundary, rank-uniform, no weight legs, no P -- grow n -> n+k when
    # waiting requests find every seat taken (the expert rows the new seats'
    # GDN pages need go off, coldest first); shrink n -> n-k when seats stand
    # free and nobody waits, once the free time exceeds the MEASURED price of a
    # re-plan round trip (ski rental, the flip policy's shape) -- the freed
    # pages go back to expert rows. Needs FLLIPER_OPT_PDFLIP_D_SEAT_VRAM; read by
    # D's ranks AND by the front (which then counts D's seats at --d-bs).
    # SWITCH-DEFAULTS 1004: --profile nextflash states it ON (pdflip/form.py
    # STATED_SWITCHES); without a form / for qwen27b the default stays off.
    FLLIPER_PDFLIP_D_SEAT_REWAKE = EnvBool(_profile_default("FLLIPER_PDFLIP_D_SEAT_REWAKE", False))
    # H95c: the extra expert rows' VIRTUAL reservation per MoE TP rank
    # ("16,0,0"), written by the launcher from the seat table (rows at n=1
    # minus rows at the --d-bs cap, GERECHNET). Only the rows the runtime's
    # exact granule arithmetic funds in a phase are ever mapped; unset/empty or
    # 0 on a rank = no extra rows there.
    FLLIPER_PDFLIP_D_SEAT_EXPERT_ROWS = EnvStr("")
    # D's KV STAGES on the Form A attention host,
    # traded against the expert bank's tail rows at every wake (the third post
    # of the H95c span map, pdflip/d_seat_vram.py). Form values the launcher
    # writes into --env-d, never operator knobs; they act only with
    # FLLIPER_OPT_PDFLIP_D_SEAT_VRAM on group D.
    #   _TOKENS: the stages' KV tokens ascending, "262144,393216,524288"; the
    #     pool is VIRTUALLY the last one, physically the first at boot. Fewer
    #     than two stages = no stages (byte-identical to H95c).
    #   _ROWS: the expert rows ON in the boot form (S0 at the --d-bs cap) that
    #     the higher stages take back -- part of FLLIPER_PDFLIP_D_SEAT_EXPERT_ROWS.
    #   _MAX_BY_SEATS: the highest stage a phase of n = 1..--d-bs seats may
    #     take ("2,2,2,2,2,2"; empty = every stage). The launcher derives it
    #     from the same geometry TP0 checks at its first wake, and from the
    #     captured overflow waves when the stage must not add one. Replicated:
    #     every rank picks the stage from these and the wake request alone.
    FLLIPER_PDFLIP_D_KV_STAGE_TOKENS = EnvStr("")
    FLLIPER_PDFLIP_D_KV_STAGE_ROWS = EnvInt(0)
    #   _ROWS_BY_RANK (S3g): the stage rows ON per D rank ("6,21,8") when
    #     the KV lies on more than the attention host (the token cut: every
    #     rank holding FA KV trims it to S0 and funds its higher stages from
    #     its own expert rows). Empty = _ROWS on every rank, byte-identical.
    FLLIPER_PDFLIP_D_KV_STAGE_ROWS_BY_RANK = EnvStr("")
    FLLIPER_PDFLIP_D_KV_STAGE_MAX_BY_SEATS = EnvStr("")
    # the stage follows the next wake's demand alone -- every stage is
    #   open to every seat count (MAX_BY_SEATS is not read), the smallest one
    #   holding the phase's KV tokens is taken. The captured waves are priced
    #   for the lowest stage row count (the launcher raises the wave cap it
    #   derived, or refuses a told one by name). Off = the table, byte-identical.
    #   Default ON since 29.09. (metal: z30x2 kvdemand 09291210, D.log _121057 --
    #   '#251 WAKE-RESHARD n=2 stage=S1 tokens=393216 demand=262276 over=no' at
    #   bs2 x 128k, every other wake S0, needle MATCH, no death). Inert without a
    #   stage form (< 2 stage tokens): the 27B never gets one.
    FLLIPER_PDFLIP_D_KV_STAGE_BY_DEMAND = EnvBool(True)
    # D-MEM-SCHED (29.09.): one budget
    #   per D rank -- a seat-row shrink moves the dropped rows' experts into the
    #   coldest kept rows first (pdflip/d_mem_sched.py). ON by default; this is
    #   the diagnosis-only emergency stop, not a feature switch.
    FLLIPER_PDFLIP_DISABLE_D_ELASTIC_ROWS = EnvBool(False)
    # D-MEM-SCHED floor/room re-check (01.10., NF y6k: 32 % of the D-TP0
    #   scheduler in max_live_page, a device sync + a group collective every
    #   decode round under a pending shrink; host gap 9 ms/round vs 2.9 in
    #   x176). While a shrink stays pending and nothing replicated changed,
    #   the floor and the room below the cap are re-read after 1, 2, 4, ...
    #   up to this many rounds (an end event, a lift or a demand change
    #   re-reads at once; the room re-reads before decode can use up its
    #   slack). 1 = every round (the old behaviour).
    FLLIPER_PDFLIP_D_MEM_RECHECK_ROUNDS = EnvInt(64)
    # KV-STAGE warm refill (01.10., y6h: 179 shrinks, 178 on an end event, 72
    #   of 109 grows within 5 s after one): a seat-row shrink remembers the
    #   experts it sent to the store, hottest first; the next grow refills its
    #   freed rows with them at once (the miss path's copy, no new VRAM)
    #   instead of letting each one miss cold. False = byte-identical lazy fill.
    FLLIPER_PDFLIP_D_SEAT_WARM_REFILL = EnvBool(True)
    # D-TRANSIENT-LEND (01.10.): between
    #   two extends D's statically booked transient (corridor floor above the
    #   near-OOM edge, awake overshoot, extend activation, the KV share the
    #   stage does not map) sits free on the card -- fqnsdm 01.10.: 1.7-2.0 GiB
    #   NVML-free per rank for ~95 % of D's time. It is lent as extra LRU
    #   expert rows after SETTLE decode rounds and returned (rows OFF coldest
    #   first, sync, unmap) before the next extend / stage move / wake
    #   (pdflip/d_transient_lend.py). ON by default; off = byte-identical.
    FLLIPER_PDFLIP_D_TRANSIENT_LEND = EnvBool(True)
    #   The near-OOM edge per D rank (MiB, "767,700,701"): the launcher writes
    #   the card ledger's floor beside FLLIPER_PDFLIP_EXTEND_TRIM_MIB. Unset = no
    #   lend (nothing is guessed).
    FLLIPER_PDFLIP_D_LEND_FLOOR_MIB = EnvStr(None)
    #   Virtual seat rows a lend may take above the rank's own seat rows (VA
    #   only: unmapped rows cost no byte), per rank or one value; only ranks
    #   that already have seat rows get them.
    FLLIPER_PDFLIP_D_LEND_HEAD_ROWS = EnvStr("16")
    #   The lend lattice: the bank's plans are cut every STEP rows so a lend
    #   and its return release whole cells only (S1-Wisch).
    FLLIPER_PDFLIP_D_LEND_STEP_ROWS = EnvInt(4)
    #   Decode rounds in a row before a lend (a burst of extends lends nothing).
    FLLIPER_PDFLIP_D_LEND_SETTLE_ROUNDS = EnvInt(8)
    #   S78 (19.10., basic law VRAM=experts): a SHORT extend (the front's R2
    #   class, u < halbX) gives back only the lent cells its activation needs --
    #   the rc12g chunk model's own price (300 MiB + rate x rows over the lend
    #   floor) -- and keeps the rest ON through the mixed forward. rc17 D
    #   (1019_171636), all three ranks: a short mixed extend grew the allocator
    #   by <= 65-437 MiB (T < 1024) while the full return left 2.0-2.2 GiB free
    #   (p50) at its start, and every return cost a re-lend of ~300 ms decode
    #   pause after it. Big or unpriced extends (and a rank without a chunk
    #   rate) return everything as before. False = the full return, byte for
    #   byte.
    FLLIPER_PDFLIP_D_LEND_KEEP_SHORT = EnvBool(True)
    #   LEND-COST (21.10., nf-rc30-tp0lend-1021): the KEEP-SHORT price follows the MEASURED card cost of the
    #   extend's row class on this rank (target extend: Q-694b's max(allocator peak - start, reserved growth)
    #   after the trim, plus the draft extend's reserved growth; max per class <= 64 / powers of two, ratchet
    #   up, valid up to the widest extend measured in the class) -- price = max(lend floor, 300 + rate x rows, 300 + measured cost); a class without a reading keeps
    #   the old price. NF rc30 D (1021_063252): TP0, a start-rate rank, priced a 5-row extend with the S78 sum
    #   767 + 300 + 0.5871 x 5 = 1069 MiB and gave rows back 1223x in 2 h 13 min (133.9 s host, each a decode
    #   pause), while its <= 64-row extends grew the allocator by <= 449 MiB. Only ranks with a lend floor (D)
    #   measure. Lines EXTEND-LEND-COST (new class maximum) and EXTEND-LEND-COST HALT (an extend batch ended
    #   under the 300 MiB line). False = the old price and no reading on TP0, byte for byte.
    FLLIPER_PDFLIP_D_LEND_MEASURED_PRICE = EnvBool(True)
    #   D-MEM-SHARE (20.10., nf-decode-host-1020): the D-MEM-SCHED census counts a prompt prefix two
    #   requests hold in ONE set of tree pages once (group-agreed credit, pdflip/d_mem_share.py). rc28 D
    #   (1020_174205): 106 of 116 KV-stage grows were held by the stage they left once the matched prefix
    #   counted once -- each a live move (and an end-event shrink) inside a decode pause. False = the plain
    #   sums byte for byte.
    FLLIPER_PDFLIP_D_MEM_SHARE = EnvBool(True)
    #   S93 (20.10., basic law VRAM=Experts; S91 nf-s91-decode-regression-1020.md): "extend pending" counts
    #   only waiting requests D's admission can TAKE -- not the ones its own verdicts hold out (the park gate's
    #   older_live / held_for_older / park-first barrier, ``AdmissionGate.skip``; a DQH-held queue,
    #   ``DHeadHold`` armed on the unchanged fingerprint). rc20 D (1020_081757): the waiting queue was non-empty
    #   in 99 % of the decode rounds (best boot 1017_183228: 0 %), every lend went back 0-2 s later, decode ran
    #   on 4-7 expert rows instead of > 20 (bs1 34.3 vs 22.9 gpu-ms). False = any waiting request is pending,
    #   as before.
    FLLIPER_PDFLIP_D_LEND_HOLD_AWARE = EnvBool(True)
    # S78 EM-FETCH (19.10.): per EAGER-DEVICE-EM forward and rank, the rows
    #   and bytes the pool steps copied host->device and the device time of
    #   those copies (CUDA events around copy_rows) beside the device time of
    #   the whole MoE EM span -- the split of a mixed D round into expert H2D
    #   and the rest, read without a sync (event query + pinned non-blocking
    #   D2H, logged a forward later). Rank-local, no collective, every rank
    #   (the pacer of a forward is the slowest link). False = no event, no line.
    FLLIPER_PDFLIP_EM_FETCH = EnvBool(True)
    # 29.09. (Grundgesetz): KV stages BELOW the booked S0 at this
    #   granularity (floor, 2 x floor, ... < S0, e.g. 32768). The plan still
    #   books S0; the KV between the floor and S0 is born unmapped and funds
    #   expert rows that the wake / the D-MEM-SCHED tick turn off as the known
    #   tokens grow. 0 = no stage below S0, byte-identical.
    FLLIPER_PDFLIP_D_KV_STAGE_FLOOR_TOKENS = EnvInt(0)
    # How a prefill forward that overflows the scratch region is split.
    #   "token"  (default) -- waves are disjoint TOKEN subsets; every wave
    #     re-fetches the spill experts its tokens need, so a spill expert is
    #     streamed once PER WAVE (~62x per 2048-token chunk at C=16).
    #   "expert" -- waves are disjoint SPILL-EXPERT groups; each spill expert is
    #     streamed EXACTLY ONCE per chunk (H2D volume drops by the wave count).
    #     Byte-identical to "token": each wave computes the per-(token, k-slot)
    #     contributions into a fixed [T, top_k, H] buffer indexed by the k-slot
    #     (which the routing fixes, independent of the wave split), and the top-k
    #     reduction runs once at the end over the full buffer in k order -- the
    #     same reduction, over the same values, as the unsplit path. Costs one
    #     transient T*top_k*H buffer per layer (freed at the end of the forward).
    # Decode (single-wave) is unaffected by this flag.
    FLLIPER_MOE_OFFLOAD_WAVE_ORDER = EnvStr("token")
    # fnFL2 H20b: plan an expert-major prefill forward on a numpy array (one
    # D2H copy + np.unique) instead of topk_ids.tolist() + per-element Python.
    # Desk bench at T=16384 K=10: ~26 ms host Python per MoE layer after the
    # rendezvous, the GPU idle through it (~0.75 s of PP0's 5.5-s chunk).
    # Same waves, same pair array -> byte-identical forward. Falls back to the
    # list path whenever a list consumer is on (router stats, hot calibration,
    # heat window, NaN guard) and below 4096 routed pairs (decode).
    FLLIPER_MOE_OFFLOAD_PLAN_VECTOR = EnvBool(False)
    # Per-forward CUDA-event split of a prefill chunk: MOE-OFFLOAD-TIMING-PREFILL
    # (expert stream vs grouped GEMM), ATTN-TIMING-PREFILL (full vs linear
    # attention) and PLE-GATHER-PREFILL (the stage-0 CPU gather). One host sync
    # per forward per rank. The older call sites still read the raw key.
    FLLIPER_MOE_OFFLOAD_TIMING = EnvBool(False)
    # fnFL2 H20: FWD-TIMING-PREFILL -- one CUDA-event TIMELINE per plain
    # prefill forward (layers/fwd_timeline.py): every component boundary
    # (embed, ple, hc, dense, qsa_idx, attn, linear, shared, gate, moe_plan,
    # moe_fetch, moe_apply, other) records one event, the segments telescope,
    # so their sum is the forward's span and the line is comparable with the
    # rank's gpu-ms. No host sync in the forward; read at the next forward.
    FLLIPER_PDFLIP_PREFILL_TIMING = EnvBool(False)
    # fnFL2 H67: the flush of ATTN-TIMING-PREFILL / MOE-OFFLOAD-TIMING(-PREFILL)
    # (layers/prefill_timing.flush_wait) waits on the recorded events of the
    # forward it reads instead of torch.cuda.synchronize(). The device-wide
    # wait at the stage's head layer also joins the async PP proxy send of the
    # previous chunk, which completes only when the next stage posts its
    # receive: on a stage faster than its successor the instrument parked the
    # forward for the successor's remaining compute (x167 PP0 chunk 4/5:
    # 548/639 ms inside 'linear', burst forward 16: 1196 ms) and gpu-ms counted
    # it as compute. Same events, same sums. Off: the device-wide wait.
    FLLIPER_PDFLIP_ENABLE_TIMING_EVENT_FLUSH = EnvBool(False)
    # fnFL2 H28 (Task #53): the decode round's all-reduce census by class.
    # On: the Form A MoE-input carrier records under its own collective-clock
    # family 'tp.moe_carrier' (the combine keeps 'tp.all_reduce'), and every
    # _EVERY decode rounds each rank prints BARLINK-ROUND-CENSUS (count,
    # bytes and kernel mode as captured, mean/min span, transport floor vs
    # skew). Names only -- no collective changes. Off: byte-identical.
    FLLIPER_PDFLIP_AR_ROUND_CENSUS = EnvBool(False)
    FLLIPER_PDFLIP_AR_ROUND_CENSUS_EVERY = EnvInt(50)
    # PdFlip launcher: group P's --chunked-prefill-size (tokens). The launcher
    # names the chunk ONCE (CHUNKED_PREFILL_TOKENS) because the PP-cut solver,
    # the depth funding and P's argv must all price the same chunk; an argv
    # override alone (EXTRA_P_ADD) would ship a cut solved for another chunk.
    # 4096 is the flip form; 8192 is the fn7t best form (L2 lever, 24.09.).
    # D keeps 4096 (X's floor, K5).
    FLLIPER_PDFLIP_P_CHUNKED_PREFILL_TOKENS = EnvInt(4096)
    # H92 (--p-chunk-policy dynamic, NF line): the forward budget of group P
    # plans the token STREAM of every waiting request ('stream', set by the NF
    # launcher) instead of the head request alone (unset/'request', the 27B
    # budget). Read as a mapping by pdflip/p_chunk_nf.budget_is_stream, like the
    # shared FLLIPER_P_CHUNK_POLICY/SPEC; inert without a dynamic planner.
    FLLIPER_P_CHUNK_BUDGET = EnvStr("")
    # fnFL2 H37 (agent load = many small prefills): group P's
    # --pp-max-micro-batch-size. Unset/False = stock: the scheduler derives it
    # as max_running_requests // pp_size (scheduler.default_pp_micro_batch_size),
    # i.e. ONE request per forward for --p-bs 1..5 on PP3. True: the launcher
    # emits P's effective --max-running-requests UNDIVIDED, so one forward may
    # carry several requests up to the chunk budget (the requests' total stays
    # bounded by req_to_token_pool = --max-running-requests). Admission cap
    # only, no allocation: kept out of the ring form key.
    FLLIPER_PDFLIP_ENABLE_P_UNDIVIDED_MICRO_BATCH = EnvBool(False)
    # fnFL2 H42: several END-ANCHOR tails per P forward. Unset/
    # False = stock: a whole-fit prompt's body [0, N-1') mints THE chunked
    # continuation (`scheduler.chunked_req`, one per pass), so at
    # most ONE request reaches its end per forward and the second whole-fit
    # prompt of a pass is refused. True (and FLLIPER_PDFLIP_END_ANCHOR
    # armed, i.e. group P only): each anchor body becomes an ANCHOR TAIL of
    # its own (`Scheduler.anchor_tails`); the tails [N-1', N) are re-added
    # together in the next pass. Inert without the END-ANCHOR (group D).
    FLLIPER_PDFLIP_ENABLE_P_MULTI_ANCHOR_TAILS = EnvBool(False)
    # TURN ANCHOR (pdflip/turn_anchor.py, 29.09.): the chat template's turn-start
    # token id (<|im_start|> = 248045 on Qwen3.8-27B and NF). Set on group P,
    # a prefill step whose extend holds the start of the prompt's LAST message
    # snapshots the recurrent state there too (a second extend track in the
    # same forward) and inserts it as its own anchor -- where the next turn
    # and a client's side request fork. Unset/None = every path byte-identical.
    FLLIPER_PDFLIP_TURN_ANCHOR_TOKEN = EnvInt(None)
    # D-FORK-ANCHOR (pdflip/turn_anchor.py, 21.10., NF rc30 1d822bd150): the TURN / CLOSE-FORK / GEN-FORK
    # tracks on group D too (overlap schedule allowed: the slot is written by the step's own track gather and
    # published in the same insert call as the step's own track); a Form A worker gets a split-only plan.
    # Default ON (new features on); 0 = group D plans nothing, byte-identical to rc30.
    FLLIPER_PDFLIP_D_FORK_ANCHOR = EnvBool(True)
    # TWIN ANCHOR (pdflip/twin_anchor.py, 30.09., NF y4a pdflip-16-28): where the
    # turn anchor and the twin deferral are armed, a prefill step also tracks
    # the state at floor_page(shared - 1) of every fork twin still queued
    # behind the request (one more gather row, one mamba slot), and a twin
    # waits only for a source that promised an anchor <= shared. 0 = off.
    FLLIPER_PDFLIP_TWIN_ANCHOR = EnvBool(True)
    # TWIN CHAIN (S79, 19.10., NF rc17 boot ..._1019_171636 pdflip-0-1/0-4/0-5;
    # pdflip/p_twin_defer.py rule 6): a held twin released in the same PP0 pass
    # as an OLDER sibling (released with it, or in flight and not deferred) that
    # shares a deeper boundary with it than its own sources did, waits behind
    # that sibling instead of registering its read now -- 0-4 shared 81565 with
    # 0-1 but registered with it at told 3584 and prefilled 78023 tokens 0-1
    # published meanwhile. Bounded by the twin's Frist (since its intake).
    # 0 = rc17 byte for byte.
    FLLIPER_PDFLIP_P_TWIN_CHAIN = EnvBool(True)
    # GEN-FORK TRACK (S57, 19.10., NF rc15 pdflip-42-262; pdflip/turn_anchor.py):
    # where the turn anchor is armed, a prefill step whose own (END) track lies
    # past the generation prompt's <|im_start|> (N % page in 1..4 on NF) also
    # tracks the state at floor_page(g) -- where a sibling request forks. One
    # gather row, one mamba slot, same forward. 0 = off (rc15 byte for byte).
    FLLIPER_PDFLIP_GEN_FORK_ANCHOR = EnvBool(True)
    # SYS-GRID TRACK (S62 4b, 19.10., NF rc15 pdflip-2-8; pdflip/turn_anchor.py):
    # where the turn anchor is armed, a prefill step inside the prompt's FIRST
    # message (system + tool list, up to the second <|im_start|>) also tracks the
    # state every FLLIPER_PDFLIP_SYS_GRID_TOKENS tokens -- each grid point snapped
    # down to the lowest tool-GROUP boundary (built-in -> MCP, MCP server change)
    # inside its window -- plus floor_page(segment end). A tool-list variant then
    # loses at most one grid window (rc15 2-8: 0 instead of 5056 tokens). One
    # gather row + one mamba slot per point, same forward, once per system-prefix
    # variant. 0 = off (byte for byte).
    FLLIPER_PDFLIP_SYS_GRID_ANCHOR = EnvBool(True)
    FLLIPER_PDFLIP_SYS_GRID_TOKENS = EnvInt(4096)
    # cost bound: at most this many points per prompt (the arena's per-request
    # share cap is 21 slots; more grid points would displace the request's own
    # anchors). A longer first message widens the grid instead.
    FLLIPER_PDFLIP_SYS_GRID_MAX = EnvInt(16)
    # Qwen3.x token ids (tokenizer.json, verified 19.10.): a tool line of the
    # chat template's <tools> block starts '{"type": "function", "function":',
    # its name field is '"name": "' and an MCP tool's name starts 'mcp__'
    # (separator '__'). Empty = no tool snapping (the plain grid).
    FLLIPER_PDFLIP_SYS_GRID_TOOL_HEAD = EnvStr("4754,1267,763,328,1628,487,328,1628,763")
    FLLIPER_PDFLIP_SYS_GRID_TOOL_NAME = EnvStr("591,763,328")
    FLLIPER_PDFLIP_SYS_GRID_MCP_PREFIX = EnvStr("76,4520,548")
    # fnFL2 H42b: burst assembly on the DECIDING P rank (PP0), only while
    # multi anchor tails are armed. A pass that would carry nothing but new
    # bodies is held back up to this many ms while more of a burst is still
    # arriving (a new rid seen within the last window/4 ms) or still waiting
    # for its store verdict -- so the burst runs as ONE body forward
    # instead of the first arrival alone (x153b: fwd13 carried one 7.8k body
    # for 2.4 s while three more requests were already on P). Released at
    # once when the chunk budget or the seats are full. 0 = off.
    FLLIPER_PDFLIP_P_BURST_ASSEMBLY_MS = EnvInt(0)
    # Device-planned expert pool (FLLIPER_MOE_OFFLOAD_GRAPH_MODE=pool): what an
    # EAGER forward (extend, eager first verify) leaves of the decode LRU.
    # True (default): only the LRU rows the eager pass actually WROTE take its
    # experts; every row it did not write keeps its expert and its recency --
    # the bytes in it did not change, so the device mapping stays true. False:
    # the old behaviour, every unwritten LRU row is freed, so each request's
    # decode starts from an empty LRU (fnFL2x100 MID-2, a radix-hit repeat of
    # the same prompt: TP0 pool.fetch 53-68 ms in the first graph rounds, 8-13
    # ms once re-warmed). Rank-uniform: every rank reads the same launcher env.
    FLLIPER_OPT_MOE_POOL_KEEP_LRU = EnvBool(True)
    # hand the weight VRAM freed by the expert offload to the KV pool.
    # Default ON, but STRICTLY scoped to the offload lane -- every effect is
    # additionally gated on FLLIPER_MOE_RESIDENT_EXPERT_FRACTION < 1.0, so with
    # offload off (the default) this flag changes nothing and the sizing path
    # stays byte-identical. On the offload lane it (a) enforces that the offload
    # is installed BEFORE the KV pool is profiled -- otherwise the profiler
    # measures the pre-offload footprint and the reclaim is lost, which was the
    # #77 "known limitation"; (b) synchronizes the release across the TP group
    # so every rank's freed blocks are back with the driver before ANY rank
    # takes its free-memory reading; and (c) logs the reclaimed bytes. Set to
    # False to fall back to the unsynchronized, unaccounted behaviour.
    FLLIPER_MOE_OFFLOAD_KV_REGAIN = EnvBool(True)
    # router-distribution and VRAM residency hit-rate counters in the
    # expert-offload path. Opt-in; off by default and the counters are then not
    # even constructed, so the offload path costs one `is not None` test. When
    # on, every eager offload forward folds its already-materialized routing
    # decision (topk_ids.tolist(), the sync run_waves pays anyway) into a
    # per-layer expert-activation histogram plus hit/miss against the resident
    # set. No extra device sync and nothing in the kernel. Captured decode steps
    # (FLLIPER_MOE_OFFLOAD_CUDA_GRAPH) are not counted -- counting them would
    # require the host sync that path exists to avoid; the dump flags this.
    FLLIPER_EXPERT_STATS = EnvBool(False)
    # Fill the GGUF MoE offload's two tiers FROM THE WEIGHT STREAM.
    # Without this the interception point is process_weights_after_loading,
    # which the loader runs only after the complete load_weights pass -- so
    # every owned expert first accumulates in host anon memory and the residency
    # plan arrives too late to prevent the peak it exists to prevent (boot
    # attempt 5: rank 0 OOM-killed at 90.7 GiB of anon on a swapless
    # 98.5 GiB box). With it on, each expert is routed into its tier as it
    # leaves the stream and the peak is pinned tier + one layer's expert set.
    # Only ever consulted on a layer the offload already covers
    # (FLLIPER_MOE_RESIDENT_EXPERT_FRACTION < 1.0 and a ggml type with a MoE
    # kernel), so a default GGUF boot is byte-identical either way. Set to 0 to
    # fall back to the accumulate-then-materialize path -- a debugging switch,
    # not an operating mode.
    FLLIPER_MOE_GGUF_STREAM_STAGING = EnvBool(True)
    # log the streaming stager's own byte accounting at every layer
    # boundary (cumulative pinned/resident/streamed bytes plus the in-flight
    # peak), so a boot's external RAM monitor can be cross-checked against what
    # the code thinks it is holding. Off by default; pure logging.
    FLLIPER_MOE_STAGING_TRACE = EnvBool(False)
    # (a): materialize COLD experts on FIRST TOUCH instead of reading every
    # one of them into the pinned host tier at load time. The tier is still
    # allocated at load (so every byte figure and capacity check is unchanged);
    # only the reads move to the first router hit for that expert, behind the
    # same ``pool[row]`` accessor the prefetch and the cold shard
    # already use -- neither consumer gains a branch. Requires a door that can
    # hand ``stage_experts_into_tiers`` a per-expert ``ExpertFileRef``; a door
    # that cannot stages eagerly regardless of this flag, so turning it on can
    # never make a boot read LESS than it can prove it is able to re-read.
    # Off by default: a lazy tier trades a shorter boot for a first-token stall
    # per cold expert and for a hard dependency on the checkpoint staying in
    # place, and neither is a default anybody should get without asking.
    FLLIPER_EXPERT_LAZY_STAGING = EnvBool(False)
    # Dump prefix; each rank writes "<prefix>.<rank_tag>.json". Default /tmp.
    FLLIPER_EXPERT_STATS_PATH = EnvStr("")
    # Additionally dump every N seconds (0 = only on exit / SIGUSR2).
    FLLIPER_EXPERT_STATS_INTERVAL_SEC = EnvFloat(0.0)
    # cut 2: rank -> physical card UUID vector, one per WORLD rank in
    # world_rank order, published by the launcher so no worker needs a
    # collective to learn the group's placement (link-proportional
    # cold-expert shards are the first consumer). Normally written by
    # _launch_subprocesses; set it by hand for a launch that does not go
    # through it, and a hand-set value is never overwritten.
    FLLIPER_RANK_CARD_UUIDS = EnvStr("")
    # Licence for the LAUNCHER to create a CUDA context purely to resolve that
    # vector. Off by default: the context costs a few hundred MiB on every
    # visible card, in the process that is about to spawn workers onto them.
    # Unnecessary with --rank-gpu-id, whose validation resolves the cards
    # already.
    FLLIPER_RANK_CARD_PROBE_CUDA = EnvBool(False)
    # weakest provenance the cold-expert host split may be weighted by --
    # "measured" (the rigmon card probe's timed H2D, or an operator-supplied
    # FLLIPER_MOE_HOST_SHARD_RATIO vector) or "estimate" (the NVML PCIe
    # width x generation nameplate derivation). "absent" is not selectable in
    # either setting; an unknown link yields an equal split, which is exactly
    # today's assignment.
    FLLIPER_MOE_HOST_SHARD_MIN_PROVENANCE = EnvStr("estimate")
    # Allow cold-expert delegation on a layer whose ranks hold DISJOINT
    # expert ranges (the #82 GGUF expert-dim shard). Off, because there it is
    # unsound: a delegated expert is not relocated to a peer, it is absent, and
    # the first token routed to it fails. Measured 2026-08-02 on V4-Flash TP=3 --
    # all 43 layers staged, then every rank died on the first forward. The flag
    # exists to develop the missing reachability mechanism (a shared-memory host
    # pool, or replicated experts with an EP dispatch) against a real boot. It
    # is not a performance option.
    FLLIPER_MOE_HOST_SHARD_UNSAFE_DELEGATE = EnvBool(False)
    # slice 2: put this rank's cold expert pool in a NAMED SHARED segment
    # (/dev/shm) instead of a private pinned allocation, and publish a manifest
    # so peers can DMA a delegated expert's row out of it. This is the
    # reachability mechanism the refusal above names as missing: with it on, a
    # delegated cold expert is relocated rather than absent. Off by default --
    # the tier costs a tmpfs-visible allocation and the shm size cap is not
    # restart-persistent, so it is the decision.
    FLLIPER_MOE_COLD_TIER_SHM = EnvBool(False)
    # Bounded wait for a peer's cold-tier manifest at the FIRST fetch, which is
    # long after every rank has loaded. Not a barrier: it expires with a named
    # error rather than hanging the group.
    FLLIPER_MOE_COLD_TIER_MANIFEST_TIMEOUT_S = EnvFloat(30.0)
    # slice 2, graph seam: capture a decode graph over a layer whose cold
    # rows live in a peer's segment. BOOT-PENDING -- the UVA device pointer for
    # a peer mapping needs cudaHostGetDevicePointer on the registered range and
    # has not been exercised on hardware, so the capturable installer refuses
    # by default rather than capturing a graph over an address it has not
    # verified. Graphs pin ADDRESSES, not contents, so the seam is sound in
    # principle; this flag exists to prove it in a card window.
    FLLIPER_MOE_COLD_TIER_GRAPH_UNSAFE = EnvBool(False)
    # slice 3: which policy produced the installed --rank-moe-ratio, so a
    # dump can tell a SOLVED vector from one an operator typed. Written by
    # the launcher when it resolves "--rank-moe-ratio link"; read only by the
    # expert-stats dump. An A/B arm that cannot identify itself is an A/B whose
    # null result was never tested.
    FLLIPER_MOE_COMPUTE_POLICY = EnvStr("")
    # slice 3: the "moe" family vector the solve held the RESIDENT
    # expert mass against, i.e. the plan the boot would have run without
    # "--rank-moe-ratio link". Written by the launcher next to the policy label
    # above; read by the residency sizing in every worker so a rank that GAINS
    # experts does not also gain resident VRAM. Absent = today's sizing.
    FLLIPER_MOE_COMPUTE_BASE_PLAN = EnvStr("")
    # slice 3: per-rank cold-traffic coefficients ("a,b,c", mean 1),
    # measured from a PRIOR boot's dump with
    # cold_traffic_coefficients_from_measurement. Without them the solve uses
    # the first-order model (a cold expert is fetched, a resident one is not),
    # which the reference-rig battery shows has a per-rank residual. There is
    # deliberately no automatic dump -> launch path: a coefficient measured on
    # one recipe is not a property of the rig.
    FLLIPER_MOE_COLD_TRAFFIC_COEFFICIENTS = EnvStr("")
    # Weightless-KV streaming block-decode graphs: max decode capture
    # bucket. Each bucket carries a full ladder block-wrapper pool (~8 MB int
    # workspace per block), and the host-spill graph path only supports bs=1;
    # larger decode batches fall back to the eager block loop.
    FLLIPER_WL_GRAPH_MAX_BS = EnvInt(1)
    # Weightless-KV streaming H2D prefetch / double-buffer: carve TWO
    # block-sized staging regions and, inside the captured block-decode graph,
    # issue each block's host-spill H2D copy on a side stream so it overlaps
    # the previous block's attention (PCIe transfer hidden behind compute).
    # Rank-local only -- no collective is added or reordered. Set 0 to restore
    # the single-buffer serial-copy behavior (A/B knob).
    FLLIPER_WL_H2D_PREFETCH = EnvBool(True)
    FLLIPER_NVFP4_CKPT_FP8_GEMM_IN_ATTN = EnvBool(False)
    FLLIPER_NVFP4_CKPT_FP8_NEXTN_MOE = EnvBool(False)
    FLLIPER_QUANT_ALLOW_DOWNCASTING = EnvBool(False)
    FLLIPER_FP8_IGNORED_LAYERS = EnvStr("")
    FLLIPER_FP4_IGNORED_LAYERS = EnvStr("")

    # Flashinfer
    FLLIPER_IS_FLASHINFER_AVAILABLE = EnvBool(True)
    FLLIPER_FLASHINFER_USE_PAGED = EnvBool(False)
    # Default to the pick from flashinfer
    FLLIPER_FLASHINFER_WORKSPACE_SIZE = EnvInt(384 * 1024 * 1024)
    # #50 root fix: zero every flashinfer float workspace when a request
    # finishes. The fa2 split-KV kernels read workspace regions the current
    # forward did not write; on a fresh boot those read as first-touch zeros
    # (the contract the kernels were validated against), afterwards as the
    # previous request's partials — making outputs a function of the request
    # ordinal (greedy near-tie flips; degenerate fixed point under cuda
    # graphs). One ~384 MiB memset per finished request (~0.5 ms). Set 0 to
    # restore the old (nondeterministic-across-requests) behavior.
    FLLIPER_FLASHINFER_ZERO_WORKSPACE_PER_REQUEST = EnvBool(True)
    # Enable NVFP4 per-token activation scaling path for FlashInfer TRT-LLM MoE.
    FLLIPER_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION = EnvBool(False)
    # fLLiper needs to know FlashInfer NVFP4 4over6 config to compute the global scale factor.
    FLASHINFER_NVFP4_4OVER6 = EnvBool(False)
    FLASHINFER_NVFP4_4OVER6_E4M3_USE_256 = EnvBool(False)
    # Skip-softmax threshold scale factor for TRT-LLM attention (prefill and decode separately).
    # None = standard attention. See https://arxiv.org/abs/2512.12087
    FLLIPER_SKIP_SOFTMAX_PREFILL_THRESHOLD_SCALE_FACTOR = EnvFloat(None)
    FLLIPER_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR = EnvFloat(None)
    # SM120 FlashMLA decode backend: "flashinfer" (default), "triton", or "torch".
    FLLIPER_SM120_FLASHMLA_BACKEND = EnvStr("flashinfer")

    # Triton
    FLLIPER_TRITON_DECODE_ATTN_STATIC_KV_SPLITS = EnvBool(False)
    FLLIPER_USE_CUSTOM_TRITON_KERNEL_CACHE = EnvBool(False)
    # QSA rows kernel launch (fnFL2 H58, layers/attention/qsa/sparse_attn.py):
    # overrides the device-name-keyed (H20 / else L20) BLOCK_N / num_warps /
    # num_stages table of sparse_attn_rows_triton, optionally per arch, e.g.
    # "sm86:512=32/4/2,inf=64/4/2" (only sm86 changes) or "inf=32/8/2" (all).
    # Empty = the table (default). Launch parameters only, same math.
    FLLIPER_FORCE_QSA_ROWS_CONFIG = EnvStr("")
    # QSA rows kernel fp8 decode (fnFL2 H65, same file): the kernel decodes
    # every selected fp8 K/V byte once per (query, kv head) program; the
    # default exp2 decode costs ~23 SASS instructions per element, ~95 % of
    # the loop of every spill-free launch config (offline compiled, sm86 and
    # sm120). "bits" = fp32 bit construction (~12), "ptx" = packed inline PTX,
    # four bytes per instance (sm80+, ~3.5); both give the same value for all
    # 256 codes. Grammar [smXX:]MODE[;...] (MODE exp2|bits|ptx), an arch group
    # wins over a generic one, e.g. "sm86:ptx" moves only the 3080 stages.
    # Empty = exp2 (default; the kernel compiles to the same SASS as before).
    # LEISTUNGSSCHALTER: --profile nextflash defaults it ON per group (registry
    # group_switch_defaults, pdflip/form.py); this global default stays (27B).
    FLLIPER_PDFLIP_QSA_FP8_DECODE = EnvStr("")
    # QSA prefix-free prefill launch (fnFL2 H65, F2 of H58, same file): the
    # first chunk of a prompt and every short prefill run _sparse_gqa_prefill
    # with the same table row, (16, 1, 2) above 512 rows = 3 warps per SM on
    # sm86 and sm120 (offline compiled, latency-bound). The
    # FLLIPER_FORCE_QSA_ROWS_CONFIG grammar, for this launch only, e.g.
    # "inf=32/8/2". Empty = the table (default). Launch parameters only.
    FLLIPER_PDFLIP_QSA_PREFILL_CONFIG = EnvStr("")
    # QSA rows resolve on EAGER forwards (fnFL2 H65, qwen_sparse_attn_backend
    # _qsa_rows_fused_route): True routes the P prefix chunks through the
    # fused Triton resolve the graph path already uses (qsa/rows_resolve.py)
    # instead of the torch chain, whose int64 top-k copy, gather, full_like and
    # where hold ~0.57 GB per full-attention layer of a 16k chunk above the
    # 134-MB rows. Same rows, bit-identical attention. False = torch chain.
    # LEISTUNGSSCHALTER: --profile nextflash defaults it ON per group (registry
    # group_switch_defaults, pdflip/form.py); this global default stays (27B).
    FLLIPER_PDFLIP_QSA_ROWS_FUSED_EAGER = EnvBool(False)
    # formhp-hcclock-1028 (FORMHP-HCCLOCK): phase-end stamps A..E of the fused HC read kernel on every EVERY-th decode replay (one flag
    # load per CTA otherwise), one line per layer and read every LINE samples (median us per phase). False compiles the stamps out.
    FLLIPER_FORMHP_HC_CLOCK = EnvBool(True)
    # formhp-hccsplit-1028: phase C of the fused HC read (up + gate + mix, FORMHP-HCCLOCK C_us 15.5-16.1 us at bs6, 160 items on 680 CTAs,
    # each looping over the 4 branches) as one item per (16-column block, branch) with an ordered fold -- bit-identical, boot self-test vs the loop.
    FLLIPER_FORMHP_HC_READ_CSPLIT = EnvBool(True)
    # formhp-hcbgroup-1028: phase B of the fused HC read (down projection, FORMHP-HCCLOCK B_us 10.6-11.0 us at bs6) with 4 down blocks per item:
    # one XN tile per k step serves 64 outputs instead of 16 (XN was re-read by all 21 blocks of a split) -- boot self-test bitwise vs one block.
    FLLIPER_FORMHP_HC_READ_BGROUP = EnvBool(True)
    # formhp-hcdfast-1028: phases D + E of the FFN read (HCCLOCK D 12.8 / E 6.6 us at bs6): the shared gate's dot split over its K tiles with an
    # ordered fold (it was one serial item behind the router), the top-k with one packed-key max per pick -- boot self-test bitwise.
    FLLIPER_FORMHP_HC_READ_DFAST = EnvBool(True)
    # formhp-hcrowchunk-1029: the fused HC read's up dot (phase C) and router dot (phase D) in 16-row chunks over the live rows. The whole
    # [64, 512] SW tile / [64, 256] router MIX tile staged in shared memory made the kernel's peak 68 KB (attn) / 80 KB (FFN) at 64 rows =
    # ONE CTA per SM on sm_120 (100 KB per SM): grid_mult > 1 added no residency, phase C's 640 items ran in 3.8 waves on 170 CTAs
    # (formb178d HCCLOCK bs6 C 0.97 ms + 0.98 ms a round). Chunked: peak <= 48 KB -> two CTAs per SM; bit-identical (rows never mix in the
    # MMA), boot self-test bitwise vs the whole tile. False = the whole-tile dots.
    FLLIPER_FORMHP_HC_READ_ROWCHUNK = EnvBool(True)
    # formhp-hcprefetch-1101 (layers/hc_read_fused.py): every item of the fused HC read's phases B (down) / C (up) / D (router) prefetches
    # its weight lines into L2 BEFORE it spins on the previous phase (formb230a FORMHP-HCCLOCK: B and C ~8 us each against ~4 us of their
    # bytes; the weight loads came only after the wait). For every mixer dtype (BF16 / FP8). A cache hint: outputs bit-identical. 0 = off
    # formhp-hcprefetch-off-1101 (a slower feature is fixed or switched off when it cannot be fixed): OFF. Measured HCCLOCK
    # attention read, median of 384: no prefetch 19.2 us (230d), line prefetch first tile 27.3 us (230g), bulk prefetch 34.2 us (230j).
    # Physics: the read's 13.1 MB need 7.9 us at 1662 GB/s; of the ~11 us gap a prefetch can hide only the first loads' DRAM latency per
    # phase (~1 us, ~0.2 ms a round at best) while it costs issue slots / registers on the critical path and shares a bandwidth-bound
    # phase's DRAM -- the gap is the phases' grid-wide synchronisation, the lever lies there. 1 = on (for an A/B only).
    FLLIPER_FORMHP_HC_PREFETCH = EnvBool(False)
    # formhp-hcsync-1101 (layers/hc_read_fused.py): the fused HC read's phase synchronisation (formb230: attention read 19.2 us, of which
    # ~11 us are not bandwidth). (1) the waits poll with ld.acquire.gpu instead of an atomic RMW (340 CTAs spinning with atomic_add(p, 0) on
    # ONE address serialise in the L2 atomic unit and queue the producers' own increments behind them); (2) phase B waits per BRANCH on the
    # A items its K slice reads (not on all of A), phases D / gate wait per 256-column tile of ``mixed`` on the C blocks that wrote it (not
    # on all of C); (3) at <= 4 rows phase B takes 1 / 2 down blocks per item instead of 4 (84 items left 86 of 170 SMs idle at bs1).
    # No value changes: bit-identical to the base form, boot self-test bitwise vs the base.
    # formhp-hcsync-off-1101 (a slower feature is fixed or switched off when it cannot be fixed; on formb230o): OFF.
    # Measured HCCLOCK, all three levers on: attention read bs1 27.5 -> 32.5 us (A +0.9, B +1.6, C +2.4), bs2 29.5 -> 33.1; FFN read ~equal (B -2.4
    # but C +4); and attn_block.indexer_join 28.7 -> 57.3 us a layer (+0.34 ms a round: the QSA indexer on the side stream waits behind the
    # read's spinning CTAs, a cost the read's own HCCLOCK never shows). The code now times every lever combination at the boot (see
    # FLLIPER_FORMHP_HC_SYNC_FORCE) and drops the extra serial atomics -- but an ISOLATED timing cannot show a displaced side stream, so
    # the default is the base form until a live A/B of the join says otherwise. 1 = bit self-test + timed lever choice (an A/B only).
    FLLIPER_FORMHP_HC_SYNC = EnvBool(False)
    # formhp-hcsync-1101 (formb230o: all three levers on were SLOWER, attention read +4-5 us): the levers run only where the boot's timed verdict
    # (FORMHP-HC-READ-SYNC-TUNE: base form + every combination, CUDA stamps, L2 flushed, bit-identical and >= 2 % faster) chose them. 1 = every lever
    # on where no verdict exists -- an A/B only (default off: the base form)
    FLLIPER_FORMHP_HC_SYNC_FORCE = EnvBool(False)
    # formhp-hcphases-1101: the boot times the bit-identical scheduling alternatives of the fused HC read (phase-B down blocks per item, warps, split phase C,
    # row-chunked dots, L2 prefetch) per read kind and rows class on the card and keeps the fastest (FORMHP-HC-READ-PHASES-TUNE); the base form is the fallback.
    # 0 = the base form everywhere (the A/B arm). Each lever has its own switch (off = neither timed nor applied).
    FLLIPER_FORMHP_HC_PHASES_TUNE = EnvBool(True)
    FLLIPER_FORMHP_HC_PH_BG = EnvBool(True)
    FLLIPER_FORMHP_HC_PH_NW = EnvBool(True)
    FLLIPER_FORMHP_HC_PH_CS = EnvBool(True)
    FLLIPER_FORMHP_HC_PH_RC = EnvBool(True)
    FLLIPER_FORMHP_HC_PH_RM = EnvBool(True)   # formhp-p2b-1107: the chunk height of the row-chunked dots (16 / 32 / 64 rows), boot-timed like the others
    FLLIPER_FORMHP_HC_PH_PF = EnvBool(True)
    # formhp-hcphases-1101 v2: wall-second budget of the boot's phases timing (all shapes, both read kinds); the rest keeps the base form. 0 = none.
    FLLIPER_FORMHP_HC_PHASES_BUDGET_S = EnvFloat(150.0)
    # formhp-hcint8-1101 (compressed_tensors_wNa16.hc_to_rowmajor + hc_read_fused WI8): a hyper-connection mixer the checkpoint ships as
    # symmetric group int (int4 AutoRound: int8 g64) keeps its codes row-major in the packed storage + its group scales, and the fused HC
    # read decodes bf16(q * s) like the W8A16 GEMM -- int4 takes the same fused read as NVFP4 / AWQ / GGUF instead of the unfused chain
    # (formb230a: 69.6 vs 55.6 us a layer). 0 = the Marlin repack + unfused chain of before
    FLLIPER_FORMHP_HC_INT8_ROWMAJOR = EnvBool(True)
    # formhp-gdnout-1028: the GDN block's gated RMSNorm folded into its out_proj W8A16 GEMV (formb159 bs6: gnorm 4.1 + out_proj 18.4 us a
    # layer x 36) -- one kernel, the activation never round-trips; only where the lane is the GEMV with BLOCK_K == head dim; boot self-test bitwise.
    FLLIPER_FORMHP_GDN_OUT = EnvBool(True)
    # formhp-gdnin-1028: the GDN block's in_proj (qkvz) as one W8A16 kernel writing mixed_qkv / z where the split kernel put them, b / a
    # copied out of the ba projection (formb159 bs6: in_proj 37-45 + split 4-5 us a layer x 36); 17..64 rows W8A16 instead of the tuned
    # W8A8 backend (approved 28.10.); boot self-test bitwise vs the unfused W8A16 GEMV + split of the same tile.
    FLLIPER_FORMHP_GDN_IN = EnvBool(True)
    # formhp-gdnchoice-1028: fused GDN kernels only up to this many rows (formb170 A/B: +2.7 ms dense at bs6 = 48 rows with both on);
    # the calibration times fused vs the unfused pair per row count at boot and picks the faster within the cap (lines FORMHP-GDN-FUSE-CALIB)
    FLLIPER_FORMHP_GDN_FUSE_MAX_ROWS = EnvInt(8)
    FLLIPER_FORMHP_GDN_FUSE_CALIB = EnvBool(True)
    # formhp-gdnfuse-1029 (formb178d DENSECLOCK-FINE bs6, per GDN layer x 36: split 4.7 us, gnorm 4.1 us -- two elementwise graph nodes):
    # SPLIT_VIEWS: the target verify reads q/k/v, z, b, a as strided views of the in_proj output (as prefill does since #36267) -- the split
    # copy kernel is gone, the conv / core / gnorm read the same values in place. CORE_GNORM: the gated RMSNorm runs as the epilogue of the
    # ReplaySSM verify kernel (the last of a head's V-tile programs normalises the head's rows, the 1-pass kernel's ops and row-sum tree);
    # boot self-test bitwise vs the kernel + the 1-pass norm, any difference keeps the pair. Off = today's split / gnorm kernels.
    FLLIPER_FORMHP_GDN_SPLIT_VIEWS = EnvBool(True)
    FLLIPER_FORMHP_GDN_CORE_GNORM = EnvBool(True)
    # formhp-gdncoretune-1101 (layers/gdn_core_tune.py): the launch shape of the GDN verify core (V tile, warps per program, pipeline stages),
    # picked on the first eager call per geometry from candidates that reproduce the reference shape's outputs and every cache BIT FOR BIT and
    # are >= 3 % faster (formb230n DENSECLOCK-FINE: gdn_block.core 48.8 us x 36 layers for ~3.6 MB, 5 % of the bandwidth, inside ONE kernel that
    # still launches the reference's single-warp, V-tile-64 shape). 0 = the reference shape, no probe.
    FLLIPER_FORMHP_GDN_CORE_TUNE = EnvBool(True)
    # formhp-cxxfix2-1101 (formb230o: one refused bs2 key stopped the whole CXXLOOP tail stage, bs1 never tested): a refusal BEFORE anything was
    # recorded (no state to compare, probe failed, no shadow) leaves the other keys alone; every failure of a RECORDING (clean or invalid), a result
    # that differs and every refusal after a successful capture still stop the stage (formb230b / 230c: the next recording after a failed one took
    # the rank down). 0 = any failed self-test stops the stage, as before
    FLLIPER_FORMHP_CXXLOOP_KEY_ISOLATION = EnvBool(True)
    # formhp-cxxguard-1101: the CXXLOOP tail's recording logs which named tensors each segment reads (RECORD-READS) and the engine's first run of a key is
    # preceded by a token-id check (GUARD): ids in [0, vocab) for the draft tokens / draft block / Python bonus / committed out_tokens -- a finding aborts the
    # key before the run (230p: a device assert on index -1 killed the rank). 0 = off.
    FLLIPER_FORMHP_CXXLOOP_GUARD = EnvBool(True)
    # formhp-gatheroob-1107 (boot 230v6b, core gpucore.823: a device assert in at::gather, 8-byte elements, int64 index, killed rank 0 in an eager prefill
    # pass; a device assert names no caller): torch.gather / Tensor.gather / take_along_dim check their CUDA index against input.size(dim) on the host
    # BEFORE the launch (eager path only, never inside a capture) and raise GatherIndexError with the caller's stack. 0 = off.
    FLLIPER_FORMHP_GATHER_GUARD = EnvBool(True)
    # formhp-a2-rest-1108: the gatherguard reader parks on a pure Event.wait() and every wrapped gather call kicks one row sweep
    # (one Event set, coalesced). Old form: a fixed 0.25 s poll (~240 wakes/min even with no gather activity). 0 = the old cadence.
    FLLIPER_FORMHP_GATHER_GUARD_EVENTS = EnvBool(True)
    # formhp-recpool-1102: the C++ round engine's recordings capture into ONE dedicated pool per device instead of the capture pool shared with the nested graphs
    # (selector accept, GDN commit, chained draft): tensors a recording keeps across a nested replay (the cloned accept outputs, commit_tail's flat) sat on dead
    # intermediates of those graphs and were overwritten mid-program (NF 230t: every sampling key's self-test, bonus32[j] == commit[2j]). 0 = the shared pool.
    FLLIPER_FORMHP_CXXLOOP_OWN_POOL = EnvBool(True)
    # formhp-h5-1105 (speculative/formhp_round_loop.LenRing): CXXLOOP stage 1 RING -- the round's length wait
    # (FORMHP-DSTEP d_wait, FutureMap) ends on a mapped word the D2H stream writes right behind the length copy: a C++ wait predicts the
    # arrival from the arrival-to-arrival periods per batch size, naps up to MARGIN_US before it and spins over the window; every case it does
    # not cover (no prediction yet, a late round) ends on the old event. Bytes unchanged (the same pinned mirror, the same copy). Under
    # FLLIPER_FORMHP_CXXLOOP. 0 = the event wait as before.
    FLLIPER_FORMHP_CXXLOOP_RING = EnvBool(True)
    # formhp-h5-1105: the spin over the window with the GIL taken back BEFORE the word (us; the word then finds the thread running Python: no
    # GIL hand-back on the round's critical edge -- bs6 is GIL-bound). The other Python threads wait at most this long per round (clamped to
    # 2000 in C++; 3 misses in a row pause it for 64 waits). 0 = the GIL-free spin (FLLIPER_FORMHP_CXXLOOP_RING_SPIN_US, 400) instead.
    FLLIPER_FORMHP_CXXLOOP_RING_HOLD_US = EnvFloat(400.0)
    # formhp-statusseite-1109 (formhp_statuspage.py, layers/moe/formhp_csrc/formhp_statuspage.h): the round engine's LIVE STATUS PAGE -- one file in
    # FLLIPER_FORMHP_SHM_DIR (default /dev/shm), created and attached once at the engine's setup; the engine thread writes one record per round (round,
    # phase, bs, round times, accept per seat, a seqlock per record) with plain stores, no Python. The server TUI reads it from the host through
    # /proc/<container pid>/root/dev/shm (reader: formhp_statuspage_reader.py). 0 = no page.
    FLLIPER_FORMHP_STATUSPAGE = EnvBool(True)
    # formhp-vprepsync-1102: the staged-YaRN mRoPE offsets of a verify batch go to the card through a pinned staging tensor + a non-blocking copy instead of a pageable
    # ``torch.tensor(list, device=cuda)`` (which made the host wait for the previous round's GPU work: DSTEP v_prep 57 ms in 230t). 0 = the old pageable copy.
    FLLIPER_FORMHP_MROPE_H2D_ASYNC = EnvBool(True)
    # formhp-syncmropeext-1102: the mRoPE positions of an EXTEND batch (every prefill chunk) copied from a pinned staging tensor instead of the pageable ``torch.cat`` result
    # (a pageable copy waits for the stream even with non_blocking=True). 0 = the old call.
    FLLIPER_FORMHP_MROPE_EXTEND_H2D_ASYNC = EnvBool(True)
    # GIL inventory: the arena write's per-layer torch gather as one hicache pointer-kernel launch
    FLLIPER_FORMHP_ARENA_GATHER_BUNDLE = EnvBool(True)
    # the complaint no. 1: one FORMHP-REPREFILL line per request at the prefill end (tokens computed again that were computed before + cause); log only
    FLLIPER_FORMHP_REPREFILL = EnvBool(True)
    # formhp-segcensus-1102: FORMHP-SEGCENSUS -- at a prefill chunk window end of rank 0, a reserved step >= STEP_MIB at a flat allocated (<= FLAT_MIB) prints the NEW allocator segments by stream (read only,
    # one lightweight snapshot, at most one line per MIN_S seconds); 0 = off
    FLLIPER_FORMHP_SEGCENSUS = EnvBool(True)
    # formhp-privpool-1102: a tms mapping beside the near-OOM line that torch's empty_cache could not relieve drops the KEPT PASS POOL (FORMHP-PFPOOL private pool) and hands it back; 0 = off
    FLLIPER_FORMHP_DRVROOM_RELEASE_PF = EnvBool(True)
    FLLIPER_FORMHP_ROOM_ALIAS = EnvBool(True)
    FLLIPER_FORMHP_SEGCENSUS_MIN_S = EnvFloat(10.0)
    FLLIPER_FORMHP_SEGCENSUS_STEP_MIB = EnvFloat(40.0)
    FLLIPER_FORMHP_SEGCENSUS_FLAT_MIB = EnvFloat(30.0)
    # FORMHP-PENALTY (speculative/formhp_penalties.py): repetition / frequency / presence penalty, min_new_tokens and logit_bias of a speculative round are counted on the card -- every row of the verify window
    # with the drafts in front of it, the accept with every token it takes (SGLang PRs 52035 / 52054, Apache-2.0) -- and such a round is recorded like every other. 0 = as before: the MTP's rounds count one
    # token a round on the host, one penalty for the whole window; the DFlash2's none behind the first token.
    # FLLIPER_FORMHP_PENALTY_DRAFT: the MTP's drafter picks from rows with the same rule (0 = it proposes the target's best token of before the penalties: the answer is the same, fewer drafts are taken).
    FLLIPER_FORMHP_PENALTY = EnvBool(True)
    FLLIPER_FORMHP_PENALTY_DRAFT = EnvBool(True)
    # formhp-adaptk-1028: FORMHP-ADAPTIVE-K -- the DFlash draft stays 8 rows,
    # each seat VERIFIES only w <= 8 of them, w by Basalt's controller (argmax expected tokens / window ms, the window ms fitted online
    # against the distinct-expert share of the verified rows); unverified rows are masked out of the Form B MoE (no expert, no cold lookup,
    # no peer row). Boot self-test (accept with w vs block of w, mask all-ones == no mask); any failure -> full width. One line per 256 windows.
    FLLIPER_FORMHP_ADAPTIVE_K = EnvBool(True)
    FLLIPER_FORMHP_HC_CLOCK_EVERY = EnvInt(64)
    FLLIPER_FORMHP_HC_CLOCK_LINE = EnvInt(8)
    # formhp-xqafp8-1028: the QSA sparse decode / verify on an xqa arch (sm120) packs the selected rows of an FP8 pool as fp8 bytes
    # and xqa reads the e4m3 cache itself (kv_scale 1.0, e4m3 -> bf16 exact) instead of a bf16 copy: per verify row and layer ~3 MB
    # moved instead of ~9 MB (formb154 bs6: 48 rows, 279 us a full-attention layer, linear in the rows). A one-time self-test per
    # (q heads, kv heads, head dim, top-k) compares it with the bf16 pack on synthetic rows; a difference keeps the bf16 pack.
    # False = always the bf16 pack.
    FLLIPER_QSA_XQA_FP8_PACK = EnvBool(True)
    # P2a (plan-5k-alle-bs-1107; layers/attention/qsa/verify_direct.py has the reasoning): on the int8_g64 cell the QSA verify (xqa arch, sm120) reads the
    # packed int8 rows straight from the pool in ONE split-KV Triton launch (+ a tiny LSE merge) instead of dequantising them into a bf16 pack scratch that xqa
    # reads again (87 us -> 375 us per attention layer from bs1 to bs6). False = the pack + xqa path as before (bisect lever). _SPLIT: auto | <int> splits per
    # row; _CFG: auto | block_n,warps,stages.
    FLLIPER_QSA_VERIFY_INT8_DIRECT = EnvBool(True)
    FLLIPER_QSA_VERIFY_DIRECT_SPLIT = EnvStr("auto")
    FLLIPER_QSA_VERIFY_DIRECT_CFG = EnvStr("auto")
    # v100-1224 (FORMHP-QSA-UNION-READ, layers/attention/qsa/union_reader.py): a decode round's rows attend over the union of the cells eight neighbouring ones picked, each cell loaded once (after
    # Basalt v0.10.0, MIT, and NInfer, Apache-2.0): eight sessions 162 -> 49 us an attention layer on the 5090, one 24.6 -> 26.6 (card probe). The boot holds it against FP64 and times
    # both ways for every row count. 1 = the union everywhere once it passed (it is exact, today's kernel rounds the keys to BF16) | auto = the faster one | 0 = every row's cells for that row alone.
    FLLIPER_QSA_VERIFY_UNION = EnvStr("1")
    # formhp-attnsel-1029: which
    # kernel computes the QSA full attention per phase; see layers/attention/qsa/phase_kernels.py for the values. Defaults =
    # the line's routing before the switch (prefix-free prefill Triton prefill kernel on the chunk's bf16 K/V, prefix prefill
    # rows kernel, verify xqa on sm120, plain decode rows).
    FLLIPER_QSA_PREFILL_KERNEL = EnvStr("auto")
    FLLIPER_QSA_DECODE_KERNEL = EnvStr("auto")
    FLLIPER_QSA_INDEXER_PREFILL_KERNEL = EnvStr("auto")
    FLLIPER_QSA_TOPK_SORTED = EnvBool(False)
    FLLIPER_QSA_XQA_NB_SUB_SEQ = EnvInt(0)
    # Sammelschalter: off | decode (the decode kernel also in prefill) | prefill (the prefill kernel also in decode)
    FLLIPER_ATTN_SAME_KERNEL = EnvStr("off")
    # --- D2a QSA indexer (forward-paketplan-v8-1104 §4; layers/attention/qsa/indexer_effect.py has the reasoning) -------------
    # formhp-mqafill-1104 (H4): the decode selection's fp32 logits skip the -inf pre-fill (every reader is bounded by the row's
    # length; bit-identical top-k). False = the fill as before.
    FLLIPER_QSA_INDEXER_NOFILL = EnvBool(True)
    # formhp-idxsync-1104: project_qk / apply_rope skip the positions.max().item() sync per QSA layer when the shared RoPE cache is
    # a lazy reserve (filled per batch by ModelRunner._ensure_rope_cache_for_batch). False = the read as before.
    FLLIPER_QSA_INDEXER_ROPE_NOSYNC = EnvBool(True)
    # formhp-idxsplit-1104 (H2): decode MQA grid rows x split CTAs striding over the LIVE key groups. auto = ~4 waves of the card's
    # SMs; <int> pins the split; 0 / off = the old rows x ceil(max_pages / sub_pages) grid.
    FLLIPER_QSA_INDEXER_SPLIT = EnvStr("auto")
    # formhp-qsa-prefilltile-1201 (454, layers/attention/qsa/prefill_tiling.py): the PREFILL MQA grid is row groups x split thread
    # blocks over the key range (bit-identical logits). auto = CTAS_PER_SM (4) times the card's own SM count; <int> pins the split;
    # 0 / off = the row-only grid of before (one thread block per 16 rows walks every key: at 1M tokens 8 thread blocks a launch).
    # FLLIPER_FORMHP_PF2B_QSA_SPLIT is the same switch under a name the PF2b switch file carries to every rank without a boot.
    FLLIPER_QSA_PREFILL_SPLIT = EnvStr("auto")
    FLLIPER_FORMHP_PF2B_QSA_SPLIT = EnvStr("")
    # (454) the fp32 logits workspace of one prefill launch of the indexer, MiB. auto = one 256th of the card's memory, a power of
    # two (64 MiB on a 16-32 GiB card; was a fixed 128 MiB); <MiB> pins it. The pool price of a prefill pass reads the same value.
    FLLIPER_QSA_PREFILL_LOGITS_MIB = EnvStr("auto")
    # formhp-idxgroup-1105 (H3): the verify rows of one request share a CTA row of the decode MQA (K read once per request); needs
    # the split grid. False = one CTA row per verify row (the H2 split kernel).
    FLLIPER_QSA_INDEXER_GROUPED = EnvBool(True)

    # Torch Compile
    FLLIPER_ENABLE_TORCH_COMPILE = EnvBool(False)

    # EPLB
    FLLIPER_EXPERT_LOCATION_UPDATER_LOG_INPUT = EnvBool(False)
    FLLIPER_EXPERT_LOCATION_UPDATER_CANARY = EnvBool(False)
    FLLIPER_EXPERT_LOCATION_UPDATER_LOG_METRICS = EnvBool(False)
    FLLIPER_LOG_EXPERT_LOCATION_METADATA = EnvBool(False)
    FLLIPER_EXPERT_DISTRIBUTION_RECORDER_DIR = EnvStr("/tmp")
    FLLIPER_EPLB_HEATMAP_COLLECTION_INTERVAL = EnvInt(0)
    FLLIPER_ENABLE_EPLB_BALANCEDNESS_METRIC = EnvBool(False)
    # Chunk size for the rebalance expert-weight P2P exchange; set
    # >= num_physical_experts to submit a single batch_isend_irecv.
    FLLIPER_EPLB_P2P_BATCH_CHUNK_SIZE = EnvIntWithAlias(
        32, deprecated_name="FLLIPER_EPLB_ROCM_P2P_BATCH_CHUNK_SIZE"
    )

    # TBO
    FLLIPER_TBO_DEBUG = EnvBool(False)

    # DeepGemm
    FLLIPER_ENABLE_JIT_DEEPGEMM = EnvBool(True)
    FLLIPER_JIT_DEEPGEMM_PRECOMPILE = EnvBool(True)
    FLLIPER_JIT_DEEPGEMM_FAST_WARMUP = EnvBool(False)
    FLLIPER_JIT_DEEPGEMM_COMPILE_WORKERS = EnvInt(4)
    FLLIPER_IN_DEEPGEMM_PRECOMPILE_STAGE = EnvBool(False)
    FLLIPER_DG_CACHE_DIR = EnvStr(os.path.expanduser("~/.cache/deep_gemm"))
    FLLIPER_DG_USE_NVRTC = EnvBool(False)
    FLLIPER_USE_DEEPGEMM_BMM = EnvBool(False)
    FLLIPER_DEEPGEMM_SANITY_CHECK = EnvBool(False)
    FLLIPER_DEEPGEMM_PDL = EnvBool(True)
    FLLIPER_PP_PARALLEL_DEEPGEMM_WARMUP = EnvBool(False)

    # DeepSeek MHA Optimization
    # Deprecated: a flat token count does not scale with per-rank head
    # count/head dim under (uneven) TP. Use --attn-scratch-budget-mib
    # (ServerArgs), which is a MiB scratch budget converted to a per-rank
    # token threshold at attention-layer init
    # (attention_forward_methods/forward_mha.py). Still honored verbatim,
    # with a deprecation warning, when explicitly set; mutually exclusive
    # with --attn-scratch-budget-mib.
    FLLIPER_CHUNKED_PREFIX_CACHE_THRESHOLD = EnvInt(8192)
    FLLIPER_MAX_KV_CHUNK_CAPACITY = EnvInt(128 * 1024)

    # DeepEP
    FLLIPER_DEEPEP_BF16_DISPATCH = EnvBool(False)  # This argument is deprecated
    FLLIPER_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK = EnvInt(128)
    FLLIPER_DEEPEP_LL_COMBINE_SEND_NUM_SMS = EnvInt(32)
    FLLIPER_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO = EnvBool(False)
    # Force dynamic DeepEP Waterfill with runtime EP all-reduce instead of the
    # default static local-batch path.
    FLLIPER_DISABLE_STATIC_WATERFILL = EnvBool(False)

    # NIXL-EP
    FLLIPER_NIXL_EP_BF16_DISPATCH = EnvBool(False)
    FLLIPER_NIXL_EP_NUM_MAX_DISPATCH_TOKENS_PER_RANK = EnvInt(128)

    # DSA Backend (canonical names; fall back to FLLIPER_NSA_* with deprecation warning)
    FLLIPER_DSA_FUSE_TOPK = EnvBoolWithAlias(
        True, deprecated_name="FLLIPER_NSA_FUSE_TOPK"
    )
    FLLIPER_DSA_TOPK_FLASHINFER_DETERMINISTIC = EnvBool(False)
    FLLIPER_DSA_TOPK_FLASHINFER_TIE_BREAK = EnvStr(None)
    FLLIPER_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD = EnvIntWithAlias(
        2048, deprecated_name="FLLIPER_NSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD"
    )
    FLLIPER_DSA_HIP_DISABLE_PRESHUFFLE = EnvBoolWithAlias(
        False, deprecated_name="FLLIPER_NSA_HIP_DISABLE_PRESHUFFLE"
    )
    FLLIPER_DSA_MQA_LOGITS_FREE_MEM_FRACTION = EnvFloat(0.2)
    FLLIPER_ENABLE_PCG_DSV2_DUAL_STREAM = EnvBool(False)
    FLLIPER_DSA_TOPK_BROADCAST = EnvBool(False)
    FLLIPER_DISABLE_DSA_INDEXER_FUSION = EnvBool(False)

    # sgl-kernel
    FLLIPER_SKIP_SGL_KERNEL_VERSION_CHECK = EnvBool(False)

    # Flash Attention
    FLLIPER_USE_SGL_FA3_KERNEL = EnvBool(True)

    # Kernels
    # Force every flliper.kernels BaseFusedOp onto one backend (a KernelBackend
    # value, e.g. "torch" / "torch_compile" / "triton" / "cuda_aot"); unset =
    # auto-select by priority. "torch" flips all fused ops to their pure-torch
    # reference implementations for numerical-bug bisection.
    FLLIPER_FORCE_FUSED_OP_BACKEND = EnvStr(None)
    USE_TRITON_W8A8_FP8_KERNEL = EnvBool(False)
    FLLIPER_RETURN_ORIGINAL_LOGPROB = EnvBool(False)
    FLLIPER_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN = EnvBool(False)
    FLLIPER_MOE_PADDING = EnvBool(False)
    FLLIPER_CUTLASS_MOE = EnvBool(False)
    HF_HUB_DISABLE_XET = EnvBool(False)
    DISABLE_OPENAPI_DOC = EnvBool(False)
    FLLIPER_ENABLE_TORCH_INFERENCE_MODE = EnvBool(False)
    FLLIPER_IS_FIRST_RANK_ON_NODE = EnvBool(True)
    FLLIPER_SYNC_TOKEN_IDS_ACROSS_TP = EnvBool(False)
    FLLIPER_ENABLE_COLOCATED_BATCH_GEN = EnvBool(False)

    # Deterministic inference
    FLLIPER_ENABLE_DETERMINISTIC_INFERENCE = EnvBool(False)
    # Use 1-stage all-reduce kernel on AMD (deterministic, fixed accumulation order)
    # If not set: auto (enabled when --enable-deterministic-inference is on)
    # Set to 1: force enable (even without --enable-deterministic-inference)
    # Set to 0: force disable (use default Aiter AR even with --enable-deterministic-inference)
    FLLIPER_USE_1STAGE_ALLREDUCE = EnvBool(False)
    FLLIPER_OPT_USE_CUSTOM_ALL_REDUCE_V2 = EnvBool(True)
    FLLIPER_FLASHINFER_PREFILL_SPLIT_TILE_SIZE = EnvInt(4096)
    FLLIPER_FLASHINFER_DECODE_SPLIT_TILE_SIZE = EnvInt(2048)
    FLLIPER_TRITON_PREFILL_TRUNCATION_ALIGN_SIZE = EnvInt(4096)
    FLLIPER_TRITON_DECODE_SPLIT_TILE_SIZE = EnvInt(256)

    # RoPE cache configuration
    FLLIPER_SPEC_EXPANSION_SAFETY_FACTOR = EnvInt(2)
    FLLIPER_ROPE_CACHE_FP32 = EnvBool(False)
    FLLIPER_ROPE_CACHE_SAFETY_MARGIN = EnvInt(256)
    FLLIPER_ROPE_CACHE_ALIGN = EnvInt(128)
    # T1: reserve the context ceiling's cos/sin rows instead of
    # materializing them. Default OFF -- the eager cache is the shipped
    # behaviour and this changes when memory is spent, which the KV sizer
    # reads. See layers/rotary_embedding/lazy_cos_sin_cache.py.
    FLLIPER_ROPE_LAZY_CACHE = EnvBool(False)
    FLLIPER_ROPE_LAZY_CHUNK_ROWS = EnvInt(65536)
    FLLIPER_ROPE_LAZY_MIN_ROWS = EnvInt(262144)
    # Costs a device sync per batch. For proving the fill actually precedes
    # every position that is read, never for serving.
    FLLIPER_ROPE_LAZY_VERIFY = EnvBool(False)

    # Overlap Spec V2
    FLLIPER_ENABLE_OVERLAP_PLAN_STREAM = EnvBool(False)

    # Spec Config
    FLLIPER_SPEC_ENABLE_STRICT_FILTER_CHECK = EnvBool(True)
    # DFLASH-PRODUCE-ON-P (27B;
    # UNIFY S6: the p_draft axis cold = 0 / compute = 1): 0 = group P
    # still BUILDS its DFlash draft-KV producer on the last PP stage (the draft
    # bytes stay cold-resident: same VRAM, same planner cut, same exchange
    # census and flip) but COMPUTES nothing with it -- no aux hidden capture on
    # any PP stage, no DFlashDraftKvProducer.produce(), no
    # publish_draft_rows_direct. Group D is unchanged and finds no draft pages
    # (its existing cold path). The pdflip launcher always sets it on group P
    # under --spec-form DFLASH (--dflash-produce-on-p, default off -> 0).
    # Unset = 1 = the producer form as before (non-launcher boots).
    FLLIPER_PDFLIP_DFLASH_PRODUCE = EnvBool(True)
    # fnFL2 H1b: a NEXTN/MTP draft that shares the target's embed_tokens /
    # lm_head MODULES builds no vocab table of its own (placeholders, replaced
    # by init_lm_head). 0 restores the old form: both tables built in the
    # weights_draft tag, then replaced (Next Flash: 2 x 1212.5 MiB dead reserve).
    # UNIFY S3: default = the profile field ``draft.share_embed`` (nextflash
    # on, qwen27b off -- the 27B line never had H1b); no form = on.
    FLLIPER_PDFLIP_DRAFT_SHARE_EMBED = EnvBool(_profile_default("FLLIPER_PDFLIP_DRAFT_SHARE_EMBED", True))
    # HICACHE-DRAFT-TIER.
    # off = the draft gets NO HiCache space on
    # this rank: no draft host pool is registered (has_draft stays False), so
    # there is no draft arena, no draft write-back, no draft lookup/read at a
    # prefix restore or at admission; D builds its draft context cold
    # zeros + one bootstrap round). The pdflip launcher resolves its default
    # `auto` (off when group P carries no draft producer, launcher
    # p_group_has_draft_producer) and writes `off` into BOTH groups; on a rank
    # anything but `off` (unset, auto, on) is the draft tier as before.
    FLLIPER_PDFLIP_HICACHE_DRAFT_TIER = EnvStr("auto")
    # 27B DPWAIT (release table row 28, 26.09.): the front's min-dwell (K7) prices a
    # round trip with the last same-direction flip's flip_ms, and flip_ms INCLUDES the
    # drain wait for running decodes (drain_quiesce_ms). Measured dkr27bnvfp4bar1agent
    # 09252328: a D->P flip that drained 29.7 s recorded flip_ms=31115, and the next
    # D->P was held 39.2 s by min-dwell (need 31115 ms, awake 8758 ms) while a batch
    # waiter queued. On: the price is flip_ms - drain_quiesce_ms (the flip itself).
    # DEFAULT ON since 03.10. (110: NF in 197 boots, 27B w109290020 129x
    # ':drain-<n>ms-excluded'); =0 restores the flip_ms-with-drain price.
    FLLIPER_PDFLIP_MIN_DWELL_EXCLUDE_DRAIN = EnvBool(True)
    # H91d D-PARK DRAFT KV:
    # the one exception to the tier being off. A PARKED group-D
    # request (flip park before D's sleep, pressure park of the youngest)
    # keeps its MTP draft rows -- the non-zero rows of its committed context,
    # copied off the draft pool before the retraction into one pageable host
    # buffer per request (L2, in-process, it survives the sleep) and written
    # back at its new slots on the resume (pdflip/d_park_draft.py). Effective
    # only on group D with FLLIPER_PDFLIP_D_PARK active and the draft tier off;
    # nothing is pinned, nothing un-parked is touched. False = H91b byte for
    # byte (the resumed request drafts over whatever its new slots held).
    # UNIFY: default per profile (ModelProfile.standard_form):
    # nextflash on, qwen27b off; on without a form (the NF code default).
    FLLIPER_PDFLIP_ENABLE_D_PARK_DRAFT_KV = EnvBool(
        _profile_default("FLLIPER_PDFLIP_ENABLE_D_PARK_DRAFT_KV", True))
    # NF H91 STANDARD FORM on the front (pdflip/front.py): the phase policy's
    # defaults (P phase cap 6, P pool 262144, D wait bound 60 s, leg-1 stall
    # 180 s; an explicit front flag wins), rule 2 (D is done only when nothing
    # is handed over or ready for it) and handoff_n/parked_n on D's wake (D's
    # seats per phase). Default per profile (ModelProfile.standard_form):
    # nextflash on, qwen27b off (the 27B front byte-identical); on without a
    # form (the NF code default).
    FLLIPER_PDFLIP_STANDARD_FORM = EnvBool(_profile_default("FLLIPER_PDFLIP_STANDARD_FORM", True))
    # NF H91b D park (pdflip/d_seats.d_park_active; group D only): default per
    # profile (ModelProfile.standard_form: nextflash on, qwen27b off); on
    # without a form. d_seats reads the raw value with the same default (it
    # also judges hand-built env mappings); an explicit value always wins.
    FLLIPER_PDFLIP_D_PARK = EnvBool(_profile_default("FLLIPER_PDFLIP_D_PARK", True))
    # 27B PARK: D->P waits for nothing -- a
    # queued request whose pending tokens exceed X while D decodes parks D's
    # running decodes at once (the H91b FLIP park only: no pressure park, no
    # seats, no MTP draft carry) and the front flips to P (pdflip/front.py,
    # pdflip/d_seats.d_flip_park_active). Default per profile
    # (ModelProfile.d_park_immediate: ON on qwen27b and nextflash since
    # 28.09.); off without a form. d_seats/front read it through
    # pdflip.form.d_park_immediate_state (same default); explicit value wins.
    FLLIPER_PDFLIP_D_PARK_IMMEDIATE = EnvBool(_profile_default("FLLIPER_PDFLIP_D_PARK_IMMEDIATE", False))
    # F3 (29.09., FLIPZEIT-VERLAUF-0929.md): after D's wake the hand-offs of the
    # wake decode FIRST -- a flip-parked resume whose tail extend exceeds
    # FLLIPER_PDFLIP_D_DECODE_FIRST_TAIL tokens (~2 s expert pass on NF-D) waits
    # in the D park gate (pdflip/d_seats.admission_gate) until the wake's
    # members had their first decode round, at most
    # FLLIPER_PDFLIP_D_DECODE_FIRST_ROUNDS decode rounds. Off = the gate byte for
    # byte (parked first, newcomers wait).
    FLLIPER_PDFLIP_ENABLE_D_DECODE_FIRST = EnvBool(False)
    FLLIPER_PDFLIP_D_DECODE_FIRST_TAIL = EnvInt(8)
    FLLIPER_PDFLIP_D_DECODE_FIRST_ROUNDS = EnvInt(32)
    # F4 (4c, 29.09.): D's flip park (pdflip/d_park_runtime.park_running)
    # writes the END state of every running request -- KV rows up to the last
    # consumed token, the open QSA group's ring, the GDN/PLE slot -- as an
    # END-only tail part (P's hand-off format, pdflip/tail_handoff
    # publish_park_end); the resume is then E2's skip (no tail extend, ~2 s
    # expert pass on NF-D). Needs FLLIPER_PDFLIP_TAIL_SKIP_EXTEND; refused by
    # name under uneven DCP / the token cut. Off = the park byte for byte.
    # LEISTUNGSSCHALTER: --profile nextflash defaults it ON per group (registry
    # group_switch_defaults, pdflip/form.py); this global default stays (27B).
    FLLIPER_PDFLIP_ENABLE_D_PARK_END = EnvBool(False)
    # PARK-COLLECT-WINDOW (29.09., NF z30w-park 08:31-08:46: 21 immediate parks
    # in 15 min, 37 parked streams, park->resume median 8.4 s / p90 17.8 s --
    # the stream stuttered). The decision 29.09., for qwen27b
    # AND nextflash: D keeps decoding; once the queued P work passes
    # THRESHOLD_TOKENS (0 = X) it collects -- SKI RENTAL: until the queued
    # requests' summed wait reaches what the park costs, one measured flip
    # round trip per running stream (K7's D->P + P->D + wake -> first decoded
    # chunk: this boot's, else the newest record of this model x form, else 0
    # = the immediate park). D running nothing or a hard cap
    # (p_phase_max_requests, P's pool, d_wait_bound_s) fires at once. Off =
    # the immediate park byte for byte.
    # WINDOW_S: a fixed timer x instead of the measured price (override only).
    # SWITCH-DEFAULTS 1004: --profile nextflash states it ON (pdflip/form.py
    # STATED_SWITCHES); without a form / for qwen27b the default stays off.
    FLLIPER_PDFLIP_ENABLE_PARK_COLLECT_WINDOW = EnvBool(_profile_default("FLLIPER_PDFLIP_ENABLE_PARK_COLLECT_WINDOW", False))
    # PARK-SEAT-FREE (27B flip layout, 02.10.; N3o ...10020544: the collect
    # window held P-bound arrivals 20-46 s while D ran 1-4 of its 6 seats --
    # DP-WAIT hold_by=d-work, p90 60 s; NF prefills after ~2 s). The NF
    # ARRIVAL-SEAT rule's case (a), ported minimal: with
    # the collect window on, a P-bound queue head while a D seat is FREE
    # (running + hand-offs + ready_for_d < --d-bs) parks at once -- no collect
    # window -- behind the immediate park's own dwell and NF's MIN-DWELL (a
    # decode D resumed this phase first decodes one measured round trip). No
    # seat free: the collect window decides as before. Not ported: NF's KV
    # ladder test, the youngest/KV displacement, the AGE plan. Off = the
    # collect window byte for byte.
    FLLIPER_PDFLIP_ENABLE_PARK_SEAT_FREE = EnvBool(False)
    FLLIPER_PDFLIP_PARK_COLLECT_WINDOW_S = EnvFloat(None)
    FLLIPER_PDFLIP_PARK_COLLECT_THRESHOLD_TOKENS = EnvInt(0)
    # PARK-WINDOW-GATE (27B decision 29.09., F22 audit: the park RPC
    # waits for D's running pass -- NF z30w median 0.40 s / p90 2.32 s, 27B
    # z30j 0.66 / 1.15 s, max 3.31 s): while the collect window HOLDs, the
    # front sends D its deadline and D's X-COST-LINE; D admits no extend whose
    # forward would end after it (pdflip/park_window_gate). The window stays the
    # one decision site. Front-side switch, model-neutral; off = nothing sent,
    # D's admission byte for byte. Off until the first boot series, then on.
    FLLIPER_PDFLIP_ENABLE_PARK_WINDOW_GATE = EnvBool(False)
    # ARRIVAL-SEAT (pdflip/arrival_seat_rule.py): while D
    # decodes, an arrival that finds a free D seat and fits D's free KV is
    # prefilled at once -- on D (uncached <= X) or by an immediate flip to P
    # (no collect window); without a seat nothing flips and it waits for the
    # next seat in arrival order; the wait bound parks the youngest decode.
    # With it on, PARK-COLLECT-WINDOW and PARK-WINDOW-GATE are inert. Front-
    # side, model-neutral. DEFAULT ON on this (NF) line since 03.10. (110: NF
    # metal since 29.09., DP-WAIT p90 3-6.5 s against 27B 16-60 s); the
    # 27B line never ran it and keeps it off. =0 is the pre-rule front.
    FLLIPER_PDFLIP_ENABLE_ARRIVAL_SEAT_RULE = EnvBool(True)
    # ARRIVAL-SEAT: the decode part of an arrival's KV need when the client
    # set no max_tokens (prompt + this = the need checked against D's free KV).
    FLLIPER_PDFLIP_ARRIVAL_DECODE_RESERVE_TOKENS = EnvInt(2048)
    # ARRIVAL-SEAT AGE PLAN (the seat policy):
    # age has the right of way; a younger request that fits beside older
    # running ones is backfilled (no time limit); the oldest waiter displaces
    # younger running decodes ONLY when it does not fit otherwise -- the
    # fewest youngest that make it fit (seat and KV), and only when they do.
    # ONE displacement logic, on D (d_park_runtime.displace_for_age, SEAT-AGE
    # seat/KV trigger + victims_needed on D's real KV); the front only orders
    # by age across the P and D waiters, admits a head D can make fit, and
    # backfills past heads their elders block -- no front park, no wait-bound
    # blanket park, no clock on the backfill. Needs
    # FLLIPER_PDFLIP_ENABLE_ARRIVAL_SEAT_RULE; 0 = the ARRIVAL-SEAT front.
    FLLIPER_PDFLIP_ENABLE_ARRIVAL_SEAT_AGE_PLAN = EnvBool(True)
    # formhp-qmadmit-1111 (pdflip/d_park_runtime.py _formb_arrival_on): the Form B arrival age (kv_arrival_seq) of the SEAT-AGE displacement comparison -- the gate "also for
    # Form B". Default ON (rule 14.10.); 0 = the flip forms' front rid counter alone. Read through os.environ.
    FLLIPER_FORMHP_SEAT_AGE_ARRIVAL = EnvBool(True)
    # S46 F5 (NF 18.10.): an AGE PLAN to_d grant whose plan names younger victims goes to D although every front
    # seat is held -- the seat is taken ON CREDIT (no semaphore permit; the next normal seat released passes its
    # permit to it), so D's SEAT-AGE seat trigger sees the older request in its waiting queue and displaces the
    # youngest. Off = the head waits at the front's seat semaphore until a seat frees by itself (rc12: 124 grants,
    # p50 5.3 s, max 72 s there; D's seat trigger never saw them).
    FLLIPER_PDFLIP_AGE_SEAT_ON_CREDIT = EnvBool(True)
    # S60 F3 (NF rc15 19.10., PRIO=ALTER 14.10. / RULES R2, R5): ONE age order between a kurz request waiting for a D
    # seat (ARRIVAL-SEAT) and the hand-offs in the D line (``_ready_for_d``). A short arrival waits at the batch gate
    # only for an OLDER D-line entry (before: for every one, up to --drain-deadline-s, outside every age order --
    # pdflip-108-779 116 s, pdflip-108-776 120 s then routed to P); the D line does not seat a younger head while an
    # older ARRIVAL-SEAT waiter that is not blocked waits; a waiter's seat count holds only the OLDER D-line
    # entries. Needs FLLIPER_PDFLIP_ENABLE_ARRIVAL_SEAT_RULE. 0 = the batch gate and the D line as before.
    FLLIPER_PDFLIP_SHORT_GATE_BY_AGE = EnvBool(True)
    # S60 F6 (NF rc15 19.10.): a request D parks (PARK-RUNNING ``unknown_to_front``) that the front holds no D leg
    # for is an orphan -- its client is gone, the abort missed it on D (rc15 pdflip-80-579: client gone,
    # D decoded it, ~13.8k tokens, ~133k KV tokens and a D running slot for nobody). The front aborts
    # it on D at the park (R11: the front decides). 0 = it is only named in the PARK-RUNNING line, as before.
    FLLIPER_PDFLIP_D_ORPHAN_ABORT = EnvBool(True)
    # #1580 ABORT-EXACT-RID (pdflip/abort_match.py): an abort of a front rid ``pdflip-<e>-<n>`` hits that rid or a non-digit continuation (n>1 child ``{rid}_{i}``), not ``pdflip-<e>-<n>x``.
    # =0 = the upstream prefix rule. Boot constant, read once per process by abort_match.exact_armed (rank-uniform, R11)
    FLLIPER_PDFLIP_ABORT_EXACT_RID = EnvBool(True)
    # S46 F2-F4 (NF 18.10., SA / PRIO=ALTER 14.10.): the seat ORDER of requests that rode a flip to P. F2: the D
    # line re-picks by age when an older hand-off joined it during the seat wait; F3: a BATCH fall-through is queued
    # at its age position (not behind younger ones); F4: while P is awake a younger hand-off does not take a seat
    # before an older request still on P (D is asleep, nothing is lost). 0 = the line as before.
    FLLIPER_PDFLIP_SEAT_ORDER_AFTER_FLIP = EnvBool(True)
    # ARRIVAL-SEAT MIN-DWELL (NF-, y5c: pdflip-0-2 parked 6x by
    # flip_now, park 4 came 1.1 s after its resume): a flip_now to P waits
    # until the decodes this D phase RESUMED have decoded since their resume
    # at least one measured flip round trip -- the price X-COST-LINE / K_FLIP
    # use (live warm legs > record of this checkpoint x form; unmeasured =
    # no hold, named). The arrival waits in arrival order meanwhile (its seat
    # stays its own under the AGE PLAN), is never rerouted. Name ordered
    #  (no ENABLE verb). DEFAULT OFF since 02.10. (an
    # arriving request is prefilled at once, no grace for running decodes; NF:
    # DP-WAIT hold_s=1.6-1.9 hold_by=d-work+min-dwell). 1 = the hold again.
    FLLIPER_PDFLIP_ARRIVAL_MIN_DWELL = EnvBool(False)
    # ARRIVAL-SEAT KV reading budget (NF D->P flip, 01.10. bfpgwv): how long
    # the controller tick waits for a FRESH /server_info from D before it
    # decides on the last reading it has. D answers /server_info only at its
    # scheduler pass boundary, and so does the park RPC that follows a
    # flip_now -- a blocking read put the park one whole D pass later (6 of
    # the 6 bfpgwv D->P flips over 4 s: `kv=unread` after the 2.0 s timeout,
    # park RPC 1.0-5.1 s). The refresh keeps running in the background and
    # lands for the next tick; no reading at all (boot, after a KV park)
    # still waits for D as before. Seconds; 0 = never wait for a refresh.
    FLLIPER_PDFLIP_ARRIVAL_KV_READ_BUDGET_S = EnvFloat(0.05)
    # X-COST-LINE (29.09., third part of the ski-rental decision; NF z30w
    # 09290827 and 27B 09290020 both ran with `X NO-SOLVE: no r_d` because the
    # solo r_D probe never fired under load). X is re-solved from D's measured
    # cost line a + b*n + c*n*prefix over D's own prefill forwards (the
    # `Prefill rank batch` gpu-ms, published as a ring -- valid while D
    # decodes, mixed chunk is off), priced by the ski instrument's warm round
    # trip and amortised over the mean requests per P phase; P's side is its
    # own cost line from the same ring on PP0 (the bottleneck stage), read
    # after each P drain -- the drain r_P only while P has neither a fit nor a
    # record (it counts P's waits: 27B 09290020 drain 1437 tok/s, PP0 9180):
    #     X* = (price/k + a_P - a_D) / (b_D + c_D*prefix - b_P - c_P*prefix)
    # The seed is the newest record of this model x form (kind x_cost_line),
    # never a constant; the hard 4096 floor gives way to the fitted range's
    # lower edge, the ceiling (--x-ceiling-tokens) stays. Off = the solo-r_D
    # re-solve byte for byte.
    # FIT_MIN_TOKENS: forwards below it are D's cheap tail extends, not the
    # expert-streaming prefill the line describes (z30w TP0: 1-31 new tokens
    # 46-106 ms mean, 32-511 tokens 1583-2199 ms). FIT_MIN_SAMPLES: forwards
    # the live fit needs before it replaces the record.
    # DEFAULT ON (29.09., Leistungsschalter rule): metal proof 27B z30y
    # 09291331 (895559fed2) -- "X COST-LINE RE-SOLVE X=5120 <- 4096 X*=5878
    # (ok)", RECORD side=D a=190 b=0.575 n=9, side=P b=0.138 n=62. The
    # mechanism is model-neutral; NF confirms it in the first z30y2 series
    # (back to off if it fails there). =0 is the solo-r_D re-solve.
    FLLIPER_PDFLIP_ENABLE_X_COST_LINE = EnvBool(True)
    FLLIPER_PDFLIP_X_COST_FIT_MIN_TOKENS = EnvInt(64)
    FLLIPER_PDFLIP_X_COST_FIT_MIN_SAMPLES = EnvInt(8)
    # 27B review of 800bb82ac6: a fit only from a window with n_hi/n_lo >=
    # MIN_SPREAD and >= MIN_BIG forwards of >= 1024 tokens (else the whole
    # boot's line, else the record, named); one re-solve moves X by at most
    # MAX_STEP of the previous X (hysteresis against D/P route flapping).
    FLLIPER_PDFLIP_X_COST_FIT_MIN_SPREAD = EnvFloat(4.0)
    FLLIPER_PDFLIP_X_COST_FIT_MIN_BIG = EnvInt(8)
    FLLIPER_PDFLIP_X_COST_MAX_STEP = EnvFloat(0.25)
    # X-K-FLIP (30.09., NF y5a front): the X COST-LINE re-solve amortised the
    # flip's round trip over k = the MEAN requests per P phase of the boot
    # (mean-of-19 = 2.4-2.6, inflated by the dmatrix 6-request bursts), so the
    # live X fell 4096 -> 1440-1900 and 8 flips were fired by ONE agent request
    # of 2087-2940 new tokens (k real 1-2). On: X in force = the lone request's
    # (k=1, ~4200 on y5a's lines); an arrival is routed on the X of the flip it
    # would take (1 + requests queued for P now). The mean stays display-only.
    # Default on for the NF freeze (y5c): the routing rule itself, not a tuning.
    FLLIPER_PDFLIP_X_K_FLIP = EnvBool(True)
    # PDFLIP-X (02.10.): X-COST-LINE's price = the measured LONG excursion the
    # request waits (R28 DP-WAIT wait_s of LONG arrivals + LEG2-FIRST-CONTENT
    # via=after_p, warm, the acceptance probe's manual flips excluded), NOT
    # divided by k; k samples skip manual-flip phases. Model-neutral (NF shares
    # the solver). 0 = the ski price (warm legs + resume) / k, byte for byte.
    FLLIPER_PDFLIP_X_EXCURSION_PRICE = EnvBool(True)
    # PDFLIP-B (02.10., 27B N5d ping-pong; NF cherry-pick of 98b8168d66): the
    # X-SOLO band floor (X_busy / start X) and FLIP-ECONOMICS' threshold follow
    # the live X -- X* of the measured round trip (X-COST-LINE price; the 27B
    # line prices it with FLLIPER_PDFLIP_X_EXCURSION_PRICE, NF with the ski price:
    # warm D->P + P->D legs + resume); a park-closed admission is labelled
    # "park", not "fairness", in MIN-DWELL (NF: the ARRIVAL-SEAT trigger passes
    # K7's min-dwell first). 0 = the band floor and the threshold as before.
    FLLIPER_PDFLIP_X_BAND_FOLLOWS_PRICE = EnvBool(True)
    # K7-DWELL idle skip on the classic D-branch (27B 02.10., N5j; the
    # NF ARRIVAL-SEAT form cd12370e30 covered only the seat path): the D->P
    # min-dwell only holds while D has work (running decodes, a hand-off in
    # flight or ready_for_d); an idle D flips at once -- MIN-DWELL
    # overridden_by=d_idle. Without it a DONE-KICK pass on an idle D held for
    # the derived dwell and the flip came one 0.2 s tick later.
    # 0 = the dwell holds an idle D as before.
    FLLIPER_PDFLIP_K7_DWELL_IDLE_SKIP = EnvBool(True)
    # MANUAL-FLIP RETURN-SKIP (02.10., L15 boot dac8b62b8c): POST /pdflip/flip
    # from D skips its return half P->D while P-bound work waits (P outstanding or
    # a queued request that needs P); P stays awake ("PDFLIP MANUAL-FLIP RETURN-SKIP
    # reason=..."). 0 = the round trip always returns to D, as before.
    FLLIPER_PDFLIP_MANUAL_FLIP_RETURN_SKIP = EnvBool(True)
    # GC-GUARD (02.10., N5q epoch 4: 'PDFLIP-FRONT GC-PAUSE generation=2 ms=92
    # collected=0' between the P>D done and the D>P begin): the front never lets
    # CPython start a generation-2 pass on its own; the due pass runs when no flip
    # is open and no verdict waits (pdflip/front_gc_guard.py), the warm-up end
    # freezes the heap again, a slow pass refreezes its survivors. Markers
    # 'PDFLIP-FRONT GC-GUARD armed=|full reason=|warm-freeze|refreeze'.
    # 0 = CPython's own schedule, as before.
    FLLIPER_PDFLIP_FRONT_GC_GUARD = EnvBool(True)
    # GC-GUARD: a due full pass waits at most this long for a moment without
    # queued work; then it runs at the next moment no flip is open.
    FLLIPER_PDFLIP_FRONT_GC_MAX_DEFER_S = EnvFloat(30.0)
    # DONE-KICK (02.10., N5q epoch 4: the LONG pdflip-3-5 queued at 13.541 during a
    # P>D flip; done 13.854, the controller's next 0.2 s tick decided at 14.038):
    # a P>D flip that closes with P-bound work queued wakes the controller at
    # once -- the same D-branch decision (economics, MIN-DWELL, fairness), only
    # not one tick later. Marker 'PDFLIP-FLIP DONE-KICK'. 0 = the tick, as before.
    FLLIPER_PDFLIP_CTL_KICK_DONE_QUEUED = EnvBool(True)
    # PROBE-FAST (02.10., N5q epoch 4: 'L3-INDEX-PRESENCE ... kv_pages=74064
    # probe_ms=413.3' before the ROUTE-VERDICT): the front's store presence
    # probe encodes each page stem once and asks the L3 index and every arena
    # over the same char ** in C (pdflip/front_store.py) -- the same Depth.
    # Marker: 'probe=fast' on the L3-INDEX-PRESENCE line. 0 = the per-stem form.
    FLLIPER_PDFLIP_FRONT_PROBE_FAST = EnvBool(True)
    # PARK-READ-DETACH (02.10., L15 boot dac8b62b8c D: '#1068 RESET JOIN
    # terminated_ops=1 joined_s=1.29', 'PDFLIP-SLEEP-SUB alloc_clear=1414'): the sleep
    # flush's reset terminates the open store reads of D's park list and joins their
    # thread in a background reaper (which restarts the pipeline) instead of
    # synchronously -- only while no store->host page transfer is in flight. Marker
    # '#1068 RESET JOIN ... detached=prefetch' / '#1068 PARK-READ-DETACH reaped'.
    # 0 = the reset joins as before.
    FLLIPER_PDFLIP_PARK_READ_DETACH = EnvBool(True)
    # F4b (29.09., z30r3: 194x 'cut_ring_on_worker', 282x 'skipped:group_vote',
    # 0 PDFLIP-TAIL-SKIP-EXTEND against x178's 36): under the Form A token cut a
    # worker takes the E2 END state of a hand-off -- its owned K/V rows at
    # their compact slots and the QSA pending ring -- instead of refusing it,
    # so the group votes 2 and the extend is skipped again. Off = the refusal.
    # LEISTUNGSSCHALTER: --profile nextflash defaults it ON per group (registry
    # group_switch_defaults, pdflip/form.py); this global default stays (27B).
    FLLIPER_PDFLIP_ENABLE_CUT_WORKER_END = EnvBool(False)
    # Fix B (pdflip/p_row_authority.py): the row form on group P
    # (ModelProfile.p_row_authority: qwen27b on since the agent-load proof
    # w109290020 29.09., nextflash off); explicit wins, no form off.
    FLLIPER_PDFLIP_P_ROW_AUTHORITY = EnvBool(_profile_default("FLLIPER_PDFLIP_P_ROW_AUTHORITY", False))
    # H91d: the L2 bound of those buffers per rank (MiB). A FLIP park whose
    # buffer would pass it goes to L3 (a file under
    # FLLIPER_HICACHE_FILE_BACKEND_STORAGE_DIR/pdflip_d_park_draft, written in the
    # background, the RAM freed once written); a PRESSURE park (no sleep) is
    # then not carried. 256 = one full 262k context of NF's draft (~1 KiB/token).
    FLLIPER_PDFLIP_D_PARK_DRAFT_KV_HOST_MIB = EnvInt(256)
    FLLIPER_RAGGED_VERIFY_MODE = EnvStr("static")
    FLLIPER_DSPARK_CONFIDENCE_RELAY_LAG_STEPS = EnvInt(2)
    FLLIPER_TEST_RAGGED_VERIFY_FORCE_UNIFORM_CAPTURE = EnvBool(False)
    # Skip draft_extend while adaptive spec is at steps=0 (drafting disabled).
    # Saves the per-step draft forward, but the draft KV goes stale: an upshift
    # back to steps>0 starts from a cold draft state (low accept until it recovers).
    FLLIPER_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND = EnvBool(False)
    # Debug/stress: on every swap of an adaptive graph-memory state, all-gather
    # (swap ordinal, target steps) over the TP CPU group and assert equality.
    # Turns a rank-divergent swap (a #50-class bug) into an immediate failure
    # instead of silent corruption. Costs one gloo collective per swap (~0.1/s).
    FLLIPER_ADAPTIVE_ALIAS_VERIFY_RANK_SYNC = EnvBool(False)
    # TEST-ONLY: force an adaptive runtime-state swap every N verify
    # completions, cycling through the candidate steps (rank-deterministic:
    # driven by the verify-call counter, identical on all ranks). Overrides the
    # EMA decision; use to stress the offload swap path, never in production.
    FLLIPER_ADAPTIVE_FORCE_SWAP_INTERVAL = EnvInt(0)
    # Adaptive graph-memory offload: minimum free VRAM (MiB) that must remain
    # AFTER mapping the largest candidate state, enforced at boot
    # (finalize_boot). Covers eager-forward transient allocations (mamba
    # chunked-prefill recompute etc.) that run while a state is mapped.
    # Measured on the T102 rig: 148 MiB post-map free OOM'd at KV-full deep
    # prefill, 1367 MiB survived; 512 is the enforced floor between them.
    FLLIPER_ADAPTIVE_SERVING_MARGIN_MIB = EnvInt(512)
    # Stage-2 graph-memory offload fallback: back the per-state CUDA-graph
    # capture pools up to host RAM on pause and restore the exact bytes on
    # resume, instead of relying on replay's rewrite-before-read property
    # over undefined resume content. Costs ~capture-pool-size of host RAM per
    # state and a PCIe round-trip per swap.
    FLLIPER_ADAPTIVE_CAPTURE_CPU_BACKUP = EnvBool(False)
    # Cap on the number of TAGGED adaptive states mapped at once (offload
    # modes). 0 = the finalize_boot residency budget alone decides (fn8s4
    # behaviour: every state that fits stays mapped). 1 = #93's rule
    # "reserve max(one state), not sum". fnFA25/26/27 (Form A, 2026-09-20)
    # OOM'd on the 5090 in round 17 with k1+k2 both mapped under the budget
    # rule; under a Weg-2 flip the boot-time budget is stale by construction.
    FLLIPER_ADAPTIVE_GRAPH_MEMORY_MAX_RESIDENT = EnvInt(0)
    # Per-round adaptive draft chain length (topk=1 chains only), on top of
    # --speculative-adaptive. Where --speculative-adaptive picks the chain
    # length from the EMA of *observed* accept lengths every update_interval
    # batches, this picks it every round from the draft model's own top-1
    # confidence: survival = cumprod of the per-step top-1 probability, and
    # k* = argmax (1 + sum survival) / cost(k). Deliberately NOT named
    # FLLIPER_SPEC_ADAPTIVE: that word is already taken by the server arg for
    # the EMA policy, and two different mechanisms under one name is how a
    # later reader picks the wrong one. Requires --speculative-adaptive, which
    # owns the per-candidate runtime states (CUDA graphs) this switches between.
    FLLIPER_SPEC_ADAPTIVE_CHAIN = EnvBool(False)
    # Never draft fewer than this many steps, even at zero confidence.
    FLLIPER_SPEC_ADAPTIVE_CHAIN_MIN_STEPS = EnvInt(1)
    # Cost prior, "draft:<ms>,verify:<ms>" (e.g. "draft:2.5,verify:26"). Seeds
    # cost(k) = verify + k * draft until enough rounds at that k have been
    # measured; a malformed entry falls back to the built-in default.
    FLLIPER_SPEC_ADAPTIVE_CHAIN_COST_MS = EnvStr("")
    # Log a "[spec-adaptive]" histogram of chosen k every N rounds. 0 = never.
    FLLIPER_SPEC_ADAPTIVE_CHAIN_LOG_EVERY = EnvInt(0)
    # Rounds a chain length is held before the policy may reconsider it. Two
    # jobs: it amortises the graph-memory swap a switch can cost (measured
    # fn8s4 2026-09-20: mean 33.5 ms against a ~38 ms round, break-even ~5
    # rounds), and it confines the decision -- and the one broadcast that makes
    # it rank-identical -- to every Nth round. 0 disables both (decide every
    # round); the default is set from the measured break-even with headroom.
    FLLIPER_SPEC_ADAPTIVE_CHAIN_MIN_DWELL = EnvInt(8)
    # Hysteresis: relative throughput improvement a candidate chain length must
    # show before the incumbent is given up, in percent. The break-even gate
    # alone stops paying for swaps; it does NOT stop two near-equal lengths
    # trading places on estimate noise, and with every candidate state resident
    # (plan_residency) the swap term is honestly 0.0 so the gate degenerates
    # into a bare ">". 0 disables the margin (pre-2026-09-20 behaviour).
    #
    # MUST STAY WELL UNDER THE EFFECT SIZE, and 2 % is not a round number
    # picked for looking modest. Measured on the 27B A/B of 2026-09-20: the
    # whole spread between the best and the worst chain length was 4.5 %
    # (k=3 at 0.0673 vs k=5 at 0.0644 tok/ms). A 5 % margin -- which reads as
    # conservative -- is larger than that spread, so it suppresses the k=5 ->
    # k=3 correction this regulator exists to make and silently reproduces the
    # bug it was added next to. Caught by the closed-loop test in
    # test_adaptive_chain_throughput.py, not by review. Raising this is
    # therefore a decision about which real gains to give up, not a safety
    # tightening; re-measure the spread before touching it.
    FLLIPER_SPEC_ADAPTIVE_CHAIN_SWITCH_MARGIN_PCT = EnvFloat(2.0)
    # fnFL2 H27: one "SPEC-ADAPT-CENSUS" line every N chain-policy rounds
    # (histogram, measured accept/cost/tok-s per k, switches, fallback). 0 =
    # never. The per-switch "SPEC-ADAPT k=a->b reason=..." line is always on.
    FLLIPER_SPEC_ADAPTIVE_CHAIN_CENSUS_EVERY = EnvInt(50)
    # fnFL2 H27 regret guard, in percent; 0 = off. After warm-up, when a whole
    # census period delivered fewer tok/s than the fixed length's own measured
    # rate minus this margin, for two periods in a row, the deciding rank
    # broadcasts the fallback and EVERY rank holds --speculative-num-steps for
    # the rest of the process (sticky, collective-free from then on).
    FLLIPER_SPEC_ADAPTIVE_CHAIN_REGRET_PCT = EnvFloat(0.0)
    # Kill-switch for the draft-extend cuda graph. Draft extend then always runs
    # eager. Escape hatch for setups where the capture's memory pool costs more
    # than the graph saves (e.g. DeepEP MoE workspace captured at full dispatch
    # capacity).
    FLLIPER_DISABLE_DRAFT_EXTEND_CUDA_GRAPH = EnvBool(False)
    # Use the split-KV (flash-decode) kernel for EAGLE target-verify on the
    # Triton backend (ROCm). Only active at speculative topk == 1; falls back to
    # extend_attention_fwd for unsupported cases or when set false (e.g. for
    # debugging). Correctness is unaffected; this only changes performance.
    FLLIPER_ENABLE_SPLITKV_VERIFY = EnvBool(True)
    # Master switch for all async-asserted invariant probes (NaN, Inf, OOB,
    # page alignment). Off in prod; tests turn it on to fail-fast on
    # numerical / index violations instead of getting silent NaN cascades.
    FLLIPER_ENABLE_ASYNC_ASSERT = EnvBool(False)
    # In-kernel slot-id bound check for the masked KV writers. Unlike
    # FLLIPER_ENABLE_ASYNC_ASSERT above this is DEFAULT ON and costs no extra
    # kernel launch: the compare runs in-register against a by-value bound the
    # writer already knows, the same mechanism store_cache uses since. Set
    # to 1 only to prove the check is what a slowdown is caused by -- with it
    # off, an out-of-range slot id corrupts KV silently again.
    FLLIPER_DISABLE_KV_MASKED_BOUND_CHECK = EnvBool(False)
    # Sanitize NaN logits before sampling kernels and log a throttled warning
    # (see sanitize_nan_logits).
    FLLIPER_SANITIZE_NAN_LOGITS = EnvBool(False)

    # VLM
    FLLIPER_VLM_CACHE_SIZE_MB = EnvInt(100)
    FLLIPER_IMAGE_MAX_PIXELS = EnvInt(16384 * 28 * 28)
    # formhp-vision-lease-1026: hard pixel ceiling of the image PROCESSOR (Qwen-VL family): the HF image processor's
    # size.longest_edge (= max_pixels) is lowered to this value at start, so a larger image is downscaled aspect-preserving
    # by the processor's own smart_resize -- never refused. 0 = the processor's own limit (16777216 px on Qwen3-VL).
    # Form B sets 4194304 (4 MP) by launcher default.
    FLLIPER_MM_IMAGE_MAX_PIXELS = EnvInt(0)
    FLLIPER_RESIZE_RESAMPLE = EnvStr("")
    FLLIPER_MM_BUFFER_SIZE_MB = EnvInt(0)
    FLLIPER_MM_PRECOMPUTE_HASH = EnvBool(False)
    FLLIPER_VIT_ENABLE_CUDA_GRAPH = EnvBool(False)
    # Use the fully-vectorized ViT position-embedding interpolation (no per-image
    # Python loop / CPU<->GPU sync). Bit-exact with the legacy implementation;
    # set False to fall back to the per-image loop.
    FLLIPER_VIT_ENABLE_VECTORIZED_POS_EMBED = EnvBool(True)
    FLLIPER_MM_SKIP_COMPUTE_HASH = EnvBool(False)
    # Let the GPU-passive tokenizer process preprocess multimodal data on a
    # worker's card again (nvJPEG decode, fast-image-processor resize/normalize,
    # pinned video frames). Off by default: the context it opens is
    # invisible to every per-rank memory budget and the tensors are copied back
    # to the host before they leave the process anyway. See
    # multimodal/processors/base_processor.mm_frontend_gpu_enabled.
    FLLIPER_MM_FRONTEND_GPU_PREPROCESS = EnvBool(False)
    # For pre-tokenized (list[int]) multimodal prompts,
    # preserve the user's original tokens to avoid retokenization drift.
    FLLIPER_MM_AVOID_RETOKENIZE = EnvBool(True)
    # D-MM-ITEM-CACHE-1007: group D (multimodal tokenizer, no tower) keeps the
    # hash, grid and token count of every inline image it tokenized and builds
    # a request whose images it has all seen without loading or preprocessing
    # their pixels (pdflip/d_mm_item_cache.py). Off: the processor runs as before.
    FLLIPER_ENABLE_D_MM_ITEM_CACHE = EnvBool(False)
    FLLIPER_D_MM_ITEM_CACHE_ENTRIES = EnvInt(64)

    # VLM Item CUDA IPC Transport
    FLLIPER_USE_CUDA_IPC_TRANSPORT = EnvBool(False)
    FLLIPER_USE_IPC_POOL_HANDLE_CACHE = EnvBool(False)
    FLLIPER_MM_FEATURE_CACHE_MB = EnvInt(1 * 1024)
    FLLIPER_MM_ITEM_MEM_POOL_RECYCLE_INTERVAL_SEC = EnvFloat(0.05)

    # Mamba
    FLLIPER_MAMBA_CONV_DTYPE = EnvStr("bfloat16")
    FLLIPER_MAMBA_SSM_DTYPE = EnvStr(None)

    # Unified Radix Tree
    FLLIPER_ENABLE_UNIFIED_RADIX_TREE = EnvBool(False)

    # CUDA Graph
    FLLIPER_USE_BREAKABLE_CUDA_GRAPH = EnvBool(False)
    # Guards CUDA graph executable dedup via cudaGraphExecUpdate.
    FLLIPER_ENABLE_CUDA_GRAPH_DEDUP = EnvBool(False)

    # Release & Resume Memory
    FLLIPER_MEMORY_SAVER_CUDA_GRAPH = EnvBool(False)

    # Sparse Embeddings
    FLLIPER_EMBEDDINGS_SPARSE_HEAD = EnvStr(None)

    # Logits processor
    # Input (prompt) logprobs in row chunks (upstream sglang's
    # process_input_logprobs_by_chunk). B8 23.10.: ON by default and 64 rows,
    # not upstream's False/2048 -- one /generate with logprob_start_len=0 over
    # ~3000 tokens ran a 943-row extend through the unchunked branch
    # ([943, 248320] fp32 = 894 MiB, twice) and OOM-killed the D group. Chunked,
    # the transient logits footprint is bounded by chunk x vocab independent of
    # the prompt length. Rank-uniform by construction (env + batch row count).
    FLLIPER_ENABLE_LOGITS_PROCESSER_CHUNK = EnvBool(True)
    FLLIPER_LOGITS_PROCESSER_CHUNK_SIZE = EnvInt(64)

    # Tool-Call behavior
    FLLIPER_TOOL_STRICT_LEVEL = EnvInt(ToolStrictLevel.OFF)

    # Think tokens budget: negative means unlimited, >= 0 caps thinking tokens
    FLLIPER_MAX_THINK_TOKENS = EnvInt(-1)

    # Ngram
    FLLIPER_NGRAM_FORCE_GREEDY_VERIFY = EnvBool(False)

    # Warmup
    # in seconds. If a warmup forward batch takes longer than this, the server will crash to prevent hanging.
    # Recommend to increase warmup timeout to 1800 to accommodate some kernel JIT precache e.g. deep gemm
    FLLIPER_WARMUP_TIMEOUT = EnvFloat(-1)

    # HTTP Server
    FLLIPER_TIMEOUT_KEEP_ALIVE = EnvInt(5)
    # Uvicorn multiprocess supervisor pings each worker on this interval; default 5s is
    # too short when many workers cold-start and load tokenizers in parallel.
    FLLIPER_UVICORN_WORKER_HEALTHCHECK_TIMEOUT = EnvInt(10)

    # Health Check
    FLLIPER_ENABLE_HEALTH_ENDPOINT_GENERATION = EnvBool(True)
    # nemochonk-1224: at rest every /health question computes a token. Docker (30 s), the TUI and a watch ask all the time: 14 rounds a minute on an idle Nano (24.12.), both 3080s at 121 and
    # 129 W in P2 the whole time (the driver lets a card down after some 17 s without work), 28 of the 5090's 154 experts a layer exchanged for those of the health token. While the scheduler was heard from
    # within this many seconds and the last verdict was good, /health says 200 without a round. 0 = a round for every question, as before; /health_generate always computes.
    FLLIPER_HEALTH_GENERATE_EVERY_S = EnvFloat(300.0)

    # Crash diagnostics
    FLLIPER_PYSPY_DUMP_BEFORE_CRASH = EnvBool(True)
    FLLIPER_CUDA_COREDUMP_BEFORE_CRASH = EnvBool(True)
    FLLIPER_CUDA_COREDUMP_BEFORE_CRASH_WAIT_SECS = EnvFloat(60.0)

    # Encoder gRPC
    FLLIPER_ENCODER_GRPC_TIMEOUT_SECS = EnvInt(60)
    # Encoder receiver selection: http|grpc (used by EPD paths).
    FLLIPER_ENCODER_MM_RECEIVER_MODE = EnvStr("http")

    # Native gRPC server. FLLIPER_GRPC_PORT is the env fallback for the
    # --grpc-port CLI flag; setting either enables the native server alongside
    # HTTP. The worker-threads knob stays env-only (internal tuning, no CLI
    # surface).
    FLLIPER_GRPC_PORT = EnvInt(None)
    FLLIPER_GRPC_WORKER_THREADS = EnvInt(4)

    # External models
    FLLIPER_EXTERNAL_MODEL_PACKAGE = EnvStr("")
    FLLIPER_EXTERNAL_MM_MODEL_ARCH = EnvStr("")
    FLLIPER_EXTERNAL_MM_PROCESSOR_PACKAGE = EnvStr("")

    # Numa
    FLLIPER_NUMA_BIND_V2 = EnvBool(True)
    FLLIPER_AUTO_NUMA_BIND = EnvBool(False)
    FLLIPER_CRASH_ON_NUMA_BIND_FAILURE = EnvBool(False)

    # Metrics
    FLLIPER_ENABLE_METRICS_DEVICE_TIMER = EnvBool(False)
    FLLIPER_ENABLE_METRICS_DP_ATTENTION = EnvBool(False)

    # Tokenizer (Kimi tiktoken: cache all_special_tokens / all_special_ids; the ITL can differ by +10x under high batch size).
    FLLIPER_PATCH_TOKENIZER = EnvBool(True)

    # TokenizerManager
    FLLIPER_REQUEST_STATE_WAIT_TIMEOUT = EnvInt(4)

    # ZBAL, zero buffer accelerate library, currently worked only in npu
    FLLIPER_ZBAL_LOCAL_MEM_SIZE = EnvInt(0)
    FLLIPER_ZBAL_BOOTSTRAP_URL = EnvStr("")

    FLLIPER_DEFAULT_THINKING = EnvBool(False)

    # ====================================================================
    # DeepSeek V4
    FLLIPER_OPT_DPSK_V4_RADIX = EnvBool(True)
    FLLIPER_OPT_USE_OLD_COMPRESSOR = EnvBool(False)
    FLLIPER_OPT_USE_TRITON_SWA_PREPARE = EnvBool(True)
    FLLIPER_OPT_USE_AITER_MHC_PRE = EnvBool(True)
    FLLIPER_OPT_USE_AITER_MHC_POST = EnvBool(True)
    FLLIPER_OPT_USE_AITER_SILU_MUL = EnvBool(False)
    FLLIPER_OPT_USE_FUSED_COMPRESS = EnvBool(False)
    FLLIPER_OPT_USE_FUSED_COMPRESS_TRITON = EnvBool(False)
    FLLIPER_OPT_USE_FUSED_QK_NORM_ROPE = EnvBool(True)
    FLLIPER_OPT_USE_FUSED_CLAMP_ACT_MUL = EnvBool(True)
    FLLIPER_ENABLE_NVFP4_GEMM_SWIGLU_FUSION = EnvBool(True)
    FLLIPER_FIX_MTP_HC_HIDDEN = EnvBool(False)
    # ====================================================================

    # Set False when using FP4-to-FP8 converted DeepSeek V4 checkpoint.
    FLLIPER_DSV4_FP4_EXPERTS = EnvBool(True)
    FLLIPER_DSV4_FP4_DEQUANT = EnvBool(False)
    # Default reasoning_effort for dsv4 chat encoder when request doesn't set it.
    # Accepts "", "max", "high" (empty string means unset); other values filtered to None.
    FLLIPER_DSV4_REASONING_EFFORT = EnvStr("")

    # CUDA kernels
    FLLIPER_OPT_DEEPGEMM_HC_PRENORM = EnvBool(True)
    FLLIPER_OPT_USE_TILELANG_MHC_PRE = EnvBool(True)
    FLLIPER_OPT_USE_TILELANG_MHC_POST = EnvBool(True)
    FLLIPER_DSV4_MHC_PREWARM = EnvBool(True)
    FLLIPER_OPT_USE_TRITON_FUSED_MHC = EnvBool(True)
    FLLIPER_OPT_FUSE_MHC_POST_PRE = EnvBool(False)
    FLLIPER_OPT_USE_TILELANG_INDEXER = EnvBool(False)
    FLLIPER_OPT_USE_AITER_INDEXER = EnvBool(False)
    FLLIPER_OPT_DSV4_NONPAGED_INDEXER = EnvBool(True)
    # Per-rank local query rows (after DP-attention sharding when enabled),
    # not request ISL.
    FLLIPER_OPT_DSV4_NONPAGED_INDEXER_MIN_QUERY_TOKENS = EnvInt(8192)
    FLLIPER_OPT_USE_JIT_INDEXER_METADATA = EnvBool(True)
    FLLIPER_OPT_USE_ONLINE_COMPRESS = EnvBool(False)
    FLLIPER_EXPERIMENTAL_ONLINE_C128_MTP = EnvBool(False)
    FLLIPER_DSV4_COMPRESS_STATE_DTYPE = EnvStr("float32")
    # Deprecated: DSV4 compressor V2 is always used.
    FLLIPER_OPT_USE_COMPRESSOR_V2 = EnvBool(True)
    FLLIPER_FP8_PAGED_MQA_LOGITS_TORCH = EnvBool(False)
    # Sequence-axis chunk (in KV positions) of the torch paged-MQA-logits
    # implementation. Bounds its peak intermediate at O(batch x chunk x heads)
    # instead of O(batch x context x heads); see upstream #33246. Must
    # be a multiple of the 64-position page; 0 disables chunking (one pass over
    # the whole sequence, the pre-shape).
    FLLIPER_DSV4_INDEXER_LOGITS_SEQ_CHUNK = EnvInt(8192)
    # Query-axis chunk of the same implementation, expressed as a per-rank MiB
    # budget for the transient working set of ONE (query chunk x KV chunk)
    # step -- not a row count, because the bytes a query row costs scale with
    # the head count and with the KV chunk width, so a flat row count is not
    # comparable across geometries (same reasoning as --attn-scratch-budget-mib,
    # Bounds the per-query-token duplication of the KV gather described
    # in ANALYSE_447 section 2.3 L1. 0 disables it (one pass over the whole
    # query axis, the earlier shape).
    #
    # THE DEFAULT MUST BIND. shipped 2048 MiB and NOTE_449 section 5
    # names it for what it was: "a ceiling picked at desk, not a tuned value".
    # It is above the peak it was meant to bound on the geometry this fork
    # actually serves, so the cap was inert. On the DeepSeek-V4-Flash C4 indexer
    # (index_n_heads=64, index_head_dim=128, heads replicated) one query row
    # costs `chunk_seq * 1160` bytes, so at --chunked-prefill-size 256:
    #   SEQ_CHUNK 2048 -> 2.27 MiB/row -> 580 MiB for 256 rows; 2048 MiB permits
    #                     903 rows, i.e. it never binds;
    #   SEQ_CHUNK 8192 (this file's default) -> 9.06 MiB/row -> 2320 MiB for 256
    #                     rows; 2048 MiB permits 225 rows, i.e. it trims 12 %.
    # Window 3 of 2026-08-03 measured what that costs: both 3080 ranks fell from
    # 873 MiB free to 271 MiB during the deep DSV4F prefill, a 602 MiB excursion
    # (a LOWER bound -- the sampler ran at 1 Hz against a sub-second transient),
    # breaching the 400 MiB corridor floor on 214 samples. The model for that
    # run is 588 MiB: 580 MiB of loop step (256 rows at SEQ_CHUNK 2048) plus
    # 8 MiB of returned logits at the C4 indexer span of 8196 -- the indexer
    # runs on the compress_ratio-4 span, not on the 32768-token prompt. Raising
    # --rank-auto-reserve-mib by 500 MiB did not move that floor: the reserve
    # forms the rank BUDGET and cannot cap a runtime allocation. Only this knob
    # caps it.
    # 256 MiB is chosen as the largest power-of-two budget that still binds on
    # the reference geometry above at both SEQ_CHUNK settings, and it leaves the
    # corridor intact on the same run: 112 rows x 2.27 MiB = 254 MiB of step
    # plus 8 MiB of logits, i.e. 873 - 262 = 611 MiB free at peak. The
    # regrouping it forces is exact -- no reduction crosses a chunk boundary --
    # so this buys corridor without giving up any KV capacity.
    FLLIPER_DSV4_INDEXER_QUERY_CHUNK_MIB = EnvInt(256)
    FLLIPER_TOPK_TRANSFORM_512_TORCH = EnvBool(False)
    # Validate the non-negative-seq_len precondition of the DSV4 top-k
    # wrappers (v1 and v2) before the launch. The check costs a device-to-host
    # sync per call, so it is off on the serving path and meant for bring-up of
    # a new producer of `seq_lens` (DP-idle companion rows, padded MTP rows).
    # See F2 and the docstrings in `flliper.jit_kernel.dsv4.topk`.
    FLLIPER_DSV4_CHECK_TOPK_SEQ_LENS = EnvBool(False)
    FLLIPER_OPT_FLASHMLA_SPARSE_PREFILL = EnvBool(True)

    # SWA radix cache
    # TODO(DSV4): @ispobock this has bug on main branch when retract
    FLLIPER_OPT_SWA_RADIX_CACHE_COMPACT = EnvBool(False)
    FLLIPER_OPT_SWA_SPLIT_LEAF_ON_INSERT = EnvBool(False)
    FLLIPER_OPT_SWA_RELEASE_LEAF_LOCK_AFTER_WINDOW = EnvBool(False)

    # Unified radix cache
    FLLIPER_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS = EnvBool(False)

    # DeepGemm Mega MoE
    FLLIPER_OPT_USE_DEEPGEMM_MEGA_MOE = EnvBool(False)
    FLLIPER_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK = EnvInt(1024)

    # When set, the mega-MoE x slot is packed E2M1 (FP4) instead of FP8 E4M3.
    # Halves symm-buffer footprint and unlocks the MXF4 mainloop downstream.
    # Setting this also exports DG_USE_FP4_ACTS=1 so DeepGEMM's symm-buffer
    # sizing + fp8_fp4_mega_moe pick up the FP4 layout.
    FLLIPER_OPT_DEEPGEMM_MEGA_MOE_USE_FP4_ACTS = EnvBool(False)
    # Switches the L1+L2 mainloops from kind::mxf8f6f4 (K=32 with-padding) to
    # kind::mxf4 (K=64 dense) inside fp8_fp4_mega_moe. No effect unless
    # FLLIPER_OPT_DEEPGEMM_MEGA_MOE_USE_FP4_ACTS is also set; DeepGEMM asserts
    # this combination on the host side.
    FLLIPER_OPT_DEEPGEMM_MEGA_MOE_USE_MXF4_KIND = EnvBool(False)
    FLLIPER_OPT_FIX_MEGA_MOE_MEMORY = EnvBool(False)

    # TopK
    FLLIPER_OPT_USE_FUSED_HASH_TOPK = EnvBool(True)
    FLLIPER_OPT_USE_JIT_KERNEL_FUSED_TOPK = EnvBool(True)
    # Opt-in: route DeepSeek-V3 grouped topk through the unified Triton router
    # instead of the flashinfer/AOT grouped kernels. Off by default (flashinfer is
    # the tuned production path); the Triton path is bit-exact on DeepSeek-V3.2 e2e
    # and benchmarks at parity, so this is a consolidation escape hatch, not a perf flip.
    FLLIPER_OPT_USE_JIT_KERNEL_GROUPED_TOPK = EnvBool(False)
    FLLIPER_OPT_USE_TOPK_V2 = EnvBool(True)

    # Reroutes the generic fp8 per-token-group quant (every model, not just MiniMax)
    # to the V1 JIT kernel. Off by default; V1 is byte-identical to V2.
    FLLIPER_OPT_USE_JIT_PER_TOKEN_GROUP_QUANT = EnvBool(False)
    FLLIPER_OPT_USE_BF16_ROUTER_GEMM = EnvBool(True)
    FLLIPER_OPT_USE_MINIMAX_DENSE_SPARSE_DECODE = EnvBool(False)
    FLLIPER_DISABLE_MSA = EnvBool(False)
    FLLIPER_OPT_USE_MSA_DECODE_UNDER_GRAPH = EnvBool(False)

    # MiniMax-M3 sparse decode indexer: single JIT radix-select kernel replaces the 2-stage split-K Triton topk.
    FLLIPER_OPT_USE_MINIMAX_DECODE_TOPK_RADIX = EnvBool(True)

    # Fused JIT store (minimax_store_kv_index) of main+index K/V instead of separate
    # set_*_buffer copies; falls back when main/index dtypes differ or non-CUDA.
    FLLIPER_OPT_USE_MINIMAX_FUSED_KV_INDEX_STORE = EnvBool(True)

    # MiniMax-M3 MXFP8 MoE experimental fusion toggles (default off; A/B only).
    FLLIPER_MINIMAX_M3_FUSED_SWIGLU_MXFP8 = EnvBool(False)
    FLLIPER_MINIMAX_M3_FUSED_MOE_COMBINE = EnvBool(False)

    # GEMM / kernel fusion
    FLLIPER_OPT_FP8_WO_A_GEMM = EnvBool(True)
    FLLIPER_OPT_BF16_FP32_GEMM_ALGO = EnvStr("cublas")
    FLLIPER_OPT_USE_JIT_EP_ACTIVATION = EnvBool(True)
    FLLIPER_OPT_FUSE_WQA_WKV = EnvBool(True)
    FLLIPER_OPT_SWIGLU_CLAMP_FUSION = EnvBool(True)

    # Cache / overlap
    FLLIPER_OPT_USE_FUSED_STORE_CACHE = EnvBool(True)
    FLLIPER_OPT_USE_JIT_NORM = EnvBool(True)
    FLLIPER_OPT_USE_MULTI_STREAM_OVERLAP = EnvBool(True)

    # CUDA graph
    FLLIPER_PREP_IN_CUDA_GRAPH = EnvBool(True)

    # Eager forward wraps the ForwardBatch's own tensors instead of copying them
    # into the CUDA graph buffer registry (no per-iter device-to-device copy).
    FLLIPER_EAGER_INPUT_NO_COPY = EnvBool(False)

    # Distributed
    FLLIPER_DSV4_FIX_TP_ATTN_A2A_SCATTER = EnvBool(True)
    FLLIPER_SHARED_EXPERT_TP1 = EnvBool(False)
    # Replicate the input embedding across TP ranks instead of sharding it
    # along the vocab dimension (saves an all-reduce/all-gather in the embed
    # lookup at the cost of replicated embedding weights). Drives both the
    # target and every draft that shares its embedding (see
    # get_embedding_tp_kwargs); they must stay in lock-step. Currently only
    # applies to the Deepseek-V2 family (Deepseek V3.1, Kimi K2.5) + drafts.
    FLLIPER_ENABLE_EMBED_REPLICATION = EnvBool(False)
    # Symmetric Memory
    FLLIPER_SYMM_MEM_PREALLOC_GB_SIZE = EnvInt(-1)
    FLLIPER_DEBUG_SYMM_MEM = EnvBool(False)

    # Aiter
    FLLIPER_USE_AITER_FP8_PER_TOKEN = EnvBool(False)

    # EPD
    FLLIPER_ENCODER_RECV_TIMEOUT = EnvFloat(180.0)
    FLLIPER_ENCODER_SEND_TIMEOUT = EnvFloat(180.0)
    FLLIPER_ENCODER_HTTP_TIMEOUT = EnvFloat(1800.0)
    FLLIPER_ENCODER_REQ_TIMEOUT = EnvFloat(180.0)
    FLLIPER_ENCODER_DISPATCH_MIN_ITEMS = EnvInt(2)
    FLLIPER_ENCODER_IMAGE_PROCESSOR_USE_GPU = EnvBool(False)
    FLLIPER_ENCODER_MAX_BATCH_SIZE = EnvInt(8)
    FLLIPER_ENCODER_PREPROC_WORKERS = EnvInt(8)
    # EncoderBootstrapServer health-check tuning.  Interval == 0 disables it.
    FLLIPER_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL = EnvFloat(10.0)
    FLLIPER_ENCODER_BOOTSTRAP_HEALTH_CHECK_TIMEOUT = EnvFloat(2.0)
    # Persistent receiver-side GPU embedding pool size for mooncake EPD transport.
    # 0 disables (per-request register/deregister). 4096 = 4GB default per TP
    FLLIPER_EMBEDDING_POOL_SIZE_MB = EnvInt(4096)
    FLLIPER_ENCODER_DP_WORKER_MAX_INFLIGHT = EnvInt(64)

    # Elastic EP Backup Port
    FLLIPER_BACKUP_PORT_BASE = EnvInt(10000)

    # Flliper Cache Dir
    FLLIPER_CACHE_DIR = EnvStr(os.path.expanduser("~/.cache/flliper"))
    FLLIPER_FLASHINFER_AUTOTUNE_CACHE = EnvBool(True)
    FLLIPER_ENABLE_MOE_DEFERRED_FINALIZE = EnvBool(False)

    # Plugin system
    FLLIPER_PLATFORM = EnvStr("")
    FLLIPER_PLUGINS = EnvStr("")

    # GGUF loader
    # repack GGUF MXFP4 (ggml type 39) tensors to Q5_0 while reading the
    # weight stream. The MXFP4 lattice is a subset of Q5_0's, so the conversion
    # is value-exact (every element dequantizes to the same fp32 number) and it
    # turns a type no GGUF kernel dispatches on into one every GGUF kernel
    # dispatches on. It costs 22/17 = 1.294x the bytes of the repacked tensors,
    # in host RAM and in VRAM, and that inflation is logged once at load time.
    # Set to False to refuse MXFP4 loudly instead, which is what this build did
    # before the repack existed. There is no silent middle ground.
    FLLIPER_GGUF_MXFP4_REPACK = EnvBool(True)

    # Release the page cache behind the GGUF weight stream. gguf-py's
    # reader maps every part with np.memmap, so reading the stream faults the
    # whole checkpoint into the page cache and never gives it back -- ~48+ GiB
    # of clean file pages competing with the loader's own anonymous memory on a
    # swapless box (boot attempt 8 died exactly there: memory.current pinned at
    # 98.3 of 98.5 GiB while the kernel traded file pages for anon one for one).
    # With this on, each consumed region is madvise(MADV_DONTNEED)'d and then
    # posix_fadvise(POSIX_FADV_DONTNEED)'d as the stream advances. Read-only
    # shared mapping of an unmodified file: an advised range re-faults the same
    # bytes, so the streamed bytes are identical either way. Set to False to
    # restore the pre-accumulation.
    FLLIPER_GGUF_STREAM_DROP_CACHE = EnvBool(True)
    # numpy madvise(MADV_HUGEPAGE)s every array >= 4 MiB. Under the host's THP
    # defrag=madvise each first-touch fault of such an array compacts memory
    # synchronously; behind group P's pinned arena that cost group D's GGUF
    # load 670 s of kernel time per rank (weg2rc7gg, 2026-09-25). False
    # (default): the hint is off for the GGUF weight stream and numpy's own
    # setting is restored afterwards (model_loader/gguf_numpy_hugepage.py).
    # True: numpy keeps its setting during the load (pre-fix behaviour).
    FLLIPER_GGUF_NUMPY_HUGEPAGE = EnvBool(False)
    # NUMPY-THP-SERVE (27B z30y11, b4946aa966, 30.09.): the same numpy hint
    # during SERVING. The scheduler's host-side numpy arrays of 4 MiB or more
    # (L3 write-behind census buffers, park-demote) faulted 2 MiB pages with
    # direct compaction; the compaction migrates the shared arena's shmem
    # pages (rmap walk + TLB shootdown into every rank). perf on P PP0's and
    # D TP0's write-behind thread: 31.4 s / 18.8 s of sys in 152 s, top frame
    # arena_complete_census -> do_huge_pmd_anonymous_page ->
    # __alloc_pages_direct_compact. False (default): run_scheduler_process
    # switches the hint off for the whole rank process. True: numpy keeps its
    # own setting (pre-fix behaviour, A/B arm).
    FLLIPER_PDFLIP_NUMPY_HUGEPAGE = EnvBool(False)
    # Synchronous cgroup reclaim during the GGUF stream, in GiB of
    # memory.current. 0 (default) = off, behaviour byte-identical to before.
    # The dropper only releases page cache BEHIND the consumer while the
    # kernel reads AHEAD of it, and on a swapless box that gap is the whole
    # budget. An external sampler chasing it on a wall-clock interval
    # can be outrun -- window 3 saw memory.current move 88 -> 102 GiB inside
    # one 15 s window. Reclaiming here instead ties the trim RATE to consumer
    # PROGRESS, which is what generates the pressure in the first place.
    FLLIPER_GGUF_STREAM_TRIM_SOFT_GIB = EnvFloat(0.0)
    #: Reclaim down to about here once the soft watermark is crossed.
    FLLIPER_GGUF_STREAM_TRIM_TARGET_GIB = EnvFloat(0.0)
    # Slack above the UNRECLAIMABLE floor. The trim's target is raised
    # to `anon + pinned host pool + this` whenever that sits above the
    # configured target, because cgroup reclaim cannot take either term --
    # CUDA pinned host memory is filed under `file`, not `anon`, so
    # memory.current hides it (49.66 GiB of pool against anon 14.6 GiB,
    # measured 2026-08-04). This term buys the loader's own read-ahead room
    # inside that budget. 0.0 (default) = no slack, i.e. the trim is allowed to
    # drive page cache down to the floor exactly as it did before;
    # calibrating it needs a load-time page-cache measurement, not a desk
    # number, so it ships INERT and pinned as such in
    # test_bounding_default_value_pins.py.
    FLLIPER_GGUF_STREAM_TRIM_HEADROOM_GIB = EnvFloat(0.0)

    # ===================================================================
    # KV-Canary / Token-Oracle (testing-only)
    # ===================================================================
    FLLIPER_KV_CANARY_RING_CAPACITY = EnvInt(1024)
    FLLIPER_KV_CANARY_STATS_PRINT_EVERY_N_STEPS = EnvInt(100)
    FLLIPER_KV_CANARY_ENABLE_WRITE_INPUT_ASSERT = EnvBool(False)
    FLLIPER_KV_CANARY_PERTURB_REQ_TO_TOKEN_PROB = EnvFloat(0.0)
    FLLIPER_KV_CANARY_PERTURB_WARMUP_STEPS = EnvInt(50)
    FLLIPER_KV_CANARY_PERTURB_REAL_KV_USED_PROB = EnvFloat(0.0)
    FLLIPER_KV_CANARY_PERTURB_REAL_KV_UNUSED_CACHE_PROB = EnvFloat(0.0)
    FLLIPER_KV_CANARY_PERTURB_REAL_KV_POST_FORWARD_PROB = EnvFloat(0.0)
    FLLIPER_KV_CANARY_PERTURB_TARGET_GROUP = EnvStr(None)
    FLLIPER_KV_CANARY_PERTURB_NEXT_TOKEN_SWAP_PROB = EnvFloat(0.0)
    FLLIPER_KV_CANARY_ENABLE_TOKEN_ORACLE = EnvBool(False)
    FLLIPER_KV_CANARY_ENABLE_VERIFY_TOKEN_ASSERT = EnvBool(False)
    FLLIPER_KV_CANARY_SWA_DIVERGENCE_STATS_INTERVAL = EnvInt(0)
    FLLIPER_KV_CANARY_ENABLE_MHA_V = EnvBool(False)

    # ===================================================================
    # Strang D3 BF16-Dense-Kette (Paketplan v8 §4 D3; W16A16 only, no format change)
    # ===================================================================
    # formhp-bf16narrow-1104 (D3-4a, layers/quantization/formhp_bf16_gemv.py): at <= 16 rows the raced BF16 GEMV tile runs with BLOCK_M 16 instead of
    # the unified bucket's 64 (same BN / BK / SPLIT / warps / stages: the K order of every output is the same) -- a quarter of the tensor-core work at
    # bs1/bs2. Served only where the eager self-test on the card shows BM 16 BIT-IDENTICAL to BM 64 per row (rows 1/8/16), deterministic and not
    # slower (FORMHP-BF16-GEMV-NARROW line per shape). 1 (default) | 0 = BM 64 at every row count (the tile of before).
    FLLIPER_FORMHP_BF16_GEMV_NARROW = EnvBool(True)
    # formhp-bf16pdl-1104 (D3-2a, layers/formhp_pdl.py BF16 family + formhp_bf16_gemv.py): the BF16 GEMV waits first (clobbering griddepcontrol.wait, its
    # first weight k-tiles prefetched to L2 ahead of the wait) and hints its dependents after the main loop; the launch carries the programmatic attribute
    # after the BF16 chain self-test (FORMHP-PDL-SELFTEST BF16: captured + poisoned, bitwise vs plain) and the tile's grading. Read by formhp_pdl via
    # os.environ like FLLIPER_FORMHP_PDL_DENSE (which gates it). 1 (default) | 0 = the BF16 GEMV of before byte for byte (no wait / hint compiled in).
    FLLIPER_FORMHP_PDL_BF16 = EnvBool(True)
    # ===================================================================
    # 06.11. (builder §69-§71): switches that were read by os.environ directly, and the new ones of this round -- all default ON
    # ===================================================================
    # formhp-layerpf (formhp_layerpf.fit_enabled): the layer-prefill knee is refitted from the boot's own FORMHP-PREFILLCLOCK rounds (least squares over
    # every candidate knee); 0 = the formb227 constants.
    FLLIPER_FORMHP_LAYERPF_FIT = EnvBool(True)
    # formhp-dqhsoft-1106 (formhp_dqh_funds.soft_on): a held DQH head with a FREE seat is priced again after one decode round (soft time), not after 16
    # passes; 0 = the 16-pass bound only.
    FLLIPER_FORMHP_DQH_SEAT_SOFT = EnvBool(True)
    # §69 (formhp_round_run_sched.full_hold_on): with every seat taken a waiting-set change / the 0.5 s re-ask ends no C++ RUN (the pass can admit nothing;
    # its seat-independent work runs as a held round inside the RUN); 0 = the §28b rule as before.
    FLLIPER_FORMHP_CXXRUN_FULL_HOLD = EnvBool(True)
    # formhp-seatbundle-1108 Fix 1 (run-endet-nicht-buendel-1108.md; 230v7m: the RUN held 7.5 s with 4 -> 1 rows of 6 and 5-10 queued, full_held_rounds
    # 0 -> 354, full_skipped 2 -- ``_seat_free`` read the RUN-start batch ``sched.running_batch`` (6/6), the composition after a leave is ``st.batch``): the seat is
    # counted on the RUN's composition and only at EVENTS -- RUN start, a leave switch taken, an arrival -- and a free seat with a queue makes ONE seat ask (the existing
    # new_request end); between events nothing runs per round for the seat (no seat read, no DQH held pass, no memo compare). 0 = the per-round seat read as before.
    FLLIPER_FORMHP_CXXRUN_SEAT_EVENTS = EnvBool(True)
    # review A-1 (review-seatbundle-outofrun-1108.md): a refused queue beside a free seat inside a RUN is asked again at its LANDING -- the producer thread of a
    # store read's end / a turn-end copy's ack rings the RUN's armed boundary request (formhp_round_run_sched.note_landing); nothing per round. 0 = the queue waits
    # for the next leave / arrival / the grant end (<= 64 rounds).
    FLLIPER_FORMHP_CXXRUN_LAND_EVENTS = EnvBool(True)
    # formhp-zulassung-1109 F1 (zulassung-freie-sitze-1109.md D1; vLLM v1 update_from_output frees finished requests before the next schedule()): the RUN end takes the rows that
    # finished in the RUN out of the batch that becomes the scheduler's running batch (``filter_batch`` + the full-flag clear, site "end") BEFORE the admission pass -- the
    # pass sees the freed seats and seats the head in the SAME pass (prefill-first). The filtering is the one ``update_running_batch`` ran right after the pass; it moves, 0 extra
    # work. 0 = the rows leave in update_running_batch after the pass, as before.
    FLLIPER_FORMHP_END_DROP_DEAD = EnvBool(True)
    # formhp-zulassung-1109 F2: the end of a seat MAP job (formhp_seats, the map thread) rings the landing bell of a RUN whose seats it read as full while a map was in flight
    # (formhp_round_run_sched.note_landing("seats")); nothing per round. 0 = such a RUN waits for the next leave / arrival / grant end / the 30 s hard limit.
    FLLIPER_FORMHP_SEATS_BELL = EnvBool(True)
    # qwen-sitzraum-1223: while a request waits for a seat the memory manager refused, the seat is asked for again at the latest after so many seconds; 0 = at events only, as before
    FLLIPER_FORMHP_SEAT_REASK_S = EnvFloat(1.0)
    # qwen-1224 (formhp_seats.SeatRuntime._next_page_mib): a seat pair opens only where the smallest prompt pass behind it still fits over the hard line, or makes that room as well (the Qwen's start 15c: 221 MiB
    # were left). 0 = the pair alone has to fit, as before
    FLLIPER_FORMHP_SEAT_NEXT_PASS = EnvBool(True)
    # qwen-1228 (formhp_seats.next_pair_mib): the pages of the next seat are left free by the experts only while a request waits for one. 1 = always, as before: one conversation held the place of two more
    FLLIPER_FORMHP_SEAT_AHEAD = EnvBool(False)
    # nemochonk-1223 FORMHP-QUEUE-WAIT (formhp_queue_wait): seconds beside a free seat from which on a waiting request's reasons are written, one line a case; 0 = off. Log only.
    FLLIPER_FORMHP_QUEUE_WAIT_S = EnvFloat(1.0)
    # §82 (230ef: DQH evaluated 1533 passes in 378 s, held 1; ~1350 admitted nobody and each ended a RUN, ~36 ms idle): a free seat whose last pass admitted nobody
    # ends no RUN again for the SAME situation (waiting signature + the room gate's state key unchanged) until it changes or the MEASURED cap runs out
    # (formhp_round_run_sched.memo_cap_s: 8 x the median gap after which memos' keys changed). Default ON; 0 = a free seat asks every round (§42).
    FLLIPER_FORMHP_CXXRUN_REFUSAL_MEMO = EnvBool(True)
    # formhp-startrefused-1110: a RUN restart after a pass that admitted nobody (same waiting queue, same running rows) makes no seat event; 0 = as before (every start asks)
    FLLIPER_FORMHP_START_REFUSED_HOLD = EnvBool(True)
    # formhp-kvfree-1110 FORMHP-KVFREE (free KV room always, made beside the decode in advance): a keeper tops the free KV rows up to
    # chunked_prefill_size + MARGIN (budgeted P0E walk, held round / idle iteration of the scheduler thread, no side thread); 0 = off
    FLLIPER_FORMHP_KVFREE = EnvBool(True)
    FLLIPER_FORMHP_KVFREE_MARGIN_TOKENS = EnvInt(8192)
    # scheduler-thread ms one keeper walk may spend (the first leaf of a walk always runs)
    FLLIPER_FORMHP_KVFREE_BUDGET_MS = EnvFloat(5.0)
    # at most one keeper step per this many ms (one available_size() compare when the room is there)
    FLLIPER_FORMHP_KVFREE_EVERY_MS = EnvFloat(50.0)
    # the 64-round grant cap of a RUN while requests wait (formhp_df_run.STOCK_FLOOR): OFF by default -- a RUN ends per event, not on a round count; 1 = the former cap
    FLLIPER_FORMHP_STOCK_FLOOR_WAITING = EnvBool(False)
    # formhp-admitready-1110: a waiting head whose prefix sits in L2/L3 is loaded back BESIDE the running decode (the held
    # round of a C++ RUN starts the load, the ack ends the wait) and is admitted only when the prefix is resident; 0 = the admission pass loads it as before
    FLLIPER_FORMHP_PRELOAD = EnvBool(True)
    # tokens of free KV the preload leaves alone (the next RUN's decode reservation); a preload that would eat into it is not started
    FLLIPER_FORMHP_PRELOAD_MARGIN_TOKENS = EnvInt(8192)
    # a preload that has not landed after this many seconds hands the head back to the admission pass (counted)
    FLLIPER_FORMHP_PRELOAD_MAX_S = EnvFloat(30.0)
    # §69 (formhp_round_run_sched.full_reeval_s): the slow safety end of such a RUN, in seconds (the pass's room levers run on passes); 0 = none.
    FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_S = EnvFloat(3.0)
    # §72 (formhp_round_run_sched.full_reeval_hard_s): with every seat taken the RUN ends for a pass at the latest this long after the hold began, whatever
    # the room gate's state key says (the soft FULL_REEVAL_S interval re-arms while the key is unchanged); 0 = no hard bound.
    FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_HARD_S = EnvFloat(30.0)
    # §70 (formhp_layer_slots.window_guard_vs_greedy): the window objective's refusal guard compares against the lookup greedy (cold-minimal for these
    # bytes), not only the uniform counts; 0 = the formhp-pffp4decode-1030 guard as it was.
    FLLIPER_FORMHP_LAYERSLOTS_GUARD_GREEDY = EnvBool(True)
    # §70: how much colder (RELATIVE to the lookup greedy's cold share) a window plan may be and still stand -- named in the plan lines, never silent.
    FLLIPER_FORMHP_LAYERSLOTS_WINDOW_COLD_TOL = EnvFloat(0.05)
    # F3 (hostslots-flach-1106, plan-1106 item 2): the plan prices the victims of the chunk room's lend -- the host's coldest experts the
    # room's HEAT-LADDER takes (``formhp_layer_slots.lend_targets`` / ``lend_loss``) -- in the host/peer split, with the lend size learned from
    # the FORMHP-TIER-COST store (the measured lends of earlier boots on the same model / cards / CPU key, median) and no history = no
    # lend assumed (the plan as before, named). Default ON; 0 = the plan as before, bit for bit (A/B).
    FLLIPER_FORMHP_LEND_AWARE = EnvBool(True)
    # Optional first-boot assumption (percent of the host's expert rows lent), only when the store has no lend history for the key; 0 = none
    # (the model's only constant, empty by default).
    FLLIPER_FORMHP_LEND_ASSUME_PCT = EnvFloat(0.0)


envs = Envs()
EnvField._allow_set_name = False


def _print_deprecated_env(old_name: str, new_name: Optional[str] = None):
    if old_name in os.environ:
        if new_name is None:
            warnings.warn(f"Environment variable {old_name} has been deprecated.")
        else:
            warnings.warn(
                f"Environment variable {old_name} will be deprecated, please use {new_name} instead"
            )
            os.environ[new_name] = os.environ[old_name]


def _warn_deprecated_env_to_cli_flag(env_name: str, suggestion: str):
    """Warn when a deprecated environment variable is used.

    This is for env vars that are deprecated in favor of CLI flags.
    """
    if env_name in os.environ:
        warnings.warn(f"Environment variable {env_name} is deprecated. {suggestion}")


def _convert_SGL_to_FLLIPER():
    _print_deprecated_env("FLLIPER_GC_LOG", "FLLIPER_LOG_GC")
    _print_deprecated_env(
        "FLLIPER_CUTEDSL_MOE_NVFP4_DISPATCH", "FLLIPER_MOE_NVFP4_DISPATCH"
    )
    _print_deprecated_env(
        "SGL_DISABLE_TP_MEMORY_INBALANCE_CHECK",
        "FLLIPER_ENABLE_TP_MEMORY_INBALANCE_CHECK",
    )
    _print_deprecated_env("FLLIPER_PER_TOKEN_GROUP_QUANT_8BIT_V2")
    _print_deprecated_env("FLLIPER_OPT_SWA_EVICT_DROP_PAGE_MARGIN")
    _print_deprecated_env("FLLIPER_ENABLE_THINKING", "FLLIPER_DEFAULT_THINKING")
    _print_deprecated_env("FLLIPER_REASONING_EFFORT", "FLLIPER_DSV4_REASONING_EFFORT")
    _print_deprecated_env(
        "FLLIPER_USE_JIT_ALL_REDUCE", "FLLIPER_OPT_USE_CUSTOM_ALL_REDUCE_V2"
    )
    _deprecated_ms_to_s = {
        "FLLIPER_QUEUED_TIMEOUT_MS": "FLLIPER_REQ_WAITING_TIMEOUT",
        "FLLIPER_FORWARD_TIMEOUT_MS": "FLLIPER_REQ_RUNNING_TIMEOUT",
    }
    for old_name, new_name in _deprecated_ms_to_s.items():
        if old_name in os.environ:
            ms_val = os.environ[old_name]
            warnings.warn(
                f"Environment variable {old_name} (in ms) is deprecated, "
                f"please use {new_name} (in seconds) instead"
            )
            os.environ[new_name] = str(float(ms_val) / 1000.0)

    for key, value in os.environ.items():
        if key.startswith("SGL_"):
            new_key = key.replace("SGL_", "FLLIPER_", 1)
            warnings.warn(
                f"Environment variable {key} is deprecated, please use {new_key}"
            )
            os.environ[new_key] = value


_convert_SGL_to_FLLIPER()
_warn_deprecated_env_to_cli_flag(
    "FLLIPER_ENABLE_GRPC",
    "Please use '--grpc-port' to enable the native gRPC server.",
)
_warn_deprecated_env_to_cli_flag(
    "FLLIPER_SCHEDULER_DECREASE_PREFILL_IDLE",
    "Please use '--enable-prefill-delayer' instead.",
)
_warn_deprecated_env_to_cli_flag(
    "FLLIPER_PREFILL_DELAYER_MAX_DELAY_PASSES",
    "Please use '--prefill-delayer-max-delay-passes' instead.",
)
_warn_deprecated_env_to_cli_flag(
    "FLLIPER_PREFILL_DELAYER_TOKEN_USAGE_LOW_WATERMARK",
    "Please use '--prefill-delayer-token-usage-low-watermark' instead.",
)
_warn_deprecated_env_to_cli_flag(
    "FLLIPER_DFLASH_PREFILL_REFILL_TARGET",
    "DFlash now auto-enables the min-free-slots delay; unset this env. To "
    "override the threshold, use '--min-free-slots-delay'.",
)
# the round-4 seam knobs. These notices are load-bearing in a way the
# ones above are not, and the mechanism is worth stating because it looks
# self-inflicted otherwise. This module is imported long before ServerArgs
# runs __post_init__, so a key found HERE was written by a human or a boot
# script -- the value a flag publishes arrives later and is never warned
# about. That is the intended asymmetry: the flag is the surface, the env is
# an internal propagation detail this process writes from its own argv.
_warn_deprecated_env_to_cli_flag(
    "FLLIPER_SEAM_SHRINK",
    "Please use '--seam-shrink' instead.",
)
_warn_deprecated_env_to_cli_flag(
    "FLLIPER_SEAM_SHRINK_PREARM_QUIESCE",
    "Please use '--seam-shrink-prearm-quiesce' instead.",
)
_warn_deprecated_env_to_cli_flag(
    "FLLIPER_SEAM_SHRINK_DEFER_GROW",
    "Please use '--seam-shrink-defer-grow' instead.",
)
_warn_deprecated_env_to_cli_flag(
    "FLLIPER_SEAM_SHRINK_GROW_DEBT_ROUNDS",
    "Please use '--seam-shrink-grow-debt-rounds' instead.",
)
_warn_deprecated_env_to_cli_flag(
    "FLLIPER_FLIP_SEAM_DRAIN_BUDGET_MS",
    "Please use '--flip-seam-drain-budget-ms' instead.",
)
_warn_deprecated_env_to_cli_flag(
    "FLLIPER_HICACHE_READ_BUFFERS",
    "Please use '--hicache-read-buffers' instead.",
)

# Import cuda_coredump to trigger auto-injection of CUDA env vars
# when FLLIPER_CUDA_COREDUMP=1. Best-effort; for strict guarantees,
# set CUDA_* env vars in the shell before launching Python.
import flliper.srt.debug_utils.cuda_coredump  # noqa: F401, E402  # isort: skip


def example_with_exit_stack():
    # Use this style of context manager in unit test
    exit_stack = ExitStack()
    exit_stack.enter_context(envs.FLLIPER_TEST_RETRACT.override(False))
    assert envs.FLLIPER_TEST_RETRACT.get() is False
    exit_stack.close()
    assert envs.FLLIPER_TEST_RETRACT.get() is None


def example_with_subprocess():
    command = ["python", "-c", "import os; print(os.getenv('FLLIPER_TEST_RETRACT'))"]
    with envs.FLLIPER_TEST_RETRACT.override(True):
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        process.wait()
        output = process.stdout.read().decode("utf-8").strip()
        assert output == "True"

    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    output = process.stdout.read().decode("utf-8").strip()
    assert output == "None"


def example_with_implicit_bool_avoidance():
    @contextmanager
    def assert_throws(message_matcher: str):
        try:
            yield
        except Exception as e:
            assert message_matcher in str(e), f"{e=}"
            print(f"assert_throws find expected error: {e}")
            return
        raise AssertionError("assert_throws do not see exceptions")

    with assert_throws("Please use `envs.YOUR_FLAG.get()` instead of `envs.YOUR_FLAG`"):
        if envs.FLLIPER_TEST_RETRACT:
            pass

    with assert_throws("Please use `envs.YOUR_FLAG.get()` instead of `envs.YOUR_FLAG`"):
        if (1 != 1) or envs.FLLIPER_TEST_RETRACT:
            pass

    with assert_throws("Please use `envs.YOUR_FLAG.get()` instead of `envs.YOUR_FLAG`"):
        if envs.FLLIPER_TEST_RETRACT or (1 == 1):
            pass


def examples():
    # Example usage for envs
    envs.FLLIPER_TEST_RETRACT.clear()
    assert envs.FLLIPER_TEST_RETRACT.get() is False

    envs.FLLIPER_TEST_RETRACT.set(None)
    assert envs.FLLIPER_TEST_RETRACT.is_set() and envs.FLLIPER_TEST_RETRACT.get() is None

    envs.FLLIPER_TEST_RETRACT.clear()
    assert not envs.FLLIPER_TEST_RETRACT.is_set()

    envs.FLLIPER_TEST_RETRACT.set(True)
    assert envs.FLLIPER_TEST_RETRACT.get() is True

    with envs.FLLIPER_TEST_RETRACT.override(None):
        assert (
            envs.FLLIPER_TEST_RETRACT.is_set() and envs.FLLIPER_TEST_RETRACT.get() is None
        )

    assert envs.FLLIPER_TEST_RETRACT.get() is True

    envs.FLLIPER_TEST_RETRACT.set(None)
    with envs.FLLIPER_TEST_RETRACT.override(True):
        assert envs.FLLIPER_TEST_RETRACT.get() is True

    assert envs.FLLIPER_TEST_RETRACT.is_set() and envs.FLLIPER_TEST_RETRACT.get() is None

    example_with_exit_stack()
    example_with_subprocess()
    example_with_implicit_bool_avoidance()


if __name__ == "__main__":
    examples()
