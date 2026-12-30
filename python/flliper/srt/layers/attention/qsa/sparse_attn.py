"""Validated sparse GQA operators migrated from the QSA reference branch."""

import logging
import os
from typing import Optional

import torch
import triton
import triton.language as tl

from flliper.srt.layers.attention.qsa.oob_door import SRC_PACK, SRC_PACK_INT8, note_bad

logger = logging.getLogger(__name__)

_H20_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (1024, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
]
_L20_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (128, (64, 4, 2)),
    (512, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
]


def _get_best_config(total_q: int):
    table = _H20_CONFIGS if "H20" in torch.cuda.get_device_name(0) else _L20_CONFIGS
    return next(cfg for limit, cfg in table if total_q <= limit)


# fnFL2 H58: the table above is keyed on the device NAME -- H20, else L20 --
# so the rig's RTX 3080 (sm86) and RTX 5090 (sm120) both take the L20 row,
# and above 512 query rows (every P prefix chunk) that is (BLOCK_N 16,
# 1 warp, 2 stages). Compiled for head_dim 256 (Triton cache, cuobjdump) that
# build holds REG 255 with STACK 1104-1120 B per thread on sm86 and 992-1000 B
# on sm120 -- a spilling kernel -- in 16.4 KB of shared memory per 32-thread
# CTA: 5 CTAs = 5 of 48 warp slots per SM on both cards. The same kernel at
# (32, 8, 2), the table's own <=32-row entry, does not spill: REG 211-226 /
# STACK 0 on sm86 (1 CTA = 8 warps per SM), REG 111 / STACK 0 on sm120
# (2 CTAs). On the P stages the rows path of a 16k prefix chunk costs 428-435
# ms per full-attention layer on the 3080s against 57 ms on the 5090 (x162
# ATTN-TIMING-PREFILL, x136 FWD-TIMING-PREFILL alike), 7.5x, while the
# prefix-free prefill kernel of the same backend is 3.3x apart. This override
# makes the launch an A/B at the metal, per arch, without touching the
# default: FLLIPER_FORCE_QSA_ROWS_CONFIG, grammar
#   [smXX:]LIMIT=BLOCK_N/WARPS/STAGES[,LIMIT=...][;[smYY:]...]
# LIMIT is the largest total_q the entry serves ("inf" closes a group);
# e.g. "sm86:inf=32/8/2" moves only the 3080 stages to the spill-free build.
def parse_rows_config(raw: str, arch: int):
    """The (limit, (block_n, warps, stages)) table the override names for
    ``arch`` (e.g. 86, 120), or None when it names none for this arch."""
    chosen = None
    for group in (g.strip() for g in str(raw or "").split(";")):
        if not group:
            continue
        target = None
        if group.startswith("sm") and ":" in group:
            head, group = group.split(":", 1)
            target = int(head[2:])
        if target is not None and target != int(arch):
            continue
        table = []
        for entry in (e.strip() for e in group.split(",")):
            if not entry:
                continue
            limit_s, cfg_s = entry.split("=", 1)
            block_n, warps, stages = (int(x) for x in cfg_s.split("/"))
            if block_n < 16 or block_n & (block_n - 1):
                raise ValueError(f"QSA rows config {entry!r}: BLOCK_N must be a power of two >= 16")
            if warps not in (1, 2, 4, 8, 16) or stages < 1:
                raise ValueError(f"QSA rows config {entry!r}: warps in 1/2/4/8/16, stages >= 1")
            limit = float("inf") if limit_s.strip() == "inf" else int(limit_s)
            table.append((limit, (block_n, warps, stages)))
        if not table or table[-1][0] != float("inf"):
            raise ValueError(f"QSA rows config group {group!r} must end with an 'inf=' entry")
        # an arch-specific group wins over a generic one, whatever the order
        if chosen is None or target is not None:
            chosen = table
    return chosen


_ROWS_CONFIG_CACHE: dict = {}

# H101 (rc9p, 26.09.): the L20 row above 512 query rows, (16, 1, 2), is a
# SPILLING build on sm120, and since the CUDA-13 image (rc2.1d, 8f1db7a6e5,
# PTX 9.0) a much bigger one: the container's Triton cache holds the D build
# (fp8 exp2 decode, USE_COUNTS=False) at REG 128 / STACK 2320 B per thread
# (cuobjdump -res-usage, entry SEVCQXIANJ...; the same source under PTX 8.8
# was REG 255 / STACK 992 B). The driver backs the stack for every resident
# thread: 2320 B x 170 SM x 1536 = 578 MiB (agent09252021, the next
# PDFLIP-SLEEP-LMEM: 'lmem 578->0 MiB ... NVML -580 MiB measured'), against the
# 1024 B = 255 MiB the context holds. The FIRST launch of that form on a rank
# grows the reservation inside cuLaunchKernel -- rc9p D-TP0 died there
# ('Triton Error [CUDA]: out of memory', X-direct extend of 3585 rows on a
# 23744-token prefix, 22 min into the boot), with no planner post for it.
# Group P never met it: its arm sets FLLIPER_FORCE_QSA_ROWS_CONFIG=inf=64/8/2
# (NF_ENV_P_FORM), group D had no such line and kept the table.
# The sm120 default therefore replaces ONLY that entry with the build P runs
# for its 16k chunks: (64, 8, 2) is REG 152 / STACK 0 on sm120 under PTX 9.0
# (UZIGNZUEW4..., the very D build, fp8 exp2, USE_COUNTS=False) and REG
# 111-152 / STACK 0 under PTX 8.8. Every band up to 512 rows (decode, verify,
# short extends) keeps its build, so their SASS is unchanged. sm86 keeps the
# table (its D ranks do not attend under Form A; its P ranks run the arm's
# override). An env table for this arch still wins over this default.
_SM120_ROWS_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (128, (64, 4, 2)),
    (512, (32, 4, 2)),
    (float("inf"), (64, 8, 2)),
]
_ARCH_ROWS_DEFAULTS = {120: _SM120_ROWS_CONFIGS}


def _device_arch() -> int:
    """sm number of the current device (e.g. 86, 120); torch caches the
    device properties, so this is a dictionary read per launch."""
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


def rows_table_for_arch(arch: int):
    """The rows kernel's default (limit, (block_n, warps, stages)) table for
    ``arch`` when no env override names it: H101's spill-free sm120 table, else
    ``None`` (= the device-name keyed H20/L20 table of ``_get_best_config``)."""
    return _ARCH_ROWS_DEFAULTS.get(int(arch))


_ROWS_PIN = {"cfg": None}


def pin_rows_config(cfg) -> None:
    """formhp-attnsel-1029: one (block_n, warps, stages) for EVERY rows launch, whatever its row count (None = the table
    again). BLOCK_N sets the online-softmax block order and the warps the reduction tree of the row sums, so only a pinned
    launch gives a query row the same bits in a 16k prefill chunk and in an 8-row verify."""
    _ROWS_PIN["cfg"] = None if cfg is None else tuple(int(x) for x in cfg)


def rows_config_pin():
    return _ROWS_PIN["cfg"]


def _get_rows_config(total_q: int):
    """``_get_best_config`` for the rows kernel, unless
    FLLIPER_FORCE_QSA_ROWS_CONFIG names a table for this device's arch, or the
    arch has a measured spill-free default (H101, sm120)."""
    if _ROWS_PIN["cfg"] is not None:
        return _ROWS_PIN["cfg"]
    from flliper.srt.environ import envs

    raw = envs.FLLIPER_FORCE_QSA_ROWS_CONFIG.get()
    if raw:
        major, minor = torch.cuda.get_device_capability()
        key = (raw, major * 10 + minor)
        if key not in _ROWS_CONFIG_CACHE:
            _ROWS_CONFIG_CACHE[key] = parse_rows_config(raw, key[1])
        table = _ROWS_CONFIG_CACHE[key]
        if table is not None:
            return next(cfg for limit, cfg in table if total_q <= limit)
    table = rows_table_for_arch(_device_arch())
    if table is not None:
        return next(cfg for limit, cfg in table if total_q <= limit)
    return _get_best_config(total_q)


def rows_launch_forms(arch: Optional[int] = None):
    """Every distinct (block_n, warps, stages) the rows launch can pick on this
    device, each with the smallest total_q that selects it -- the set a boot
    prewarm has to load (H101). Walks the bands of the effective table."""
    return [(lower, cfg) for lower, _limit, cfg in _rows_bands(arch, distinct=True)]


def rows_launch_forms_of(sig: dict, arch: Optional[int] = None, sms: Optional[int] = None):
    """:func:`rows_launch_forms` for one signature. The int8 kernel has TWO builds a form: several programs share a row's keys while the call has few rows, one takes them all from some number of rows on
    (:func:`rows_splits`) -- and that number may lie inside a band. v100-1224: until then the warm-up loaded a band's first build alone; a prompt of 340 to 512 rows (the 95B; 170 to 512 the Qwen, two K/V
    heads) met the other one cold."""
    geo = sig.get("kv_int8")
    if geo is None:
        return rows_launch_forms(arch)
    if sms is None:
        sms = _sms(sig["k_pool"].device)
    out, seen = [], set()
    for lower, limit, cfg in _rows_bands(arch, distinct=False):
        several = lambda q: rows_splits(int(q), int(geo.kv_heads), int(sig["k"]), int(cfg[0]), int(sms)) > 1  # noqa: E731, B023
        points = [lower]
        if several(lower):
            q = max(int(lower), -(-SPLIT_BLOCKS_PER_SM * max(1, int(sms)) // max(1, int(geo.kv_heads))))      # from here on a row has one program
            if q <= limit and not several(q):
                points.append(q)
        for q in points:
            build = (cfg, several(q))
            if build not in seen:
                seen.add(build)
                out.append((q, cfg))
    return out


def _rows_bands(arch: Optional[int], distinct: bool):
    """(the smallest total_q, the largest, (block_n, warps, stages)) of every band of the effective table; ``distinct``: the first band of each form alone."""
    if arch is None:
        major, minor = torch.cuda.get_device_capability()
        arch = major * 10 + minor
    from flliper.srt.environ import envs

    raw = envs.FLLIPER_FORCE_QSA_ROWS_CONFIG.get()
    table = parse_rows_config(raw, arch) if raw else None
    if table is None:
        table = rows_table_for_arch(arch)
    if table is None:
        table = _H20_CONFIGS if "H20" in torch.cuda.get_device_name(0) else _L20_CONFIGS
    bands = []
    lower = 1
    for limit, cfg in table:
        if not distinct or cfg not in (f for _q, _l, f in bands):
            bands.append((lower, limit, cfg))
        if limit == float("inf"):
            break
        lower = int(limit) + 1
    return bands


# fnFL2 H65 (F2 of H58): the prefix-free prefill kernel (_sparse_gqa_prefill,
# every prompt's first chunk and every short prefill) takes the same L20 row:
# (16, 1, 2) above 512 rows. Offline compiled for head_dim 256 and the boot's
# top-k width 2051 that build is REG 255 (STACK 24 B sm86 / 32 B sm120) in
# 24.6 KB smem per 1-warp CTA -> 3 CTAs = 3 warps per SM on sm86 AND sm120, a
# latency-bound kernel (x166: 59 ms per layer on the 3080s, 17 on the 5090,
# ~8x above its issue bound); (32, 8, 2) is REG 80-89 / STACK 0 in 42 KB ->
# 2 CTAs = 16 warps per SM on both. FLLIPER_PDFLIP_QSA_PREFILL_CONFIG takes
# the FLLIPER_FORCE_QSA_ROWS_CONFIG grammar for this launch only; empty = table.
_PREFILL_CONFIG_CACHE: dict = {}


def _get_prefill_config(total_q: int):
    """``_get_best_config`` for the prefix-free prefill kernel, unless
    FLLIPER_PDFLIP_QSA_PREFILL_CONFIG names a table for this device's arch."""
    from flliper.srt.environ import envs

    raw = envs.FLLIPER_PDFLIP_QSA_PREFILL_CONFIG.get()
    if raw:
        major, minor = torch.cuda.get_device_capability()
        key = (raw, major * 10 + minor)
        if key not in _PREFILL_CONFIG_CACHE:
            _PREFILL_CONFIG_CACHE[key] = parse_rows_config(raw, key[1])
        table = _PREFILL_CONFIG_CACHE[key]
        if table is not None:
            return next(cfg for limit, cfg in table if total_q <= limit)
    return _get_best_config(total_q)


# fnFL2 H65: which in-kernel fp8 decode the rows kernel runs (FP8_DECODE_*,
# see the decode helpers above _sparse_attn_rows_fwd).
# FLLIPER_PDFLIP_QSA_FP8_DECODE, grammar  [smXX:]MODE[;[smYY:]MODE]  with
# MODE = exp2 | bits | ptx; an arch group wins over a generic one, whatever
# the order; an arch no group names keeps exp2 (the default -- the kernel
# then compiles to the same SASS as before H65). "ptx" needs sm80+
# (fma.rn.bf16x2) and is refused below.
FP8_DECODE_EXP2 = 0
FP8_DECODE_BITS = 1
FP8_DECODE_PTX = 2
_FP8_DECODE_MODES = {"exp2": FP8_DECODE_EXP2, "bits": FP8_DECODE_BITS, "ptx": FP8_DECODE_PTX}
_FP8_DECODE_NAMES = {v: k for k, v in _FP8_DECODE_MODES.items()}


def parse_fp8_decode(raw: str, arch: int) -> int:
    """The FP8_DECODE constexpr FLLIPER_PDFLIP_QSA_FP8_DECODE names for ``arch``
    (e.g. 86, 120); 0 (exp2) when it names none."""
    generic = chosen = None
    for group in (g.strip() for g in str(raw or "").split(";")):
        if not group:
            continue
        target = None
        if group.startswith("sm") and ":" in group:
            head, group = group.split(":", 1)
            target = int(head[2:])
        mode = group.strip().lower()
        if mode not in _FP8_DECODE_MODES:
            raise ValueError(
                f"FLLIPER_PDFLIP_QSA_FP8_DECODE group {group!r}: mode must be one of "
                f"{sorted(_FP8_DECODE_MODES)}"
            )
        if target is None:
            generic = _FP8_DECODE_MODES[mode]
        elif target == int(arch):
            chosen = _FP8_DECODE_MODES[mode]
    value = chosen if chosen is not None else generic if generic is not None else FP8_DECODE_EXP2
    if value == FP8_DECODE_PTX and int(arch) < 80:
        raise ValueError(
            f"FLLIPER_PDFLIP_QSA_FP8_DECODE={raw!r}: 'ptx' needs sm80+ "
            f"(fma.rn.bf16x2), this device is sm{int(arch)}"
        )
    return value


_FP8_DECODE_CACHE: dict = {}


def _rows_fp8_decode() -> int:
    """FP8_DECODE for this device: 0 (exp2) unless FLLIPER_PDFLIP_QSA_FP8_DECODE
    names a mode for its arch."""
    from flliper.srt.environ import envs

    raw = envs.FLLIPER_PDFLIP_QSA_FP8_DECODE.get()
    if not raw:
        return FP8_DECODE_EXP2
    major, minor = torch.cuda.get_device_capability()
    key = (raw, major * 10 + minor)
    if key not in _FP8_DECODE_CACHE:
        _FP8_DECODE_CACHE[key] = parse_fp8_decode(raw, key[1])
    return _FP8_DECODE_CACHE[key]


_ROWS_LAUNCH_SEEN: set = set()


def _note_rows_launch(total_q, block_n, warps, stages, kv_fp8, fp8_decode) -> None:
    """One QSA-ROWS-LAUNCH line per process and launch form: proof in the
    rank's own log that the arm's launch config and fp8 decode arrived
    (an env var in the launcher is not an env var in the rank)."""
    form = (block_n, warps, stages, bool(kv_fp8), int(fp8_decode))
    if form in _ROWS_LAUNCH_SEEN:
        return
    _ROWS_LAUNCH_SEEN.add(form)
    from flliper.srt.environ import envs

    try:
        major, minor = torch.cuda.get_device_capability()
        arch = f"sm{major * 10 + minor}"
    except Exception:  # noqa: BLE001 -- a log line never fails a launch
        arch = "sm?"
    logger.info(
        "QSA-ROWS-LAUNCH arch=%s kv=%s decode=%s cfg=%d/%d/%d first_total_q=%d "
        "table=%s (FLLIPER_FORCE_QSA_ROWS_CONFIG=%r FLLIPER_PDFLIP_QSA_FP8_DECODE=%r; one line "
        "per launch form)",
        arch,
        "fp8" if kv_fp8 else "16bit",
        _FP8_DECODE_NAMES.get(int(fp8_decode), str(fp8_decode)) if kv_fp8 else "-",
        block_n,
        warps,
        stages,
        int(total_q),
        _rows_table_source(),
        envs.FLLIPER_FORCE_QSA_ROWS_CONFIG.get(),
        envs.FLLIPER_PDFLIP_QSA_FP8_DECODE.get(),
    )


def _rows_table_source() -> str:
    """Which table the rows launch reads on this device: ``env`` (an override
    names this arch), ``h101-sm120`` (the spill-free arch default), else the
    device-name keyed ``h20`` / ``l20``. For the QSA-ROWS-LAUNCH line only."""
    from flliper.srt.environ import envs

    try:
        arch = _device_arch()
        raw = envs.FLLIPER_FORCE_QSA_ROWS_CONFIG.get()
        if raw and parse_rows_config(raw, arch) is not None:
            return "env"
        if rows_table_for_arch(arch) is not None:
            return f"h101-sm{arch}"
        return "h20" if "H20" in torch.cuda.get_device_name(0) else "l20"
    except Exception:  # noqa: BLE001 -- a log line never fails a launch
        return "?"


#: H101: the specializations the rows launches of this process use -- q heads /
#: head_dim / dtype, the rows width K (``sr_m`` is a constexpr, so the exact
#: width is part of the build) and the KV pool tensors (weak references: their
#: strides and dtype are build keys too). One entry per distinct key, recorded
#: at the launches the boot already makes (the target's AND the draft's decode
#: graph capture). ``done`` closes the recording after the prewarm: serving
#: launches then pay one dict read.
#:
#: H101b (fnFL2h91bb2, 26.09.): on an fp8 KV pool this record is EMPTY by the
#: time the prewarm reads it. ``MHATokenToKVPool.get_key_buffer`` returns
#: ``k_buffer[slot].view(float8_e4m3fn)`` -- a NEW tensor object per call that
#: nobody holds once the launch returns -- so the weak reference dies with it.
#: D-TP0 launched the rows kernel in its draft decode capture
#: ('QSA-ROWS-LAUNCH ... cfg=32/8/2 first_total_q=6', D-Log Z. 7646) and three
#: seconds later the prewarm wrote 'skipped: no rows launch recorded'; the P
#: stages capture no graph at all. The prewarm's primary source is therefore
#: the DERIVED signature (``register_rows_prewarm_provider`` below): every QSA
#: backend names its own specialization from its model and pool, whether or
#: not anything launched. The record stays as a second source (a 16-bit pool
#: hands out its stored tensor, whose reference lives).
_ROWS_PREWARM_SIG: dict = {"sigs": {}, "done": False}
_ROWS_PREWARM_SIG_MAX = 8


def rows_prewarm_key(*, heads, head_dim, dtype, k, k_pool, v_pool, kv_int8=None) -> tuple:
    """The build key of one rows specialization (what makes Triton compile a
    separate variant besides the launch form): q heads / head_dim / dtype, the
    rows width K, the pool dtype and both pool strides."""
    key = (
        int(heads), int(head_dim), str(dtype), int(k),
        str(k_pool.dtype), tuple(k_pool.stride()), tuple(v_pool.stride()),
    )
    # formhp-kvint8-1102: the int8 kernel is another build (the key of an fp8 / 16-bit pool is unchanged)
    return key + (("int8", int(kv_int8.kv_heads), int(kv_int8.head_dim)),) if kv_int8 is not None else key


def rows_prewarm_signature(*, heads, head_dim, dtype, k, k_pool, v_pool, source="", kv_int8=None) -> dict:
    """A prewarm signature with LIVE pool tensors (what
    ``rows_prewarm._make_inputs`` and the launch consume)."""
    return {
        "key": rows_prewarm_key(heads=heads, head_dim=head_dim, dtype=dtype, k=k,
                                k_pool=k_pool, v_pool=v_pool, kv_int8=kv_int8),
        "kv_int8": kv_int8,
        "heads": int(heads),
        "head_dim": int(head_dim),
        "dtype": dtype,
        "k": int(k),
        "k_pool": k_pool,
        "v_pool": v_pool,
        "source": source,
    }


def _note_rows_prewarm_sig(q, k_pool, v_pool, rows, kv_int8=None) -> None:
    import weakref

    try:
        sigs = _ROWS_PREWARM_SIG["sigs"]
        key = rows_prewarm_key(heads=q.shape[1], head_dim=q.shape[2], dtype=q.dtype,
                               k=rows.shape[-1], k_pool=k_pool, v_pool=v_pool, kv_int8=kv_int8)
        if key in sigs or len(sigs) >= _ROWS_PREWARM_SIG_MAX:
            return
        sigs[key] = {
            "key": key,
            "heads": key[0],
            "head_dim": key[1],
            "dtype": q.dtype,
            "k": key[3],
            "kv_int8": kv_int8,
            "k_pool": weakref.ref(k_pool),
            "v_pool": weakref.ref(v_pool),
            "source": "recorded",
        }
    except Exception:  # noqa: BLE001 -- a record never fails a launch
        pass


def rows_prewarm_signatures():
    """The recorded launch signatures (list of dicts with live pool tensors);
    entries whose pool tensors are gone are left out."""
    out = []
    for sig in list(_ROWS_PREWARM_SIG["sigs"].values()):
        k_pool, v_pool = sig["k_pool"](), sig["v_pool"]()
        if k_pool is not None and v_pool is not None:
            out.append(dict(sig, k_pool=k_pool, v_pool=v_pool))
    return out


#: H101b: the objects (QwenSparseAttnBackend instances: target, draft, draft
#: steps) that NAME the rows specialization they launch, from their model and
#: pool, without having launched anything. Weak: a registration never keeps a
#: backend alive.
_ROWS_PREWARM_PROVIDERS: list = []


def register_rows_prewarm_provider(provider) -> None:
    """Register an object with ``rows_prewarm_signatures() -> list`` (dicts
    from :func:`rows_prewarm_signature`). Never raises."""
    import weakref

    try:
        if any(ref() is provider for ref in _ROWS_PREWARM_PROVIDERS):
            return
        _ROWS_PREWARM_PROVIDERS.append(weakref.ref(provider))
    except Exception:  # noqa: BLE001 -- a registration never fails an init
        pass


def derived_rows_prewarm_signatures():
    """(signatures, errors): what every live provider names, one entry per
    build key, in registration order. A provider that names nothing (no QSA
    profile, no pool, no full-attention layer in this rank's model) is left
    out; one that raises is named in ``errors``."""
    out, seen, errors = [], set(), []
    for ref in list(_ROWS_PREWARM_PROVIDERS):
        provider = ref()
        if provider is None:
            continue
        try:
            sigs = list(provider.rows_prewarm_signatures() or ())
        except Exception as exc:  # noqa: BLE001 -- named on the prewarm line
            errors.append(f"{type(provider).__name__}: {type(exc).__name__}: {str(exc)[:120]}")
            continue
        for sig in sigs:
            if sig["key"] in seen:
                continue
            seen.add(sig["key"])
            out.append(sig)
    return out, errors


def close_rows_prewarm_recording() -> None:
    _ROWS_PREWARM_SIG["done"] = True


@triton.jit
def _sparse_gqa_prefill(
    q,
    k,
    v,
    out,
    indices,
    cu_seqlens,
    scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    seq_start = tl.load(cu_seqlens + batch).to(tl.int64)
    seq_end = tl.load(cu_seqlens + batch + 1).to(tl.int64)
    query_relative = tl.program_id(0).to(tl.int64)
    query = seq_start + query_relative
    if query >= seq_end:
        return

    row_topk = tl.minimum(topk, query_relative + 1)
    row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    head_start = group * GROUP_SIZE
    q_values = tl.load(
        q
        + query * sq_m
        + (head_start + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + seq_start * sk_n + group * sk_h
    v_base = v + seq_start * sv_n + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
        # formhp-qsa-ckbound-1102: a top-k position at or past the sequence's own length is no row of it (the rows path masks
        # the same way: qwen_sparse_attn_backend._logical_to_physical_graph); unmasked it reads past the packed K/V.
        valid = (token >= 0) & (token < seq_end - seq_start)
        keys = tl.load(
            k_base + token[None, :] * sk_n + offs_d[:, None] * sk_d,
            mask=valid[None, :],
            other=0.0,
        )
        values = tl.load(
            v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
        )
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.math.exp2(scores - next_max[:, None])
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    output = accumulator / normalizer[:, None]
    tl.store(
        out
        + query * so_m
        + (head_start + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


def sparse_gqa_fwd_interface_triton(q, k, v, max_seqlen_k, indices, cu_seqlens, scale):
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_prefill_config(total_q)
    out = torch.empty_like(q)
    _sparse_gqa_prefill[(max_seqlen_k, (cu_seqlens.shape[0] - 1) * num_kv_heads)](
        q,
        k,
        v,
        out,
        indices,
        cu_seqlens,
        scale,
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _sparse_gqa_chunk_prefill(
    q,
    k,
    v,
    out,
    indices,
    cu_q,
    cu_k,
    kv_lens,
    scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    query_relative = tl.program_id(0).to(tl.int64)
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    q_start = tl.load(cu_q + batch)
    q_end = tl.load(cu_q + batch + 1)
    query = (q_start + query_relative).to(tl.int64)
    if query >= q_end:
        return
    k_start = tl.load(cu_k + batch).to(tl.int64)
    kv_len = tl.load(kv_lens + batch).to(tl.int64)
    visible = query_relative + kv_len - (q_end - q_start) + 1
    row_topk = tl.minimum(topk, visible)
    row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_values = tl.load(
        q
        + query * sq_m
        + (group * GROUP_SIZE + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + k_start * sk_n + group * sk_h
    v_base = v + k_start * sv_n + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
        # formhp-qsa-ckbound-1102: 230z5/230z6 Xid 13 (gpucore.717/.726/.833, all in this kernel): a top-k position >= kv_len
        # read past the sequence's K/V -- on the streamed pool's per-sequence staging buffer (exactly kv_len rows) that is
        # unmapped memory. Same rule as the rows path (_logical_to_physical_graph): position >= the sequence length = no row.
        valid = (token >= 0) & (token < kv_len)
        keys = tl.load(
            k_base + token[None, :] * sk_n + offs_d[:, None] * sk_d,
            mask=valid[None, :],
            other=0.0,
        )
        values = tl.load(
            v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
        )
        # The chunk-prefill K/V tensors are gathered from the KV pool and can
        # therefore carry the FP8 storage dtype, which Triton's dot rejects
        # (`Unsupported rhs dtype fp8e4nv`). Convert to Q's dtype; the QSA
        # backend writes the pool without per-tensor k/v scales, so this is a
        # plain cast (no-op for BF16 pools).
        keys = keys.to(q_values.dtype)
        values = values.to(q_values.dtype)
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        # formhp-kvstream-ckguard-1102: the rows kernel's guards (_sparse_attn_rows_fwd), verbatim. Since formhp-kvstream-1102 every streamed
        # prefix extend runs THIS kernel where the resident pool ran the rows kernel; a tile without a valid key left next_max at -inf and
        # exp2(-inf - -inf) = NaN poisoned the whole row (a row without any key: 0 / 0), where the rows kernel skips the tile / gives 0.
        # Bit-neutral for every row whose first tile holds a key (alpha 1 instead of 0 multiplies the all-zero accumulator / normalizer).
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        next_max = tl.where(next_max == -float("inf"), max_value, next_max)
        alpha = tl.where(
            max_value == -float("inf"), 1.0, tl.math.exp2(max_value - next_max)
        )
        probabilities = tl.where(
            next_max[:, None] == -float("inf"),
            0.0,
            tl.math.exp2(scores - next_max[:, None]),
        )
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    safe_norm = tl.where(normalizer > 0, normalizer, 1.0)
    output = accumulator / safe_norm[:, None]
    tl.store(
        out
        + query * so_m
        + (group * GROUP_SIZE + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


def sparse_gqa_fwd_interface_triton_ck(q, k, v, indices, cu_q, cu_k, kv_lens, scale, max_q=None):
    """``max_q`` (formhp-attncompact-always-1103 P5): the longest query run of ``cu_q`` when the caller knows it on the host (the staged extend: one sequence,
    ``m`` rows) -- the grid height without the ``.item()`` device read (a host wait); None reads it from ``cu_q`` as before. Same grid, same kernel = bit-identical."""
    k, v = k.contiguous(), v.contiguous()
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    if max_q is None:
        max_q = int((cu_q[1:] - cu_q[:-1]).max().item())
    max_q = int(max_q)
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    out = torch.empty_like(q)
    _sparse_gqa_chunk_prefill[(max_q, (cu_q.shape[0] - 1) * num_kv_heads)](
        q,
        k,
        v,
        out,
        indices,
        cu_q,
        cu_k,
        kv_lens,
        scale,
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _fa2_valid_counts(
    seq_lens,
    indices,
    counts,
    topk: tl.constexpr,
    stride_i: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_TOPK)
    length = tl.load(seq_lens + row)
    positions = tl.load(
        indices + row * stride_i + cols,
        mask=cols < topk,
        other=-1,
    )
    valid = (positions >= 0) & (positions < length)
    tl.store(counts + row, tl.sum(valid.to(tl.int32), axis=0))


@triton.jit
def _fa2_prefix_sum(counts, cu_k, batch, BLOCK_B: tl.constexpr):
    rows = tl.arange(0, BLOCK_B)
    valid_rows = rows < batch
    row_counts = tl.load(counts + rows, mask=valid_rows, other=0)
    tl.store(cu_k, 0)
    tl.store(cu_k + rows + 1, tl.cumsum(row_counts, 0), mask=valid_rows)


def qwen_sparse_fa2_cu_seqlens_triton(
    seq_lens, indices, counts, cu_k, batch, topk, block_b: Optional[int] = None
):
    block_b = block_b or triton.next_power_of_2(batch)
    # One request per program: Triton caps a tile at 1M elements,
    # which [next_pow2(topk), next_pow2(batch)] exceeds at topk=2051, batch=512.
    _fa2_valid_counts[(batch,)](
        seq_lens,
        indices,
        counts,
        topk,
        indices.stride(0),
        BLOCK_TOPK=triton.next_power_of_2(topk),
        num_warps=8,
    )
    # Prefix sum is only over the batch dimension and remains a small 1-D
    # tensor, including during CUDA graph capture.
    _fa2_prefix_sum[(1,)](
        counts,
        cu_k,
        batch,
        BLOCK_B=block_b,
        num_warps=8,
    )


@triton.jit
def _compact_kv(
    k,
    v,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    cu_k,
    out_k,
    out_v,
    page_table,
    n_blocks,  # formhp-xid-door-1111: the length of page_table (the range check of the slot -> block step)
    oob_ptr,  # formhp-xid-door-1111: the device word of lanes the range check refused (qsa/oob_door.py)
    topk: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    req_stride: tl.constexpr,
    idx_stride: tl.constexpr,
    pad_cols,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ZERO_FILL: tl.constexpr,
    KV_FP8: tl.constexpr = False,
    RAW: tl.constexpr = False,
    PAGE_SHIFT: tl.constexpr = 0,
):
    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
    dims = tl.arange(0, BLOCK_D)
    length = tl.load(seq_lens + batch)
    req = tl.load(req_indices + batch)
    pack_start = tl.load(cu_k + batch)
    valid_count = tl.load(cu_k + batch + 1) - pack_start
    positions = tl.load(indices + batch * idx_stride + cols, mask=cols < topk, other=-1)
    valid = (cols < valid_count) & (positions >= 0) & (positions < length)
    slots = tl.load(
        req_to_token + req * req_stride + tl.where(valid, positions, 0),
        mask=valid,
        other=0,
    )
    # formhp-xid-door-1111 (b): a slot outside the pool (a bad out_cache_loc cell, hf6w 301059 x 64) is an UNPLACED lane: checked BEFORE any load or address is formed, for the
    # streamed pool against the residency map's length (``n_blocks`` blocks of 1 << PAGE_SHIFT cells) and, on a rank WITHOUT a KV stream (PAGE_SHIFT 0), against the pool's own
    # rows (``n_blocks`` = rows): the lane is a zero row and counted (kv head 0 only, so the count is lanes, not lanes x heads), the first case names slot / request / position
    block = slots >> PAGE_SHIFT
    in_range = (slots >= 0) & (block < n_blocks)
    note_bad(oob_ptr, valid & (~in_range), slots, req, positions, SRC_PACK + 16 * (PAGE_SHIFT == 0), 0, head == 0)
    valid = valid & in_range
    if PAGE_SHIFT > 0:
        # formhp-xqastream-1102: a STREAMED pool (FORMHP-KVSTREAM) -- `k` / `v` are the layer's resident ARENA and `page_table` its residency
        # map (block = slot >> PAGE_SHIFT -> arena page or -1), filled by the resolve that ran before this pack for exactly these lanes. The
        # pool slot becomes its arena row (page << PAGE_SHIFT | slot's cell); the lane set and the packed layout stay the resident pack's, so
        # the bytes handed to xqa are the same. A block without a page (an overflow the ring sizing rules out) is a zero row, never stale.
        page = tl.load(page_table + block, mask=valid & in_range, other=-1)
        valid = valid & in_range & (page >= 0)
        slots = (page << PAGE_SHIFT) + (slots & ((1 << PAGE_SHIFT) - 1))
    # 64-bit element offsets: slot * heads * dim exceeds int32 once the pool holds
    # more than 2^31 / (heads * dim) tokens (~4.2M for 2 x 256), which an FP8 pool
    # on one GPU does reach.
    src = slots.to(tl.int64)[:, None] * heads * dim + head * dim + dims[None, :]
    dst = (
        (pack_start + cols).to(tl.int64)[:, None] * heads * dim
        + head * dim
        + dims[None, :]
    )
    load_mask = valid[:, None] & (dims[None, :] < dim)
    if ZERO_FILL:
        # Strided (page-aligned) packing: the paged decode kernel reads whole pages,
        # so every slot in [valid_count, pad_cols) must hold zeros, never stale bytes.
        # `valid_count` here is the row's page-aligned stride, not its valid count, so
        # the store covers the full region while the load stays limited to valid rows.
        store_mask = (cols < pad_cols)[:, None] & (dims[None, :] < dim)
    else:
        store_mask = load_mask
    # Dequantize while gathering: the scratch is allocated in the query dtype, so an
    # FP8 pool is read as fp8 and stored as bf16. The QSA backend writes the pool
    # without per-tensor k/v scales (see set_kv_buffer calls in
    # qwen_sparse_attn_backend.py), so no scale is applied here either.
    out_dtype = out_k.dtype.element_ty
    # fn5d 2026-09-16 (PP=3, 3080 stage): Triton refuses fp8e4nv below sm89, so
    # an FP8 pool arrives as uint8 bytes (KV_FP8) and is decoded here -- the
    # same helper the DCP rows kernel uses (WP3b).
    if RAW:
        # formhp-xqafp8-1028: an fp8 scratch for an fp8 pool (the xqa decode reads e4m3 itself) -- the selected rows are a
        # byte copy; the zero tail is byte 0 = +0.0
        k_vals = tl.load(k + src, mask=load_mask, other=0)
        v_vals = tl.load(v + src, mask=load_mask, other=0)
    elif KV_FP8:
        k_vals = _fp8_e4m3_bytes_to_f32(tl.load(k + src, mask=load_mask, other=0)).to(out_dtype)
        v_vals = _fp8_e4m3_bytes_to_f32(tl.load(v + src, mask=load_mask, other=0)).to(out_dtype)
    else:
        k_vals = tl.load(k + src, mask=load_mask, other=0.0).to(out_dtype)
        v_vals = tl.load(v + src, mask=load_mask, other=0.0).to(out_dtype)
    tl.store(out_k + dst, k_vals, mask=store_mask)
    tl.store(out_v + dst, v_vals, mask=store_mask)


def qwen_sparse_valid_counts_triton(seq_lens, indices, counts, batch, topk):
    """Valid-count pass alone, without the packed cu_seqlens prefix sum."""
    _fa2_valid_counts[(batch,)](
        seq_lens,
        indices,
        counts,
        topk,
        indices.stride(0),
        BLOCK_TOPK=triton.next_power_of_2(topk),
        num_warps=8,
    )


@triton.jit
def _compact_kv_int8(
    k8,
    k16,
    v8,
    v16,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    cu_k,
    out_k,
    out_v,
    page_table,
    n_blocks,  # formhp-xid-door-1111: the length of page_table (the range check of the slot -> block step)
    oob_ptr,  # formhp-xid-door-1111: the device word of lanes the range check refused (qsa/oob_door.py)
    topk: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    s8_n: tl.constexpr,
    s16_n: tl.constexpr,
    req_stride: tl.constexpr,
    idx_stride: tl.constexpr,
    pad_cols,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ZERO_FILL: tl.constexpr,
    PAGE_SHIFT: tl.constexpr = 0,
):
    """formhp-kvint8-1102: ``_compact_kv`` over the packed int8 pool: the selected rows are dequantised (``code * scale``) while they are gathered
    into the 16-bit scratch (the bf16 pack path; the e4m3 byte copy does not exist for int8). Same row / zero-fill contract. ``PAGE_SHIFT`` > 0
    (formhp-xqastream-1102 composed): ``k8`` / ``k16`` / ``v8`` / ``v16`` are the layer's resident int8 ARENA and ``page_table`` its residency map --
    the same slot -> arena row translation as ``_compact_kv``; a lane whose block has no page is a zero row (the unplaced lanes were taken out of the top-k
    by qsa_topk_drop_unplaced before the valid count)."""
    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
    dims = tl.arange(0, BLOCK_D)
    length = tl.load(seq_lens + batch)
    req = tl.load(req_indices + batch)
    pack_start = tl.load(cu_k + batch)
    valid_count = tl.load(cu_k + batch + 1) - pack_start
    positions = tl.load(indices + batch * idx_stride + cols, mask=cols < topk, other=-1)
    valid = (cols < valid_count) & (positions >= 0) & (positions < length)
    slots = tl.load(req_to_token + req * req_stride + tl.where(valid, positions, 0), mask=valid, other=0).to(tl.int64)
    block = slots >> PAGE_SHIFT  # formhp-xid-door-1111 (b): checked before any load / address (streamed: the map's length; PAGE_SHIFT 0: the pool's rows), see _compact_kv
    in_range = (slots >= 0) & (block < n_blocks)
    note_bad(oob_ptr, valid & (~in_range), slots, req, positions, SRC_PACK_INT8 + 16 * (PAGE_SHIFT == 0), 0, head == 0)
    valid = valid & in_range
    if PAGE_SHIFT > 0:
        page = tl.load(page_table + block, mask=valid, other=-1).to(tl.int64)
        valid = valid & (page >= 0)
        slots = (page << PAGE_SHIFT) + (slots & ((1 << PAGE_SHIFT) - 1))
    dst = (pack_start + cols).to(tl.int64)[:, None] * heads * dim + head * dim + dims[None, :]
    load_mask = valid[:, None] & (dims[None, :] < dim)
    if ZERO_FILL:
        store_mask = (cols < pad_cols)[:, None] & (dims[None, :] < dim)
    else:
        store_mask = load_mask
    out_dtype = out_k.dtype.element_ty
    scale_base = (heads * dim) // 2
    kc = tl.load(k8 + slots[:, None] * s8_n + head * dim + dims[None, :], mask=load_mask, other=0)
    ks = tl.load(k16 + slots[:, None] * s16_n + scale_base + head * (dim // 64) + dims[None, :] // 64, mask=load_mask, other=0.0)
    vc = tl.load(v8 + slots[:, None] * s8_n + head * dim + dims[None, :], mask=load_mask, other=0)
    vs = tl.load(v16 + slots[:, None] * s16_n + scale_base + head * (dim // 64) + dims[None, :] // 64, mask=load_mask, other=0.0)
    tl.store(out_k + dst, (kc.to(tl.float32) * ks.to(tl.float32)).to(out_dtype), mask=store_mask)
    tl.store(out_v + dst, (vc.to(tl.float32) * vs.to(tl.float32)).to(out_dtype), mask=store_mask)


def _oob_word(device):
    """formhp-xid-door-1111 (b): the persistent device word the streamed packs count their out-of-range lanes into (qsa/oob_door.py)."""
    from flliper.srt.layers.attention.qsa import oob_door

    return oob_door.counter(device)


def qwen_sparse_kv_extraction_compact_triton(
    k,
    v,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    cu_k,
    out_k,
    out_v,
    batch,
    topk,
    zero_fill_cols: int = 0,
    page_table: Optional[torch.Tensor] = None,
    page_shift: int = 0,
    kv_int8=None,
):
    """Gather the selected K/V rows into ``out_k``/``out_v``.

    ``page_table`` (formhp-xqastream-1102): a streamed pool's residency map (int32, block -> arena page or -1, block = slot >> ``page_shift``);
    ``k``/``v`` are then the layer's resident arena and every selected pool slot is read at its arena row (a block without a page: a zero row).
    The resolve that makes the selected blocks resident runs before (QwenSparseAttnBackend._kvs_resolve_for_pack).

    ``zero_fill_cols`` > 0 selects the strided (page-aligned) layout used by the paged
    decode kernel: row ``b`` owns ``[cu_k[b], cu_k[b] + zero_fill_cols)`` and every slot
    past its valid rows is zero-filled. Paged kernels read whole pages and multiply the
    masked probabilities into V, so stale or uninitialized bytes there (NaN/Inf bit
    patterns) would otherwise leak into the output. ``0`` keeps the compact layout for
    the varlen fallback, whose rows are packed back-to-back.

    ``out_k``/``out_v`` may use a wider dtype than the pool (bf16 scratch for an FP8
    pool); rows are converted while gathering. An fp8 (or uint8) scratch for an FP8 pool
    is a byte copy (formhp-xqafp8-1028: the xqa decode reads the e4m3 cache itself).

    Both layouts assume the valid entries of each ``indices`` row are contiguous at
    the front (``expand_qsa_block_indices`` sorts them that way): ``valid_count`` is a
    count, not a mask, so a ``-1`` in the middle of a row would shift the packing.
    """
    if kv_int8 is not None:
        # formhp-kvint8-1102: the packed int8 pool [rows, 1, row_bytes] (uint8); dequantised into a 16-bit scratch on the way
        heads, dim = int(kv_int8.kv_heads), int(kv_int8.head_dim)
        if k.dtype != torch.uint8 or k.shape[-1] != kv_int8.row_bytes:
            raise TypeError(f"int8 compact gather: a packed uint8 [rows, 1, {kv_int8.row_bytes}] pool is required, got {tuple(k.shape)} {k.dtype}")
        if out_k.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError(f"int8 compact gather: the scratch must be 16/32-bit, got {out_k.dtype} (the e4m3 byte copy has no int8 form)")
        zero_fill = zero_fill_cols > 0
        num_cols = zero_fill_cols if zero_fill else topk
        s8 = int(k.stride(0))
        if page_table is not None and int(page_shift) <= 0:
            raise ValueError("qwen_sparse_kv_extraction_compact_triton: a residency map needs its block shift (page_shift > 0)")
        _compact_kv_int8[(batch, heads, triton.cdiv(num_cols, 16))](
            k.view(torch.int8), k.view(torch.float16), v.view(torch.int8), v.view(torch.float16),
            req_to_token, req_indices, indices, seq_lens, cu_k, out_k, out_v,
            page_table if page_table is not None else cu_k,  # unread without a map (PAGE_SHIFT 0 compiles the branch out)
            int(page_table.shape[0]) if page_table is not None else int(k.shape[0]), _oob_word(k.device),
            topk, heads, dim, s8, s8 // 2, req_to_token.stride(0), indices.stride(0), num_cols,
            BLOCK_TOPK=16, BLOCK_D=triton.next_power_of_2(dim), ZERO_FILL=zero_fill,
            PAGE_SHIFT=int(page_shift) if page_table is not None else 0, num_warps=8,
        )
        return
    _, heads, dim = k.shape
    block_topk = 16
    zero_fill = zero_fill_cols > 0
    num_cols = zero_fill_cols if zero_fill else topk
    kv_fp8 = k.dtype == torch.float8_e4m3fn
    if kv_fp8:
        # 1 byte per element either way; decoded in-kernel (fn5d, sm86 stages)
        k, v = k.view(torch.uint8), v.view(torch.uint8)
    raw = kv_fp8 and out_k.dtype in (torch.float8_e4m3fn, torch.uint8)
    if raw:
        out_k, out_v = out_k.view(torch.uint8), out_v.view(torch.uint8)
    if page_table is not None and int(page_shift) <= 0:
        raise ValueError("qwen_sparse_kv_extraction_compact_triton: a residency map needs its block shift (page_shift > 0)")
    _compact_kv[(batch, heads, triton.cdiv(num_cols, block_topk))](
        k,
        v,
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        cu_k,
        out_k,
        out_v,
        page_table if page_table is not None else cu_k,  # unread without a map (PAGE_SHIFT 0 compiles the branch out)
        int(page_table.shape[0]) if page_table is not None else int(k.shape[0]),
        _oob_word(k.device),
        topk,
        heads,
        dim,
        req_to_token.stride(0),
        indices.stride(0),
        num_cols,
        BLOCK_TOPK=block_topk,
        BLOCK_D=triton.next_power_of_2(dim),
        ZERO_FILL=zero_fill,
        KV_FP8=kv_fp8,
        RAW=raw,
        PAGE_SHIFT=int(page_shift) if page_table is not None else 0,
        num_warps=8,
    )


@triton.jit
def _fp8_e4m3_bytes_to_f32(x):
    """float8_e4m3fn stored as uint8 -> float32 by bit arithmetic. Triton
    refuses the fp8e4nv type below sm89 (the 3080 ranks, fn1w boot
    2026-09-16), so the pool bytes are loaded as uint8 and decoded here on
    every architecture alike: sign(1) exp(4, bias 7) mant(3); exp==0 is
    subnormal (2^-6 * m/8); 0x7F/0xFF (exp 15, mant 7) is NaN."""
    xi = x.to(tl.int32)
    sign = (xi >> 7) & 1
    exp = (xi >> 3) & 0xF
    man = xi & 0x7
    normal = tl.where(
        exp > 0, tl.math.exp2((exp - 7).to(tl.float32)) * (1.0 + man.to(tl.float32) / 8.0), man.to(tl.float32) / 512.0
    )
    val = tl.where(sign == 1, -normal, normal)
    nan = (exp == 15) & (man == 7)
    return tl.where(nan, float("nan"), val)


# fnFL2 H65: the rows kernel decodes EVERY selected K/V byte once per
# (query, kv head) program -- a 16k prefix chunk decodes each prefix row
# thousands of times -- and the exp2 decode above costs ~23 SASS instructions
# per element (MUFU.EX2, two I2F, FMULs, ISETP/SEL chains). Offline compiled
# (Triton 3.6, cuobjdump), it is ~95 % of the loop of every spill-free launch
# config on sm86 AND sm120 (~370 of ~390 warp instructions per key). The two
# decodes below give the SAME bits for all 254 non-NaN codes (0x80 -> +0.0
# like the exp2 decode, see below; the two NaN codes stay NaN) with far
# fewer instructions; FLLIPER_PDFLIP_QSA_FP8_DECODE picks one
# (_rows_fp8_decode, FP8_DECODE_*), default = the exp2 decode above.


@triton.jit
def _fp8_e4m3_bytes_to_f32_bits(x):
    """Same value as ``_fp8_e4m3_bytes_to_f32`` without exp2 or int->float:
    a normal code (exp field e >= 1) IS the fp32 word
    ``(e + 120) << 23 | m << 20`` = ``((x & 0x7F) << 20) + (120 << 23)``;
    for e == 0 that word is 2^-7 + m 2^-10, and ``2 f - 2^-6`` = m 2^-9 is the
    subnormal, exactly (both operands normal, no denormal arithmetic);
    0x7F/0xFF stay NaN, the sign comes last -- with the same ``-f`` as the
    exp2 decode, which Triton lowers as ``0 - f``: 0x80 is +0.0 in both
    (torch says -0.0; no dot can tell, every dot adds onto a +0 accumulator)."""
    xi = x.to(tl.int32)
    t = xi & 0x7F
    f = ((t << 20) + 0x3C000000).to(tl.float32, bitcast=True)
    f = tl.where(t < 8, f * 2.0 - 0.015625, f)
    f = tl.where(t == 0x7F, float("nan"), f)
    return tl.where(xi > 0x7F, -f, f)


@triton.jit
def _fp8_e4m3_bytes_to_bf16_ptx(x):
    """Four fp8 bytes -> four bf16 per inline-PTX instance (sm80+), the
    packed form of the same value: each byte goes to the high byte of a
    16-bit half (prmt), ``(half >> 4) & 0x07F0`` puts exp/mantissa where bf16
    keeps them (bias still 120 short), the sign bit is OR-ed back (lop3) and
    ``fma.rn.bf16x2(s, 2^120, +0.0)`` rebiases -- exact for normals and for the
    subnormals (bf16 denormal inputs, no .ftz on bf16). The +0.0 addend turns
    0x80 into +0.0, bit for bit what the exp2 decode gives (see
    _fp8_e4m3_bytes_to_f32_bits). The NaN codes (magnitude half 0x07F0) come
    out of the fma as +-480; ``set.eq`` on that half forces 0x7FC0 into them,
    so they stay NaN. 7 instructions per two elements instead of ~46."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 a<2>, m<2>, s<2>, v<2>, n<2>, k120, knan, kzero;
        mov.b32 k120, 0x7B807B80;
        mov.b32 knan, 0x07F007F0;
        mov.b32 kzero, 0;
        prmt.b32 a0, 0, $2, 0x5040;
        prmt.b32 a1, 0, $2, 0x7060;
        shr.b32 m0, a0, 4;
        shr.b32 m1, a1, 4;
        and.b32 m0, m0, 0x07F007F0;
        and.b32 m1, m1, 0x07F007F0;
        lop3.b32 s0, a0, 0x80008000, m0, 0xEA;
        lop3.b32 s1, a1, 0x80008000, m1, 0xEA;
        fma.rn.bf16x2 v0, s0, k120, kzero;
        fma.rn.bf16x2 v1, s1, k120, kzero;
        set.eq.u32.f16x2 n0, m0, knan;
        set.eq.u32.f16x2 n1, m1, knan;
        lop3.b32 $0, n0, 0x7FC07FC0, v0, 0xEA;
        lop3.b32 $1, n1, 0x7FC07FC0, v1, 0xEA;
        }
        """,
        constraints="=r,=r,r",
        args=[x],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=4,
    )


@triton.jit
def _sparse_attn_rows_fwd(
    q,
    k,
    v,
    out,
    lse,
    rows,
    scale,
    topk,
    counts,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    sl_m: tl.constexpr,
    sl_h: tl.constexpr,
    sr_m: tl.constexpr,
    sr_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_FP8: tl.constexpr,
    USE_COUNTS: tl.constexpr,
    FP8_DECODE: tl.constexpr = 0,
):
    """WP3b: sparse GQA over ABSOLUTE K/V rows, with the LSE.

    ``rows[query, :]`` are row indices straight into ``k``/``v`` (the KV pool
    as this rank stores it), ``-1`` = not attended. That is what makes one
    kernel serve every mode: prefill with a prefix, decode and the
    speculative paged modes hand it the rows they selected; under uneven DCP
    the rows are this rank's OWNED subset of the selection and the natural-log
    ``lse`` this kernel emits is what the group's LSE merge combines. A query
    whose rows are all ``-1`` (this rank owns none of its keys) gets out=0 and
    lse=-inf, which the merge weighs as exp(-inf)=0.
    """
    query = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    head_start = group * GROUP_SIZE
    q_values = tl.load(
        q + query * sq_m + (head_start + offs_h[:, None]) * sq_h + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + group * sk_h
    v_base = v + group * sv_h
    row_ptr = rows + query * sr_m
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    # Owned-row compaction (Task #42, 19.09.): under DCP every rank holds only
    # its OWN subset of a query's top-k rows (the rest are -1). Looping to
    # ``topk`` and masking the foreign lanes still runs the tile math for every
    # lane, so each rank paid the whole query x head x top-k work regardless of
    # its share -- the Ampere ranks at ~210 ms per layer against 33 ms on the
    # Blackwell rank, and the chunk waited for them. With the rows sorted so
    # the owned ones lead, ``counts[query]`` bounds the loop to the owned rows.
    if USE_COUNTS:
        limit = tl.load(counts + query).to(tl.int32)
    else:
        limit = topk
    for start in range(0, limit, BLOCK_N):
        current = start + offs_n
        row = tl.load(row_ptr + current * sr_n, mask=current < topk, other=-1).to(tl.int64)
        valid = row >= 0
        safe_row = tl.where(valid, row, 0)
        keys_raw = tl.load(
            k_base + safe_row[None, :] * sk_n + offs_d[:, None] * sk_d,
            mask=valid[None, :],
            other=0,
        )
        values_raw = tl.load(
            v_base + safe_row[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=valid[:, None],
            other=0,
        )
        if KV_FP8:
            if FP8_DECODE == 2:
                keys = _fp8_e4m3_bytes_to_bf16_ptx(keys_raw).to(q_values.dtype)
                values = _fp8_e4m3_bytes_to_bf16_ptx(values_raw).to(q_values.dtype)
            elif FP8_DECODE == 1:
                keys = _fp8_e4m3_bytes_to_f32_bits(keys_raw).to(q_values.dtype)
                values = _fp8_e4m3_bytes_to_f32_bits(values_raw).to(q_values.dtype)
            else:
                keys = _fp8_e4m3_bytes_to_f32(keys_raw).to(q_values.dtype)
                values = _fp8_e4m3_bytes_to_f32(values_raw).to(q_values.dtype)
        else:
            keys = keys_raw.to(q_values.dtype)
            values = values_raw.to(q_values.dtype)
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        # A block with no valid key leaves next_max at -inf; exp2(-inf - -inf)
        # is nan, so the running max is only moved by finite scores.
        next_max = tl.where(next_max == -float("inf"), max_value, next_max)
        alpha = tl.where(
            max_value == -float("inf"), 1.0, tl.math.exp2(max_value - next_max)
        )
        probabilities = tl.where(
            next_max[:, None] == -float("inf"),
            0.0,
            tl.math.exp2(scores - next_max[:, None]),
        )
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    has_keys = normalizer > 0
    safe_norm = tl.where(has_keys, normalizer, 1.0)
    output = accumulator / safe_norm[:, None]
    tl.store(
        out + query * so_m + (head_start + offs_h[:, None]) * so_h + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )
    lse_value = tl.where(
        has_keys, (max_value + tl.math.log2(safe_norm)) * 0.6931471805599453, -float("inf")
    )
    tl.store(
        lse + query * sl_m + (head_start + offs_h) * sl_h,
        lse_value,
        mask=offs_h < GROUP_SIZE,
    )


@triton.jit
def _sparse_attn_rows_int8_fwd(
    q,
    k8,
    k16,
    v8,
    v16,
    out,
    lse,
    rows,
    scale,
    topk,
    counts,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    s8_n: tl.constexpr,
    s16_n: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    sl_m: tl.constexpr,
    sl_h: tl.constexpr,
    sr_m: tl.constexpr,
    sr_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    USE_COUNTS: tl.constexpr,
):
    """formhp-kvint8-1102: ``_sparse_attn_rows_fwd`` over the PACKED int8 pool (formhp_kvint8.py): a row of ``k8`` / ``v8`` (int8 view) is
    ``[codes: NUM_KV_HEADS x HEAD_DIM | scales: NUM_KV_HEADS x HEAD_DIM/64 fp16]``, ``k16`` / ``v16`` are the SAME bytes viewed as fp16 (the
    scales). The loop is the fp8 kernel's, with the decode ``code * scale`` (fp32, then the query dtype) in the load."""
    query = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    head_start = group * GROUP_SIZE
    q_values = tl.load(
        q + query * sq_m + (head_start + offs_h[:, None]) * sq_h + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    GROUPS: tl.constexpr = HEAD_DIM // 64
    SCALE_BASE: tl.constexpr = (NUM_KV_HEADS * HEAD_DIM) // 2  # fp16 index of the first scale in a row
    code_off = group * HEAD_DIM
    scale_off = SCALE_BASE + group * GROUPS
    offs_g = tl.arange(0, GROUPS)
    row_ptr = rows + query * sr_m
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    if USE_COUNTS:
        limit = tl.load(counts + query).to(tl.int32)
    else:
        limit = topk
    for start in range(0, limit, BLOCK_N):
        current = start + offs_n
        row = tl.load(row_ptr + current * sr_n, mask=current < topk, other=-1).to(tl.int64)
        valid = row >= 0
        safe_row = tl.where(valid, row, 0)
        kc = tl.load(k8 + safe_row[None, :] * s8_n + code_off + offs_d[:, None], mask=valid[None, :], other=0)
        vc = tl.load(v8 + safe_row[:, None] * s8_n + code_off + offs_d[None, :], mask=valid[:, None], other=0)
        # formhp-kvint8-1104 (review: shared memory under pipelining): the scales are loaded ONCE per 64-value group ([GROUPS, BLOCK_N] /
        # [BLOCK_N, GROUPS] fp16, 1/64 of the old full-width [HEAD_DIM, BLOCK_N] load) and widened in registers over the group's 64 codes; the
        # product code x scale is the same fp32 multiply as before (bit-identical)
        ks = tl.load(k16 + safe_row[None, :] * s16_n + scale_off + offs_g[:, None], mask=valid[None, :], other=0.0)
        vs = tl.load(v16 + safe_row[:, None] * s16_n + scale_off + offs_g[None, :], mask=valid[:, None], other=0.0)
        keys = tl.reshape(tl.reshape(kc.to(tl.float32), (GROUPS, 64, BLOCK_N)) * ks.to(tl.float32)[:, None, :], (HEAD_DIM, BLOCK_N)).to(q_values.dtype)
        values = tl.reshape(tl.reshape(vc.to(tl.float32), (BLOCK_N, GROUPS, 64)) * vs.to(tl.float32)[:, :, None], (BLOCK_N, HEAD_DIM)).to(q_values.dtype)
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        next_max = tl.where(next_max == -float("inf"), max_value, next_max)
        alpha = tl.where(max_value == -float("inf"), 1.0, tl.math.exp2(max_value - next_max))
        probabilities = tl.where(
            next_max[:, None] == -float("inf"),
            0.0,
            tl.math.exp2(scores - next_max[:, None]),
        )
        accumulator = tl.dot(probabilities.to(values.dtype), values, accumulator * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    has_keys = normalizer > 0
    safe_norm = tl.where(has_keys, normalizer, 1.0)
    output = accumulator / safe_norm[:, None]
    tl.store(
        out + query * so_m + (head_start + offs_h[:, None]) * so_h + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )
    lse_value = tl.where(has_keys, (max_value + tl.math.log2(safe_norm)) * 0.6931471805599453, -float("inf"))
    tl.store(lse + query * sl_m + (head_start + offs_h) * sl_h, lse_value, mask=offs_h < GROUP_SIZE)


#: formhp-kvint8-1104: the opt-in shared memory per block when the device does not say (sm_86 / sm_89 / sm_120: 99 KiB = 101376 B)
INT8_ROWS_SMEM_DEFAULT = 101376
#: what the estimate below must leave free (0: the estimate is an upper bound -- it gives the fp8 kernel at (64, 8, 2), which compiles on the
#: 5090, 98816 B; a real overrun is caught at the launch, see ``_launch_int8_rows``)
INT8_ROWS_SMEM_MARGIN = 0
_SMEM_OPTIN: dict = {}
#: (block_n, warps, stages asked) -> the stages that compiled, learned from a Triton OutOfResources at the first launch (the boot prewarm)
_INT8_STAGES_LEARNED: dict = {}


def int8_rows_smem_bytes(block_n: int, block_m: int, head_dim: int, stages: int) -> int:
    """formhp-kvint8-1104: an UPPER estimate of the int8 rows kernel's shared memory: per pipeline stage the gathered int8 codes of K and V
    (``2 x HEAD_DIM x BLOCK_N`` B), their per-group fp16 scales (``2 x HEAD_DIM/64 x BLOCK_N x 2`` B) and the row ids (``BLOCK_N x 4`` B), plus
    ONE layout-conversion scratch for the dot operands (the largest of keys / values ``HEAD_DIM x BLOCK_N x 2``, q ``BLOCK_M x HEAD_DIM x 2``,
    probabilities ``BLOCK_M x BLOCK_N x 2``; Triton reuses that scratch). The old full-width scale load staged ``2 x HEAD_DIM x BLOCK_N x 2`` B
    of scales per stage: 96 KiB per stage at BLOCK_N 64, over the 99 KiB of sm_86 / sm_120 at ANY stage count."""
    per_stage = 2 * head_dim * block_n + 2 * (head_dim // 64) * block_n * 2 + block_n * 4
    scratch = max(head_dim * block_n * 2, block_m * head_dim * 2, block_m * block_n * 2)
    return int(scratch + int(stages) * per_stage)


def int8_rows_stages(block_n: int, block_m: int, head_dim: int, stages: int, smem_limit: int) -> int:
    """The int8 rows kernel's OWN stage count: the launch table's (or a pinned / lean-bumped) ``stages``, lowered until the estimate fits the
    device's opt-in limit minus ``INT8_ROWS_SMEM_MARGIN`` -- never below 1. The fp8 / bf16 rows kernel keeps the table's stages."""
    s = max(1, int(stages))
    while s > 1 and int8_rows_smem_bytes(block_n, block_m, head_dim, s) > int(smem_limit) - INT8_ROWS_SMEM_MARGIN:
        s -= 1
    return s


def _smem_optin(device) -> int:
    key = str(device)
    if key not in _SMEM_OPTIN:
        try:
            _SMEM_OPTIN[key] = int(getattr(torch.cuda.get_device_properties(device), "shared_memory_per_block_optin", 0) or INT8_ROWS_SMEM_DEFAULT)
        except Exception:  # noqa: BLE001 -- no device properties: the sm_86 / sm_120 value
            _SMEM_OPTIN[key] = INT8_ROWS_SMEM_DEFAULT
    return _SMEM_OPTIN[key]


def _sparse_attn_rows_int8(q, k_pool, v_pool, rows, scale, row_counts, geo, cfg, splits=None):
    """formhp-kvint8-1102: the rows kernel over the packed int8 pool; ``geo`` = formhp_kvint8.Geometry. Contract as ``sparse_attn_rows_triton``."""
    total_q, num_q_heads, head_dim = q.shape
    if int(head_dim) != int(geo.head_dim):
        raise ValueError(f"int8 rows kernel: q head_dim {head_dim} != the pool's {geo.head_dim}")
    num_kv_heads = int(geo.kv_heads)
    group_size = num_q_heads // num_kv_heads
    if k_pool.dtype != torch.uint8 or v_pool.dtype != torch.uint8 or k_pool.shape[-1] != geo.row_bytes:
        raise TypeError(f"int8 rows kernel: a packed uint8 [rows, 1, {geo.row_bytes}] pool is required, got {tuple(k_pool.shape)} {k_pool.dtype}")
    rows = rows.to(torch.int32).contiguous()
    use_counts = row_counts is not None
    if use_counts:
        row_counts = row_counts.to(torch.int32).contiguous()
        if row_counts.shape[0] != rows.shape[0]:
            raise ValueError("row_counts must have one entry per query row")
    else:
        row_counts = rows
    if splits is None and _ROWS_PIN["cfg"] is None:
        # qwen-v100-1223 (FORMHP-QSA-PROMPT): a prompt's rows through the prompt kernel, where the boot found it faster
        from flliper.srt.layers.attention.qsa import prompt_rows

        served = prompt_rows.attend(q, k_pool, v_pool, rows, scale, row_counts if use_counts else None, geo)
        if served is not None:
            return served
    out = torch.empty_like(q)
    lse = torch.empty((total_q, num_q_heads), dtype=torch.float32, device=q.device)
    if total_q == 0:
        return out, lse
    if not _ROWS_PREWARM_SIG["done"]:
        _note_rows_prewarm_sig(q, k_pool, v_pool, rows, kv_int8=geo)
    s8 = int(k_pool.stride(0))
    if s8 % 2 or int(v_pool.stride(0)) != s8:
        raise ValueError(f"int8 rows kernel: pool row stride {s8} must be even and equal for K and V")
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = cfg  # the launch config table is read once, by sparse_attn_rows_triton (the rows launch)
    asked = (int(block_n), int(warps), int(stages))
    if q.is_cuda:
        stages = _INT8_STAGES_LEARNED.get(asked) or int8_rows_stages(block_n, block_m, int(head_dim), stages, _smem_optin(q.device))
    if splits is None:  # the card's rule; 1 = the one-program kernel (the boot self-test's reference)
        # under the rows pin (formhp-attnsel-1029: a query row gets the SAME bits in a 16k prefill chunk and an 8-row verify) one reduction
        # order is the contract: a split changes the summation order, so a pinned launch keeps one program a row
        splits = 1 if _ROWS_PIN["cfg"] is not None else rows_splits(total_q, num_kv_heads, int(rows.shape[-1]), int(block_n), _sms(q.device))
    while True:
        try:
            if splits > 1:
                _launch_int8_rows_split(q, k_pool, v_pool, rows, scale, row_counts, out, lse, s8, num_kv_heads, group_size, block_m, block_n,
                                        head_dim, use_counts, warps, stages, total_q, splits)
            else:
                _launch_int8_rows(q, k_pool, v_pool, rows, scale, row_counts, out, lse, s8, num_kv_heads, group_size, block_m, block_n,
                                  head_dim, use_counts, warps, stages, total_q)
            break
        except Exception as exc:  # noqa: BLE001 -- only Triton's OutOfResources (shared memory) is retried, one stage less
            if type(exc).__name__ != "OutOfResources" or stages <= 1:
                raise
            logger.warning("FORMHP-KVINT8 rows kernel (BLOCK_N %d, warps %d) does not fit at %d stages (%s); %d stages from now on",
                           block_n, warps, stages, exc, stages - 1)
            stages -= 1
            _INT8_STAGES_LEARNED[asked] = stages
    return out, lse


def _launch_int8_rows(q, k_pool, v_pool, rows, scale, row_counts, out, lse, s8, num_kv_heads, group_size, block_m, block_n, head_dim,
                      use_counts, warps, stages, total_q):
    _note_rows_launch(total_q, block_n, warps, stages, False, FP8_DECODE_EXP2)
    _sparse_attn_rows_int8_fwd[(total_q, num_kv_heads)](
        q,
        k_pool.view(torch.int8),
        k_pool.view(torch.float16),
        v_pool.view(torch.int8),
        v_pool.view(torch.float16),
        out,
        lse,
        rows,
        scale,
        rows.shape[-1],
        row_counts,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        s8,
        s8 // 2,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        rows.stride(0),
        rows.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        USE_COUNTS=use_counts,
        num_warps=warps,
        num_stages=stages,
    )


def compact_owned_rows(rows):
    """Sort each query's rows so the owned ones (>= 0) lead and the -1 lanes
    trail, and count the owned ones: (rows_sorted [Tq, topk] int32,
    counts [Tq] int32). Attention is permutation-invariant over the rows, so
    the order change is exact up to fp32 summation order."""
    rows = rows.to(torch.int32)
    if rows.numel() == 0:
        return rows.contiguous(), torch.zeros((rows.shape[0],), dtype=torch.int32, device=rows.device)
    rows_sorted, _ = torch.sort(rows, dim=-1, descending=True)
    counts = (rows_sorted >= 0).sum(dim=-1, dtype=torch.int32)
    return rows_sorted.contiguous(), counts.contiguous()


#: v100 mixer:
#: a decode / verify / draft call of the int8 rows kernel holds few query rows (8 seats x 4 verify rows = 32
#: at most); one program a row and K/V head left 4..32 programs on a 170-SM card (profile 21.12.: grid [4, 1, 1], 108 us a call,
#: 2.4 % of the 5090). The keys of a row are then split over programs (flash decoding, Basalt ``attend_kernel`` + ``merge_kernel``,
#: MIT): each program attends one slice of the row's top-k tiles and writes its partial (running max in log2 units, sum, unnormalised
#: output), a merge program a (row, K/V head) combines them -- the same key set a row, the summation order the only difference (the
#: tolerance contract's: ``formhp_tolerance.tol_pair``). Programs wanted on the card: ``SPLIT_BLOCKS_PER_SM`` x its SMs.
SPLIT_BLOCKS_PER_SM = 2
_SMS: dict = {}


def _sms(device) -> int:
    """The device's multiprocessor count (cached; 1 off a CUDA device: no split)."""
    key = str(device)
    if key not in _SMS:
        try:
            _SMS[key] = int(torch.cuda.get_device_properties(device).multi_processor_count) if torch.device(device).type == "cuda" else 1
        except Exception:  # noqa: BLE001 -- no properties: no split
            _SMS[key] = 1
    return _SMS[key]


#: v100: Basalt cuts a row's top-k into fixed chunks
#: of 64 keys (models/mistral5/kernels/sdsa_attend.cuh:19 kAttnChunk = 64; sdsa.cu attn_chunks: 32 chunks for 2048 keys, MIT). Ours took
#: one block_n tile a split -- at bs1 (block_n 32) 64 splits of 32 keys, each writing a [BLOCK_M, HEAD_DIM] float32 partial that the merge
#: reads back. A split now holds at least SPLIT_MIN_KEYS keys (FLLIPER_ML5_SPLIT_MIN_KEYS; 0 = one tile a split as before).
SPLIT_MIN_KEYS = 64


def split_min_keys() -> int:
    raw = str(os.environ.get("FLLIPER_ML5_SPLIT_MIN_KEYS", "") or "").strip()
    try:
        return max(0, int(raw)) if raw else SPLIT_MIN_KEYS
    except ValueError:
        return SPLIT_MIN_KEYS


#: why a row's keys stay with one program although the card has room for more (the boot self-test's word; off and named, not a stop)
_SPLIT_OFF: list = [None]


def split_off(why: str) -> None:
    _SPLIT_OFF[0] = str(why)


def rows_splits(total_q: int, kv_heads: int, topk: int, block_n: int, sms: int) -> int:
    """How many programs share a row's keys: as many as the card's ``SPLIT_BLOCKS_PER_SM x sms`` programs need over the call's ``total_q x
    kv_heads`` (row, head) pairs, at most one span of max(``block_n``, SPLIT_MIN_KEYS) keys a program (Basalt's 64-key chunks); 1 = the
    one-program-a-row kernel (a prefill chunk's thousands of rows fill the card already; and every call once the boot's check failed)."""
    if _SPLIT_OFF[0] is not None:
        return 1
    span = max(int(block_n), split_min_keys())
    tiles = max(1, (int(topk) + span - 1) // span)
    pairs = max(1, int(total_q) * int(kv_heads))
    want = (SPLIT_BLOCKS_PER_SM * max(1, int(sms)) + pairs - 1) // pairs
    return max(1, min(tiles, want))


@triton.jit(do_not_specialize=["splits", "split_keys"])
def _sparse_attn_rows_int8_split_fwd(
    q,
    k8,
    k16,
    v8,
    v16,
    pacc,
    pml,
    rows,
    scale,
    topk,
    counts,
    splits,
    split_keys,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    s8_n: tl.constexpr,
    s16_n: tl.constexpr,
    sr_m: tl.constexpr,
    sr_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    USE_COUNTS: tl.constexpr,
):
    """``_sparse_attn_rows_int8_fwd`` over the tiles ``[split x split_keys, (split + 1) x split_keys)`` of the row's keys (split_keys a multiple
    of BLOCK_N: the splits' tiles are the one-program kernel's tiles, disjoint); the partial goes to ``pacc`` [rows, kv heads, splits, BLOCK_M,
    HEAD_DIM] fp32 (unnormalised) and ``pml`` [rows, kv heads, splits, 2, BLOCK_M] fp32 (running max in log2 units, sum). ``splits`` and
    ``split_keys`` are run-time values: one build serves every split count (the captured decode / verify / draft shapes differ in it)."""
    query = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    split = tl.program_id(2)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    head_start = group * GROUP_SIZE
    q_values = tl.load(
        q + query * sq_m + (head_start + offs_h[:, None]) * sq_h + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    GROUPS: tl.constexpr = HEAD_DIM // 64
    SCALE_BASE: tl.constexpr = (NUM_KV_HEADS * HEAD_DIM) // 2
    code_off = group * HEAD_DIM
    scale_off = SCALE_BASE + group * GROUPS
    offs_g = tl.arange(0, GROUPS)
    row_ptr = rows + query * sr_m
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    if USE_COUNTS:
        limit = tl.load(counts + query).to(tl.int32)
    else:
        limit = topk
    first = split * split_keys
    last = tl.minimum(first + split_keys, limit)
    for start in range(first, last, BLOCK_N):
        current = start + offs_n
        row = tl.load(row_ptr + current * sr_n, mask=current < topk, other=-1).to(tl.int64)
        valid = row >= 0
        safe_row = tl.where(valid, row, 0)
        kc = tl.load(k8 + safe_row[None, :] * s8_n + code_off + offs_d[:, None], mask=valid[None, :], other=0)
        vc = tl.load(v8 + safe_row[:, None] * s8_n + code_off + offs_d[None, :], mask=valid[:, None], other=0)
        ks = tl.load(k16 + safe_row[None, :] * s16_n + scale_off + offs_g[:, None], mask=valid[None, :], other=0.0)
        vs = tl.load(v16 + safe_row[:, None] * s16_n + scale_off + offs_g[None, :], mask=valid[:, None], other=0.0)
        keys = tl.reshape(tl.reshape(kc.to(tl.float32), (GROUPS, 64, BLOCK_N)) * ks.to(tl.float32)[:, None, :], (HEAD_DIM, BLOCK_N)).to(q_values.dtype)
        values = tl.reshape(tl.reshape(vc.to(tl.float32), (BLOCK_N, GROUPS, 64)) * vs.to(tl.float32)[:, :, None], (BLOCK_N, HEAD_DIM)).to(q_values.dtype)
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        next_max = tl.where(next_max == -float("inf"), max_value, next_max)
        alpha = tl.where(max_value == -float("inf"), 1.0, tl.math.exp2(max_value - next_max))
        probabilities = tl.where(
            next_max[:, None] == -float("inf"),
            0.0,
            tl.math.exp2(scores - next_max[:, None]),
        )
        accumulator = tl.dot(probabilities.to(values.dtype), values, accumulator * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    part = (query * NUM_KV_HEADS + group) * splits + split
    tl.store(pacc + part * (BLOCK_M * HEAD_DIM) + offs_h[:, None] * HEAD_DIM + offs_d[None, :], accumulator)
    tl.store(pml + part * (2 * BLOCK_M) + offs_h, max_value)
    tl.store(pml + part * (2 * BLOCK_M) + BLOCK_M + offs_h, normalizer)


#: v100 mixer m2 (device 21.12.2026, bs8 profile of the combined candidate 07084a1d31: _sparse_attn_rows_merge 64 x 16.5 us = 1.06 ms
#: a step, more than the split kernel's 0.31 -- (row, K/V head) programs alone, 4 a call, each reading 64 splits x 16 KB in turn): the
#: merge also splits the head dimension -- MERGE_BD values a program, every program recomputes the (cheap) max and sum over the splits and
#: accumulates its slice in the same split order: per output element the arithmetic and its order are the one-slice merge's (bit for bit).
MERGE_BD = 32

#: v100 m3 (device 21.12.2026, candidate 77940b7d7f bs1: the m2 merge 15.3 of 16.6 us a call -- slicing the head dimension kept every
#: program's chain of 64 DEPENDENT split steps; at bs1 rows_splits gives 64 splits of 32 keys): Basalt's form (models/mistral5/kernels/
#: sdsa_attend.cuh:331-375 merge_stage, launched sdsa.cu:596-597 on a (heads, rows) grid, MIT; 2.3 us a window): ONE program a (row, head),
#: the splits' maxima and sums read as a vector, the partial outputs MERGE_SP splits a step as one [MERGE_SP, HEAD_DIM] tile (independent
#: loads, a tile reduction) -- the work a program does is its row-head's partials only. FLLIPER_ML5_SPLIT_MERGE: "heads" (default) / "slices"
#: (m2) / "one" (the one-slice merge). The split sums associate MERGE_SP at a time (the boot selftest's contract is tol_pair against the
#: one-program kernel, as before).
MERGE_SP = 16


def split_merge_form() -> str:
    v = str(os.environ.get("FLLIPER_ML5_SPLIT_MERGE", "heads") or "heads").strip().lower()
    return v if v in ("heads", "slices", "one") else "heads"


@triton.jit(do_not_specialize=["splits"])
def _sparse_attn_rows_merge_heads(
    pacc,
    pml,
    out,
    lse,
    splits,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    sl_m: tl.constexpr,
    sl_h: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SP: tl.constexpr,
):
    """m3: the splits of one (row, head) into the output and lse of the one-program kernel -- program (row, K/V head, head of the group):
    the global max over the splits' maxima (SP a step, a tile max), every split's sum and partial output rescaled by 2^(its max - the global
    max) and summed SP splits a step as one [SP, HEAD_DIM] tile, the output divided by the total sum; a row without keys stays 0 / -inf."""
    query = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    hg = tl.program_id(2)
    base = (query * NUM_KV_HEADS + group) * splits
    sp = tl.arange(0, SP)
    offs_d = tl.arange(0, HEAD_DIM)
    mx = tl.full([SP], -float("inf"), tl.float32)
    for s0 in range(0, splits, SP):
        sm = (s0 + sp) < splits
        mx = tl.maximum(mx, tl.load(pml + (base + s0 + sp) * (2 * BLOCK_M) + hg, mask=sm, other=-float("inf")))
    total_max = tl.max(mx, axis=0)
    accumulator = tl.zeros([HEAD_DIM], tl.float32)
    norm = tl.zeros([SP], tl.float32)
    for s0 in range(0, splits, SP):
        sm = (s0 + sp) < splits
        m_s = tl.load(pml + (base + s0 + sp) * (2 * BLOCK_M) + hg, mask=sm, other=-float("inf"))
        l_s = tl.load(pml + (base + s0 + sp) * (2 * BLOCK_M) + BLOCK_M + hg, mask=sm, other=0.0)
        w_s = tl.where(m_s == -float("inf"), 0.0, tl.math.exp2(m_s - total_max))
        norm += l_s * w_s
        part = tl.load(pacc + ((base + s0 + sp)[:, None] * BLOCK_M + hg) * HEAD_DIM + offs_d[None, :], mask=sm[:, None], other=0.0)
        accumulator += tl.sum(part * w_s[:, None], axis=0)
    normalizer = tl.sum(norm, axis=0)
    has_keys = normalizer > 0
    safe_norm = tl.where(has_keys, normalizer, 1.0)
    head = group * GROUP_SIZE + hg
    tl.store(out + query * so_m + head * so_h + offs_d * so_d, accumulator / safe_norm)
    tl.store(lse + query * sl_m + head * sl_h, tl.where(has_keys, (total_max + tl.math.log2(safe_norm)) * 0.6931471805599453, -float("inf")))


@triton.jit(do_not_specialize=["splits"])
def _sparse_attn_rows_merge(
    pacc,
    pml,
    out,
    lse,
    splits,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    sl_m: tl.constexpr,
    sl_h: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BD: tl.constexpr = 0,
):
    """The splits of one (row, K/V head) into the output and lse of the one-program kernel: the global max over the splits' maxima, every
    split's sum and output rescaled by 2^(its max - the global max), the output divided by the total sum; a row without keys stays 0 / -inf.
    BD > 0 (m2): program_id(2) takes the head-dimension slice [BD x pid, BD x pid + BD) (the lse from slice 0 only)."""
    query = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    offs_h = tl.arange(0, BLOCK_M)
    if BD > 0:
        offs_d = tl.program_id(2) * BD + tl.arange(0, BD)
    else:
        offs_d = tl.arange(0, HEAD_DIM)
    base = (query * NUM_KV_HEADS + group) * splits
    total_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
    for s in range(splits):
        total_max = tl.maximum(total_max, tl.load(pml + (base + s) * (2 * BLOCK_M) + offs_h))
    if BD > 0:
        accumulator = tl.zeros([BLOCK_M, BD], tl.float32)
    else:
        accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    for s in range(splits):
        m_s = tl.load(pml + (base + s) * (2 * BLOCK_M) + offs_h)
        l_s = tl.load(pml + (base + s) * (2 * BLOCK_M) + BLOCK_M + offs_h)
        w = tl.where(m_s == -float("inf"), 0.0, tl.math.exp2(m_s - total_max))
        accumulator += tl.load(pacc + (base + s) * (BLOCK_M * HEAD_DIM) + offs_h[:, None] * HEAD_DIM + offs_d[None, :]) * w[:, None]
        normalizer += l_s * w
    has_keys = normalizer > 0
    safe_norm = tl.where(has_keys, normalizer, 1.0)
    output = accumulator / safe_norm[:, None]
    head_start = group * GROUP_SIZE
    tl.store(
        out + query * so_m + (head_start + offs_h[:, None]) * so_h + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )
    lse_value = tl.where(has_keys, (total_max + tl.math.log2(safe_norm)) * 0.6931471805599453, -float("inf"))
    if BD > 0:
        tl.store(lse + query * sl_m + (head_start + offs_h) * sl_h, lse_value, mask=(offs_h < GROUP_SIZE) & (tl.program_id(2) == 0))
    else:
        tl.store(lse + query * sl_m + (head_start + offs_h) * sl_h, lse_value, mask=offs_h < GROUP_SIZE)


def _launch_int8_rows_split(q, k_pool, v_pool, rows, scale, row_counts, out, lse, s8, num_kv_heads, group_size, block_m, block_n, head_dim,
                            use_counts, warps, stages, total_q, splits):
    """The split launch of the int8 rows kernel (``splits`` programs a (row, K/V head), then the merge); same contract as ``_launch_int8_rows``."""
    topk = int(rows.shape[-1])
    tiles = (topk + int(block_n) - 1) // int(block_n)
    split_keys = ((tiles + int(splits) - 1) // int(splits)) * int(block_n)
    pacc = torch.empty((total_q, num_kv_heads, int(splits), block_m, int(head_dim)), dtype=torch.float32, device=q.device)
    pml = torch.empty((total_q, num_kv_heads, int(splits), 2, block_m), dtype=torch.float32, device=q.device)
    _note_rows_launch(total_q, block_n, warps, stages, False, FP8_DECODE_EXP2)
    _sparse_attn_rows_int8_split_fwd[(total_q, num_kv_heads, int(splits))](
        q,
        k_pool.view(torch.int8),
        k_pool.view(torch.float16),
        v_pool.view(torch.int8),
        v_pool.view(torch.float16),
        pacc,
        pml,
        rows,
        scale,
        topk,
        row_counts,
        int(splits),
        int(split_keys),
        q.stride(0),
        q.stride(1),
        q.stride(2),
        s8,
        s8 // 2,
        rows.stride(0),
        rows.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        USE_COUNTS=use_counts,
        num_warps=warps,
        num_stages=stages,
    )
    form = split_merge_form()
    if form == "heads":
        _sparse_attn_rows_merge_heads[(total_q, num_kv_heads, group_size)](
            pacc, pml, out, lse, int(splits), out.stride(0), out.stride(1), out.stride(2), lse.stride(0), lse.stride(1),
            NUM_KV_HEADS=num_kv_heads, GROUP_SIZE=group_size, BLOCK_M=block_m, HEAD_DIM=head_dim, SP=MERGE_SP, num_warps=4)
        return
    bd = MERGE_BD if (form == "slices" and MERGE_BD > 0 and int(head_dim) % MERGE_BD == 0) else 0
    _sparse_attn_rows_merge[(total_q, num_kv_heads, int(head_dim) // bd if bd else 1)](
        pacc,
        pml,
        out,
        lse,
        int(splits),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        HEAD_DIM=head_dim,
        BD=bd,
        num_warps=4,
    )


SELFTEST_ROW_SETS = (1, 4, 8, 32, 128)
SELFTEST_POOL_ROWS = 4096


def split_attend_selftest_bytes(heads: int, head_dim: int, topk: int, align: int, sms: int, row_sets=SELFTEST_ROW_SETS,
                                pool_rows: int = SELFTEST_POOL_ROWS) -> int:
    """Bytes :func:`split_attend_selftest` holds at its peak on the card (booked BEFORE it allocates, formhp_vram_ledger.scope): the packed
    test pool (K + V rows, their bf16 source) + for the largest call of ``row_sets`` the queries, rows, counts, both outputs and lse, the
    split partials (rows x splits x BLOCK_M x head_dim fp32 + the max / sum) and the tolerance check's float copies (4 x the output)."""
    from flliper.srt import formhp_kvint8 as _ki

    geo = _ki.geometry(1, int(head_dim), int(align))
    pool = 2 * int(pool_rows) * int(geo.row_bytes) + 2 * int(pool_rows) * int(head_dim) * 2
    block_m = max(16, triton.next_power_of_2(int(heads)))
    worst = 0
    for t in row_sets:
        t = int(t)
        splits = rows_splits(t, 1, int(topk), int(_get_rows_config(t)[0]), int(sms))
        o = t * int(heads) * int(head_dim)
        call = (o * 2 + t * int(topk) * 5 + t * 4 + 2 * (o * 2 + t * int(heads) * 4)
                + t * splits * block_m * (int(head_dim) + 2) * 4 + 4 * o * 4)
        worst = max(worst, call)
    return pool + worst


def split_attend_selftest(device, heads: int, head_dim: int, topk: int, align: int, depths=(1024, 65536, 262144, 1048576),
                          row_sets=SELFTEST_ROW_SETS, pool_rows: int = SELFTEST_POOL_ROWS) -> str:
    """v100 mixer: on the card, in the query dtype of the
    model (bf16), the split int8 rows launch (the card's split count) against the one-program kernel for every row count of a decode /
    verify / draft call and every depth -- and a short prompt's prefill (128 rows: below 2 x the SMs a prefill takes the split path too) --:
    a depth gives the rows min(depth, topk) valid keys (the rest -1), one row of every call short and
    one empty, with and without per-row counts. The tolerance contract (formhp_tolerance.tol_pair) on the output, the lse to 1e-4
    relative. -> one line; raises on the first difference (the boot then keeps the one-program kernel, :func:`split_off`)."""
    from flliper.srt import formhp_kvint8 as _ki
    from flliper.srt.layers.formhp_tolerance import tol_pair

    g = torch.Generator(device="cpu").manual_seed(1221)
    geo = _ki.geometry(1, int(head_dim), int(align))
    kk = (torch.randn(int(pool_rows), 1, int(head_dim), generator=g) * 0.5).to(torch.bfloat16).to(device)
    vv = torch.randn(int(pool_rows), 1, int(head_dim), generator=g).to(torch.bfloat16).to(device)
    kp, vp = _ki.pack_rows(kk, 1, int(head_dim), align=int(align)), _ki.pack_rows(vv, 1, int(head_dim), align=int(align))
    del kk, vv
    worst, used = 0.0, []
    for depth in depths:
        n_valid = min(int(depth), int(topk))
        for t in row_sets:
            q = (torch.randn(int(t), int(heads), int(head_dim), generator=g) * 2).to(torch.bfloat16).to(device)
            rows = torch.randint(0, int(pool_rows), (int(t), int(topk)), generator=g, dtype=torch.int32)
            rows[:, n_valid:] = -1
            if t > 1:
                rows[1, max(1, n_valid // 3):] = -1                    # a short row
                rows[t - 1, :] = -1                                     # a row without keys
            rows = rows.to(device)
            for counts in (None, (rows >= 0).sum(dim=1).to(torch.int32)):
                cfg = _get_rows_config(int(t))
                ref_o, ref_l = _sparse_attn_rows_int8(q, kp, vp, rows, head_dim ** -0.5, counts, geo, cfg, splits=1)
                got_o, got_l = _sparse_attn_rows_int8(q, kp, vp, rows, head_dim ** -0.5, counts, geo, cfg)
                ok, why, w = tol_pair(ref_o, got_o)
                fin = torch.isfinite(ref_l)
                lok = torch.equal(fin, torch.isfinite(got_l)) and bool(((ref_l[fin] - got_l[fin]).abs() <= 1e-4 * (1 + ref_l[fin].abs())).all())
                if not ok or not lok:
                    raise RuntimeError(f"ML5-SPLIT-ATTEND SELFTEST depth {depth} rows {t} counts {counts is not None}: the split launch differs from "
                                       f"the one-program kernel ({why or 'lse'}, worst {w:.3g})")
                worst = max(worst, float(w))
            used.append(f"{t}:{rows_splits(int(t), 1, int(topk), int(_get_rows_config(int(t))[0]), _sms(device))}")
    return (f"depths {list(depths)} rows:splits {' '.join(dict.fromkeys(used))} worst {worst:.3g} of the tolerance contract "
            f"(tol_pair, bf16) -- against the one-program kernel, with and without counts, short and empty rows")


def sparse_attn_rows_triton(q, k_pool, v_pool, rows, scale, row_counts=None, kv_int8=None):
    """(out [Tq, Hq, D] in q.dtype, lse [Tq, Hq] fp32 natural log) for the
    selected absolute rows; see ``_sparse_attn_rows_fwd``.

    ``row_counts`` ([Tq] int32, from ``compact_owned_rows``) bounds every
    query's loop to its leading valid rows; without it the loop runs to
    ``topk`` and masks.

    ``kv_int8`` (formhp-kvint8-1102, a ``formhp_kvint8.Geometry``): the pools are the packed int8 cells and the int8 kernel runs; None = as before."""
    from flliper.srt.layers.attention.qsa import union_probe

    union_probe.note(rows)
    if kv_int8 is not None:
        return _sparse_attn_rows_int8(q, k_pool, v_pool, rows, scale, row_counts, kv_int8, _get_rows_config(q.shape[0]))
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k_pool.shape[1]
    group_size = num_q_heads // num_kv_heads
    rows = rows.to(torch.int32).contiguous()
    use_counts = row_counts is not None
    if use_counts:
        row_counts = row_counts.to(torch.int32).contiguous()
        if row_counts.shape[0] != rows.shape[0]:
            raise ValueError("row_counts must have one entry per query row")
    else:
        row_counts = rows  # unused pointer; USE_COUNTS=False never reads it
    out = torch.empty_like(q)
    lse = torch.empty((total_q, num_q_heads), dtype=torch.float32, device=q.device)
    if total_q == 0:
        return out, lse
    if not _ROWS_PREWARM_SIG["done"]:
        _note_rows_prewarm_sig(q, k_pool, v_pool, rows)
    kv_fp8 = k_pool.dtype == torch.float8_e4m3fn
    if kv_fp8:
        # Same strides (1 byte per element either way); decoded in-kernel.
        k_pool, v_pool = k_pool.view(torch.uint8), v_pool.view(torch.uint8)
    elif k_pool.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(f"sparse rows kernel: unsupported KV dtype {k_pool.dtype}")
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_rows_config(total_q)
    # fnFL2 H65: the fp8 decode only exists for an fp8 pool; a 16-bit pool
    # keeps FP8_DECODE=0 so it never compiles a second variant.
    fp8_decode = _rows_fp8_decode() if kv_fp8 else FP8_DECODE_EXP2
    _note_rows_launch(total_q, block_n, warps, stages, kv_fp8, fp8_decode)
    _sparse_attn_rows_fwd[(total_q, num_kv_heads)](
        q,
        k_pool,
        v_pool,
        out,
        lse,
        rows,
        scale,
        rows.shape[-1],
        row_counts,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_pool.stride(0),
        k_pool.stride(1),
        k_pool.stride(2),
        v_pool.stride(0),
        v_pool.stride(1),
        v_pool.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        rows.stride(0),
        rows.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        KV_FP8=kv_fp8,
        USE_COUNTS=use_counts,
        FP8_DECODE=fp8_decode,
        num_warps=warps,
        num_stages=stages,
    )
    return out, lse


def fp8_e4m3_bytes_to_f32_reference(x: torch.Tensor) -> torch.Tensor:
    """Torch twin of the in-kernel decode, for the pin against torch's own
    float8_e4m3fn conversion (all 256 codes)."""
    xi = x.to(torch.int32)
    sign, exp, man = (xi >> 7) & 1, (xi >> 3) & 0xF, xi & 0x7
    normal = torch.where(
        exp > 0, torch.exp2((exp - 7).float()) * (1.0 + man.float() / 8.0), man.float() / 512.0
    )
    val = torch.where(sign == 1, -normal, normal)
    return torch.where((exp == 15) & (man == 7), torch.full_like(val, float("nan")), val)


def sparse_attn_rows_reference(q, k_pool, v_pool, rows, scale):
    """Device-agnostic twin of ``sparse_attn_rows_triton`` (same contract,
    fp32 math): the pin for the kernel and for the LSE merge."""
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k_pool.shape[1]
    repeats = num_q_heads // num_kv_heads
    out = torch.zeros((total_q, num_q_heads, head_dim), dtype=torch.float32, device=q.device)
    lse = torch.full((total_q, num_q_heads), -float("inf"), dtype=torch.float32, device=q.device)
    for t in range(total_q):
        valid = rows[t] >= 0
        if not bool(valid.any()):
            continue
        sel = rows[t][valid].long()
        keys = k_pool[sel].float()  # [n, Hkv, D]
        values = v_pool[sel].float()
        for h in range(num_q_heads):
            g = h // repeats
            scores = keys[:, g, :] @ q[t, h].float() * scale  # [n]
            m = scores.max()
            p = torch.exp(scores - m)
            l = p.sum()
            out[t, h] = (p @ values[:, g, :]) / l
            lse[t, h] = m + torch.log(l)
    return out.to(q.dtype), lse


def merge_partial_attention(outs, lses):
    """The group LSE merge (the math of ``cp_lse_ag_out_ar_mha_uneven``) over a
    list of per-rank partials: ``sum_r exp(lse_r - lse) * out_r`` with
    ``lse = logsumexp_r(lse_r)``. A rank with lse=-inf contributes nothing."""
    lses = torch.stack([l.float() for l in lses])  # [R, T, H]
    global_lse = torch.logsumexp(lses, dim=0)
    total = None
    for out, l in zip(outs, lses):
        w = torch.exp(l - global_lse).unsqueeze(-1)
        w = torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        part = torch.nan_to_num(out.float(), nan=0.0) * w
        total = part if total is None else total + part
    return total, global_lse


__all__ = [
    "qwen_sparse_fa2_cu_seqlens_triton",
    "qwen_sparse_valid_counts_triton",
    "qwen_sparse_kv_extraction_compact_triton",
    "sparse_gqa_fwd_interface_triton",
    "sparse_gqa_fwd_interface_triton_ck",
    "sparse_attn_rows_triton",
    "sparse_attn_rows_reference",
    "merge_partial_attention",
]
