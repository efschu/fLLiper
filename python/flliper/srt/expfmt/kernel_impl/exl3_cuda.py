# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (5): the tier call of an EXL3 arena on a CUDA card (sm_86 / sm_120) -- ExLlamaV3's fused MoE kernel over the arena's rows.

Fremdprojekt: ExLlamaV3 (turboderp-org, MIT), ``exllamav3_ext.exl3_moe_coop`` (quant/exl3_moe_coop.cu, v1.6.7): gate / up, activation and
down of every (token, expert) slot in two launches (three from two rows on: one rotation launch first), weights decoded from the trellis
on the fly. Nothing of it is copied; this module only hands it Form B's arena:

  * the kernel addresses experts through nine POINTER TABLES (int64 per local expert: trellis / suh / svh of gate, up, down) -- an arena
    row can lie anywhere, so the tables are the addresses of the six row fields of ``Exl3ArenaBlock`` slot by slot (built once per
    arena, rebuilt when a field's address changes);
  * the kernel masks on the card: a slot whose expert id is outside ``[min_expert, max_expert)`` or whose routing weight is 0
    contributes exactly 0 and reads no weight. Form B's ``ids_local`` (-1 = another tier's expert) with the range ``[0, S)`` is that
    mask -- no host sync, static shapes per row count: the call can be recorded into a CUDA graph like the Marlin tier call;
  * one launch holds at most 256 slots (the kernel's MAX_SLOTS): ``256 // top_k`` rows (25 at top-10); more rows run in row chunks.

Scratch is one set per (device, widths): the launches of all layers run in stream order and every call copies its rows out.

The extension is imported as ``exllamav3_ext`` (the server image installs it); ``FLLIPER_EXL3_EXT_DIR`` names a directory holding the
built module instead (deployment path, not a mode switch). Without it the stage refuses by name.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch

from flliper.srt.expfmt.descriptor import FormatStageRefused
from flliper.srt.expfmt.kernel_impl import exl3_recon as _recon

__all__ = ["MAX_SLOTS", "ENV_EXT_DIR", "ext", "set_ext", "pointer_tables", "rows_per_launch", "masked_moe", "launches_per_layer"]

MARK = "FORMHP-EXL3-CUDA"
ENV_EXT_DIR = "FLLIPER_EXL3_EXT_DIR"
#: the fused kernel's slot capacity per launch (exl3_moe_coop_kernel.cuh MAX_SLOTS; exl3_moe_coop_prepare refuses more)
MAX_SLOTS = 256
ACT_SILU = 0                       # MOE_COOP_ACT_SILU: silu(gate) * up
#: formhp-422b-1222: the one-matrix kind (NemoChonk) -- ExLlamaV3 1.7.5 (19.12.2026): exl3_moe_coop.cuh MOE_COOP_ACT_CLAMPED_RELU2 /
#: exl3_moe_common.cuh MOE_ACT_CLAMPED_RELU2_NOGATE: relu(act_limit * tanh(up / act_limit))^2, the gate GEMV and its staging skipped
COOP_ACT_CLAMPED_RELU2, MOE_ACT_CLAMPED_RELU2_NOGATE = 5, 6
_CB = {"3inst": (False, False), "mcg": (True, False), "mul1": (False, True)}
_EXT: Any = None
#: output buffers wider than the slot set's, per scratch key -- narrowest first, none is freed (:func:`_scratch`)
_WIDE_OUT: Dict[Tuple, List[torch.Tensor]] = {}
_TABLES: Dict[Tuple, Tuple[torch.Tensor, ...]] = {}
_SCRATCH: Dict[Tuple, Dict[str, torch.Tensor]] = {}
#: formhp-422b-1222: the tables a CUDA graph was recorded with -- NEVER evicted. boot5: the streamed experts' ring makes a new table set per
#: address and row count; after 37 prompts the 512 places were used up, "the oldest goes first" freed the RESIDENT layers' tables, and both 3080s died in
#: the same decode round (800) with an illegal address: the replayed launch read its pointers from reused memory
_PINNED: Dict[Tuple, Tuple[torch.Tensor, ...]] = {}
_TABLES_MAX = 512                  # arenas alive at once (48 layers x a few generations); the oldest entry goes first


def set_ext(mod: Any) -> None:
    """Install the kernel module (tests: a stand-in that computes through the reference codec; None = import again)."""
    global _EXT
    _EXT = mod


def ext() -> Any:
    """``exllamav3_ext`` -- imported once; a missing or incomplete build is a refusal of the stage by name."""
    global _EXT
    if _EXT is not None:
        return _EXT
    from flliper.srt.expfmt.kernel_impl import exl3_sm70

    if exl3_sm70.serves():                                       # (a V100's process has no other card: the calls of a prompt's way, by the same names)
        _EXT = exl3_sm70.ext()
        return _EXT
    d = str(os.environ.get(ENV_EXT_DIR, "") or "").strip()
    if d and d not in sys.path:
        sys.path.insert(0, d)
    try:
        import exllamav3_ext as mod  # type: ignore
    except Exception as exc:  # noqa: BLE001 -- any import failure is the same answer: this stage cannot run here
        raise FormatStageRefused(f"stage gpu_arena refuses EXL3: the kernel module exllamav3_ext (ExLlamaV3, MIT) does not import "
                                 f"({type(exc).__name__}: {exc}); install it into the image or set {ENV_EXT_DIR}") from exc
    if not callable(getattr(mod, "exl3_moe_coop", None)):
        raise FormatStageRefused("stage gpu_arena refuses EXL3: exllamav3_ext has no exl3_moe_coop (needs ExLlamaV3 >= 1.6.2)")
    _EXT = mod
    return mod


def _n_args(mod: Any, fn: str) -> int:
    """Positional arguments of a pybind function of the extension, read from its signature line (-1 = not a pybind function: a stand-in)."""
    import re

    doc = str(getattr(getattr(mod, fn, None), "__doc__", "") or "")
    nums = [int(x) for x in re.findall(r"arg(\d+):", doc)]
    return max(nums) + 1 if nums else -1


def has_act_limit2(mod: Any) -> bool:
    """ExLlamaV3 >= 1.7: the MoE kernels take a second activation limit (``act_limit2``) -- one argument more than 1.6.7 in both calls."""
    flag = getattr(mod, "formhp_act_limit2", None)                       # (a stand-in says it itself)
    return bool(flag) if flag is not None else _n_args(mod, "exl3_moe_coop") >= 37   # (1.6.7: 36)


def kind_words(shards: int, mod: Any) -> Tuple[bool, int, int, float]:
    """``(gated, act word of exl3_moe_coop, act word of exl3_moe, act limit)`` of an arena with ``shards`` matrices in the first GEMM; a one-matrix
    arena on an extension without its activation is refused by name (it would be computed as plain relu^2: another model)."""
    from flliper.srt.expfmt.entry import current_kind

    clamp = float(current_kind().clamp)
    if int(shards) == 2:
        return True, ACT_SILU, ACT_SILU, clamp                 # (0.0 = no limit; DeepSeek V4 / V4.1: swiglu_limit)
    if not clamp > 0.0:
        raise FormatStageRefused("stage gpu_arena refuses a one-matrix EXL3 arena: the boot's expert kind has no activation clamp")
    if not has_act_limit2(mod):
        raise FormatStageRefused("stage gpu_arena refuses one-matrix EXL3 experts: this exllamav3_ext has no clamped relu^2 (needs ExLlamaV3 >= 1.7.5)")
    return False, COOP_ACT_CLAMPED_RELU2, MOE_ACT_CLAMPED_RELU2_NOGATE, clamp


def rows_per_launch(top_k: int) -> int:
    n = MAX_SLOTS // int(top_k)
    if n < 1:
        raise FormatStageRefused(f"stage gpu_arena refuses EXL3 at top-k {top_k}: one row has more slots than the kernel's {MAX_SLOTS}")
    return n


def launches_per_layer(rows: int, top_k: int) -> int:
    """Kernel starts of one tier call: per row chunk two (gate/up + activation, down + reduce), plus the rotation launch from two rows on."""
    per, n = rows_per_launch(top_k), 0
    for r0 in range(0, int(rows), per):
        n += 2 + (1 if min(per, int(rows) - r0) > 1 else 0)
    return n


def _row(t: torch.Tensor, what: str) -> Tuple[int, int]:
    """(address of slot 0, bytes from one slot to the next) of an arena field [S, ...]."""
    if t.dim() < 2 or not t[0].is_contiguous():
        raise FormatStageRefused(f"EXL3 arena field {what}: a slot is not one contiguous run of bytes ({tuple(t.shape)}, strides {tuple(t.stride())})")
    return int(t.data_ptr()), int(t.stride(0)) * int(t.element_size())


def pointer_tables(block) -> Tuple[torch.Tensor, ...]:
    """The nine int64 [S] tables of ``block`` on its device, in the kernel's order: gate (trellis, suh, svh), up (...), down (...).
    A one-matrix arena has no gate: its gate tables are the up tables (the kernel does not read them, ``gated`` False).
    Gate is index 0, up index 1 of the ``w13`` / ``su13`` / ``sv13`` fields; down is ``w2`` / ``su2`` / ``sv2``."""
    f = {n: _row(getattr(block, n), n) for n in ("w13", "w2", "su13", "sv13", "su2", "sv2")}
    s = int(block.num_experts)
    key = (str(block.w13.device), s) + tuple(f[n] for n in sorted(f))
    got = _PINNED.get(key)
    if got is not None:
        return got
    got = _TABLES.get(key)
    if got is not None:
        if _capturing():
            _PINNED[key] = got                                   # a recorded launch holds these addresses for the run
        else:
            _TABLES[key] = _TABLES.pop(key)                      # used now: the last one to go
        return got
    dev = block.w13.device
    ar = torch.arange(s, dtype=torch.int64, device=dev)

    def tab(name: str, inner: int = 0) -> torch.Tensor:
        base, step = f[name]
        return (ar * step + (base + inner)).contiguous()

    half13 = int(block.w13[0, 0].numel()) * 2                    # bytes of one projection's trellis (int16)
    hsu, hsv = int(block.su13.shape[-1]) * 2, int(block.sv13.shape[-1]) * 2
    if int(block.w13.shape[1]) == 1:
        half13 = hsu = hsv = 0
    out = (tab("w13"), tab("su13"), tab("sv13"), tab("w13", half13), tab("su13", hsu), tab("sv13", hsv), tab("w2"), tab("su2"), tab("sv2"))
    if len(_TABLES) >= _TABLES_MAX:
        _TABLES.pop(next(iter(_TABLES)))
    _TABLES[key] = out
    if _capturing():
        _PINNED[key] = out
    return out


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 -- no CUDA: nothing is recorded
        return False


#: formhp-exl3-1121 -- the kernels' PERSISTENT work buffers on the host card as ONE named plan post (formhp_vram_ledger
#: ``EXL3_BUFFERS_ITEM``, a host side item like "copy-ahead slots"): the plan leaves their room, the distributor knows them.
#: no allocation the distributor does not know of -- an OOM is a booking error.
#: Measured on the 5090 (boot X3A15, 21.11., the three buffers named apart): the tier call's scratch 26 MiB (decode rows; a
#: prefill chunk's larger output rows are part of the chunk's measured need), the grouped kernel's buffers 91 MiB, the fixed layers'
#: unpack scratch 60 MiB.
#: NOT a runtime ``hold``: FINDING boots X3A15: the three buffers were booked with a plain hold AFTER they were
#: allocated; a plain hold is a transient that is still to come, so the ledger took their 161 MiB off the free VRAM a second time,
#: refused the warm-up's seats and sampling graph sweeps (``SWEEP REFUSED ... minus 161 MiB already open``) and the boot ended
#: ``CXXWARM BOOT FAIL`` -- rounds of bs 4-8 with sampling ran in Python. X3A13 (no hold) had ``BOOT OK``.
PLAN_SCRATCH_MIB, PLAN_GROUPED_MIB, PLAN_UNPACK_MIB = 26, 91, 60
#: ... and the fixed layers' bundle buffers (layers/quantization/exl3 ``_BUNDLE_BUF``): the parts' outputs and input slabs of the three
#: module shapes for every row count 2..32 -- 496 rows x (42 + 43 + 13 KiB) = 48 MiB when every row count occurred (8 MiB for the
#: usual 8 / 16 / 24 / 32)
PLAN_BUNDLE_MIB = 48
#: ... and the n-gram table's row decode on the card (models/qwen4_exp_ple_exl3.decode_rows): ``DECODE_STEP_ROWS`` = 8192 rows a step,
#: ``step_peak_bytes`` = 18 MiB at the real table's width (K 6, 160 values a row), in the allocator's 2-MiB blocks; whatever the
#: prefill chunk (up to X3A19 a whole chunk ran in one step: ~1.5 GiB unbooked -> OOM, boot dead)
PLAN_PLE_DECODE_MIB = 24
#: ... and the fused shared expert's work buffers (layers/quantization/exl3 ``_MLP_BUF``): 64 rows x (2 x 2560 + 3 x 640) fp16 + 2 x 2560
#: fp32 + counters = 2.1 MiB
PLAN_MLP_FUSED_MIB = 3


def host_work_buffers_plan_mib() -> int:
    """MiB the plan books on the HOST card for this module's persistent work buffers (a pure function of the switches and the model's profile: every rank
    solves the same plan): the tier scratch, the grouped kernel's buffers when it is on, the fixed layers' unpack scratch when the
    transient unpack is on; rounded up to 8 MiB. The sizes above are those of the model they were measured on; another one names its own in its profile
    (``exl3_buffers_mib``: ``unpack`` / ``bundle`` / ``ple``)."""
    from flliper.srt.formhp_plan import model_profile

    own = dict(model_profile().get("exl3_buffers_mib") or {})
    unpack, bundle, ple = (int(own.get(k, v)) for k, v in (("unpack", PLAN_UNPACK_MIB), ("bundle", PLAN_BUNDLE_MIB), ("ple", PLAN_PLE_DECODE_MIB)))
    mib = PLAN_SCRATCH_MIB + ple + PLAN_MLP_FUSED_MIB + (PLAN_GROUPED_MIB if grouped_on() else 0)
    try:
        from flliper.srt.layers.quantization import exl3 as _q

        if int(_q.unpack_min_rows()) > 0:
            mib += unpack
        if _q.bundle_on():
            mib += bundle
    except Exception:  # noqa: BLE001 -- the quantization module not importable (a peer-only process): booked as if on
        mib += unpack + bundle
    return (int(mib) + 7) // 8 * 8


def _scratch(dev: torch.device, hidden: int, inter: int, rows: int) -> Dict[str, torch.Tensor]:
    """The kernel's work buffers for up to MAX_SLOTS slots and ``rows`` output rows on ``dev``. NO buffer handed out once is ever freed: a captured
    CUDA graph (a peer's decode round, the host's window) keeps writing to the addresses it was recorded with.
    formhp-422b-1222, boot4: the first prefill window asked for more output rows, the WHOLE set was replaced, its memory went back to the
    allocator and became pointer tables of the streamed experts; 58 decode replays later the next prompt read a zeroed table (3080, Xid 31, MMU fault at
    address 0). The slot buffers never depend on the rows (a cooperative launch has at most MAX_SLOTS slots, so at most MAX_SLOTS rows); only ``out``
    grows, and the narrower ones stay alive."""
    key = (str(dev), int(hidden), int(inter))
    f16, f32 = torch.float16, torch.float32
    got = _SCRATCH.get(key)
    if got is None:
        ctr_len = MAX_SLOTS * (inter // 128) + MAX_SLOTS * (hidden // 128) + 2 + (MAX_SLOTS + 1) + MAX_SLOTS       # exl3_moe_coop_ctr_len
        got = {"had_g": torch.zeros((MAX_SLOTS, hidden), dtype=f16, device=dev), "had_u": torch.zeros((MAX_SLOTS, hidden), dtype=f16, device=dev),
               "gu_g": torch.zeros((MAX_SLOTS, inter), dtype=f16, device=dev), "gu_u": torch.zeros((MAX_SLOTS, inter), dtype=f16, device=dev),
               "act": torch.zeros((MAX_SLOTS, inter), dtype=f16, device=dev), "d_out": torch.zeros((MAX_SLOTS, hidden), dtype=f32, device=dev),
               "ctr": torch.zeros((ctr_len,), dtype=torch.int32, device=dev), "out": torch.zeros((MAX_SLOTS, hidden), dtype=f32, device=dev)}
        _SCRATCH[key] = got
    if int(rows) <= int(got["out"].shape[0]):
        return got
    outs = _WIDE_OUT.setdefault(key, [])
    wide = next((o for o in outs if int(o.shape[0]) >= int(rows)), None)
    if wide is None:
        n = MAX_SLOTS
        while n < int(rows):
            n *= 2                                                  # (few widths: every one stays for the run)
        wide = torch.zeros((n, hidden), dtype=f32, device=dev)
        outs.append(wide)
    return {**got, "out": wide}


#: rows of ONE grouped launch = the fused kernel's row capacity per expert. A token picks an expert at most once, so no expert of a
#: chunk of this many rows can exceed it: the counts stay on the device (no host readback) and nothing is reconstructed.
FUSED_ROWS = 256
ENV_GROUPED = "FLLIPER_EXL3_MOE_GROUPED"
#: rows from which a tier call runs grouped: the FLOOR of the rule below (a measurement arm lifts it; no call under it runs grouped).
#: Measured on the 5090 (21.11., 24 real experts, top-10): 27 rows grouped 0.41 ms against 0.18 ms in cooperative chunks, 256 rows
#: 0.69 / 1.51 ms, 1024 rows 2.9 / 6.0 ms.
GROUPED_MIN_ROWS = 26
ENV_GROUPED_MIN_ROWS = "FLLIPER_EXL3_MOE_GROUPED_MIN_ROWS"
#: cooperative launches a tier call may take before the grouped kernel runs it (moe 7): from the THIRD launch on it is grouped.
#: MEASURED boot gap X3A37 (22.11., 24 real experts, top-10 = 25 rows a cooperative launch; 30 calls before the clock, the best
#: of alternating series; ms a tier call, grouped / cooperative):
#:   rows       27          40          48          56          64          72         256
#:   5090   0.345/0.177 0.357/0.245 0.342/0.277 0.343/0.352 0.358/0.371 0.352/0.413 0.694/1.511
#:   3080   0.374/0.345 0.413/0.429 0.492/0.522 0.506/0.700 0.570/0.732 0.591/0.819 1.470/2.931
#: Two cooperative launches (26..50 rows: five and six seats) are faster on the 5090 and level on the 3080; the third launch (51+ rows)
#: is where the grouped kernel wins -- level on the 5090, 28-38 % on the 3080. The bound of before (64 rows) left seven seats' rounds
#: (56 rows) on three cooperative launches a card: 0.700 instead of 0.506 ms a tier call on a 3080.
GROUPED_FROM_LAUNCH = 3


def grouped_min_rows(per: int) -> int:
    """The rows from which a tier call runs grouped, for ``per`` rows a cooperative launch (``rows_per_launch``): the first row count
    that needs ``GROUPED_FROM_LAUNCH`` cooperative launches, never under ``GROUPED_MIN_ROWS``. ``FLLIPER_EXL3_MOE_GROUPED_MIN_ROWS``
    = a fixed row count (a measurement arm; top-10: 51 = this rule, 64 = the bound of before)."""
    raw = str(os.environ.get(ENV_GROUPED_MIN_ROWS, "") or "").strip()
    if raw:
        try:
            return max(2, int(float(raw)))
        except ValueError:
            pass
    return max(int(GROUPED_MIN_ROWS), (GROUPED_FROM_LAUNCH - 1) * int(per) + 1)
_FUSED: Dict[tuple, Dict[str, torch.Tensor]] = {}


def grouped_on() -> bool:
    """The grouped kernel for tier calls from :func:`grouped_min_rows` rows on (default ON; ``FLLIPER_EXL3_MOE_GROUPED=0`` = the
    cooperative kernel in row chunks for every call, a measurement arm).

    Measured on the 5090 at a card's real arena width (168 slots of a layer, top-10, 40 % of the lanes on other tiers; boot gap X3A12,
    test_formhp_exl3_device_1121): 72 rows 0.69 against 0.79 ms, 256 rows 0.78 / 2.78 ms, 832 rows 3.0 / 9.1 ms, 4096 rows 12.1 / 44.1 ms.
    It was switched off for one image (X3A12) on a wrong reading of boot X3A11 -- the 4.4 s per prefill window there were the cold
    stream's fall-back to the CPU engine (``Exl3ArenaBlock.nbytes``), not this kernel."""
    return str(os.environ.get(ENV_GROUPED, "1")).strip().lower() not in ("0", "false", "off", "no")


def _fused_buffers(dev: torch.device, hidden: int, inter: int, top_k: int) -> Dict[str, torch.Tensor]:
    """The grouped kernel's work buffers on ``dev`` (allocated once per geometry): one row block per concurrent expert group, the
    slot scratch of one chunk and the token index of every assignment."""
    key = (str(dev), int(hidden), int(inter), int(top_k))
    got = _FUSED.get(key)
    if got is None:
        idx = dev.index if dev.index is not None else (torch.cuda.current_device() if dev.type == "cuda" else 0)
        c = int(ext().exl3_moe_max_concurrency(int(idx)))
        if c < 1:
            raise FormatStageRefused(f"stage gpu_arena refuses EXL3: exl3_moe_max_concurrency({idx}) = {c}")
        f16 = torch.float16
        got = {"sg": torch.zeros((c, FUSED_ROWS, hidden), dtype=f16, device=dev), "su": torch.zeros((c, FUSED_ROWS, hidden), dtype=f16, device=dev),
               "ig": torch.zeros((c, FUSED_ROWS, inter), dtype=f16, device=dev), "iu": torch.zeros((c, FUSED_ROWS, inter), dtype=f16, device=dev),
               "scratch": torch.zeros((FUSED_ROWS * top_k, hidden), dtype=torch.float32, device=dev),
               "tok": torch.arange(FUSED_ROWS, dtype=torch.int64, device=dev).repeat_interleave(top_k).contiguous(),
               "pos": torch.arange(FUSED_ROWS * top_k, dtype=torch.int64, device=dev)}
        _FUSED[key] = got
    return got


def fused_buffer_bytes(dev: torch.device, hidden: int, inter: int, top_k: int) -> int:
    """Bytes the grouped path holds on ``dev`` once it ran (a fixed post of the card, not a per-call transient)."""
    return int(sum(t.numel() * t.element_size() for t in _fused_buffers(dev, hidden, inter, top_k).values()))


def _grouped(m, x: torch.Tensor, sel: torch.Tensor, rw: torch.Tensor, slots: int, inter: int, tabs, k13: float, k2: float, mcg: bool, mul1: bool,
             out: torch.Tensor, act: int = ACT_SILU, limit: float = 0.0, lim2: Tuple[float, ...] = ()) -> None:
    """``out[t] = sum over the local lanes of t`` through ExLlamaV3's fused MoE kernel (``exl3_moe``: the lanes sorted by expert, every
    expert decoded ONCE per chunk for all its rows) and its fixed-order gather -- ExLlamaV3's own all-fused path
    (modules/block_sparse_mlp.py), per chunk of FUSED_ROWS rows. Lanes of another tier (id outside [0, slots)) and zero weights go to
    the sentinel bucket: never computed, never gathered."""
    rows, top_k = int(sel.shape[0]), int(sel.shape[1])
    fb = _fused_buffers(x.device, int(x.shape[1]), int(inter), top_k)
    for r0 in range(0, rows, FUSED_ROWS):
        r1 = min(rows, r0 + FUSED_ROWS)
        n = (r1 - r0) * top_k
        fe = sel[r0:r1].reshape(-1)
        fw = rw[r0:r1].reshape(-1)
        fe = torch.where((fe >= 0) & (fe < slots) & (fw != 0), fe, torch.full_like(fe, slots))
        order = _recon.short_keys(fe, slots).argsort()
        token_sorted = fb["tok"][:n][order]
        weight_sorted = fw[order].contiguous()
        count = torch.zeros((slots + 1,), dtype=torch.int64, device=x.device).scatter_add_(0, fe, torch.ones_like(fe))
        inv = torch.empty_like(order).scatter_(0, order, fb["pos"][:n])
        start = torch.cumsum(count, 0) - count                     # slot base = position of the expert's first sorted assignment
        kind = (count[:slots] > 0).to(torch.int64)
        o = out[r0:r1]
        o.zero_()
        scratch = fb["scratch"][:n]
        m.exl3_moe(x[r0:r1], o, count, token_sorted, weight_sorted, fb["sg"], fb["su"], fb["ig"], fb["iu"], act, k13, k13, k2,
                   tabs[0], tabs[1], tabs[2], tabs[3], tabs[4], tabs[5], tabs[6], tabs[7], tabs[8], mcg, mul1, mcg, mul1, mcg, mul1, limit,
                   *lim2, -1, scratch, start, 1, FUSED_ROWS, 16, *((None,) if lim2 else ()))
        base = start[:slots].contiguous()
        m.exl3_moe_gather(o, scratch, fe, inv, base, base, kind, weight_sorted)


ENV_WIDE = "FLLIPER_EXL3_MOE_WIDE"


def wide_on() -> bool:
    """One grouped launch for a tier call of more than ``FUSED_ROWS`` rows (default ON; 0 = a launch per FUSED_ROWS rows, a measurement arm)."""
    return str(os.environ.get(ENV_WIDE, "1")).strip().lower() not in ("0", "false", "off", "no")


ENV_TILES = "FLLIPER_EXL3_MOE_TILES"
ONE_TILE = ((1, FUSED_ROWS, 16),)
#: 422b-1227: (fewest rows, most rows, rows a tile) of the launches a prompt's window makes, largest first -- ExLlamaV3's MTILE_T1 / MTILE_T2 (modules/block_sparse_mlp.py, v1.7.5, MIT)
ROW_TILES = ((33, FUSED_ROWS, 64), (17, 32, 32), (1, 16, 16))


def row_tiles(dev: Any, mul1: bool) -> Tuple[Tuple[int, int, int], ...]:
    """The launches of one grouped call. The kernel decodes an expert's weights once a TILE of rows, and it was always asked for tiles of 16: right for a decode round, where an expert has a handful of rows.
    In a prompt's window it has 57 (a 3080's sub-chunk of 2 048 rows) to 350 (the 5090's own in 6 121); ExLlamaV3 has the same kernel with tiles of 32 and 64 rows and takes it there: "for dims that are
    multiples of 256 they still beat the N = 256 16-row tiling by ~20% at 24+ rows per expert" (exl3_moe.cu). It asks the host for each expert's row count to know how many are in each range; this host
    is tens of ms ahead of its card and would stand for the answer. Not needed: every launch skips the experts outside its range by the counts on the card, ``num_active`` -1 = "unknown".
    Only where those instances exist: the mul1 codebook, Ampere and later. ``FLLIPER_EXL3_MOE_TILES=0`` (also in the switch file) = one launch, 16 rows a tile, as before."""
    if not mul1 or str(os.environ.get(ENV_TILES, "1") or "1").strip().lower() in ("0", "false", "off", "no"):
        return ONE_TILE
    dev = torch.device(dev)
    if dev.type == "cuda" and int(torch.cuda.get_device_properties(dev).major) < 8:
        return ONE_TILE
    return ROW_TILES


def _grouped_wide(m, x: torch.Tensor, sel: torch.Tensor, rw: torch.Tensor, slots: int, inter: int, tabs, k13: float, k2: float, mcg: bool, mul1: bool,
                  out: torch.Tensor, act: int = ACT_SILU, limit: float = 0.0, lim2: Tuple[float, ...] = ()) -> None:
    """:func:`_grouped` for ANY number of rows in ONE launch. The kernel's bound is ``FUSED_ROWS`` rows per EXPERT, not per call (exl3_moe_kernel.cuh:
    ``if (token_count > max_tokens_per_expert) continue``); a launch per 256 rows decodes every touched expert again in every launch. Device nacht10
    23.12., 3 414 rows of text: 320 waves x 14 launches, tier=4 264 of the pass's 5 989 ms on the scheduler thread, while a wave of 32 streamed experts
    holds ~6 % of the lanes. Here an expert with more rows is ``parts`` experts of at most FUSED_ROWS rows over the SAME nine addresses (the empty
    ones are skipped by the kernel's scan), so nothing is read back to the host. Without ``output_scratch`` the kernel adds the weighted
    rows into ``out`` itself (atomic adds: the sum's order is free, no scratch as large as the lanes)."""
    rows, top_k = int(sel.shape[0]), int(sel.shape[1])
    fb = _fused_buffers(x.device, int(x.shape[1]), int(inter), top_k)
    parts = -(-rows // FUSED_ROWS)                                  # a token picks an expert at most once: no expert has more rows than the call
    fe, fw = sel.reshape(-1), rw.reshape(-1)
    fe = torch.where((fe >= 0) & (fe < slots) & (fw != 0), fe, torch.full_like(fe, slots))
    fe_sorted, order = _recon.short_keys(fe, slots).sort()
    fe_sorted = fe_sorted.to(fe.dtype)
    count = torch.zeros((slots + 1,), dtype=torch.int64, device=x.device).scatter_add_(0, fe, torch.ones_like(fe))
    start = torch.cumsum(count, 0) - count
    rank = torch.arange(int(fe.numel()), dtype=torch.int64, device=x.device) - start[fe_sorted]
    part = torch.where(fe_sorted < slots, fe_sorted * parts + rank // FUSED_ROWS, torch.full_like(fe_sorted, slots * parts))
    count_p = torch.zeros((slots * parts + 1,), dtype=torch.int64, device=x.device).scatter_add_(0, part, torch.ones_like(part))
    t = [a.repeat_interleave(parts) for a in tabs]
    out.zero_()
    tok, w = order // top_k, fw[order].contiguous()
    for lo, hi, tile in row_tiles(x.device, mul1):
        m.exl3_moe(x, out, count_p, tok, w, fb["sg"], fb["su"], fb["ig"], fb["iu"], act, k13, k13, k2,
                   t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], mcg, mul1, mcg, mul1, mcg, mul1, limit,
                   *lim2, -1, None, None, lo, hi, tile, *((None,) if lim2 else ()))


# ---- the whole-matrix path of a prompt: an expert with many rows is unpacked ONCE and multiplied in one GEMM ------------------------------------------
#: ``int8`` = weights and activations of the hot experts in 8 bits, ``fp16`` = the same path in fp16, unset / ``0`` = the grouped kernel for every
#: expert. Chosen per server; a decode round, a recorded graph, the CPU tier and an sm_70 card never take it.
ENV_PF_UNPACK = "FLLIPER_EXL3_PREFILL_UNPACK"
#: rows of ONE expert from which it is unpacked (a number for every card, or empty = the table below)
ENV_PF_UNPACK_MIN = "FLLIPER_EXL3_PREFILL_UNPACK_MIN_ROWS"
#: by (mode, sm_120 or not); measured on a 5090 and a 3080, real 2.5-bit experts 5120 -> 2304, windows of 2048 / 4096 / 8192 rows
PF_UNPACK_MIN = {("int8", True): 160, ("int8", False): 64, ("fp16", True): 192, ("fp16", False): 96}
#: rows of one launch: bounds the work buffers (:func:`pf_unpack_bytes`), an expert with more takes several
PF_UNPACK_ROWS = 1024
_PF_BUF: Dict[tuple, Dict[str, torch.Tensor]] = {}
#: calls, experts and rows the path took since the start (read by a log line or a test)
PF_UNPACK_COUNT = {"calls": 0, "experts": 0, "rows": 0}


def pf_unpack_mode() -> str:
    raw = str(os.environ.get(ENV_PF_UNPACK, "") or "").strip().lower()
    if raw in ("", "0", "off", "false", "no"):
        return ""
    if raw not in ("int8", "fp16"):
        raise FormatStageRefused(f"{ENV_PF_UNPACK}={raw!r}: int8, fp16 or 0")
    return raw


def pf_unpack_min_rows(mode: str, dev: torch.device) -> int:
    raw = str(os.environ.get(ENV_PF_UNPACK_MIN, "") or "").strip()
    if raw:
        return max(1, int(raw))
    return PF_UNPACK_MIN[(mode, int(torch.cuda.get_device_properties(dev).major) >= 10)]


def pf_unpack_bytes(hidden: int, inter: int, mode: str) -> int:
    """Bytes of the path's work buffers on one card (kept from the first call on: the plan books them)."""
    if not mode:
        return 0
    r, h, i = PF_UNPACK_ROWS, int(hidden), int(inter)
    fixed = r * h * (2 + 4) + 2 * r * i * 2 + h * i * (1 if mode == "int8" else 2)
    return fixed + (r * max(h, i) + r * 4 if mode == "int8" else r * i * 2)


def _pf_buffers(dev: torch.device, hidden: int, inter: int, mode: str) -> Dict[str, torch.Tensor]:
    key = (str(dev), int(hidden), int(inter), mode)
    got = _PF_BUF.get(key)
    if got is None:
        r, h, i = PF_UNPACK_ROWS, int(hidden), int(inter)
        e = lambda n, t: torch.empty((n,), dtype=t, device=dev)   # noqa: E731
        got = {"x": e(r * h, torch.float16), "y": e(r * h, torch.float32), "g": e(r * i, torch.float16), "u": e(r * i, torch.float16),
               "w": e(h * i, torch.int8 if mode == "int8" else torch.float16)}
        if mode == "int8":
            got.update(q=e(r * max(h, i), torch.int8), s=e(r, torch.float32))
        else:
            got["a"] = e(r * i, torch.float16)
        _PF_BUF[key] = got
    return got


def _pf_expert(m, arena, e: int, x: torch.Tensor, b: Dict[str, torch.Tensor], mode: str, limit: float) -> torch.Tensor:
    """fp32 [rows, hidden] of ONE expert (in the work buffer ``y``: read it before the next call)."""
    r, h, i = int(x.shape[0]), int(arena.hidden), int(arena.inter)
    k13, k2, two = float(arena.k13), float(arena.k2), int(arena.w13.shape[1]) == 2
    first = [("g", 0), ("u", 1)] if two else [("u", 0)]
    mid = {n: b[n][: r * i].view(r, i) for n, _ in first}
    y = b["y"][: r * h].view(r, h)
    if mode == "int8":
        q, s = b["q"], b["s"][:r]
        for n, j in first:
            qx, w = q[: r * h].view(r, h), b["w"].view(i, h)
            m.had_r_128_quant_int8(x, qx, s, arena.su13[e, j], 1.0)
            ws = m.reconstruct_int8_slice(w, arena.w13[e, j], k13, False, True, 0)
            m.igemm_had_dequant(qx, w, mid[n], s, arena.sv13[e, j], ws)
        qa, w = q[: r * i].view(r, i), b["w"].view(h, i)
        if two:
            m.act_mul_had_r_128_quant_int8(mid["g"], mid["u"], qa, s, arena.su2[e], 0, float(limit), 1.0)
        else:
            m.had_r_128_quant_int8(_one_matrix_act(mid["u"], limit), qa, s, arena.su2[e], 1.0)
        ws = m.reconstruct_int8_slice(w, arena.w2[e], k2, False, True, 0)
        m.igemm_had_dequant(qa, w, y, s, arena.sv2[e], ws)
        return y
    for n, j in first:
        w = b["w"].view(h, i)
        m.reconstruct_had_slice(w, arena.w13[e, j], arena.su13[e, j], arena.sv13[e, j], k13, False, True, 0)
        m.hgemm_recon(x, w, mid[n])
    if two:
        g, u = mid["g"], mid["u"]
        if limit > 0.0:
            g.clamp_(max=float(limit))
            u.clamp_(-float(limit), float(limit))
        a = torch.mul(torch.nn.functional.silu(g, inplace=True), u, out=b["a"][: r * i].view(r, i))
    else:
        a = _one_matrix_act(mid["u"], limit)
    w = b["w"].view(i, h)
    m.reconstruct_had_slice(w, arena.w2[e], arena.su2[e], arena.sv2[e], k2, False, True, 0)
    m.hgemm_recon(a, w, y)
    return y


def _one_matrix_act(u: torch.Tensor, limit: float) -> torch.Tensor:
    v = u.float()
    return (float(limit) * torch.tanh(torch.relu(v) / float(limit))).square().to(torch.float16)


def _pf_unpacked(m, x: torch.Tensor, arena, sel: torch.Tensor, rw: torch.Tensor, slots: int, mode: str, limit: float):
    """``(sel without the hot experts' lanes, add)``: ``add(out)`` adds the hot experts' weighted rows into ``out``; None = no expert has enough rows.
    The number of rows an expert has decides, so the counts are read on the host ONCE a call."""
    fe, top_k = sel.reshape(-1), int(sel.shape[1])
    fe = torch.where((fe >= 0) & (fe < slots) & (rw.reshape(-1) != 0), fe, torch.full_like(fe, slots))
    least = pf_unpack_min_rows(mode, x.device)
    count = torch.zeros((slots + 1,), dtype=torch.int64, device=x.device).scatter_add_(0, fe, torch.ones_like(fe))
    n = count[:slots].tolist()
    hot = [e for e in range(slots) if n[e] >= least]
    if not hot:
        return None
    is_hot = torch.zeros((slots + 1,), dtype=torch.bool)
    is_hot[hot] = True
    rest = torch.where(is_hot.to(x.device, non_blocking=True)[fe], torch.full_like(fe, slots), fe).view(sel.shape)
    order = _recon.short_keys(fe, slots).argsort(stable=True)
    start, at = {}, 0
    for e in range(slots):
        start[e], at = at, at + n[e]
    rows, lanes = order // top_k, rw.reshape(-1).to(torch.float32).index_select(0, order)[:, None]      # a token picks an expert at most once: every row once
    buf = _pf_buffers(x.device, int(arena.hidden), int(arena.inter), mode)
    PF_UNPACK_COUNT["calls"] += 1
    PF_UNPACK_COUNT["experts"] += len(hot)
    PF_UNPACK_COUNT["rows"] += sum(n[e] for e in hot)

    def add(out: torch.Tensor) -> None:
        h = int(arena.hidden)
        for e in hot:
            for a in range(start[e], start[e] + n[e], PF_UNPACK_ROWS):
                r = min(PF_UNPACK_ROWS, start[e] + n[e] - a)
                row = rows[a: a + r]
                xe = torch.index_select(x, 0, row, out=buf["x"][: r * h].view(r, h))
                y = _pf_expert(m, arena, e, xe, buf, mode, limit)
                out.index_add_(0, row, y.mul_(lanes[a: a + r]))

    return rest, add


def masked_moe(hidden_states: torch.Tensor, arena, ids_local: torch.Tensor, topk_weights: torch.Tensor, mode: Optional[str] = None,
               workspace: Optional[torch.Tensor] = None, inplace: bool = False, routed_scaling_factor: Optional[float] = None, *,
               masked_weights: bool = False, out_fp32: bool = False, add=None) -> torch.Tensor:
    """Partial MoE output of ONE tier over an EXL3 arena: ``sum over lanes with ids_local >= 0`` of ``w * down(silu(gate(x)) * up(x))``
    (a one-matrix arena: ``w * down((c tanh(relu(up(x)) / c))^2)``, :func:`kind_words`). The contract of ``formhp_marlin_grouped.marlin_masked_moe``: lanes with id -1 contribute exactly 0; [T, H] in the input's dtype, or
    fp32 with ``out_fp32`` plus ``add`` (a tensor or a thunk evaluated after the experts). ``mode`` / ``workspace`` / ``inplace`` /
    ``masked_weights`` are the Marlin chain's knobs and change nothing here (the kernel masks by id and by a zero weight itself)."""
    if add is not None and not out_fp32:
        raise ValueError("an add needs out_fp32 (the host total)")
    m = ext()
    if hidden_states.dim() != 2 or ids_local.dim() != 2 or tuple(topk_weights.shape) != tuple(ids_local.shape):
        raise ValueError(f"EXL3 tier call: hidden {tuple(hidden_states.shape)}, ids {tuple(ids_local.shape)}, weights {tuple(topk_weights.shape)}")
    rows, hidden = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    top_k = int(ids_local.shape[1])
    if hidden != int(arena.hidden) or int(ids_local.shape[0]) != rows:
        raise ValueError(f"EXL3 tier call: {rows} rows of width {hidden} against an arena of width {int(arena.hidden)} and {int(ids_local.shape[0])} id rows")
    mcg, mul1 = _CB[str(arena.codebook)]
    tabs = pointer_tables(arena)
    sc = _scratch(hidden_states.device, hidden, int(arena.inter), rows)
    x = hidden_states if hidden_states.dtype == torch.float16 else hidden_states.to(torch.float16)
    sel = ids_local.to(torch.int64)
    rw = topk_weights.to(torch.float16)
    slots, per = int(arena.num_experts), rows_per_launch(top_k)
    k13, k2 = float(arena.k13), float(arena.k2)
    gated, act_c, act_m, limit = kind_words(int(arena.w13.shape[1]), m)
    lim2 = (0.0,) if has_act_limit2(m) else ()
    grouped = mul1 and grouped_on() and callable(getattr(m, "exl3_moe", None))
    if grouped:
        # its work buffers exist from the card's FIRST tier call on (the eager warm-up of a boot) -- never first allocated inside a
        # CUDA-graph capture, whose private pool a cached buffer must not come from
        _fused_buffers(hidden_states.device, hidden, int(arena.inter), top_k)
    hot = None
    mode = pf_unpack_mode() if grouped and rows > FUSED_ROWS else ""      # (a prompt's window only)
    if mode and not _capturing():
        hot = _pf_unpacked(m, x.contiguous(), arena, sel, rw, slots, mode, limit)
        if hot is not None:
            sel = hot[0]
    n_rows = _recon.known()      # the host knows every place's row count (exl3_recon.rows_known): the experts with many rows are unpacked together, a few at a time
    many = _recon.hot(m, n_rows, mul1, gated) if n_rows is not None and grouped and hot is None and not _capturing() else []
    whole = sel
    if many and any(n and e not in set(many) for e, n in enumerate(n_rows)):
        few = torch.ones((slots + 1,), dtype=torch.bool)
        few[many] = False
        sel = torch.where(few.to(x.device, non_blocking=True)[torch.where((sel >= 0) & (sel < slots), sel, torch.full_like(sel, slots))], sel, torch.full_like(sel, -1))
    elif many:
        sel = None                                       # nobody is left for the grouped kernel
    if sel is None:
        sc["out"][:rows].zero_()
    elif rows > per and rows >= grouped_min_rows(per) and grouped:
        # more rows than one cooperative launch: the grouped kernel (FINDING 21.11.: the cooperative kernel in 25-row chunks made a
        # 4096-row tier call 164 launches and a bs 8 verify round 3 per layer and card)
        if rows > FUSED_ROWS and wide_on():
            _grouped_wide(m, x.contiguous(), sel, rw, slots, int(arena.inter), tabs, k13, k2, mcg, mul1, sc["out"][:rows], act_m, limit, lim2)
        else:
            _grouped(m, x.contiguous(), sel, rw, slots, int(arena.inter), tabs, k13, k2, mcg, mul1, sc["out"], act_m, limit, lim2)
    else:
        for r0 in range(0, rows, per):
            r1 = min(rows, r0 + per)
            m.exl3_moe_coop(x[r0:r1], sel[r0:r1], rw[r0:r1], 0, slots, hidden, tabs[0], tabs[1], tabs[2], tabs[3], tabs[4], tabs[5],
                            tabs[6], tabs[7], tabs[8], None, None, None, k13, k13, k2, mcg, mul1, act_c, limit, *lim2, gated,
                            sc["had_g"], sc["had_u"], sc["gu_g"], sc["gu_u"], sc["act"], sc["d_out"], sc["ctr"], sc["out"][r0:r1], None, None)
    res = sc["out"][:rows]
    if many:
        _recon.add_experts(m, x.contiguous(), whole, rw, slots, int(arena.inter), tabs, k13, k2, gated, limit, n_rows, res, only=many)
    if hot is not None:
        hot[1](res)
    if routed_scaling_factor is not None and float(routed_scaling_factor) != 1.0:
        res = res * float(routed_scaling_factor)
    if out_fp32:
        if add is not None:
            a = add() if callable(add) else add
            if a is not None:                         # a thunk may answer "nothing to add" (a model whose shared expert is summed elsewhere: Mistral Large 5)
                return res + a.to(torch.float32)
        return res.clone() if res.data_ptr() == sc["out"].data_ptr() else res
    out = res.to(hidden_states.dtype)
    return out.clone() if out.data_ptr() == sc["out"].data_ptr() else out      # never a view of the shared scratch
