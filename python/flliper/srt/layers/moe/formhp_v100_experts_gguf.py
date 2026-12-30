# SPDX-License-Identifier: Apache-2.0
"""formhp_v100_experts_gguf -- GGUF routed experts on a Tesla V100 (sm_70) partner card, in the checkpoint's own ggml blocks
(formhp-v100-formats-1107).

STANDALONE like ``formhp_v100_experts.py`` (the V100 peer runs under ``nvv`` where flliper cannot be imported): torch, numpy, and the
1Cat-vLLM extension ``_C_gguf.abi3.so`` (Apache-2.0, https://github.com/1CatAI/1Cat-vLLM; a ggml-cuda build -- llama.cpp, MIT -- with sm_70
code, 50 sm_70 cubins measured 07.11. with cuobjdump). Load by file path, never through the flliper package.

Nothing is converted and nothing is requantised: the arena of a layer holds the
checkpoint's ggml rows ``[slots, rows, row_bytes]`` per projection, byte for byte; the kernels are llama.cpp's own
(``ggml_moe_mmvq`` / ``ggml_moe_mmq`` = ``mul_mat_id``), so the arithmetic is llama.cpp's: q8_1 activations, integer block dot products,
fp32 scales and sums. Any ggml type those ops take works
(Q4_0 .. Q8_0, Q2_K .. Q6_K, IQ1 .. IQ4, MXFP4, TQ; F16) -- which ones THIS card admits is PROBED at load
(``ggml_dense_upstream_capabilities``, the 1Cat / vLLM admission), never assumed from a list.

Semantics = ``formhp_v100_experts.V100ExpertsGrouped`` (the peer surface): ``partial(layer, h[T, H], topk_ids_global[T, K], topk_w[T, K])``
returns fp32 ``[T, H] = sum_j w[t, j] * expert_{ids[t, j]}(h[t])`` over the lookups THIS card holds; foreign ids add exactly 0 (the host's router
already renormalised over all K). Expert = SwiGLU, ``silu(x Wg^T) * (x Wu^T) @ Wd^T``; the gate / up / down ggml type is the checkpoint's per
layer and per projection.

Activation precision (a SWITCH, formhp_v100_forms ``FLLIPER_FORMHP_ACT_PRECISION``): ``q8_1`` (default for GGUF) = the ggml ops; ``fp16`` =
the A16 reference path: ggml dequantises the slot's blocks to fp16 (``ggml_dequantize_upstream``; one fp16 rounding per value = compute rounding,
the weights in the arena stay the checkpoint's blocks), fp16 GEMMs with fp32 accumulation, fp32 SwiGLU -- 16-bit activations, slow (all slots of the layer, in chunks); a measurement / escape switch, as on the other cards.

Fremdprojekte: llama.cpp ggml-cuda (MIT) through 1Cat-vLLM's ``_C_gguf`` (Apache-2.0); the admission logic (capability bits -> mmvq / mmq /
upstream, the MATRIX_ROW_PADDING storage tail, the gate -> up -> silu -> down chain) follows 1Cat-vLLM's ``gguf_moe.py`` / ``gguf_native.py``.

Not part of this module: the exchange / windows / door (host side), tier tables, placement, the swap lane.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple


def _norm_spare(spare: Any) -> Any:
    """formhp-z2r4-1116: ``spare`` = free local slots per layer beyond its experts -- an int (the same on every layer) or a ``{layer: n}`` mapping (the layer-wise peer headroom: each layer's bought
    slots less ITS OWN experts, not less the fullest layer's)."""
    if isinstance(spare, Mapping):
        return {int(k): max(0, int(v)) for k, v in spare.items()}
    return max(0, int(spare))


def _sp(spare: Any, L: int) -> int:
    """the spare of layer ``L`` (see :func:`_norm_spare`; a layer a mapping does not name has none)."""
    return int(spare.get(int(L), 0)) if isinstance(spare, Mapping) else int(spare)


def _spare_text(spare: Any) -> str:
    if isinstance(spare, Mapping):
        v = [int(x) for x in spare.values()] or [0]
        return f"layer-wise {min(v)}..{max(v)}, {sum(v)} in all"
    return str(int(spare))

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
from flliper.srt import formhp_v100_home  # noqa: E402
from flliper.srt.layers.moe.formhp_v100_forms import MemberCalls  # noqa: E402
from flliper.srt.formhp_vram_haus import PLAN_FREE_MIB  # noqa: E402,F401 -- THE planning corridor (warn below, never refuse because of it): the main distributor's one definition (einecode S2 L1)

DEFAULT_SO_DIR = formhp_v100_home.onecat_dir()
#: llama.cpp's own gates (1Cat gguf_moe): tokens at which mmq (batched tiles) replaces mmvq (per-row vectors); routed rows for the down projection
PREFILL_MMQ_MIN_TOKENS = 64
#: kernel chains (formhp-v100-formats-1107, V100 window 07.11.: the 1Cat MoE MMQ throws "select_moe_kernel ... does not support this
#: type/shape/device" for IQ4_XS / IQ3_S / IQ4_NL at the full-width shapes (K = 640 is no multiple of the MMQ step) although its capability bits
#: say yes): the op for a (type, shape) is MEASURED at load by running it on slot 0 against the dequantised reference, the first of the chain that
#: runs and agrees wins. grouped = dequantise + BLAS per expert (not capturable: prefill only).
DECODE_CHAIN = ("mmvq", "upstream", "mmq")
PREFILL_CHAIN = ("mmq", "upstream", "grouped", "mmvq")
TRIAL_TOL = 3e-2          # rel error of an op against the fp32 product of the dequantised slot-0 rows (q8_1 activations: ~1e-2)
TRIAL_DECODE_TOKENS = 4
TRIAL_PREFILL_TOKENS = 96
#: A16 reference path: experts per dense chunk, tokens per slab
A16_EXPERT_CHUNK = 16
A16_SLAB_TOKENS = 128


def _local_slots(g2l_row, ids):
    """Local slot of every routed id (flat int64 view of ``ids``), -1 = foreign. v100-g2l-neg-1109: an id < 0 (adaptive-K masked verify rows arrive as
    -1) is FOREIGN: ``index_select`` raises on a negative index (CPU IndexError, CUDA device assert), so the mask comes before the index."""
    i = ids.reshape(-1).long()
    return torch.where(i >= 0, g2l_row.index_select(0, i.clamp(min=0)), -1)


#: ggml types whose rows' sum the library takes from the values as they came, and every other card's kernels (gguf_routed, the MMQ's shim in jit_kernel, the processor's rows) from their 8-bit codes
CODE_SUMS, ENV_CODES = (19,), "FLLIPER_FORMHP_V100_GGUF_CODES"


def as_codes_(x: torch.Tensor, ggml_type: int, values: int = 512 * 5120) -> torch.Tensor:
    """``x`` fp16 [n, a multiple of 32] in place, every 32 values as the 8-bit codes a product with ``ggml_type`` makes of them (the largest magnitude is code 127) times their scale. Its codes are the same then, and the sum of the values
    is the sum of the codes: an IQ1_S expert comes to the same here as on the other cards, where it was 1.4e-2 beside them, and is nearer to the exact result (1.0e-2 from it, not 1.8e-2). Launches only; ``values`` at a time,
    so that the memory beside ``x`` is 11 MiB at the most whatever the call has (:func:`slab_bytes` books the rows' and the sums' 6 bytes a value for every row, and nothing but the rows is there yet). ``FLLIPER_FORMHP_V100_GGUF_CODES`` = 0: as it came."""
    if int(ggml_type) not in CODE_SUMS or os.environ.get(ENV_CODES, "1").strip().lower() in ("0", "false", "off", "no"):
        return x
    if not x.is_contiguous():
        raise V100ExpertsError("as_codes_: rows in one piece are asked for")
    for part in x.split(max(1, values // int(x.shape[1]))):
        flat = part.view(-1, 32)
        v = flat.float()
        lo, hi = v.aminmax(dim=1, keepdim=True)
        d = torch.maximum(hi, -lo).div_(127.0)
        flat.copy_(v.div_(torch.where(d == 0, torch.ones_like(d), d)).round_().mul_(d))
    return x


def _weighted(y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``y * w``, and 0 where ``w`` is 0 whatever ``y`` is there: a lane of an expert this card does not hold is computed on slot 0, whose bytes are nobody's (0xFF decodes to NaN, and NaN * 0 is one)."""
    return torch.where(w != 0, y * w, torch.zeros((), dtype=y.dtype, device=y.device))


class V100ExpertsError(RuntimeError):
    pass


def _sibling(name: str):
    """A sibling module of the tree, the normal import (ONE module object per process; einecode S2: was a load by file path)."""
    return importlib.import_module("flliper.srt.layers.moe." + name)


def load_forms():
    return _sibling("formhp_v100_forms")


#: largest T of a decode work (a captured decode bucket): ONE source, formhp_rows.DOOR_ADAPTER_MAX_ROWS (formhp-v100bs32-1109; was a literal 64 here)
DECODE_WORK_MAX_TOKENS = load_forms().decode_rows_cap()


def load_route():
    """formhp_v100_route (torch + triton: lanes / swiglu / combine in a fixed small number of starts, formhp-v100-launches-1107)."""
    return _sibling("formhp_v100_route")


def load_gguf():
    return _sibling("formhp_v100_gguf")


# ------------------------------------------------------------------------------------------------------------------------------------
# the ggml-cuda ops (1Cat-vLLM _C_gguf) -- one small interface, so the slot / route logic runs the same against a CPU reference in tests
# ------------------------------------------------------------------------------------------------------------------------------------
class GgmlOps:
    """llama.cpp's CUDA ops as 1Cat-vLLM ships them for sm_70 (``torch.ops._C_gguf``)."""

    name = "1cat-C_gguf"
    needs_sm70 = True
    REQUIRED = ("ggml_dense_upstream_capabilities", "ggml_moe_mmvq", "ggml_moe_mmq", "ggml_moe_upstream", "ggml_dequantize_upstream")
    #: capability bits of ggml_dense_upstream_capabilities (1Cat kernels/gguf.py admit_moe_fallback)
    BIT_MMVF, BIT_MMF, BIT_MMVQ, BIT_MMQ, BIT_BLAS = 1, 2, 4, 8, 16

    def __init__(self, so_dir: str = DEFAULT_SO_DIR):
        try:   # formhp-einecode LA12d
            from flliper.srt.layers.moe.formhp_v100_extload import load_ext_library
        except ImportError:   # a lean hull without the package (python -I peer): the plain load, as before
            def load_ext_library(path, namespace=None):
                torch.ops.load_library(path)

        load_ext_library(os.path.join(so_dir, "_C_gguf.abi3.so"), "_C_gguf")
        n = torch.ops._C_gguf
        miss = [r for r in self.REQUIRED if not hasattr(n, r)]
        if miss:
            raise V100ExpertsError(f"1Cat extension in {so_dir}: _C_gguf lacks {miss}")
        self._n = n

    def caps(self, matrix: torch.Tensor, probe: torch.Tensor, ggml_type: int, rows: int) -> int:
        return int(self._n.ggml_dense_upstream_capabilities(matrix, probe, int(ggml_type), int(rows)))

    def moe(self, kind: str, x: torch.Tensor, w: torch.Tensor, ids: torch.Tensor, ggml_type: int, rows: int, top_k: int,
            tokens: int) -> torch.Tensor:
        op = {"mmvq": "ggml_moe_mmvq", "mmq": "ggml_moe_mmq", "upstream": "ggml_moe_upstream", "grouped": "ggml_moe_grouped_dense"}[kind]
        return getattr(self._n, op)(x, w, ids, int(ggml_type), int(rows), int(top_k), int(tokens))

    def dequant(self, w2d: torch.Tensor, ggml_type: int, rows: int, cols: int) -> torch.Tensor:
        return self._n.ggml_dequantize_upstream(w2d, int(ggml_type), int(rows), int(cols), torch.float16)


# ------------------------------------------------------------------------------------------------------------------------------------
#: tokens of a prompt these kernels take at a time
SLAB_TOKENS = 2048


def slab_bytes(tokens: int, H: int, I: int, K: int) -> int:
    """What one slab of a prompt takes beside the arena."""
    S = int(tokens)
    R = S * K
    return S * H * 2 + 2 * R * I * 2 + R * I * 4 * 2 + R * I * 2 + R * H * 2 + S * H * 4 + R * H * 4


#: .. and as many where ``gguf_fused_sm70`` serves a prompt's other calls and not this one (:func:`prompt_bytes`)
SLAB_BESIDE = 128


def prompt_bytes(H: int, I: int, K: int, tokens: int = SLAB_TOKENS) -> int:
    """What a prompt's call of ``tokens`` rows takes on this card beside the arena, for whoever books it: its result, and the larger of what ``gguf_fused_sm70`` takes for all of them and the library's products for :data:`SLAB_BESIDE`
    at a time -- the way of a card that has shown that kernel wrong, or that is told to leave it."""
    from flliper.srt.expfmt.kernel_impl import gguf_fused_sm70 as fused

    few = min(int(tokens), SLAB_BESIDE)
    return int(tokens) * H * 4 + max(fused.work_bytes(int(tokens), K, H, I), slab_bytes(few, H, I, K) - few * H * 4)      # (a slab's sums are written where the call's result is)


def vram_plan(G: Any, ck: Any, caps: Mapping[int, int], prefill_slab_tokens: int, H: int, I: int, K: int) -> Dict[str, int]:
    """Bytes of the arena (every layer: slots x (gate + up + down rows) + the guard tails) + what a prompt's call takes."""
    arena = slot_max = 0
    for L, c in caps.items():
        tg, tu, td = ck.types(L)
        sb = I * (G.row_bytes(tg, H) + G.row_bytes(tu, H)) + H * G.row_bytes(td, I)
        slot_max = max(slot_max, sb)
        arena += int(c) * sb + G.guard_tail_bytes(tg, H) + G.guard_tail_bytes(tu, H) + G.guard_tail_bytes(td, I)
    slab = prompt_bytes(H, I, K, prefill_slab_tokens)
    tables = len(caps) * 4  # g2l rows are small; counted below with the experts count
    return dict(slots=sum(int(c) for c in caps.values()), slot_bytes=slot_max, arena=arena, prefill=slab, decode=0, tables=tables,
                total=arena + slab + tables)


class GgufWork:
    """The decode buffers of one T (the peer captures one graph per T over ``decode_into``; ``out`` is the stable result)."""

    def __init__(self, T: int, H: int, dev):
        if not 1 <= T <= DECODE_WORK_MAX_TOKENS:
            raise V100ExpertsError(f"GgufWork: T={T} outside 1..{DECODE_WORK_MAX_TOKENS}")
        self.T = T
        self.out = torch.zeros(T, H, dtype=torch.float32, device=dev)


class V100ExpertsGguf(MemberCalls):
    """GGUF routed experts of ANY ggml type / geometry on a V100: the peer surface of ``V100ExpertsGrouped`` (partial / partial_bf16 /
    decode_into / work_for / holds / g2l / li / experts / cap / plan / load_report) plus the single-slot writer / reader the swap ingest
    uses (``write_slot`` / ``read_slot``)."""

    form = "raw"
    fmt = "gguf"
    #: these kernels compute the experts' activation limit (``ExpertKind.clamp``); whoever builds it in says so here
    LIMIT = True
    pieces_off = "a prompt's lanes are sorted on the host first, those of experts on this card are the only ones computed (GGUF experts on a V100): nothing a recording could hold"

    def __init__(self, ckpt: str, assignment: Mapping[int, Sequence[int]], device, *, selection=None, prefill_slab_tokens: int = SLAB_TOKENS,
                 so_dir: str = DEFAULT_SO_DIR, log: Optional[Callable[[str], None]] = print, negative_control: bool = True,
                 spare: Any = 0, interleaved: bool = False, ops: Any = None, spare_booked: Any = None):
        F, G = load_forms(), load_gguf()
        self.F, self.G = F, G
        if selection is None:
            selection = F.select_for_checkpoint(ckpt)
        if selection.format != "gguf":
            raise V100ExpertsError(f"V100ExpertsGguf computes GGUF; got {selection.on_line()}")
        if interleaved:
            raise V100ExpertsError("GGUF experts: interleaved W13 is an NVFP4 fast-form option only")
        from flliper.srt.expfmt.entry import current_kind

        #: gguf-v100-1229: the activation limit of this boot's experts, 0 = none (:meth:`_swiglu`)
        self.limit = float(current_kind().clamp)
        if self.limit > 0.0 and not self.LIMIT:
            raise V100ExpertsError(f"this boot's experts have an activation limit of {float(current_kind().clamp):g} (down(silu(min(gate x, c)) * clip(up x, -c, c))) and these V100 kernels do not compute one")
        self.selection = selection
        self.act = selection.act
        self.log = log or (lambda s: None)
        g = self.geom = selection.geometry
        self.H, self.I, self.E, self.K = int(g.hidden), int(g.inter), int(g.n_experts), int(g.top_k)
        self.ck = ck = G.GgufCheckpoint(ckpt)
        if ck.geometry() != (self.H, self.I) or ck.num_experts != self.E:
            raise V100ExpertsError(f"checkpoint {ckpt}: GGUF experts hidden/inter {ck.geometry()} x {ck.num_experts}, the selection says "
                                   f"{(self.H, self.I)} x {self.E}")
        self.ops = ops if ops is not None else GgmlOps(so_dir)
        self.dev = dev = torch.device(device)
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
            p = torch.cuda.get_device_properties(dev)
            if getattr(self.ops, "needs_sm70", True) and (p.major, p.minor) != (7, 0):
                raise V100ExpertsError(f"{dev} is {p.name} cc{p.major}.{p.minor}; these kernels are sm_70 only")
            self.card = p.name
        else:
            self.card = str(dev)
        # (``spare`` may count rows that are to have memory only with an expert, and ``spare_booked`` the ones that are paid for: a row of this arena has its memory from the beginning, so it has the paid ones)
        self.ckpt, self.slab, self.spare = ckpt, int(prefill_slab_tokens), _norm_spare(spare if spare_booked is None else spare_booked)
        self.layers = sorted(int(L) for L in assignment)
        self.experts: Dict[int, List[int]] = {}
        for L in self.layers:
            ex = [int(e) for e in assignment[L]]
            if L not in ck.layers:
                raise V100ExpertsError(f"layer {L}: the GGUF checkpoint has no routed-expert tensors for it (expert layers {ck.layers[:4]}...)")
            ck.check_shapes(L)
            if len(set(ex)) != len(ex) or any(not 0 <= e < self.E for e in ex):
                raise V100ExpertsError(f"layer {L}: expert ids must be distinct in [0, {self.E})")
            if len(ex) > selection.max_experts_per_layer:
                raise V100ExpertsError(f"layer {L}: {len(ex)} experts > {selection.max_experts_per_layer} ({selection.on_line()})")
            self.experts[L] = ex
        self.li = {L: i for i, L in enumerate(self.layers)}
        self.cap = {L: min(self.E, len(self.experts[L]) + _sp(self.spare, L)) for L in self.layers}
        self.types = {L: ck.types(L) for L in self.layers}
        plan = vram_plan(G, ck, self.cap, self.slab, self.H, self.I, self.K)
        if dev.type == "cuda":
            free, _total = torch.cuda.mem_get_info(dev)
            margin = (free - plan["total"]) >> 20
            self.log(f"[v100x] VRAM plan {dev} ({self.card}) GGUF H{self.H} I{self.I} E{self.E} top{self.K}: arena {plan['slots']} slots x <= "
                     f"{plan['slot_bytes']} B = {plan['arena'] >> 20} MiB (+ guard tails), slab {self.slab} tok = {plan['prefill'] >> 20} MiB "
                     f"-> total {plan['total'] >> 20} MiB of {free >> 20} MiB free: margin {margin} MiB")
            if plan["total"] > free:
                raise V100ExpertsError(f"{dev}: the GGUF plan needs {plan['total'] >> 20} MiB, only {free >> 20} MiB free")
            if margin < PLAN_FREE_MIB:
                self.log(f"[v100x] WARNING margin {margin} MiB < planning target {PLAN_FREE_MIB} MiB (soft line, continuing)")
        self.plan = plan
        # the arena: per layer a bank [cap, rows, row_bytes] a field, zeros behind it (ggml-cuda MATRIX_ROW_PADDING). Its fields are the other cards' (GgufArenaBlock): gate and up of a slot behind each other in
        # one, ``w13``, where the checkpoint has one type for both in every layer
        self.one = not ck.split_gate_up()
        self.f: Dict[str, Dict[int, torch.Tensor]] = {f: {} for f in (("w13", "w2") if self.one else ("w1", "w3", "w2"))}
        #: {layer: its allocation} the other cards read and write these slots in (formhp_card_paths); None = memory of this process alone
        self.born = self._born() if self.one and dev.type in self.BORN_ON else None
        if self.born is not None:
            self.vmm_why = "born in exportable allocations (formhp_card_paths)"
        for L in self.layers:
            for f, (rows, cols, t) in self.fields_of(L).items():
                self.f[f][L] = self.born[L].views[f] if self.born is not None else self._bank((self.cap[L], rows, G.row_bytes(t, cols)), t, cols)
        self.w2 = self.f["w2"]
        self.w1 = {L: b[:, :self.I] for L, b in self.f["w13"].items()} if self.one else self.f["w1"]
        self.w3 = {L: b[:, self.I:] for L, b in self.f["w13"].items()} if self.one else self.f["w3"]
        self.g2l = torch.full((len(self.layers), self.E), -1, dtype=torch.int32, device=dev)
        for L in self.layers:
            if self.experts[L]:
                self.g2l[self.li[L], torch.tensor(self.experts[L], device=dev)] = torch.arange(len(self.experts[L]), dtype=torch.int32,
                                                                                               device=dev)
        self.work: Dict[int, GgufWork] = {}
        self.load_report: Dict[int, dict] = {}
        self.route: Dict[int, Dict[str, Dict[str, Optional[str]]]] = {}
        self._trials: Dict[tuple, Tuple[bool, str, bool]] = {}
        self._route_said: set = set()
        self._pending_numeric: set = set()
        t_all = time.time()
        for L in self.layers:
            self._load_layer(L)
            self._admit(L)  # after the rows are in the arena: the ops are measured on the real slot 0
            self.log(f"[v100x] layer {L:2d}: {len(self.experts[L])} experts (gguf types gate/up/down {tuple(G.type_name(t) for t in self.types[L])}), "
                     f"route {self.route[L]}, checks {self.load_report[L]}")
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        self.load_s = time.time() - t_all
        self.log(f"[v100x] loaded {len(self.layers)} layers (gguf) in {self.load_s:.1f}s"
                 + (f"; allocated {torch.cuda.memory_allocated(dev) >> 20} MiB, free {torch.cuda.mem_get_info(dev)[0] >> 20} MiB"
                    if dev.type == "cuda" else ""))
        self.log(selection.on_line("peer-lib", device=str(dev), experts_loaded=sum(len(v) for v in self.experts.values()), ops=self.ops.name, limit=f"{self.limit:g}"))

        if self.one and dev.type == "cuda" and self.act != "fp16":
            # GGUF-ROUTED: a decode round in five starts that compute the experts of this card alone; checked here, on experts made up for it, for every pair of types a layer has
            from flliper.srt.expfmt.kernel_impl import gguf_fused_sm70, gguf_routed

            for tg, td in sorted({(self.types[L][0], self.types[L][2]) for L in self.layers}):
                gguf_routed.prepare(dev, tg, td, self.limit)
                gguf_fused_sm70.prepare(dev, tg, td, self.limit)                     # (a prompt's; in front of the next question, which lets the made-up experts go)
                self._check_prompt(tg, td)
            self._first = self._prompt_kernels()
        # formhp-v100-launches-1107: the route check (verify: Triton JIT + kernels on the card) and the scratch happen NOW, at load, never between two rounds
        if self._route_mod() is not None and hasattr(self, "_route_work"):
            self._route_work()
    #: {layer: where its experts' rows begin} of the layers whose prompts go through ``gguf_fused_sm70``: fp16 activations, the arithmetic a prompt has on every other card. {} = the ops below, with 8 bits
    _first: Mapping[int, Tuple[torch.Tensor, ...]] = {}

    def _prompt_kernels(self) -> Dict[int, Tuple[torch.Tensor, ...]]:
        """At load time: the layers with types this card has shown those launches right for."""
        from flliper.srt.expfmt.kernel_impl import gguf_fused_sm70 as fused

        out = {}
        for L in self.layers:
            tg, tu, td = self.types[L]
            if self.cap[L] and tg == tu and fused.prepare(self.dev, tg, td, self.limit):
                out[L] = fused.tables(self.f["w13"][L], self.w2[L])
        return out

    def _fused(self, L: int) -> bool:
        """Does ``gguf_fused_sm70`` compute this layer's prompts, now?"""
        if L not in self._first:
            return False
        from flliper.srt.expfmt.kernel_impl import gguf_fused_sm70 as fused

        return fused.ready(self.dev, self.types[L][0], self.types[L][2])

    def _check_prompt(self, tg: int, td: int) -> None:
        """At load time: a prompt's call of this card -- 8, 40 and 130 rows, so that both of the library's products have their turn -- against the exact result of made-up experts (``gguf_routed.check_prompt``: a wrong one ends the start),
        and against the answer of a round's launches here: the two take the same sum of a row's codes."""
        from flliper.srt.expfmt.kernel_impl import gguf_routed as gr

        if tg not in gr.TYPES or td not in gr.TYPES or (self.H, self.I) != (gr.HIDDEN, gr.INTER):
            return
        L, seen = next(k for k in self.layers if (self.types[k][0], self.types[k][2]) == (tg, td)), {}

        def call(x: torch.Tensor, gu: torch.Tensor, down: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            y = self._with(L, gu, down, int(ids.shape[1])).partial(L, x, ids, w)
            if gr._CHECKED.get((self.dev.index or 0, tg, td)) and int(x.shape[0]) <= gr.ROWS and "far" not in seen:
                a = gr.run(x, gu, down, tg, td, ids, w, self.limit)
                seen["far"] = float((y - a).norm() / a.norm())
            return y

        gr.check_prompt(call, self.dev, tg, td, self.limit, rows=gr.CASE_ROWS)
        if "far" in seen:
            same = seen["far"] < 6e-3                             # (some 3e-3: the library's roundings behind the comma move a few codes; 1.4e-2 with the other sum)
            self.log(f"[v100x] {'' if same else 'WARNING '}a prompt's experts of ggml types {tg} / {td} are {seen['far']:.1e} from a round's on this card: {'the same sums' if same else 'NOT the same sums (about 1e-2 = the values, not their codes)'}")

    def _with(self, L: int, gu: torch.Tensor, down: torch.Tensor, top_k: int) -> "V100ExpertsGguf":
        """This card's calls for layer ``L`` with the experts ``gu`` [n, 2 I, row bytes] and ``down`` [n, H, row bytes] as numbers 0 .. n - 1, ``top_k`` of them a row."""
        import copy

        v, n = copy.copy(self), int(gu.shape[0])
        tg, _tu, td = self.types[L]
        w13, w2 = self._bank(tuple(gu.shape), tg, self.H), self._bank(tuple(down.shape), td, self.I)                            # (with the zeros the MMQ reads behind the last row)
        w13.copy_(gu), w2.copy_(down)
        v.f, v.li, v.cap, v.K = {"w13": {L: w13}, "w2": {L: w2}}, {L: 0}, {L: n}, int(top_k)
        v.w1, v.w3, v.w2 = {L: w13[:, :self.I]}, {L: w13[:, self.I:]}, {L: w2}
        v._first = {}                                            # (the rows lie elsewhere; and what is asked here is the ops' answer)
        v.g2l = torch.full((1, self.E), -1, dtype=torch.int32, device=self.dev)
        v.g2l[0, :n] = torch.arange(n, dtype=torch.int32, device=self.dev)
        return v

    # ------------------------------------------------------------------------------------------------ storage
    #: the kinds of device whose arena is made in allocations other cards can open
    BORN_ON = ("cuda",)

    def fields_of(self, L: int) -> Dict[str, Tuple[int, int, int]]:
        """{field of a slot: (rows, columns, ggml type)}"""
        tg, tu, td = self.types[L]
        gu = {"w13": (2 * self.I, self.H, tg)} if self.one else {"w1": (self.I, self.H, tg), "w3": (self.I, self.H, tu)}
        return {**gu, "w2": (self.H, self.I, td)}

    def _born(self) -> Optional[Dict[int, Any]]:
        from flliper.srt.layers.moe import formhp_card_paths as cp
        from flliper.srt.layers.moe import formhp_swap_direct as sd

        def specs(L: int) -> List[Tuple[str, Tuple[int, ...], torch.dtype]]:
            n, G, out = max(1, self.cap[L]), self.G, []
            for f, (rows, cols, t) in self.fields_of(L).items():
                out.append((f, (n, rows, G.row_bytes(t, cols)), torch.uint8))
                tail = G.guard_tail_bytes(t, cols)
                if tail:      # what a kernel reads behind a field's last row stays zero: there lie the next field's experts, or what the cards check their ways with
                    out.append((f"{f}_tail", (n, -(-tail // n)), torch.uint8))
            return out

        return cp.born_library(self.layers, specs) if sd.direct_on() and cp.on() else None

    def _bank(self, shape: Tuple[int, int, int], ggml_type: int, cols: int) -> torch.Tensor:
        """One packed bank + its zero safety tail (``gguf_native.empty_guarded_weight``): a quantised row of K % 512 != 0 values is read up
        to 511 values past its end by the MMQ step; the tail makes that read legal (zero scales / zero codes)."""
        n = shape[0] * shape[1] * shape[2]
        tail = self.G.guard_tail_bytes(ggml_type, cols)
        st = torch.zeros(n + tail, dtype=torch.uint8, device=self.dev)
        return st[:n].view(shape)

    #: v100lend-peer-1110: no VMM arena for the GGUF banks -- every bank carries a zero guard tail (ggml-cuda MATRIX_ROW_PADDING read-ahead) behind its last row, so a layer's
    #: region is not ``off_sub x per_sub`` and a lent tail would sit next to a guard that must stay backed. NAMED: this form lends no room (geometry.backend=none).
    vmm = None
    vmm_why = "gguf banks carry guard tails (MMQ read-ahead): the tail geometry of the contract (off_sub x per_sub) does not describe them; this form lends no room"

    def field_rows(self, L: int):
        return None

    def vmm_geometry(self) -> dict:
        return {"v": 2, "backend": "none", "why": self.vmm_why[:200]}

    def slot(self, L: int, l: int) -> int:
        if not 0 <= int(l) < self.cap[L]:
            raise V100ExpertsError(f"layer {L}: local slot {l} outside 0..{self.cap[L] - 1}")
        return int(l)

    def check_rows(self, where: str, L: int, rows: Mapping[str, torch.Tensor]) -> None:
        tg, tu, td = self.types[L]
        G = self.G
        want = {"w1": (self.I, G.row_bytes(tg, self.H)), "w3": (self.I, G.row_bytes(tu, self.H)), "w2": (self.H, G.row_bytes(td, self.I))}
        if self.one and "w13" in rows:
            want = {"w13": (2 * self.I, G.row_bytes(tg, self.H)), "w2": want["w2"]}
        for k, shp in want.items():
            t = rows.get(k)
            if t is None or t.dtype != torch.uint8 or tuple(t.shape[-2:]) != shp or t.numel() != shp[0] * shp[1]:
                raise V100ExpertsError(f"{where} {k}: not the ggml rows of layer {L} (uint8 {shp} for types "
                                       f"{tuple(G.type_name(x) for x in (tg, tu, td))}), got "
                                       f"{None if t is None else (str(t.dtype), tuple(t.shape))}")

    def write_slot(self, L: int, l: int, rows: Mapping[str, torch.Tensor], where: str = "") -> None:
        """Write one expert's ggml rows (gate and up as ``w13`` [2I, rb], or ``w1`` [I, rb] and ``w3`` [I, rb]; ``w2`` down [H, rb]; CPU or card, uint8) into local slot ``l``."""
        self.check_rows(where or f"layer {L} slot {l}", L, rows)
        s = self.slot(L, l)
        for bank, f in ((self.f["w13"], "w13"),) if self.one and "w13" in rows else ((self.w1, "w1"), (self.w3, "w3")):
            bank[L][s].copy_(rows[f].reshape(bank[L][s].shape))
        self.w2[L][s].copy_(rows["w2"].reshape(self.w2[L][s].shape))

    def read_slot(self, L: int, l: int) -> Dict[str, torch.Tensor]:
        """The checkpoint rows of local slot ``l`` (views of the arena: bit-equal to the GGUF bytes), field by field as every other card has them."""
        s = self.slot(L, l)
        return {f: b[L][s] for f, b in self.f.items()}

    # ------------------------------------------------------------------------------------------------ admission (probed, not assumed)
    def _trial(self, kind: str, bank: torch.Tensor, t: int, cols: int, rows: int, tokens: int, numeric: bool = True) -> Tuple[bool, str]:
        """Run op ``kind`` on slot 0 of ``bank`` (tokens x cols fp16 -> rows). ``numeric``: compare with the fp32 product of the dequantised rows
        (slot 0 holds a real expert). Not numeric (a layer that starts with no expert: slot 0 is the arena's zero block): the op must RUN and give
        finite zeros -- whether an op takes a (type, shape) does not depend on the bytes, and a layer whose type / shape was verified numerically
        elsewhere reuses that verdict (the cache key has no slot in it)."""
        key = (kind, int(t), int(rows), int(cols), int(tokens))
        hit = self._trials.get(key)
        if hit is not None and (hit[2] or not numeric):
            return hit[:2]
        dev = self.dev
        try:
            gen = torch.Generator().manual_seed(1000 + int(t))
            x = (torch.randn(tokens, cols, generator=gen) * 0.5).half().to(dev)
            ids = torch.zeros(tokens, 1, dtype=torch.int32, device=dev)
            out = self.ops.moe(kind, x, bank, ids, t, rows, 1, tokens).float().reshape(tokens, rows)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            if numeric:
                ref = x.float() @ self.ops.dequant(bank[0], t, rows, cols).float().t()
                rel = float((out - ref).norm() / (ref.norm() + 1e-9))
                res = (bool(torch.isfinite(out).all()) and rel < TRIAL_TOL, f"rel {rel:.2e}", True)
            else:
                res = (bool(torch.isfinite(out).all()) and float(out.abs().max()) == 0.0, "runs (zero slot)", False)
        except Exception as exc:  # noqa: BLE001 -- the op refuses this type / shape / device (a clean TORCH_CHECK): the next one of the chain
            res = (False, f"{type(exc).__name__}: {str(exc).splitlines()[0][:110] if str(exc) else ''}", numeric)
        self._trials[key] = res
        return res[:2]

    def _admit(self, L: int) -> None:
        """Per projection, MEASURED (after the layer's rows are loaded): the decode op (graph-safe chain) and the prefill op (any chain member) that
        run on THIS card for the layer's ggml type and shape and agree with the dequantised reference (a layer with NO expert at the start -- spare slots
        only -- is measured on the zero slot: the op must run; its route exists for the decode graph capture and for the first LAND). Named in the log; a projection whose whole
        chain fails is a named load error (that would mean the card computes nothing for this type -- mmvq runs every ggml type, so it does not
        happen on a working 1Cat build)."""
        if not self.cap[L]:
            self.route[L] = {}
            return
        numeric = bool(self.experts[L])
        if not numeric:
            self._pending_numeric.add(L)   # the numeric probe runs at the first LAND (after_land): the zero-slot verdict only proved the op runs
        G = self.G
        out: Dict[str, Dict[str, Optional[str]]] = {}
        for nm, (rows, cols, t) in self.fields_of(L).items():
            bank, tried = self.f[nm][L], []
            dec = pre = None
            for kind in DECODE_CHAIN:
                ok, why = self._trial(kind, bank, t, cols, rows, TRIAL_DECODE_TOKENS, numeric)
                tried.append(f"{kind}@{TRIAL_DECODE_TOKENS}:{'ok' if ok else 'NO ' + why}")
                if ok:
                    dec = kind
                    break
            if dec is None:
                raise V100ExpertsError(f"layer {L} {nm}: ggml type {G.type_name(t)} [{rows} x {cols}]: no decode op of the chain {DECODE_CHAIN} runs on "
                                       f"this card ({'; '.join(tried)})")
            for kind in PREFILL_CHAIN:
                if kind == dec:
                    pre = dec
                    break
                ok, why = self._trial(kind, bank, t, cols, rows, TRIAL_PREFILL_TOKENS, numeric)
                tried.append(f"{kind}@{TRIAL_PREFILL_TOKENS}:{'ok' if ok else 'NO ' + why}")
                if ok:
                    pre = kind
                    break
            out[nm] = {"dec": dec, "pre": pre or dec}
            key = (int(t), rows, cols)
            if key not in self._route_said:
                self._route_said.add(key)
                self.log(f"[v100x] GGUF-ROUTE {G.type_name(t)} [{rows} x {cols}]: decode {dec}, prefill {out[nm]['pre']} ({'; '.join(tried)})")
        self.route[L] = out

    def after_land(self, L: int) -> None:
        """formhp-v100-up-1107 (review B2): the first expert landed in a layer that started empty -- the numeric probe the zero slot could not make:
        the ops of the layer's ROUTE (the decode graph already captured the decode op) are run against the dequantised reference of the real slot.
        A route op that disagrees makes the LAND a named refusal (the expert is not published), never a silently wrong graph."""
        if L not in self._pending_numeric:
            return
        for nm, (rows, cols, t) in self.fields_of(L).items():
            bank, r = self.f[nm][L], self.route[L].get(nm)
            for kind, tok in ((r["dec"], TRIAL_DECODE_TOKENS), (r["pre"], TRIAL_PREFILL_TOKENS)):
                self._trials.pop((kind, int(t), int(rows), int(cols), int(tok)), None)
                ok, why = self._trial(kind, bank, t, cols, rows, tok, True)
                if not ok:
                    raise V100ExpertsError(f"layer {L} {nm}: the route op {kind} ({self.G.type_name(t)} [{rows} x {cols}]) disagrees with the dequantised "
                                           f"reference on the first landed expert ({why}); the decode graph keeps it, so the expert is not served")
        self._pending_numeric.discard(L)

    def _kind(self, L: int, nm: str, m: int, gate_min: int, decode: bool = False) -> str:
        """The op for ``m`` rows. ``decode`` (the graph body: decode_into, any bucket up to DECODE_WORK_MAX_TOKENS rows, 256) NEVER takes the prefill chain: that one may end in
        ``grouped`` (dequantise + BLAS, not capturable)."""
        r = self.route[L][nm]
        return r["dec"] if (decode or m < gate_min) else r["pre"]

    # ------------------------------------------------------------------------------------------------ load
    def _load_layer(self, L: int) -> None:
        t0 = time.time()
        ex = self.experts[L]
        if ex:
            rows = self.ck.expert_rows(L, ex)
            t_read = time.time() - t0
            for k, bank in (("w1", self.w1[L]), ("w3", self.w3[L]), ("w2", self.w2[L])):
                src = torch.from_numpy(rows[k])
                bank[:len(ex)].copy_(src.to(self.dev, non_blocking=False))
            del rows
        else:
            t_read = 0.0
        self.load_report[L] = dict(rows_ok=True, load_s=round(time.time() - t0, 3), read_s=round(t_read, 3))

    # ------------------------------------------------------------------------------------------------ compute
    def holds(self, L: int) -> Sequence[int]:
        return self.experts[L]

    def work_for(self, T: int) -> GgufWork:
        wk = self.work.get(T)
        if wk is None:
            wk = self.work[T] = GgufWork(T, self.H, self.dev)
        return wk

    def partial(self, layer: int, h: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        """fp32 [T, H]: sum over this card's lookups of w * expert(h); foreign ids contribute exactly 0."""
        T = int(h.shape[0])
        out = torch.zeros(T, self.H, dtype=torch.float32, device=self.dev)
        if T == 0:
            return out
        fused = self._fused(layer)                               # (one answer a call: the switch may turn beside it, and the other way has no memory for as many rows)
        slab = A16_SLAB_TOKENS if self.act == "fp16" else self.slab if fused else self._few()
        for t0 in range(0, T, slab):
            S = min(slab, T - t0)
            self._moe(layer, h[t0:t0 + S], topk_ids[t0:t0 + S], topk_w[t0:t0 + S], out[t0:t0 + S], fused=fused)
        return out

    #: FORMHP-PEER-SUMS: :meth:`staged` adds into sums it is given; and the rows the library's own products get at a time where ``gguf_fused_sm70`` does not serve (None = :data:`SLAB_BESIDE`; fewer where a prompt's
    #: sub-chunk has less room on the card, ``formhp_peer_sums.rows_beside``)
    adds_into = True
    beside: Optional[int] = None

    def _few(self) -> int:
        return min(self.slab, SLAB_BESIDE if self.beside is None else max(1, min(SLAB_BESIDE, int(self.beside))))

    def staged(self, layer: int, h: torch.Tensor, place: torch.Tensor, topk_w: torch.Tensor, rows: Mapping[str, torch.Tensor], out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """:meth:`partial` for experts of ``layer`` that lie in ``rows`` ({"w13", "w2"}: as in the arena, zeros behind the last one as there) and not in the arena: ``place`` [T, K] = where each is in them, -1 = none of them.
        ``out`` (fp32 [T, H]): added to what stands there."""
        T = int(h.shape[0])
        if out is None:
            out = torch.zeros(T, self.H, dtype=torch.float32, device=self.dev)
        elif out.dtype != torch.float32 or tuple(out.shape) != (T, self.H) or not out.is_contiguous():
            raise V100ExpertsError(f"the sums of {T} x {self.H} cannot go into {out.dtype} {tuple(out.shape)}")
        (tg, tu, td), first, slab = self.types[layer], None, self._few()
        if tg == tu:
            from flliper.srt.expfmt.kernel_impl import gguf_fused_sm70

            if gguf_fused_sm70.ready(self.dev, tg, td):          # (once a call, as in partial)
                first, slab = gguf_fused_sm70.tables(rows["w13"], rows["w2"]), self.slab
        for t0 in range(0, T, slab):
            to = min(T, t0 + slab)
            self._lanes_of(layer, h[t0:to], place[t0:to].reshape(-1), topk_w[t0:to], out[t0:to], first, rows)
        return out

    def partial_bf16(self, layer, h, topk_ids, topk_w) -> torch.Tensor:
        return self.partial(layer, h, topk_ids, topk_w).to(torch.bfloat16)

    def decode_into(self, wk: GgufWork, layer: int, h: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        """The decode pass of ``wk.T`` rows into ``wk.out`` (no host sync; capture it in a CUDA graph per (layer, T))."""
        self._moe(layer, h[:wk.T], topk_ids[:wk.T], topk_w[:wk.T], wk.out, static=True)
        return wk.out

    # formhp-v100-launches-1107: lanes / SwiGLU / combine in a few Triton starts (formhp_v100_route); the torch chain is only the automatic, named fallback
    def _route_mod(self):
        m = getattr(self, "_rt_mod", False)
        if m is False:
            rt = load_route()
            m = rt if rt.usable(self.dev) else None
            if m is not None:  # checked once per device against the torch chains it replaces; a named fallback, never a dead peer
                lg = getattr(self, "log", None) or (lambda s: None)
                if m.verify(self.dev, lg, self.limit) is not None:
                    m = None
                else:
                    lg(rt.on_line("gguf-lanes", 7, 19))
            self._rt_mod = m
        return m

    #: starts per layer counted as the host sees them (every ggml MoE op = 1): lanes + cast + gate + up (one, where they lie behind each other) + swiglu + down + combine (the a16 reference path is not a decode path)
    def launch_starts(self, rows: int):
        rt = getattr(self, "_rt_mod", None)   # armed at the end of __init__; reading it never verifies or compiles between two rounds
        return 7 - int(self.one) if rt and self.act != "fp16" and int(rows) * self.K <= rt.ROUTE_MAX_LANES else None

    launch_target_us = "-"

    def launch_ref_us(self, rows: int):
        """The MEASURED us per layer (V100 07.11. 14:52) of the current variant (route kernels / torch chain) at this bucket, None where nothing was measured."""
        rt = getattr(self, "_rt_mod", None)
        v = (rt if rt else load_route()).measured_us("gguf-lanes", "route" if rt else "chain", rows)
        return None if v is None else f"{v:g}"

    def _lanes(self, L: int, ids: torch.Tensor, w: torch.Tensor):
        T, K = int(ids.shape[0]), self.K
        local = _local_slots(self.g2l[self.li[L]], ids).view(T, K)
        valid = local >= 0
        return local.clamp(min=0).to(torch.int32).contiguous(), torch.where(valid, w.float(), torch.zeros((), dtype=torch.float32,
                                                                                                            device=w.device))

    def _gate_up(self, L: int, x: torch.Tensor, lid: torch.Tensor, K: int, T: int, decode: bool, rows_of: Optional[Mapping[str, torch.Tensor]] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """gate x and up x of every lane: [lanes, 2I] in one start where they lie behind each other and None, else (gate, up) in two. ``rows_of``: not this card's own rows but these."""
        I = self.I
        out = [self.ops.moe(self._kind(L, f, T, PREFILL_MMQ_MIN_TOKENS, decode), x, self.f[f][L] if rows_of is None else rows_of[f], lid, t, rows, K, T).reshape(T * K, rows).contiguous()
               for f, (rows, _cols, t) in self.fields_of(L).items() if f != "w2"]
        return (out[0], None) if len(out) == 1 else (out[0], out[1])

    def _swiglu(self, gate: torch.Tensor, up: Optional[torch.Tensor]) -> torch.Tensor:
        """silu(gate) * up in fp32 as ggml, both bounded first where the model says so: silu(min(gate, limit)) * clip(up, -limit, limit). (As :meth:`_gate_up` returns them.)"""
        if up is None:
            gate, up = gate[:, :self.I], gate[:, self.I:]
        g, u = gate.float(), up.float()
        if self.limit > 0.0:
            g, u = g.clamp(max=self.limit), u.clamp(-self.limit, self.limit)
        return (torch.nn.functional.silu(g) * u).to(torch.float16).contiguous()

    def _moe(self, L: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, static: bool = False, fused: bool = False) -> None:
        """``static`` = the decode graph body (fixed shapes, no host sync): ``gguf_routed``'s launches over the lanes whose expert is here, where this card has shown them right for the layer's types; else every lane is computed, a dead one
        on slot 0 with weight 0. Otherwise (prefill, eager rounds) the LIVE lanes are compacted first and only they are
        computed (one host sync) -- most lanes of a V100 seat's windows are experts of other tiers."""
        if self.cap[L] == 0:
            out.zero_()
            return
        if self.act == "fp16":
            self._moe_a16(L, h, ids, w, out)
            return
        if not static:
            self._moe_live(L, h, ids, w, out, fused)
            return
        ops, H, I, K = self.ops, self.H, self.I, self.K
        td = self.types[L][2]
        T = int(h.shape[0])
        RT = self._route_mod()
        fast = RT is not None and T * K <= RT.ROUTE_MAX_LANES
        if RT is not None and not fast:
            RT.say_chain(self, T * K, 0)
        if fast:  # formhp-v100-launches-1107: lanes in ONE start (was ~7 torch kernels)
            lid, weff = RT.lanes(ids.contiguous(), w.contiguous(), self.g2l[self.li[L]])
        else:
            lid, weff = self._lanes(L, ids, w)
        if self.one:
            from flliper.srt.expfmt.kernel_impl import gguf_routed

            tg, tu, _td = self.types[L]
            if gguf_routed.takes(h, self.f["w13"][L], self.w2[L], tg, tu, td, ids):       # (a lane without a weight -- somebody else's expert -- is not computed)
                gguf_routed.rounds(h, self.f["w13"][L], self.w2[L], tg, td, lid.view(T, K), weff.view(T, K), self.limit, out=out)
                return
        x = as_codes_(h.to(torch.float16, copy=True).contiguous(), self.types[L][0])
        kd = self._kind(L, "w2", T * K, PREFILL_MMQ_MIN_TOKENS * K, True)
        gate, up = self._gate_up(L, x, lid, K, T, True)
        if fast:  # SwiGLU in ONE start (was 5) and the weighted lane sum in ONE (was 4)
            inter = as_codes_(RT.swiglu(gate, None, I, up=up, n_fixed=T * K, limit=self.limit), td)
            down = ops.moe(kd, inter, self.w2[L], lid.reshape(T * K, 1), td, H, 1, T * K).reshape(T * K, H)
            RT.combine_lanes(down.contiguous(), weff, out, K)
            return
        inter = as_codes_(self._swiglu(gate, up), td)
        down = ops.moe(kd, inter, self.w2[L], lid.reshape(T * K, 1), td, H, 1, T * K).reshape(T, K, H)
        out.copy_(_weighted(down.float(), weff[..., None]).sum(1))

    def _moe_live(self, L: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor, fused: bool = False) -> None:
        """Eager: only the lanes whose expert is held here (``g2l >= 0``); ``fused``: by ``gguf_fused_sm70``."""
        out.zero_()
        self._lanes_of(L, h, _local_slots(self.g2l[self.li[L]], ids), w, out, self._first[L] if fused else None)

    def _lanes_of(self, L: int, h: torch.Tensor, local: torch.Tensor, w: torch.Tensor, out: torch.Tensor, first: Optional[Tuple[torch.Tensor, ...]], rows: Optional[Mapping[str, torch.Tensor]] = None) -> None:
        """Added to ``out``: the lanes with a place in ``local`` [T * K] (-1 = not here), in the rows ``first`` says by ``gguf_fused_sm70``, or in ``rows`` (None = this card's own) by the library's products, one lane per 'token' (top_k 1)."""
        ops, H, K = self.ops, self.H, int(w.shape[1])
        T = int(h.shape[0])
        if first is not None:
            from flliper.srt.expfmt.kernel_impl import gguf_fused_sm70

            tg, _tu, td = self.types[L]
            gguf_fused_sm70.run(h, first, self.I, tg, td, local.view(T, K), w, self.limit, out)
            return
        sel = torch.nonzero(local >= 0).flatten()
        R = int(sel.numel())
        if R == 0:
            return
        tok = sel // K
        lid = local.index_select(0, sel).to(torch.int32).reshape(R, 1).contiguous()
        wl = w.float().reshape(-1).index_select(0, sel)
        x = as_codes_(h.to(torch.float16, copy=True).contiguous(), self.types[L][0]).index_select(0, tok)
        kd = self._kind(L, "w2", R, PREFILL_MMQ_MIN_TOKENS)
        inter = as_codes_(self._swiglu(*self._gate_up(L, x, lid, 1, R, False, rows)), self.types[L][2])
        down = ops.moe(kd, inter, self.w2[L] if rows is None else rows["w2"], lid, self.types[L][2], H, 1, R).reshape(R, H)
        out.index_add_(0, tok, down.float() * wl[:, None])

    def _moe_a16(self, L: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        """act=fp16: the checkpoint's blocks (ggml dequantises each slot to fp16: compute rounding), fp16 GEMMs with fp32 accumulation, fp32 SwiGLU. Dense over the
        layer's slots in chunks, the lanes picked by a [T, cap] weight matrix: static shapes, no host sync."""
        ops, H, I, K = self.ops, self.H, self.I, self.K
        tg, tu, td = self.types[L]
        T, cap = int(h.shape[0]), self.cap[L]
        lid, weff = self._lanes(L, ids, w)
        wt = torch.zeros(T, cap, dtype=torch.float32, device=h.device)
        wt.scatter_add_(1, lid.long(), weff)
        x = h.to(torch.float16)
        acc = torch.zeros(T, H, dtype=torch.float32, device=h.device)
        for c0 in range(0, cap, A16_EXPERT_CHUNK):
            c1 = min(cap, c0 + A16_EXPERT_CHUNK)
            wg = torch.stack([ops.dequant(self.w1[L][e], tg, I, H) for e in range(c0, c1)])  # [c, I, H] fp16
            wu = torch.stack([ops.dequant(self.w3[L][e], tu, I, H) for e in range(c0, c1)])
            g = torch.einsum("th,eih->tei", x, wg).float()
            u = torch.einsum("th,eih->tei", x, wu).float()
            inter = self._swiglu(g, u)
            wd = torch.stack([ops.dequant(self.w2[L][e], td, H, I) for e in range(c0, c1)])  # [c, H, I]
            d = torch.einsum("tei,ehi->teh", inter, wd).float()
            acc += _weighted(d, wt[:, c0:c1, None]).sum(1)
        out.copy_(acc)


def make_experts(ckpt: str, assignment: Mapping[int, Sequence[int]], device, *, selection=None, **kw):
    """The GGUF experts of ``ckpt`` (the selection's format must be gguf)."""
    return V100ExpertsGguf(ckpt, assignment, device, selection=selection, **kw)
