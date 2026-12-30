# SPDX-License-Identifier: Apache-2.0
"""formhp_v100_experts_exl3 -- the routed experts of an EXL3 checkpoint on a Tesla V100 (formhp-exl3-1121): the RAW form, the checkpoint's own
trellis / suh / svh rows in the card's arena, computed by the tree's own sm_70 kernels (``formhp_v100_exl3``: 1Cat-vLLM's exl3_moe_sm70 bodies with
the mul1 codebook and Form B's mask).


The surface is the one every V100 expert library has (``formhp_v100_experts_int4.V100ExpertsInt4`` is the model): ``dev / layers / li / experts /
cap / g2l / plan / ckpt / selection``, ``work_for`` / ``decode_into`` (the graph body: static shapes per T, no host sync), ``_prefill`` / ``partial``,
``write_slot`` / ``read_slot`` for the swap ingest (``formhp_arena_1cat_raw.V100RawIngest``), the VMM row hooks (``claim_slot`` / ``release_slots`` /
``field_rows`` / ``vmm_geometry``) and the ``VRAM plan ... margin N MiB`` line.

What is different from every other format on this card: NOTHING is converted. The arena's six fields per layer are the bytes of the checkpoint (the
same as on a 3080, the 5090 and in the CPU rows); the load is preads straight into them, a LAND is a byte copy, a PREPARE too.

Rows: ``decode_into`` computes up to the top of the decode ladder in FIVE kernel starts per layer (one work area of the largest rung, smaller row
counts use its head). ``_prefill`` runs larger row counts GROUPED (``formhp_v100_exl3.layer_call_runs``): the slots of a whole prefill step (up to
the largest rung of the prefill ladder) are sorted by expert on the card and cut into runs of 8, a block of the gemv decodes an expert's strip once
per run and the grid is the runs. FINDING boot X3A23 (22.11.): a 13 236-token piece took 7.76 s, the 5090 waited 3.88 s of it for the
partners, both 3080 had finished after 0.7 s -- the V100 ran the per-slot kernels in 64-row chunks: 2.4 million blocks a layer and step (97 % of
them another tier's slots) and one decode of an expert per row that routes to it. ``FLLIPER_V100_EXL3_PREFILL_RUNS=0`` = the per-slot chunks (a
measurement arm).

On a CPU device the library runs on the kernels' host simulation (tests); the plan is then not checked against a card.
"""
from __future__ import annotations

import dataclasses
import os
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from flliper.srt.expfmt import exl3_codec as codec
from flliper.srt.expfmt.kernel_impl import exl3_arena as xa
from flliper.srt.formhp_vram_haus import PLAN_FREE_MIB  # THE planning corridor (warn below, never refuse because of it)
from flliper.srt.layers.moe import formhp_v100_exl3 as XK
from flliper.srt.layers.moe.formhp_v100_experts_int4 import DECODE_WORK_MAX_TOKENS, _norm_spare, _sp, _spare_text, load_forms, load_vmm

__all__ = ["V100ExpertsExl3", "V100ExpertsExl3Error", "make_experts", "vram_plan", "expert_record"]

MIB = 1 << 20
PROJ = (("gate", 0), ("up", 1), ("down", None))


def part_rows(shards: int) -> Dict[Tuple[str, str], Tuple[str, Optional[int]]]:
    """``{(projection, part): (row field, index inside it | None)}`` of one expert: the first GEMM's ``shards`` matrices (2 = gate, up; 1 = a
    one-matrix expert's up alone) and the down projection."""
    out: Dict[Tuple[str, str], Tuple[str, Optional[int]]] = {}
    for part, first, second in (("trellis", "w13", "w2"), ("suh", "su13", "su2"), ("svh", "sv13", "sv2")):
        for g, proj in enumerate(("gate", "up") if int(shards) == 2 else ("up",)):
            out[(proj, part)] = (first, g)
        out[("down", part)] = (second, None)
    return out



class V100ExpertsExl3Error(RuntimeError):
    pass


ENV_PREFILL_RUNS = "FLLIPER_V100_EXL3_PREFILL_RUNS"
#: rows of one grouped prefill step when no prefill ladder is given (the largest rung of the 7xc3 default ladder)
PREFILL_STEP_ROWS = 2048


def prefill_runs_on() -> bool:
    """The grouped prefill (module doc; default ON, 0 = the per-slot kernels in chunks of the decode work area -- a measurement arm)."""
    return str(os.environ.get(ENV_PREFILL_RUNS, "1")).strip().lower() not in ("0", "false", "off", "no")


def prefill_step_rows(prefill_ladder: Optional[Sequence[int]], top_k: int) -> int:
    """Rows of ONE grouped prefill step: the largest rung of the prefill ladder (a recorded prefill piece is one step), bounded by what the
    first gemv launch can address (shards x slots in blockIdx.y: 2 gated, 1 for a one-matrix kind)."""
    want = max((int(b) for b in prefill_ladder), default=PREFILL_STEP_ROWS) if prefill_ladder else PREFILL_STEP_ROWS
    return max(1, min(want, XK.MAX_GRID_Y // (xa.boot_shards() * int(top_k))))


def vram_plan(caps: Mapping[int, int], bits: Mapping[int, Tuple[int, int]], hidden: int, inter: int, top_k: int, work_tokens: int, n_experts: int,
              prefill_tokens: int = 0) -> Dict[str, int]:
    """Bytes this library allocates: the arena (per layer ``cap x slot bytes`` at the layer's bit rates), ONE work area of ``work_tokens`` rows for
    the decode ladder, ONE of ``prefill_tokens`` rows with its run tables for the grouped prefill steps (0 = none) and the g2l table."""
    arena = sum(int(c) * xa.slot_bytes(hidden, inter, *bits[L]) for L, c in caps.items())
    work = XK.work_bytes(work_tokens, top_k, hidden, inter, shards=xa.boot_shards())
    pf = XK.work_bytes(prefill_tokens, top_k, hidden, inter, runs_for=max([int(c) for c in caps.values()] + [1]), shards=xa.boot_shards()) if int(prefill_tokens) > 0 else 0
    tables = len(caps) * int(n_experts) * 4
    slots = sum(int(c) for c in caps.values())
    return dict(slots=slots, slot_bytes=max((xa.slot_bytes(hidden, inter, *bits[L]) for L in caps), default=0), arena=arena, decode=work, prefill=pf,
                tables=tables, total=arena + work + pf + tables)


class V100ExpertsExl3:
    form = "raw"
    fmt = "exl3"

    def __init__(self, ckpt: str, assignment: Mapping[int, Sequence[int]], device, *, selection=None, log: Optional[Callable[[str], None]] = print,
                 spare: Any = 0, spare_booked: Any = None, decode_ladder: Optional[Sequence[int]] = None, prefill_ladder: Optional[Sequence[int]] = None,
                 prefill_graph: bool = True, lib: Any = None, negative_control: bool = True):
        from flliper.srt.layers.moe import formhp_card_paths as cp
        from flliper.srt.layers.moe import formhp_swap_direct as sd
        from flliper.srt.model_loader import exl3_dense as xd

        F = load_forms()
        self.F = F
        if selection is None:
            selection = F.select_for_checkpoint(ckpt)
        if selection.format != "exl3":
            raise V100ExpertsExl3Error(f"V100ExpertsExl3 computes exl3; got {selection.on_line()}")
        self.selection, self.act = selection, selection.act
        self.log = log or (lambda s: None)
        g = self.geom = selection.geometry
        self.H, self.I, self.E, self.K = int(g.hidden), int(g.inter), int(g.n_experts), int(g.top_k)
        q = xd.quant_config(ckpt)
        if q is None:
            raise V100ExpertsExl3Error(f"{ckpt}: not an EXL3 checkpoint")
        self.codebook = str(q.get("codebook") or "3inst").lower()
        if self.codebook not in XK.CODEBOOK_IDS:
            raise V100ExpertsExl3Error(f"{ckpt}: codebook {self.codebook!r}; the sm_70 kernels decode {sorted(XK.CODEBOOK_IDS)}")
        try:
            tab = {k[1]: (v[0], v[2]) for k, v in xd.expert_bits(ckpt).items() if k[0] == "lm"}
        except xd.Exl3DenseError as exc:
            raise V100ExpertsExl3Error(str(exc)) from exc
        self.dev = dev = torch.device(device)
        self.card = str(dev)
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
            p = torch.cuda.get_device_properties(dev)
            if (p.major, p.minor) != (7, 0):
                raise V100ExpertsExl3Error(f"{dev} is {p.name} cc{p.major}.{p.minor}; these kernels are sm_70 only")
            self.card = p.name
        self.lib = lib if lib is not None else (XK.open_lib(self.log) if dev.type == "cuda" else XK.Exl3SimLib())
        self.ckpt, self.spare = ckpt, _norm_spare(spare)
        self.layers = sorted(int(L) for L in assignment)
        missing = [L for L in self.layers if L not in tab]
        if missing:
            raise V100ExpertsExl3Error(f"{ckpt}: no routed experts on layers {missing[:4]} (the checkpoint has {min(tab)}..{max(tab)})")
        self.bits: Dict[int, Tuple[int, int]] = {L: tab[L] for L in self.layers}
        bad = sorted({k for kk in self.bits.values() for k in kk if k not in XK.BITS})
        if bad:
            raise V100ExpertsExl3Error(f"{ckpt}: bit rates K {bad} on this card's layers; the sm_70 gemv is built for K in {XK.BITS}")
        self.experts: Dict[int, List[int]] = {}
        for L in self.layers:
            ex = [int(e) for e in assignment[L]]
            if len(set(ex)) != len(ex) or any(not 0 <= e < self.E for e in ex):
                raise V100ExpertsExl3Error(f"layer {L}: expert ids must be distinct in [0, {self.E})")
            if len(ex) > selection.max_experts_per_layer:
                raise V100ExpertsExl3Error(f"layer {L}: {len(ex)} experts > {selection.max_experts_per_layer} ({selection.on_line()})")
            self.experts[L] = ex
        self.li = {L: i for i, L in enumerate(self.layers)}
        self.cap = {L: min(self.E, len(self.experts[L]) + _sp(self.spare, L)) for L in self.layers}
        self.decode_ladder: Optional[Tuple[int, ...]] = tuple(sorted({int(t) for t in decode_ladder})) if decode_ladder else None
        self.prefill_ladder = tuple(int(b) for b in prefill_ladder) if prefill_ladder else None
        self.prefill_graph = bool(prefill_graph)
        top = max(self.decode_ladder) if self.decode_ladder else min(64, DECODE_WORK_MAX_TOKENS)
        if not 1 <= top <= DECODE_WORK_MAX_TOKENS:
            raise V100ExpertsExl3Error(f"decode ladder {list(self.decode_ladder or ())} outside 1..{DECODE_WORK_MAX_TOKENS}")
        booked = self.cap if spare_booked is None else {L: min(self.E, len(self.experts[L]) + _sp(_norm_spare(spare_booked), L)) for L in self.layers}
        # the grouped prefill's own work area: one step of the prefill ladder's largest rung (decode rows never need more than the ladder's top)
        # (on a CPU device -- the kernels' host simulation, tests -- only with a ladder: the default step is half a gigabyte of work area)
        self.pf_rows = prefill_step_rows(self.prefill_ladder, self.K) if prefill_runs_on() and (dev.type == "cuda" or self.prefill_ladder) else 0
        if self.pf_rows <= top:
            self.pf_rows = 0                                          # a step no larger than the decode work area: that area serves it
        plan = vram_plan(booked, self.bits, self.H, self.I, self.K, top, self.E, prefill_tokens=self.pf_rows)
        ks = sorted({kk for kk in self.bits.values()})
        if dev.type == "cuda":
            free, _t = torch.cuda.mem_get_info(dev)
            margin = (free - plan["total"]) >> 20
            self.log(f"[v100x] VRAM plan {dev} ({self.card}) EXL3 K {ks} codebook {self.codebook} H{self.H} I{self.I} E{self.E} top{self.K} "
                     f"spare {_spare_text(self.spare)}: {plan['slots']} slots x {plan['slot_bytes']} B = {plan['arena'] >> 20} MiB, work {top} rows = "
                     f"{plan['decode'] >> 20} MiB, grouped prefill step {self.pf_rows} rows = {plan['prefill'] >> 20} MiB -> total "
                     f"{plan['total'] >> 20} MiB of {free >> 20} MiB free: margin {margin} MiB")
            if plan["total"] > free:
                raise V100ExpertsExl3Error(f"{dev}: the exl3 plan needs {plan['total'] >> 20} MiB, only {free >> 20} MiB free")
            if margin < PLAN_FREE_MIB:
                self.log(f"[v100x] WARNING margin {margin} MiB < planning target {PLAN_FREE_MIB} MiB (soft line, continuing)")
        self.plan = plan
        H, I = self.H, self.I
        n = {L: max(1, self.cap[L]) for L in self.layers}
        uniform = len(set(self.bits.values())) == 1
        self.vmm, vt, self.vmm_why = None, None, "cpu device"
        self.born: Optional[Dict[int, Any]] = None        # nemochonk-422b-1223: one exportable allocation a layer -- the other cards read / write these slots
        if dev.type == "cuda" and sd.direct_on() and cp.on():
            self.born = cp.born_library(self.layers, lambda L: [(f, (n[L],) + tuple(shape), dtype)
                                                                for f, (shape, dtype) in xa.field_shapes(H, I, *self.bits[L]).items()])
            self.vmm_why = "born in exportable allocations (formhp_card_paths)"
        if self.born is not None:
            vt = {f: {L: self.born[L].views[f] for L in self.layers} for f in xa.FIELDS}
        elif dev.type == "cuda" and uniform:
            k13, k2 = next(iter(self.bits.values()))
            specs = {f: (shape, dtype, 0) for f, (shape, dtype) in xa.field_shapes(H, I, k13, k2).items()}
            self.vmm, vt, self.vmm_why = load_vmm().alloc_layer_fields(dev, specs, n, self.layers, self.log)
        elif dev.type == "cuda":
            self.vmm_why = "the layers differ in bit rate (one VMM region per field needs one slot size)"
        self.f: Dict[str, Dict[int, torch.Tensor]] = {}
        for fname in xa.FIELDS:
            if vt is not None:
                self.f[fname] = vt[fname]
            else:
                self.f[fname] = {}
                for L in self.layers:
                    shape, dtype = xa.field_shapes(H, I, *self.bits[L])[fname]
                    self.f[fname][L] = torch.zeros((n[L],) + shape, dtype=dtype, device=dev)
        self.geom_of = {L: XK.check_fields(self.fields(L), H, I) for L in self.layers}
        self.g2l = torch.full((len(self.layers), self.E), -1, dtype=torch.int32, device=dev)
        for L in self.layers:
            if self.experts[L]:
                self.g2l[self.li[L], torch.tensor(self.experts[L], device=dev)] = torch.arange(len(self.experts[L]), dtype=torch.int32, device=dev)
        self.work_max = XK.Exl3Work(top, self.K, H, I, dev, shards=xa.boot_shards())        # ONE work area: every decode rung uses its head
        self.work: Dict[int, XK.Exl3Work] = {top: self.work_max}
        # ... and ONE for the grouped prefill steps, with the run tables for the fullest layer of this card
        self.work_pf = XK.Exl3Work(self.pf_rows, self.K, H, I, dev, runs_for=max(n.values()), shards=xa.boot_shards()) if self.pf_rows else None
        self._rows_ok: Dict[int, bool] = {}                                                  # width of a run -> did its kernel pass on this card (:meth:`run_rows`)
        self._rows_said = XK.RUN_ROWS
        self.load_report: Dict[int, dict] = {}
        t_all = time.time()
        idx = xd.expert_tensor_index(ckpt, self.layers)
        fds: Dict[str, int] = {}
        try:
            for L in self.layers:
                self._load_layer(L, idx, fds)
        finally:
            for fd in fds.values():
                os.close(fd)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        self.load_s = time.time() - t_all
        nex = sum(len(v) for v in self.experts.values())
        self.log(f"[v100x] loaded {len(self.layers)} layers, {nex} experts (exl3 K {ks}, the checkpoint's own rows) in {self.load_s:.1f}s"
                 + (f"; allocated {torch.cuda.memory_allocated(dev) >> 20} MiB, free {torch.cuda.mem_get_info(dev)[0] >> 20} MiB" if dev.type == "cuda" else ""))
        self.log(selection.on_line("peer-lib", device=str(dev), experts_loaded=nex, ops=type(self.lib).__name__, starts=XK.STARTS))
        if negative_control and nex:
            self._selfcheck()

    # ------------------------------------------------------------------------------------------------ slots
    def fields(self, L: int) -> Dict[str, torch.Tensor]:
        """The six row fields of layer ``L`` ([cap, ...] each)."""
        return {f: self.f[f][L] for f in xa.FIELDS}

    def _vmm_tensors(self) -> Dict[str, Dict[int, torch.Tensor]]:
        return self.f

    # -- memory follows the occupant (formhp_arena_vmm.ChunkLedger). No-ops while the arena is not on demand-committed VMM.
    def claim_slot(self, L: int, slot: int) -> int:
        vm = getattr(self, "vmm", None)
        if vm is None or not getattr(vm, "demand", False):
            return 0
        return load_vmm().claim_slot(vm, self.field_rows(L), int(slot), layer=int(L))

    def release_slots(self, L: int, slots: Sequence[int], fence: Any = None) -> int:
        vm = getattr(self, "vmm", None)
        if vm is None or not getattr(vm, "demand", False):
            return 0
        return load_vmm().release_slots(vm, self.field_rows(L), [int(s) for s in slots], fence, layer=int(L))

    def release_slot(self, L: int, slot: int) -> int:
        vm = getattr(self, "vmm", None)
        if vm is None or not getattr(vm, "demand", False):
            return 0
        return load_vmm().release_slot(vm, self.field_rows(L), int(slot), layer=int(L))

    def field_rows(self, L: int) -> Optional[Dict[str, Tuple[int, int, int]]]:
        """{field: (ptr of the layer's first slot, bytes of ONE expert, cap)}; None = plain torch memory (nothing to lend)."""
        return None if getattr(self, "vmm", None) is None else load_vmm().layer_form_rows(self._vmm_tensors(), L, self.cap[L])

    def vmm_geometry(self) -> dict:
        return load_vmm().layer_form_geometry(getattr(self, "vmm", None), getattr(self, "vmm_why", "not built"),
                                               {} if getattr(self, "vmm", None) is None else self._vmm_tensors(), self.layers, self.cap)

    def slot(self, L: int, l: int) -> int:
        if not 0 <= int(l) < self.cap[L]:
            raise V100ExpertsExl3Error(f"layer {L}: local slot {l} outside 0..{self.cap[L] - 1}")
        return int(l)

    def _record(self, L: int, rec: Any, where: str) -> Dict[str, torch.Tensor]:
        """One expert as the six fields of layer ``L`` (per-slot shapes): from a field dict (a swap payload's views) or from three canonical
        projections (gate, up, down)."""
        shapes = xa.field_shapes(self.H, self.I, *self.bits[L])
        if isinstance(rec, Mapping):
            out = {}
            for f in xa.FIELDS:
                if f not in rec:
                    raise V100ExpertsExl3Error(f"{where}: field {f} missing (have {sorted(rec)})")
                t = rec[f]
                shape, dtype = shapes[f]
                if t.dtype != dtype or int(t.numel()) != int(np.prod(shape)):
                    raise V100ExpertsExl3Error(f"{where}: field {f} is {t.dtype} {tuple(t.shape)}, layer {L} holds {dtype} {shape} per expert")
                out[f] = t.reshape(shape)
            return out
        try:
            fields, cb = xa._expert_fields(*rec)
        except (xa.Exl3ArenaError, TypeError, ValueError) as exc:
            raise V100ExpertsExl3Error(f"{where}: {exc}") from exc
        if cb != self.codebook:
            raise V100ExpertsExl3Error(f"{where}: codebook {cb}, the checkpoint's is {self.codebook}")
        return self._record(L, fields, where)

    def write_slot(self, L: int, l: int, rec: Any, where: str = "") -> None:
        """Write one expert into local slot ``l`` of layer ``L`` -- a byte copy of its six fields."""
        where = where or f"layer {L} slot {l}"
        s = self.slot(L, l)
        fields = self._record(L, rec, where)
        for f in xa.FIELDS:
            self.f[f][L][s].copy_(fields[f])

    def read_slot(self, L: int, l: int) -> Dict[str, torch.Tensor]:
        """The slot's six fields (views of the arena): the payload / export form -- the checkpoint's bytes."""
        s = self.slot(L, l)
        return {f: self.f[f][L][s] for f in xa.FIELDS}

    def slot_projections(self, L: int, l: int):
        """(gate, up, down) canonical projections of a slot on the CPU (checks, tests)."""
        r = self.read_slot(L, l)
        blk = xa.Exl3ArenaBlock(codebook=self.codebook, **{f: r[f].detach().cpu().unsqueeze(0) for f in xa.FIELDS})
        return xa.slot_projections(blk, 0)

    # ------------------------------------------------------------------------------------------------ load
    def _load_layer(self, L: int, idx: Mapping[Tuple[int, int, str, str], Tuple[str, int, int]], fds: Dict[str, int]) -> None:
        """The layer's experts from the shards into the arena: preads straight into a staging array per field, ONE copy per field to the card."""
        t0 = time.time()
        ex = self.experts[L]
        nbytes = 0
        if ex:
            shapes = xa.field_shapes(self.H, self.I, *self.bits[L])
            stage = {f: np.empty((len(ex),) + shape, dtype={torch.int16: np.int16, torch.float16: np.float16}[dtype]) for f, (shape, dtype) in shapes.items()}
            dst = part_rows(int(shapes["w13"][0][0]))
            for l, e in enumerate(ex):
                for (proj, part), (fname, sub) in dst.items():
                    try:
                        path, off, nb = idx[(L, e, proj, part)]
                    except KeyError:
                        raise V100ExpertsExl3Error(f"layer {L} expert {e}: the checkpoint has no {proj}_proj.{part}") from None
                    row = stage[fname][l] if sub is None else stage[fname][l, sub]
                    if row.nbytes != nb:
                        raise V100ExpertsExl3Error(f"layer {L} expert {e} {proj}_proj.{part}: {nb} B in the checkpoint, the layer's row holds {row.nbytes} B")
                    fd = fds.get(path)
                    if fd is None:
                        fd = fds[path] = os.open(path, os.O_RDONLY)
                    got = os.preadv(fd, [memoryview(row).cast("B")], off)
                    if got != nb:
                        raise V100ExpertsExl3Error(f"layer {L} expert {e} {proj}_proj.{part}: short read ({got} of {nb} B) from {path}")
                    nbytes += nb
            for l in range(len(ex)):
                self.claim_slot(L, l)      # backed when placed
            for fname in xa.FIELDS:
                self.f[fname][L][:len(ex)].copy_(torch.from_numpy(stage[fname]))
            del stage
        self.load_report[L] = dict(experts=len(ex), bytes=nbytes, load_s=round(time.time() - t0, 3), converted=False)

    def _selfcheck(self) -> None:
        """One layer call on the card against the float64 reference of the SAME arena bytes (the codec): proves the built library, the pointers and
        the mask on this card before a round is served. A failure is a refusal of the library by name, never a silent wrong expert."""
        L = next((x for x in self.layers if self.experts[x]), None)
        if L is None:
            return
        ex = self.experts[L]
        g = torch.Generator().manual_seed(1121)
        T = min(2, self.work_max.T)
        ids = torch.full((T, self.K), -1, dtype=torch.int32)
        take = ex[: min(len(ex), 2)]
        for t in range(T):
            ids[t, 0] = take[t % len(take)]
            if len(take) > 1 and self.K > 1:
                ids[t, 1] = take[(t + 1) % len(take)]
        foreign = next((e for e in range(self.E) if e not in set(ex)), None)
        if foreign is not None and self.K > 2:
            ids[0, 2] = foreign                                       # a route this card does not hold: must add exactly 0
        w = torch.rand((T, self.K), generator=g, dtype=torch.float32)
        h = (torch.randn((T, self.H), generator=g) * 0.5).to(torch.bfloat16)
        out = self.decode_into(self.work_for(T), L, h.to(self.dev), ids.to(self.dev), w.to(self.dev)).detach().cpu().double()
        loc = {int(e): i for i, e in enumerate(take)}
        blk = xa.Exl3ArenaBlock(codebook=self.codebook, **{f: self.f[f][L][:len(take)].detach().cpu() for f in xa.FIELDS})
        local = torch.tensor([[loc.get(int(e), -1) for e in row] for row in ids.tolist()], dtype=torch.int32)
        ref = xa.masked_moe(h.float(), blk, local, w, out_fp32=True).double()
        rel = float((out - ref).norm() / ref.norm().clamp_min(1e-30))
        self.selfcheck_rel = rel
        if not torch.isfinite(out).all() or rel > 5e-3:
            raise V100ExpertsExl3Error(f"{self.dev}: the EXL3 kernels' self-check on layer {L} failed (rel L2 {rel:.3e} against the float64 reference of the "
                                       "arena's own bytes; limit 5e-3) -- the library is refused")
        self.log(f"[v100x] {XK.MARK} self-check layer {L}: rel L2 {rel:.2e} against the float64 reference (limit 5e-3), a foreign route adds 0")
        if self.work_pf is not None:
            self._selfcheck_runs(L)
            self.run_rows()                                           # (a start that names a wider run: its kernel is held against this one before a prompt meets it)

    def run_rows(self) -> int:
        """v100-1224: how many rows one decoding of an expert's weights serves in the window that comes: what ``FLLIPER_FORMHP_V100_RUN_ROWS`` names (read at every window), once the kernel of that width
        has given the numbers of the one for eight rows on THIS card (:meth:`_check_rows`, once a process and width); until then, and where it did not, eight."""
        want = XK.run_rows()
        if want != XK.RUN_ROWS and want not in self._rows_ok:
            if self.dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
                want = XK.RUN_ROWS                                    # (a graph is being recorded: nothing is tried there)
            else:
                self._rows_ok[want] = self._check_rows(want)
        rows = want if self._rows_ok.get(want, True) else XK.RUN_ROWS
        if rows != self._rows_said:
            self._rows_said = rows
            self.log(f"[v100x] {XK.MARK} a prompt's window decodes an expert once for up to {rows} rows ({XK.ENV_RUN_ROWS}={os.environ.get(XK.ENV_RUN_ROWS, '') or 'unset'})")
        return rows

    def _check_rows(self, rows: int) -> bool:
        """The kernel of ``rows`` rows a decoding against the one of eight on the SAME rows of this card: an expert with more rows than one run holds, one with 41, one with nine, routes of another tier.
        What tells is the tolerance contract (:func:`formhp_tolerance.tol_pair`), never equal bits; a kernel outside it, or an error, keeps the eight, by name -- a prompt goes on, the server does not
        end."""
        from flliper.srt.layers.formhp_tolerance import tol_pair

        L = next((x for x in self.layers if self.experts[x]), None)
        if L is None or self.work_pf is None:
            return False
        ex, t0 = self.experts[L], time.time()
        g = torch.Generator().manual_seed(1224)
        T = min(self.work_pf.T, rows + 9)
        ids = torch.randint(0, self.E, (T, self.K), generator=g, dtype=torch.int32)
        for t in range(T):
            ids[t, 0] = ex[0] if t < rows + 5 else ex[-1]
            if self.K > 1 and len(ex) > 1:
                ids[t, 1] = ex[1] if t < 41 else ex[len(ex) // 2] if t < 50 else ids[t, 1]
        w = torch.rand((T, self.K), generator=g, dtype=torch.float32)
        h = (torch.randn((T, self.H), generator=g) * 0.5).to(torch.bfloat16)
        try:
            args = (self.lib, self.work_pf, self.fields(L), self.g2l[self.li[L]], h.to(self.dev), ids.to(self.dev), w.to(self.dev), self.codebook, self.geom_of[L])
            ref = XK.layer_call_runs(*args, rows=XK.RUN_ROWS).detach().cpu().clone()
            got = XK.layer_call_runs(*args, rows=rows).detach().cpu()
            ok, why, worst = tol_pair(ref, got)
        except Exception as exc:  # noqa: BLE001 -- named; the kernel of eight rows stands
            self.log(f"[v100x] ERROR {XK.MARK} the kernel of {rows} rows a decoding failed its check on {self.dev} ({type(exc).__name__}: {str(exc)[:300]}) -> eight rows a decoding, as before")
            return False
        if not ok:
            self.log(f"[v100x] ERROR {XK.MARK} the kernel of {rows} rows a decoding is not the one of {XK.RUN_ROWS} within the tolerance contract on layer {L} ({T} rows: {why}) -> eight rows a decoding, "
                     "as before")
            return False
        self.log(f"[v100x] {XK.MARK} the kernel of {rows} rows a decoding against the one of {XK.RUN_ROWS}, layer {L}, {T} rows: within the tolerance contract, worst difference {worst:.1e}, "
                 f"{1e3 * (time.time() - t0):.0f} ms")
        return True

    def _selfcheck_runs(self, L: int) -> None:
        """The grouped prefill on this card against the per-slot kernels on the SAME rows: runs of every length (an expert with more than 8 rows,
        several experts, routes of another tier, a token with no local route). The two are one computation -- a difference refuses the library."""
        ex = self.experts[L]
        g = torch.Generator().manual_seed(1122)
        T = min(self.work_pf.T, max(self.work_max.T + 1, 48))
        ids = torch.randint(0, self.E, (T, self.K), generator=g, dtype=torch.int32)                 # mostly another tier's
        for t in range(T):                                                                           # ... and local routes of every run length
            if t % 7 != 3:
                ids[t, t % self.K] = ex[0] if t % 3 else ex[(t // 3) % len(ex)]
        w = torch.rand((T, self.K), generator=g, dtype=torch.float32)
        h = (torch.randn((T, self.H), generator=g) * 0.5).to(torch.bfloat16)
        hd, idd, wd = h.to(self.dev), ids.to(self.dev), w.to(self.dev)
        got = self._prefill(L, hd, idd, wd, rows=XK.RUN_ROWS).detach().cpu()
        ref = torch.empty_like(got)
        step = self.work_max.T
        for t0 in range(0, T, step):
            t1 = min(T, t0 + step)
            ref[t0:t1] = self.decode_into(self.work_max, L, hd[t0:t1], idd[t0:t1], wd[t0:t1]).detach().cpu()
        worst = float((got.double() - ref.double()).abs().max() / ref.double().abs().max().clamp_min(1e-30))
        self.selfcheck_runs_rel = worst
        if not torch.isfinite(got).all() or worst > 1e-5:
            raise V100ExpertsExl3Error(f"{self.dev}: the grouped prefill differs from the per-slot kernels on layer {L} ({T} rows: worst {worst:.3e} of the "
                                       f"largest value; limit 1e-5) -- the library is refused ({ENV_PREFILL_RUNS}=0 = the per-slot chunks)")
        self.log(f"[v100x] {XK.MARK} grouped prefill self-check layer {L}: {T} rows, worst difference to the per-slot kernels {worst:.1e} of the largest "
                 f"value ({'bit-equal' if torch.equal(got, ref) else 'not bit-equal'}); step {self.work_pf.T} rows, {XK.run_cap(self.work_pf.T * self.K, max(1, self.cap[L]))} runs at most")

    # ------------------------------------------------------------------------------------------------ compute
    def holds(self, L: int) -> Sequence[int]:
        return self.experts[L]

    def work_for(self, T: int) -> XK.Exl3Work:
        """The work area of a decode call of ``T`` rows: the ONE area of the ladder's top (a smaller T uses its head)."""
        if not 1 <= int(T) <= self.work_max.T:
            raise V100ExpertsExl3Error(f"work_for: T={T} outside 1..{self.work_max.T} (the top of the decode ladder)")
        return self.work_max

    def decode_into(self, wk: XK.Exl3Work, layer: int, h: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        """The routed experts of this card for ``T = h.shape[0]`` rows -> fp32 [T, H] in the work area (the caller copies out). FIVE kernel starts,
        static shapes per T, the ids read on the card: the graph body. A layer without a held expert gives zeros."""
        T = int(h.shape[0])
        out = wk.out if T == wk.T else wk.out[:T]
        if self.cap[layer] == 0 or not self.experts[layer]:
            out.zero_()
            return out
        return XK.layer_call(self.lib, wk, self.fields(layer), self.g2l[self.li[layer]], h, topk_ids, topk_w, self.codebook, self.geom_of[layer])

    def _prefill(self, layer: int, h: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor, rows: Optional[int] = None) -> torch.Tensor:
        """More rows than the decode ladder's top -> a new fp32 [T, H]: GROUPED steps of the prefill work area (module doc; the numbers of the
        per-slot kernels bit for bit), or -- no such area / switched off -- the per-slot kernels in chunks of the decode work area. ``rows`` = the rows
        one decoding serves (None = :meth:`run_rows`)."""
        T = int(h.shape[0])
        out = torch.empty((T, self.H), dtype=torch.float32, device=self.dev)
        if self.cap[layer] == 0 or not self.experts[layer]:
            out.zero_()
            return out
        wk = self.work_pf
        if wk is not None and T > self.work_max.T:
            rows = self.run_rows() if rows is None else int(rows)
            for t0 in range(0, T, wk.T):
                t1 = min(T, t0 + wk.T)
                out[t0:t1].copy_(XK.layer_call_runs(self.lib, wk, self.fields(layer), self.g2l[self.li[layer]], h[t0:t1], topk_ids[t0:t1],
                                                    topk_w[t0:t1], self.codebook, self.geom_of[layer], rows=rows))
            return out
        step = self.work_max.T
        for t0 in range(0, T, step):
            t1 = min(T, t0 + step)
            out[t0:t1].copy_(self.decode_into(self.work_max, layer, h[t0:t1], topk_ids[t0:t1], topk_w[t0:t1]))
        return out

    def partial(self, layer: int, h: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        T = int(h.shape[0])
        if T == 0:
            return torch.zeros(0, self.H, dtype=torch.float32, device=self.dev)
        return self._prefill(layer, h, topk_ids, topk_w)

    def partial_bf16(self, layer, h, topk_ids, topk_w) -> torch.Tensor:
        return self.partial(layer, h, topk_ids, topk_w).to(torch.bfloat16)

    def launch_starts(self, rows: int):
        return XK.STARTS

    launch_target_us = "-"

    def launch_ref_us(self, rows: int):
        return None      # not measured on a card yet


#: nemochonk-422b-1223: experts a V100 stages per prefill window out of host RAM (raw rows of this layer + of the next + the six contiguous fields = three
#: blobs of 8.3 MB: 380 MiB; the x16 V100 had 1 281 MiB free under load)
COLD_WAVE = 16
ENV_COLD = "FLLIPER_FORMHP_V100_COLD"


def cold_wave() -> int:
    """... and as many more as the start's lent rows are made for (``FLLIPER_FORMHP_PARTNER_LEND_RING=...,v100:<n>``, formhp_partner_lend): there they cost no memory of their own. A round that finds experts in those rows
    stages in the free memory, as few as fit there."""
    from flliper.srt import formhp_partner_lend as pl

    return max(COLD_WAVE, (pl.ring_asked(True) or 0) if pl.on() else 0)


def cold_on() -> bool:
    """A V100 takes its part of a prefill's streamed experts (default ON; 0 = the 5090 and the 3080s only, as before). At the start it says whether the V100s have what that takes; in a running server that has it, the switch file
    turns it from one window to the next."""
    return str(os.environ.get(ENV_COLD, "1")).strip().lower() not in ("0", "false", "off", "no")


def cold_tier_fn(x: "V100ExpertsExl3") -> Callable[..., torch.Tensor]:
    """``tier_fn(block, h, pos, w)`` of the cold share (formhp_peer_cold.PeerColdExecutor) on this card: STREAMED experts through the sm_70 kernels that serve
    its resident ones. ``block`` = the staged experts' fields, contiguous; ``pos`` [T, k] = the expert's row in the block, -1 = not streamed here. nacht5-13:
    this call went to ExLlamaV3's extension, which has no sm_70 build -- every share came back FAILED and the 5090 computed it again."""
    luts: Dict[Tuple[int, int], torch.Tensor] = {}

    def run(block: Any, h: torch.Tensor, pos: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        T, n = int(h.shape[0]), int(block.w13.shape[0])
        out = torch.zeros((T, x.H), dtype=torch.float32, device=h.device)
        if T == 0 or n == 0:
            return out
        wk = x.work_pf if x.work_pf is not None else x.work_max
        cap = int(wk.runs_for) or n                                       # the run tables hold this many local experts
        hb = h.to(torch.bfloat16).contiguous()
        wf = w.to(torch.float32).contiguous()
        for a in range(0, n, cap):
            b = min(n, a + cap)
            m = b - a
            fields = {f: getattr(block, f)[a:b] for f in xa.FIELDS}
            geom = XK.check_fields(fields, x.H, x.I)
            lut = luts.get((m, n))
            if lut is None:                                               # id = row of the part, m = "not here"
                lut = luts[(m, n)] = torch.cat([torch.arange(m, dtype=torch.int32, device=h.device), torch.full((1,), -1, dtype=torch.int32, device=h.device)])
            ids = torch.where((pos >= a) & (pos < b), pos - a, torch.full_like(pos, m)).to(torch.int32).contiguous()
            more = dict(rows=x.run_rows()) if int(wk.runs_for) > 0 else {}
            for t0 in range(0, T, wk.T):
                t1 = min(T, t0 + wk.T)
                call = XK.layer_call_runs if int(wk.runs_for) > 0 else XK.layer_call
                out[t0:t1] += call(x.lib, wk, fields, lut, hb[t0:t1], ids[t0:t1], wf[t0:t1], x.codebook, geom, **more)
        return out

    return run


def cold_convert() -> Callable[..., Any]:
    """The staged rows -> the six fields, each CONTIGUOUS over the experts (the 3080s read the raw rows in place through pointer tables; these kernels walk one
    base address per field). No ``views``: the executor then takes the copy -- into ``out`` ({field: [n, ...]}, rows of its own: ``rows_for``), else into fresh memory."""
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.expfmt.formats import exl3 as fx

    base = ef.current().cold_convert()

    def conv(w13b: Any, w2b: Any, sg: Any = None, sd: Any = None, *, layer: Any = None, out: Optional[Mapping[str, torch.Tensor]] = None) -> Any:
        if out is None:
            return base(w13b, w2b, sg, sd, layer=layer)
        blk = base.views(w13b, w2b, sg, sd, layer=layer)
        for f in xa.FIELDS:
            out[f].copy_(getattr(blk, f))
        return dataclasses.replace(blk, **{f: out[f] for f in xa.FIELDS})

    def rows_for(layer: int, n: int, device: Any) -> Dict[str, torch.Tensor]:
        """Room for ``n`` experts of ``layer``, every field in one piece."""
        return {f: torch.empty((int(n), *shape), dtype=dtype, device=device) for f, (shape, dtype) in xa.field_shapes(*fx._geometry(), *fx.layer_bits(layer)).items()}

    conv.wants_layer = True  # type: ignore[attr-defined]
    conv.rows_for = rows_for  # type: ignore[attr-defined]
    return conv


_INDEX: Dict[str, Dict[Tuple[int, int, str, str], Tuple[str, int, int]]] = {}


def expert_record(ckpt: str, layer: int, expert: int, hidden: int, inter: int) -> Dict[str, torch.Tensor]:
    """ONE expert straight from the checkpoint as the six row fields (CPU tensors, per-slot shapes) -- the record a LAND takes and a payload is
    packed from; the bytes are the checkpoint's. Where they lie is read once per process, for all layers."""
    from flliper.srt.model_loader import exl3_dense as xd

    key = os.path.realpath(ckpt)
    idx = _INDEX.get(key)
    if idx is None:
        idx = _INDEX[key] = xd.expert_tensor_index(ckpt)
    bits = {k[1]: (v[0], v[2]) for k, v in xd.expert_bits(ckpt).items() if k[0] == "lm"}
    if int(layer) not in bits:
        raise V100ExpertsExl3Error(f"{ckpt}: no routed experts on layer {layer}")
    shapes = xa.field_shapes(hidden, inter, *bits[int(layer)])
    out = {f: torch.empty(shape, dtype=dtype) for f, (shape, dtype) in shapes.items()}
    dst = part_rows(int(shapes["w13"][0][0]))
    for (proj, part), (fname, sub) in dst.items():
        try:
            path, off, nb = idx[(int(layer), int(expert), proj, part)]
        except KeyError:
            raise V100ExpertsExl3Error(f"layer {layer} expert {expert}: the checkpoint has no {proj}_proj.{part}") from None
        row = out[fname] if sub is None else out[fname][sub]
        arr = row.numpy()
        if arr.nbytes != nb:
            raise V100ExpertsExl3Error(f"layer {layer} expert {expert} {proj}_proj.{part}: {nb} B in the checkpoint, the row holds {arr.nbytes} B")
        with open(path, "rb") as fh:
            got = os.preadv(fh.fileno(), [memoryview(arr).cast("B")], off)
        if got != nb:
            raise V100ExpertsExl3Error(f"layer {layer} expert {expert} {proj}_proj.{part}: short read ({got} of {nb} B) from {path}")
    return out


def make_experts(ckpt: str, assignment: Mapping[int, Sequence[int]], device, *, selection=None, **kw):
    return V100ExpertsExl3(ckpt, assignment, device, selection=selection, **kw)
