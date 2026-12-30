# SPDX-License-Identifier: Apache-2.0
"""formhp_pdv100_worker -- pd-v100 B1 (21.12.2026): ONE card's stage of the V100 prefill group -- its blocks of the model, the fixed ones
bound on the card for good, the others streamed through slots, a chunk run through them in order with the block program
(formhp_pdv100_block).

Main 21.12.: the P group runs as its own process per V100 (pipeline stages v100a / v100b) outside the server, tied to rank 0 by
shared memory; never part of the decode round; restarted independently of the server. This module is the stage itself (the process, its
mailbox and the hand-off are built on it).

THE WEIGHTS (W4A16, activations 16 bit): the P worker's model is the model's own module (MistralLarge5TextModel of
the block range, the experts' parameters never materialised), loaded by the model's own loader -- so the MXFP8 projections are packed by
the model's own rule (``ml5_mxfp8``: Basalt's pack, the release / own scales), the same values the decode cards hold. A block's DENSE
RECORD (:func:`pack_block`) = those packs (E4M3 codes + scale bytes) and every other parameter as the module holds it, one contiguous run
of bytes (formhp_formstore.record_layout: 64-B aligned fields) -- one copy into a slot. On the card (:func:`unpack`) an MXFP8 projection is
dequantised exactly in fp32 and rounded once to fp16 into the slot's fp16 region, every other parameter is a view of the copied bytes;
:func:`bind` hands the module those tensors as its parameters (no ``.mx`` any more: the model's F.linear computes them with fp16
activations -- never W8A8 on the V100). The routed experts come from the TM store (formhp_pdv100_store): a slot's TM region and its
TmBlock (pointer tables made once a slot), the refused experts beside it in fp32.

THE STREAM: ``n_slots`` slots round robin (default 2: while one block computes, the next one's bytes come in on a copy stream); a slot is
written again only after the block that last read it is done (an event). On the CPU (the tests) the same code runs synchronously.
"""
from __future__ import annotations

import ctypes
import dataclasses
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

MARK = "PDV100-WORKER"


def _ml5():
    from flliper.srt.models import mistral_large_5 as m

    return m


def _fs():
    from flliper.srt.layers.moe import formhp_formstore as FS

    return FS


def _B():
    from flliper.srt import formhp_pdv100_block as B

    return B


def _mo():
    from flliper.srt import formhp_pdv100_moe as MO

    return MO


# ---------------------------------------------------------------------------------------------------------------------------------------
# a block's dense record
# ---------------------------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class DenseField:
    """One parameter of a block: ``path`` in the block module, ``kind`` "mx" (an MXFP8 projection: codes + scale bytes, dequantised into
    fp16 on the card) or "plain" (the tensor as the module holds it), its bound ``shape`` / ``dtype``."""
    path: str
    kind: str
    shape: Tuple[int, ...]
    dtype: str


def _is_expert(path: str) -> bool:
    return path.rsplit(".", 1)[-1].startswith("experts_")


def dense_fields(blk: nn.Module) -> List[DenseField]:
    """Every parameter of the block but the routed experts (the TM store's) and the MXFP8 scale storages (part of their projection)."""
    out: List[DenseField] = []
    for path, p in blk.named_parameters():
        if _is_expert(path) or path.endswith("__mxs"):
            continue
        mx = getattr(p, "mx", None)
        if mx is not None:
            out.append(DenseField(path, "mx", (int(mx.n), int(mx.k)), "float16"))
        else:
            out.append(DenseField(path, "plain", tuple(int(s) for s in p.shape), str(p.dtype).replace("torch.", "")))
    return out


@dataclasses.dataclass
class DenseLayout:
    fields: List[DenseField]
    packed: List[Dict[str, Any]]          # formhp_formstore.record_layout of the copied bytes
    packed_bytes: int
    fp16: List[Dict[str, Any]]            # the fp16 region of the MXFP8 projections
    fp16_bytes: int


def dense_layout(fields: List[DenseField]) -> DenseLayout:
    FS = _fs()
    packed: Dict[str, Tuple[Tuple[int, ...], torch.dtype]] = {}
    fp16: Dict[str, Tuple[Tuple[int, ...], torch.dtype]] = {}
    for f in fields:
        if f.kind == "mx":
            n, k = f.shape
            packed[f.path + "#codes"] = ((n, k), torch.uint8)
            packed[f.path + "#scales"] = ((n, k // 32), torch.uint8)
            fp16[f.path] = ((n, k), torch.float16)
        else:
            packed[f.path] = (f.shape, getattr(torch, f.dtype))
    pt, pb, _ = FS.record_layout(packed)
    ut, ub, _ = FS.record_layout(fp16)
    return DenseLayout(list(fields), pt, FS._align(pb), ut, FS._align(ub))


def _param_of(blk: nn.Module, path: str) -> Tuple[nn.Module, str]:
    mod_path, _, leaf = path.rpartition(".")
    return (blk.get_submodule(mod_path) if mod_path else blk), leaf


def pack_block(blk: nn.Module, lay: DenseLayout) -> torch.Tensor:
    """The block's dense record (host uint8 [packed_bytes]) from the module as loaded (MXFP8 projections still packed: ``param.mx``)."""
    out = torch.zeros(lay.packed_bytes, dtype=torch.uint8)
    at = {e["name"]: e for e in lay.packed}
    for f in lay.fields:
        mod, leaf = _param_of(blk, f.path)
        p = mod._parameters[leaf]
        if f.kind == "mx":
            parts = ((f.path + "#codes", p.mx.codes), (f.path + "#scales", p.mx.sbytes()))
        else:
            parts = ((f.path, p.data),)
        for name, t in parts:
            e = at[name]
            out[e["offset"]:e["offset"] + e["nbytes"]] = t.detach().contiguous().view(torch.uint8).reshape(-1).cpu()
    return out


def unpack(packed: torch.Tensor, fp16: Optional[torch.Tensor], lay: DenseLayout) -> Dict[str, torch.Tensor]:
    """The record's bytes (on the card) -> the block's parameter tensors: an MXFP8 projection dequantised exactly in fp32 and rounded once
    into ``fp16`` (the slot's fp16 region), every other parameter a view of ``packed``."""
    from flliper.srt.models import ml5_mxfp8 as MX

    at = {e["name"]: e for e in lay.packed}
    ut = {e["name"]: e for e in lay.fp16}

    def view(buf: torch.Tensor, e: Dict[str, Any]) -> torch.Tensor:
        return buf[e["offset"]:e["offset"] + e["nbytes"]].view(getattr(torch, e["dtype"])).reshape(e["shape"])

    out: Dict[str, torch.Tensor] = {}
    for f in lay.fields:
        if f.kind == "mx":
            dst = view(fp16, ut[f.path])
            dst.copy_(MX.dequant_mxfp8(view(packed, at[f.path + "#codes"]), view(packed, at[f.path + "#scales"]), torch.float32))
            out[f.path] = dst
        else:
            out[f.path] = view(packed, at[f.path])
    return out


def to_p_form(blk: nn.Module, lay: DenseLayout) -> None:
    """The block module in the P worker's form: an MXFP8 projection becomes a plain parameter (its scale storage and its rule gone -- the
    model's F.linear then computes it with fp16 activations), every dense parameter an empty placeholder until :func:`bind`."""
    for f in lay.fields:
        mod, leaf = _param_of(blk, f.path)
        if f.kind == "mx":
            mod._parameters.pop(leaf + "__mxs", None)
            (mod.__dict__.get("_mx_rules") or {}).pop(leaf, None)
        mod._parameters[leaf] = nn.Parameter(torch.empty(0, dtype=getattr(torch, f.dtype)), requires_grad=False)


def bind(blk: nn.Module, tensors: Dict[str, torch.Tensor]) -> None:
    """The block's parameters := ``tensors`` (views into a slot or a fixed buffer; no copy)."""
    for path, t in tensors.items():
        mod, leaf = _param_of(blk, path)
        mod._parameters[leaf] = nn.Parameter(t, requires_grad=False)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the P worker's model of a block range, from the checkpoint
# ---------------------------------------------------------------------------------------------------------------------------------------
def _ckpt_index(ckpt: str) -> Dict[str, str]:
    import json
    import os

    for fn in ("consolidated.safetensors.index.json", "model.safetensors.index.json"):
        p = os.path.join(ckpt, fn)
        if os.path.exists(p):
            with open(p) as f:
                return dict(json.load(f)["weight_map"])
    raise FileNotFoundError(f"{ckpt}: no safetensors index")


def load_p_model(ckpt: str, first: int, last: int, with_embed: bool = False, with_head: bool = False, log: Callable[[str], None] = print):
    """The model module of blocks [first, last] (MistralLarge5TextModel in fp16, built on the meta device, every parameter but the routed
    experts materialised on the CPU, the MXFP8 views bound) loaded by the model's own loader from ``ckpt`` -- only the tensors of these
    blocks (the experts never: the TM store holds them). -> (model, config, the loader's counts)."""
    import json
    import os

    from safetensors import safe_open

    from flliper.srt.configs import mistral_large_5 as C

    M = _ml5()
    with open(os.path.join(ckpt, "params.json")) as f:
        params = json.load(f)
    cfg = C.mistral_large_5_config_from_params(params)
    with torch.device("meta"):
        m = M.MistralLarge5TextModel(cfg, dtype=torch.float16, first_block=int(first), last_block=int(last), with_embed=bool(with_embed),
                                     with_head=bool(with_head))
    n_mat = 0
    for mod in m.modules():
        for name, p in list(mod._parameters.items()):
            if p is None or name.startswith("experts_"):
                continue
            mod._parameters[name] = nn.Parameter(torch.empty(p.shape, dtype=p.dtype), requires_grad=False)
            n_mat += p.numel() * p.element_size()
    M.mx_bind(m)
    wm = _ckpt_index(ckpt)
    blocks, index = cfg.blocks, C.sublayer_index(cfg.blocks)
    lo, hi = int(first), int(last)

    def wanted(name: str) -> bool:
        try:
            a = C.map_checkpoint_name(name, blocks, index)
        except KeyError:
            return False
        if a.kind not in (C.KIND_PARAM, C.KIND_FP8_SCALE) or a.target is None or a.expert is not None:
            return False
        if a.target.startswith("blocks."):
            return lo <= int(a.target.split(".")[1]) <= hi
        return (a.target == "embed_tokens" and with_embed) or (a.target in ("readout_logit", "norm", "lm_head") and with_head)

    names = [n for n in wm if wanted(n)]
    by_shard: Dict[str, List[str]] = {}
    for n in names:
        by_shard.setdefault(wm[n], []).append(n)

    def tensors():
        for fn, ns in sorted(by_shard.items()):
            with safe_open(os.path.join(ckpt, fn), framework="pt") as f:
                for n in ns:
                    yield n, f.get_tensor(n)

    counts = M.load_checkpoint(m, tensors(), strict=False)
    targets = {C.map_checkpoint_name(n, blocks, index).target for n in names}
    missing = [n for n, p in m.named_parameters() if not n.rsplit(".", 1)[-1].startswith("experts_") and not n.endswith("__mxs")
               and n not in targets]
    if missing:
        raise RuntimeError(f"{MARK}: {len(missing)} parameter(s) of blocks {lo}..{hi} have no tensor in {ckpt}: {missing[:6]}")
    log(f"{MARK} model blocks {lo}..{hi} (embed {int(bool(with_embed))}, head {int(bool(with_head))}): {len(names)} checkpoint tensors, "
        f"{n_mat / 2**30:.2f} GiB materialised on the CPU, loader {counts}")
    return m, cfg, counts


# ---------------------------------------------------------------------------------------------------------------------------------------
# slots and the stage
# ---------------------------------------------------------------------------------------------------------------------------------------
class Slot:
    """Card memory of ONE streamed block: the record's bytes (the H2D target), the fp16 region of its MXFP8 projections, the TM region of
    a MoE block's experts (with its TmBlock, pointer tables made once); ``holds`` = the block id whose bytes are in it, ``done`` = the event
    after the last block that read it (None on the CPU)."""

    def __init__(self, packed_bytes: int, fp16_bytes: int, tm_bytes: int, device) -> None:
        dev = torch.device(device)
        self.packed = torch.empty(int(packed_bytes), dtype=torch.uint8, device=dev)
        self.fp16 = torch.empty(int(fp16_bytes), dtype=torch.uint8, device=dev)
        self.tm = torch.empty(int(tm_bytes), dtype=torch.uint8, device=dev) if tm_bytes else None
        self.tm_block = None
        #: the experts of the held MoE block whose bytes are in ``tm``: None = all (or not a MoE block), else a set (routed-only fetches)
        self.tm_have: Optional[set] = None
        self.holds: Optional[int] = None
        self.done = None
        self.arrived = None
        self.used = 0                         # the stage's clock when a block last ran from it (the LRU order of the block cache)


class _MemLoc(ctypes.Structure):
    """cudaMemLocation: type, id. A plain ctypes.Structure -- its own __init__ takes the fields by position
    (a @dataclasses.dataclass decorator here generated an __init__ WITHOUT fields, so every _MemLoc(type, id) raised TypeError and the
    batched expert copies fell back to one by one on every boot: "self-test failed (TypeError: _MemLoc.__init__() takes 1 positional
    argument but 3 were given)")."""
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _MemcpyAttr(ctypes.Structure):
    """cudaMemcpyAttributes (CUDA 12.8 runtime): srcAccessOrder, srcLocHint, dstLocHint, flags."""
    _fields_ = [("srcAccessOrder", ctypes.c_int), ("srcLocHint", _MemLoc), ("dstLocHint", _MemLoc), ("flags", ctypes.c_uint)]


class BatchCopy:
    """(Basalt prompt.cpp:467-480):
    a block's expert runs host -> card in ONE cudaMemcpyBatchAsync (CUDA 12.8 runtime; the V100 driver 580 has it). On only after
    a self-test on this card moved a few runs byte for byte (:meth:`selftest`); a refused call turns it off for good -- the copies then
    go one by one, the bytes and where they land the same. FLLIPER_PDV100_BATCH_COPY=0: off. Locked for everybody (utils/cuda_batch_copy: NVBug 7147021, wrong data
    or Xid 32 at a few hundred pieces, which a self-test of three does not find)."""

    SRC_ORDER_STREAM = 1          # cudaMemcpySrcAccessOrderStream
    LOC_DEVICE, LOC_HOST = 1, 2   # cudaMemLocationTypeDevice / Host
    FLAG_OVERLAP = 1              # cudaMemcpyFlagPreferOverlapWithCompute

    def __init__(self, device_index: int, log: Callable[[str], None] = lambda _m: None):
        self.fn = None
        self.ok = False
        self.why = "not tested"
        self.log = log
        self.dev = int(device_index)
        if os.environ.get("FLLIPER_PDV100_BATCH_COPY", "1") == "0":
            self.why = "off (FLLIPER_PDV100_BATCH_COPY=0)"
            return
        from flliper.srt.utils import cuda_batch_copy

        self.why = cuda_batch_copy.why_not("a V100 stage's expert blocks (formhp_pdv100_worker.BatchCopy)")
        if self.why:
            return
        try:
            from flliper.srt import formhp_pdv100_kvshm as KVS

            lib = KVS._cudart_lib()
            fn = getattr(lib, "cudaMemcpyBatchAsync", None) if lib is not None else None
            if fn is None:
                self.why = "the runtime has no cudaMemcpyBatchAsync"
                return
            ver = ctypes.c_int(0)
            lib.cudaRuntimeGetVersion(ctypes.byref(ver))
            if not 12080 <= int(ver.value) < 13000:     # 12.8's signature (with failIdx); 13.0 dropped failIdx
                self.why = f"runtime {int(ver.value)}: not the 12.8 signature -- one by one"
                return
            fn.restype = ctypes.c_int
            fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
                           ctypes.POINTER(_MemcpyAttr), ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
                           ctypes.c_void_p]
            self.fn = fn
            self.why = "found, not tested yet"
        except Exception as exc:  # noqa: BLE001
            self.why = f"no runtime ({type(exc).__name__})"

    def __call__(self, dsts: Sequence[int], srcs: Sequence[int], sizes: Sequence[int], stream_handle: int) -> bool:
        """The copies queued on the stream in one call -> True; False = not done (refused: off from now on)."""
        if not self.ok or self.fn is None or not dsts:
            return False
        n = len(dsts)
        d = (ctypes.c_void_p * n)(*[int(x) for x in dsts])
        s_ = (ctypes.c_void_p * n)(*[int(x) for x in srcs])
        z = (ctypes.c_size_t * n)(*[int(x) for x in sizes])
        attr = _MemcpyAttr(self.SRC_ORDER_STREAM, _MemLoc(self.LOC_HOST, 0), _MemLoc(self.LOC_DEVICE, self.dev), self.FLAG_OVERLAP)
        idx = (ctypes.c_size_t * 1)(0)
        fail = ctypes.c_size_t(0)
        rc = self.fn(d, s_, z, n, ctypes.byref(attr), idx, 1, ctypes.byref(fail), ctypes.c_void_p(int(stream_handle)))
        if rc != 0:
            self.ok = False
            self.why = f"refused (cudaError {rc} at copy {int(fail.value)}) -- one by one from now on"
            self.log(f"{MARK} batched expert copies {self.why}")
            return False
        return True

    def selftest(self, device) -> str:
        """Three runs of a pinned host buffer to the card in one call, read back, compared byte for byte -> on, else off (named)."""
        if self.fn is None:
            return self.why
        try:
            host = torch.empty(3 * 65536 + 4096, dtype=torch.uint8).pin_memory()
            host.copy_(torch.randint(0, 255, host.shape, dtype=torch.uint8, generator=torch.Generator().manual_seed(7)))
            dst = torch.zeros(3 * 65536 + 4096, dtype=torch.uint8, device=device)
            st = torch.cuda.Stream(device)
            runs = [(0, 4096), (65536, 65536 + 32768), (2 * 65536 + 100, 3 * 65536 + 4096)]     # unaligned, odd sizes
            self.ok = True
            done = self([dst.data_ptr() + a for a, _ in runs], [host.data_ptr() + a for a, _ in runs], [b - a for a, b in runs],
                        st.cuda_stream)
            st.synchronize()
            good = done and all(torch.equal(dst[a:b].cpu(), host[a:b]) for a, b in runs) and not bool(dst[4096:65536].any())
            if not good:
                self.ok = False
                self.why = "self-test: the bytes differ -- one by one" if done else self.why
            else:
                self.why = "on (self-test: 3 runs byte for byte)"
        except Exception as exc:  # noqa: BLE001 -- the copies one by one, named
            self.ok = False
            self.why = f"self-test failed ({type(exc).__name__}: {str(exc)[:100]}) -- one by one"
        return self.why


@dataclasses.dataclass
class TmSource:
    """Where a MoE block's experts come from: ``host(ordinal)`` -> uint8 [E * stride] host bytes in the store's layout (a view of the shared
    block, formhp_pdv100_store.block_view), ``index`` the store's StoreIndex (fields / stride / bad), ``side(ordinal)`` -> the refused
    experts' exact fp32 weights {e: (w1, w2)} (cached by the caller)."""
    host: Callable[[int], torch.Tensor]
    index: Any
    side: Callable[[int], Dict[int, Tuple[torch.Tensor, torch.Tensor]]]


class H2DWatch(TorchDispatchMode):
    """Every copy host -> card made OUTSIDE the stage's copy stream while a block fetch of it is open:
    such a copy queues behind the fetches (RowsPool.page_on). An
    instrument: around the start's warm-up (its line names the count) and in the tests; ``seen`` = [(op, bytes, open fetches, block)]."""

    def __init__(self, stage: "PStage") -> None:
        super().__init__()
        self.stage = stage
        self.seen: List[Tuple[str, int, int, Optional[int]]] = []

    @staticmethod
    def _tensors(x) -> List[torch.Tensor]:
        if isinstance(x, torch.Tensor):
            return [x]
        if isinstance(x, (list, tuple)):
            return [t for y in x for t in H2DWatch._tensors(y)]
        return []

    @staticmethod
    def crossing(name: str, args, out) -> int:
        """The bytes this op sends host -> card (0: none)."""
        def host(t):
            return isinstance(t, torch.Tensor) and t.device.type == "cpu"

        def card(t):
            return isinstance(t, torch.Tensor) and t.device.type not in ("cpu", "meta")

        if name == "aten::copy_":
            return args[1].numel() * args[1].element_size() if card(args[0]) and host(args[1]) else 0
        if name in ("aten::_to_copy", "aten::to"):
            return args[0].numel() * args[0].element_size() if host(args[0]) and card(out) else 0
        if name == "aten::lift_fresh":                       # torch.tensor([...], device=card): built on the host, sent
            return out.numel() * out.element_size() if card(out) else 0
        if args and card(args[0]):                           # an index list / host index into a card tensor travels inside the op
            return sum(t.numel() * t.element_size() for t in H2DWatch._tensors(args[1:]) if host(t) and t.dim() > 0)
        return 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        st = self.stage
        n = len(st._open)
        if n and not st._on_copy_stream:
            nb = self.crossing(func._schema.name, args, out)
            if nb:
                self.seen.append((func._schema.name, int(nb), n, st._running))
        return out

    def text(self) -> str:
        if not self.seen:
            return "0"
        by: Dict[Tuple[str, Optional[int]], List[int]] = {}
        for name, nb, _n, b in self.seen:
            by.setdefault((name, b), []).append(nb)
        return f"{len(self.seen)} (" + ", ".join(f"{k[0]} in block {k[1]} x{len(v)}, {max(v)} B" for k, v in list(by.items())[:6]) + ")"


class PStage:
    """One card's blocks ``blocks`` {block id: module} in order. ``fixed`` = bound on the card at construction; every other block streams
    through ``n_slots`` slots each time a chunk passes. ``kernels`` = the block program's card points (formhp_pdv100_block.V100Kernels with
    its TM stage); ``tm`` = the experts' source; ``ordinal`` = {block id: MoE ordinal} of the MoE blocks."""

    def __init__(self, blocks: Dict[int, nn.Module], fixed: Sequence[int], device, kernels, tm: Optional[TmSource] = None,
                 ordinal: Optional[Dict[int, int]] = None, n_slots: int = 2, pin: bool = True, log: Callable[[str], None] = lambda _m: None,
                 records: Optional[Dict[int, torch.Tensor]] = None, layouts: Optional[Dict[int, "DenseLayout"]] = None):
        """``records`` / ``layouts`` = the blocks' dense records and layouts read from the dense store (formhp_pdv100_densestore): the
        modules may then be META (nothing materialised, nothing packed on the CPU); without them the records are packed from the
        loaded modules."""
        self.dev = torch.device(device)
        self.order = sorted(int(b) for b in blocks)
        self.blocks = {int(b): m for b, m in blocks.items()}
        self.fixed = {int(b) for b in fixed}
        self.kernels, self.tm, self.log = kernels, tm, log
        self._open: set = set()                  # the blocks whose fetch was started and whose run has not begun (H2DWatch)
        self._on_copy_stream = False
        self._running: Optional[int] = None
        self._refused: Dict[int, Tuple[Dict[int, Any], Optional[torch.Tensor]]] = {}      # MoE ordinal -> its refused experts (:meth:`_side_of`)
        self._head = torch.zeros(1, dtype=torch.float32, device=self.dev)
        self.ordinal = {int(b): int(o) for b, o in (ordinal or {}).items()}
        self.lay: Dict[int, DenseLayout] = {}
        self.records: Dict[int, torch.Tensor] = {}
        cuda = self.dev.type == "cuda"
        for b in self.order:
            blk = self.blocks[b]
            if records is not None and layouts is not None:
                lay = self.lay[b] = layouts[b]
                self.records[b] = records[b]
            else:
                lay = self.lay[b] = dense_layout(dense_fields(blk))
                rec = pack_block(blk, lay)
                self.records[b] = rec.pin_memory() if (cuda and pin) else rec
            to_p_form(blk, lay)
        self._fixed_bufs: Dict[int, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = {}
        for b in sorted(self.fixed):
            lay = self.lay[b]
            packed = self.records[b].to(self.dev)
            fp16 = torch.empty(lay.fp16_bytes, dtype=torch.uint8, device=self.dev)
            bind(self.blocks[b], unpack(packed, fp16, lay))
            tmb = None
            if b in self.ordinal:
                tmb = self._tm_resident(b)
            self._fixed_bufs[b] = (packed, fp16, tmb)
        streamed = [b for b in self.order if b not in self.fixed]
        self.slots: List[Slot] = []
        self._slot_geo = (0, 0, 0)
        if streamed:
            pb = max(self.lay[b].packed_bytes for b in streamed)
            ub = max(self.lay[b].fp16_bytes for b in streamed)
            tb = self.tm.index.block_bytes if (self.tm is not None and any(b in self.ordinal for b in streamed)) else 0
            self._slot_geo = (pb, ub, tb)
            self.slots = [Slot(pb, ub, tb, self.dev) for _ in range(max(1, int(n_slots)))]
        self.copy_stream = torch.cuda.Stream(self.dev) if cuda else None
        self.batch_copy: Optional[BatchCopy] = None
        if cuda and self.tm is not None:
            self.batch_copy = BatchCopy(self.dev.index if self.dev.index is not None else torch.cuda.current_device(), log=log)
            log(f"{MARK} batched expert copies: {self.batch_copy.selftest(self.dev)}")
        self._next = 0
        self._clock = 0
        self.loads = 0
        #: (instruments, no lever): a job's H2D (per fetch: bytes, events around the copies on the copy stream), the
        #: compute stream's waits for bytes (events around the wait), the blocks' compute (events around block_forward) -- read and
        #: cleared per job by :meth:`take_meter`
        self.meter = cuda and os.environ.get("FLLIPER_PDV100_METER", "1") != "0"
        self._m_fetch: List[Tuple[int, int, Any, Any]] = []
        self._m_wait: List[Tuple[Any, Any]] = []
        self._m_comp: List[Tuple[int, Any, Any]] = []
        self._m_fetched: Dict[int, int] = {}
        self._m_tmfull: Dict[int, int] = {}               # whole TM blocks moved (the meter's unrouted bytes count only these)
        self._m_wait_in: List[Tuple[int, Any, Any]] = []  # waits for bytes INSIDE a block's compute (the deferred expert waits)
        self._m_start: List[Tuple[Any, Any]] = []         # A pass's start (its fetches begin) -> its first block's start
        self._expert_wait: Dict[int, Tuple[int, Any]] = {}
        #: (lever 1): a pass of at most ``routed_rows`` rows (each job's chunk in one piece) fetches only the ROUTED
        #: experts of a streamed MoE block -- a block's routing depends only on its input (the shortcut read before the mixer), so it is
        #: known before the block runs; at ``routed_full`` x E experts or more the whole TM block comes. FLLIPER_PDV100_ROUTED_ROWS=0: off
        self.routed_rows = int(os.environ.get("FLLIPER_PDV100_ROUTED_ROWS", "2048") or 0)
        self.routed_full = float(os.environ.get("FLLIPER_PDV100_ROUTED_FULL", "0.8") or 0.8)
        #: Basalt's overlap (prompt.cpp:612-623): the routed experts' copies waited for at the expert products (0 = right after them)
        self.defer_experts = os.environ.get("FLLIPER_PDV100_DEFER_EXPERTS", "1") != "0"
        self.last_routed: Optional[Dict[str, Any]] = None
        #: (before building the next block's prefetch: measure first): in a routed-only pass, each streamed MoE block's
        #: experts PREDICTED from the previous block's input (this block's router on it) against the true ones -- hits, misses, wasted
        self.predict_meter = os.environ.get("FLLIPER_PDV100_PREDICT_METER", "1") != "0"
        self.last_predict: Optional[Dict[str, Any]] = None
        log(f"{MARK} stage blocks {self.order[0]}..{self.order[-1]}: fixed {sorted(self.fixed)}, streamed {streamed} through {len(self.slots)} "
            f"slot(s) of {(self.slots[0].packed.numel() + self.slots[0].fp16.numel() + (self.slots[0].tm.numel() if self.slots[0].tm is not None else 0)) / 2**20:.0f} MiB"
            if self.slots else f"{MARK} stage blocks {self.order[0]}..{self.order[-1]}: all fixed")

    # -- the experts --------------------------------------------------------------------------------------------------------------------
    def _tm_block(self, b: int, buf: torch.Tensor, blk_tm=None):
        from flliper.srt import formhp_pdv100_store as ST

        base = blk_tm if blk_tm is not None else ST.slot_block(self.kernels.tm_stage, buf, self.tm.index)
        side, refused = self._side_of(b)
        return base, dataclasses.replace(base, side=side, refused=refused)

    def _side_of(self, b: int) -> Tuple[Dict[int, Any], Optional[torch.Tensor]]:
        """The refused experts of MoE block ``b`` and their mask, on the card ONCE (the mask's index list crossed at every fetch of
        the block, the weights at its first -- run_chunks asks before the pass's fetches start)."""
        o = self.ordinal[b]
        got = self._refused.get(o)
        if got is None:
            side = self.tm.side(o) if self.tm.index.bad_of(o) else {}
            got = self._refused[o] = (side, _mo().refused_mask(int(self.tm.index.n_experts), sorted(side), self.dev) if side else None)
        return got

    def _tm_resident(self, b: int):
        buf = self.tm.host(self.ordinal[b]).to(self.dev)
        base, blk = self._tm_block(b, buf)
        self.kernels.tm_blocks[id(self.blocks[b].moe)] = blk
        return buf

    # -- the stream ---------------------------------------------------------------------------------------------------------------------
    def _fetch(self, b: int, slot: Slot, with_tm: bool = True) -> None:
        """Block ``b``'s bytes into ``slot`` on the copy stream -- once the block that last read the slot is done; ``slot.arrived`` = its event.
        ``with_tm`` False (a routed-only pass): a MoE block's dense bytes only, its experts come by :meth:`_top_up` once routed."""
        lay = self.lay[b]
        cs = self.copy_stream
        if cs is not None:
            if slot.done is not None:
                cs.wait_event(slot.done)
            self._on_copy_stream = True
            with torch.cuda.stream(cs):
                ev0 = None
                if self.meter:
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev0.record(cs)
                slot.packed[:lay.packed_bytes].copy_(self.records[b], non_blocking=True)
                nb = int(lay.packed_bytes)
                if b in self.ordinal and with_tm:
                    slot.tm.copy_(self.tm.host(self.ordinal[b]), non_blocking=True)
                    nb += int(slot.tm.numel())
                    self._m_tmfull[int(b)] = self._m_tmfull.get(int(b), 0) + 1
                ev = torch.cuda.Event(enable_timing=bool(self.meter))
                ev.record(cs)
            self._on_copy_stream = False
            self._open.add(int(b))
            slot.arrived = ev
            if ev0 is not None:
                self._m_fetch.append((int(b), nb, ev0, ev))
                self._m_fetched[int(b)] = self._m_fetched.get(int(b), 0) + 1
        else:
            slot.packed[:lay.packed_bytes].copy_(self.records[b])
            if b in self.ordinal and with_tm:
                slot.tm.copy_(self.tm.host(self.ordinal[b]))
            slot.arrived = None
        slot.holds = b
        slot.tm_have = None if (b not in self.ordinal or with_tm) else set()
        self.loads += 1

    def _top_up(self, b: int, slot: Slot, want: Optional[Sequence[int]], defer: bool = False) -> int:
        """Block ``b``'s experts ``want`` (None = all) present in ``slot``: the missing ones come -- runs of consecutive experts at their
        offsets of the TM record, on the copy stream after all it holds for the slot -- and the compute stream waits for them. -> bytes
        moved (0: all there)."""
        have = slot.tm_have
        if have is None or b not in self.ordinal:
            return 0
        n_exp, stride = int(self.tm.index.n_experts), int(self.tm.index.stride)
        need = set(range(n_exp)) if want is None else {int(e) for e in want}
        miss = sorted(e for e in need - have if 0 <= e < n_exp)
        if not miss:
            return 0
        runs: List[Tuple[int, int]] = []
        a0 = p = miss[0]
        for e in miss[1:]:
            if e != p + 1:
                runs.append((a0, p + 1))
                a0 = e
            p = e
        runs.append((a0, p + 1))
        host = self.tm.host(self.ordinal[b])
        nb = sum((e1 - e0) * stride for e0, e1 in runs)
        cs = self.copy_stream
        if cs is not None:
            self._on_copy_stream = True
            with torch.cuda.stream(cs):
                ev0 = None
                if self.meter:
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev0.record(cs)
                bc = self.batch_copy
                if not (bc is not None and len(runs) > 1 and bc([slot.tm.data_ptr() + e0 * stride for e0, _ in runs],
                                                                [host.data_ptr() + e0 * stride for e0, _ in runs],
                                                                [(e1 - e0) * stride for e0, e1 in runs], cs.cuda_stream)):
                    for e0, e1 in runs:
                        slot.tm[e0 * stride:e1 * stride].copy_(host[e0 * stride:e1 * stride], non_blocking=True)
                ev = torch.cuda.Event(enable_timing=bool(self.meter))
                ev.record(cs)
            self._on_copy_stream = False
            if self.meter:
                self._m_fetch.append((int(b), int(nb), ev0, ev))
            if defer:
                # (Basalt prompt.cpp:612-623): the compute stream waits at the block's expert products, not here --
                # the copies run while the mixer computes (the routing depended only on the block's input)
                self._expert_wait[id(self.blocks[b].moe)] = (int(b), ev)
            else:
                self._wait_event(ev)
        else:
            for e0, e1 in runs:
                slot.tm[e0 * stride:e1 * stride].copy_(host[e0 * stride:e1 * stride])
        if not have and len(miss) >= n_exp:
            self._m_tmfull[int(b)] = self._m_tmfull.get(int(b), 0) + 1
        slot.tm_have = None if len(have) + len(miss) >= n_exp else (have | set(miss))
        return int(nb)

    def _wait_event(self, ev, b: Optional[int] = None) -> None:
        """The compute stream waits for ``ev`` (metered: the wait's events; ``b`` = a wait inside block b's compute, taken off its compute)."""
        cur = torch.cuda.current_stream(self.dev)
        if self.meter:
            w0, w1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            w0.record(cur)
            cur.wait_event(ev)
            w1.record(cur)
            self._m_wait.append((w0, w1))
            if b is not None:
                self._m_wait_in.append((int(b), w0, w1))
        else:
            cur.wait_event(ev)

    def _wait_experts(self, moe) -> None:
        """Kernels.before_experts during a pass: the block's deferred expert copies waited for at its expert products (once a block)."""
        got = self._expert_wait.pop(id(moe), None)
        if got is not None:
            self._wait_event(got[1], got[0])

    def _route_ahead(self, b: int, xs: Sequence[torch.Tensor]) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Each job's routing of MoE block ``b`` from ITS input streams -- the same shortcut read and router as the block's own (block_forward
        in one piece), before the block runs. -> [(ids, weights)] in the jobs' order."""
        m = _ml5()
        blk = self.blocks[b]
        act = self.kernels.act
        out = []
        for x in xs:
            sc = m._read_rms(x, blk.moe.shortcut_read_logit, blk.moe.shortcut_norm, blk.eps, act, blk.moe, "_pdv100_shortcut")
            out.append(blk.moe.route(sc))
        return out

    def _ready(self, b: int, slot: Slot) -> None:
        """The compute stream waits for ``b``'s bytes, unpacks them, the module is bound to them; its experts' TmBlock set."""
        if slot.holds != b:
            raise RuntimeError(f"{MARK} slot holds block {slot.holds}, block {b} was to run from it (the stream's order broke)")
        self._open.discard(int(b))
        if getattr(slot, "arrived", None) is not None:
            cur = torch.cuda.current_stream(self.dev)
            if self.meter:
                w0, w1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                w0.record(cur)
                cur.wait_event(slot.arrived)
                w1.record(cur)
                self._m_wait.append((w0, w1))
            else:
                cur.wait_event(slot.arrived)
        bind(self.blocks[b], unpack(slot.packed, slot.fp16, self.lay[b]))
        if b in self.ordinal:
            base, blk = self._tm_block(b, slot.tm, slot.tm_block)
            slot.tm_block = base
            self.kernels.tm_blocks[id(self.blocks[b].moe)] = blk

    def _release(self, b: int, slot: Slot) -> None:
        """After block ``b`` ran: the slot may be written again once the card is past it; the module forgets the slot's tensors."""
        if self.copy_stream is not None:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.dev))
            slot.done = ev
        to_p_form(self.blocks[b], self.lay[b])
        if b in self.ordinal:
            self.kernels.tm_blocks.pop(id(self.blocks[b].moe), None)

    @property
    def slot_bytes(self) -> int:
        return int(sum(self._slot_geo))

    def take_meter(self) -> Dict[str, Any]:
        """A job's instruments (the card synchronised first; then cleared): H2D bytes / busy ms (the copies' own time on the copy stream)
        and fetches per block, the compute stream's waits for bytes (ms), the blocks' compute (ms, total and per block), the experts routed
        per MoE block (of E) and the bytes of the experts NOT routed in the fetched MoE blocks (fetches x unrouted x the expert's bytes)."""
        out: Dict[str, Any] = {"h2d_bytes": 0, "h2d_ms": 0.0, "wait_ms": 0.0, "compute_ms": 0.0, "start_ms": 0.0, "fetches": dict(self._m_fetched),
                               "block_ms": {}, "routed": {}, "unrouted_bytes": 0}
        try:
            if self.dev.type == "cuda":
                torch.cuda.synchronize(self.dev)
            for b, nb, e0, e1 in self._m_fetch:
                out["h2d_bytes"] += int(nb)
                out["h2d_ms"] += float(e0.elapsed_time(e1))
            for w0, w1 in self._m_wait:
                out["wait_ms"] += float(w0.elapsed_time(w1))
            for p0, c0 in self._m_start:
                out["start_ms"] += float(p0.elapsed_time(c0))
            for b, c0, c1 in self._m_comp:
                ms = float(c0.elapsed_time(c1))
                out["compute_ms"] += ms
                out["block_ms"][b] = out["block_ms"].get(b, 0.0) + ms
            for b, w0, w1 in self._m_wait_in:                       # a deferred wait sat inside its block's compute events
                ms = float(w0.elapsed_time(w1))
                out["compute_ms"] -= ms
                out["block_ms"][b] = out["block_ms"].get(b, 0.0) - ms
            by_moe = {id(self.blocks[b].moe): b for b in self.order if getattr(self.blocks[b], "moe", None) is not None}
            eb = 0
            if self.tm is not None:
                n_exp = 0
                for b in self.order:
                    moe = getattr(self.blocks[b], "moe", None)
                    if moe is not None:
                        n_exp = int(getattr(moe, "num_experts", 0) or 0)
                        break
                eb = int(self.tm.index.block_bytes) // n_exp if n_exp else 0
            for key, mask in (getattr(self.kernels, "routed", None) or {}).items():
                b = by_moe.get(key)
                if b is None:
                    continue
                e = int(mask.numel())
                r = int(mask.sum().item())
                out["routed"][b] = (r, e)
                out["unrouted_bytes"] += int(self._m_tmfull.get(b, 0)) * (e - r) * eb
        except Exception as exc:  # noqa: BLE001 -- an instrument never fails a job
            out["error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        finally:
            self._m_fetch, self._m_wait, self._m_comp, self._m_fetched, self._m_tmfull, self._m_wait_in = [], [], [], {}, {}, []
            self._m_start = []
            r = getattr(self.kernels, "routed", None)
            if r is not None:
                r.clear()
        return out

    def set_capacity(self, n: int) -> int:
        """The VRAM a job does not book for its activations holds streamed blocks
        RESIDENT -- the stage's slots are a block cache across chunks and jobs. ``n`` slots from now on (at least 2: the double buffer of
        the blocks that rotate); growing allocates slots, shrinking frees the least recently used ones (their blocks no longer resident).
        Between jobs only (no chunk in flight). -> the slots now."""
        if not self.slots and not self.slot_bytes:
            return 0
        n = max(2, int(n))
        while len(self.slots) < n:
            self.slots.append(Slot(*self._slot_geo, self.dev))
        if len(self.slots) > n:
            if self.copy_stream is not None:
                torch.cuda.synchronize(self.dev)
            keep = sorted(self.slots, key=lambda sl: (sl.holds is not None, sl.used), reverse=True)[:n]
            self.slots = [sl for sl in self.slots if any(sl is k for k in keep)]
        return len(self.slots)

    def _plan_slots(self, S: Sequence[int]) -> Tuple[Dict[int, Slot], List[int], List[int]]:
        """The chunk's blocks ``S`` (streamed, in order) on the slots: every block its own slot when they suffice (the residents keep
        theirs: no bytes move for them), else n - 2 of them stay resident (the residents first, then the earliest) and the others ROTATE
        through the two remaining slots. -> ({block: slot}, the blocks whose bytes must come (in order), the rotating blocks (in order))."""
        n = len(self.slots)
        by_block = {sl.holds: sl for sl in self.slots if sl.holds is not None}
        assign: Dict[int, Slot] = {}
        if n >= len(S):
            for b in S:
                if b in by_block:
                    assign[b] = by_block[b]
            used = {id(sl) for sl in assign.values()}
            free = sorted((sl for sl in self.slots if id(sl) not in used), key=lambda sl: (sl.holds is not None, sl.used))
            for b in S:
                if b not in assign:
                    assign[b] = free.pop(0)
            rot: List[int] = []
        else:
            r = min(2, n)                                   # the rotating slots (one slot: every block after the one before it)
            k = n - r
            keep = [b for b in S if b in by_block][:k]
            R = keep + [b for b in S if b not in keep][:k - len(keep)]
            rot = [b for b in S if b not in set(R)]
            for b in keep:
                assign[b] = by_block[b]
            used = {id(sl) for sl in assign.values()}
            free = sorted((sl for sl in self.slots if id(sl) not in used), key=lambda sl: (sl.holds is not None, sl.used))
            for b in R[len(keep):]:
                assign[b] = free.pop(0)
            ring = free[:r]
            for j, b in enumerate(rot):
                assign[b] = ring[j % r]
        r_n = min(2, n) if rot else 0
        fetch = [b for b in S if not (b in by_block and by_block[b] is assign[b] and (b not in rot or rot.index(b) < r_n))]
        return assign, fetch, rot

    def run_chunk(self, streams: torch.Tensor, gdp: Dict[int, Any], rows=None, first_pos: int = 0, cuts: Sequence[int] = (),
                  ids: Optional[Sequence[int]] = None) -> Tuple[torch.Tensor, Dict[int, List[Any]]]:
        """``streams`` [T, S, D] through this stage's blocks in order (``ids``: the job's blocks of them -- the split k is the job's) ->
        (streams after them, {GDP block id: its anchor snapshots}). ``gdp`` = {GDP block id: GdpState} carried across chunks (updated in
        place); ``rows`` = the request's RowsPool of the sparse-MQA blocks. The streamed blocks' bytes come in order on the copy stream:
        a block resident in its slot moves nothing, a rotating block's bytes only after its slot's previous block ran. The one-job form of
        :meth:`run_chunks`."""
        return self.run_chunks([PassItem(streams, gdp, rows, int(first_pos), tuple(cuts))], ids=ids)[0]

    def run_chunks(self, items: Sequence["PassItem"], ids: Optional[Sequence[int]] = None) -> List[Tuple[torch.Tensor, Dict[int, List[Any]]]]:
        """ONE PASS of several jobs' chunks (lever 0):
        every block's bytes come ONCE, then each job runs that block on ITS chunk with ITS sequence state (GDP
        states, RowsPool, positions) -- the same arithmetic as the job alone, block by block (the jobs' order inside a block does not
        touch another job's state). ``ids`` = the pass's blocks (one split k for the pass). -> [(streams after the blocks, snapshots)] in
        the items' order."""
        B = _B()
        want = None if ids is None else {int(x) for x in ids}
        order = [b for b in self.order if want is None or b in want]
        S = [b for b in order if b not in self.fixed]
        assign, fetch, rot = self._plan_slots(S) if S else ({}, [], [])
        rows_n = [int(it.streams.shape[0]) for it in items]
        piece = min(int(getattr(self.kernels, "mix_rows", None) or (1 << 30)), int(getattr(self.kernels, "ffn_rows", None) or (1 << 30)))
        routed = bool(self.tm is not None and self.routed_rows > 0 and rows_n and sum(rows_n) <= self.routed_rows and max(rows_n) <= piece
                      and any(b in self.ordinal for b in S))
        if getattr(self.kernels, "pace", None) is not None:
            self.kernels.pace.whole = routed                # the routing taken ahead is the whole chunk's: its pieces are not cut (rests only)
        rst = {"blocks": 0, "experts": 0, "of": 0, "bytes": 0, "full_bytes": 0, "whole": 0} if routed else None
        pst = {"blocks": 0, "true": 0, "pred": 0, "hit": 0} if (routed and self.predict_meter) else None
        prev_in: Optional[List[torch.Tensor]] = None
        rg = getattr(self.kernels, "route_given", None)
        if rg:
            rg.clear()                                      # never a routing left over from a pass that failed
        self._expert_wait.clear()
        if routed and self.defer_experts:
            self.kernels.before_experts = self._wait_experts
        rot_pos = {b: j for j, b in enumerate(rot)}
        r = min(2, len(self.slots))
        released: set = set()
        pi = 0

        def issue() -> None:
            nonlocal pi
            while pi < len(fetch):
                b = fetch[pi]
                j = rot_pos.get(b)
                if j is not None and j >= r and rot[j - r] not in released:
                    return                                  # its slot's previous block has not run yet
                self._fetch(b, assign[b], with_tm=not (routed and b in self.ordinal))
                pi += 1

        # everything small the blocks read from the host crosses NOW, before the first fetch is in the copy queue (way (a)):
        # each request's page, the refused experts of the pass's blocks. Then one tiny kernel: the compute stream's last command is no copy
        # when the fetches start (stage 2 stood 1.3 s before its first block in every pass but the first, both of its first fetches long;
        # the last thing it had done was the chunk's copy from the link -- the reading of the device test: "start" in the pass line)
        for it in items:
            pg = getattr(it.rows, "page_on", None)
            if pg is not None:
                pg(self.dev)
        for b in S:
            if b in self.ordinal and self.tm is not None:
                self._side_of(b)
        p0 = None
        if fetch and self.copy_stream is not None:
            self._head.add_(1)
            if self.meter:
                p0 = torch.cuda.Event(enable_timing=True)
                p0.record(torch.cuda.current_stream(self.dev))
        self._open.clear()
        self._on_copy_stream = False                        # never left over from a pass that failed inside a fetch
        issue()
        outs = [it.streams for it in items]
        snaps: List[Dict[int, List[Any]]] = [{} for _ in items]
        for b in order:
            slot = assign.get(b)
            self._running = int(b)
            given = None
            if slot is not None:
                issue()
                self._ready(b, slot)
                self._clock += 1
                slot.used = self._clock
                if b in self.ordinal:
                    if routed:
                        given = self._route_ahead(b, outs)
                        hit: set = set()
                        for g_ids, _g_w in given:
                            hit.update(int(e) for e in torch.unique(g_ids).tolist())
                        if pst is not None and prev_in is not None:
                            pred: set = set()
                            for p_ids, _p_w in self._route_ahead(b, prev_in):      # this block's router on the PREVIOUS block's input
                                pred.update(int(e) for e in torch.unique(p_ids).tolist())
                            pst["blocks"] += 1
                            pst["true"] += len(hit)
                            pst["pred"] += len(pred)
                            pst["hit"] += len(hit & pred)
                        n_exp = int(self.tm.index.n_experts)
                        whole = len(hit) >= self.routed_full * n_exp
                        rst["bytes"] += self._top_up(b, slot, None if whole else hit, defer=self.defer_experts)
                        rst["blocks"] += 1
                        rst["experts"] += len(hit)
                        rst["of"] += n_exp
                        rst["whole"] += int(whole)
                        rst["full_bytes"] += n_exp * int(self.tm.index.stride)
                    else:
                        self._top_up(b, slot, None)         # a block resident from a routed-only pass: its other experts now
            c0 = None
            if self.meter:
                c0 = torch.cuda.Event(enable_timing=True)
                c0.record(torch.cuda.current_stream(self.dev))
                if p0 is not None:
                    self._m_start.append((p0, c0))
                    p0 = None
            if pst is not None:
                prev_in = [x.clone() for x in outs]                                # this block's input: the next block's prediction
            for j, it in enumerate(items):
                if given is not None:
                    self.kernels.route_given[id(self.blocks[b].moe)] = given[j]
                outs[j], sn = B.block_forward(self.blocks[b], outs[j], it.gdp.get(b), self.kernels, it.cuts, it.rows, it.first_pos)
                if sn:
                    snaps[j][b] = sn
            if c0 is not None:
                c1 = torch.cuda.Event(enable_timing=True)
                c1.record(torch.cuda.current_stream(self.dev))
                self._m_comp.append((int(b), c0, c1))
            if slot is not None:
                self._release(b, slot)
                released.add(b)
                issue()
        self._running = None
        self._open.clear()
        self.last_routed = rst
        self.last_predict = pst
        self.kernels.before_experts = None
        for b_left, ev_left in list(self._expert_wait.values()):   # a block whose experts were never multiplied: waited for here
            self._wait_event(ev_left)
        self._expert_wait.clear()
        return list(zip(outs, snaps))


@dataclasses.dataclass
class PassItem:
    """One job's chunk in a pass (:meth:`PStage.run_chunks`)."""
    streams: torch.Tensor
    gdp: Dict[int, Any]
    rows: Any = None
    first_pos: int = 0
    cuts: Sequence[int] = ()


# ---------------------------------------------------------------------------------------------------------------------------------------
# a request through one stage (the process loop's body)
# ---------------------------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class StageJob:
    """One request's prompt on a stage: its chunks' boundaries (positions [bounds[i], bounds[i+1])), the anchor cuts by chunk (positions
    inside the chunk, 0-based), and where its sequence state lives across the chunks (GDP states of this stage's GDP blocks, the
    request's RowsPool of this stage's sparse-MQA blocks)."""
    rid: int
    bounds: List[int]
    gdp: Dict[int, Any]
    rows: Any
    cuts: Dict[int, Sequence[int]] = dataclasses.field(default_factory=dict)
    snaps: Dict[Tuple[int, int], List[Any]] = dataclasses.field(default_factory=dict)
    ids: Optional[List[int]] = None          # the job's blocks on this stage (None = all)


def new_job(stage: "PStage", rid: int, bounds: Sequence[int], rows, cuts: Optional[Dict[int, Sequence[int]]] = None,
            ids: Optional[Sequence[int]] = None) -> StageJob:
    """``ids`` = the job's blocks on this stage (the split k is the job's; None = all of the stage's)."""
    B = _B()
    M = _ml5()
    want = None if ids is None else {int(x) for x in ids}
    order = [b for b in stage.order if want is None or b in want]
    gdp = {b: B.new_gdp_state(stage.blocks[b].mixer, stage.dev) for b in order if stage.blocks[b].spec.mixer == M.MIXER_GDP}
    return StageJob(int(rid), [int(x) for x in bounds], gdp, rows, dict(cuts or {}), ids=None if want is None else order)


def run_stage_follow(stage: "PStage", job: StageJob, take: Callable[[int], Optional[Tuple[torch.Tensor, int, bool]]],
                     give: Callable[[int, torch.Tensor, bool], None]) -> int:
    """Stage 2 without a chunk plan of its own (stage 1 chooses each job's chunk): the chunks as they come --
    ``take(i)`` -> (streams, first position, last chunk) or None (stage 1 stopped: user F1); ``job.bounds`` grows with them (it starts at
    [first position of the job]). -> the chunks done."""
    i = 0
    job.bounds = [int(job.bounds[0]) if job.bounds else 0]
    while True:
        got = take(i)
        if got is None:
            return i
        x, first, last = got
        if int(first) != job.bounds[-1]:
            raise RuntimeError(f"{MARK} request {job.rid} chunk {i}: it starts at {first}, {job.bounds[-1]} was next")
        job.bounds.append(int(first) + int(x.shape[0]))
        out, sn = stage.run_chunk(x.to(stage.dev), job.gdp, job.rows, int(first), job.cuts.get(i, ()), ids=job.ids)
        for b, s in sn.items():
            job.snaps[(i, b)] = s
        give(i, out, bool(last))
        i += 1
        if last:
            return i


def run_stage(stage: "PStage", job: StageJob, take: Callable[[int], Optional[torch.Tensor]],
              give: Callable[[int, torch.Tensor, bool], None]) -> int:
    """Every chunk of ``job`` through ``stage``: ``take(i)`` -> chunk i's streams in (stage 1: the embedding; stage 2: the link) or None =
    no more chunks (a stop at the chunk boundary bounds[i]: user F1, rank 0 takes the rest), ``give(i, streams, last)`` -> them out (stage
    1: the link; stage 2: the hand-off). The anchor snapshots collect in ``job.snaps``. -> the chunks done (positions [0, bounds[done]))."""
    n = len(job.bounds) - 1
    for i in range(n):
        first = job.bounds[i]
        x = take(i)
        if x is None:
            return i
        if int(x.shape[0]) != job.bounds[i + 1] - first:
            raise RuntimeError(f"{MARK} request {job.rid} chunk {i}: {int(x.shape[0])} rows in, the bounds say {job.bounds[i + 1] - first}")
        out, sn = stage.run_chunk(x.to(stage.dev), job.gdp, job.rows, first, job.cuts.get(i, ()), ids=job.ids)
        for b, s in sn.items():
            job.snaps[(i, b)] = s
        give(i, out, i == n - 1)
    return n
