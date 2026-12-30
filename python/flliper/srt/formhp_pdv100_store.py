# SPDX-License-Identifier: Apache-2.0
"""formhp_pdv100_store -- pd-v100 A1 (21.12.2026): the V100 prefill group's host store of the routed experts in the TurboMind form.

The ONE host store of the
experts holds the bytes the V100's stage reads (1Cat's TurboMind form), generated ONCE into a form file on the NVMe, read and pinned at
the boot; a streamed block is one H2D copy into a slot and the stage runs on it (device 21.12.: TM bytes bit-identical after the
host round trip, the strided record layout read by the stage). TM against the checkpoint's raw bytes: 3 932 160 against 3 342 336 B an
expert (x 1.176), 1920 against 1632 MiB a block.

FILE (formhp_formstore's format, no second one): a JSON header (form :data:`FORM`, the geometry with the TM layout's probe, the record's
fields, the checkpoint fingerprint, ``bad``), a crc32 a record, the records MoE-ordinal-major (``ordinal * E + expert``), one record = ONE
expert [w13 codes | w13 scales | w2 codes | w2 scales] as 1Cat's ``nvfp4_sm70_prepare`` writes them (shapes / dtypes measured from the op,
``formhp_pdv100_moe.TmStage.probe``), stride = record (3 932 160 B, a multiple of 4096) -- a block = 512 records in a row = ONE copy.
An expert the TM form cannot hold (line v100's ``Mxfp4Spec.admit`` refuses it: a LIVE unit with a scale below the fp16 range; one in
Mistral Large 5) or whose prepared bytes fail line v100's permutation check is a zero record named in ``bad``: the worker computes it
beside the stages from the checkpoint's raw bytes, exactly in fp32 (``formhp_pdv100_moe.side_weights``).
The TM layout belongs to the 1Cat BUILD: ``geometry.layout`` = sha256 of the op's output for a fixed pattern; a worker whose op lays out
differently refuses the file by name (:func:`check_for_stage`) -- never a misread.

BUILT ONCE on a V100 (prepare is an sm_70 op), reading the checkpoint with line v100's spec (``Mxfp4Spec.load_experts``):

    nvv env ... <v100env>/bin/python -m flliper.srt.formhp_pdv100_store build <ckpt> [--device 0] [--out PATH] [--ordinals 0-27]

-> ``<ckpt>/.formcache/pdv100-tm-sm70-mxfp4g16-v1.bin`` (formhp_formstore.default_path; inside the model directory).

BOOT (:func:`load_rotating`): ONE shared host block (``formhp_formstore.PinnedBlock`` in /dev/shm, its creator) holding the rotating MoE
ordinals' records in the boot plan's order, filled from the file by parallel readers (O_DIRECT where the file system takes it), every record's
crc checked, booked on the host account (``pdv100_store``); the index beside it (``<shm>.json``). The P workers :func:`attach` it and pin
it in their own CUDA context (variant S: one copy, every card reads it over its own link); :func:`slot_block` = the TmBlock over a device slot
holding one block (pointer tables made once per slot).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

MARK = "PDV100-STORE"
FORM = "pdv100-tm-sm70-mxfp4g16"
POST = "pdv100_store"
#: bytes a reader job moves (a block = 1920 MiB: 30 jobs)
CHUNK = 64 << 20
READERS_DEFAULT = 4


def _fs():
    from flliper.srt.layers.moe import formhp_formstore as FS

    return FS


def _mo():
    from flliper.srt import formhp_pdv100_moe as MO

    return MO


def _forms():
    from flliper.srt.layers.moe import formhp_v100_forms as F

    return F


class StoreError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------------------------------------
# the record and the geometry
# ---------------------------------------------------------------------------------------------------------------------------------------
def record_fields(stage) -> Tuple[List[Dict[str, Any]], int, int]:
    """ONE expert's record from the stage's measured prepare shapes: [w13 | s13 | w2 | s2] -> (fields, record bytes, stride)."""
    p = stage.probe
    fields = {"w13": (p["13"]["wshape"], p["13"]["wdtype"]), "s13": (p["13"]["sshape"], p["13"]["sdtype"]),
              "w2": (p["2"]["wshape"], p["2"]["wdtype"]), "s2": (p["2"]["sshape"], p["2"]["sdtype"])}
    return _fs().record_layout(fields)


def layout_probe(stage) -> str:
    """sha256 of the prepare op's output for a fixed pattern per stage shape (codes 7 i mod 16, scales 2^(i mod 11 - 8)): THIS build's TM layout."""
    MO = _mo()
    h = hashlib.sha256()
    for k, n in ((stage.H, stage.I), (stage.I, stage.H)):
        codes = (torch.arange(k * n, dtype=torch.int64) * 7 % 16).to(torch.uint8).reshape(k, n)
        sc = torch.exp2((torch.arange((k // MO.TM_GROUP) * n) % 11 - 8).float()).to(torch.float16).reshape(k // MO.TM_GROUP, n)
        r = stage.ops.prepare(MO.TM_KIND, codes.to(stage.dev), sc.to(stage.dev), MO.TM_GROUP)
        for t in (r[0], r[1]):
            h.update(t.detach().contiguous().view(torch.uint8).reshape(-1).cpu().numpy().tobytes())
    return h.hexdigest()[:24]


def geometry(stage, n_experts: int) -> Dict[str, Any]:
    MO = _mo()
    return {"hidden": int(stage.H), "inter": int(stage.I), "n_experts": int(n_experts), "kind": MO.TM_KIND, "group": MO.TM_GROUP,
            "meta13": [int(x) for x in stage.meta["13"]], "meta2": [int(x) for x in stage.meta["2"]], "layout": layout_probe(stage)}


def check_for_stage(hdr: Dict[str, Any], stage) -> Optional[str]:
    """None = this worker's stage reads the file's records as they are; else why not (named): another TM layout (1Cat build), other shapes."""
    fields, rb, stride = record_fields(stage)
    return _fs().check_header(hdr, FORM, geometry(stage, int(hdr.get("n_experts", -1))), fields, None)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the build (once, on a V100)
# ---------------------------------------------------------------------------------------------------------------------------------------
def block_records(stage, recs: Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]], fields: List[Dict[str, Any]], stride: int, n_experts: int,
                  device) -> Tuple[torch.Tensor, List[int], List[int]]:
    """A block's experts (raw records ``{e: {"up_proj": (w, s), "down_proj": (w, s)}}``) -> (uint8 [E * stride] on ``device`` in the file's
    record layout, refused experts, check-failed experts) -- a refused / check-failed expert's record stays zero."""
    MO = _mo()
    buf = torch.zeros(int(n_experts) * int(stride), dtype=torch.uint8, device=device)
    flags = torch.zeros(int(n_experts), 4, dtype=torch.bool, device=device)
    refused: List[int] = []
    for e in range(int(n_experts)):
        t = MO.tm_expert(stage, recs[e])
        if t is None:
            refused.append(e)
            continue
        flags[e] = t["flags"][:4].to(device)
        for f in fields:
            a = e * int(stride) + int(f["offset"])
            buf[a:a + int(f["nbytes"])] = t[f["name"]].contiguous().view(torch.uint8).reshape(-1).to(device)
    failed = torch.nonzero(flags.any(1)).flatten().tolist()
    for e in failed:
        buf[e * int(stride):(e + 1) * int(stride)] = 0
    return buf, refused, failed


def _pwrite_all(fd: int, data: memoryview, off: int) -> None:
    while len(data):
        n = os.pwrite(fd, data, off)
        data, off = data[n:], off + n


def build(ckpt: str, stage=None, device: str = "cuda:0", out: Optional[str] = None, ordinals: Optional[Sequence[int]] = None,
          log: Callable[[str], None] = print) -> str:
    """Every expert of the given MoE ordinals (default all) through :func:`formhp_pdv100_moe.tm_expert` (line v100's spec + 1Cat's prepare + line
    v100's permutation check) into its record; a block's 512 records gathered on the card, ONE copy out, ONE write. -> the file's path."""
    MO, FS, F = _mo(), _fs(), _forms()
    TM = MO._tm()
    params = F.read_ml5_params(ckpt)
    if params is None:
        raise StoreError(f"{ckpt}: no Mistral Large 5 params.json")
    geo = F.ml5_geometry(params)
    H, I, E, n_ord = int(geo.hidden), int(geo.inter), int(geo.n_experts), int(geo.n_layers)
    dev = torch.device(device)
    if stage is None:
        stage = MO.TmStage(TM.TmOps(), H, I, dev, grouped=None, log=log)
    spec = TM.Mxfp4Spec(ckpt, H, I)
    fields, record_bytes, stride = record_fields(stage)
    todo = sorted({int(o) for o in (ordinals if ordinals is not None else range(n_ord))})
    if any(not 0 <= o < n_ord for o in todo):
        raise StoreError(f"MoE ordinals {todo} outside 0..{n_ord - 1}")
    path = out or FS.default_path(ckpt, FORM)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    hdr = FS.make_header(FORM, geometry(stage, E), fields, record_bytes, stride, n_ord, E, FS.checkpoint_fingerprint(ckpt))
    hdr["ordinals_built"] = []
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    crc = [0] * (n_ord * E)
    bad: List[List[Any]] = []
    t0 = time.time()
    try:
        os.ftruncate(fd, int(hdr["data_off"]) + n_ord * E * stride)
        FS.write_header(fd, hdr)
        for o in todo:
            t1 = time.time()
            recs = spec.load_experts(o, list(range(E)))
            buf, refused, failed = block_records(stage, recs, fields, stride, E, dev)
            del recs
            host = buf.cpu()
            mv = memoryview(host.numpy())
            for e in range(E):
                crc[o * E + e] = zlib.crc32(mv[e * stride:(e + 1) * stride])
            _pwrite_all(fd, mv, int(hdr["data_off"]) + o * E * stride)
            for e in refused:
                bad.append([o, e, "refused by Mxfp4Spec.admit / to_kernel (a scale the fp16 arithmetic cannot hold on a live unit)"])
            for e in failed:
                bad.append([o, e, "prepared bytes failed line v100's permutation check (Mxfp4Spec.checks)"])
            hdr["ordinals_built"].append(o)
            log(f"{MARK} build ordinal {o}: {E} records ({E * stride / (1 << 20):.0f} MiB) in {time.time() - t1:.1f} s, "
                f"refused {refused[:4]}{'...' if len(refused) > 4 else ''} check-failed {failed[:4]}")
            del buf, host
        os.pwrite(fd, b"".join(int(c).to_bytes(4, "little") for c in crc), int(hdr["crc_off"]))
        hdr["bad"] = bad
        hdr["complete"] = todo == list(range(n_ord))
        hdr["build_s"] = round(time.time() - t0, 1)
        FS.write_header(fd, hdr)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    log(f"{MARK} built {path}: ordinals {todo[0]}..{todo[-1]} ({len(todo)}), {len(bad)} bad record(s), complete={hdr['complete']}, "
        f"{hdr['build_s']} s, layout {hdr['geometry']['layout']}")
    return path


# ---------------------------------------------------------------------------------------------------------------------------------------
# the boot: the rotating ordinals into ONE shared pinned host block
# ---------------------------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class StoreIndex:
    """What a P worker needs to attach the shared block (written beside it as JSON)."""
    shm_path: str
    nbytes: int
    ordinals: List[int]
    stride: int
    n_experts: int
    fields: List[Dict[str, Any]]
    bad: List[List[Any]]
    geometry: Dict[str, Any]
    file: str
    fingerprint: str
    header: Dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def block_bytes(self) -> int:
        return int(self.n_experts) * int(self.stride)

    def offset(self, ordinal: int) -> int:
        return self.ordinals.index(int(ordinal)) * self.block_bytes

    def bad_of(self, ordinal: int) -> List[int]:
        return sorted({int(e) for o, e, *_ in self.bad if int(o) == int(ordinal)})

    def save(self, path: Optional[str] = None) -> str:
        """The index as JSON, atomically. l3 21.12.: two writers of the same index (both stages of a boot under xdist load) shared
        ONE tmp name -- the second's os.replace found it gone (FileNotFoundError tmstore.json.tmp); each writer has its own tmp now."""
        import threading

        p = path or (self.shm_path + ".json")
        tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
        # pd62 (21.12.): stage 1 writes the shared store's index into the group's mailbox -- which only stage 2 (or rank 0) had
        # created; a stage 1 that finished its load first met no directory (FileNotFoundError on the tmp, procboot under xdist)
        os.makedirs(os.path.dirname(os.path.abspath(p)) or ".", exist_ok=True)
        with open(tmp, "w") as f:
            json.dump(dataclasses.asdict(self), f)
        os.replace(tmp, p)
        return p

    @classmethod
    def load(cls, path: str) -> "StoreIndex":
        with open(path) as f:
            return cls(**json.load(f))


def _read_range(path: str, dst: memoryview, off: int, direct: bool) -> bool:
    """[off, off + len(dst)) of the file into ``dst``. -> whether O_DIRECT was taken (a file system without it: the plain read, named by the caller)."""
    flags = os.O_RDONLY | (getattr(os, "O_DIRECT", 0) if direct else 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        if not direct:
            raise
        return _read_range(path, dst, off, False)
    try:
        got = 0
        while got < len(dst):
            try:
                n = os.preadv(fd, [dst[got:]], off + got)
            except OSError:
                if direct and got == 0:
                    os.close(fd)
                    fd = -1
                    return _read_range(path, dst, off, False)
                raise
            if n <= 0:
                raise StoreError(f"{path}: short read at {off + got} (file ends)")
            got += n
        return direct
    finally:
        if fd >= 0:
            os.close(fd)


MEMFD = "memfd"


def _memfd_create(name: str) -> int:
    """os.memfd_create -- or glibc's memfd_create through ctypes: the P venv's Python (miniforge, built on an old sysroot) has no
    os.memfd_create (device 21.12.: "module 'os' has no attribute 'memfd_create'"), the host's glibc has the call."""
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, 0)
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    fn = getattr(libc, "memfd_create", None)
    if fn is not None:
        fn.argtypes, fn.restype = [ctypes.c_char_p, ctypes.c_uint], ctypes.c_int
        fd = fn(name.encode(), 0)
    else:                                                     # no glibc wrapper: the raw syscall (x86_64: 319)
        libc.syscall.restype = ctypes.c_long
        fd = int(libc.syscall(ctypes.c_long(319), ctypes.c_char_p(name.encode()), ctypes.c_uint(0)))
    if fd < 0:
        raise OSError(ctypes.get_errno(), f"memfd_create({name}) failed")
    return int(fd)


def memfd_block(nbytes: int, name: str = "pdv100-tmstore"):
    """A shared host block OUTSIDE /dev/shm's size limit (device 21.12.: the operation's /dev/shm is a 63 GiB tmpfs -- its rings
    4.2 GiB + the K / V host copy 12.4 GiB + the link + the middle's 45 GiB of experts would pass it): a memfd of ``nbytes``, mapped
    shared and pinned here; another process maps the same pages through /proc/<pid>/fd/<fd> (PinnedBlock.attach). -> (block, path); the
    fd stays open with the block."""
    fs = _fs()
    fd = _memfd_create(name)
    os.ftruncate(fd, int(nbytes))
    path = f"/proc/{os.getpid()}/fd/{fd}"
    pb = fs.PinnedBlock.attach(path, int(nbytes))
    pb._memfd = fd
    return pb, path


def load_rotating(path: str, ordinals: Sequence[int], shm_path: Optional[str], ckpt: Optional[str] = None, readers: int = READERS_DEFAULT,
                  verify: bool = True, log: Callable[[str], None] = print, index_path: Optional[str] = None):
    """The records of ``ordinals`` (the boot plan's streamed MoE blocks, in its order) into ONE shared host block -> (PinnedBlock, StoreIndex);
    ``shm_path`` None = this process's own pinned block (a stage that streams only its own ordinals needs no sharing, no /dev/shm).
    A missing / partial / foreign file, a crc mismatch: StoreError, named (the P group then does not start -- never a wrong expert)."""
    FS = _fs()
    hdr = FS.read_header(path)
    why = None
    if hdr.get("form") != FORM:
        why = f"form {hdr.get('form')!r} is not {FORM!r}"
    elif ckpt is not None and hdr.get("fingerprint") != FS.checkpoint_fingerprint(ckpt):
        why = f"checkpoint fingerprint {hdr.get('fingerprint')} is not {ckpt}'s"
    ords = [int(o) for o in ordinals]
    built = set(int(o) for o in hdr.get("ordinals_built", []))
    if why is None and not hdr.get("complete") and not set(ords) <= built:
        why = f"ordinals {sorted(set(ords) - built)} not built (complete=false)"
    if why is not None:
        raise StoreError(f"{MARK} {path}: {why}")
    E, stride = int(hdr["n_experts"]), int(hdr["stride"])
    blk_bytes = E * stride
    nbytes = len(ords) * blk_bytes
    t0 = time.time()
    if shm_path == MEMFD:                                       # shared, outside /dev/shm's limit: the index names /proc/<pid>/fd/<fd>
        pb, shm_path = memfd_block(nbytes)
    else:
        pb = FS.PinnedBlock(nbytes, shm_path or None)          # no path: this process's own pinned block (no /dev/shm, no attach)
    jobs = []
    for i, o in enumerate(ords):
        for c0 in range(0, blk_bytes, CHUNK):
            n = min(CHUNK, blk_bytes - c0)
            jobs.append((i * blk_bytes + c0, int(hdr["data_off"]) + o * blk_bytes + c0, n))
    with ThreadPoolExecutor(max(1, int(readers))) as ex:
        direct = list(ex.map(lambda j: _read_range(path, pb.view(j[0], j[2]), j[1], True), jobs))
    t_read = time.time() - t0
    bad_crc: List[Tuple[int, int]] = []
    if verify:
        with open(path, "rb") as f:
            f.seek(int(hdr["crc_off"]))
            raw = f.read(int(hdr["n_layers"]) * E * 4)
        want = [int.from_bytes(raw[4 * i:4 * i + 4], "little") for i in range(len(raw) // 4)]

        def check(i_o):
            i, o = i_o
            mv = pb.view(i * blk_bytes, blk_bytes)
            return [(o, e) for e in range(E) if zlib.crc32(mv[e * stride:(e + 1) * stride]) != want[o * E + e]]

        with ThreadPoolExecutor(max(1, int(readers))) as ex:
            for got in ex.map(check, list(enumerate(ords))):
                bad_crc.extend(got)
    if bad_crc:
        pb.release()
        raise StoreError(f"{MARK} {path}: {len(bad_crc)} record(s) fail their crc (first {bad_crc[:4]}) -- rebuild the file")
    idx = StoreIndex(shm_path or "", nbytes, ords, stride, E, list(hdr["fields"]), list(hdr.get("bad", [])), dict(hdr["geometry"]),
                     os.path.abspath(path), str(hdr.get("fingerprint")), {k: v for k, v in hdr.items() if k not in ("fields", "bad")})
    if shm_path:
        idx.save(index_path)
    try:
        from flliper.srt import formhp_host_konto as HK

        HK.konto().book(POST, nbytes, why=f"pd-v100 store: {len(ords)} MoE block(s) x {blk_bytes >> 20} MiB in {shm_path}")
    except Exception:  # noqa: BLE001 -- a ledger, never the store
        pass
    log(f"{MARK} loaded {len(ords)} block(s) = {nbytes / (1 << 30):.2f} GiB into {shm_path} in {time.time() - t0:.1f} s (read {t_read:.1f} s = "
        f"{nbytes / max(t_read, 1e-9) / 1e9:.2f} GB/s, O_DIRECT {'yes' if all(direct) else 'no' if not any(direct) else 'partly'}, "
        f"crc {'checked' if verify else 'NOT checked'}, pinned here {pb.pinned})")
    return pb, idx


def attach(idx: StoreIndex):
    """A P worker maps the shared block and pins it in ITS CUDA context (formhp_formstore.PinnedBlock.attach)."""
    return _fs().PinnedBlock.attach(idx.shm_path, idx.nbytes)


def block_view(pb, idx: StoreIndex, ordinal: int) -> torch.Tensor:
    """uint8 [E * stride]: one block's records in the shared host block (the source of ONE H2D copy into a slot)."""
    a = idx.offset(ordinal)
    return pb.t[a:a + idx.block_bytes]


# ---------------------------------------------------------------------------------------------------------------------------------------
# a device slot holding one block
# ---------------------------------------------------------------------------------------------------------------------------------------
def slot_views(slot: torch.Tensor, fields: List[Dict[str, Any]], stride: int, n_experts: int) -> Dict[str, torch.Tensor]:
    """The record fields of every expert as strided views [E, *shape] into ``slot`` (uint8 [E * stride], the store's layout)."""
    if slot.dtype != torch.uint8 or slot.dim() != 1 or int(slot.numel()) < int(n_experts) * int(stride):
        raise StoreError(f"slot: uint8 [>= {int(n_experts) * int(stride)}] needed, got {slot.dtype} {tuple(slot.shape)}")
    out = {}
    for f in fields:
        dt = getattr(torch, str(f["dtype"]))
        es = torch.empty((), dtype=dt).element_size()
        if int(stride) % es or int(f["offset"]) % es:
            raise StoreError(f"field {f['name']}: offset {f['offset']} / stride {stride} not aligned to its {f['dtype']}")
        v = slot.as_strided((int(n_experts), int(f["nbytes"])), (int(stride), 1), slot.storage_offset() + int(f["offset"]))
        out[str(f["name"])] = v.view(dt).reshape(int(n_experts), *[int(x) for x in f["shape"]])
    return out


def slot_block(stage, slot: torch.Tensor, idx: StoreIndex):
    """The TmBlock over a device slot (strided views + 1Cat's pointer tables: made ONCE a slot -- every block streamed into it lands at the same
    addresses). Per block the caller sets the side path: ``dataclasses.replace(blk, side=..., refused=...)`` (:func:`with_side`)."""
    MO = _mo()
    E = int(idx.n_experts)
    v = slot_views(slot, idx.fields, idx.stride, E)
    m13, m2 = stage.meta["13"], stage.meta["2"]
    p13 = tuple(stage.ops.build_ptrs(v["w13"], v["s13"], m13[0], m13[1], E))
    p2 = tuple(stage.ops.build_ptrs(v["w2"], v["s2"], m2[0], m2[1], E))
    return MO.TmBlock(v["w13"], v["s13"], v["w2"], v["s2"], p13, p2, torch.arange(E, dtype=torch.int32, device=slot.device), int(stage.H),
                      int(stage.I))


def with_side(blk, idx: StoreIndex, ordinal: int, raw_of: Callable[[int, List[int]], Dict[str, torch.Tensor]]):
    """``blk`` for MoE ``ordinal``: its bad records (the file's ``bad``) on the fp32 side path, their raw bytes from ``raw_of(ordinal, ids)``
    (the checkpoint: ``{"w1": [E', ...], ...}`` in the order of ids)."""
    MO = _mo()
    ids = idx.bad_of(ordinal)
    if not ids:
        return dataclasses.replace(blk, side={}, refused=None)
    raw = raw_of(int(ordinal), ids)
    side = MO.side_weights(raw, range(len(ids)), blk.w13.device)
    return dataclasses.replace(blk, side={e: side[j] for j, e in enumerate(ids)}, refused=MO.refused_mask(blk.n_exp, ids, blk.w13.device))


def checkpoint_raw(ckpt: str, hidden: int, inter: int) -> Callable[[int, List[int]], Dict[str, torch.Tensor]]:
    """``raw_of`` for :func:`with_side` from the checkpoint (line v100's ``Mxfp4Spec.load_experts``)."""
    spec = _mo()._tm().Mxfp4Spec(ckpt, int(hidden), int(inter))

    def raw_of(ordinal: int, ids: List[int]) -> Dict[str, torch.Tensor]:
        recs = spec.load_experts(int(ordinal), list(ids))
        return {"w1": torch.stack([recs[e]["up_proj"][0] for e in ids]), "s1": torch.stack([recs[e]["up_proj"][1] for e in ids]),
                "w2": torch.stack([recs[e]["down_proj"][0] for e in ids]), "s2": torch.stack([recs[e]["down_proj"][1] for e in ids])}

    return raw_of


# ---------------------------------------------------------------------------------------------------------------------------------------
def _ordinals(text: Optional[str]) -> Optional[List[int]]:
    if not text:
        return None
    out: List[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="formhp_pdv100_store")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="the TM form file of a checkpoint (on a V100)")
    b.add_argument("ckpt")
    b.add_argument("--device", default="cuda:0")
    b.add_argument("--out", default=None)
    b.add_argument("--ordinals", default=None, help="e.g. 0-27 or 3,7,12")
    a = sub.add_parser("load", help="the rotating ordinals into a shared host block (boot test)")
    a.add_argument("file")
    a.add_argument("--ordinals", required=True)
    a.add_argument("--shm", required=True)
    a.add_argument("--ckpt", default=None)
    a.add_argument("--readers", type=int, default=READERS_DEFAULT)
    a.add_argument("--keep", action="store_true", help="keep the shared block (default: unlink it after the load)")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        build(args.ckpt, device=args.device, out=args.out, ordinals=_ordinals(args.ordinals))
        return 0
    pb, idx = load_rotating(args.file, _ordinals(args.ordinals) or [], args.shm, ckpt=args.ckpt, readers=args.readers)
    if not args.keep:
        pb.release()
        try:
            os.unlink(args.shm + ".json")
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
