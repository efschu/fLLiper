# SPDX-License-Identifier: Apache-2.0
"""formhp_pdv100_kvshm -- pd-v100 B2 (21.12.2026): the sparse-MQA K/V HOST COPY in /dev/shm, shared by rank 0 and the V100 prefill group.

(variant S, via main).
Rank 0's host copy (formhp_kvstream, one K and one V buffer [rows, row bytes] a sparse-MQA layer, row = token
SLOT) is private memory in its two forms (cudaHostAlloc / the staged VMM HOST_NUMA copy); the V100s run under another driver -- only a file
both sides map and pin each in its own CUDA context crosses that line. This is the third allocation path of formhp_kvstream._host_copy_alloc:

  ``FLLIPER_PDV100_KVSHM=<prefix>`` (e.g. /dev/shm/pdv100-kvhost; empty = off): every host-copy buffer rank 0 allocates is a file
  ``<prefix>-<pid>-<j>.kv`` (j = the call's number: the pool allocates layer by layer, K then V), mapped shared, booked on the host account
  (post kv_host, before the pinning: formhp_hostkv._bk as the whole pinned form does), registered PORTABLE | MAPPED (the stream's kernels read
  it through its device pointer); the list in ``<prefix>-<pid>.json``. A V100 process :func:`attach_all`-es the list and registers the same
  pages under ITS driver; :func:`layers_from` names them by attention layer.

Whole pinning (as the plain pinned form): the staged copy's page-by-page growth has no shared form yet -- the pages of the whole copy are
pinned at the boot (2 M tokens x 8 layers x 2 x 272 B = 8.5 GiB). Files of a rank 0 that is gone are removed at the next boot's first call.
"""
from __future__ import annotations

import ctypes
import errno
import fcntl
import glob
import json
import logging
import mmap
import os
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "PDV100-KVSHM"
ENV = "FLLIPER_PDV100_KVSHM"
_FORBIDDEN = "/dev/shm/flliper-formhp"
# (plan 2): rank 0 names its host copy in the P group's mailbox -- the V100 stages attach (map + register every region)
# ahead of their first job instead of in its _open
GROUP_ENV = "FLLIPER_PDV100_GROUP"
GROUP_MARKER = "kvshm.json"
_CUDA_HOST_REGISTER_PORTABLE = 1
_CUDA_HOST_REGISTER_MAPPED = 2


class KvShmError(RuntimeError):
    pass


def prefix(env=None) -> str:
    e = os.environ if env is None else env
    p = str(e.get(ENV, "") or "").strip()
    if p.startswith(_FORBIDDEN):
        raise KvShmError(f"{MARK}: {ENV}={p!r} -- never under {_FORBIDDEN}* (the operation's own shared blocks)")
    return p


def on(env=None) -> bool:
    return bool(prefix(env))


class Region:
    """One shared buffer: the file, its mapping (MAP_SHARED), a uint8 tensor over it, the host pointer, the device pointer of THIS process's
    registration (None without CUDA: the CPU tests)."""

    def __init__(self, path: str, nbytes: int, create: bool):
        import torch

        self.path, self.nbytes = path, int(nbytes)
        flags = os.O_RDWR | (os.O_CREAT | os.O_EXCL if create else 0)
        fd = os.open(path, flags, 0o600)
        try:
            if create:
                os.ftruncate(fd, self.nbytes)
            elif os.fstat(fd).st_size < self.nbytes:
                raise KvShmError(f"{MARK}: {path} has {os.fstat(fd).st_size} B, the list names {self.nbytes}")
            self.mm = mmap.mmap(fd, self.nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            # (pd54): the file is HELD while this process lives -- a shared lock on the open file (rank 0 and every V100
            # stage that maps it); the kernel drops it with the process, across pid namespaces (another container's rank 0 sees it)
            fcntl.flock(fd, fcntl.LOCK_SH)
        except BaseException:
            os.close(fd)
            raise
        self.fd = fd
        self.ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        self.t = torch.frombuffer(self.mm, dtype=torch.uint8)
        self.dev_ptr: Optional[int] = None

    def register(self) -> Optional[int]:
        """cudaHostRegister(PORTABLE | MAPPED) in this process + cudaHostGetDevicePointer. None without CUDA; a refusal raises (named)."""
        import torch

        if not torch.cuda.is_available():
            return None
        rt = torch.cuda.cudart()
        rc = rt.cudaHostRegister(self.ptr, self.nbytes, _CUDA_HOST_REGISTER_PORTABLE | _CUDA_HOST_REGISTER_MAPPED)
        rc = int(getattr(rc, "value", rc) if not isinstance(rc, tuple) else rc[0])
        if rc != 0:
            raise KvShmError(f"{MARK}: cudaHostRegister({self.nbytes >> 20} MiB of {os.path.basename(self.path)}) refused: cudaError {rc}")
        dev = ctypes.c_void_p(0)
        lib = _cudart_lib()
        rc2 = lib.cudaHostGetDevicePointer(ctypes.byref(dev), ctypes.c_void_p(self.ptr), 0) if lib is not None else -1
        self.dev_ptr = int(dev.value) if rc2 == 0 and dev.value else int(self.ptr)    # UVA: the host pointer IS the device pointer
        return self.dev_ptr


def _cudart_lib():
    """The CUDA runtime this process's torch uses (for cudaHostGetDevicePointer, which torch.cuda.cudart() does not expose)."""
    try:
        import torch

        for name in ("libcudart.so.12", "libcudart.so.13", "libcudart.so"):
            try:
                lib = ctypes.CDLL(name, mode=os.RTLD_NOLOAD | os.RTLD_GLOBAL)
            except OSError:
                continue
            lib.cudaHostGetDevicePointer.restype = ctypes.c_int
            lib.cudaHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
            return lib
        del torch
    except Exception:  # noqa: BLE001
        pass
    return None


_REGIONS: List[Region] = []
_SWEPT = False


def _index_path(pfx: str, pid: Optional[int] = None) -> str:
    return f"{pfx}-{os.getpid() if pid is None else int(pid)}.json"


def held(path: str) -> bool:
    """True = a live process holds the file (its shared lock, :class:`Region`) -- seen across pid namespaces; a file that cannot be
    opened counts as held (never removed blind)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except OSError as exc:
        return exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES)
    finally:
        os.close(fd)


def sweep_stale(pfx: str, first: bool = False) -> List[str]:
    """Files of a rank 0 whose process is gone (``<prefix>-<pid>-*``): removed -- only those nobody holds (:func:`held`). ``first`` = this
    process has no buffer yet (its first alloc): files named with ITS pid are another container's (pd54: rank 0 is
    pid 61 in every container, the operation's files stayed and the candidate's O_EXCL create failed). -> removed paths."""
    gone = []
    for p in glob.glob(f"{pfx}-*"):
        stem = os.path.basename(p)[len(os.path.basename(pfx)) + 1:]
        pid = stem.split("-", 1)[0].split(".", 1)[0]
        if not pid.isdigit():
            continue
        if int(pid) == os.getpid():
            if not first:
                continue                                  # this process's own buffers
        elif os.path.exists(f"/proc/{pid}"):
            continue
        if held(p):
            logger.warning("%s %s is held by a live process -- left (a stage of an earlier generation?)", MARK, os.path.basename(p))
            continue
        try:
            os.unlink(p)
            gone.append(p)
        except OSError:
            pass
    return gone


def alloc(shape: Sequence[int]):
    """Rank 0 (formhp_kvstream._host_copy_alloc's third path): ONE host-copy buffer as a shared file -> (uint8 tensor [rows, row bytes],
    device pointer) in alloc_pinned's format. Booked as kv_host BEFORE the pinning; a refused pinning books the bytes back and raises."""
    global _SWEPT
    pfx = prefix()
    if not pfx:
        raise KvShmError(f"{MARK}: {ENV} is not set")
    if not _SWEPT:
        _SWEPT = True
        gone = sweep_stale(pfx, first=not _REGIONS)
        if gone:
            logger.info("%s removed %d file(s) of a gone rank 0: %s", MARK, len(gone), [os.path.basename(g) for g in gone[:4]])
    shape = tuple(int(d) for d in shape)
    nbytes = 1
    for d in shape:
        nbytes *= d
    j = len(_REGIONS)
    path = f"{pfx}-{os.getpid()}-{j}.kv"
    k = 0
    while os.path.exists(path):                           # held by a live process (the sweep left it): a name of its own, never a stop
        k += 1
        path = f"{pfx}-{os.getpid()}-{j}.{k}.kv"
    if k:
        logger.warning("%s buffer %d: the plain name is held by a live process -- this boot's buffer is %s", MARK, j, os.path.basename(path))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    reg = Region(path, nbytes, create=True)
    booked = False
    try:
        import torch

        if torch.cuda.is_available():
            from flliper.srt import formhp_hostkv as _hkv

            _hkv._bk("kv_host", nbytes, f"K/V host copy in shared memory ({os.path.basename(path)}, {MARK})")
            booked = True
        reg.register()
    except BaseException:
        if booked:
            from flliper.srt import formhp_hostkv as _hkv

            _hkv._bk("kv_host", -nbytes, f"refused: K/V host copy in shared memory ({os.path.basename(path)})", notify=False)
        try:
            os.unlink(path)
        except OSError:
            pass
        raise
    reg.shape = shape
    _REGIONS.append(reg)
    _write_index(pfx)
    if j == 0:
        logger.info("%s ON: the K/V host copy in %s-%d-* (shared with the V100 prefill group; pinned whole, booked as kv_host)", MARK, pfx, os.getpid())
    return reg.t.view(-1)[:nbytes].reshape(shape), int(reg.dev_ptr if reg.dev_ptr is not None else reg.ptr)


def _write_index(pfx: str) -> None:
    body = {"magic": MARK, "pid": os.getpid(), "regions": [{"path": r.path, "shape": list(r.shape), "nbytes": r.nbytes} for r in _REGIONS]}
    p = _index_path(pfx)
    with open(p + ".tmp", "w") as f:
        json.dump(body, f)
    os.replace(p + ".tmp", p)
    _write_group_marker(p, len(_REGIONS))


def _write_group_marker(index_path: str, n_regions: int, env=None) -> Optional[str]:
    """``<FLLIPER_PDV100_GROUP>/kvshm.json`` = {index, regions, pid, t} after every buffer (the list grows buffer by buffer; a V100 stage
    attaches once ``regions`` is complete). No group: nothing. A failed write costs only the early attach (the first job attaches as
    before). -> the marker's path or None."""
    e = os.environ if env is None else env
    g = str(e.get(GROUP_ENV, "") or "").strip()
    if not g:
        return None
    mk = os.path.join(g, GROUP_MARKER)
    try:
        import time as _t

        os.makedirs(g, exist_ok=True)
        with open(mk + ".tmp", "w") as f:
            json.dump({"index": index_path, "regions": int(n_regions), "pid": os.getpid(), "t": round(_t.time(), 3)}, f)
        os.replace(mk + ".tmp", mk)
        return mk
    except OSError as exc:
        logger.warning("%s: the group marker %s not written (%s) -- the V100 stages attach at their first job", MARK, mk, exc)
        return None


def attach_all(index_path: str, register: bool = True) -> List[Region]:
    """A V100 process: every buffer of rank 0's list, mapped shared and registered under THIS process's driver (``register``)."""
    with open(index_path) as f:
        body = json.load(f)
    if body.get("magic") != MARK:
        raise KvShmError(f"{MARK}: {index_path} is not a K/V host copy list")
    out = []
    for e in body["regions"]:
        r = Region(e["path"], int(e["nbytes"]), create=False)
        r.shape = tuple(int(x) for x in e["shape"])
        if register:
            r.register()
        out.append(r)
    return out


def layers_from(regions: Sequence[Region], attention_layer_ids: Sequence[int], kv_heads_x_dim: Optional[int] = None
                ) -> Dict[int, Tuple[object, object]]:
    """{model layer id: (K, V)} -- region 2i = the i-th attention layer's K, 2i + 1 its V (the pool's allocation order: layer by layer, K
    then V); each as [rows, 1, row bytes] (RowsPool's form)."""
    ids = [int(x) for x in attention_layer_ids]
    if len(regions) != 2 * len(ids):
        raise KvShmError(f"{MARK}: {len(regions)} buffers for {len(ids)} attention layers (two each)")
    out = {}
    for i, L in enumerate(ids):
        k, v = regions[2 * i], regions[2 * i + 1]
        rows, rb = k.shape
        out[L] = (k.t.view(-1)[:rows * rb].view(rows, 1, rb), v.t.view(-1)[:rows * rb].view(rows, 1, rb))
    return out


def dev_ptrs_from(regions: Sequence[Region], attention_layer_ids: Sequence[int]) -> Dict[int, Tuple[int, int]]:
    """{model layer id: (K, V) device pointers of THIS process's registration} (RowsPool's ``kv_dev``)."""
    ids = [int(x) for x in attention_layer_ids]
    out = {}
    for i, L in enumerate(ids):
        k, v = regions[2 * i], regions[2 * i + 1]
        if k.dev_ptr is not None and v.dev_ptr is not None:
            out[L] = (int(k.dev_ptr), int(v.dev_ptr))
    return out
