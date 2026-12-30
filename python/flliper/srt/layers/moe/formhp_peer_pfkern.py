# SPDX-License-Identifier: Apache-2.0
"""formhp-v100pfkern-1109: the binding of the peers' PREFILL PIECE kernels (``formhp_xchg_peer_wait_pf_kernel`` / ``..._put_pf_kernel`` of
formhp_csrc/formhp_xchg_kernels.cu). Stdlib + ctypes only. The V100 peer (formhp_v100_peer.py, lean hull v100_rank.py) and the 3080 peers (formhp_peer_pfgraph.py) import
this very module -- one binding for every card, nothing built twice (formhp-pf3080-1110: NEUTRAL name; the V100-named shim of it is deleted, einecode S2).

The kernels live in the SAME shared library as the decode peer's ``peer_wait`` / ``peer_put`` (the peer's ``build_kernels()``, sm_70, hash-cached);
this module only mirrors the by-value endpoint, checks it against the library's ABI table, and wraps the two launchers. Wire format, slot
arithmetic, ``pf_state`` words, phases, error codes: (design).

    pfk = load_pfkern_lib()                         # in the peer: the normal import of this module
    pf = pfk.attach(peer_kernels.lib)               # ABI check + argtypes
    ep = pf.endpoint(base_ep, g=g, pf_state_ptr=..., compact=True, hdr_rereads=3, consume_in_put=False)
    pf.wait_pf(ep, layer, h, ids, w, n_dev, B, pf.K["FORMHP_PF_PHASE_FULL"], stream)
    pf.put_pf(ep, layer, out32, n_dev, stream)
"""

from __future__ import annotations

import ctypes as C
import os
import re
from typing import Any, Dict, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
CSRC = os.path.join(HERE, "formhp_csrc")
KERNEL_SRC = os.path.join(CSRC, "formhp_xchg_kernels.cu")

HEADER_BYTES = 16  # formhp_exchange.HEADER_BYTES: [seq, chunk, n_chunks, word]

u32, u64, vp = C.c_uint32, C.c_uint64, C.c_void_p


class PfKernError(RuntimeError):
    pass


class BaseEndpointC(C.Structure):
    """FormhpPeerEndpoint (the decode endpoint); same layout as formhp_v100_peer.PeerEndpointC (a test pins both against the library's ABI)."""
    _fields_ = [("own_win", vp), ("host_win", vp), ("d_state", vp), ("abort_mirror", vp), ("trace", vp),
                ("deadline_ns", u64), ("layers_per_round", u64), ("max_uses_per_window", u64), ("req_flag_off", u64),
                ("req_slot_off", u64), ("host_consumed_flag_off", u64), ("host_part_flag_off", u64), ("host_part_slot_off", u64),
                ("counter_base", u32), ("hidden", u32), ("topk", u32), ("readback", u32), ("probe_mask", u32), ("seat", u32),
                ("part_bytes", u32), ("src_bf16", u32)]


class PfEndpointC(C.Structure):
    """FormhpPeerPfEndpoint: the decode endpoint (slot-0 offsets) + the prefill piece's strides, state pointer and switches."""
    _fields_ = [("base", BaseEndpointC),
                ("req_slot_stride", u64), ("host_part_slot_stride", u64), ("part_credit_flag_off", u64), ("pf_state", vp),
                ("buffer_depth", u32), ("sub_chunk_rows", u32), ("max_rows", u32), ("compact", u32), ("hdr_rereads", u32),
                ("consume_in_put", u32)]


def constants(path: str = KERNEL_SRC) -> Dict[str, int]:
    """Every ``#define FORMHP_PF_*`` / ``FORMHP_PFC_*`` number of the kernel source (the same regex as the peer's protocol_constants()) plus the
    two launch-contract enums; the library is built from this very file."""
    out: Dict[str, int] = {}
    with open(path) as f:
        src = f.read()
    for m in re.finditer(r"#define\s+(FORMHP_PFC?_\w+)\s+(0x[0-9A-Fa-f]+|\d+)u?(?:ll|ull)?\b", src):
        out.setdefault(m.group(1), int(m.group(2), 0))
    for m in re.finditer(r"\b(FORMHP_PFC_\w+)\s*=\s*(\d+)", src):
        out.setdefault(m.group(1), int(m.group(2)))
    for m in re.finditer(r"#define\s+(FORMHP_PEER_(?:WAIT|PUT)_THREADS)\s+(\d+)", src):
        out.setdefault(m.group(1), int(m.group(2)))
    return out


#: pf_state word the Python side writes (the enqueued chunk count C of the window) before every window; the wait compares chunk 0 of every layer with it
PF_NCHUNKS_NAME = "FORMHP_PF_NCHUNKS"


def error_names(K: Dict[str, int]) -> Dict[int, str]:
    return {v: k[len("FORMHP_PF_ERR_"):] for k, v in K.items() if k.startswith("FORMHP_PF_ERR_")}


def contract_names(K: Dict[str, int]) -> Dict[int, str]:
    return {v: k[len("FORMHP_PFC_"):] for k, v in K.items() if k.startswith("FORMHP_PFC_")}


def strides_from_geometry(g: Any) -> Dict[str, int]:
    """The slot strides and the credit flag of the EAGER layout (formhp_v100_peer.V100Peer._eager_round / ._endpoint), from a Geometry-like object
    (hidden_size, top_k, max_decode_rows, prefill_sub_chunk_rows, buffer_depth, partial_slot_bytes)."""
    stride = max(int(g.max_decode_rows), int(g.prefill_sub_chunk_rows))
    return {
        "req_slot_stride": HEADER_BYTES + stride * int(g.hidden_size) * 2 + stride * int(g.top_k) * 8,
        "host_part_slot_stride": HEADER_BYTES + max(stride * int(g.hidden_size) * int(g.partial_slot_bytes), int(g.max_decode_rows) * int(g.hidden_size) * 4),
        "part_credit_flag_off": 4 * int(g.buffer_depth),
        "max_rows": stride,
        "sub_chunk_rows": int(g.prefill_sub_chunk_rows),
        "buffer_depth": int(g.buffer_depth),
    }


class PfKernels:
    """The two launchers over an already loaded library (the peer's ``PeerKernels.lib``)."""

    def __init__(self, lib: C.CDLL, K: Dict[str, int] = None):
        self.lib = lib
        self.K = dict(K or constants())
        self.err_names = error_names(self.K)
        self.pfc_names = contract_names(self.K)
        fn = getattr(lib, "formhp_peer_pf_abi", None)
        if fn is None:
            raise PfKernError("the kernel library has no formhp_peer_pf_abi: built from a source without the prefill piece kernels")
        fn.argtypes = [C.POINTER(u64), C.c_int]
        buf = (u64 * 8)()
        if fn(buf, 8) != 8:
            raise PfKernError("formhp_peer_pf_abi refused")
        want = (C.sizeof(PfEndpointC), PfEndpointC.pf_state.offset, PfEndpointC.req_slot_stride.offset, PfEndpointC.consume_in_put.offset,
                PfEndpointC.compact.offset, self.K["FORMHP_PF_STATE_WORDS"], self.K["FORMHP_PEER_WAIT_THREADS"], self.K["FORMHP_PEER_PUT_THREADS"])
        if tuple(int(x) for x in buf) != want:
            raise PfKernError(f"prefill piece ABI drift: library {tuple(int(x) for x in buf)}, ctypes {want}")
        # the launchers exist in the CUDA build only (the host simulation library carries the ABI table and the kernel bodies, not the launchers)
        self.has_launchers = hasattr(lib, "formhp_xchg_launch_peer_wait_pf") and hasattr(lib, "formhp_xchg_launch_peer_put_pf")
        if self.has_launchers:
            lib.formhp_xchg_launch_peer_wait_pf.argtypes = [PfEndpointC, C.c_int32, vp, vp, vp, vp, C.c_int32, C.c_int32, vp]
            lib.formhp_xchg_launch_peer_put_pf.argtypes = [PfEndpointC, C.c_int32, vp, vp, vp]
            lib.formhp_xchg_launch_peer_wait_pf.restype = C.c_int
            lib.formhp_xchg_launch_peer_put_pf.restype = C.c_int
        # formhp-pfgridcopy-1122: the request copy as a grid kernel behind a HEAD wait (a library built from an older source has neither)
        self.has_copy = self.has_launchers and hasattr(lib, "formhp_xchg_launch_peer_copy_pf") and "FORMHP_PF_PHASE_HEAD" in self.K
        if self.has_copy:
            lib.formhp_xchg_launch_peer_copy_pf.argtypes = [PfEndpointC, C.c_int32, vp, vp, vp, vp, C.c_int32, vp]
            lib.formhp_xchg_launch_peer_copy_pf.restype = C.c_int
        self.state_words = self.K["FORMHP_PF_STATE_WORDS"]

    def endpoint(self, base: Any, *, pf_state_ptr: int, g: Any = None, compact: bool = False, hdr_rereads: int = 3, consume_in_put: bool = False,
                 req_slot_stride: int = None, host_part_slot_stride: int = None, part_credit_flag_off: int = None, buffer_depth: int = None,
                 sub_chunk_rows: int = None, max_rows: int = None) -> PfEndpointC:
        """``base`` = the decode endpoint of the seat (a PeerEndpointC or BaseEndpointC): copied, with part_bytes already the PREFILL partial bytes.
        ``g`` = a Geometry-like object (hidden_size, top_k, max_decode_rows, prefill_sub_chunk_rows, buffer_depth, partial_slot_bytes): the strides,
        the credit flag offset, buffer_depth, sub_chunk_rows and max_rows come from :func:`strides_from_geometry`; an explicit keyword wins over it."""
        if C.sizeof(base) != C.sizeof(BaseEndpointC):
            raise PfKernError(f"base endpoint is {C.sizeof(base)} B, the library's is {C.sizeof(BaseEndpointC)} B")
        d = strides_from_geometry(g) if g is not None else {}
        explicit = {"req_slot_stride": req_slot_stride, "host_part_slot_stride": host_part_slot_stride, "part_credit_flag_off": part_credit_flag_off,
                    "buffer_depth": buffer_depth, "sub_chunk_rows": sub_chunk_rows, "max_rows": max_rows}
        d.update({k: v for k, v in explicit.items() if v is not None})
        missing = [k for k in explicit if k not in d]
        if missing:
            raise PfKernError(f"endpoint: pass a geometry (g=) or {missing}")
        ep = PfEndpointC()
        C.memmove(C.addressof(ep.base), C.addressof(base), C.sizeof(BaseEndpointC))
        ep.req_slot_stride, ep.host_part_slot_stride, ep.part_credit_flag_off = int(d["req_slot_stride"]), int(d["host_part_slot_stride"]), int(d["part_credit_flag_off"])
        ep.pf_state = int(pf_state_ptr)
        ep.buffer_depth, ep.sub_chunk_rows, ep.max_rows = int(d["buffer_depth"]), int(d["sub_chunk_rows"]), int(d["max_rows"])
        ep.compact, ep.hdr_rereads, ep.consume_in_put = int(bool(compact)), int(hdr_rereads), int(bool(consume_in_put))
        return ep

    def _ok(self, rc: int, what: str) -> None:
        if rc:
            name = self.pfc_names.get(rc)
            raise PfKernError(f"{what}: launch returned {rc}" + (f" ({name})" if name else " (contract codes 1021.. / 1040.. of formhp_xchg_kernels.cu, else cudaError)"))

    def wait_pf(self, ep: PfEndpointC, layer: int, h, ids, w, n_dev, B: int, phase: int, stream) -> None:
        """h / ids / w / n_dev: tensors (``data_ptr()``), ``stream``: an object with ``cuda_stream``."""
        if not self.has_launchers:
            raise PfKernError("this library has no launchers (the host simulation build)")
        self._ok(self.lib.formhp_xchg_launch_peer_wait_pf(ep, layer, h.data_ptr(), ids.data_ptr(), w.data_ptr(), n_dev.data_ptr(), B, phase,
                                                          stream.cuda_stream), f"peer_wait_pf[{layer}, B={B}, phase={phase}]")

    def copy_pf(self, ep: PfEndpointC, layer: int, h, ids, w, n_dev, blocks: int, stream) -> None:
        """The grid copy of the request a HEAD wait (``PF_PHASES["head"]``) has seen: same buffers as the wait, ``blocks`` blocks."""
        if not getattr(self, "has_copy", False):
            raise PfKernError("this library has no formhp_xchg_launch_peer_copy_pf (the host simulation build, or a source before formhp-pfgridcopy-1122)")
        self._ok(self.lib.formhp_xchg_launch_peer_copy_pf(ep, layer, h.data_ptr(), ids.data_ptr(), w.data_ptr(), n_dev.data_ptr(), int(blocks),
                                                          stream.cuda_stream), f"peer_copy_pf[{layer}, blocks={blocks}]")

    def put_pf(self, ep: PfEndpointC, layer: int, out32, n_dev, stream) -> None:
        if not self.has_launchers:
            raise PfKernError("this library has no launchers (the host simulation build)")
        self._ok(self.lib.formhp_xchg_launch_peer_put_pf(ep, layer, out32.data_ptr(), n_dev.data_ptr(), stream.cuda_stream), f"peer_put_pf[{layer}]")


def attach(lib: C.CDLL) -> PfKernels:
    return PfKernels(lib)


# ---------------------------------------------------------------------------------------------------------------------------------------
# formhp-spinwait-1110: the wait phases + the FLUSH memop node, ONE code for every card (was a copy in formhp_v100_peer.py). FULL = spin + header
# check + copy in one kernel; SPIN / COPY = the same split with a cuStreamWaitValue32(FLUSH) node between (the receiver's visibility step for the
# payload). The choice is a CAPABILITY of the card's profile, not a card switch: where CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES is 1 the node is
# used, else FULL with the named visibility line. Env FLLIPER_PEER_PF_PHASE (alias FLLIPER_V100_PF_PHASE) = full | spin forces it.
# ---------------------------------------------------------------------------------------------------------------------------------------
PF_PHASES = {"full": 0, "spin": 1, "copy": 2, "head": 3}
PF_PHASE_ENV = "FLLIPER_PEER_PF_PHASE"
#: formhp-pfgridcopy-1122: blocks of the grid copy (variant ``grid``); 64 x 256 threads x 4 loads = 1 MiB a trip, a 2048-row request in ~10 trips
PF_COPY_BLOCKS_ENV = "FLLIPER_PEER_PF_COPY_BLOCKS"
PF_COPY_BLOCKS_DEFAULT = 64
PF_PHASE_ENV_ALIAS = "FLLIPER_V100_PF_PHASE"
CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES = 98
CU_STREAM_WAIT_VALUE_EQ, CU_STREAM_WAIT_VALUE_FLUSH = 1, 1 << 30


def _cu() -> C.CDLL:
    return C.CDLL("libcuda.so.1")


def copy_blocks(env: Optional[str] = None, K: Optional[Dict[str, int]] = None) -> int:
    """Blocks of the grid copy: :data:`PF_COPY_BLOCKS_ENV` (default 64), inside 1..FORMHP_PF_COPY_BLOCKS_MAX of the kernel source."""
    top = int((K or {}).get("FORMHP_PF_COPY_BLOCKS_MAX", 128))
    try:
        n = int(str(os.environ.get(PF_COPY_BLOCKS_ENV, "") if env is None else env).strip() or PF_COPY_BLOCKS_DEFAULT)
    except ValueError:
        n = PF_COPY_BLOCKS_DEFAULT
    return max(1, min(top, n))


def phase_choice(env: Optional[str] = None, can_flush: Optional[bool] = None, has_grid: bool = False) -> Tuple[str, str]:
    """(variant, reason) of this boot's piece wait. Forced by the env, else by the card's CAN_FLUSH_REMOTE_WRITES (never silently ``full``).
    formhp-pfgridcopy-1122: a card without the receiver flush takes ``grid`` when the library has the grid copy -- the visibility is ``full``'s (the writer's
    fence + read-back; the flag is acquired in the HEAD kernel, the copy kernel lies behind it on the stream), the 2048-row request is copied by many blocks
    instead of one (P2B123: 1.5 ms a piece on the x16 V100, a third of that card's pass)."""
    v = str(os.environ.get(PF_PHASE_ENV, os.environ.get(PF_PHASE_ENV_ALIAS, "")) if env is None else env).strip().lower()
    if v in ("full", "spin") or (v == "grid" and has_grid):
        return v, f"forced by {PF_PHASE_ENV}={v}"
    if can_flush:
        return "spin", "CAN_FLUSH_REMOTE_WRITES=1: the payload gets the receiver FLUSH memop node between SPIN and COPY"
    why = (f"no receiver flush (CAN_FLUSH_REMOTE_WRITES={'0' if can_flush is not None else 'unreadable'}), payload visibility relies on the "
           "writer's fence + read-back (G6 open)")
    if has_grid:
        return "grid", why + f"; the request copy is a grid of blocks behind a HEAD wait ({PF_PHASE_ENV}=full = the one-block copy)"
    return "full", why + (f"; {PF_PHASE_ENV}=grid asked, this library has no grid copy" if v == "grid" else "")


def can_flush_remote_writes(device_index: int) -> Optional[bool]:
    """CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES (98) of the card: True / False, None when the driver cannot be asked."""
    try:
        cu = _cu()
        dev, v = C.c_int(), C.c_int()
        if cu.cuDeviceGet(C.byref(dev), int(device_index)) != 0:
            return None
        if cu.cuDeviceGetAttribute(C.byref(v), CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES, dev) != 0:
            return None
        return bool(v.value)
    except Exception:  # noqa: BLE001 -- unreadable: the named full variant says so
        return None


def flush_memop(stream_handle: int, addr: int) -> None:
    """cuStreamWaitValue32(addr, 1, EQ | FLUSH) on the stream: its own graph node between the SPIN and the COPY phase."""
    fn = _cu().cuStreamWaitValue32
    fn.argtypes = [C.c_void_p, C.c_uint64, C.c_uint32, C.c_uint]
    fn.restype = C.c_int
    rc = fn(C.c_void_p(int(stream_handle)), C.c_uint64(int(addr)), 1, CU_STREAM_WAIT_VALUE_EQ | CU_STREAM_WAIT_VALUE_FLUSH)
    if rc:
        raise PfKernError(f"cuStreamWaitValue32(pf_state[PF_RDY], FLUSH) returned {rc}")


def wait_piece(pf: Any, ep: Any, layer: int, h, ids, w, n_dev, B: int, stream, variant: str = "full", K: Optional[Dict[str, int]] = None,
               blocks: Optional[int] = None) -> None:
    """The piece's wait for every card: ``full`` = one kernel; ``spin`` = SPIN, the FLUSH node on pf_state[PF_RDY], COPY; ``grid`` = HEAD (spin + header),
    then the grid copy kernel with ``blocks`` blocks (``pf`` = the attached kernels binding, or anything with ``wait_pf``/``copy_pf``/``K``)."""
    k = K if K is not None else getattr(pf, "K", {})
    if variant == "grid":
        pf.wait_pf(ep, layer, h, ids, w, n_dev, B, PF_PHASES["head"], stream)
        pf.copy_pf(ep, layer, h, ids, w, n_dev, int(blocks) if blocks else copy_blocks(K=k), stream)
    elif variant == "spin":
        pf.wait_pf(ep, layer, h, ids, w, n_dev, B, PF_PHASES["spin"], stream)
        flush_memop(stream.cuda_stream, int(ep.pf_state) + 8 * int(k["FORMHP_PF_RDY"]))
        pf.wait_pf(ep, layer, h, ids, w, n_dev, B, PF_PHASES["copy"], stream)
    else:
        pf.wait_pf(ep, layer, h, ids, w, n_dev, B, PF_PHASES["full"], stream)
