"""formhp-pf2b-runner-1108: FRAMED stage hand-off for a writer whose posted writes the receiver does not see in order -- V100 -> 3080 (Fix A,
22.10., barlink_bar1_frame.py): the 3080 orders remote writes NONE and cannot flush them,
relaxed ordering is NOT the cause (E1: 3 of 8 runs wrong with RO cleared) -- never setpci.

  sender  (V100):  payload framed in tiles of 32 x 16 B (31 data packets + a TRAILER {H, round}), written into the 3080's slot, then a
                   READ-BACK FENCE (a few bytes read back from the window on the same stream: a read never passes a posted write), then the
                   arrive word;
  receiver (3080): verifies every tile (H recomputed from the bytes it READ, the round in the trailer) and RE-READS a tile that does not
                   match until it does or the deadline fires -- no statement about the order the 512 bytes arrive in is needed.

The tile format and the hash are barlink_bar1_frame's, bit for bit (its host reference ``frame_slot`` / ``verify_slot`` pins this module in
the tests). ON THE CARDS both ends run as ONE kernel each, built from barlink's own device code (FRAME_CUDA_SRC, read from
barlink_bar1_frame.py at build time -- one copy of the source text): ``device_send`` = frSendTile per tile straight into the receiver's slot (both kernels compiled with NVRTC -- device code only, no host
headers -- and launched through the driver API on torch's current stream),
``device_receive`` = per tile one cached read + check, a rejected tile goes to barlink's frRecvTile (ld.mmio re-reads with back-off until it
matches or the cycle deadline), the payload is written to the destination; the counters (tiles / trailer_bad / reread / final_bad) and a
status word live in DEVICE memory -- no host read per hand-off (nothing hangs the stage on Python); the host reads them once per
pass (``DeviceFrameStats.check``). The torch path below is the CPU form (tests) and the reference of the kernels. This file imports nothing
but torch and the stdlib: the V100 peer (python -I, never imports flliper) loads it BY PATH, as it loads formhp_v100_peer.py.

Effect counters (FORMHP-PF2B-FRAME line): fences (sender), tiles, trailer_bad (tiles that failed the first check), reread (re-reads),
final_bad (tiles still wrong at the deadline -- Soll 0).
"""

from __future__ import annotations

import ast
import os
import time
from typing import Any, Dict, Optional

import torch

LANES, DATA, PACKET = 32, 31, 16
TILE, TILE_DATA = LANES * PACKET, DATA * PACKET
KIND_PF2B = 5            # salt kind of a PF2b stage hand-off (barlink uses 1..4)
_M64 = (1 << 64) - 1


def _s64(x: int) -> int:
    x &= _M64
    return x - (1 << 64) if x >= (1 << 63) else x


_C1, _C2 = _s64(0xBF58476D1CE4E5B9), _s64(0x94D049BB133111EB)
_GOLD, _TK, _LK = 0x9E3779B97F4A7C15, _s64(0xD6E8FEB86659FD93), 0xA24BAED4963EE407


def _shr(v: torch.Tensor, k: int) -> torch.Tensor:
    return (v >> k) & ((1 << (64 - k)) - 1)          # logical shift on int64


def _mix(v: torch.Tensor) -> torch.Tensor:
    v = v ^ _shr(v, 30)
    v = v * _C1
    v = v ^ _shr(v, 27)
    v = v * _C2
    return v ^ _shr(v, 31)


def frame_round(episode: int, seq: int) -> int:
    """The trailer round of a framed PF2b payload: ``(episode << 32) | (seq + 1)`` (u64) -- on EVERY link (hand, kv, state, aux, MoE req/part)
    of 5090, 3080 and V100 (review H2 of the V100 stage). Bound to the episode: a tile the previous episode left in a slot
    (Fix A assumes unordered arrival, so a slot may still hold it when the new episode's arrive word lands) carries the old episode's round
    and never verifies as the new one's -- with ``seq + 1`` alone it did whenever both episodes used the same seq (counters restart at 0)."""
    # the episode as the control record carries it (formhp_pf2b_order.job_word: episode & 0x3fffffff) -- host and peers derive the same value
    return ((int(episode) & 0x3FFFFFFF) << 32) | ((int(seq) + 1) & 0xFFFFFFFF)


def salt(step: int, sender: int, kind: int = KIND_PF2B) -> int:
    return ((int(kind) & 0xFF) << 16) | ((int(step) & 0xFF) << 8) | (int(sender) & 0xFF)


#: formhp-pf2b-end2-1109 L-1 (A12.11, A10 of the V100 seat): the AUX link's frame salt kind -- the hand-off salt and the aux salt of the same
#: (li, sender) must differ, or an aux tile could verify as a hand tile
KIND_AUX = 6


def aux_salt(li: int, sender: int) -> int:
    return salt(li, sender, kind=KIND_AUX)


def tiles_of(nbytes: int) -> int:
    n4 = -(-int(nbytes) // PACKET)
    return -(-n4 // DATA)


def framed_bytes(nbytes: int) -> int:
    return tiles_of(nbytes) * TILE


def _keys(round_: int, salt_: int, T: int, device) -> torch.Tensor:
    t = torch.arange(T, dtype=torch.int64, device=device)
    base = _s64((int(round_) * _GOLD) ^ (int(salt_) << 40))
    return _mix(t * _TK ^ base)


def _hashes(pk: torch.Tensor, valid: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """``pk`` int64 [T, 31, 2] (the two halves of every data packet), ``valid`` bool [T, 31] -> H int64 [T]."""
    lane = torch.arange(DATA, dtype=torch.int64, device=pk.device)
    lk = torch.tensor([_s64(l * _LK) for l in range(DATA)], dtype=torch.int64, device=pk.device)
    del lane
    k = keys[:, None]
    h = _mix(pk[..., 0] ^ k ^ lk[None, :])
    h = _mix(h ^ pk[..., 1])
    h = torch.where(valid, h, torch.zeros_like(h))
    x = h[:, 0]
    for l in range(1, DATA):
        x = x ^ h[:, l]
    return _mix(x ^ keys)


def _packets(payload: torch.Tensor, T: int):
    n = payload.numel()
    n4 = -(-n // PACKET)
    buf = torch.zeros(T * DATA * PACKET, dtype=torch.uint8, device=payload.device)
    buf[:n] = payload.reshape(-1)
    valid = (torch.arange(T * DATA, device=payload.device) < n4).reshape(T, DATA)
    return buf.view(torch.int64).reshape(T, DATA, 2), valid, n4


def frame(payload: torch.Tensor, round_: int, salt_: int, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The slot image (uint8 [tiles x 512]) the sender writes for ``payload`` (uint8)."""
    T = tiles_of(payload.numel())
    pk, valid, _n4 = _packets(payload, T)
    h = _hashes(pk, valid, _keys(round_, salt_, T, payload.device))
    img = torch.zeros(T, LANES, 2, dtype=torch.int64, device=payload.device) if out is None else out.view(torch.int64).reshape(T, LANES, 2)
    img[:, :DATA] = torch.where(valid[..., None], pk, torch.zeros_like(pk))
    img[:, DATA, 0] = h
    img[:, DATA, 1] = _s64(int(round_))
    return img.reshape(-1).view(torch.uint8)


def verify(slot: torch.Tensor, nbytes: int, round_: int, salt_: int) -> torch.Tensor:
    """bool [tiles]: True = the tile is REJECTED (hash or round of its trailer do not match the bytes read)."""
    T = tiles_of(nbytes)
    img = slot[: T * TILE].view(torch.int64).reshape(T, LANES, 2)
    n4 = -(-int(nbytes) // PACKET)
    valid = (torch.arange(T * DATA, device=slot.device) < n4).reshape(T, DATA)
    h = _hashes(img[:, :DATA], valid, _keys(round_, salt_, T, slot.device))
    return (img[:, DATA, 0] != h) | (img[:, DATA, 1] != _s64(int(round_)))


def unframe(slot: torch.Tensor, nbytes: int, out: torch.Tensor) -> torch.Tensor:
    """The payload bytes out of a verified slot image."""
    T = tiles_of(nbytes)
    img = slot[: T * TILE].view(torch.uint8).reshape(T, TILE)[:, :TILE_DATA].reshape(-1)
    out.view(torch.uint8).reshape(-1)[: int(nbytes)].copy_(img[: int(nbytes)])
    return out


class FrameStats:
    def __init__(self, link: str):
        self.link = link
        self.c: Dict[str, int] = {"handoffs": 0, "fences": 0, "tiles": 0, "trailer_bad": 0, "reread": 0, "final_bad": 0}

    def line(self) -> str:
        c = self.c
        return (f"FORMHP-PF2B-FRAME link={self.link} handoffs={c['handoffs']} fences={c['fences']} tiles={c['tiles']} "
                f"trailer_bad={c['trailer_bad']} reread={c['reread']} final_bad={c['final_bad']}")


def receive(window: torch.Tensor, nbytes: int, round_: int, salt_: int, out: torch.Tensor, *, stats: Optional[FrameStats] = None,
            deadline_s: float = 2.0, reread=None) -> int:
    """Verify the slot image in ``window`` (the 3080's own inbox, written remotely), re-read rejected tiles until they match or the deadline
    fires, then unframe into ``out``. ``reread(tiles)`` = how a re-read happens (default: re-load the same bytes after a device sync -- the
    remote writes become visible). Returns the tiles still wrong (Soll 0)."""
    bad = verify(window, nbytes, round_, salt_)
    T = int(bad.numel())
    nb = int(bad.sum().item())
    if stats is not None:
        stats.c["handoffs"] += 1
        stats.c["tiles"] += T
        stats.c["trailer_bad"] += nb
    t0 = time.monotonic()
    while nb and time.monotonic() - t0 < deadline_s:
        if reread is not None:
            reread(torch.nonzero(bad).reshape(-1))
        elif window.is_cuda:
            torch.cuda.synchronize(window.device)
        if stats is not None:
            stats.c["reread"] += 1
        bad = verify(window, nbytes, round_, salt_)
        nb = int(bad.sum().item())
    if stats is not None:
        stats.c["final_bad"] += nb
    unframe(window, nbytes, out)
    return nb


def send(dst_window: torch.Tensor, payload: torch.Tensor, round_: int, salt_: int, *, stats: Optional[FrameStats] = None,
         fence_word: Optional[torch.Tensor] = None) -> None:
    """Frame ``payload`` into ``dst_window`` (the receiver's slot as this process maps it) and fence: read a few bytes back on the same
    stream (a read never passes a posted write) -- the arrive word is written by the caller AFTER this."""
    frame(payload, round_, salt_, out=dst_window[: framed_bytes(payload.numel())])
    if fence_word is not None:
        fence_word.copy_(dst_window[:4].view(torch.int32).reshape(-1)[:1] if fence_word.dtype == torch.int32 else dst_window[:4])
    if stats is not None:
        stats.c["fences"] += 1


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the device kernels (barlink's frame code + two thin kernels)
# ---------------------------------------------------------------------------------------------------------------------------------------------

#: the primitives FRAME_CUDA_SRC builds on, TEXT-IDENTICAL to barlink_bar1_ext (pinned by test_formhp_pf2b_frame_1108)
PRELUDE = r"""
typedef unsigned long long u64;
__device__ __forceinline__ uint4 readV4(const void *p)
{
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void writeV4(void *p, uint4 v)
{
    asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
"""

KERNELS = r"""
// one warp per tile; the tile index is warp-uniform, so every early return is too
extern "C" __global__ void pf2b_frame_send_k(uint4 *slot, const uint4 *payload, long long n4, u64 round, unsigned int salt)
{
    const long long tile = (long long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const long long T = (n4 + FR_DATA - 1) / FR_DATA;
    if (tile >= T) return;
    const long long idx = tile * FR_DATA + lane;
    const bool valid = lane < FR_DATA && idx < n4;
    const uint4 v = valid ? payload[idx] : make_uint4(0u, 0u, 0u, 0u);
    frSendTile(slot, tile, lane, valid, v, frKey(round, salt, tile), round);
}

// counters: [0] tiles accepted, [1] trailer_bad (first read rejected), [2] reread (tiles that went to frRecvTile), [3] final_bad; status = 3
extern "C" __global__ void pf2b_frame_recv_k(const uint4 *slot, uint4 *out, long long n4, u64 round, unsigned int salt, u64 capCycles,
                                             unsigned long long *cnt, int *status)
{
    const long long tile = (long long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const long long T = (n4 + FR_DATA - 1) / FR_DATA;
    if (tile >= T) return;
    const long long idx = tile * FR_DATA + lane;
    const bool valid = lane < FR_DATA && idx < n4;
    const u64 key = frKey(round, salt, tile);
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (lane == FR_DATA || valid) v = readV4(slot + tile * FR_LANES + lane);
    u64 h = (lane < FR_DATA && valid) ? frLane(v, key, lane) : 0ull;
    h = frMix(frWarpXor(h) ^ key);
    const u64 th = ((u64)__shfl_sync(FR_FULL, v.y, FR_DATA) << 32) | (u64)__shfl_sync(FR_FULL, v.x, FR_DATA);
    const u64 tr = ((u64)__shfl_sync(FR_FULL, v.w, FR_DATA) << 32) | (u64)__shfl_sync(FR_FULL, v.z, FR_DATA);
    if (!((th == h) && (tr == round))) {
        if (lane == 0) { atomicAdd(&cnt[1], 1ull); atomicAdd(&cnt[2], 1ull); }
        // (167) a frame that has failed already (a tile ran out its deadline) or an episode that ended (the stage wrote the status word):
        // no re-read is begun, and the tiles that re-read stop at frRecvTile's abort word. Lane 0 reads, the warp leaves together.
        const int dead = __shfl_sync(FR_FULL, (lane == 0) ? *(const volatile int *)status : 0, 0);
        if (dead || !frRecvTile(slot, tile, lane, valid, key, round, &v, capCycles, (const unsigned int *)status)) {
            if (lane == 0) { atomicAdd(&cnt[3], 1ull); atomicExch(status, (int)FR_STATUS); }
            return;
        }
    }
    if (valid) out[idx] = v;
    if (lane == 0) atomicAdd(&cnt[0], 1ull);
}
"""


def barlink_frame_src(path: Optional[str] = None) -> str:
    """barlink's FRAME_CUDA_SRC, read from barlink_bar1_frame.py beside this tree (a literal: no import -- the V100 peer stays import-free)."""
    p = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "distributed", "device_communicators", "barlink_bar1_frame.py")
    tree = ast.parse(open(p).read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "FRAME_CUDA_SRC" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError(f"PF2B-FRAME: no FRAME_CUDA_SRC in {p}")


def cuda_source(path: Optional[str] = None) -> str:
    """PRELUDE (barlink's primitives) + barlink's frame device code + the two kernels -- DEVICE code only (NVRTC: no host headers, so the
    host glibc / CUDA math-header conflict of a host nvcc build -- host: cospi/sinpi exception specification -- cannot arise)."""
    return PRELUDE + barlink_frame_src(path) + KERNELS


# -- NVRTC + driver API through ctypes (the V100 peer's own way of reaching the driver; nothing to import) ------------------------------------

def _lib(names, globs=()):
    import ctypes
    import glob

    for n in names:
        try:
            return ctypes.CDLL(n)
        except OSError:
            continue
    for g in globs:
        for f in sorted(glob.glob(g), reverse=True):
            try:
                return ctypes.CDLL(f)
            except OSError:
                continue
    raise OSError(f"none of {names} / {globs}")


def _nvrtc():
    tdir = os.path.dirname(os.path.abspath(torch.__file__))
    sp = os.path.dirname(tdir)
    return _lib(("libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so"),
                (os.path.join(sp, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so*"),        # the V100 venv (12.8: sm_70)
                 os.path.join(sp, "nvidia", "cu13", "lib", "libnvrtc.so*"),              # the flliper image (13: sm_86 / sm_120)
                 os.path.join(tdir, "lib", "libnvrtc*.so*"), "/usr/local/cuda/lib64/libnvrtc.so*", "/usr/local/cuda-*/lib64/libnvrtc.so*"))


def compile_cubin(arch: str, src: Optional[str] = None) -> bytes:
    """NVRTC: the frame kernels for ``arch`` (e.g. "sm_70", "sm_86", "sm_120") -> CUBIN bytes. Needs no GPU. Raises with the compile log."""
    import ctypes

    nv = _nvrtc()
    prog = ctypes.c_void_p()
    code = (src or cuda_source()).encode()
    if nv.nvrtcCreateProgram(ctypes.byref(prog), code, b"pf2b_frame.cu", 0, None, None) != 0:
        raise RuntimeError("PF2B-FRAME: nvrtcCreateProgram failed")
    opts = [f"--gpu-architecture={arch}".encode(), b"--std=c++17", b"-default-device"]
    arr = (ctypes.c_char_p * len(opts))(*opts)
    rc = nv.nvrtcCompileProgram(prog, len(opts), arr)
    n = ctypes.c_size_t()
    nv.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    log = ctypes.create_string_buffer(n.value)
    nv.nvrtcGetProgramLog(prog, log)
    if rc != 0:
        nv.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(f"PF2B-FRAME: NVRTC {arch} failed: {log.value.decode(errors='replace')[:2000]}")
    nv.nvrtcGetCUBINSize(prog, ctypes.byref(n))
    buf = ctypes.create_string_buffer(n.value)
    nv.nvrtcGetCUBIN(prog, buf)
    nv.nvrtcDestroyProgram(ctypes.byref(prog))
    return buf.raw


_PRIMARY_CTX: dict = {}


def ensure_thread_context(ordinal: Optional[int] = None) -> str:
    """formhp-pf2b-v100stage-1125 (195): a raw driver call (``cuModuleLoadData``, ``cuLaunchKernel``) needs a context CURRENT in the CALLING
    thread; a thread torch has not run a runtime call on has none. Makes the device's PRIMARY context (the one torch uses) current when none
    is -- the rule of ``formhp_pf2b_epreg.PinDriver._ensure_ctx`` (z1b30-1115), here for the frame kernels. -> "" (had one), "set", or
    "unavailable: ..." (a libcuda without the entry points: the CPU tests). Never raises.

    Z1C94 (1bdbf49278), both V100, the weight landing's own thread of (162): "BULK landing FAILED rank=3 episode=1 after 253 ms:
    RuntimeError: PF2B-FRAME: cuModuleLoadData 201" (CUDA_ERROR_INVALID_CONTEXT) -- the frame module was loaded on a thread without a
    context; the host's 28 + 10 weight chunks were never taken and its episode ended by the placement's deadline (also Z1C92)."""
    import ctypes as C

    try:
        cu = _lib(("libcuda.so.1", "libcuda.so"))
        get = getattr(cu, "cuCtxGetCurrent", None)
        if get is None:
            return "unavailable: no cuCtxGetCurrent"
        cur = C.c_void_p()
        if get(C.byref(cur)) == 0 and cur.value:
            return ""
        if ordinal is None:
            import torch

            ordinal = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
        ctx = _PRIMARY_CTX.get(int(ordinal))
        if ctx is None:
            dev = C.c_int()
            rc = cu.cuDeviceGet(C.byref(dev), C.c_int(int(ordinal)))
            if rc != 0:
                return f"unavailable: cuDeviceGet({ordinal}) {rc}"
            h = C.c_void_p()
            rc = cu.cuDevicePrimaryCtxRetain(C.byref(h), dev)
            if rc != 0:
                return f"unavailable: cuDevicePrimaryCtxRetain({ordinal}) {rc}"
            ctx = _PRIMARY_CTX[int(ordinal)] = h
        rc = cu.cuCtxSetCurrent(ctx)
        return "set" if rc == 0 else f"unavailable: cuCtxSetCurrent {rc}"
    except Exception as exc:  # noqa: BLE001 -- the caller's driver call names what is wrong
        return f"unavailable: {type(exc).__name__}: {str(exc)[:80]}"


class _DriverKernels:
    """The two kernels as driver functions in the CURRENT context (torch's primary context of the current device), launched on torch's
    current stream."""

    def __init__(self, cubin: bytes):
        import ctypes

        self.ct = ctypes
        self.cu = _lib(("libcuda.so.1", "libcuda.so"))
        self.mod = ctypes.c_void_p()
        ctx = ensure_thread_context()            # (195) the loading thread may be one torch never ran a runtime call on
        rc = self.cu.cuModuleLoadData(ctypes.byref(self.mod), cubin)
        if rc != 0:
            raise RuntimeError(f"PF2B-FRAME: cuModuleLoadData {rc} (this thread's context: {ctx or 'was current'})")
        self.fn = {}
        for name in ("pf2b_frame_send_k", "pf2b_frame_recv_k"):
            f = ctypes.c_void_p()
            rc = self.cu.cuModuleGetFunction(ctypes.byref(f), self.mod, name.encode())
            if rc != 0:
                raise RuntimeError(f"PF2B-FRAME: cuModuleGetFunction {name} {rc}")
            self.fn[name] = f

    def _launch(self, name, n4, args, stream):
        ct = self.ct
        T = (int(n4) + DATA - 1) // DATA
        ptrs = (ct.c_void_p * len(args))(*[ct.cast(ct.pointer(a), ct.c_void_p) for a in args])
        rc = self.cu.cuLaunchKernel(self.fn[name], ct.c_uint((T + 3) // 4), ct.c_uint(1), ct.c_uint(1), ct.c_uint(128), ct.c_uint(1),
                                    ct.c_uint(1), ct.c_uint(0), ct.c_void_p(int(stream)), ptrs, None)
        if rc != 0:
            raise RuntimeError(f"PF2B-FRAME: cuLaunchKernel {name} {rc}")

    def frame_send(self, slot, payload, n4, round_, salt_):
        ct = self.ct
        if int(n4) <= 0:
            return
        args = [ct.c_uint64(slot.data_ptr()), ct.c_uint64(payload.data_ptr()), ct.c_longlong(int(n4)), ct.c_uint64(int(round_) & ((1 << 64) - 1)),
                ct.c_uint(int(salt_))]
        self._launch("pf2b_frame_send_k", n4, args, torch.cuda.current_stream(slot.device).cuda_stream)

    def frame_recv(self, slot, out, n4, round_, salt_, cap_cycles, cnt, status):
        ct = self.ct
        if int(n4) <= 0:
            return
        args = [ct.c_uint64(slot.data_ptr()), ct.c_uint64(out.data_ptr()), ct.c_longlong(int(n4)), ct.c_uint64(int(round_) & ((1 << 64) - 1)),
                ct.c_uint(int(salt_)), ct.c_uint64(int(cap_cycles)), ct.c_uint64(cnt.data_ptr()), ct.c_uint64(status.data_ptr())]
        self._launch("pf2b_frame_recv_k", n4, args, torch.cuda.current_stream(slot.device).cuda_stream)


_EXT: Dict[Any, Any] = {}


def device_ops(device: Any = None) -> Any:
    """The compiled kernels for the current device (NVRTC cubin of its compute capability, loaded once per device and process)."""
    d = torch.cuda.current_device() if device is None else torch.device(device).index
    if d not in _EXT:
        maj, mnr = torch.cuda.get_device_capability(d)
        _EXT[d] = _DriverKernels(compile_cubin(f"sm_{maj}{mnr}"))
    return _EXT[d]


class DeviceFrameStats(FrameStats):
    """Counters on the card (no host read per hand-off); ``check`` reads them once (pass / episode end) and returns the status."""

    def __init__(self, link: str, device: Any):
        super().__init__(link)
        self.cnt = torch.zeros(4, dtype=torch.int64, device=device)
        self.status = torch.zeros(1, dtype=torch.int32, device=device)
        self.n_handoffs = 0
        self.n_fences = 0

    def check(self) -> int:
        c = self.cnt.tolist()
        self.c.update(handoffs=self.n_handoffs, fences=self.n_fences, tiles=int(c[0]), trailer_bad=int(c[1]), reread=int(c[2]),
                      final_bad=int(c[3]))
        return int(self.status.item())


#: cycle deadline of a tile's re-reads (~2 s at ~1.5-2 GHz)
CAP_CYCLES = 3_000_000_000
#: the status a failed framed receive carries (barlink's FR_STATUS); FlagHandoffReceiver.release_frame (formhp_pf2b_link) writes it from the host
FR_STATUS_VALUE = 3


LOCAL_ENV = "FLLIPER_FORMHP_PF2B_FRAME_LOCAL"
_LOCAL = {"n": 0}


def local_frame_on() -> bool:
    """(207) a framed send builds its frame on the sender's card and copies it over in one piece (0 = tile by tile straight into the
    receiver's slot, as before). Read at every send: the switch file changes it in a running server.

    (213b) default OFF again, my own experiment, measured: no gain -- Z1D14, the same boot, 125k 43.6 / 42.8 s with it against 42.5 /
    43.1 s without; the chain was starved from its head ((213)), the send was never its pace. And the one wrong answer of the day's
    five-card runs fell under it (Z1D17, 'richtig=False antwort=0.01 s'; every counter clean, cause open; 17 of 18 answers
    right with it, 15 of 15 without). 1 = on."""
    return str(os.environ.get(LOCAL_ENV, "0") or "0").strip().lower() in ("1", "true", "yes", "on")


#: from here on a payload goes over by the copy engine; below, what surrounds the copy costs more than it does
ENGINE_BYTES = 64 << 10


def engine_copy(dst: torch.Tensor, src: torch.Tensor) -> None:
    """``dst`` = ``src``, uint8 of one length, on torch's current stream, by ``cuMemcpyAsync``: the driver looks at both addresses, so a ``dst`` in
    another card's memory (its BAR1 as this card maps it) is one long write of this card's copy engine. The rates this tree has measured from card to
    card are that call's (25 GB/s 5090 -> 3080, 12.5 a V100 out of a 3080). torch's ``copy_`` takes such a ``dst`` for memory of this card and names a
    device-to-device copy; from a 3080 into the 5090 that was as fast (2 ms for 40 MiB, 28.11.), from a V100 nobody has seen it alone."""
    n = int(src.numel())
    if n == 0:
        return
    if not dst.is_cuda:
        dst.copy_(src)
        return
    import ctypes

    rc = _lib(("libcuda.so.1", "libcuda.so")).cuMemcpyAsync(ctypes.c_uint64(dst.data_ptr()), ctypes.c_uint64(src.data_ptr()), ctypes.c_size_t(n),
                                                            ctypes.c_void_p(int(torch.cuda.current_stream(src.device).cuda_stream)))
    if rc != 0:
        raise RuntimeError(f"PF2B-FRAME: cuMemcpyAsync of {n} B into the receiver's memory: CUresult {rc}")


def device_send(dst_window: torch.Tensor, payload: torch.Tensor, round_: int, salt_: int, *, stats: Optional[Any] = None,
                fence_word: Optional[torch.Tensor] = None, local: Optional[bool] = None) -> None:
    """The framed payload into ``dst_window`` (the receiver's slot as this process maps it), then the read-back fence on the same stream.
    (207): framed locally + ONE copy; ``FLLIPER_FORMHP_PF2B_FRAME_LOCAL=0``: ONE kernel, frSendTile per tile straight into the slot.
    ``local`` = the caller's own word (False: the direct form whatever the switch says -- a sender whose card has no pool for the image; True: the
    local one, for a V100 that receives: 17 to 27 ms a 40-MiB block tile by tile, 28.11.)."""
    n = int(payload.numel())
    n4 = -(-n // PACKET)
    if payload.numel() % PACKET:
        payload = torch.cat([payload.reshape(-1), torch.zeros(n4 * PACKET - n, dtype=torch.uint8, device=payload.device)])
    fb = framed_bytes(n)
    if (local_frame_on() if local is None else bool(local)) and int(dst_window.numel()) >= fb:
        # formhp-pf2b-framelocal-1125 (207): the frame is built on THIS card (the same kernel, its stores land in local memory) and goes
        # into the receiver's slot as ONE copy -- the way every unframed link writes its slot. The kernel's direct form stores 16 bytes at
        # a time into the mapped window (``st.global.wt.v4``): 2.6 million stores for a 2048-row block of 40 MiB. Z1D06 (632029ea8d), the
        # V100 stages' event-timed block 0 (no credit wait there): "handoff_ms=152.964" / 167.510 / 86.999 for those 40 MiB. What makes
        # the link safe is the RECEIVER's side and it is unchanged: every tile is verified (hash + round) and re-read until it matches;
        # the read-back fence below stays. The image is a buffer of this stream's pool, reused in stream order (as the payload is).
        img = torch.empty(fb, dtype=torch.uint8, device=payload.device)
        device_ops(payload.device).frame_send(img, payload.contiguous(), n4, int(round_), int(salt_))
        engine_copy(dst_window[:fb], img)
        _LOCAL["n"] += 1
    else:
        device_ops(dst_window.device).frame_send(dst_window, payload.contiguous(), n4, int(round_), int(salt_))
    if fence_word is not None:
        fence_word.view(torch.uint8).reshape(-1)[:4].copy_(dst_window[fb - 4: fb])
    if stats is not None:
        if isinstance(stats, DeviceFrameStats):
            stats.n_fences += 1
        else:
            stats.c["fences"] += 1


def relay_send(block: torch.Tensor, payload: torch.Tensor, round_: int, salt_: int) -> int:
    """formhp-pf2b-v100relay-1128 (301): the framed payload into the edge's block of pinned HOST memory (formhp_pf2b_relay). The frame is built
    where the payload lies -- on the sender's card with the same kernel as the (207) local form (its stores land in local memory), on the host in
    the tests -- and leaves as ONE copy of the copy engine into the block. No fence: nothing of the payload is a posted write into a peer's window;
    the arrive word that follows is the caller's, as before. The receiver copies the block's frame into its own slot behind its arrival wait and
    verifies it with the unchanged receive kernel. -> the frame's bytes."""
    n = int(payload.numel())
    n4 = -(-n // PACKET)
    if n % PACKET:
        payload = torch.cat([payload.reshape(-1), torch.zeros(n4 * PACKET - n, dtype=torch.uint8, device=payload.device)])
    fb = framed_bytes(n)
    if int(block.numel()) < fb:
        raise ValueError(f"relay block slot of {int(block.numel())} B is smaller than the frame's {fb} B")
    img = torch.empty(fb, dtype=torch.uint8, device=payload.device)
    if payload.is_cuda:
        device_ops(payload.device).frame_send(img, payload.contiguous(), n4, int(round_), int(salt_))
    else:
        send(img, payload.contiguous(), int(round_), int(salt_))
    block[:fb].copy_(img, non_blocking=True)
    return fb


def device_receive(window: torch.Tensor, nbytes: int, round_: int, salt_: int, out: torch.Tensor, stats: DeviceFrameStats,
                   cap_cycles: int = CAP_CYCLES) -> None:
    """ONE kernel on the receiver's stream: verify every tile, re-read the rejected ones (frRecvTile), the payload into ``out`` (uint8, at
    least the padded size); counters + status on the card."""
    n4 = -(-int(nbytes) // PACKET)
    device_ops(window.device).frame_recv(window, out, n4, int(round_), int(salt_), int(cap_cycles), stats.cnt, stats.status)
    stats.n_handoffs += 1
