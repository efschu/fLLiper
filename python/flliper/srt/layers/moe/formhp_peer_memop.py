# SPDX-License-Identifier: Apache-2.0
"""formhp-spinwait-1110 (E2'): the peers' in-round wait as a stream MEMOP on the parity bit of the request flag -- ONE module for every card.

stdlib + ctypes + torch, no flliper import of its own: the V100 peers (formhp_v100_peer.py, lean hull v100_rank.py) and the 3080 peers (formhp_peer_graph.py) import this
very module (einecode S2: one tree, one module object). The C side is formhp_xchg_kernels.cu (``formhp_peerwait_memop_bit``,
``formhp_xchg_peerwait_memop_enable``, the node in front of the plain / classify-folded / pre-armed wait launchers); this file is the switch
(named line per card) and the host-side release a node needs when no request will come.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import threading
from typing import Any, Callable, Dict, Optional, Tuple

import torch

logger = logging.getLogger("flliper.formhp.peerwait")

# ---------------------------------------------------------------------------------------------------------------------------------------
# formhp-spinwait-1110 (E2'): the peer's in-round wait is a stream memop on one
# PARITY BIT of the request flag (C: formhp_peerwait_memop_bit / peerwait_memop_node in formhp_xchg_kernels.cu); the wait kernel behind it keeps its
# loop as the net. A memop has no deadline and does not see the abort mirror, so whatever ends a round WITHOUT a request (a dry replay, every
# mirror word: host gone, request deadline, guard, soft stop / idle / ctrl) must let the node go from the host: PeerWaitRelease flips that bit
# of the request flag word in the peer's OWN window until the round has ended, then puts the word back. The flip is a SUBTRACTION of M (flag U,
# then U - M: bit j flips, and both values are OLDER than the next use U + M, so no wait kernel's loop -- the arm wait that a soft release meets
# included -- ever takes the flipped word for an arrived request; an XOR would produce U + M itself). Event driven: the thread sleeps on a
# threading.Event; it runs only between begin() and end() (abort / dry), never in normal rounds.
PEERWAIT_TAG = "FORMHP-PEERWAIT"


def peerwait_memop_switch() -> bool:
    """``FLLIPER_FORMHP_PEERWAIT_MEMOP`` (default on; 0 = the spin loop of before)."""
    return str(os.environ.get("FLLIPER_FORMHP_PEERWAIT_MEMOP", "1")).strip().lower() not in ("0", "off", "false", "no")


def peerwait_memop_scope() -> str:
    """``FLLIPER_FORMHP_PEERWAIT_MEMOP_SCOPE`` = all (default) | arm: ``arm`` queues the node only in front of the pre-armed idle wait (the burn BETWEEN the
    rounds); the in-round waits keep the loop. A bisect switch for a boot that hangs inside a round (7xc5c4), never a silent default."""
    v = str(os.environ.get("FLLIPER_FORMHP_PEERWAIT_MEMOP_SCOPE", "all")).strip().lower()
    return "arm" if v == "arm" else "all"


#: formhp-ctxcas-1111 U6 (DECIDED 11.11., probe ctxcost_g0_1111 on r3 + r4): the mapping paths of the V100's CAS context. ``alloc`` (the default) = the decided way:
#: the plain cuMemAlloc window pointer (UVA) is taken INTO ctx 2 of the same process unchanged -- launch/sync/old all answered on both cards (total ctx cost 310 MiB per
#: V100, within the 320 limit). ``undecided`` keeps the V100 spin loop with the named line "memop-ctx path undecided"; ``vmm`` selects the cuMemCreate re-map way (the way
#: the 3080 takes) for a V100 window that is VMM-backed -- the switch answers code 16 by name when the declared way and the window disagree.
V100_CTX_MAP_PATHS = ("undecided", "alloc", "vmm")


def v100_ctx_map_path(env: Optional[Dict[str, str]] = None) -> str:
    """``FLLIPER_FORMHP_MEMOP_CTX_V100_PATH`` = alloc (default, decided) | undecided | vmm. Read + validate; the V100 setup names the value on the
    FORMHP-PEERWAIT MEMOP line. A bad value refuses by name -- never a silent fallback."""
    src = os.environ if env is None else env
    v = str(src.get("FLLIPER_FORMHP_MEMOP_CTX_V100_PATH", "alloc") or "alloc").strip().lower()
    if v not in V100_CTX_MAP_PATHS:
        raise ValueError(f"FLLIPER_FORMHP_MEMOP_CTX_V100_PATH must be one of {'/'.join(V100_CTX_MAP_PATHS)}, got {v!r}")
    return v


#: formhp-ctxcas-1111 U4/B1: the reason codes of the CAS CONTEXT path, named here too so a stand-in library with an empty `why` buffer still loses no text
CTX_REASON_NAMES = {9: "host-slot/stream", 10: "ctx-path/window", 11: "ctx-create", 12: "module-ptx", 13: "map-access/table-full", 14: "warm-up-cas",
                    16: "window-vmm-path-alloc", 17: "ctx2-view-mismatch"}

#: B1: the mapping way each caller DECLARES (the C side never guesses). The 3080's runtime maps through the VMM calls; the V100 peer passes what its env names.
CTX_PATH_CODES = {"vmm": 1, "alloc": 2}


def peerwait_memop_setup(kernels: Any, ep: Any, device: Any, ctx_path: str = "vmm") -> Tuple[bool, str]:
    """Switch the memop in front of the plain / classify-folded peer wait ON for this process, before the capture: ``(on, why)`` -- the reason is
    named for the FORMHP-PEERWAIT MEMOP line. Off (named) for a stand-in kernel set (CPU tests), a library without the entry, L odd, a device
    without CAN_USE_STREAM_WAIT_VALUE_NOR, or the switch. B1: ``ctx_path`` ("vmm" default | "alloc") is DECLARED to the library through
    ``formhp_xchg_peerwait_ctx_path`` BEFORE the enable runs -- the C side then refuses a window that mismatches it by name (code 10 / 16), never
    folds silently. The CAS-context codes of formhp-ctxcas-1111 come named from the library itself; an EMPTY ``why`` still names the code through
    CTX_REASON_NAMES -- no plain-text loss."""
    lib = getattr(kernels, "lib", None)
    if device is None or getattr(device, "type", "cpu") != "cuda":
        return False, "no CUDA device (host simulation)"
    fn = getattr(lib, "formhp_xchg_peerwait_memop_enable", None) if lib is not None else None
    if fn is None:
        return False, "kernel library without formhp_xchg_peerwait_memop_enable (stand-in or older build)"
    if ctx_path not in CTX_PATH_CODES:
        raise ValueError(f"ctx_path must be one of {'/'.join(sorted(CTX_PATH_CODES))}, got {ctx_path!r}")
    st = getattr(lib, "formhp_xchg_peerwait_ctx_path", None)
    if st is not None:                                                   # declare the way BEFORE the switch maps anything (an older stand-in without the entry just proceeds)
        st.argtypes = [ctypes.c_int]
        st.restype = ctypes.c_int
        st(CTX_PATH_CODES[ctx_path])
    buf = ctypes.create_string_buffer(256)
    fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    fn.restype = ctypes.c_int
    rc = int(fn(int(device.index if device.index is not None else torch.cuda.current_device()), ctypes.c_void_p(int(ep.own_win or 0)),
                int(ep.counter_base), int(ep.layers_per_round), int(ep.max_uses_per_window), 1 if peerwait_memop_switch() else 0, buf, 256))
    why = buf.value.decode("utf-8", "replace")
    sc = getattr(lib, "formhp_xchg_peerwait_memop_scope", None)
    scope = peerwait_memop_scope()
    if rc == 0 and sc is not None:
        sc.argtypes = [ctypes.c_int]
        sc.restype = ctypes.c_int
        sc(1 if scope == "arm" else 0)
        why += f" scope={scope}"
    return rc == 0, why or f"code {rc} ({CTX_REASON_NAMES.get(rc, 'unknown')})"


@contextlib.contextmanager
def memop_gate_off(kernels: Any):
    """No memop node is queued inside the block: the eager dry warm-ups and self-tests of a capture (the host syncs on them, nobody sends a request).
    A no-op for a stand-in without the library entry. The captures themselves run with the gate ON (a captured node is only recorded)."""
    lib = getattr(kernels, "lib", None)
    fn = getattr(lib, "formhp_xchg_peerwait_memop_gate", None) if lib is not None else None
    if fn is None:
        yield
        return
    fn.argtypes = [ctypes.c_int]
    fn.restype = ctypes.c_int
    prev = int(fn(0))
    try:
        yield
    finally:
        fn(prev)


@contextlib.contextmanager
def memop_arm_solo(kernels: Any):
    """nemochonk-1219 (m1x): the arm wait launched (captured) inside the block is its graph's ONLY wait -- the C++ round loop's arm graph
    (``formhp_peer_graph.PeerArmProgram``). The library bakes that into the kernel's parameters (``formhp_xchg_peerwait_arm_solo``): such an arm never lowers a
    standing request, because the node behind it is the layer-0 node of the NEXT graph launch (the engine's re-arm with the header's rows, the classic arm, the
    body's plain layer-0 wait), which waits for that request's own parity. Yields True when the library took it; a no-op (False) for a stand-in without the entry."""
    lib = getattr(kernels, "lib", None)
    fn = getattr(lib, "formhp_xchg_peerwait_arm_solo", None) if lib is not None else None
    if fn is None:
        yield False
        return
    fn.argtypes = [ctypes.c_int]
    fn.restype = ctypes.c_int
    prev = int(fn(1))
    try:
        yield True
    finally:
        fn(prev)


def peerwait_memop_state(kernels: Any) -> Optional[Tuple[int, int, int]]:
    """``(switch, nodes queued, driver refusal)`` of the library, None without it. A refusal at the first capture switches the memop off for
    the rest of the process (the loop only) -- the caller names it."""
    lib = getattr(kernels, "lib", None)
    fn = getattr(lib, "formhp_xchg_peerwait_memop_state", None) if lib is not None else None
    if fn is None:
        return None
    out = (ctypes.c_uint64 * 3)()
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    fn.restype = ctypes.c_int
    if int(fn(out, 3)) != 3:
        return None
    return int(out[0]), int(out[1]), int(ctypes.c_int64(out[2]).value)


def peerwait_ctx2_mib(kernels: Any) -> Optional[int]:
    """Measured size of the CAS's second CUDA context in MiB (formhp-ctxcas-1111 U5: slot [3] of the state array, read with n = 4), None without it.
    The MEMOP line carries the same number as ``ctx2=NNN MiB``; this is the machine-readable twin for the Hauptverteiler's booking."""
    lib = getattr(kernels, "lib", None)
    fn = getattr(lib, "formhp_xchg_peerwait_memop_state", None) if lib is not None else None
    if fn is None:
        return None
    out = (ctypes.c_uint64 * 4)()
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    fn.restype = ctypes.c_int
    if int(fn(out, 4)) < 4:
        return None
    return int(ctypes.c_int64(out[3]).value)   # signed on purpose: a NEGATIVE number is the named cuMemGetInfo rc (B2), not a huge unsigned one


CAS_TIMEOUT_S = 2.0
M32_MASK = (1 << 32) - 1

#: byte 7 of every mirror word = the reason code; the SOFT reason is 0x7D on every side of the wire: formhp_peer_graph.SOFT_REASON, the kernel's
#: FORMHP_PEER_SOFT_REASON (formhp_xchg_kernels.cu:1579), the V100's ``K.soft_reason``. Both word builders share the layout reason(8) | code-or-who(8) | seq(48)
#: (soft_word in formhp_peer_graph.py, D.abort_word in formhp_door.py:284).
SOFT_REASON = 0x7D


def mirror_is_mid_round(word: int) -> bool:
    """True when a nonzero mirror word is a HARD round-dead abort (PEER_GONE, DEADLINE_REQ, HOST_RELEASE): the release runs MID-round then, where the parked
    node is layer k of the running round and the driver cannot know its parity — begin() flips unconditionally there, because 'node parked' already means the
    bit differs from what that node waits for (otherwise it had passed). Soft words (idle / ctrl / stop, reason == SOFT_REASON) leave a round between its
    edges: the armed layer-0 node is the one parked, and begin() keeps the skip-if-matched rule for them (the 7xc5c4-B class: a request landing in the same
    moment stands). ONE classifier for both hooks: ``_mirror_store`` on the 3080, ``HookedWords.__setitem__`` on the V100."""
    return ((int(word) >> 56) & 0xFF) != SOFT_REASON


def peerwait_expect_for(counter_base: int, layers_per_round: int, max_uses_per_window: int, layer: int) -> Optional[Tuple[int, int]]:
    """``(bit, want)`` for the parity node OF ONE LAYER — the python twin of ``formhp_pw_want`` (formhp_xchg_kernels.cu:234): with L even the round term
    is divisible by 2^(j+1) and cannot touch bit j, so the parity the node of `layer` waits for depends on the layer alone: use0 = counter_base + layer * M + 1
    (window = layer of round 0). M flips bit j per WINDOW, so consecutive layers ALTERNATE in want: a release that compares against the wrong layer's parity
    both skips a needed flip (odd layer, idle word) and lowers a landed request (odd layer, arrived word) — A2. None when the arithmetic does not apply (same
    refusals as ``formhp_pw_want``: M = 0, L = 0 or odd, layer outside 0..L-1, j > 31): then begin() falls back to its stored expectation."""
    M, L = int(max_uses_per_window) & M32_MASK, int(layers_per_round)
    if M == 0 or L == 0 or (L & 1) != 0:
        return None
    k = int(layer)
    if k < 0 or k >= L:
        return None
    j = (M & -M).bit_length() - 1            # lowest set bit of M
    if j > 31:
        return None
    use0 = (int(counter_base) + k * M + 1) & M32_MASK   # round 0 of `layer`: window = 0 * L + layer
    return j, (use0 >> j) & 1


def peerwait_expect(counter_base: int, layers_per_round: int, max_uses_per_window: int) -> Optional[Tuple[int, int]]:
    """``(bit, want)`` for the LAYER-0 parity node — the one an idle release lets go (the armed wait between the rounds parks at layer 0, so the fixed layer-0
    pair is right for every mirror word of the idle path; inside a round the parked node can be ANY layer, and begin()'s optional hint re-derives the pair
    through :func:`peerwait_expect_for`). The host twin of the device rule (formhp_xchg_kernels.cu): a word whose bit already matches what the node waits
    for IS the landed request, begin() must not lower it; None when the arithmetic does not apply: begin() flips unconditionally."""
    return peerwait_expect_for(counter_base, layers_per_round, max_uses_per_window, 0)


def cas_io(lib: Any, device_index: int, addr: int, *, timeout_s: float = CAS_TIMEOUT_S) -> Callable[..., int]:
    """``cas(expect, desired, timeout_s=None) -> found`` on the u32 at device address ``addr`` of the card's own window, through the kernel library's
    ``formhp_xchg_peerwait_cas`` (a 1-thread atomicCAS_system kernel on a stream created by the switch; ctypes, no torch stream, the GIL is released).
    The swap happened iff ``found == expect``; ``cas(0, 0)`` is a plain atomic read. The wait is BOUNDED (a host function signals a condition variable): on the
    deadline it raises ``TimeoutError`` (the CAS cannot answer even on its own context's queue, or the card is wedged) and the device's CAS is dead afterwards
    (``RuntimeError``). The CAS code table (N4): -3 raises naming "address not in the memop-ctx map" (the window was never mapped into ctx 2), -4 naming "ctx 2
    is not ready" (the switch never created it), 2 naming "invalid argument", and every driver refusal comes back OFFSET by 1000 -- the text names the driver's
    own rc. The callers name it and stop -- an abort never hangs on the release."""
    fn = lib.formhp_xchg_peerwait_cas
    default_s = float(timeout_s)
    fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_int]
    fn.restype = ctypes.c_int

    def cas(expect: int, desired: int, timeout_s: Optional[float] = None) -> int:
        old = ctypes.c_uint32(0)
        ms = int(1000.0 * (default_s if timeout_s is None else float(timeout_s)))
        rc = int(fn(int(device_index), ctypes.c_void_p(int(addr)), ctypes.c_uint32(int(expect) & 0xFFFFFFFF), ctypes.c_uint32(int(desired) & 0xFFFFFFFF),
                    ctypes.byref(old), ctypes.c_int(ms)))
        if rc == -1:
            raise TimeoutError(f"formhp_xchg_peerwait_cas: no answer within {ms} ms (ctx 2's own queue cannot run the CAS: a wedged card)")
        if rc == -2:
            raise RuntimeError("formhp_xchg_peerwait_cas: dead after an earlier timeout")
        if rc == -3:
            raise RuntimeError("formhp_xchg_peerwait_cas: address not in the memop-ctx map")
        if rc == -4:
            raise RuntimeError("formhp_xchg_peerwait_cas: ctx 2 is not ready (the switch never created it)")
        if rc == 2:
            raise RuntimeError("formhp_xchg_peerwait_cas: invalid argument (device/pointer/alignment)")
        if rc >= 1000:
            raise RuntimeError(f"formhp_xchg_peerwait_cas returned driver error {rc - 1000}")
        if rc != 0:
            raise RuntimeError(f"formhp_xchg_peerwait_cas returned unexpected code {rc}")
        return int(old.value)

    return cas


class PeerWaitRelease:
    """Lets the ONE parked parity memop of a peer's wait go from the host (see the block comment above). ``cas(expect, desired) -> found`` is an ATOMIC
    compare-and-swap on the request flag (:func:`cas_io`): every write of this class is one, so a request of the host that lands between the look and the
    write is never overwritten -- the swap just fails and the release stops (``... the flag moved on``).

    ``begin()`` (idempotent; called by the mirror-word hook, no thread of its own): reads the word U and swaps U -> U - M (bit j flips; the value is OLDER than
    the next use, so no wait loop takes it for a request): that single flip lets the parked node go. The flip is SKIPPED when the word already carries the parity
    the PARKED node waits for — that parity belongs to the node's own layer (consecutive layers alternate; A2): a caller that knows where the round stands passes
    the layer as begin()'s hint and the pair is re-derived through :func:`peerwait_expect_for`; without a hint the stored layer-0 pair decides (the idle / armed
    case parks at layer 0). The nodes of the LATER layers of a dead round are let go by the wait kernels themselves (the device drain,
    ``formhp_peerwait_drain_next`` in formhp_xchg_kernels.cu). ``end()``: swaps U - M -> U back, only if the word is still ours. No lock is held while a CAS waits
    (it is bounded by the deadline of :func:`cas_io`); a CAS that fails or times out is NAMED and the release is dead for this round."""

    def __init__(self, cas: Callable[..., int], step: int, *, name: str = "", emit: Optional[Callable[[str], None]] = None,
                 on_dead: Optional[Callable[[BaseException], None]] = None, expect: Optional[Tuple[int, int]] = None,
                 geom: Optional[Tuple[int, int, int]] = None):
        self._cas, self.step = cas, int(step) & 0xFFFFFFFF
        self._expect = expect             # (bit, want) of the layer-0 node; None = flip unconditionally
        self._geom = None if geom is None else (int(geom[0]), int(geom[1]), int(geom[2]))   # (counter_base, L, M) for begin()'s per-layer hint
        self.name = name
        self.on_dead = on_dead   # called ONCE when the CAS timed out / the device's CAS is dead: the owner logs the ERROR line and switches the memop off for further captures
        self._dead_called = False
        self.emit = emit if emit is not None else logger.warning
        self._lock = threading.Lock()
        self._orig = 0
        self._alt = 0
        self._cur: Optional[int] = None    # the word we believe is in the flag (None = not ours any more)
        self._active = False
        self._closed = False
        self.begins = 0
        self.flips = 0
        self.reparks = 0                  # end() found OUR flipped word one more step down: the device parked the next arm's node again (no request, no line)

    def _dead(self, exc: BaseException) -> None:
        if isinstance(exc, (TimeoutError, RuntimeError)) and self.on_dead is not None and not self._dead_called:
            self._dead_called = True
            try:
                self.on_dead(exc)
            except BaseException:  # noqa: BLE001 -- an instrument
                pass

    def _moved_on(self, found: int) -> None:
        self._cur = None
        self.emit(f"{PEERWAIT_TAG} RELEASE {self.name}: the flag moved on ({found:#x}, was {self._orig:#x}) -- the release stops, the request stands")

    def begin(self, hint: Optional[int] = None, *, mid_round: bool = False) -> None:
        """``hint`` = the layer of the node that is parked right now (the driver knows it from its round position; the device names it through the seq word
        FORMHP_DSTATE_SEQ = round * L + layer). With a hint the parity pair is the PARKED layer's own (:func:`peerwait_expect_for`); without one the stored
        layer-0 pair applies — correct for the armed idle wait, which is what parks between the rounds. ``mid_round=True`` (a HARD abort word, see
        :func:`mirror_is_mid_round`) drops the skip rule ENTIRELY and flips once: in a dead round mid-way, 'node parked' already means bit j differs from that
        node's parity (otherwise it had passed), so the flip is always right; the skip rule only protects the layer-0 idle word from a request landing in the
        same moment (the 7xc5c4-B class), which is the SOFT-word case."""
        with self._lock:
            if self._active or self._closed:
                return
            self._active = True
            self.begins += 1
        try:
            orig = self._cas(0, 0)
            exp = None if mid_round else self._expect
            if hint is not None and self._geom is not None:
                exp_for = peerwait_expect_for(self._geom[0], self._geom[1], self._geom[2], hint)
                if exp_for is not None:
                    exp = exp_for
            if mid_round:
                exp = None                      # dead round: the parked node proves the parity is wrong — flip, no comparison
            elif hint is None:
                exp = self._expect
            if exp is not None and ((orig >> exp[0]) & 1) == exp[1]:
                # A2: the bit already carries what the PARKED node waits for (its own layer's parity) -- that is the landed request itself (every later
                # use keeps this parity), the node passes without a flip. Lowering it here would lose the request (the 7xc5c4 B class). Same rule as the drain.
                with self._lock:
                    self._orig, self._alt, self._cur = orig, orig, None
                return
            alt = (orig - self.step) & 0xFFFFFFFF
            found = self._cas(orig, alt)
        except BaseException as exc:  # noqa: BLE001 -- named; a pending memop may stay (the guard / the deadline name it)
            self.emit(f"{PEERWAIT_TAG} RELEASE {self.name}: the compare-and-swap failed ({type(exc).__name__}: {exc}); a pending memop may stay")
            with self._lock:
                self._cur = None
            self._dead(exc)
            return
        with self._lock:
            self._orig, self._alt = orig, alt
            if found != orig:
                self._moved_on(found)
                return
            self._cur = alt
            self.flips += 1
            ended = not self._active          # an end() of another thread ran while the flip was in flight: nobody will put the word back
            if ended:
                self._cur = None
        if ended:
            try:
                if self._cas(alt, orig) != alt:
                    self.emit(f"{PEERWAIT_TAG} RELEASE {self.name}: the flag moved on while an overlapping end() ran -- the request stands")
            except BaseException as exc:  # noqa: BLE001
                self.emit(f"{PEERWAIT_TAG} RELEASE {self.name}: restoring the flag failed ({type(exc).__name__}: {exc})")
                self._dead(exc)

    def end(self) -> None:
        with self._lock:
            if not self._active:
                return
            self._active = False
            cur, orig = self._cur, self._orig
            self._cur = None
        if cur is None or cur == orig:
            return
        try:
            found = self._cas(cur, orig)   # puts the word back only if it is still ours; a newer word of the host stays
        except BaseException as exc:  # noqa: BLE001
            self.emit(f"{PEERWAIT_TAG} RELEASE {self.name}: restoring the flag failed ({type(exc).__name__}: {exc})")
            self._dead(exc)
            return
        if found == ((cur - self.step) & 0xFFFFFFFF):
            # nemochonk-1219 (m1x): OUR flipped word, one more step down -- the released arm kernel left without a request and stepped the word so the NEXT arm's
            # node parks again (formhp_peerwait_drain_next; same parity as the original). Nothing moved on and no request stands: counted, no line (boots of 19.12.:
            # 'the flag moved on (0xffffcac0, was 0xffffcb40) -- the request stands' at every idle release, with no request anywhere).
            with self._lock:
                self.reparks += 1
            return
        if found != cur:
            self._moved_on(found)

    def state(self) -> str:
        """One-line state for the FORMHP-PEERWAIT STATE instrument: what the last begin() found and left in the flag, and whether a flip is still ours."""
        with self._lock:
            cur = "-" if self._cur is None else f"{self._cur:#x}"
            return (f"begins={self.begins} flips={self.flips} reparks={self.reparks} active={int(self._active)} found={self._orig:#x} flipped_to={self._alt:#x} "
                    f"ours={cur} dead={int(self._dead_called)}")

    def close(self) -> None:
        self.end()
        self._closed = True


class HookedWords:
    """The mirror words of a peer as a numpy-like object: every store into word 0 (the abort mirror) that is nonzero begins the release of a pending
    memop node, a store of 0 (the next round's reset) ends it. Reads pass through. The V100 peer's mirror writers are many (soft release, ctrl, stop,
    peer gone, guard); one hook covers them all, as ``_mirror_store`` does for the 3080 peers."""

    def __init__(self, arr: Any, release: Optional["PeerWaitRelease"]):
        self._a, self.release = arr, release

    def __getitem__(self, i):
        return self._a[i]

    def __setitem__(self, i, v) -> None:
        self._a[i] = v
        if i == 0 and self.release is not None:
            if int(v):
                self.release.begin(mid_round=mirror_is_mid_round(v))   # HARD abort word -> unconditional flip; soft word -> layer-0 rule
            else:
                self.release.end()

    def __getattr__(self, name):
        return getattr(self._a, name)
