"""formhp-cxxguard-1101: two instruments for the CXXLOOP tail stage, born of the 230p rank death (GPU core gpucore.693: a device-side assert in
``indexSelectSmallIndex<BFloat16, long>`` -- the loaded index was -1; a device assert is fatal, no Python ``except`` can catch it).

1. :class:`ReadLog` -- a ``TorchDispatchMode`` active while a stretch is RECORDED. It sees every aten op the stretch issues (also under capture; it only
   reads pointers, never launches work) and writes, once per recording, which NAMED persistent tensors (statics, the swept small state, the graph
   inputs, the draft block / verify draft tokens) each captured segment reads, and for every index-like op (index_select, embedding, index, gather,
   take, index_put, scatter, index_add, index_copy) where its index tensor comes from -- a named tensor, or an intermediate produced inside the
   capture (``cap``). The next boot then names the consumer of the -1 instead of guessing. Limit: kernels that do not go through aten (Triton,
   the FlashInfer wrappers) are invisible here.
2. :func:`token_guard` -- a check BEFORE any engine run (a run with device-assert risk): token tensors must hold ids in [0, vocab). A finding aborts the
   key cleanly (the caller raises, the Python round's state is rolled back by the existing path). What it can NOT see: a -1 the ENGINE itself
   produces inside the run (the recorded outputs, e.g. ``bonus32``, are written by the program and are uninitialised before it).

``FLLIPER_FORMHP_CXXLOOP_GUARD`` (default on) switches both off with 0.
"""
from __future__ import annotations

import bisect
import logging
import re
import traceback
from collections import OrderedDict
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch.utils._python_dispatch import TorchDispatchMode

logger = logging.getLogger(__name__)

MARK = "FORMHP-CXXLOOP"

_INDEX_LIKE = ("index_select", "embedding", "index.Tensor", "index_put", "gather", "take", "scatter", "index_add", "index_copy", "_index_put_impl")
MAX_LINES = 48
_TOKEN_NAME = re.compile(r"token|bonus|input_ids|\bids\b|predict", re.I)


def guard_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_CXXLOOP_GUARD.get())
    except Exception:  # noqa: BLE001 -- an instrument: on by default
        return True


class NameMap:
    """data_ptr range -> label of the named persistent tensors (sorted, bisect lookup)."""

    def __init__(self, named: Iterable[Tuple[str, Any]] = (), devices: Tuple[str, ...] = ("cuda",)):
        self.devices = tuple(devices)
        self._rows: List[Tuple[int, int, str]] = []
        for n, t in named:
            self.add(n, t)
        self._rows.sort()
        self._los = [r[0] for r in self._rows]

    def add(self, name: str, t: Any) -> None:
        if not isinstance(t, torch.Tensor) or t.numel() == 0 or t.device.type not in self.devices:
            return
        try:
            lo = int(t.data_ptr())
            hi = lo + int(t.numel()) * int(t.element_size())
        except Exception:  # noqa: BLE001
            return
        self._rows.append((lo, hi, name))

    def finish(self) -> "NameMap":
        self._rows.sort()
        self._los = [r[0] for r in self._rows]
        return self

    def label(self, t: Any) -> str:
        """The name of the tensor ``t`` points into, else ``cap`` (an intermediate / a pool tensor / not a tracked one)."""
        try:
            p = int(t.data_ptr())
        except Exception:  # noqa: BLE001
            return "?"
        i = bisect.bisect_right(self._los, p) - 1
        while i >= 0:
            lo, hi, name = self._rows[i]
            if lo <= p < hi:
                return name
            if p - lo > (1 << 34):
                break
            i -= 1
        return "cap"


# ---- formhp-cxxtailon-1102 (review 46, condition C): WHERE a recording's capture went invalid ----------------------------------------
# NF 26a8d41081: the bs1 key's capture ended invalid and the only message was the echo of the first CUDA call that NOTICED it
# (``fill_from`` -> "operation failed due to a previous error during capture"); the call that invalidated it raised nothing (a driver-API launch
# or a swallowed rc). The read log asks the DRIVER after every aten op whether the side stream is still capturing (``cuStreamIsCapturing`` is
# legal inside a capture and is the same driver for every runtime copy): the first op after which it reads INVALIDATED is named with its
# segment and the op before it -- the invalidating call is that op or a non-aten launch between the two.
CAPTURE_NONE, CAPTURE_ACTIVE, CAPTURE_INVALIDATED = 0, 1, 2
_LIBS: Dict[str, Any] = {}


def _lib(names: Sequence[str]) -> Any:
    key = names[0]
    if key not in _LIBS:
        import ctypes

        lib = None
        for n in names:
            try:
                lib = ctypes.CDLL(n)
                break
            except OSError:
                continue
        _LIBS[key] = lib
    return _LIBS[key]


def capture_status() -> Optional[int]:
    """0 none / 1 active / 2 invalidated for the current stream (driver API), None when unreadable."""
    import ctypes

    lib = _lib(("libcuda.so.1", "libcuda.so"))
    if lib is None or not torch.cuda.is_available():
        return None
    st = ctypes.c_int(-1)
    try:
        rc = lib.cuStreamIsCapturing(ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream)), ctypes.byref(st))
    except Exception:  # noqa: BLE001
        return None
    return int(st.value) if int(rc) == 0 else None


def peek_error() -> str:
    """The runtime's pending error without clearing it (best effort: the runtime copy torch loaded, by soname)."""
    import ctypes

    lib = _lib(("libcudart.so.12", "libcudart.so.13", "libcudart.so"))
    if lib is None:
        return "n/a"
    try:
        lib.cudaGetErrorString.restype = ctypes.c_char_p
        rc = int(lib.cudaPeekAtLastError())
        return f"{rc} {lib.cudaGetErrorString(rc).decode(errors='replace')}"
    except Exception:  # noqa: BLE001
        return "n/a"


def invalid_trace_on() -> bool:
    """``FLLIPER_FORMHP_CXXLOOP_INVALID_TRACE`` (default on): :class:`InvalidTrace` runs beside the read log of every recording."""
    import os

    return str(os.environ.get("FLLIPER_FORMHP_CXXLOOP_INVALID_TRACE", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


_PROBE_EVENTS = ("return", "c_return", "c_exception")
_IDLE_FILES = ("threading.py", "queue.py", "selectors.py", "socket.py", "connection.py")


class InvalidTrace:
    """formhp-capgate-1103: WHICH call invalidated a recording's capture, also when it is no aten op.

    230at: the read log saw the capture ACTIVE after aten op #135 and INVALIDATED after #136 -- with nothing but host Python of the
    recording thread between them, so the op-granular probe could not tell an own driver call (a ctypes rc swallowed, a finalizer of a cyclic
    collection) from a foreign thread's call. This trace probes ``cuStreamIsCapturing`` on the recording's side stream at every Python /
    C-function RETURN of the recording thread (``sys.setprofile``, that thread only, for the recording's milliseconds) and remembers the last
    site seen ACTIVE; the first site seen INVALIDATED is named with its callee, its Python stack, whether a garbage collection was running
    across the flip (``gc.callbacks``: start ACTIVE, stop INVALIDATED = a finalizer did it), what every other Python thread executed at that
    moment (``sys._current_frames``) and the foreign calls the capture gate held off. Own call: the site is that call (or the innermost
    function around it). Foreign call: the site is an innocent return of the recording thread, the foreign-thread snapshot names the culprit.
    Cost: one ctypes call per return event of the recording thread while a recording runs (self-test only, once per key); none afterwards."""

    def __init__(self, max_threads: int = 12):
        self.max_threads = int(max_threads)
        self.site: Optional[str] = None
        self.events = 0
        self.gc_passes = 0
        self._gc_note: Optional[str] = None
        self._gc_start: Optional[Tuple[Optional[int], Any, str]] = None
        self._last: Optional[Tuple[str, Any, int, Any]] = None
        self._probe: Optional[Callable[[], Optional[int]]] = None
        self._prev: Any = None
        self._on = False

    # -- lifecycle (ReadLog.__enter__ / __exit__) ----------------------------------------------------------------------------
    def start(self, probe: Optional[Callable[[], Optional[int]]] = None) -> bool:
        import gc
        import sys

        self._probe = probe or self._side_probe()
        if self._probe is None or self._probe() != CAPTURE_ACTIVE:
            return False  # nothing capturing on this thread's stream: nothing to watch
        self._prev = sys.getprofile()
        sys.setprofile(self._cb)
        gc.callbacks.append(self._gc_cb)
        self._on = True
        return True

    def stop(self) -> None:
        import gc
        import sys

        if not self._on:
            return
        self._on = False
        if sys.getprofile() == self._cb:
            sys.setprofile(self._prev)
        try:
            gc.callbacks.remove(self._gc_cb)
        except ValueError:
            pass

    @staticmethod
    def _side_probe() -> Optional[Callable[[], Optional[int]]]:
        """``cuStreamIsCapturing`` bound to the CURRENT stream of this thread (the recording's side stream): the handle and the out-int resolved
        once, so a probe is one driver call."""
        import ctypes

        lib = _lib(("libcuda.so.1", "libcuda.so"))
        if lib is None:
            return None
        try:
            fn = lib.cuStreamIsCapturing
            hv = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
        except Exception:  # noqa: BLE001
            return None
        st = ctypes.c_int(-1)
        ref = ctypes.byref(st)

        def probe() -> Optional[int]:
            st.value = -1
            return int(st.value) if int(fn(hv, ref)) == 0 else None

        return probe

    # -- hooks ---------------------------------------------------------------------------------------------------------------
    def _cb(self, frame, event, arg) -> None:
        prev = self._prev
        if prev is not None:
            try:
                prev(frame, event, arg)
            except Exception:  # noqa: BLE001
                pass
        if self.site is not None or event not in _PROBE_EVENTS:
            return
        self.events += 1
        try:
            st = self._probe()
            if st == CAPTURE_ACTIVE:
                self._last = (event, frame.f_code, frame.f_lineno, arg if event != "return" else None)
            elif st == CAPTURE_INVALIDATED:
                self.site = self._describe(event, frame, arg)
        except Exception:  # noqa: BLE001 -- an instrument never breaks a recording
            pass

    def _gc_cb(self, phase, info) -> None:
        if self._gc_note is not None or self._probe is None:
            return  # (not ``site``: a finalizer's own return names the site INSIDE the pass, the pass's stop decides the gc verdict after it)
        try:
            import threading

            st = self._probe()
            if phase == "start":
                self._gc_start = (st, info.get("generation"), threading.current_thread().name)
                return
            self.gc_passes += 1
            s0 = self._gc_start
            if s0 is not None and s0[0] == CAPTURE_ACTIVE and st == CAPTURE_INVALIDATED and self._gc_note is None:
                self._gc_note = (f"YES -- the capture went invalid INSIDE a gc pass (generation {s0[1]}, thread {s0[2]}, collected "
                                 f"{info.get('collected')}): a finalizer of a collected cycle made the call")
        except Exception:  # noqa: BLE001
            pass

    # -- naming ----------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _fs(code: Any, line: int) -> str:
        return f"{code.co_filename.rsplit('/', 2)[-1]}:{line} {code.co_name}"

    @staticmethod
    def _callee(event: str, code: Any, arg: Any) -> str:
        if event == "return":
            return f"python {code.co_name}()"
        mod = getattr(arg, "__module__", None)  # None for a bound builtin method (its qualname carries the type: list.append)
        name = getattr(arg, "__qualname__", None) or getattr(arg, "__name__", None) or type(arg).__name__
        return f"C {mod + '.' if mod else ''}{name}()"

    def _threads(self) -> str:
        import sys
        import threading

        me = threading.get_ident()
        names = {t.ident: t.name for t in threading.enumerate()}
        out = []
        for ident, f in sys._current_frames().items():
            if ident == me:
                continue
            g, busy = f, None
            while g is not None:
                if not g.f_code.co_filename.endswith(_IDLE_FILES):
                    busy = g
                    break
                g = g.f_back
            top = self._fs(f.f_code, f.f_lineno)
            first = self._fs(busy.f_code, busy.f_lineno) if busy is not None and busy is not f else ""
            out.append(f"{names.get(ident, ident)}@{top}" + (f" (in {first})" if first else ""))
        f = g = busy = None  # noqa: F841 -- ds41-1227: the last frame looked at may be this function's own; in its own locals it is a cycle and keeps the whole calling stack until the next collection
        out.sort(key=lambda s: any(x in s for x in _IDLE_FILES))  # threads inside real work first
        return "; ".join(out[: self.max_threads]) + (f"; +{len(out) - self.max_threads} more" if len(out) > self.max_threads else "")

    def _describe(self, event: str, frame: Any, arg: Any) -> str:
        import traceback

        last = "-"
        if self._last is not None:
            ev, code, line, a = self._last
            last = f"{ev} {self._callee(ev, code, a)} at {self._fs(code, line)}"
        stack = " <- ".join(f"{s.filename.rsplit('/', 2)[-1]}:{s.lineno} {s.name}" for s in reversed(traceback.extract_stack(frame, limit=8)))
        try:
            from flliper.srt import formhp_capture_gate as _cg

            gate = _cg.CAPTURE_GATE.describe_named()
        except Exception:  # noqa: BLE001
            gate = "n/a"
        return (f"INVALIDATED first seen at {event} {self._callee(event, frame.f_code, arg)} in {self._fs(frame.f_code, frame.f_lineno)} "
                f"(last ACTIVE at {last}; {self.events} returns probed); stack: {stack}; gc pass across the flip: "
                f"{self._gc_note or 'not yet decided'}; other threads at the flip: {self._threads()}; foreign calls the capture gate held off: {gate}")

    def verdict(self) -> Optional[str]:
        if self.site is None:
            return None
        gc_note = self._gc_note or f"no ({self.gc_passes} gc passes during the recording, none across the flip)"
        return self.site.replace("gc pass across the flip: not yet decided", f"gc pass across the flip: {gc_note}")


class ReadLog(TorchDispatchMode):
    """See the module doc. ``seg_of`` returns the recorder's current segment number; ``probe`` the capture status after an op
    (formhp-cxxtailon-1102, condition C: :func:`capture_status`; None = no probe). ``trace``: an :class:`InvalidTrace` that runs while the log
    is entered (formhp-capgate-1103)."""

    def __init__(self, names: NameMap, seg_of: Callable[[], int], probe: Optional[Callable[[], Optional[int]]] = None,
                 peek: Optional[Callable[[], str]] = None, trace: Optional[InvalidTrace] = None):
        super().__init__()
        self.names = names
        self.seg_of = seg_of
        self.reads: Dict[int, "OrderedDict[str, int]"] = {}
        self.index_ops: "OrderedDict[Tuple[int, str, str], int]" = OrderedDict()
        self.n_ops = 0
        self.probe = probe
        self.peek = peek
        self.trace = trace
        self.first_invalid: Optional[str] = None
        self._last_op = "-"
        self._last_seg = -1

    def __enter__(self):
        out = super().__enter__()
        if self.trace is not None:
            try:
                self.trace.start()
            except Exception:  # noqa: BLE001 -- an instrument never blocks a recording
                self.trace = None
        return out

    def __exit__(self, *exc):
        if self.trace is not None:
            try:
                self.trace.stop()
            except Exception:  # noqa: BLE001
                pass
        return super().__exit__(*exc)

    def invalid_site(self) -> str:
        """For a FAIL line: where the capture was first seen invalid, or after which op it was last seen active (+ the trace's verdict)."""
        tr = None
        if self.trace is not None:
            try:
                tr = self.trace.verdict()
            except Exception:  # noqa: BLE001
                tr = None
        tail = f" | {tr}" if tr else ""
        if self.first_invalid is not None:
            return self.first_invalid + tail
        if self.probe is None:
            return "capture status not probed" + tail
        return (f"still capturing after the last aten op #{self.n_ops} {self._last_op} (seg={self._last_seg}): the invalidating call came "
                "after it (a non-aten kernel, a driver call or the segment's capture_end)" + tail)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        try:
            self._note(func, args, kwargs or {})
        except Exception:  # noqa: BLE001 -- an instrument never breaks a recording
            pass
        return out

    def _note(self, func, args, kwargs) -> None:
        self.n_ops += 1
        seg = int(self.seg_of())
        opname = str(getattr(func, "__name__", func))
        if self.probe is not None and self.first_invalid is None:
            st = self.probe()
            if st == CAPTURE_INVALIDATED:
                self.first_invalid = (f"capture first seen INVALIDATED after aten op #{self.n_ops} {opname} (seg={seg}); previous aten op "
                                      f"{self._last_op} (seg={self._last_seg}); runtime peek: {self.peek() if self.peek else 'n/a'}"
                                      f"; threads at detection: {_threads_at_detection()}")
        self._last_op, self._last_seg = opname, seg
        tens: List[Tuple[int, torch.Tensor]] = []
        for i, a in enumerate(list(args) + list(kwargs.values())):
            if isinstance(a, torch.Tensor) and a.device.type in self.names.devices:
                tens.append((i, a))
            elif isinstance(a, (list, tuple)):
                tens.extend((i, x) for x in a if isinstance(x, torch.Tensor) and x.device.type in self.names.devices)
        r = self.reads.setdefault(seg, OrderedDict())
        for _i, t in tens:
            lab = self.names.label(t)
            if lab != "cap":
                r[lab] = r.get(lab, 0) + 1
        if any(k in opname or k in str(func) for k in _INDEX_LIKE):
            desc = []
            for _i, t in tens:
                desc.append("%s%s:%s" % (str(t.dtype).replace("torch.", ""), list(t.shape)[:3], self.names.label(t)))
            key = (seg, str(func), ", ".join(desc[:4]))
            self.index_ops[key] = self.index_ops.get(key, 0) + 1

    def lines(self, key: str) -> List[str]:
        out = ["%s RECORD-READS key=%s: %d aten ops under capture, %d segment(s) with named reads (kernels outside aten are invisible)"
               % (MARK, key, self.n_ops, len(self.reads))]
        for seg in sorted(self.reads):
            names = ", ".join("%s x%d" % (n, c) for n, c in list(self.reads[seg].items())[:24])
            out.append("%s RECORD-READS key=%s seg=%d reads named: %s" % (MARK, key, seg, names or "-"))
        for (seg, fn, desc), c in list(self.index_ops.items())[:MAX_LINES]:
            out.append("%s RECORD-READS key=%s seg=%d index-like %s(%s) x%d  ('cap' = produced inside the capture, not a tracked tensor)"
                       % (MARK, key, seg, fn, desc, c))
        return out[:MAX_LINES + 8]

    def emit(self, key: str) -> None:
        for ln in self.lines(key):
            logger.info("%s", ln)


# ---- formhp-mtp-cxxtail-1105 (E3): the host-input fence ----------------------------------------------------------------------
_H2D_COPIES = ("copy_", "copy", "_copy_from", "_copy_from_and_resize")
_FENCE_SKIP = ("/torch/", "formhp_record_reads.py", "/contextlib.py")


def _threads_at_detection() -> str:
    """§52: the other threads' heads at the moment the probe FIRST saw the capture invalidated (right after the aten op) -- the untraced
    recording's suspect list, taken while a foreign culprit may still be inside its call (the FAIL line's "threads working now" is taken after
    capture_end, milliseconds later). Never raises."""
    try:
        from flliper.srt import formhp_capture_gate as _cg

        return _cg.thread_heads()
    except Exception as exc:  # noqa: BLE001 -- an instrument
        return f"unavailable ({type(exc).__name__})"


def _site(limit: int = 2) -> str:
    """The innermost caller frames outside torch and this module, as 'file:line func'."""
    out = []
    for fr in reversed(traceback.extract_stack()):
        if any(k in fr.filename for k in _FENCE_SKIP):
            continue
        out.append(f"{fr.filename.rsplit('/', 1)[-1]}:{fr.lineno} {fr.name}")
        if len(out) >= limit:
            break
    return " <- ".join(out) or "?"


class HostInputFence(TorchDispatchMode):
    """A ``TorchDispatchMode`` active while a stretch is RECORDED (formhp-mtp-cxxtail-1105): every aten op that moves HOST memory into a
    device tensor -- ``dev_t.copy_(host_t)``, ``host_t.to(dev)``, ``torch.tensor(list, device=dev)`` -- is refused BEFORE it runs
    (``formhp_round_record.RecordUnsupported`` with the op, the shape and its call site). Inside a stream capture such a copy either ends
    the capture (pageable source: the capture is invalidated and only capture_end's echo names it -- here it is refused cleanly, before any
    CUDA call, with its site) or is frozen into the program (pinned source: every replayed round re-reads a host buffer no Python round
    refreshes while the engine runs -- a stale length / plan). A refusal keeps the key on the Python stretch, named. Limit: host scalars handed to a non-aten kernel (Triton / FlashInfer arguments) are invisible
    here -- the MTP stage's cross-round self-test catches those. ``target`` = the device type the fence guards ("cuda"; tests: "meta")."""

    def __init__(self, target: str = "cuda"):
        super().__init__()
        self.target = str(target)
        self.refused: Optional[str] = None

    def _refuse(self, what: str, t: torch.Tensor) -> None:
        from flliper.srt.speculative.formhp_round_record import RecordUnsupported

        self.refused = (f"host input inside the recording: {what} {str(t.dtype).replace('torch.', '')}{list(t.shape)[:4]} at {_site()} "
                        "(a host value the replayed rounds would freeze; the key stays on the Python stretch)")
        raise RecordUnsupported(self.refused)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = str(getattr(func, "__name__", func)).split(".")[0]
        if name in _H2D_COPIES and len(args) >= 2:
            dst, src = args[0], args[1]
            if (isinstance(dst, torch.Tensor) and isinstance(src, torch.Tensor) and dst.device.type == self.target
                    and src.device.type == "cpu" and src.numel() > 0):
                self._refuse(f"{name}(host -> {self.target})", src)
        elif name == "_to_copy" and args and isinstance(args[0], torch.Tensor) and args[0].device.type == "cpu":
            dev = kwargs.get("device")
            if dev is not None and torch.device(dev).type == self.target and args[0].numel() > 0:
                self._refuse(f"to({self.target})", args[0])
        return func(*args, **kwargs)


# ---- the pre-run guard --------------------------------------------------------------------------------------------------------
def bad_ids(t: Optional[torch.Tensor], vocab: Optional[int], valid_prefix: Optional[Sequence[int]] = None) -> Optional[str]:
    """None if every id of ``t`` is in [0, vocab), else a one-line verdict. ``valid_prefix``: per-row number of leading entries that must be valid
    (an accept output pads the rest with -1 by design); rows of a 2-D ``t``."""
    if t is None or not isinstance(t, torch.Tensor) or t.numel() == 0:
        return None
    x = t.detach().to("cpu")
    if valid_prefix is not None and x.dim() == 2:
        rows = []
        for r in range(x.shape[0]):
            k = int(valid_prefix[r]) if r < len(valid_prefix) else x.shape[1]
            rows.append(x[r, :max(0, min(k, x.shape[1]))].reshape(-1))
        x = torch.cat(rows) if rows else x.reshape(-1)
    else:
        x = x.reshape(-1)
    if x.numel() == 0:
        return None
    x = x.to(torch.int64)
    lo, hi = int(x.min()), int(x.max())
    if lo < 0:
        return "min %d (%d of %d entries negative)" % (lo, int((x < 0).sum()), x.numel())
    if vocab is not None and hi >= int(vocab):
        return "max %d >= vocab %d" % (hi, int(vocab))
    return None


def token_guard(checks: Iterable[Tuple[str, Optional[torch.Tensor], Optional[Sequence[int]]]], vocab: Optional[int]) -> List[str]:
    """``checks``: (name, tensor, valid_prefix). The findings, empty = every token tensor is sane."""
    out = []
    for name, t, pref in checks:
        try:
            v = bad_ids(t, vocab, pref)
        except Exception as exc:  # noqa: BLE001 -- a tensor that cannot be read is named, not trusted
            v = "unreadable (%r)" % (exc,)
        if v:
            out.append("%s: %s" % (name, v))
    return out


def token_named(named: Iterable[Tuple[str, torch.Tensor]]) -> List[Tuple[str, torch.Tensor]]:
    """The integer tensors among the swept small state whose NAME says they hold token ids (logged when negative, never aborting: a sentinel can be
    legal there)."""
    return [(n, t) for n, t in named if isinstance(t, torch.Tensor) and not t.dtype.is_floating_point and t.dtype != torch.bool and _TOKEN_NAME.search(n)]
