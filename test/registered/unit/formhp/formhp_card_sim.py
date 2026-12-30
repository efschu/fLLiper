# SPDX-License-Identifier: Apache-2.0
"""A card for tests without one: tensors that say they lie on ``cuda:0``, streams and events with the driver's order rules, and a detector that names two accesses of the same bytes nobody put in
order (not a test module).

WHY. The code that computes a prompt's pass takes its real way only where ``tensor.is_cuda`` holds: copies on streams of their own, events between them, buffers that go back to the allocator while
another stream still reads them. On the CPU all of that is skipped, and on a card a missing order shows once in many runs. Here every operation runs at once on the CPU (the values are right), and the
ORDER is judged by the rules alone: a race is found the first time the code runs, whatever the timing.

HOW. ``CardTensor`` wraps a CPU tensor; :class:`Card` is a dispatch mode that sees every torch operation of the thread, runs it on the CPU data and books which bytes the operation read and wrote on
which stream. Who waits for whom comes from ``torch.cuda._sanitizer.StreamSynchronizations`` (PyTorch's own race detector, BSD-3: vector clocks over streams, events and the host's waits); that
detector itself needs a card and compares start addresses, here byte ranges are compared, page-locked host memory is watched too, and a block that is freed on its own stream while another stream still
has it in hand is named (``record_stream`` or a wait is missing).

WHAT IT DOES NOT SEE: kernels started through ctypes with raw addresses (the callers' Python twins run instead, or the test books them with :meth:`Card.touch`), and what other processes do."""

from __future__ import annotations

import contextlib
import functools
import threading
import traceback
import weakref
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.utils._pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode

DEV = torch.device("cuda", 0)
HOST = -1
_CARD: Optional["Card"] = None
_TLS = threading.local()
#: operations whose result the host has to see before it goes on (a wait for the stream they run on)
_WAITS = ("aten::_local_scalar_dense", "aten::nonzero", "aten::_unique2", "aten::unique_dim", "aten::unique_consecutive", "aten::masked_select", "aten::equal", "aten::is_nonzero", "aten::item")


class Race(AssertionError):
    pass


def _where(skip: int = 2) -> str:
    """The last lines of our own code on the stack."""
    out = []
    for fr in reversed(traceback.extract_stack()[:-skip]):
        f = fr.filename
        if "formhp_card_sim" in f or "/torch/" in f or "contextlib" in f:
            continue
        out.append(f"{f.rsplit('/', 1)[-1]}:{fr.lineno} {fr.name}")
        if len(out) == 4:
            break
    return " < ".join(out)


class Stream:
    """``torch.cuda.Stream`` as far as the code uses it."""

    _n = [100]

    def __init__(self, device: Any = None, priority: int = 0, name: str = "", **_kw: Any):
        Stream._n[0] += 1
        self.cuda_stream, self.name, self.device, self.priority = Stream._n[0], name or f"stream{Stream._n[0]}", DEV, priority
        _CARD.sync.create_stream(self.cuda_stream)
        _CARD.names[self.cuda_stream] = self.name

    def wait_event(self, ev: "Event") -> None:
        if ev is not None and ev.recorded:
            _CARD.sync.stream_wait_for_event(self.cuda_stream, ev.id)

    def wait_stream(self, other: "Stream") -> None:
        if other is not None and other.cuda_stream != self.cuda_stream:
            ev = Event()
            ev.record(other)
            self.wait_event(ev)

    def record_event(self, ev: Optional["Event"] = None) -> "Event":
        ev = ev or Event()
        ev.record(self)
        return ev

    def synchronize(self) -> None:
        _CARD.sync.all_streams_wait_for_stream(self.cuda_stream)

    def query(self) -> bool:
        return _CARD.answer(lambda: self.synchronize())

    def __eq__(self, o: Any) -> bool:
        return isinstance(o, Stream) and o.cuda_stream == self.cuda_stream

    def __hash__(self) -> int:
        return hash(self.cuda_stream)


class Event:
    """``torch.cuda.Event`` as far as the code uses it."""

    _n = [0]

    def __init__(self, enable_timing: bool = False, blocking: bool = False, interprocess: bool = False, **_kw: Any):
        Event._n[0] += 1
        self.id, self.recorded, self.cuda_event = Event._n[0], False, 0
        _CARD.sync.create_event(self.id)

    def record(self, stream: Optional[Stream] = None) -> None:
        self.recorded = True
        _CARD.sync.record_state(self.id, (stream or current_stream()).cuda_stream)

    def wait(self, stream: Optional[Stream] = None) -> None:
        (stream or current_stream()).wait_event(self)

    def synchronize(self) -> None:
        if self.recorded:
            _CARD.sync.all_streams_wait_for_event(self.id)

    def query(self) -> bool:
        return True if not self.recorded else _CARD.answer(self.synchronize)

    def elapsed_time(self, _o: "Event") -> float:
        return 0.01


def current_stream(_device: Any = None) -> Stream:
    return getattr(_TLS, "stream", None) or _CARD.main


@contextlib.contextmanager
def stream(st: Optional[Stream]):
    old = getattr(_TLS, "stream", None)
    if st is not None:
        _TLS.stream = st
    try:
        yield st
    finally:
        _TLS.stream = old


class Mem:
    """One block of memory: whose stream made it, and who had its bytes in hand."""

    __slots__ = ("ptr", "nbytes", "stream", "kind", "acc", "recorded", "where", "__weakref__")

    def __init__(self, ptr: int, nbytes: int, stream_: int, kind: str):
        self.ptr, self.nbytes, self.stream, self.kind = ptr, nbytes, stream_, kind
        self.acc: List[Tuple[int, int, bool, int, int, str]] = []
        self.recorded: Dict[int, int] = {}
        self.where = _where(3)

    def __del__(self) -> None:
        c = _CARD
        if c is not None and self.kind == "card":
            c.freed(self)


def _span(t: torch.Tensor) -> Tuple[int, int]:
    """The bytes of ``t`` in its block, from the first to behind the last."""
    if t.numel() == 0:
        return 0, 0
    it = t.element_size()
    a = t.storage_offset() * it
    return a, a + (sum((s - 1) * st for s, st in zip(t.shape, t.stride())) + 1) * it


class CardTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor, mem: Mem):
        r = torch.Tensor._make_wrapper_subclass(cls, data.shape, strides=data.stride(), storage_offset=data.storage_offset(), dtype=data.dtype, layout=data.layout, device=DEV, requires_grad=False)
        r._d, r._m = data, mem
        return r

    def __repr__(self) -> str:  # noqa: D105
        return f"CardTensor({tuple(self.shape)}, {self.dtype})"

    def data_ptr(self) -> int:
        return self._d.data_ptr()

    def is_pinned(self, *_a: Any) -> bool:
        return False

    def tolist(self) -> Any:
        return self.cpu().tolist()

    def numpy(self, *a: Any, **k: Any) -> Any:
        raise TypeError("can't convert cuda:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first.")

    def record_stream(self, st: Stream) -> None:
        _CARD.sync._ensure_stream_exists(st.cuda_stream)
        self._m.recorded[st.cuda_stream] = 1 << 62      # (the allocator records its event on ``st`` when the block is freed: whatever ``st`` got before that is covered)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        return _CARD.run(func, args, kwargs or {})


class Card(TorchDispatchMode):
    """The dispatch mode of one test. ``lag`` = how often an unfinished event answers "not yet" before it says yes; ``races`` = what was found (:meth:`check` raises)."""

    def __init__(self, lag: int = 0):
        super().__init__()
        from torch.cuda._sanitizer import StreamSynchronizations

        self.sync = StreamSynchronizations()
        self.seq, self.lag, self._asked = 0, int(lag), 0
        self.names: Dict[int, str] = {0: "default"}
        self.mems: Dict[int, "weakref.ref[Mem]"] = {}
        self.pinned: Dict[int, Mem] = {}
        self.held: List[torch.Tensor] = []
        self.races: List[str] = []
        self.hits: Dict[Any, int] = {}
        self.main: Any = None
        self.ops = 0
        self.lock = threading.RLock()

    # -- the clock ------------------------------------------------------------------------------------------------
    def answer(self, done) -> bool:
        """A question whether something is through. Yes = the host knows it from here on."""
        self._asked += 1
        if self.lag and self._asked % (self.lag + 1):
            return False
        done()
        return True

    def _ordered(self, stream_: int, seq: int, other: int) -> bool:
        if other == stream_:
            return True
        if stream_ == HOST:
            return self.sync.host_sync_state.get(other, -1) >= seq
        return True if other == HOST else self.sync.is_ordered_after(stream_, seq, other)

    def touch(self, mem: Mem, lo: int, hi: int, write: bool, stream_: Optional[int] = None, what: str = "") -> None:
        if hi <= lo:
            return
        st = current_stream().cuda_stream if stream_ is None else stream_
        where = f"{what} @ {_where(3)}"
        for a, b, w, s, q, wh in mem.acc:
            if a < hi and lo < b and (w or write) and not self._ordered(st, q, s):
                self._race(f"{'write' if write else 'read'} of bytes [{lo}, {hi}) of a {mem.kind} block of {mem.nbytes} on {self._name(st)} ({where}) is not ordered behind the "
                           f"{'write' if w else 'read'} of [{a}, {b}) on {self._name(s)} ({wh})", (what, where.split(" < ")[0], wh.split(" < ")[0], write, w))
        keep = [x for x in mem.acc if not (write and lo <= x[0] and x[1] <= hi)]
        mem.acc = (keep if len(keep) < 256 else keep[-255:]) + [(lo, hi, write, st, self.seq, where)]

    def _name(self, st: int) -> str:
        return "the host" if st == HOST else self.names.get(st, str(st))

    def _race(self, text: str, key: Any = None) -> None:
        """Each pair of code lines is named once, with the first bytes it was seen at; ``hits`` counts the rest."""
        key = key or text
        self.hits[key] = self.hits.get(key, 0) + 1
        if self.hits[key] == 1:
            self.races.append(text)

    def freed(self, mem: Mem) -> None:
        """The block goes back to its stream's pool: the next owner's work on that stream may start at once."""
        for a, b, w, s, q, wh in mem.acc:
            if s in (HOST, mem.stream) or mem.recorded.get(s, -1) >= q or self._ordered(mem.stream, q, s):
                continue
            self._race(f"a block of {mem.nbytes} bytes made on {self._name(mem.stream)} ({mem.where}) is freed while {self._name(s)} may still {'write' if w else 'read'} [{a}, {b}) of it ({wh}): "
                       "no record_stream, no wait")

    def check(self) -> None:
        if self.races:
            raise Race(f"{len(self.races)} race(s):\n" + "\n".join(self.races[:12]))

    # -- memory ----------------------------------------------------------------------------------------------------
    def _mem_of(self, d: torch.Tensor, kind: str = "card") -> Mem:
        p = d.untyped_storage().data_ptr()
        r = self.mems.get(p)
        m = r() if r is not None else None
        if m is None:
            m = Mem(p, d.untyped_storage().nbytes(), current_stream().cuda_stream, kind)
            self.mems[p] = weakref.ref(m)
        return m

    def card(self, t: torch.Tensor) -> CardTensor:
        """A test's own tensor on the card, complete before anything else runs."""
        d = t.detach().clone()
        return CardTensor(d, self._mem_of(d))

    def pin(self, t: torch.Tensor) -> torch.Tensor:
        """Host memory the card's copy engine reads by itself (asynchronously) from here on."""
        p = t.untyped_storage().data_ptr()
        if p not in self.pinned:
            self.pinned[p] = Mem(p, t.untyped_storage().nbytes(), HOST, "page-locked")
            self.held.append(t)                 # (its address stays taken, as torch's cache keeps a block a copy reads: another tensor at the same place would be taken for it)
        return t

    def _pin_mem(self, t: torch.Tensor) -> Optional[Mem]:
        return self.pinned.get(t.untyped_storage().data_ptr()) if type(t) is torch.Tensor and self.pinned else None

    # -- the operations ----------------------------------------------------------------------------------------------
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return self.run(func, args, kwargs or {})

    def run(self, func, args, kwargs):
        with self.lock:
            return self._run(func, args, kwargs)

    def _run(self, func, args, kwargs):
        name = func._schema.name
        flat = [x for x in pytree.tree_leaves((args, kwargs)) if isinstance(x, torch.Tensor)]
        on_card = any(isinstance(x, CardTensor) for x in flat)
        dev = kwargs.get("device")
        to_card = dev is not None and torch.device(dev).type == "cuda"
        if kwargs.get("pin_memory") and not to_card:
            k = dict(kwargs, pin_memory=False)
            return self.pin(func(*args, **k))
        if name == "aten::is_pinned":
            return not on_card and self._pin_mem(args[0]) is not None
        if name in ("aten::pin_memory", "aten::_pin_memory"):
            return self.pin(args[0].detach().clone())
        if not on_card and not to_card:
            for x in flat:                       # the host's own hands on page-locked memory
                m = self._pin_mem(x)
                if m is not None and m.acc:
                    self._touch_args(func, args, kwargs, host_only=True)
                    break
            return func(*args, **kwargs)
        self.seq += 1
        self.ops += 1
        cur = current_stream().cuda_stream
        self.sync.update_seq_num(cur, self.seq)
        if name in ("aten::_to_copy", "aten::to"):
            return self._to(func, args, kwargs, name)
        if name == "aten::copy_":
            self._copy(args[0], args[1], bool(args[2]) if len(args) > 2 else bool(kwargs.get("non_blocking", False)))
            return args[0]
        if name == "aten::_foreach_copy_":
            nb = bool(args[2]) if len(args) > 2 else bool(kwargs.get("non_blocking", False))
            for d, s in zip(args[0], args[1]):
                self._copy(d, s, nb)
            return None
        if name == "aten::record_stream":
            return args[0].record_stream(args[1])
        self._touch_args(func, args, kwargs)
        k = {a: (torch.device("cpu") if a == "device" else b) for a, b in kwargs.items() if a != "pin_memory"}
        un = lambda x: x._d if isinstance(x, CardTensor) else x  # noqa: E731
        out = func(*pytree.tree_map(un, args), **pytree.tree_map(un, k))
        if name in _WAITS:
            current_stream().synchronize()
        if name == "aten::_local_scalar_dense" or name == "aten::equal":
            return out
        by_ptr = {id(x._d): x for x in flat if isinstance(x, CardTensor)}

        def wrap(x):
            if not isinstance(x, torch.Tensor) or isinstance(x, CardTensor):
                return x
            if id(x) in by_ptr:                 # an in-place operation hands its own argument back
                return by_ptr[id(x)]
            m = self._mem_of(x)
            r = CardTensor(x, m)
            if not self._is_view(func):
                a, b = _span(x)
                self.touch(m, a, b, True, cur, name)
            return r

        return pytree.tree_map(wrap, out)

    @staticmethod
    def _is_view(func) -> bool:
        r = func._schema.returns
        return bool(r) and r[0].alias_info is not None and not r[0].alias_info.is_write

    def _touch_args(self, func, args, kwargs, host_only: bool = False) -> None:
        sch = func._schema
        pairs = list(zip(sch.arguments[: len(args)], args)) + [(a, kwargs[a.name]) for a in sch.arguments[len(args):] if a.name in kwargs]
        for a, v in pairs:
            w = a.alias_info is not None and a.alias_info.is_write
            if a.alias_info is not None and not w:
                continue                        # a view: nothing is read
            for x in pytree.tree_leaves(v):
                if isinstance(x, CardTensor):
                    self.touch(x._m, *_span(x._d), w, None, sch.name)
                elif isinstance(x, torch.Tensor):
                    m = self._pin_mem(x)
                    if m is not None:
                        self.touch(m, *_span(x), w, HOST if host_only or not any(isinstance(y, CardTensor) for y in pytree.tree_leaves((args, kwargs))) else None, sch.name)

    def _copy(self, d: torch.Tensor, s: torch.Tensor, nb: bool) -> None:
        cur = current_stream().cuda_stream
        dc, sc = isinstance(d, CardTensor), isinstance(s, CardTensor)
        for x, w in ((s, False), (d, True)):
            if isinstance(x, CardTensor):
                self.touch(x._m, *_span(x._d), w, cur, "copy_")
            else:
                m = self._pin_mem(x)
                if m is not None:
                    self.touch(m, *_span(x), w, cur, "copy_")
        (d._d if dc else d).copy_(s._d if sc else s)
        host = d if not dc else (s if not sc else None)
        if host is not None and (not nb or self._pin_mem(host) is None) and (not dc or not nb):
            current_stream().synchronize()      # torch waits for the stream where the copy is blocking, or its host side is not page-locked (card -> host)

    def _to(self, func, args, kwargs, name):
        s = args[0]
        dev = kwargs.get("device")
        want = torch.device(dev) if dev is not None else s.device
        nb = bool(kwargs.get("non_blocking", False))
        dt = kwargs.get("dtype") or s.dtype
        if want.type == "cuda":
            d = torch.empty_like(s._d if isinstance(s, CardTensor) else s, dtype=dt)
            r = CardTensor(d, self._mem_of(d))
            self._copy(r, s, nb)
            return r
        d = torch.empty_like(s._d, dtype=dt)
        self._copy(d, s, nb)
        return d


@contextlib.contextmanager
def card(monkeypatch, lag: int = 0):
    """``with card(monkeypatch) as c:`` -- the card for this block; ``c.check()`` names the races."""
    global _CARD
    import gc

    gc.collect()
    torch._C._ensureCUDADeviceGuardSet()          # (torch's own fake tensors do this on a machine without a card: the device guard asks no driver)
    c = _CARD = Card(lag)
    c.main = Stream(name="the compute stream")
    real_empty = torch.empty
    cu = torch.cuda
    patch = {
        "_lazy_init": lambda: None, "is_available": lambda: True, "is_initialized": lambda: True, "device_count": lambda: 1, "current_device": lambda: 0, "Stream": Stream, "Event": Event,
        "current_stream": current_stream, "stream": stream, "StreamContext": stream, "default_stream": lambda _d=None: c.main, "synchronize": lambda _d=None: c.sync.sync_all_streams(),
        "is_current_stream_capturing": lambda: False, "empty_cache": lambda: None, "memory_allocated": lambda _d=None: 0, "memory_reserved": lambda _d=None: 0, "max_memory_allocated": lambda _d=None: 0,
        "max_memory_reserved": lambda _d=None: 0, "reset_peak_memory_stats": lambda _d=None: None, "mem_get_info": lambda _d=None: (24 << 30, 32 << 30), "memory_stats": lambda _d=None: {},
        "get_device_properties": lambda _d=None: SimpleNamespace(total_memory=32 << 30, name="a card for tests", major=12, minor=0, multi_processor_count=1),
        "set_stream": lambda st: setattr(_TLS, "stream", st),
    }
    for k, v in patch.items():
        monkeypatch.setattr(cu, k, v, raising=False)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *_a, **_k: c.pin(self.detach().clone()), raising=False)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self, *_a, **_k: c._pin_mem(self) is not None, raising=False)

    @functools.wraps(real_empty)
    def _factory(fn):
        def f(*a, **k):
            if k.get("pin_memory") and (k.get("device") is None or torch.device(k["device"]).type == "cpu"):
                k.pop("pin_memory")
                return c.pin(fn(*a, **k))
            return fn(*a, **k)

        return f

    for n in ("empty", "zeros", "ones", "full", "tensor", "arange"):
        monkeypatch.setattr(torch, n, _factory(getattr(torch, n)))
    try:
        with c:
            yield c
    finally:
        _TLS.stream = None
        _CARD = None
