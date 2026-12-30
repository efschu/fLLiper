# SPDX-License-Identifier: Apache-2.0
"""Host-sync guard for the captured Form B window (formhp-v-1025).

A CUDA graph cannot contain a host read: ``.item()``, ``.cpu()``, ``.tolist()``, ``.numpy()``, ``bool()/int()/float()`` of a
tensor, a stream / event / device synchronize all either fail in capture (``cudaErrorStreamCaptureUnsupported``) or, worse, are
silently executed ONCE at capture time and baked as a constant. :class:`HostSyncGuard` is the instrument that proves a code path
performs none: it wraps the Python entry points of every such read for the span of the ``with`` block and counts (or raises on)
each call.

Two scopes keep the proof honest instead of blanket:

* the CODE UNDER TEST runs inside the guard -- every host read there is a violation;
* a :func:`kernel_scope` is the body of an EMULATED kernel (the CPU twin of a CUDA kernel in
  ``formhp_graph_window.ReferenceGraphBackend``): on a GPU that body is device code, so a read inside it is not a host sync.
  Reads inside a kernel scope are counted separately (``kernel_reads``) so a test can see the emulation did real work.

On the GPU the same guard wraps the smoke script's capture + replay region.
"""

from __future__ import annotations

import contextlib
import threading
from typing import Any, Dict, List, Optional

import torch

__all__ = ["HostSyncGuard", "HostSyncViolation", "kernel_scope", "in_kernel_scope", "as_device_kernel"]


class HostSyncViolation(RuntimeError):
    """A host read / synchronize happened inside a region that must be graph-capturable."""


_TLS = threading.local()


def in_kernel_scope() -> bool:
    return getattr(_TLS, "depth", 0) > 0


@contextlib.contextmanager
def kernel_scope():
    """Body of an emulated device kernel: host reads here are device-side work, not a host sync."""
    _TLS.depth = getattr(_TLS, "depth", 0) + 1
    try:
        yield
    finally:
        _TLS.depth -= 1


def as_device_kernel(fn):
    """Wrap a CPU reference of a DEVICE op (the Marlin tier call, an emulated expert) so the guard treats its body as device code."""

    def wrapped(*a, **k):
        with kernel_scope():
            return fn(*a, **k)

    wrapped.__wrapped__ = fn  # type: ignore[attr-defined]
    return wrapped


_TENSOR_METHODS = ("item", "tolist", "numpy", "cpu", "__bool__", "__int__", "__float__", "__index__", "__array__")
_STREAM_METHODS = (("torch.cuda", "synchronize"),)


class HostSyncGuard:
    """``with HostSyncGuard() as g: ...`` -- ``g.violations`` lists ``(what, where)`` of every host read outside a kernel scope;
    ``raise_on_violation=True`` (default False: counting is more useful in a test that wants the full list) raises at the first.
    Only ONE guard may be active at a time (it patches class attributes)."""

    _active: Optional["HostSyncGuard"] = None

    def __init__(self, raise_on_violation: bool = False, only_thread: Optional[int] = None):
        self.raise_on_violation = raise_on_violation
        self.only_thread = threading.get_ident() if only_thread is None else only_thread
        self.violations: List[tuple] = []
        self.kernel_reads = 0
        self._saved: List[tuple] = []

    # -- patch machinery -------------------------------------------------------------------------------------
    def _hit(self, what: str) -> None:
        if threading.get_ident() != self.only_thread:
            return  # a peer / poller thread of the test world is not the code under test
        if in_kernel_scope():
            self.kernel_reads += 1
            return
        import traceback

        frames = traceback.extract_stack(limit=8)[:-2]
        where = " <- ".join(f"{f.name}:{f.lineno}" for f in reversed(frames[-4:]))
        self.violations.append((what, where))
        if self.raise_on_violation:
            raise HostSyncViolation(f"host read {what} inside a graph-capturable region ({where})")

    def _patch(self, owner: Any, name: str, label: str) -> None:
        orig = getattr(owner, name, None)
        if orig is None:
            return

        def wrapped(*a, _orig=orig, _label=label, **k):
            self._hit(_label)
            return _orig(*a, **k)

        self._saved.append((owner, name, orig))
        try:
            setattr(owner, name, wrapped)
        except (TypeError, AttributeError):  # pragma: no cover - builtin type refusing the patch
            self._saved.pop()

    def __enter__(self) -> "HostSyncGuard":
        if HostSyncGuard._active is not None:
            raise RuntimeError("a HostSyncGuard is already active")
        HostSyncGuard._active = self
        for m in _TENSOR_METHODS:
            self._patch(torch.Tensor, m, f"Tensor.{m}")
        self._patch(torch.cuda, "synchronize", "torch.cuda.synchronize")
        for cls_name in ("Stream", "Event"):
            cls = getattr(torch.cuda, cls_name, None)
            if cls is not None:
                self._patch(cls, "synchronize", f"torch.cuda.{cls_name}.synchronize")
        return self

    def __exit__(self, *exc) -> None:
        for owner, name, orig in reversed(self._saved):
            setattr(owner, name, orig)
        self._saved.clear()
        HostSyncGuard._active = None

    # -- reporting --------------------------------------------------------------------------------------------
    def summary(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for what, _ in self.violations:
            out[what] = out.get(what, 0) + 1
        return out
