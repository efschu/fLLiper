# SPDX-License-Identifier: Apache-2.0
"""formhp-208fix-1027: the 3080s' 208 'resource already mapped' (formb64/65/67/68 .. formb99).

Root cause: in push mode (``to_host_path=push_bar1_write``) no exchange transport routed through the host-staged windows any
more, so the only owner of the window file (``torch.from_file`` MAP_SHARED, ``cudaHostRegister``ed) was the ExchangeLink -- a
local of ``construct_for_model_runner``, whose result ``ModelRunner._run_formhp_construct`` dropped. Returning from the
construction munmapped the ~246 MiB file under a live registration; the kernel handed that VA to the driver's next reservation
and the 3080s' first fresh 32 MiB cudaMalloc answered 208 (FORMHP-208-FIRST between 'after the runtime install' and
'init_cuda_graphs: after _run_formhp_construct').

Pinned here (CPU only, fake regions / fake cudart): every push transport owns the window file after the link is gone; a
SharedWindows that loses its last owner unregisters BEFORE its mapping is released (and names the orphan); close() detaches
that; the construction keeps link + parts and the runner keeps the parts.
"""

from __future__ import annotations

import ast
import gc
import logging
import os
import sys
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.layers.moe import formhp_transport as ft
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import test_formhp_push_1026 as push  # noqa: E402

_SRT = os.path.join(os.path.dirname(ft.__file__), "..", "..")


def _windows_of(link) -> "ft.SharedWindows":
    sw = link.closers[0].__self__  # closers = (sw.close, region.close, up_region.close)
    assert isinstance(sw, ft.SharedWindows)
    return sw


def test_push_transport_owns_the_window_file_after_the_link_is_gone(tmp_path):
    reg, up = {}, {}
    links, _lines = push.select_push(tmp_path, reg, up)
    assert all(l.push for l in links)
    refs = [weakref.ref(_windows_of(l)) for l in links]
    transports = [links[r].make(r) for r in range(3)]
    del links, _lines
    gc.collect()
    # before the fix: refs[r]() is None here on every rank -- the window file was munmapped with the link
    assert all(r() is not None for r in refs), "a push transport let go of the registered window file"
    for r, t in enumerate(transports):
        assert any(isinstance(k, ft.SharedWindows) for k in t.keep), f"rank {r}: transport keeps no window file"


def test_non_push_routes_still_keep_the_windows_through_the_staged_route(tmp_path):
    reg, up = {}, {}
    links, _ = push.select_push(tmp_path, reg, up, behaviour="none")  # push refused -> pull
    assert all(not l.push and l.pull for l in links)
    refs = [weakref.ref(_windows_of(l)) for l in links]
    transports = [links[r].make(r) for r in range(3)]
    del links
    gc.collect()
    assert all(r() is not None for r in refs)
    assert transports[0].keep == () and transports[1].keep == ()


class _FakeRt:
    """Records register / unregister; ``alive`` reports whether the mapping's tensor still exists at unregister time."""

    def __init__(self):
        self.calls = []
        self.alive = None

    def cudaHostRegister(self, ptr, n, flags):
        self.calls.append(("reg", int(ptr), int(n)))
        return 0

    def cudaHostUnregister(self, ptr):
        self.calls.append(("unreg", int(ptr), self.alive() if self.alive else None))
        return 0


def _pinned_windows(tmp_path, rt):
    layout = ft.window_layout(4 * ft.CHECK_SLOT_BYTES, 2)
    path = str(tmp_path / "formhp-xchg-test")
    with open(path, "wb") as f:
        f.truncate(layout.total)
    tensor = torch.from_file(path, shared=True, size=layout.total, dtype=torch.uint8)
    assert ft.register_host_range(tensor.data_ptr(), layout.total, cudart=rt)
    return layout, tensor, path


def test_an_orphaned_pinned_window_unregisters_before_its_mapping_goes(tmp_path, monkeypatch, caplog):
    rt = _FakeRt()
    monkeypatch.setattr(torch.cuda, "cudart", lambda: rt)
    layout, tensor, path = _pinned_windows(tmp_path, rt)
    ptr = tensor.data_ptr()
    tref = weakref.ref(tensor)
    rt.alive = lambda: tref() is not None
    sw = ft.SharedWindows(layout, tensor, True, path)
    del tensor
    with caplog.at_level(logging.ERROR, logger=ft.logger.name):
        del sw
        gc.collect()
    # the unregister ran while the mapping (the tensor) was still alive, and only then was it released
    assert ("unreg", ptr, True) in rt.calls
    assert tref() is None
    assert ptr not in ft._REGISTERED
    assert any(ft.PIN_ORPHAN_MARK in r.getMessage() for r in caplog.records)


def test_close_detaches_the_finalizer(tmp_path, monkeypatch, caplog):
    rt = _FakeRt()
    monkeypatch.setattr(torch.cuda, "cudart", lambda: rt)
    layout, tensor, path = _pinned_windows(tmp_path, rt)
    ptr = tensor.data_ptr()
    sw = ft.SharedWindows(layout, tensor, True, path)
    del tensor
    sw.close()
    with caplog.at_level(logging.ERROR, logger=ft.logger.name):
        del sw
        gc.collect()
    assert [c[0] for c in rt.calls if c[1] == ptr] == ["reg", "unreg"]
    assert not any(ft.PIN_ORPHAN_MARK in r.getMessage() for r in caplog.records)


def test_an_unpinned_window_has_no_finalizer(tmp_path):
    layout = ft.window_layout(4 * ft.CHECK_SLOT_BYTES, 2)
    sw = ft.SharedWindows(layout, torch.zeros(layout.total, dtype=torch.uint8), False, "")
    assert sw._fin is None
    sw.close()


def _func(path: str, name: str) -> ast.FunctionDef:
    tree = ast.parse(open(path).read())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not in {path}")


def test_the_runner_keeps_the_constructed_parts():
    fn = _func(os.path.join(_SRT, "model_executor", "model_runner.py"), "_run_formhp_construct")
    kept = [n for n in ast.walk(fn) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
            and getattr(n.value.func, "id", "") == "construct_for_model_runner"]
    assert kept, "ModelRunner._run_formhp_construct drops construct_for_model_runner's parts again"


def test_the_construction_hands_link_and_registered_owners_to_the_parts():
    from flliper.srt import formhp_construct as fc

    src = ast.unparse(_func(fc.__file__, "construct_for_model_runner"))
    assert "parts.link = link" in src and "parts.keep = " in src and "set_rank_parts(parts)" in src
    assert {"link", "keep"} <= set(fc.RankParts.__dataclass_fields__)
    fc.set_rank_parts(None)
    assert fc.get_rank_parts() is None
