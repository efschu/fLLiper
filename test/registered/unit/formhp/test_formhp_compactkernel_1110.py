# SPDX-License-Identifier: Apache-2.0
"""formhp-compactkernel-1110 (CPU only): a compact put kernel that cannot be LAUNCHED never kills the scheduler.

Befund (7xc4g 201757, 'Scheduler hit an exception'): moe_forward -> _window_body -> place_until -> _put_one -> place_request_chunk -> _place_compact ->
formhp_prefill_compact.launch_compact_put -> triton jit run -> 'TypeError: function takes exactly 49 arguments (30 given)': triton's launcher bound to the kernel expected 49
arguments, the kernel has 12 runtime + 5 constexpr parameters (30 = the 13 launch words + 17). formhp_prefill_compact.py is identical in 7xc4d / 7xc4e / 7xc4g / 7xc5g (md5 45b7a517);
7xc4e ran it 1.5 h -- so the launcher came from an outside source (a stale / shared cache entry or a racing compile), not from this file.
Pinned: the launch failure becomes CompactKernelFailed (nothing ran), the exchange sends the chunk the host-read way (byte-identical totals), the kernel object is dropped and re-created,
three failures switch the kernel off for the process, the failure is named with triton version / cache dir / parameter count, two threads build the kernel once, a pre-check error is
no launch failure.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pfcompact_1106 as pt  # noqa: E402
from flliper.srt.layers.moe import formhp_exchange as fx  # noqa: E402
from flliper.srt.layers.moe import formhp_prefill_compact as pc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean():
    pc.KERNEL_FAIL["n"] = 0
    old = pc._KERNEL
    pc._KERNEL = None
    yield
    pc.KERNEL_FAIL["n"] = 0
    pc._KERNEL = old


class _BadLauncher:
    """What triton's JIT object does in 7xc4g: indexing by the grid gives a launcher that refuses the call with the arity of ANOTHER kernel."""

    arg_names = tuple("abcdefghijklmnopq")

    def __getitem__(self, grid):
        def launch(*a, **kw):
            raise TypeError("function takes exactly 49 arguments (30 given)")

        return launch


def _bad_world(monkeypatch):
    monkeypatch.setattr(pc, "_kernel", lambda: _BadLauncher())
    monkeypatch.setattr(fx.FormhpExchangeV2, "_compact_slot", lambda self, peer, slot, dev: torch.zeros(1 << 20, dtype=torch.uint8))
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: self)       # no CUDA here: the pinned ring of the kernel path is an ordinary tensor


def test_a_launch_failure_becomes_compact_kernel_failed_and_names_the_cause(monkeypatch, caplog):
    monkeypatch.setattr(pc, "_kernel", lambda: _BadLauncher())
    slot = torch.zeros(1 << 16, dtype=torch.uint8)
    h = torch.zeros(4, 16, dtype=torch.bfloat16)
    ids = torch.zeros(4, 2, dtype=torch.int32)
    w = torch.zeros(4, 2, dtype=torch.float32)
    with caplog.at_level(logging.WARNING):
        with pytest.raises(pc.CompactKernelFailed, match="49 arguments"):
            pc.launch_compact_put(slot, (1, 0, 1), h, ids, w, torch.zeros(4, dtype=torch.int64), torch.tensor([4], dtype=torch.int32))
    assert issubclass(pc.CompactKernelFailed, pc.FormhpCompactError)
    assert pc.KERNEL_FAIL["n"] == 1 and not pc.kernel_off()
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "put kernel launch FAILED" in msg and "triton " in msg and "TRITON_CACHE_DIR" in msg and "failure 1 of 3" in msg


def test_a_pre_check_error_is_no_launch_failure():
    slot = torch.zeros(8, dtype=torch.uint8)                                  # too small for 4 rows
    h = torch.zeros(4, 16, dtype=torch.bfloat16)
    with pytest.raises(pc.FormhpCompactError) as e:
        pc.launch_compact_put(slot, (1, 0, 1), h, torch.zeros(4, 2, dtype=torch.int32), torch.zeros(4, 2), torch.zeros(4, dtype=torch.int64), torch.tensor([4], dtype=torch.int32))
    assert not isinstance(e.value, pc.CompactKernelFailed) and pc.KERNEL_FAIL["n"] == 0


def test_the_failed_kernel_is_dropped_and_three_failures_switch_it_off(monkeypatch):
    pc._KERNEL = object()
    for i in range(3):
        assert not pc.kernel_off()
        pc._note_kernel_failure(TypeError("x"))
    assert pc._KERNEL is None and pc.kernel_off()


def test_a_whole_prefill_round_with_a_dead_kernel_is_byte_identical_to_the_dense_round(monkeypatch, caplog):
    _bad_world(monkeypatch)
    tmap = pt._tier_map4()
    geo = pt._geo()
    arenas = pt._arenas(tmap)
    with caplog.at_level(logging.WARNING):
        comp, _rows, hx = pt._run_round(geo, tmap, arenas, compact=True, pull=False, mode="random")   # asserts total == the dense reference per layer inside
    dense, _rd, _h = pt._run_round(geo, tmap, arenas, compact=False, pull=False, mode="random")
    for layer in dense:
        assert torch.equal(dense[layer].view(torch.int32), comp[layer].view(torch.int32)), f"layer {layer} not byte-identical"
    st = hx.compact_stats
    assert st.kernel_puts == 0 and st.kernel_fallbacks == 3     # 3 failed launches, then the kernel is off and the sync path serves (sync_puts counts CUDA tensors only)
    assert pc.kernel_off() and "kernel_fallbacks=3" in st.line()
    assert any("KERNEL OFF for this process" in r.getMessage() for r in caplog.records)


def test_two_threads_build_the_kernel_once(monkeypatch):
    calls = []

    def slow_build():
        calls.append(1)
        time.sleep(0.05)
        pc._KERNEL = object()
        return pc._KERNEL

    monkeypatch.setattr(pc, "_build_kernel", slow_build)
    out = []
    ts = [threading.Thread(target=lambda: out.append(pc._kernel())) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(calls) == 1 and len({id(o) for o in out}) == 1
