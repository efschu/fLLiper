# SPDX-License-Identifier: Apache-2.0
"""formhp-pinnedbudget-1102 (host RAM only warns): pins that the pinned-host budget never REFUSES or SHRINKS an allocation.
Review hint of the host-RAM sweep: FLLIPER_PINNED_HOST_RESERVE_GIB (profile: 2). It cannot: every pinned pool
(HiCache host pools, the read-buffer ring, weight-exchange images, kv-session spill) goes through ``check_and_register_pinned_post``, which
prints ``HOST-RAM-WARN PINNED ...``, registers the post and lets the real cudaHostAlloc / mmap decide. 230t: 0 HOST-RAM-WARN, 0
over-commit lines. These tests make the contract regress loudly."""

from __future__ import annotations

import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.mem_cache import pinned_host_budget as phb
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

GB = 10 ** 9


@pytest.fixture(autouse=True)
def _clean():
    phb.clear_registered_posts()
    yield
    phb.clear_registered_posts()


def test_an_overcommit_warns_registers_and_never_raises(monkeypatch, caplog):
    # 4 GB available, the profile's 2 GiB reserve: a 6 GB post cannot fit -- and is still admitted
    monkeypatch.setenv("FLLIPER_PINNED_HOST_RESERVE_GIB", "2")
    monkeypatch.setattr(phb, "pinned_host_memory_bytes", lambda: (64 * GB, 4 * GB))
    with caplog.at_level(logging.WARNING):
        phb.check_and_register_pinned_post("HiCache read buffers", "--hicache-size", 6 * GB)
    assert any(phb.HOST_WARN_MARKER in r.getMessage() and "WARNING ONLY" in r.getMessage() for r in caplog.records)
    assert [p.name for p in phb.registered_posts()] == ["HiCache read buffers"]  # registered: the next post is still priced


def test_the_read_buffer_ring_is_built_beyond_the_budget(monkeypatch, caplog):
    from flliper.srt.mem_cache.read_buffer_pool import ReadBufferPool

    monkeypatch.setenv("FLLIPER_PINNED_HOST_RESERVE_GIB", "2")
    monkeypatch.setattr(phb, "pinned_host_memory_bytes", lambda: (64 * GB, 1 * GB))
    with caplog.at_level(logging.WARNING):
        pool = ReadBufferPool(name="rbp", flag="--hicache-size", capacity=4, page_bytes=int(1.0 * GB), factory=lambda: object())
    assert pool.available == 4  # every slot exists: nothing was shrunk
    assert any(phb.HOST_WARN_MARKER in r.getMessage() for r in caplog.records)


def test_an_unknown_host_figure_is_no_guard():
    import unittest.mock as um

    with um.patch.object(phb, "pinned_host_memory_bytes", return_value=(None, None)):
        phb.check_and_register_pinned_post("x", "--x", 100 * GB)
    assert [p.name for p in phb.registered_posts()] == ["x"]


def test_the_pure_verdict_still_names_the_overcommit():
    # the function stays (the warning prints it); only the callers never raise it
    msg = phb.joint_pinned_host_error([phb.PinnedHostPost("a", "--a", 6 * GB)], 64 * GB, 4 * GB, reserve_bytes=2 * GB)
    assert msg is not None and "over-committed" in msg
