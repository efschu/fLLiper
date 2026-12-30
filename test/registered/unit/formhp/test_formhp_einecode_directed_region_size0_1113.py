# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode open item 3(c) (13.11.2026): does ``barlink_user_region.open_directed_region`` run through for a rank with ``sizes[rank] == 0`` without CUDA work?

Before the fix: NO. Step 1 of the function (barlink_user_region.py:~709-712) let EVERY rank -- the size-0 ones too -- ``vmm_alloc`` a one-granule dummy, ``memset_d8`` it and export it as a dma-buf
(``cuda.dmabuf_fd``), because the fd exchange wants one fd per rank. On a V100 member the 580 module's export is a stub (kernel-v-barlink/nvidia/nv-dmabuf.c:27-32 NV_ERR_NOT_SUPPORTED), the collective
vote failed for every rank and the host -> 3080 landing zones (the "formhp-exchange" region of select_exchange_link, sizes [0, W, W, 0, 0] in a world of 5) were lost with it.
Now ``_own_export``: an owner does what it did; a size-0 rank takes a placeholder fd and touches no CUDA API. The fd is only ever closed (the table of a size-0 rank is never bound).
Mutant: the old dummy export for size 0.
"""
from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from flliper.srt.distributed.device_communicators import barlink_user_region as ur  # noqa: E402


class FakeCuda:
    def __init__(self, fail_export=False):
        self.calls = []
        self.fail_export = fail_export

    def vmm_alloc(self, ordinal, size):
        self.calls.append(("vmm_alloc", ordinal, size))
        return (0x1000, 77, size, 5)

    def memset_d8(self, ptr, val, n):
        self.calls.append(("memset", ptr, n))

    def dmabuf_fd(self, ptr, handle, size, ordinal):
        self.calls.append(("dmabuf_fd", ptr, size))
        if self.fail_export:
            raise RuntimeError("NV_ESC_EXPORT_TO_DMABUF_FD status=0x00000056")
        r, w = os.pipe()
        os.close(w)
        return r, [], "NV_ESC_EXPORT_TO_DMABUF_FD"


def test_a_size_zero_rank_touches_no_cuda_api_even_where_the_export_is_a_stub():
    cuda = FakeCuda(fail_export=True)
    own, fd, hold = ur._own_export(cuda, 0, 0)
    try:
        assert cuda.calls == [] and own == (0, 0, 0) and hold == [] and fd >= 0 and os.fstat(fd)
    finally:
        os.close(fd)


def test_an_owner_allocates_zeroes_and_exports_as_before():
    cuda = FakeCuda()
    own, fd, hold = ur._own_export(cuda, 1, 4 << 20)
    try:
        assert [c[0] for c in cuda.calls] == ["vmm_alloc", "memset", "dmabuf_fd"] and cuda.calls[0] == ("vmm_alloc", 1, 4 << 20)
        assert own == (0x1000, 77, 4 << 20, 5) and hold == []
    finally:
        os.close(fd)


def test_an_owner_whose_export_fails_still_raises_so_the_group_vote_names_it():
    with pytest.raises(RuntimeError, match="status=0x00000056"):
        ur._own_export(FakeCuda(fail_export=True), 0, 1 << 20)


def test_open_directed_region_uses_the_helper_and_no_dummy_allocation_remains():
    src = open(ur.__file__).read()
    a = src.index("def open_directed_region(")
    seg = src[a:src.index("\ndef _own_export(", a)]
    assert "own, fd, hold = _own_export(cuda, ordinal, sizes[rank])" in seg
    assert "max(sizes[rank], 1)" not in seg and "cuda.vmm_alloc(" not in seg, "the one-granule dummy of a size-0 rank is gone from the collective"


def test_the_placeholder_fd_travels_the_fd_exchange_and_closes_like_any_other(tmp_path):
    # _free_parts closes the own fd and every foreign one; a /dev/null fd is an ordinary fd for both
    own, fd, hold = ur._own_export(FakeCuda(), 0, 0)
    ur._free_parts(None, own, fd, [[fd]])
    with pytest.raises(OSError):
        os.fstat(fd)
