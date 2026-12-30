"""The paged allocator never launches its Triton kernel on a free list too short for the request.

THE CRASH. formb230ap2 TP0 2026-11-03 (D.log ..._1103_022210, d279c394b): "Starting GPU coredump
generation" then SIGABRT; the Python stack stood in torch.unique (allocator/paged.py free) under
_evict_past_confiscation -- the first synchronizing call AFTER the fault, not the fault. The coredump
gpucore.771 names the faulting kernel: alloc_extend_kernel<<<(1,1,1),(128,1,1)>>>, errorpc +3728 =
``LDG.E.64`` from free_page_ptr, base register UR4:UR5 = 0x0, seq_len 168556 / pre_len 168384 (= rid
e9d2d17f, start=168384 end=168556 in the log). gpucore.715 (formb205, 2026-10-30 14:01, "full_available_size=0")
is the same instruction with the same NULL base: a standing defect, not one of the 1103 commits.

THE MECHANISM. An exhausted free list is a zero-numel tensor, and torch reports data_ptr() == 0 for every
zero-numel tensor (also for a slice of a live storage). alloc_extend/alloc_decode launched the kernel FIRST and
compared num_new_pages with len(free_pages) only afterwards, so a refused allocation still ran a kernel that read
free_page_ptr[0..] = address 0. The pins below use a recording kernel stub, so they run without an accelerator.
"""

import unittest

import torch

from flliper.srt.mem_cache.allocator import paged as paged_mod
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator

PAGE = 64
SIZE = PAGE * 8


class _RecordingKernel:
    """Stands in for a @triton.jit kernel: ``kernel[grid](*args)`` records the free_page_ptr argument."""

    def __init__(self, free_arg_index):
        self.free_arg_index = free_arg_index
        self.launches = []

    def __getitem__(self, grid):
        def _launch(*args):
            free = args[self.free_arg_index]
            self.launches.append((free.numel(), free.data_ptr()))

        return _launch


class _KernelStubbed(unittest.TestCase):
    def setUp(self):
        self._orig = (paged_mod.alloc_extend_kernel, paged_mod.alloc_decode_kernel)
        self.extend_kernel = _RecordingKernel(free_arg_index=3)
        self.decode_kernel = _RecordingKernel(free_arg_index=2)
        paged_mod.alloc_extend_kernel = self.extend_kernel
        paged_mod.alloc_decode_kernel = self.decode_kernel
        self.allocator = PagedTokenToKVPoolAllocator(
            size=SIZE,
            page_size=PAGE,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )

    def tearDown(self):
        paged_mod.alloc_extend_kernel, paged_mod.alloc_decode_kernel = self._orig

    def _extend(self, pre_len, seq_len):
        pre = torch.tensor([pre_len], dtype=torch.int64)
        seq = torch.tensor([seq_len], dtype=torch.int64)
        last_loc = torch.tensor([pre_len - 1], dtype=torch.int64)
        return self.allocator.alloc_extend(pre, pre, seq, seq, last_loc, seq_len - pre_len)

    def _decode(self, seq_len):
        seq = torch.tensor([seq_len], dtype=torch.int64)
        last_loc = torch.tensor([seq_len - 2], dtype=torch.int64)
        return self.allocator.alloc_decode(seq, seq, last_loc)


class TestEmptyFreeListIsANullPointer(unittest.TestCase):
    def test_00_zero_numel_slice_has_null_data_ptr(self):
        # The torch fact the crash rests on: the exhausted list hands the kernel address 0.
        pages = torch.arange(1, 9, dtype=torch.int64)
        self.assertNotEqual(pages.data_ptr(), 0)
        self.assertEqual(pages[8:].data_ptr(), 0)


class TestExtendChecksBeforeLaunch(_KernelStubbed):
    def test_01_exhausted_list_refuses_without_launch(self):
        # gpucore.771 shape: pre_len page-aligned, 172 tokens = 2 full pages + a partial one, no free page.
        self.allocator.free_pages = self.allocator.free_pages[len(self.allocator.free_pages):]
        self.assertEqual(self.allocator.free_pages.data_ptr(), 0)
        self.assertIsNone(self._extend(168384, 168556))
        self.assertEqual(self.extend_kernel.launches, [], "kernel launched on a NULL free_page_ptr")

    def test_02_short_list_refuses_without_launch(self):
        # One free page for a three-page request: the kernel would read past the list.
        self.allocator.free_pages = self.allocator.free_pages[-1:]
        self.assertIsNone(self._extend(168384, 168556))
        self.assertEqual(self.extend_kernel.launches, [])
        self.assertEqual(len(self.allocator.free_pages), 1, "a refusal must not consume pages")

    def test_03_enough_pages_launch_once_and_consume(self):
        before = len(self.allocator.free_pages)
        out = self._extend(168384, 168556)
        self.assertIsNotNone(out)
        self.assertEqual(len(self.extend_kernel.launches), 1)
        self.assertEqual(self.extend_kernel.launches[0][0], before)
        self.assertEqual(len(self.allocator.free_pages), before - 3)

    def test_04_no_new_page_needs_no_free_page(self):
        # Tail inside the old partial page: zero new pages, allowed on an empty list.
        self.allocator.free_pages = self.allocator.free_pages[:0]
        out = self._extend(100, 120)
        self.assertIsNotNone(out)
        self.assertEqual(len(self.extend_kernel.launches), 1)


class TestDecodeChecksBeforeLaunch(_KernelStubbed):
    def test_05_exhausted_list_refuses_without_launch(self):
        self.allocator.free_pages = self.allocator.free_pages[:0]
        # seq_len % PAGE == 1: the decode token opens a new page.
        self.assertIsNone(self._decode(PAGE * 10 + 1))
        self.assertEqual(self.decode_kernel.launches, [], "kernel launched on a NULL free_page_ptr")

    def test_06_tail_page_decode_still_runs_on_empty_list(self):
        self.allocator.free_pages = self.allocator.free_pages[:0]
        self.assertIsNotNone(self._decode(PAGE * 10 + 5))
        self.assertEqual(len(self.decode_kernel.launches), 1)


if __name__ == "__main__":
    unittest.main()
