"""Unit tests for HostKVCache alloc/free bookkeeping (double-alloc / double-free detection)."""

import unittest

import torch

from flliper.srt.mem_cache.memory_pool import MHATokenToKVPool
from flliper.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestHostKVCache(CustomTestCase):
    def setUp(self):
        self.page_size = 2
        # Small device pool is enough to construct the host pool.
        self.device_pool = MHATokenToKVPool(
            size=self.page_size * 2,
            page_size=self.page_size,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        self.host_pool = MHATokenToKVPoolHost(
            device_pool=self.device_pool,
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=self.page_size,
            layout="layer_first",
            pin_memory=False,
            device="cpu",
            allocator_type="default",
        )

    def test_double_alloc(self):
        indices = self.host_pool.alloc(4)
        self.assertEqual(len(indices), 4)
        # Mimic bookkeeping corruption: push an already-used slot back to the
        # head of free_slots so the next alloc would hand out an in-use slot.
        leak = torch.tensor([int(indices[0])])
        self.host_pool.free_slots = torch.cat([leak, self.host_pool.free_slots])
        with self.assertRaises(AssertionError) as ctx:
            self.host_pool.alloc(4)
        msg = str(ctx.exception)
        self.assertIn("Double-alloc", msg)
        self.assertIn(f"[{int(leak[0])}]", msg)

    # A slot that is free already is refused by name and counted, not raised ("#1034": returning it changes nothing in the pool, and an
    # exception there ended the whole group). What was still allocated in the same call goes back.
    def _whole(self, free):
        """Every slot at most once in the free list, ``free`` of them, and the used map says the same."""
        slots = self.host_pool.free_slots.tolist()
        self.assertEqual(len(slots), len(set(slots)))
        self.assertEqual(len(slots), free)
        self.assertEqual(int((~self.host_pool.slot_used[torch.tensor(slots)]).sum()), free)

    def test_double_free(self):
        n = len(self.host_pool.free_slots)
        indices = self.host_pool.alloc(4)
        self.assertEqual(len(indices), 4)
        self.host_pool.free(indices[:2])
        with self.assertLogs(level="ERROR") as logs:
            self.host_pool.free(indices[1:])  # indices[1] is double freed, the other two are not.
        self.assertIn("DOUBLE-FREE REFUSED (1 so far)", "".join(logs.output))
        self.assertIn(f"span [{int(indices[1])}, {int(indices[1])}]", "".join(logs.output))
        self._whole(n)

    def test_free_unallocated(self):
        n = len(self.host_pool.free_slots)
        with self.assertLogs(level="ERROR"):
            self.assertEqual(self.host_pool.free(torch.tensor([1])), 0)
        self.assertEqual(self.host_pool._double_free_refused, 1)
        self._whole(n)

    def test_free_after_clear(self):
        n = len(self.host_pool.free_slots)
        indices = self.host_pool.alloc(4)
        self.host_pool.clear()
        with self.assertLogs(level="ERROR"):
            self.assertEqual(self.host_pool.free(indices), 0)
        self._whole(n)


if __name__ == "__main__":
    unittest.main()
