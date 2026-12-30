# SPDX-License-Identifier: Apache-2.0
"""Unify step 1: ``_mmap_addr`` is defined ONCE in weight_exchange_bounce.

LEGACY SINCE BASIS 76f8debf2c, on BOTH lines: two top-level defs in the
same module -- 4a67b30db5 (xsn46, 14.09., "for ops.host_register")
and 40 minutes later efaef5768e (xsn44 (d), "for ops.memcpy_async and
ops.host_register", with the xsn46/47 reasoning: an INTEGER, not a
memoryview). Python binds the LATER one at import time; the earlier one was never
reachable: all three read sites (``_persistent_host_buffer``,
``run_sequential_units`` x2) are in function bodies and resolve the name only
at call time, no default argument, no decorator, no top-level call
between the two defs, no import of the name from another module. The
earlier def is removed, the one in effect stays byte-identical.

What this test records:
* exactly ONE def (the dup_defs_gate finding ``_mmap_addr Z.3270,3367`` is gone);
* the remaining one is the one in effect (its docstring names ``memcpy_async``);
* its contract: the return is an ``int`` equal to the address of the mapping, and
  it leaves NO exported buffer behind -- ``mm.close()`` right after
  succeeds (a dangling ``c_char.from_buffer`` export would let close() fail with
  BufferError and would never let the persistent buffer grow).
"""

from __future__ import annotations

import ast
import ctypes
import mmap
import os
import pathlib
import tempfile
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.pdflip import weight_exchange_bounce as bx  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5)


def _top_level_defs(name: str):
    tree = ast.parse(pathlib.Path(bx.__file__).read_text())
    return [
        n.lineno
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
    ]


class TheMmapAddrIsDefinedOnce(unittest.TestCase):
    def test_exactly_one_definition(self):
        self.assertEqual(len(_top_level_defs("_mmap_addr")), 1, _top_level_defs("_mmap_addr"))

    def test_the_survivor_is_the_one_that_was_in_force(self):
        doc = bx._mmap_addr.__doc__ or ""
        self.assertIn("memcpy_async", doc)
        self.assertIn("INTEGER, not a", doc)

    def test_returns_the_int_address_and_leaves_no_export(self):
        with tempfile.TemporaryFile() as fh:
            fh.truncate(4096)
            mm = mmap.mmap(fh.fileno(), 4096)
            try:
                addr = bx._mmap_addr(mm)
                self.assertIsInstance(addr, int)
                mm[0:4] = b"\x01\x02\x03\x04"
                self.assertEqual(ctypes.string_at(addr, 4), b"\x01\x02\x03\x04")
            finally:
                # Would raise BufferError if the helper kept an export alive.
                mm.close()
            self.assertTrue(mm.closed)


if __name__ == "__main__":
    unittest.main()
