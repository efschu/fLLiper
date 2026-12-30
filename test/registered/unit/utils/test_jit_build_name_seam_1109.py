"""The image build computes tvm-ffi cache names through ONE seam -- keep it.

jitcache-boot-1109. Every NF Form B boot since 07.11. compiled
``moe_wna16_marlin`` per JIT (sm_86 187 s, then sm_120 137 s, one after the
other): the image build decided "nothing to prebuild" against a STATIC list of
expected cache names (rc32, 22.10.) that still named the module by its old
source hash (``..._687c8f366a71872f``); since 3c0c67851 the module is
``..._8f60e245f95f31e8``. The build tool now asks the tree itself
(``gpu-arb/docker/delta_prebuild.py --names``): it calls the real loader under
``override_jit_cuda_arch`` and intercepts ``utils._jit_build_dir_name``, the
one place ``load_jit`` forms the directory name, raising before anything is
built, swept or loaded.

That only works while three things hold, and this file pins them:

1. ``load_jit`` looks ``_jit_build_dir_name`` up as a module global (so a
   patch on the module intercepts it) and reaches it BEFORE self-heal, the
   compiler or the loader -- the name probe has no side effects.
2. The intercepted name is exactly the directory a real build writes into.
3. The name tracks the architecture and the template arguments (sm_86 and
   sm_120 are two entries; two hicache shapes are two entries).

CPU only: no GPU, no compiler (``tvm_ffi.cpp.load_inline`` is a stub that
writes the ``.so`` a real build would produce).
"""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

from flliper.jit_kernel import hicache  # noqa: E402
from flliper.jit_kernel import l2_prefetch  # noqa: E402
from flliper.jit_kernel import utils as jit_utils  # noqa: E402


class _Stop(BaseException):
    pass


def _probe_name(fn, arch, **kw):
    """What the build tool does: the name load_jit WOULD use, nothing built."""
    seen = []
    orig = jit_utils._jit_build_dir_name

    def rec(module_name, build_hash=""):
        seen.append(orig(module_name, build_hash))
        raise _Stop()

    import tvm_ffi.cpp

    def no_build(*a, **k):  # pragma: no cover - reaching it is the failure
        raise AssertionError("the name probe reached the compiler")

    getattr(fn, "arch_scoped_cache", {}).clear()
    swept = jit_utils._jit_cache_swept
    with mock.patch.object(jit_utils, "_jit_build_dir_name", rec), mock.patch.object(
        tvm_ffi.cpp, "load_inline", no_build
    ), mock.patch.object(tvm_ffi.cpp, "load", no_build), mock.patch.object(
        jit_utils, "_selfheal_jit_cache_once", side_effect=AssertionError("self-heal ran before the name")
    ):
        with jit_utils.override_jit_cuda_arch(*arch):
            try:
                fn(**kw)
            except _Stop:
                pass
    jit_utils._jit_cache_swept = swept
    getattr(fn, "arch_scoped_cache", {}).clear()
    assert len(seen) == 1, seen
    return seen[0]


class TestBuildNameSeam(CustomTestCase):
    def test_the_probe_intercepts_before_any_side_effect(self):
        n = _probe_name(l2_prefetch._module, (12, 0))
        self.assertTrue(n.startswith("sgl_kernel_jit_l2_prefetch_"), n)
        self.assertIn("__cuda_arch_12.0__", n)

    def test_the_probed_name_is_the_directory_a_real_build_writes(self):
        import tvm_ffi
        import tvm_ffi.cpp

        want = _probe_name(l2_prefetch._module, (8, 6))
        dirs = []

        def fake_load_inline(module_name, *a, build_directory=None, **kw):
            dirs.append(Path(build_directory).name)
            Path(build_directory).mkdir(parents=True, exist_ok=True)
            (Path(build_directory) / f"{module_name}.so").write_bytes(b"\x7fELF")
            return f"module:{module_name}"

        with TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ, {"TVM_FFI_CACHE_DIR": tmp}, clear=False
        ), mock.patch.object(tvm_ffi.cpp, "load_inline", fake_load_inline), mock.patch.object(
            tvm_ffi, "load_module", lambda p: f"module:{Path(p).stem}"
        ):
            l2_prefetch._module.arch_scoped_cache.clear()
            with jit_utils.override_jit_cuda_arch(8, 6):
                l2_prefetch._module()
            l2_prefetch._module.arch_scoped_cache.clear()
            self.assertEqual(dirs, [want])
            self.assertTrue((Path(tmp) / want / f"{want.split('__')[0]}.so").is_file())

    def test_the_name_tracks_arch_and_template_arguments(self):
        a = _probe_name(hicache._jit_hicache_module, (8, 6), element_size=528, unroll=2, block_quota=2)
        b = _probe_name(hicache._jit_hicache_module, (12, 0), element_size=528, unroll=2, block_quota=2)
        c = _probe_name(hicache._jit_hicache_module, (12, 0), element_size=528, unroll=2, block_quota=16)
        self.assertEqual(len({a, b, c}), 3, (a, b, c))
        self.assertTrue(b.startswith("sgl_kernel_jit_hicache_528_2_2_1024_"), b)
        self.assertTrue(c.startswith("sgl_kernel_jit_hicache_528_2_16_1024_"), c)


if __name__ == "__main__":
    unittest.main()
