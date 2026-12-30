"""Fp8MoEMethod builds a triton runner when the global MoE runner backend is
flashinfer_cutlass or flashinfer_cutedsl, which have no fp8 MoE path."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from unittest.mock import patch

import flliper.srt.layers.quantization.fp8 as fp8
from flliper.srt.layers.moe import MoeRunnerBackend, MoeRunnerConfig
from flliper.test.test_utils import CustomTestCase


class TestFp8MoeRunnerFallback(CustomTestCase):
    def _runner_backend_for(self, global_backend):
        method = fp8.Fp8MoEMethod.__new__(fp8.Fp8MoEMethod)
        # ``__new__`` skips ``__init__``: ``create_moe_runner`` reads ``use_marlin`` first (the sm < 89 / Form B tier Marlin W8A16 form,
        # set in ``__init__``), so the object is built with the attribute of a method that resolved no Marlin (formhp-review4-1031)
        method.use_marlin = False
        with patch.object(fp8, "get_moe_runner_backend", return_value=global_backend):
            method.create_moe_runner(layer=None, moe_runner_config=MoeRunnerConfig())
        return method.runner.runner_backend

    def test_flashinfer_cutlass_falls_back_to_triton(self):
        self.assertTrue(
            self._runner_backend_for(MoeRunnerBackend.FLASHINFER_CUTLASS).is_triton()
        )

    def test_flashinfer_cutedsl_falls_back_to_triton(self):
        self.assertTrue(
            self._runner_backend_for(MoeRunnerBackend.FLASHINFER_CUTEDSL).is_triton()
        )

    def test_triton_is_kept(self):
        self.assertTrue(self._runner_backend_for(MoeRunnerBackend.TRITON).is_triton())

    def test_marlin_form_takes_the_marlin_runner_whatever_the_global_backend(self):
        method = fp8.Fp8MoEMethod.__new__(fp8.Fp8MoEMethod)
        method.use_marlin = True
        with patch.object(fp8, "get_moe_runner_backend", return_value=MoeRunnerBackend.TRITON):
            method.create_moe_runner(layer=None, moe_runner_config=MoeRunnerConfig())
        self.assertTrue(method.runner.runner_backend.is_marlin())


if __name__ == "__main__":
    unittest.main()
