"""Every switch of environ.py has a default that can be asked for (26.12.2026).

A default may be a function, evaluated when the switch is not set. One of them called a function nobody had defined: the
folder of the file-backed PLE table could only be asked for when it was set by hand.

No GPU, no model: run with CUDA_VISIBLE_DEVICES=99.
"""

import os
import unittest
from unittest import mock

from flliper.srt.environ import EnvField, Envs, envs
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDefaults(CustomTestCase):
    def test_every_default_can_be_asked_for(self):
        fields = {name: field for name, field in vars(Envs).items() if isinstance(field, EnvField)}
        self.assertGreater(len(fields), 1000)
        failed = {}
        with mock.patch.dict(os.environ, {k: v for k, v in os.environ.items() if k not in fields}, clear=True):
            for name, field in fields.items():
                try:
                    field.get()
                except Exception as exc:  # noqa: BLE001 -- all of them are named, not the first
                    failed[name] = repr(exc)
        self.assertEqual(failed, {})

    def test_the_ple_table_lies_in_the_cache_folder(self):
        with mock.patch.dict(os.environ, {"FLLIPER_CACHE_DIR": "/cache"}):
            os.environ.pop("FLLIPER_QWEN4_PLE_FILE_DIR", None)
            self.assertEqual(envs.FLLIPER_QWEN4_PLE_FILE_DIR.get(), "/cache/ple")


if __name__ == "__main__":
    unittest.main()
