"""Rig-layout defaults are overridable, and the override changes nothing
when it is unset.

An audit swept the tree for environment workarounds -- values that are true
of THIS rig and were baked in because nothing else could be reached.
The functional ones (a write destination and a model root) are fixed at the
source and pinned here.

The pin has two halves, and both matter:

*   **Byte-identical default.** With the environment unset, every default is
    the exact literal it was before the fix. A "portability" change that
    quietly moves a path on the rig that has been booting against it would be
    a regression dressed as a cleanup, so the old literal is written out here
    in full rather than derived from the code under test.
*   **The override actually reaches the value.** A config seam that nothing
    reads is that defect, so each root is also exercised WITH the variable
    set, and the derived sub-paths are checked, not only the root.

The launch-dump sampler additionally gets an off switch. Its default stays ON:
the wedge hunt reads those files, and flipping a live instrument's default
inside an audit branch would be a change nobody asked for. What the image needs
is the ABILITY to switch it off, and that is what is pinned.
"""

import os
import unittest
from pathlib import Path
from unittest import mock

from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5)

#: The literals as they stood before the fix, quoted from the pre-fix tree.
PRE_251_VIDEO_ROOT = "/models/k3"
PRE_251_LAUNCH_DUMP_DIR = "/srv/flliper/wedge-catch-603b"


class TestVideoEnhanceModelRoot(CustomTestCase):
    def test_defaults_are_the_pre_251_literals(self):
        from flliper.srt.video_enhance.asset_root import (
            default_engine_cache_dir,
            default_model_root,
            default_sr_model_dir,
        )

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FLLIPER_VIDEO_MODEL_ROOT", None)
            self.assertEqual(default_model_root(), Path(PRE_251_VIDEO_ROOT))
            self.assertEqual(default_sr_model_dir(), Path(PRE_251_VIDEO_ROOT) / "sr")
            self.assertEqual(
                default_engine_cache_dir(), Path(PRE_251_VIDEO_ROOT) / "engines"
            )

    def test_override_reaches_every_derived_path(self):
        from flliper.srt.video_enhance.asset_root import (
            default_engine_cache_dir,
            default_model_root,
            default_sr_model_dir,
        )

        with mock.patch.dict(os.environ, {"FLLIPER_VIDEO_MODEL_ROOT": "/models/k3"}):
            self.assertEqual(default_model_root(), Path("/models/k3"))
            self.assertEqual(default_sr_model_dir(), Path("/models/k3/sr"))
            self.assertEqual(default_engine_cache_dir(), Path("/models/k3/engines"))

    def test_empty_override_falls_back_rather_than_pointing_at_cwd(self):
        # An empty value is what a half-written unit file or an unset shell
        # variable expands to. Path("") is the CURRENT DIRECTORY, which would
        # scatter engine caches wherever the server happened to start.
        from flliper.srt.video_enhance.asset_root import default_model_root

        with mock.patch.dict(os.environ, {"FLLIPER_VIDEO_MODEL_ROOT": ""}):
            self.assertEqual(default_model_root(), Path(PRE_251_VIDEO_ROOT))


class TestLaunchDumpDestination(CustomTestCase):
    def test_default_directory_is_the_pre_251_literal(self):
        from flliper.srt.distributed.device_communicators import barlink_launch_dump

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FLLIPER_BARLINK_LAUNCH_DUMP_DIR", None)
            self.assertEqual(
                barlink_launch_dump.sample_dir(), PRE_251_LAUNCH_DUMP_DIR
            )

    def test_directory_override_is_honoured(self):
        from flliper.srt.distributed.device_communicators import barlink_launch_dump

        with mock.patch.dict(
            os.environ, {"FLLIPER_BARLINK_LAUNCH_DUMP_DIR": "/var/log/hts"}
        ):
            self.assertEqual(barlink_launch_dump.sample_dir(), "/var/log/hts")

    def test_sampler_is_on_by_default(self):
        from flliper.srt.distributed.device_communicators import barlink_launch_dump

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FLLIPER_BARLINK_LAUNCH_DUMP", None)
            self.assertTrue(barlink_launch_dump.sampler_enabled())

    def test_sampler_can_be_switched_off(self):
        from flliper.srt.distributed.device_communicators import barlink_launch_dump

        with mock.patch.dict(os.environ, {"FLLIPER_BARLINK_LAUNCH_DUMP": "0"}):
            self.assertFalse(barlink_launch_dump.sampler_enabled())

    def test_switched_off_sampler_creates_no_directory_and_no_thread(self):
        # The point of the switch: a container that never mounted the rig's
        # investigation directory must not have one created inside its own
        # filesystem, and must not carry a thread appending to it forever.
        import threading

        from flliper.srt.distributed.device_communicators import barlink_launch_dump

        before = {t.name for t in threading.enumerate()}
        with mock.patch.dict(
            os.environ,
            {
                "FLLIPER_BARLINK_LAUNCH_DUMP": "0",
                "FLLIPER_BARLINK_LAUNCH_DUMP_DIR": "/nonexistent-251/should-not-appear",
            },
        ):
            with mock.patch("os.makedirs") as made:
                started = barlink_launch_dump.start_sampler(0)
            made.assert_not_called()
        self.assertFalse(started)
        after = {t.name for t in threading.enumerate()}
        self.assertNotIn("barlink-launch-sampler", after - before)


if __name__ == "__main__":
    unittest.main()
