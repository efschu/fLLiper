# SPDX-License-Identifier: Apache-2.0
"""formhp-bootwindow-1220 (dflash): the HOST's boot window lifts its own DONE / partial-arrival deadlines -- the floor
word of every registered window state follows the host's marker (ON at open, OFF at the warm phases' verdict, named lines), a leaked or
foreign marker relaxes nothing, the switch FLLIPER_FORMHP_BOOT_WINDOW_DONE=0 keeps the serving deadline. The kernel side is
test_formhp_graph_kernels_sim_v1025.py::test_boot_window_floor_lifts_the_baked_deadline_of_the_partial_wait."""

import logging
import os
import tempfile
import unittest
from unittest import mock

from flliper.srt import formhp_boot_window as bw
from flliper.srt import formhp_graph_window as gw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestHostDoneFloor(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="bw-done-")
        self.env = mock.patch.dict(os.environ, {bw.ENV_DIR: self.dir, bw.ENV_DEADLINE_S: "180", bw.ENV: "1", bw.ENV_DONE: "1"})
        self.env.start()
        bw.reset_for_tests()

    def tearDown(self):
        bw.close("test teardown")
        bw.reset_for_tests()
        self.env.stop()

    def test_floor_follows_the_host_window(self):
        st = gw.GraphState("cpu")                                      # born outside the window: no floor
        self.assertEqual((st.floor_ns, int(st.d_state[gw.ST_DEADLINE])), (0, 0))
        with self.assertLogs(bw.logger, level=logging.INFO) as logs:
            bw.open_host("test boot")
        self.assertEqual((st.floor_ns, int(st.d_state[gw.ST_DEADLINE])), (180 * 10**9, 180 * 10**9))
        self.assertTrue(any("DONE-FLOOR ON" in m for m in logs.output), logs.output)
        st2 = gw.GraphState("cpu")                                     # born inside the window: takes the floor at once
        self.assertEqual(int(st2.d_state[gw.ST_DEADLINE]), 180 * 10**9)
        with self.assertLogs(bw.logger, level=logging.INFO) as logs:
            self.assertTrue(bw.close("CXXWARM verdict OK"))
        self.assertEqual([int(s.d_state[gw.ST_DEADLINE]) for s in (st, st2)], [0, 0])
        self.assertTrue(any("DONE-FLOOR OFF" in m for m in logs.output), logs.output)

    def test_marker_withdrawn_elsewhere_clears_at_the_next_sync(self):
        st = gw.GraphState("cpu")
        bw.open_host("test boot")
        self.assertEqual(st.floor_ns, 180 * 10**9)
        os.unlink(bw.marker())                                         # another process of the boot withdrew it
        bw._FLOOR["checked"] = 0.0
        bw.sync_state(st)                                              # what before_replay does
        self.assertEqual((st.floor_ns, int(st.d_state[gw.ST_DEADLINE])), (0, 0))

    def test_a_run_start_clears_the_floor_without_a_python_replay(self):
        """dflash b17: the C++ round engine replays without before_replay(device=True); the RUN's program build (run_plan) carries the floor.
        Device 20.12.: d16k8 served its first RUN rounds after READY with word 7 still at 180 s. MUTANT (no sync in run_plan): 180 s."""
        import types

        st = gw.GraphState("cpu")
        bw.open_host("test boot")
        self.assertEqual(int(st.d_state[gw.ST_DEADLINE]), 180 * 10**9)
        os.unlink(bw.marker())                                         # the verdict withdrew the marker in the HTTP process (d8)
        bw._FLOOR["checked"] = 0.0
        launcher = types.SimpleNamespace(engine_ops_pre=lambda word, base, ring: [], engine_ops_post=lambda: [])
        rt = types.SimpleNamespace(state=st, _wl=launcher, _wl_tried=True, window=types.SimpleNamespace(zc=None), clock=None)
        with self.assertLogs(bw.logger, level=logging.INFO) as logs:
            plan = gw.FormhpGraphRuntime.run_plan(rt, 0, 0, 1)
        self.assertEqual(plan["pre"], [])
        self.assertEqual((st.floor_ns, int(st.d_state[gw.ST_DEADLINE])), (0, 0), "a RUN started after the window kept the boot's deadline")
        self.assertTrue(any("DONE-FLOOR OFF (a RUN starts)" in m for m in logs.output), logs.output)
        bw.open_host("second boot window")                             # a RUN inside the window keeps the floor (no relaxation by the hook)
        gw.FormhpGraphRuntime.run_plan(rt, 0, 0, 1)
        self.assertEqual(int(st.d_state[gw.ST_DEADLINE]), 180 * 10**9)

    def test_switch_off_and_foreign_marker(self):
        with mock.patch.dict(os.environ, {bw.ENV_DONE: "0"}):
            st = gw.GraphState("cpu")
            bw.open_host("test boot")
            self.assertEqual(st.floor_ns, 0)                            # the switch keeps the serving deadline
        bw.close("x")
        bw.reset_for_tests()
        with open(bw.marker(), "w") as fh:                             # a marker THIS process did not publish (a peer's view only)
            fh.write(f"{os.getpid()} 0 other\n")
        st = gw.GraphState("cpu")
        self.assertEqual(bw.host_floor_ns(), 0)
        self.assertEqual(st.floor_ns, 0)


if __name__ == "__main__":
    unittest.main()
