# SPDX-License-Identifier: Apache-2.0
"""Entry guard of build_graph_door (c88eb111a fixed the cause and pins the name with test_formhp_door_rows_name_1107). 230v5j Boot 1 (07.11.): construct rebound ``_rows`` (the door's decode rows, int) to the prefill-copy row map of
``place_reserve_and_copies`` (dict) and passed it as ``door_rows=`` -> DoorRuntime.__init__ ``max_rows > 64`` TypeError on an empty
CPU tier, the eager fallback died on ``dict * int``. CPU only, no device."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_graph_wiring as gw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize("bad", [{0: {1: 2}}, 8.0, True])
def test_build_graph_door_names_a_non_int_door_rows_at_the_entry(bad):
    def factory(*a, **k):
        raise AssertionError("must not reach the runtime")

    with pytest.raises(TypeError, match="door_rows must be the door's decode rows"):
        gw.build_graph_door({}, hidden=8, topk=2, layers=1, door_rows=bad, runtime_factory=factory, start=False)
