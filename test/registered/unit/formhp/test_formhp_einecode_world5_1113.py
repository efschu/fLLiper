# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode world membership of the V100 ranks (13.11.2026): the host-side stand-in test of a rank world of FIVE (host + 2x 3080 + 2x V100) up to the detach agreement.

The V100 become members of the Form B rank world like the 3080 (rank_role host,worker,worker,worker,worker, rank-tp-ratio 1,0,0,0,0; "TP" is only the code
name of the rank world), run init_distributed_environment and the detach agreement instead of ExternalJoin. Before any boot: five REAL processes (formhp_world5_probe.py over the kit
formhp_detach_proc_kit) on a CPU gloo world with the real GroupCoordinator, the real detach agreement, the real twin, the real board, heartbeat and peer serve loop. Measured on the rig
with two interpreters (ranks 0-2 torch 2.11+cu130 of the server image, ranks 3-4 torch 2.10+cu128 of the V100 clone venv /opt/flliper/v100): all five detach, the board has
five slots, the host's shutdown record ends all four peers ("host requested shutdown"), rc 0 everywhere. This file runs the same world with the test interpreter on both sides.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import formhp_world5_probe as probe  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
TREE = os.path.join(ROOT, "python")


def test_five_processes_agree_to_detach_and_the_host_shutdown_ends_all_four_peers():
    res = probe.run(sys.executable, sys.executable, TREE, HERE, "shutdown")
    assert all(res[r].get("rc") == 0 and "exception" not in res[r] and not res[r].get("missing") for r in range(5)), res
    assert all(res[r]["detach"] is True for r in range(5)), "the agreement over FIVE ranks: every rank detaches"
    h = res[0]
    assert h["collapsed"] == ["_TP(tp:0)", "_WORLD(world:0)"] and h["tp_world_after"] == 1
    assert h["peer_states_serving"] == [2, 2, 2, 2], "board slots of the four peers all SERVING"
    assert h["peer_states_final"] == [3, 3, 3, 3] and set(h["peer_reasons"]) == {"host requested shutdown"}
    for r in (1, 2, 3, 4):
        assert res[r]["stop_reason"] == "host requested shutdown", (r, res[r])


def test_one_refusing_rank_among_five_is_the_same_named_refusal_on_every_rank():
    res = probe.run(sys.executable, sys.executable, TREE, HERE, "mixed")
    assert all(res[r].get("rc") == 0 and not res[r].get("missing") for r in range(5)), res
    assert all("refused" in res[r] and res[r].get("barrier_after_refusal") for r in range(5)), "rank 2 asks for no detach: all five refuse together and stay in lockstep"
