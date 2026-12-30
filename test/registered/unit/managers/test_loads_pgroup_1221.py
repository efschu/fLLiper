# SPDX-License-Identifier: Apache-2.0
"""pd-v100 (21.12.2026: the V100 prefill group, for a terminal display that polls /v1/loads and for rigdash): LoadSnapshot.pgroup (include "pgroup", part of "all") =
formhp_pdv100_adopt.pgroup_snapshot -- rank 0's own caches, ints and strings only; None (left out) when the group is off or on any error.
Pinned: the section through to_dict and the SHM / zmq wire (msgpack) unchanged, json.dumps(allow_nan=False) goes; "pgroup" selects it,
"core" / "reqs" leave it out; the inquirer's call gives None with the group off and the snapshot with it on; an error leaves it out. CPU only."""
from __future__ import annotations

import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_pdv100_adopt as AD  # noqa: E402
from flliper.srt.managers import load_snapshot as ls  # noqa: E402
from flliper.srt.managers.scheduler_components import load_inquirer as li  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PG = {"v": 1, "stages": [{"name": "s1", "card": "00000000:14:00.0", "alive_age_ms": 812}, {"name": "s2", "card": "00000000:11:00.0",
                                                                                             "alive_age_ms": 790}],
      "queue": 0, "running": [{"rid": "q", "tokens": 5000, "prefix": 0, "k": 35, "chunk": 4999, "s1_done": 4999, "s2_done": 0, "s1_ms": 1500,
                               "s2_ms": 0, "t_claim_ms": 2000}],
      "totals": {"diverted": 3, "adopted": 2, "fallbacks": 1, "held": 0}, "last": {"rid": "p", "adopt_ms": 187}, "rows_held_jobs": 0}


def test_the_section_through_the_dict_and_the_wire():
    snap = ls.LoadSnapshot(timestamp=1.0, num_running_reqs=1, pgroup=PG)
    d = snap.to_dict()
    json.dumps(d, allow_nan=False)
    assert d["pgroup"] == PG
    assert "pgroup" in snap.to_dict({"pgroup"}) and "pgroup" not in snap.to_dict({"core"}) and "pgroup" not in snap.to_dict({"reqs"})
    back = ls.snapshot_decoder.decode(ls.snapshot_encoder.encode(snap))
    assert back.pgroup == PG
    assert "pgroup" not in ls.LoadSnapshot(timestamp=1.0).to_dict()               # off: left out


def test_the_inquirers_call(monkeypatch):
    monkeypatch.delenv(AD.ENV, raising=False)
    assert li._pgroup() is None                                                   # the group off
    monkeypatch.setattr(AD, "pgroup_snapshot", lambda now=None: PG)
    assert li._pgroup() == PG

    def boom(now=None):
        raise RuntimeError("test")

    monkeypatch.setattr(AD, "pgroup_snapshot", boom)
    assert li._pgroup() is None                                                   # an error: left out, never raised
