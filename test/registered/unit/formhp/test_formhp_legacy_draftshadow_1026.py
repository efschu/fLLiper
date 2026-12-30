# SPDX-License-Identifier: Apache-2.0
"""formhp-legacy-1026, category 3: the peers' DFlash2 draft SHADOW.

In Form B the solo draft runs on the host; each peer builds a meta-device draft SHADOW ("Draft-solo placement: rank N is
a draft SHADOW"). Its broadcast is already gone (the detach rebuilds SpecTpSync with every site off at world_size 1, and
no round runs before the detach). Its construction costs < 1 s and 0 bytes (formb15, meta tensors) -- but its
only remaining job is to PAIR whatever group collectives the host's solo-draft construction issues. Dropping it blind is
the formb12/13 class (an unpaired boot collective, silent wedge). So the sweep does not drop it; it measures:
``FORMHP-DRAFT-INIT-COLLECTIVES`` counts the group collectives issued inside the draft construction on every rank under
FLLIPER_FORMHP. n=0 on the host in one boot = the shadow can go.
"""

from __future__ import annotations

import os
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch.distributed as dist

from flliper.srt import formhp_detach as fd
from flliper.srt.distributed.parallel_state import GroupCoordinator
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def test_census_counts_dist_and_coordinator_collectives_and_restores():
    orig_ar, orig_pg = dist.all_reduce, GroupCoordinator.barrier
    fake_pg = types.SimpleNamespace(unique_name="tp:0")
    with mock.patch.object(dist, "all_reduce", lambda *a, **k: "ar"), \
            mock.patch.object(GroupCoordinator, "barrier", lambda self: "bar"):
        patched_ar, patched_pg = dist.all_reduce, GroupCoordinator.barrier
        with fd.CollectiveCensusWindow("t") as cen:
            assert dist.all_reduce(None) == "ar"
            assert GroupCoordinator.barrier(fake_pg) == "bar"
        assert dist.all_reduce is patched_ar and GroupCoordinator.barrier is patched_pg  # restored
    assert dist.all_reduce is orig_ar and GroupCoordinator.barrier is orig_pg
    assert cen.counts == {"dist.all_reduce": 1, "pg:tp:0.barrier": 1} and cen.total == 2
    assert "n=2" in cen.line(0, "host") and "unpair" in cen.line(0, "host")


def test_census_zero_names_the_shadow_droppable():
    with fd.CollectiveCensusWindow("t") as cen:
        pass
    assert cen.total == 0 and "can be dropped" in cen.line(0, "host")


def test_census_only_under_formhp():
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "0"}):
        assert fd.draft_init_census() is None
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "1"}):
        assert isinstance(fd.draft_init_census(), fd.CollectiveCensusWindow)
