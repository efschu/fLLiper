# SPDX-License-Identifier: Apache-2.0
"""v100-1225: what the read guard refuses reaches the host behind every round, whoever issues the round's copies: torch, the native launcher, the C++ loop. Before, only torch's way brought it, and a server with
the native launcher never takes that one: an expert left out of an answer was said nowhere. CPU only."""
from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_graphclock_1026 as tg  # noqa: E402
from flliper.srt import formhp_graph_window as gw  # noqa: E402
from flliper.srt.layers.moe import formhp_tier_map as tm  # noqa: E402
from flliper.srt.layers.moe import formhp_window_launch as fwl  # noqa: E402
from flliper.srt.layers.moe import formhp_window_prep as wp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

world = tg.world

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

L, E = 3, 8


def _map():
    """Every expert on the 5090, expert e in row e."""
    tier = torch.zeros((L, E), dtype=torch.uint8)
    slot = torch.arange(E, dtype=torch.int16).repeat(L, 1)
    return tm.ExpertTierMap(tier, slot, torch.full((L, E), -1, dtype=torch.int32), device="cpu")


def _stats(tmap):
    st = gw.GraphState("cpu")
    stats = gw.GraphStats(L, E, st, heat=True)
    stats.rguard_src = tmap.readguard_hits
    stats._h_rguard = stats.watch(stats.rguard_src)
    return types.SimpleNamespace(stats=stats, state=st)


def _refuse(tmap, layer, n):
    """A window of ``layer`` asks for ``n`` experts in rows without memory (the guard's own torch chain, as the prompt passes use it)."""
    tmap.host_slot_rows[layer] = 4
    slots, w = wp.readguard_slots(tmap, layer, torch.tensor([[1] + [5] * n], dtype=torch.int32), torch.ones(1, n + 1))
    assert slots[0].tolist() == [1] + [-1] * n


def _launcher(rt):
    if not fwl.switch_on():
        pytest.skip("FORMHP-WINDOW-CPP is off")
    wl = fwl.for_runtime(rt, sim=True)
    if wl is None:
        pytest.skip("launcher unavailable")
    return wl


def test_the_native_launcher_brings_the_count_and_the_c_loop_takes_the_same_list():
    tmap = _map()
    rt = _stats(tmap)
    wl = _launcher(rt)
    _refuse(tmap, 1, 2)
    assert wl.post()
    assert rt.stats._mirror()["rguard"] == [0, 2, 0]
    pair = (int(rt.stats._h_rguard.data_ptr()), int(tmap.readguard_hits.data_ptr()), L * 8)
    assert pair in wl._snaps, "engine_ops_post makes the C++ loop's copies out of this list"


def test_torchs_own_copies_bring_it_too():
    tmap = _map()
    rt = _stats(tmap)
    _refuse(tmap, 2, 3)
    rt.stats.snapshot_async()
    assert rt.stats.read(force=True)["rguard"] == [0, 0, 3]


def test_the_servers_runtime_watches_the_maps_count_from_its_birth(world):
    host = world().host
    graph = tg.wiring.attach_graph_runtime(host, tg._Svc, device="cpu", deadline_ns=7, backend_factory=lambda *a, **kw: types.SimpleNamespace(max_rows=4, bind_window=None))
    assert graph.stats._h_rguard is not None and [d for h, d in graph.stats.more if h is graph.stats._h_rguard][0] is host.tier_map.readguard_hits


def test_a_round_with_a_refused_lookup_is_named_in_the_log(caplog):
    tmap = _map()
    rt = _stats(tmap)
    wl = _launcher(rt)
    owner = types.SimpleNamespace()
    assert wl.post() and gw.readguard_line(owner, rt.stats._mirror()["rguard"], 1) is None
    _refuse(tmap, 0, 1)
    assert wl.post()
    with caplog.at_level(logging.ERROR):
        assert "new=1 total=1 layers=L0:1 " in gw.readguard_line(owner, rt.stats._mirror()["rguard"], 2)
    assert "FORMHP-MAP-READGUARD" in caplog.text


def test_a_map_without_the_count_is_no_mirror():
    st = gw.GraphStats(L, E, gw.GraphState("cpu"), heat=False)
    assert st.watch(None) is None and st.more == []
    st.snapshot_async()
    assert "rguard" not in st.read(force=True)
