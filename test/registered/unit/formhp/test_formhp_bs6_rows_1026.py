# SPDX-License-Identifier: Apache-2.0
"""formhp-bs6-1026: Form B at 6 seats -- the window rows come from the launch (seats x verify width), not a literal 8. CPU only.

Pinned:
  * ``formhp_rows``: tokens per sequence (DFlash2 block 8, MTP 4, none 1), decode rows = seats x width clamped to [8, 256] (formhp_rows.DOOR_ADAPTER_MAX_ROWS), the env
    pin, the decode buckets the host replays (= what the peers capture), the FORMHP-ROWS line names an over-wide launch;
  * ``exchange_kw_for`` / ``peer_graph_rows_for`` (the construction's two inputs) follow the launch; the env pin of the peer rows wins;
  * end to end on the in-process world (host + two threaded peers + the CPU door): the CAPTURED host window at 6 x 8 = 48 rows and at
    every smaller bucket is exact against the dense reference with zero host syncs, and the peers' DEVICE windows (simulated kernels)
    capture exactly the buckets and serve them; a 5-row eager window (a tiny prefill) declines the peer graph and is still exact;
  * ``formhp_capture_bs_cap`` keeps every decode capture size 1..6 at 48 rows (it kept bs 1 only at the old 8-row slot).
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_construct_wp11b as cw
import test_formhp_peergraph_1026 as tpg
from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_graph_window as gw
from flliper.srt import formhp_rows as fr
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_graph_guard import HostSyncGuard, as_device_kernel
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

L = kit.L
sim = tpg.sim  # the module fixture (builds the kernel host simulation once)
fabric_window_pointers = tpg.fabric_window_pointers


def _sa(**kw):
    base = dict(speculative_algorithm="DFLASH", speculative_num_draft_tokens=8, max_running_requests=6,
                cuda_graph_bs_decode=[1, 2, 3, 4, 5, 6])
    base.update(kw)
    return types.SimpleNamespace(**base)


# ------------------------------------------------------------------------------------------------------------------------------
# the numbers
# ------------------------------------------------------------------------------------------------------------------------------
def test_tokens_per_sequence():
    assert fr.tokens_per_bs(_sa()) == 8
    assert fr.tokens_per_bs(_sa(speculative_algorithm="NEXTN", speculative_num_draft_tokens=4)) == 4
    assert fr.tokens_per_bs(_sa(speculative_algorithm="NEXTN", speculative_num_draft_tokens=None, speculative_num_steps=3)) == 4
    assert fr.tokens_per_bs(_sa(speculative_algorithm=None)) == 1


def test_decode_rows_and_buckets():
    assert fr.decode_rows(_sa(), env_rows=0) == 48
    assert fr.decode_buckets(_sa(), 48) == (8, 16, 24, 32, 40, 48)
    # bs1 form (the old profile): the protocol floor of 8 rows, one bucket
    one = _sa(max_running_requests=1, cuda_graph_bs_decode=[1])
    assert fr.decode_rows(one, env_rows=0) == 8 and fr.decode_buckets(one, 8) == (8,)
    # MTP depth 3 at 6 seats: 24 rows
    assert fr.decode_rows(_sa(speculative_num_draft_tokens=4), env_rows=0) == 24
    # no capture list given: 1..seats
    assert fr.decode_buckets(_sa(cuda_graph_bs_decode=None), 48) == (8, 16, 24, 32, 40, 48)
    # 8 seats x 16 draft tokens = 128 rows: under the adapter's 256 now (formhp-seats-1109, stage 4); the V100 seat reports its own cap in the handshake (formhp-v100bs32-1109), the line carries no V100 note
    mid = _sa(max_running_requests=8, cuda_graph_bs_decode=list(range(1, 9)), speculative_num_draft_tokens=16)
    assert fr.decode_rows(mid, env_rows=0) == 128 and fr.decode_buckets(mid, 128) == (16, 32, 48, 64, 80, 96, 112, 128)
    assert "exceed the slot" not in fr.rows_line(mid, 128, fr.decode_buckets(mid, 128)) and "V100" not in fr.rows_line(mid, 128, fr.decode_buckets(mid, 128))
    # over the adapter's 256: clamped, the buckets above are not replayed, and the line says so
    wide = _sa(max_running_requests=20, cuda_graph_bs_decode=list(range(1, 21)), speculative_num_draft_tokens=16)
    assert fr.decode_rows(wide, env_rows=0) == 256
    assert fr.decode_buckets(wide, 256) == tuple(16 * b for b in range(1, 17))
    assert "exceed the slot" in fr.rows_line(wide, 256, fr.decode_buckets(wide, 256))
    assert "exceed" not in fr.rows_line(_sa(), 48, (8, 16, 24, 32, 40, 48))
    # the env pin wins (and is clamped too)
    assert fr.decode_rows(_sa(), env_rows=16) == 16 and fr.decode_rows(_sa(), env_rows=200) == 200 and fr.decode_rows(_sa(), env_rows=999) == 256


def test_construction_inputs_follow_the_launch(monkeypatch):
    from flliper.srt.environ import envs

    monkeypatch.setattr(envs.FLLIPER_FORMHP_DOOR_MAX_ROWS, "get", lambda: 0)
    monkeypatch.setattr(envs.FLLIPER_FORMHP_PEER_GRAPH_ROWS, "get", lambda: "")
    kw = fc.exchange_kw_for(_sa())
    assert kw["max_decode_rows"] == 48 and kw["sub_chunk_rows"] == fc.EXCHANGE_KW["sub_chunk_rows"]
    assert fc.EXCHANGE_KW["max_decode_rows"] == 8  # the literal stays the fall-back for callers without a launch
    # formhp-ladder3080-1110 (one code): the 3080 rungs are the V100's decode ladder, every count 1..48 (was 1..8 + the host windows)
    assert fc.peer_graph_rows_for(_sa(), 48) == tuple(range(1, 49))
    monkeypatch.setattr(envs.FLLIPER_FORMHP_PEER_GRAPH_ROWS, "get", lambda: "8,48")
    assert fc.peer_graph_rows_for(_sa(), 48) == (8, 48)


def test_capture_bs_cap_keeps_all_six_seats(monkeypatch):
    fake = types.SimpleNamespace(graph=types.SimpleNamespace(max_rows=48))
    monkeypatch.setattr(fw, "_HOST_RT", fake)
    mr = types.SimpleNamespace(is_draft_worker=False)
    assert fw.formhp_capture_bs_cap(mr, [1, 2, 3, 4, 5, 6], 8) == [1, 2, 3, 4, 5, 6]
    fake.graph.max_rows = 8  # the old slot: bs 1 only
    assert fw.formhp_capture_bs_cap(mr, [1, 2, 3, 4, 5, 6], 8) == [1]


# ------------------------------------------------------------------------------------------------------------------------------
# end to end: 6 seats x 8 rows through the captured host window and the peers' device windows
# ------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def world(tmp_path):
    made = []

    def make(**kw):
        w = cw.World(tmp_path, **kw)
        made.append(w)
        return w

    yield make
    for w in made:
        w.world.stop.set()
        for t in w.world.threads:
            t.join(10.0)
        w.world.host.close()


def _graph(w, backend=None):
    rt = w.host
    state = gw.GraphState("cpu")
    be = backend(rt, state) if backend else gw.ReferenceGraphBackend(rt.exchange, rt.cpu_tier, state, deadline_s=5.0)
    rt.host_experts = as_device_kernel(rt.host_experts)
    return the_card_s_door(rt, gw.FormhpGraphRuntime(rt, be, state=state, heat=False, capture_mode=lambda: False, capturing=lambda: False))


def the_card_s_door(rt, graph):
    """The processor's door as a card has it (formhp_graph_wiring.GraphDoorTier): the window program's kernels write into it, and a window that comes to it from Python is an error. The door of this in-process world answers
    either, so a window that takes the wrong way would come out right here, and end the pass on a card."""
    from flliper.srt.formhp_graph_wiring import GraphDoorTier

    tier, run, submit, inside = rt.cpu_tier, graph.window.run, rt.cpu_tier.submit, []

    def program(*a, **kw):
        inside.append(1)
        try:
            return run(*a, **kw)
        finally:
            inside.pop()

    graph.window.run = program
    tier.submit = lambda *a, **kw: submit(*a, **kw) if inside else GraphDoorTier.submit(tier, *a, **kw)
    return graph


def _round(w, graph, T, rnd, guard=False):
    inputs = []
    for layer in range(L):
        h = kit.make_h(rnd, layer, T)
        ids, wt = kit.make_route(rnd, layer, T)
        inputs.append((h, ids, wt, kit.shared_out(w.W, h)))
    outs = []
    if guard:
        with HostSyncGuard() as g:
            for layer, (h, ids, wt, sh) in enumerate(inputs):
                outs.append(graph.moe_forward(layer, h, ids, wt, shared_out=sh))
        assert g.violations == [], g.summary()
    else:
        for layer, (h, ids, wt, sh) in enumerate(inputs):
            outs.append(graph.moe_forward(layer, h, ids, wt, shared_out=sh))
    for layer, (h, ids, wt, _sh) in enumerate(inputs):
        ref = kit.dense_reference(w.W, layer, h, ids, wt)
        assert torch.equal(outs[layer].float(), ref.to(kit.DT).float()) or torch.equal(outs[layer].float(), ref), (T, rnd, layer)


def test_captured_host_window_at_six_seats_is_exact_with_zero_host_syncs(world):
    w = world(max_decode_rows=48, door_rows=48, sub_chunk=64)
    graph = _graph(w)
    assert graph.max_rows == 48
    rnd = 0
    # round 0 under the guard (later rounds start with the lagged stats drain -- one pinned-mirror read per round by design)
    for T in (48, 8, 24, 48):
        _round(w, graph, T, rnd, guard=(rnd == 0))
        rnd += 1
    assert w.host.round_no == rnd and not w.world.errors


def test_peers_capture_the_buckets_and_serve_six_seats(sim, world):
    w = world(max_decode_rows=48, door_rows=48, sub_chunk=64)
    buckets = fr.decode_buckets(_sa(), 48)
    grs = tpg.attach_peers(sim, w, rows=buckets)
    assert all(tuple(g.rows) == buckets for g in grs.values())
    graph = _graph(w, backend=lambda rt, st: tpg.SimHostBackend(sim, rt.exchange, rt.cpu_tier, st))
    rnd = 0
    for T in (48, 16, 40):
        _round(w, graph, T, rnd)
        rnd += 1
    assert all(g.replays == 3 and g.declined == 0 for g in grs.values())
    # a window no bucket covers (a 5-token prefill) declines the device graph; the eager peer loop serves it, still exact
    _round(w, graph, 5, rnd)
    assert all(g.declined == 1 for g in grs.values())
    assert graph.state.abort_word() == 0 and not w.world.errors


def test_old_slot_refuses_the_six_seat_bucket_by_name(world):
    w = world(max_decode_rows=8, door_rows=8)
    graph = _graph(w)
    graph._capture_mode = lambda: True  # a capture-mode warm-up of the 48-row bucket
    h = kit.make_h(0, 0, 48)
    ids, wt = kit.make_route(0, 0, 48)
    with pytest.raises(gw.FormhpGraphCaptureRefused, match="exceed the 8-row"):
        graph.moe_forward(0, h, ids, wt, shared_out=kit.shared_out(w.W, h))
