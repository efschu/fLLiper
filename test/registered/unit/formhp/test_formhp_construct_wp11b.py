"""WP11b -- construction of a ``--formhp`` boot (CPU, three fake ranks + the CPU tier, no CUDA).

What is real here: the WP1 solver (tiny geometry, so the REAL solver buys the slots), the WP2 per-layer
placement from a heat-prior file, one INDEPENDENT tier-map copy per rank, the WP4 exchange (put + flags) on the
in-process fabric with the control tail, the WP6 door + poller thread behind ``DoorCpuTier``, the WP9 cold-wave
plan for prefill, the WP12 swap executor wired to a lockstep table publish, the WP13 FORMHP-ROUND line. What is
injected: tier numerics (integer-valued experts, so every sum order gives the same bits) and the swap DATA plane
(arena rows move in this process).

Acceptance pinned:
  * decode window + prefill chunk (3 sub-chunks, cold lookups through the cold-wave hook) equal the dense fp32
    reference bit for bit, with zero collectives;
  * a swap round (executor -> publish over the exchange -> peers apply at their next round start) leaves host,
    peer1 and peer2 with IDENTICAL tier maps, and the next rounds still equal the dense reference (data and
    tables moved together);
  * the publication is ordered, single-outstanding, and a diverged map is named, not silently served.
"""

from __future__ import annotations

import json
import os
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import formhp_wp11_kit as kit
from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_instruments import FormhpRoundCollector, parse_round_line
from flliper.srt.formhp_plan import FormHPExpertGeometry, FormHPPosts
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_control as ctl
from flliper.srt.layers.moe.expert_heat_migration import HeatMigrationConfig
from flliper.srt.layers.moe.formhp_swaps import STAGE_A, STAGE_B, SwapExecutorConfig
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

L, E, K, H = kit.L, kit.E, kit.K, kit.H
NEXT = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"
BASALT = "/srv/flliper/work/done/formhp-d-1025-heat-basalt-nvfp4.json"


# --------------------------------------------------------------------------
# tiny boot plan through the REAL solver
# --------------------------------------------------------------------------
def tiny_inputs(tmp_path, *, seed=0, heat=True, hidden=H, top_k=K, layers=L, experts=E, caps=(4096, 3072, 2048)):
    posts = FormHPPosts(dense_gib=0, embed_head_gib=0, mtp_gib=0, kv_bytes_per_token=0, context_tokens=1,
                        gdn_spec_state_gib=0, host_runtime_gib=0, peer_runtime_gib=0, dispatch_buffer_gib=0,
                        vision_gib=0, corridor_gib=0, dflash2_gib=0, dflash2_draft_kv_gib=0, source="tiny")
    geo = FormHPExpertGeometry(num_experts=experts, num_layers=layers, expert_layer_bytes=256 * 1024**2, source="tiny")
    prior = ""
    if heat:
        rng = np.random.default_rng(seed)
        path = os.path.join(str(tmp_path), "heat.json")
        with open(path, "w") as fh:
            json.dump({str(l): rng.random(experts).tolist() for l in range(layers)}, fh)
        prior = path
    return fc.BootInputs(caps, geometry=geo, posts=posts, hidden_size=hidden, top_k=top_k, heat_prior=prior)


def test_the_real_solver_buys_the_slots_and_the_heat_prior_deals_per_layer(tmp_path):
    boot = fc.solve_boot_plan(tiny_inputs(tmp_path))
    assert boot.capacity == {TIER_HOST: 4, TIER_PEER1: 3, TIER_PEER2: 2, TIER_CPU: 3} == dict(kit.COUNTS)
    t = boot.tables
    assert not all((t.tier_of[0] == t.tier_of[i]).all() for i in range(1, L))  # per layer, not one placement
    lines = fc.plan_lines(boot)
    assert any("host=4/4 peer1=3/3 peer2=2/2 cpu=3/3" in ln for ln in lines)
    assert any("RESIDENT 9 of 12" in ln for ln in lines)
    # each call hands out a FRESH map (every rank edits its own copy)
    a, b = boot.tier_map(), boot.tier_map()
    assert a.tier_of is not b.tier_of and torch.equal(a.tier_of, b.tier_of)


def test_the_solver_floor_beyond_the_model_is_refused_by_name_only_with_the_clip_switch_off(tmp_path, monkeypatch):
    # formhp-einecode LA12b (weaknesses are fixed, never refused): cards that buy more slots than the model has experts are CLIPPED (CPU tier empty);
    # FLLIPER_FORMHP_SLOTS_CLIP=0 is the named old refusal
    inp = tiny_inputs(tmp_path, caps=(9 * 1024, 9 * 1024, 9 * 1024))
    monkeypatch.setenv("FLLIPER_FORMHP_SLOTS_CLIP", "0")
    with pytest.raises(fc.FormhpConstructError, match="CPU tier would be empty"):
        fc.solve_boot_plan(inp)
    monkeypatch.delenv("FLLIPER_FORMHP_SLOTS_CLIP")
    boot = fc.solve_boot_plan(inp)
    assert boot.capacity[fc.TIER_CPU] == 0, "the default plans it: every expert on a card, the CPU tier empty"


@pytest.mark.skipif(not os.path.isdir(NEXT), reason="the NVFP4 checkpoint is not on this box")
def test_the_c2_plan_from_the_real_checkpoint_headers_and_the_basalt_prior():
    inp = fc.BootInputs((32607, 20480, 20480), heat_prior=BASALT if os.path.exists(BASALT) else "",
                        model_dir=NEXT, with_loader_plan=True)
    boot = fc.solve_boot_plan(inp)
    # FP8 dense + head priced at the checkpoint's measured FP8 set (formhp-fp8-1026); formhp-vision-1026: the tower
    # (measured 0.836 GiB from the visual.* headers) is booked on the HOST, so host 133 -> 126 and peer2 131 -> 137
    # formhp-slots-1026: measured posts (host runtime 4.56 at a 4096-row chunk, peers 1.36 + 0.08) and the vision encode
    # transient (1.93 GiB at the processor's 16.7 MP limit) next to the tower post -> 107 / 142 / 142 / 121
    # formhp-peercold-1026: each peer books its cold ring (32 x 2 x 2.64 MiB = 168.8 MiB) -> 107 / 140 / 140 / 125
    # formhp-review3-1031 (re-pin; bisect of this very assertion over the line's first-parent history, de8406bb8 .. 875fa5567, one plan per
    # sample): the pin above (104 / 140 / 140 / 128) was the line at de8406bb8 and went red in eight steps, every one an intended booking change:
    #   33388b876 (c2e7fd792, formhp-p2p 26.10.)       peers 140 -> 139 (169 MiB BAR1 swap region booked per 3080), cpu +2
    #   17aae94d2 (c888ebdb3, formhp-hostslots 26.10.) host 104 -> 113, cpu 130 -> 121 (no fixed 16384-row chunk post under the chunk room)
    #   0bc138a61 (formhp-push 26.10.)                 host 113 -> 111 (host-owned exchange-up region)
    #   b6ce17be3 (formhp-placeregress 27.10.)         host 111 -> 107 (prefill graph pool booked as measured, 440-454 MiB)
    #   a7a7a40e0 (formhp-peerpost 28.10.)             host 107 -> 108, peers 139 -> 136 (measured planned-vs-NVML gap 411 MiB)
    #   b41e13667 (formhp-vramledger 29.10.)           host 108 -> 102, peer1 136 -> 138, cpu 132 -> 136 (one exact booking per card)
    #   2eab684f8 (formhp-pdconc 30.10.)               host 102 -> 92, cpu 136 -> 146 (pdconc side thread's -472 MiB comes out of the expert space)
    #   bc166d928 (5e93e5dac, formhp-densebf16 30.10.) host 92 -> 67, cpu 146 -> 171 (dense set + head BF16 as in the checkpoint)
    # formhp-planfmt-1031 (9daf995de) and everything after bc166d928 leave the NVFP4 plan bit-identical (67 / 138 / 136 / 171 at 1bfeb6023 and 875fa5567).
    assert boot.capacity == {TIER_HOST: 67, TIER_PEER1: 138, TIER_PEER2: 136, TIER_CPU: 171}
    assert boot.plan.cards[0].carries_vision and not boot.plan.cards[2].carries_vision
    assert "measured vision" in boot.plan.posts.source
    assert abs(boot.plan.cold_gib - 171 * boot.plan.geometry.slot_gib) < 1e-9
    assert "measured dense FP8 set" in boot.plan.posts.source
    assert "MTP measured" in boot.posts_source  # the drafter post is READ from the headers
    lp = boot.loader_plan
    assert lp is not None and lp.total_tensors > 294_912  # a tensor COUNT (it used to be the byte total)
    assert lp.expert_bytes_per_tier[TIER_CPU] == 171 * boot.plan.geometry.slot_bytes
    assert boot.tables.num_layers == 48 and boot.tables.num_experts == 512


# --------------------------------------------------------------------------
# the world: exact integer experts, real chain
# --------------------------------------------------------------------------
class KitStore:
    """Swap data plane over the kit arenas (rows addressed by (layer, slot|cpu_row))."""

    def __init__(self, arenas):
        self.arenas = arenas

    def read(self, tier, layer, addr):
        return self.arenas[tier].rows[(layer, addr)]

    def write(self, tier, layer, addr, rec):
        self.arenas[tier].rows[(layer, addr)] = rec


class World:
    def __init__(self, tmp_path, *, door_rows=4, sub_chunk=8, swap_cfg=None, deadline_s=60.0, kind="exact", max_decode_rows=4):
        self.boot = fc.solve_boot_plan(tiny_inputs(tmp_path))
        self.W = kit.make_weights(kind)
        tmap = self.boot.tier_map()
        self.arenas = {t: kit.Arena(t, tmap, self.W) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU)}
        cpu = self.arenas[TIER_CPU]
        self.engine_calls = 0

        def engine(layer, x, rows, w):
            self.engine_calls += 1
            return fw.reference_masked_partial(cpu.apply, layer, x, rows, w)

        class Collect(FormhpRoundCollector):
            lines = []

            def finish_round(self_inner):
                line = super().finish_round()
                self.lines.append(line)
                return line

        self.lines = []
        self.collector = Collect(L)
        self.world = fc.construct_in_process(
            self.boot,
            host_experts=fw.ReferenceTierExperts(self.arenas[TIER_HOST].apply),
            peer_experts={1: fw.ReferenceTierExperts(self.arenas[TIER_PEER1].apply),
                          2: fw.ReferenceTierExperts(self.arenas[TIER_PEER2].apply)},
            cpu_engine=engine, door_rows=door_rows, sub_chunk_rows=sub_chunk, max_decode_rows=max_decode_rows,
            deadline_s=deadline_s, swap_cfg=swap_cfg, collector=self.collector,
            data_backend=_StoreBackend(KitStore(self.arenas)),
        )
        self.host = self.world.host.runtime
        self.world.start_peers()

    def forward(self, T, rnd=None, check=True):
        rnd = self.host.round_no if rnd is None else rnd
        outs = []
        for layer in range(L):
            h = kit.make_h(rnd, layer, T)
            ids, w = kit.make_route(rnd, layer, T)
            out = self.host.moe_forward(layer, h, ids, w, shared_out=kit.shared_out(self.W, h))
            if check:
                ref = kit.dense_reference(self.W, layer, h, ids, w)
                assert torch.equal(out.float(), ref.to(kit.DT).float()) or torch.equal(out.float(), ref), (rnd, layer)
            outs.append(out)
        return outs

    def close(self):
        self.world.close()
        assert not self.world.errors, self.world.errors


class _StoreBackend(fc.ArenaSwapBackend):
    pass


@pytest.fixture
def world(tmp_path):
    made = []

    def make(**kw):
        w = World(tmp_path, **kw)
        made.append(w)
        return w

    yield make
    for w in made:
        w.world.stop.set()
        for t in w.world.threads:
            t.join(10.0)
        w.world.host.close()


def test_boot_agreement_each_rank_derived_its_own_equal_map(world):
    w = world()
    maps = w.world.tier_maps
    assert maps["host"].tier_of is not maps["peer1"].tier_of  # three independent copies
    decls = w.world.declarations()
    fw.check_declarations(decls)
    assert len({d["tier_map"] for d in decls}) == 1 and decls[0]["collectives_per_layer"] == 0
    # a diverged copy fails the agreement by name
    maps["peer2"].tier_of[0, 0] = (maps["peer2"].tier_of[0, 0] + 1) % 4
    with pytest.raises(fw.FormhpSequenceDisagreement, match="tier_map"):
        w.world.check_boot_agreement()
    w.world.stop.set()


def test_decode_window_and_prefill_chunk_equal_the_dense_reference_with_zero_collectives(world):
    w = world(door_rows=4)
    with fw.CollectiveTrace(forbid=True).active() as trace:
        w.forward(3)  # decode: T <= door rows -> the CPU door every layer
        w.forward(21)  # prefill: 3 sub-chunks, T > door rows -> the WP9 cold-wave hook
    assert trace.ops == []
    w.close()
    assert w.world.host.cpu_service.poller.served == L  # decode window only
    cold = w.world.host.cold_wave
    assert cold.stats["calls"] >= L and cold.stats["waves"] >= L and cold.stats["experts"] > 0
    assert any(e.n_chunks == 3 for e in w.world.traces[0].events)
    fw.check_flag_agreement(w.world.traces[0], {1: w.world.traces[1], 2: w.world.traces[2]}, L)


def test_the_formhp_round_instrument_keeps_emitting_one_line_per_pass(world):
    w = world()
    for T in (3, 21, 2):
        w.forward(T)
    w.close()
    assert len(w.lines) == 3
    for i, line in enumerate(w.lines):
        rec = parse_round_line(line)
        assert rec is not None and int(rec["round"]) == i


def test_cold_wave_prefill_plans_every_touched_cold_expert_once(world):
    w = world(door_rows=1)
    layer, T = 0, 13
    h = kit.make_h(0, layer, T)
    ids, wt = kit.make_route(0, layer, T)
    cls = w.world.tier_maps["host"].classify(layer, ids.to(torch.int32))
    cpu_slots, cpu_w = fw.tier_inputs(cls, TIER_CPU, wt.float())
    hook = w.world.host.cold_wave
    got = hook(layer, h, cpu_slots, cpu_w)
    want = fw.reference_masked_partial(w.arenas[TIER_CPU].apply, layer, h, cpu_slots, cpu_w)
    assert torch.equal(got, want)
    touched = len(torch.unique(cpu_slots[cpu_slots >= 0]))
    assert hook.stats["experts"] == touched > 0
    w.world.stop.set()


# --------------------------------------------------------------------------
# swaps: the lockstep publish
# --------------------------------------------------------------------------
def hot_cfg():
    return SwapExecutorConfig(
        heat=HeatMigrationConfig(enabled=True, period_forwards=1, min_observations=1, decay=0.5,
                                 hysteresis=0.1, min_gain=1.0, max_swaps=4),
        expert_bytes=1000, max_bytes_per_step=64 * 2 * 1000,
    )


def _skewed_round(w, T=6):
    """One pass whose routing hits ONE peer/cpu expert per layer hard, so the planner wants it promoted."""
    rnd = w.host.round_no
    tm = w.world.tier_maps["host"]
    for layer in range(L):
        h = kit.make_h(rnd, layer, T)
        _ids, wt = kit.make_route(rnd, layer, T)
        cold = [e for e in range(E) if int(tm.tier_of[layer, e]) == TIER_CPU]
        peer = [e for e in range(E) if int(tm.tier_of[layer, e]) == TIER_PEER1]
        hot = [cold[0], peer[0]]
        ids = torch.tensor([[hot[0], hot[1], (cold[1] if cold[1] not in hot else cold[2])]] * T)
        out = w.host.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h))
        ref = kit.dense_reference(w.W, layer, h, ids, wt)
        assert torch.equal(out.float(), ref.to(kit.DT).float()) or torch.equal(out.float(), ref)


def _maps_equal(w):
    m = w.world.tier_maps
    return all(torch.equal(m["host"].tier_of, m[r].tier_of) and torch.equal(m["host"].slot_of, m[r].slot_of)
               and torch.equal(m["host"].cpu_row, m[r].cpu_row) for r in ("peer1", "peer2"))


def test_a_swap_round_updates_all_three_tier_maps_identically_and_the_results_stay_exact(world):
    w = world(swap_cfg=hot_cfg())
    driver, parts = w.world.host.driver, w.world.host
    before = fw.tier_map_fingerprint(w.world.tier_maps["host"])
    for _ in range(3):
        _skewed_round(w)
        rep = driver.step()  # between forwards: this IS the swap round
        if rep is not None and rep.programs:
            break
    assert rep is not None and rep.programs, "the skewed heat must have produced swaps"
    assert fw.tier_map_fingerprint(w.world.tier_maps["host"]) != before  # the host map really changed
    # the record is published; the peers apply it when their next round starts -> serve the next round
    assert parts.publisher.records == 1
    w.forward(3)  # layer 0 verifies the acks BEFORE collecting; later layers use the new map
    assert parts.control.expected_fp is None and parts.control.acked()
    assert _maps_equal(w)
    fps = {fw.tier_map_fingerprint(w.world.tier_maps[r]) for r in ("host", "peer1", "peer2")}
    assert len(fps) == 1
    # ... and the executor's own mirror (what it plans on) is the same table
    mirror = parts.executor.tables
    assert np.array_equal(mirror.tier_of, w.world.tier_maps["host"].tier_of.numpy())
    assert np.array_equal(mirror.slot_of, w.world.tier_maps["host"].slot_of.numpy())
    assert np.array_equal(mirror.cpu_row, w.world.tier_maps["host"].cpu_row.numpy())
    # data and tables moved together: results are still the dense reference, decode AND prefill
    w.forward(21)
    w.forward(2)
    w.close()
    assert parts.executor.stats.swaps > 0 and w.engine_calls > 0


def test_many_swap_rounds_keep_the_three_maps_equal(world):
    w = world(swap_cfg=hot_cfg())
    driver = w.world.host.driver
    steps = 0
    for _ in range(8):
        _skewed_round(w)
        rep = driver.step()
        steps += int(rep is not None and bool(rep.programs))
    w.forward(3)  # applies the last record
    assert steps >= 2 and _maps_equal(w)
    w.close()


def test_the_driver_skips_while_a_record_is_outstanding_and_mid_round(world):
    w = world(swap_cfg=hot_cfg())
    driver, host = w.world.host.driver, w.host
    _skewed_round(w)
    assert driver.step().programs  # record 1 published, peers have not applied it yet (no round started)
    _skewed_round(w, T=6)  # ... this round start applies it (peers poll their control inbox first)
    assert w.world.host.control.acked()
    # now a round that has begun: layer 0 only
    h = kit.make_h(host.round_no, 0, 3)
    ids, wt = kit.make_route(host.round_no, 0, 3)
    host.moe_forward(0, h, ids, wt)
    assert host.next_layer == 1
    assert driver.step() is None and driver.last_skip == "mid_round"
    for layer in range(1, L):
        host.moe_forward(layer, kit.make_h(host.round_no, layer, 3), *kit.make_route(host.round_no, layer, 3))
    w.close()


class _Unread:
    """The partner cards leave a published record alone while the block runs. (One that waits for a round takes a record over the moment it is
    published, so "not taken over yet" is otherwise a matter of which thread is quicker.)"""

    def __init__(self, w):
        self.controls = [p.control for p in w.world.peers.values()]

    def __enter__(self):
        for c in self.controls:
            c.apply_pending = lambda: 0

    def __exit__(self, *exc):
        for c in self.controls:
            del c.apply_pending


def test_a_card_that_waits_takes_a_record_over_at_once_and_then_holds_the_hosts_table(world):
    w = world(swap_cfg=hot_cfg())
    parts = w.world.host
    _skewed_round(w)
    rep = parts.driver.step()
    assert rep is not None and rep.programs
    deadline = time.monotonic() + 10.0
    while not parts.control.acked() and time.monotonic() < deadline:   # no round in between
        time.sleep(0.005)
    assert parts.control.acked() and _maps_equal(w)
    w.forward(3)
    w.close()


def test_a_second_record_cannot_overwrite_one_the_peer_has_not_read(world):
    w = world(swap_cfg=hot_cfg())
    parts = w.world.host
    _skewed_round(w)
    with _Unread(w):
        _second_record_is_refused(parts)
    w.forward(3)  # round start applies + acks; then the driver is free again
    assert parts.control.acked()
    w.close()


def _second_record_is_refused(parts):
    prog = parts.driver.step()
    assert prog is not None and prog.programs and not parts.control.acked()
    # a direct publish (bypassing the driver) while record 1 is unacked is refused by name
    with pytest.raises(ctl.FormhpPublishBusy):
        parts.publisher.publish(prog.programs)
    skips = parts.driver.skips["publish_busy"]
    assert parts.driver.step() is None and parts.driver.last_skip == "publish_busy"
    assert parts.driver.skips["publish_busy"] == skips + 1


def test_a_publish_with_a_window_in_flight_is_refused_by_name(world):
    w = world(swap_cfg=hot_cfg())
    parts, host = w.world.host, w.host
    _skewed_round(w)
    prog = parts.driver.step()
    assert prog.programs
    w.forward(3)
    h = kit.make_h(host.round_no, 0, 3)
    ids, wt = kit.make_route(host.round_no, 0, 3)
    host.moe_forward(0, h, ids, wt)  # mid-round
    with pytest.raises(ctl.FormhpPublishMidRound):
        parts.publisher.publish(prog.programs)
    for layer in range(1, L):
        host.moe_forward(layer, kit.make_h(host.round_no, layer, 3), *kit.make_route(host.round_no, layer, 3))
    w.close()


def test_a_peer_whose_map_diverged_is_named_not_served(world):
    w = world(swap_cfg=hot_cfg(), deadline_s=2.0)
    parts = w.world.host
    _skewed_round(w)
    with _Unread(w):
        rep = parts.driver.step()
        assert rep is not None and rep.programs
        # the record is out, the peers have not applied it yet: corrupt a cell the record does NOT touch on peer2
        touched = {(int(c[0]), int(c[1])) for c in parts.publisher.last_cells}
        layer, expert = next((l, e) for l in range(L) for e in range(E) if (l, e) not in touched)
        pm = w.world.tier_maps["peer2"]
        pm.slot_of[layer, expert] = int(pm.slot_of[layer, expert]) + 5
    # next round: peer2 applies the record, finds its fingerprint differs from the announced one, acks it and
    # raises; the host's ack check names the divergence BEFORE it would wait on the dead peer's partial
    with pytest.raises(ctl.FormhpTierMapDivergence, match="peer 2 .* map fingerprint"):
        w.forward(3, check=False)
    deadline = time.monotonic() + 5.0
    while not w.world.errors and time.monotonic() < deadline:
        time.sleep(0.01)
    assert any(isinstance(e, ctl.FormhpTierMapDivergence) for e in w.world.errors)  # the peer named it too
    with pytest.raises(fw.FormhpEpochBroken):  # the host epoch is poisoned, never silently continued
        w.host.moe_forward(1, kit.make_h(0, 1, 3), *kit.make_route(0, 1, 3))
    w.world.errors.clear()
    w.world.stop.set()


def test_control_cells_roundtrip_and_apply_is_idempotent(tmp_path):
    boot = fc.solve_boot_plan(tiny_inputs(tmp_path))
    m = boot.tier_map()
    cells = np.array([[0, 1, TIER_PEER1, 2, -1], [1, 5, TIER_CPU, -1, 0]], np.int32)
    ctl.apply_cells(m, cells)
    d1 = ctl.tier_map_digest(m)
    ctl.apply_cells(m, cells)
    assert ctl.tier_map_digest(m) == d1
    assert int(m.tier_of[0, 1]) == TIER_PEER1 and int(m.slot_of[0, 1]) == 2 and int(m.cpu_row[1, 5]) == 0
    with pytest.raises(ctl.FormhpControlError, match="outside"):
        ctl.apply_cells(m, np.array([[L, 0, 0, 0, -1]], np.int32))


def test_the_control_tail_is_sized_into_the_window_and_the_exchange_never_touches_it(tmp_path):
    boot = fc.solve_boot_plan(tiny_inputs(tmp_path))
    geo = fc.exchange_geometry(boot, sub_chunk_rows=8, max_decode_rows=4)
    lay = ctl.ControlLayout.of(geo)
    assert lay.base >= max(geo.required_host_window_bytes, geo.required_peer_window_bytes)
    assert geo.window_bytes >= lay.end and lay.base % 64 == 0
    assert geo.window_bytes > max(geo.required_host_window_bytes, geo.required_peer_window_bytes)


def test_transports_resolve_by_name_and_refuse_by_name():
    from flliper.srt.layers.moe import formhp_transport as ft

    fab = ft.InProcessFabric()
    assert isinstance(ft.make_exchange_transport("fabric", 0, fabric=fab), ft.FabricTransport)
    with pytest.raises(ft.FormhpTransportUnavailable, match="bar1="):
        ft.make_exchange_transport("bar1", 0)
    with pytest.raises(ft.FormhpTransportUnavailable, match="cuda_p2p"):
        ft.make_exchange_transport("cuda_p2p", 0)
    with pytest.raises(ft.FormhpTransportUnavailable, match="unknown"):
        ft.make_exchange_transport("rdma", 0)


def test_the_bar1_adapter_puts_payload_then_flag_on_one_stream_and_reads_its_window():
    """Against a fake Bar1Transport: payload put and flag put are both ``put`` on the SAME stream, in order, and
    the exchange runs over it end to end (the fake reads the posted bytes through the raw pointer, as the DMA
    engine would)."""
    import ctypes

    from flliper.srt.layers.moe import formhp_transport as ft
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2

    windows = {}

    class FakeBar1:
        def __init__(self):
            self.log = []

        def put(self, dst, source_ptr, nbytes, offset=0, stream=None):
            raw = ctypes.string_at(source_ptr, nbytes)
            windows[dst][offset: offset + nbytes] = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            self.log.append((dst, nbytes, offset, stream))

    geo = fc.exchange_geometry(fc.solve_boot_plan(_tiny_no_file()), sub_chunk_rows=8, max_decode_rows=4)
    ex, fakes = {}, {}
    for r in (0, 1, 2):
        fakes[r] = FakeBar1()
        recv = lambda n, r=r: windows.setdefault(r, torch.zeros(n, dtype=torch.uint8))
        tr = ft.make_exchange_transport("bar1", r, bar1=fakes[r], recv_window=recv, stream=7)
        ex[r] = FormhpExchangeV2(tr, geo, r, dtype=torch.bfloat16)
    assert ex[0].exchange_mode == "put" and ex[0].window is windows[0]
    h = torch.randn(3, H).to(torch.bfloat16)
    ids = torch.randint(0, E, (3, K), dtype=torch.int32)
    w = torch.rand(3, K)
    ex[0].place_request_chunk(1, h, ids, w, 0, 0, 0, 1)
    got = ex[1].await_request(0, 0, 0, deadline_s=1.0)
    assert torch.equal(got[0], h) and torch.equal(got[1], ids) and torch.equal(got[2], w)
    assert [x[3] for x in fakes[0].log[:2]] == [7, 7]  # payload then flag, one stream
    assert fakes[0].log[1][1] == 4  # the second put is the 4-byte flag
    assert fakes[1].log[-1][1] == 4 and fakes[1].log[-1][0] == 0  # the peer's consumed flag goes back to the host


def _tiny_no_file():
    import tempfile

    return tiny_inputs(tempfile.mkdtemp(), heat=False)


# --------------------------------------------------------------------------
# model-loader seams (qwen2_moe construction, qwen4_exp loader)
# --------------------------------------------------------------------------
def test_loader_seams_follow_the_tier_and_are_inert_without_formhp(tmp_path, monkeypatch):
    boot = fc.solve_boot_plan(tiny_inputs(tmp_path))
    fc.set_process_boot(None)
    assert fc.local_expert_count(512) == 512 and fc.expert_slot_for_load(0, 3) == 3
    assert fc.routed_expert_needed("model.language_model.layers.0.mlp.experts.3.gate_proj.weight", E)
    try:
        fc.set_process_boot(boot, "peer1")
        monkeypatch.setattr(fw, "formhp_active", lambda: False)
        assert fc.local_expert_count(512) == 512  # Form B off in the env: classic count
        monkeypatch.setattr(fw, "formhp_active", lambda: True)
        assert fc.local_expert_count(512) == 3 and fc.local_expert_count(512, is_nextn=True) == 512
        t = boot.tables
        for layer in range(L):
            mine = [e for e in range(E) if int(t.tier_of[layer, e]) == TIER_PEER1]
            slots = sorted(fc.expert_slot_for_load(layer, e) for e in mine)
            assert slots == [0, 1, 2]  # bijection onto the module's rows
            for e in range(E):
                need = fc.routed_expert_needed(
                    f"model.language_model.layers.{layer}.mlp.experts.{e}.down_proj.weight", E)
                assert need == (e in mine)
        # the fused shared expert (id == num_experts) and the drafter's own experts are never vetoed
        assert fc.routed_expert_needed(f"model.language_model.layers.0.mlp.experts.{E}.gate_proj.weight", E)
        assert fc.routed_expert_needed("mtp.layers.0.mlp.experts.5.gate_proj.weight", E)
        # a dense tensor is untouched
        assert fc.routed_expert_needed("model.language_model.layers.0.self_attn.q_proj.weight", E)
    finally:
        fc.set_process_boot(None)
