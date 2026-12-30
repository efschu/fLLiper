#!/usr/bin/env python3
"""S4c: golden handshakes of the two V100 experts peers, built from the REAL flliper classes (no V100 needed).

Run where flliper imports (build machine, CPU only):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=python ~/rigtest/venv/bin/python tools/v100/v100_peer_golden_handshake.py [--out tools/v100/golden]

What it builds (the first N=4 boot, plan 06.11. §10):
  * FormhpExchangeGeometry: host rank 0, peers 1, 2 (3080), 3 (V100 x16 0000:14:00.0, seat 2, tier 4, prefill) and 4 (V100 x4
    0000:11:00.0, seat 3, tier 5, prefill=False); the production ring (depth 4, bf16 wire slots, decode bf16), 2048-row
    prefill sub-chunks, 8 decode rows, 48 layers, the control tail of formhp_control.DEFAULT_MAX_CELLS cells.
  * ExpertTierMap from formhp_placement.deal_placement over a seeded heavy-tailed heat table, capacities 138 / 136 / 136 /
    50 / 50 per layer (2 CPU-tier experts left: formhp_placement.PlacementTables.validate refuses an EMPTY CPU tier --
    ``set(slot_of[cpu_mask]) != {NO_SLOT}`` is also true for the empty set; host side, reported S4c), cold_tiers=(5,): the x4 V100 holds the coldest 50 experts of every layer.
  * The handshake via formhp_v100_host.build_handshake (the host's own writer) with shm windows and a board given RELATIVE to
    the shm dir, so the emulator (tools/v100/v100_peer_emulator.py) can use the file as is in any test directory.

Checks (exit 1 on any failure), so the V100 side may trust the golden files:
  * formhp_v100_peer.validate_handshake accepts both; layout fingerprints equal the host's;
  * the peer's protocol definitions ARE the real ones (einecode S2: imported, identity): peer_tier, seq_of; the digest, slot_use + counter base,
    ControlLayout offsets and part/req chunk bytes it checks the handshake with equal what the real classes give;
  * named refusals of the peer validator on mutated copies (seat, tier, a map offset, the tier-map digest, pull_partials, a
    foreign expert of this tier).
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MODEL_DIR = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"  # host path (the V100 peers run there)
RANKS = {3: dict(bdf="0000:14:00.0", prefill=True), 4: dict(bdf="0000:11:00.0", prefill=False)}
CAPACITY = {0: 138, 1: 136, 2: 136, 4: 50, 5: 50}
BOARD = "formhp-detach-v100.board"


def load_peer():
    """The peer as the tree's normal module (einecode S2: one instance, no import by file path); flliper must import (PYTHONPATH=python)."""
    return importlib.import_module("flliper.srt.layers.moe.formhp_v100_peer")


def geometry():
    from flliper.srt.layers.moe.formhp_control import DEFAULT_MAX_CELLS, geometry_with_control
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry

    base = dict(host_rank=0, peers=(1, 2, 3, 4), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=8,
                prefill_sub_chunk_rows=2048, buffer_depth=4, layers_per_round=48, window_bytes=1, prefill_partial_bytes=2,
                decode_partial_bytes=2, partial_slot_bytes=2)
    p = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(p.required_host_window_bytes, p.required_peer_window_bytes)
    g = geometry_with_control(FormhpExchangeGeometry(**base), DEFAULT_MAX_CELLS)
    bad = g.layout_violation()
    if bad:
        raise SystemExit(f"layout_violation: {bad}")
    return g, DEFAULT_MAX_CELLS


def tier_map():
    from flliper.srt import formhp_placement as fp
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    rng = np.random.default_rng(1106)
    heat = np.floor(rng.pareto(1.1, size=(48, 512)) * 1000)  # heavy tail like the measured NF heat (few hot, long cold tail)
    t = fp.deal_placement(heat, CAPACITY, 512, 48, heat_source="v100-golden-1106", cold_tiers=(5,))
    return ExpertTierMap.from_placement(t, device="cpu")


def build(rank, g, max_cells, tm):
    from flliper.srt.layers.moe import formhp_v100_host as vh
    from flliper.srt.layers.moe.formhp_control import ControlLayout

    end = ControlLayout.of(g, max_cells).end
    return vh.build_handshake(
        geometry=g, rank=rank, boot_id="golden-s4c-1106", tier_map=tm, prefill=RANKS[rank]["prefill"], max_cells=max_cells,
        counter_base=0x7FFFFF00,  # near the half-space edge: the emulator's rounds cross the signed boundary
        host_window={"kind": "shm", "path": f"formhp-v100-host-r{rank}.win", "size": end},
        peer_window={"kind": "shm", "path": f"formhp-v100-peer-r{rank}.win"},
        board_path=BOARD, board_world=5, model_dir=MODEL_DIR, deadline_s=10.0, host_timeout_s=30.0)


def cross_check(P, hs, g, max_cells, tm, fails):
    from flliper.srt import formhp_placement as fp
    from flliper.srt.layers.moe import formhp_v100_host as vh
    from flliper.srt.layers.moe.formhp_control import ControlLayout, tier_map_digest

    def ok(cond, what):
        if not cond:
            fails.append(f"r{hs['rank']}: {what}")

    v = P.validate_handshake(json.loads(json.dumps(hs)))
    ok(v["layout_fp"] == vh.layout_fingerprint(hs), "layout fingerprint peer != host")
    ok(v["tier_fp"] == tier_map_digest(tm).hex(), "tier-map digest peer != formhp_control.tier_map_digest")
    ok(P.peer_tier is fp.peer_tier, "peer_tier is not formhp_placement's")
    pg = v["geometry"]
    cb = hs["flags"]["counter_base"]
    for (r, L, k) in ((0, 0, 0), (1, 47, 0), (7, 3, 5), (123456, 11, 9), (2 ** 26 + 3, 40, 0)):
        want = (cb + g.slot_use(r, L, k)) % 2 ** 32
        ok(pg.use(cb, r, L, k) == want, f"use({r},{L},{k}) {pg.use(cb, r, L, k)} != {want}")
        from flliper.srt.layers.moe.formhp_exchange import seq_of
        ok(P.seq_of is seq_of, "seq_of is not formhp_exchange's")
    for rows, n in ((1, 1), (8, 1), (9, 1), (2048, 3)):
        ok(pg.is_prefill(rows, n) == g.is_prefill_window(rows, n), f"is_prefill({rows},{n})")
    lay = ControlLayout.of(g, max_cells)
    seat = hs["seat"]
    ok((v["control"]["inbox_flag"], v["control"]["inbox_header"], v["control"]["inbox_cells"], v["control"]["ack_flag"],
        v["control"]["ack_fp"], v["control"]["end"]) == (lay.inbox_flag, lay.inbox_header, lay.inbox_cells, lay.ack_flag(seat),
                                                         lay.ack_fp(seat), lay.end), "ControlLayout offsets")
    ok(hs["flags"]["part_chunk_bytes"] == g.part_chunk_bytes, "part_chunk_bytes")
    ok(hs["peer_window_map"]["req_chunk_bytes"] == g.req_chunk_bytes, "req_chunk_bytes")
    n = sum(len(x) for x in hs["experts"].values())
    ok(all(len(x) == CAPACITY[hs["tier"]] for x in hs["experts"].values()), f"experts per layer != {CAPACITY[hs['tier']]}")
    # named refusals on mutated copies
    muts = [("seat", lambda h: h.__setitem__("seat", h["seat"] ^ 1), "seat"),
            ("tier", lambda h: h.__setitem__("tier", 3), "tier"),
            ("map", lambda h: h["peer_window_map"]["req_slots"].__setitem__(1, h["peer_window_map"]["req_slots"][1] + 16),
             "peer_window_map.req_slots"),
            ("digest", lambda h: h["tier_map"].__setitem__("fingerprint", "00" * 8), "tier_map.fingerprint"),
            ("pull", lambda h: h["flags"].__setitem__("pull_partials", True), "pull_partials"),
            ("foreign", lambda h: h["experts"].__setitem__("5", h["experts"]["5"][1:]), "does not load them"),
            ("lane_d", lambda h: h.__setitem__("lane_d", {}), "lane_d")]
    for name, f, needle in muts:
        h2 = copy.deepcopy(hs)
        f(h2)
        try:
            P.validate_handshake(h2)
            fails.append(f"r{hs['rank']}: mutation {name} was accepted")
        except P.V100PeerError as exc:
            ok(needle in str(exc), f"mutation {name}: refusal does not name {needle!r}: {exc}")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "golden"))
    a = ap.parse_args()
    P = load_peer()
    g, max_cells = geometry()
    tm = tier_map()
    os.makedirs(a.out, exist_ok=True)
    fails = []
    from flliper.srt.layers.moe import formhp_v100_host as vh

    for rank in RANKS:
        hs = build(rank, g, max_cells, tm)
        n = cross_check(P, hs, g, max_cells, tm, fails)
        path = os.path.join(a.out, f"formhp_v100_handshake_golden_r{rank}_s4c.json")
        vh.write_json_atomic(path, hs)
        print(f"rank {rank}: seat {hs['seat']} tier {hs['tier']} prefill {hs['prefill']} experts {n} ({n // 48}/layer) "
              f"window {g.window_bytes} B control end {hs['control']['end']} layout {vh.layout_fingerprint(hs)} "
              f"tier map {hs['tier_map']['fingerprint']} buckets {hs['decode_buckets']} -> {path}")
    print(f"geometry: {json.dumps(hs['geometry'], sort_keys=True)}")
    if fails:
        print("FAIL:\n  " + "\n  ".join(fails))
        return 1
    print("GOLDEN OK: validate_handshake accepts both, arithmetic equals the real classes, 7 mutations refused by name")
    return 0


if __name__ == "__main__":
    sys.exit(main())
