# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-1106 (S5b, E): the host side of an external V100 partner's join -- handshake from the REAL classes (exchange
geometry, ControlLayout, the placement's tier map), the shm variant of both windows, reply / probe / fingerprint checks, refusals
by name. The golden handshakes (``formhp_v100_handshake_golden_r3_1106.json`` V100 x16, ``..._r4_1106.json`` V100 x4 prefill=False)
are what the V100 peer's ``validate_handshake`` is checked against on the V100; this test pins that the host still writes them
byte for byte (regenerate: ``FLLIPER_V100_GOLDEN_WRITE=1``)."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import json
import os
import secrets

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt import formhp_placement as fp
from flliper.srt.layers.moe import formhp_v100_host as vh
from flliper.srt.layers.moe.formhp_control import ControlLayout, geometry_with_control
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN = {3: os.path.join(HERE, "formhp_v100_handshake_golden_r3_1106.json"),
          4: os.path.join(HERE, "formhp_v100_handshake_golden_r4_1106.json")}
MAX_CELLS = vh.boot_max_cells()  # EXCHANGE_KW: the value the host boots with (1024 without the KV elastic)


def _geometry():
    """The first N=4 boot's exchange: host 0, 3080s 1 / 2, V100 x16 = rank 3, V100 x4 = rank 4; the production ring (depth 4, bf16
    slots), 48 layers, the control tail."""
    base = dict(host_rank=0, peers=(1, 2, 3, 4), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=8,
                prefill_sub_chunk_rows=2048, buffer_depth=4, layers_per_round=48, window_bytes=1, prefill_partial_bytes=2,
                decode_partial_bytes=2, partial_slot_bytes=2)
    p = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(p.required_host_window_bytes, p.required_peer_window_bytes)
    return geometry_with_control(FormhpExchangeGeometry(**base), MAX_CELLS)


def _tier_map():
    rng = np.random.default_rng(1106)
    heat = np.floor(rng.pareto(1.2, size=(48, 512)) * 1000)
    cap = {0: 130, 1: 130, 2: 130, 4: 82, 5: 40}  # S5d: the x16 holds its 82 + the x4's 40 = 122 <= 128 per layer
    t = fp.deal_placement(heat, cap, 512, 48, heat_source="golden-1106", cold_tiers=(5,))
    return ExpertTierMap.from_placement(t, device="cpu")


def _handshake(rank, shm_dir, *, boot_id="golden-1106", host_win=None, peer_win=None):
    g = _geometry()
    ctl_end = ControlLayout.of(g, MAX_CELLS).end
    return vh.build_handshake(
        geometry=g, rank=rank, boot_id=boot_id, tier_map=_tier_map(), prefill=(rank != 4), max_cells=MAX_CELLS, counter_base=0,
        host_window=host_win or {"kind": "shm", "path": f"formhp-v100-host-r{rank}.win", "size": ctl_end},
        peer_window=peer_win or {"kind": "shm", "path": f"formhp-v100-peer-r{rank}.win"},
        board_path="formhp-detach-golden.board", board_world=5, model_dir="/models/nf-nvfp4", deadline_s=300.0,
        host_timeout_s=60.0, decode_buckets=(1, 2, 4, 6, 8), prefill_tiers=((5,) if rank == 3 else ()))


@pytest.mark.parametrize("rank", [3, 4])
def test_the_golden_handshake_is_what_the_host_writes(rank, tmp_path):
    hs = _handshake(rank, str(tmp_path))
    if os.environ.get("FLLIPER_V100_GOLDEN_WRITE") == "1":
        vh.write_json_atomic(GOLDEN[rank], hs)
    with open(GOLDEN[rank]) as f:
        want = json.load(f)
    assert json.loads(json.dumps(hs, sort_keys=True)) == want


@pytest.mark.parametrize("rank", [3, 4])
def test_the_handshake_carries_the_real_classes_numbers(rank, tmp_path):
    g = _geometry()
    hs = _handshake(rank, str(tmp_path))
    seat = g.seat_of(rank)
    assert (hs["seat"], hs["tier"], hs["prefill"]) == (seat, fp.peer_tier(seat), rank != 4) == ((2, 4, True) if rank == 3 else (3, 5, False))
    assert hs["host_window_map"] == g.host_window_map() and hs["peer_window_map"] == g.peer_window_map()
    lay = ControlLayout.of(g, MAX_CELLS)
    assert hs["control"]["ack_flag"] == lay.ack_flag(seat) and hs["control"]["ack_fp"] == lay.ack_fp(seat)
    assert hs["control"]["end"] == lay.end <= g.window_bytes
    assert hs["flags"] == {"counter_base": 0, "max_uses_per_window": 64, "buffer_depth": 4, "part_chunk_bytes": g.part_chunk_bytes,
                           "partial_dtype": {"decode": "bf16", "prefill": "bf16"}, "pull_partials": False}
    tm = _tier_map()
    from flliper.srt.layers.moe.formhp_control import tier_map_digest

    assert hs["tier_map"]["fingerprint"] == tier_map_digest(tm).hex()  # the digest the control acks carry
    tier = hs["tier"]
    pf = (5,) if rank == 3 else ()  # S5d PREFILL MIRROR: the x16 also loads the x4's experts
    assert hs.get("prefill_tiers", []) == list(pf)
    for L in range(48):
        own = [int(e) for e in np.flatnonzero(tm.tier_of[L].numpy() == tier)]
        mirrored = [int(e) for e in np.flatnonzero(np.isin(tm.tier_of[L].numpy(), pf))] if pf else []
        # formhp-einecode-s5a-1110: the own tier's experts in the HOST's slot order (row i = slot i), the mirrored ones behind them in id order
        assert hs["experts"][str(L)] == sorted(own, key=lambda e: (int(tm.slot_of[L, e]), e)) + mirrored
        assert len(hs["experts"][str(L)]) <= 128
    assert "lane_d" not in hs and hs["decode_buckets"] == [1, 2, 4, 6, 8]
    assert hs["control"]["max_cells"] == MAX_CELLS == 1024


@pytest.mark.parametrize("rank", [3, 4])
def test_the_arena_row_of_an_own_tier_expert_is_the_hosts_slot_formhp_einecode_s5a_1110(rank, tmp_path):
    """The shared PeerSwapData lands into / exports out of the slot the HOST names: the handshake's list is positional (index = arena row), so on a
    freshly dealt map (slots 0..n-1) row i holds the expert whose slot_of is i -- for every layer, every own-tier expert. Mutant: the old sorted-by-id list."""
    hs = _handshake(rank, str(tmp_path))
    tm = _tier_map()
    tier = hs["tier"]
    for L in range(48):
        ids = hs["experts"][str(L)]
        own = [e for e in ids if int(tm.tier_of[L, e]) == tier]
        assert ids[:len(own)] == own                                              # the own tier first, the mirrored ones behind
        assert [int(tm.slot_of[L, e]) for e in own] == list(range(len(own)))     # row i == slot i
    assert any(hs["experts"][str(L)] != sorted(hs["experts"][str(L)]) for L in range(48))   # (the heat order is not the id order: the test can tell)


def test_refusals_by_name(tmp_path):
    g = _geometry()
    with pytest.raises(vh.V100JoinError, match="not a peer"):
        _handshake(0, str(tmp_path))
    with pytest.raises(vh.V100JoinError, match="not the max_cells the exchange was built with"):
        vh.build_handshake(geometry=g, rank=3, boot_id="x", tier_map=_tier_map(), prefill=True, max_cells=MAX_CELLS * 64,
                           counter_base=0, host_window={"kind": "shm", "path": "h", "size": 1 << 30},
                           peer_window={"kind": "shm", "path": "p"}, board_path="b", board_world=5, model_dir="m", deadline_s=1.0,
                           host_timeout_s=1.0)
    with pytest.raises(vh.V100JoinError, match="control end"):
        _handshake(3, str(tmp_path), host_win={"kind": "shm", "path": "x", "size": 64})
    with pytest.raises(vh.V100JoinError, match="page aligned"):
        _handshake(3, str(tmp_path), host_win={"kind": "bar1", "bdf": "0000:01:00.0", "bar1_offset": 100,
                                               "size": ControlLayout.of(g, MAX_CELLS).end})
    rng = np.random.default_rng(0)
    heat = np.floor(rng.pareto(1.2, size=(48, 512)) * 1000)
    fat = ExpertTierMap.from_placement(fp.deal_placement(heat, {0: 100, 1: 100, 2: 100, 4: 200}, 512, 48), device="cpu")
    with pytest.raises(vh.V100JoinError, match="at most 128"):
        vh.build_handshake(geometry=g, rank=3, boot_id="x", tier_map=fat, prefill=True, max_cells=MAX_CELLS, counter_base=0,
                           host_window={"kind": "shm", "path": "h", "size": 1 << 30}, peer_window={"kind": "shm", "path": "p"},
                           board_path="b", board_world=5, model_dir="m", deadline_s=1.0, host_timeout_s=1.0)


def _fake_peer_reply(shm, hs, *, state="pinned", probe_ok=True, boot_id=None, layout=None):
    """What formhp_v100_peer.V100Peer writes: its shm window (map_path of the handshake's peer_window), the probe behind the control
    tail, the reply with the fingerprints it computed over the handshake it read."""
    with open(vh.handshake_path(shm, hs["rank"])) as f:
        got = json.load(f)
    size = got["control"]["end"] + 4096
    win = vh.ShmWindow.create(vh.map_path(got["peer_window"]["path"], shm), size)
    probe = secrets.token_bytes(16)
    off = got["control"]["end"]
    win.write(off, probe)
    reply = {"schema": vh.REPLY_SCHEMA, "version": 1, "boot_id": boot_id or got["boot_id"], "rank": got["rank"], "seat": got["seat"],
             "tier": got["tier"], "state": state, "error": None if state != "error" else "experts did not load",
             "pid_host_ns": 1, "bdf": "0000:11:00.0", "peer_window": win.descriptor(shm),
             "probe": {"offset": off, "hex": (probe if probe_ok else bytes(16)).hex()},
             "fingerprint": {"layout": layout or vh.layout_fingerprint(got), "tier_map": got["tier_map"]["fingerprint"]},
             "experts": sum(len(v) for v in got["experts"].values()), "vram": {"plan_mib": 1, "free_mib": 1}, "graphs": [1, 8],
             "t_ns": 1}
    vh.write_json_atomic(vh.reply_path(shm, got["rank"]), reply)
    return win


def test_the_shm_join_round_trip_checks_probe_fingerprints_and_states(tmp_path):
    shm = str(tmp_path)
    g = _geometry()
    host_win = vh.ShmWindow.create(os.path.join(shm, "formhp-v100-host-r4.win"), ControlLayout.of(g, MAX_CELLS).end)
    hs = _handshake(4, shm, boot_id="boot-a", host_win=host_win.descriptor(shm))
    vh.write_handshake(shm, hs)
    assert vh.read_reply(shm, 4, "boot-a") is None  # no reply yet
    t = [0.0]
    clk, slp = (lambda: t[0]), (lambda s: t.__setitem__(0, t[0] + s))
    with pytest.raises(vh.V100JoinError, match="no reply in state"):
        vh.wait_reply(shm, 4, "boot-a", ("pinned",), 0.2, clock=clk, sleep=slp)
    pwin = _fake_peer_reply(shm, hs, boot_id="boot-old")  # an earlier boot's reply is ignored
    assert vh.read_reply(shm, 4, "boot-a") is None
    pwin.close()
    pwin = _fake_peer_reply(shm, hs)
    r = vh.wait_reply(shm, 4, "boot-a", ("pinned",), 1.0, clock=clk, sleep=slp)
    vh.check_reply(hs, r)
    mapped = vh.ShmWindow.open(vh.map_path(r["peer_window"]["path"], shm))
    vh.check_probe(r, mapped.read)  # read back THROUGH the host's own mapping
    pwin.close()
    pwin = _fake_peer_reply(shm, hs, probe_ok=False)
    r = vh.read_reply(shm, 4, "boot-a")
    with pytest.raises(vh.V100JoinError, match="probe at window offset"):
        vh.check_probe(r, vh.ShmWindow.open(vh.map_path(r["peer_window"]["path"], shm)).read)
    pwin.close()
    pwin = _fake_peer_reply(shm, hs, layout="0" * 16)
    with pytest.raises(vh.V100JoinError, match="layout fingerprint"):
        vh.check_reply(hs, vh.read_reply(shm, 4, "boot-a"))
    pwin.close()
    pwin = _fake_peer_reply(shm, hs, state="error")
    with pytest.raises(vh.V100JoinError, match="reported error: experts did not load"):
        vh.wait_reply(shm, 4, "boot-a", ("serving",), 1.0, clock=clk, sleep=slp)
    pwin.close()
    pwin = _fake_peer_reply(shm, hs, state="serving")
    assert vh.wait_reply(shm, 4, "boot-a", ("pinned",), 1.0, clock=clk, sleep=slp)["state"] == "serving"
    assert vh.map_path("/c/shm/x.win", shm, env={"FLLIPER_V100_PATH_MAP": "/c/shm=/h/shm"}) == "/h/shm/x.win"
    pwin.close()
    host_win.close()
    mapped.close()
