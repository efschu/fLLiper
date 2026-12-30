# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-1106 (S5c): a 5-card Form B boot is constructible -- the boot plan with two external V100 cards (their budgets from
FLLIPER_FORMHP_PEER_CARDS vram=, the rest of the experts on them, <= 128 per layer), the exchange of that plan, the detach board with
their slots, and the host side of the join (``formhp_v100_host.join_external_peers``) against two shm peer stubs that answer like
``formhp_v100_peer``: handshake -> pinned (window file + probe) -> serving + board SERVING. Only then a decode window goes to all four
partners and the host sums them; a prefill window goes to the prefill seats only (the x4 V100 takes none) and the host waits for
them only. Per-seat pull: the 3080s pull, the V100 seats push."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

import json
import os
import secrets
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_detach as fd
from flliper.srt import formhp_placement as fp
from flliper.srt import formhp_topology as topo
from flliper.srt.layers.moe import formhp_lane as fl
from flliper.srt.layers.moe import formhp_v100_host as vh
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2, plan_chunks
from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric

CARDS = ("name=3080a,prefill=1;name=3080b,prefill=1;"
         "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,swaps=0,lane_d=0,pull=0,vram=16384,bdf=0000:14:00.0;"
         "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=0,swaps=0,lane_d=0,pull=0,vram=16384,bdf=0000:11:00.0")


@pytest.fixture(autouse=True)
def _x4_decode_only_seat(monkeypatch):
    """formhp-pf2-1107: with FLLIPER_FORMHP_PF2_X4_PREFILL (default ON) a card string that omits ``prefill=`` gives the slow-link x4 prefill rows (compact), so
    the S5d prefill mirror of its experts on the x16 is not built. These cases pin the decode-only x4 seat that the mirror exists for."""
    monkeypatch.setenv("FLLIPER_FORMHP_PF2_X4_PREFILL", "0")


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv(topo.PEER_CARDS_ENV, CARDS)
    monkeypatch.setenv(topo.EXTERNAL_PEERS_ENV, "2")
    return tmp_path


def _boot():
    ext = topo.external_cards(2)
    assert [c.vram_mib for c in ext] == [16384, 16384] and ext[1].bdf == "0000:11:00.0"
    # S5d PREFILL MIRROR: the x16 holds the x4's experts too, so the TP cards must carry enough that the rest fits the x16
    inp = fc.BootInputs(budgets_mib=(40000, 20480, 20480) + tuple(c.vram_mib for c in ext), external_cards=2,
                        prefill_mirror=fc._mirror_cards(3, ext))
    assert inp.prefill_mirror == ((3, 4),)
    return fc.solve_boot_plan(inp)


def test_the_external_cards_take_the_rest_and_nothing_more(env):
    # formhp-v100prefdec-1107: the decode split of the external cards is BY CAPACITY whatever their prefill role (the sequential fill left the
    # second card EMPTY -- (114, 0) here -- a defect, removed)
    assert fc.fill_external((140, 130, 128, 200, 200), 2, 512) == (140, 130, 128, 57, 57)
    assert fc.fill_external((140, 130, 128, 60, 200), 2, 512) == (140, 130, 128, 26, 88)
    assert fc.fill_external((140, 130, 128, 60, 40), 2, 512) == (140, 130, 128, 60, 40)   # capacities bind, the rest stays a CPU rest
    assert fc.fill_external((140, 130, 128, 200, 200), 2, 512, ((3, 4),)) == (140, 130, 128, 57, 57)   # a mirror pair: the same split
    assert fc.fill_external((140, 130, 128), 0, 512) == (140, 130, 128)
    boot = _boot()
    t = boot.tables
    assert set(t.capacity) == {0, 1, 2, 3, 4, 5}
    tp = sum(t.capacity[k] for k in (0, 1, 2))
    assert t.capacity[4] + t.capacity[5] == 512 - tp - t.capacity[3]  # the V100s hold exactly what the TP cards cannot
    assert int((t.layer_counts(4) + t.layer_counts(5)).max()) <= vh.MAX_EXPERTS_PER_LAYER  # the x16's prefill view (S5d)
    with pytest.raises(ValueError, match="name no vram"):
        topo.external_cards(2, env={topo.PEER_CARDS_ENV: "prefill=1;prefill=1;prefill=1;prefill=0", topo.EXTERNAL_PEERS_ENV: "2"})


class _Rv:
    rank, world = 0, 3

    def gather(self, obj):
        return [obj]


class _FileTransport:
    """The stub peer's exchange transport: its own window is its shm file, the host's window is the host's shm file."""

    ordered_puts = True

    def __init__(self, rank, own, host_rank, host):
        self.rank, self.own, self.host_rank, self.host = rank, own, host_rank, host
        self._p = None

    def local_window(self, nbytes):
        return self.own[:nbytes]

    def stage(self, t):
        self._p = t

    def put(self, dst, source_ptr, nbytes, offset=0):
        assert dst == self.host_rank
        self.host[offset: offset + nbytes] = self._p.reshape(-1).view(torch.uint8)

    def set_flag(self, dst, offset, value):
        (self.host if dst == self.host_rank else self.own)[offset: offset + 4].view(torch.uint32).fill_(value % 2**32)

    def read_flag(self, offset):
        return int(self.own[offset: offset + 4].view(torch.uint32).item())


class _StubPeer(threading.Thread):
    """What formhp_v100_peer does at the protocol level: read the handshake, create + "pin" its window, probe behind the control tail,
    reply pinned, register its board slot (pid 0, BOOT), reply serving + board SERVING -- then serve exchange windows (fp16 pass)."""

    def __init__(self, shm, rank, delay=0.05, bad_probe=False):
        super().__init__(daemon=True)
        self.shm, self.rank, self.delay, self.bad_probe = shm, rank, delay, bad_probe
        self.err = None
        self.ex = None
        self.ready = threading.Event()

    def run(self):
        try:
            p = vh.handshake_path(self.shm, self.rank)
            t0 = time.monotonic()
            while not os.path.exists(p):
                if time.monotonic() - t0 > 20:
                    raise RuntimeError("no handshake")
                time.sleep(0.01)
            hs = json.load(open(p))
            g = hs["geometry"]
            win = vh.ShmWindow.create(vh.map_path(hs["peer_window"]["path"], self.shm), int(g["window_bytes"]) + 4096)
            probe = secrets.token_bytes(16)
            off = hs["control"]["end"]
            win.write(off, bytes(16) if self.bad_probe else probe)
            rep = {"schema": vh.REPLY_SCHEMA, "version": 1, "boot_id": hs["boot_id"], "rank": self.rank, "seat": hs["seat"],
                   "tier": hs["tier"], "state": "pinned", "error": None, "pid_host_ns": os.getpid(), "bdf": "stub",
                   "peer_window": win.descriptor(self.shm), "probe": {"offset": off, "hex": probe.hex()},
                   "fingerprint": {"layout": vh.layout_fingerprint(hs), "tier_map": hs["tier_map"]["fingerprint"]}}
            vh.write_json_atomic(vh.reply_path(self.shm, self.rank), rep)
            board = fd.DetachBoard(vh.map_path(hs["board"]["path"], self.shm), int(hs["board"]["world"]), create=False)
            board.set_state(self.rank, fd.STATE_BOOT, "stub booting")
            board.beat(self.rank)
            time.sleep(self.delay)  # "loading experts, capturing graphs"
            host = vh.ShmWindow.open(vh.map_path(hs["host_window"]["path"], self.shm))
            own_t = torch.frombuffer(win.mm, dtype=torch.uint8)
            host_t = torch.frombuffer(host.mm, dtype=torch.uint8)
            from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry

            geo = FormhpExchangeGeometry(**{k: (tuple(v) if k == "peers" else v) for k, v in g.items()})
            self.ex = FormhpExchangeV2(_FileTransport(self.rank, own_t, geo.host_rank, host_t), geo, self.rank, dtype=torch.bfloat16)
            rep.update(state="serving", experts=sum(len(v) for v in hs["experts"].values()))
            vh.write_json_atomic(vh.reply_path(self.shm, self.rank), rep)
            board.set_state(self.rank, fd.STATE_SERVING, "stub serving")
            board.beat(self.rank)
            self.ready.set()
        except Exception as exc:  # noqa: BLE001
            self.err = exc
            self.ready.set()


def _world(shm, boot, bad_probe=False):
    geo = fc.exchange_geometry(boot, sub_chunk_rows=16, max_decode_rows=8, buffer_depth=2, wire_slots=False, pdconc_lane=False)
    assert geo.peers == (1, 2, 3, 4)
    fab = InProcessFabric()
    host_t = vh.ShmHostTransport(fab, 0, os.path.join(shm, "formhp-host-window.win"))
    ex = {0: FormhpExchangeV2(host_t, geo, 0, dtype=torch.bfloat16)}
    for r in (1, 2):
        ex[r] = FormhpExchangeV2(FabricTransport(fab, r), geo, r, dtype=torch.bfloat16)
    board = fd.open_board(_Rv(), 3, directory=shm, external=2)
    board.register(0)
    stubs = {r: _StubPeer(shm, r, delay=(30.0 if bad_probe else 0.05), bad_probe=bad_probe and r == 4) for r in (3, 4)}
    for s in stubs.values():
        s.start()
    return geo, fab, ex, board, stubs


def test_construct_a_five_card_boot_and_join_two_external_v100_until_all_serving(env):
    shm = str(env)
    boot = _boot()
    geo, fab, ex, board, stubs = _world(shm, boot)
    cards = topo.peer_cards_from_env(4)
    tmap = boot.tier_map("cpu")
    # lane P = the prefill seats; push seats = the V100s (the 3080s keep their path)
    assert fl.apply_prefill_seats(ex[0], cards) == (1, 2, 3)
    ex[0].set_push_peers([3, 4])
    assert ex[0].push_peers == (3, 4)
    joined = vh.join_external_peers(ex[0], board, tmap, (3, 4), cards[2:], shm_dir=shm, boot_id="s5c", max_cells=vh.boot_max_cells(),
                                    model_dir="/m", peer_window_kind="shm", timeout_s=20.0)
    assert [(j.rank, j.seat, j.tier) for j in joined] == [(3, 2, 4), (4, 3, 5)]
    assert all(j.reply["state"] == "serving" for j in joined)
    assert all(board.state(r) == fd.STATE_SERVING for r in (3, 4)) and not os.path.exists(board.path)  # unlinked after the join
    for s in stubs.values():
        s.ready.wait(5)
        assert s.err is None, s.err
    # requests go to the external seats only now: one DECODE window to all four partners, summed in seat order
    gen = torch.Generator().manual_seed(5)
    T = 3
    h = torch.randn(T, geo.hidden_size, generator=gen).to(torch.bfloat16)
    ids = torch.randint(0, 512, (T, geo.top_k), generator=gen, dtype=torch.int32)
    w = torch.rand(T, geo.top_k, generator=gen)
    ex[0].send_request(h, ids, w, 2, 0)
    peers_ex = {1: ex[1], 2: ex[2], 3: stubs[3].ex, 4: stubs[4].ex}
    parts = {}
    for r, e in peers_ex.items():
        hr, ir, wr, n = e.await_request(2, 0, 0, deadline_s=5.0)
        assert torch.equal(hr, h) and torch.equal(ir, ids) and n == 1
        x = hr.to(torch.float16) if r in (3, 4) else hr  # the V100s compute in fp16, the wire stays bf16
        parts[r] = x.to(torch.float32) * (0.25 * r)
    for r in (4, 2, 3, 1):
        peers_ex[r].send_partial(parts[r], 2, 0, 0, 1, deadline_s=5.0)
    host = torch.full((T, geo.hidden_size), 0.5)
    total = ex[0].collect_partials(2, 0, host, 1, deadline_s=5.0)
    want = host.clone()
    for r in (1, 2, 3, 4):
        want += parts[r]
    assert torch.equal(total, want)
    # a PREFILL window: the prefill seats only (1, 2, 3); the host never waits for rank 4 (x4 V100, prefill=False)
    rows = 20
    plan = plan_chunks(rows, geo.prefill_sub_chunk_rows)
    hp = torch.randn(rows, geo.hidden_size, generator=gen).to(torch.bfloat16)
    ip = torch.randint(0, 512, (rows, geo.top_k), generator=gen, dtype=torch.int32)
    wp = torch.rand(rows, geo.top_k, generator=gen)
    hostp = torch.zeros(rows, geo.hidden_size)
    tot = hostp.clone()
    got = {}
    for k, (s0, c) in enumerate(plan):
        for r in ex[0].prefill_peers:
            ex[0].place_request_chunk(r, hp[s0: s0 + c], ip[s0: s0 + c], wp[s0: s0 + c], 3, 1, k, plan.n_chunks, deadline_s=5.0)
        for r in (1, 2, 3):
            hr, *_ = peers_ex[r].await_request(3, 1, k, deadline_s=5.0)
            got[(r, k)] = hr.to(torch.float32) * r
            peers_ex[r].send_partial(got[(r, k)], 3, 1, k, plan.n_chunks, deadline_s=5.0)
        ex[0].collect_chunk(3, 1, k, plan, tot, deadline_s=0.5)
    wantp = hostp.clone()
    for k, (s0, c) in enumerate(plan):
        for r in (1, 2, 3):
            wantp[s0: s0 + c] += got[(r, k)]
    assert torch.equal(tot, wantp)
    board.close()


def test_a_bad_probe_refuses_the_join_by_rank_bdf_and_state(env):
    shm = str(env)
    boot = _boot()
    geo, fab, ex, board, stubs = _world(shm, boot, bad_probe=True)
    cards = topo.peer_cards_from_env(4)
    with pytest.raises(vh.V100JoinError, match=r"probe at window offset .*rank 4, bdf 0000:11:00.0, last reply state pinned"):
        vh.join_external_peers(ex[0], board, boot.tier_map("cpu"), (3, 4), cards[2:], shm_dir=shm, boot_id="s5c",
                               max_cells=vh.boot_max_cells(), model_dir="/m", peer_window_kind="shm", timeout_s=20.0)
    board.close()


def test_a_silent_external_peer_times_out_by_name(env):
    shm = str(env)
    boot = _boot()
    geo = fc.exchange_geometry(boot, sub_chunk_rows=16, max_decode_rows=8, buffer_depth=2, wire_slots=False, pdconc_lane=False)
    fab = InProcessFabric()
    ex0 = FormhpExchangeV2(vh.ShmHostTransport(fab, 0, os.path.join(shm, "h.win")), geo, 0, dtype=torch.bfloat16)
    board = fd.open_board(_Rv(), 3, directory=shm, external=2)
    cards = topo.peer_cards_from_env(4)
    t = [0.0]
    with pytest.raises(vh.V100JoinError, match=r"no reply in state \['pinned'\].*rank 3, bdf 0000:14:00.0, last reply state None"):
        vh.join_external_peers(ex0, board, boot.tier_map("cpu"), (3, 4), cards[2:], shm_dir=shm, boot_id="s5c",
                               max_cells=vh.boot_max_cells(), model_dir="/m", peer_window_kind="shm", timeout_s=1.0,
                               clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s))
    board.close()


def test_push_seats_and_pulled_seats_mix_and_v2_is_unchanged():
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry

    base = dict(host_rank=0, peers=(1, 2, 3, 4), hidden_size=16, top_k=2, dtype_bytes=2, max_decode_rows=4,
                prefill_sub_chunk_rows=3, buffer_depth=2, layers_per_round=48, window_bytes=1)
    p = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(p.required_host_window_bytes, p.required_peer_window_bytes) * 4  # room for the pull area
    g = FormhpExchangeGeometry(**base)
    assert g.pull_depth >= 1

    class PullFabric(FabricTransport):
        pull_partials = True

    fab = InProcessFabric()
    ex = {r: FormhpExchangeV2(PullFabric(fab, r) if r != 0 else PullFabric(fab, 0), g, r, dtype=torch.bfloat16) for r in (0, 1, 2)}
    for r in (3, 4):  # the V100 seats: their own exchange pushes (pull_partials false)
        ex[r] = FormhpExchangeV2(FabricTransport(fab, r), g, r, dtype=torch.bfloat16)
    assert ex[0].pull and ex[1].pull and not ex[3].pull
    assert all(ex[0]._pulled(s) for s in range(4))  # v2-shaped: no push seat -> every seat pulled as before
    ex[0].set_push_peers([3, 4])
    assert [ex[0]._pulled(s) for s in range(4)] == [True, True, False, False]
    gen = torch.Generator().manual_seed(1)
    rows = 7
    plan = plan_chunks(rows, 3)
    h = torch.randn(rows, 16, generator=gen).to(torch.bfloat16)
    ids = torch.randint(0, 512, (rows, 2), generator=gen, dtype=torch.int32)
    w = torch.rand(rows, 2, generator=gen)
    host = torch.randn(rows, 16, generator=gen)
    total = host.clone()
    got = {}
    for k, (s0, c) in enumerate(plan):
        for r in (1, 2, 3, 4):
            ex[0].place_request_chunk(r, h[s0: s0 + c], ids[s0: s0 + c], w[s0: s0 + c], 9, 2, k, plan.n_chunks, deadline_s=5.0)
        for r in (4, 3, 2, 1):
            hr, *_ = ex[r].await_request(9, 2, k, deadline_s=5.0)
            got[(r, k)] = hr.to(torch.float32) * (r + 0.5)
            ex[r].send_partial(got[(r, k)], 9, 2, k, plan.n_chunks, deadline_s=5.0)
        ex[0].collect_chunk(9, 2, k, plan, total, deadline_s=5.0)
    want = host.clone()
    for k, (s0, c) in enumerate(plan):
        for r in (1, 2, 3, 4):
            want[s0: s0 + c] += got[(r, k)]
    assert torch.equal(total, want)
    assert ex[0].stats.get("arrival_collects", 0) == plan.n_chunks  # the pulled seats' arrival-order path took every chunk
