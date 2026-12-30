"""formhp-zc3-1027: zero-copy on ALL THREE GPUs -- the 3080s compute their share of the CPU tier from the shared arena, the host
takes those rows out of the door request; the shared board keeps every window on ONE owner table (announcement ring, double-buffered
tables, a rewritten row back to the door in both)."""

import types

import pytest

import numpy as np
import torch

from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as A
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_zc as Z
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

N_EMBD, N_FF, TOPK = 2560, 640, 8


def _expert(g, sg=0.02, su=0.03, sd=0.05):
    gu = torch.randint(0, 256, (2 * N_FF, N_EMBD // 64, 36), dtype=torch.uint8, generator=g)
    dn = torch.randint(0, 256, (N_EMBD, N_FF // 64, 36), dtype=torch.uint8, generator=g)
    return A.ExpertGGML(gu.contiguous(), dn.contiguous(), sg, su, sd)


def _world(L=2, R=8, ready=(True, True)):
    """The host's CPU tier relocated into a (single-process) shared board, published, both peers' READY words as given."""
    g = torch.Generator().manual_seed(7)
    arenas = {l: [_expert(g, sg=0.01 + 0.001 * r, su=0.02 + 0.001 * r, sd=0.03 + 0.001 * r) for r in range(R)] for l in range(L)}
    sh = PC.create_local(PC.ColdShare.layout_for(arenas))
    PC.relocate_into_share(sh, arenas, threads=1)
    sh.zc_ctl[0] = Z.ZC_READY if ready[0] else 0  # a peer may be READY before the host publishes: publish keeps the word
    inside, outside = sh.publish(arenas)
    assert inside == L * R and outside == 0
    assert int(sh.zc_ctl[0]) == (Z.ZC_READY if ready[0] else 0)
    sh.zc_ctl[1] = Z.ZC_READY if ready[1] else 0
    zc = Z.ZcHost(arenas, device="cpu", layers=L, hidden=N_EMBD, top_k=TOPK, max_rows=8, ptr_fn=lambda p: p, z_max=8, share=sh)
    zc.split_captured = True
    E = 3 * R
    tier = np.zeros((L, E), dtype=np.int64)
    cpu_row = np.full((L, E), -1, dtype=np.int64)
    for l in range(L):
        for j, e in enumerate(range(E - R, E)):
            tier[l, e] = 3
            cpu_row[l, e] = j
    heat = np.ones((L, E))
    heat[:, E - R:] = np.arange(R, 0, -1)  # row 0 hottest
    return arenas, sh, zc, tier, cpu_row, heat


BS6_DOOR = {"req_mean_us": 1803.0, "per_expert_us": 80.0, "fixed_us": 40.0}  # formb94 GRAPHCLOCK door_tier_us 1803: ~22 experts


def test_the_board_carries_the_zc_section_and_publish_fills_the_scales():
    arenas, sh, zc, *_ = _world()
    assert sh.zc_owner.shape == (2, 2, 8) and sh.zc_scale.shape == (3, 2, 8) and sh.zc_ring.shape == (PC.ZC_RING,)
    assert PC.ZC_RING == Z.ZC_RING and PC.VERSION == 7
    end = sh.zc_ctl.ctypes.data + sh.zc_ctl.nbytes - sh.base_ptr()
    assert end <= sh.data_off  # the board never overlaps the arena rows
    assert np.allclose(sh.zc_scale[:, 1, 3], (arenas[1][3].sg, arenas[1][3].su, arenas[1][3].sd))
    assert int(sh.zc_owner.sum()) == 0 and int(sh.zc_ring.sum()) == 0  # fresh: every row with the door, nothing announced


def test_the_plan_gives_all_three_gpus_a_share_at_bs6_door_work():
    arenas, sh, zc, tier, cpu_row, heat = _world(R=16)
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)
    for l in range(2):
        c = zc.last_counts[l]
        # min-max over the SHARED uplink (26.5 GB/s: ~104 us per 2.76 MB expert > the door's 80 us): the GPUs together take ~40 % of a
        # layer's CPU work; the cards with the least existing load first (3080s 0.10 ms vs the 5090's 0.19 ms after the door request)
        assert c[Z.OWNER_CPU] > 0 and c[Z.OWNER_PEER1] > 0 and c[Z.OWNER_PEER2] > 0, c
        assert (c[Z.OWNER_CPU], c[Z.OWNER_HOST], c[Z.OWNER_PEER1], c[Z.OWNER_PEER2]) == (13, 0, 5, 4), c
        own = zc.owner_h[l]
        gpu = [r for r in range(16) if own[r] != Z.OWNER_CPU]
        cpu = [r for r in range(16) if own[r] == Z.OWNER_CPU]
        assert gpu and cpu and max(gpu) < min(cpu)  # the hottest rows (row 0 first) to the GPUs, the coldest stay with the door
        assert int((own == Z.OWNER_PEER1).sum()) == c[Z.OWNER_PEER1]
    assert zc.stats["owned_peer"] > 0
    line = zc.line()
    assert "peers_ready=1/1" in line and "experts cpu/host/peer1/peer2=" in line
    # the board's table in force is the plan; the other one is untouched
    assert np.array_equal(sh.zc_owner[zc._sel], zc.owner_h) and int(np.abs(sh.zc_owner[1 - zc._sel]).sum()) == 0


def test_a_peer_without_ready_takes_nothing():
    arenas, sh, zc, tier, cpu_row, heat = _world(ready=(True, False))
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)
    assert int((zc.owner_h == Z.OWNER_PEER2).sum()) == 0 and int((zc.owner_h == Z.OWNER_PEER1).sum()) > 0
    assert "peers_ready=1/0" in zc.line()


def _partition(zc, sh, rnd, l, slots, announced):
    """door / 5090 / peer1 / peer2 of one window, the host's split only in an announced (captured) round (the eager host window has no
    split: the door gets every CPU lookup)."""
    if announced:
        door, host = (x.numpy() for x in zc.split(l, torch.from_numpy(slots)))
    else:
        door, host = slots.copy(), np.full_like(slots, -1)
    p1 = Z.peer_split_reference(sh.zc_ring, sh.zc_owner, rnd, l, slots, Z.OWNER_PEER1)
    p2 = Z.peer_split_reference(sh.zc_ring, sh.zc_owner, rnd, l, slots, Z.OWNER_PEER2)
    return door, host, p1, p2


def test_every_cpu_lookup_is_computed_exactly_once_over_rounds_plans_rewrites_and_eager_rounds():
    arenas, sh, zc, tier, cpu_row, heat = _world()
    rng = np.random.default_rng(11)
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)
    seen_peer = 0
    for rnd in range(200):
        if rnd in (40, 120):  # a re-plan (the other table) with a different heat
            heat = rng.random(heat.shape) + 0.1
            zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)
        if rnd == 80:  # the cascade rewrites a row a 3080 owns (fenced round boundary): from now on the door's
            l, r = map(int, np.argwhere((zc.owner_h == Z.OWNER_PEER1) | (zc.owner_h == Z.OWNER_PEER2))[0])
            arenas[l][r].sg = 0.5
            zc.row_rewritten(l, r, arenas[l][r])
            assert sh.zc_owner[0, l, r] == Z.OWNER_CPU and sh.zc_owner[1, l, r] == Z.OWNER_CPU
            assert np.isclose(sh.zc_scale[0, l, r], 0.5)
            gone = (l, r)
        captured = rnd % 7 != 3  # every 7th round eager (a prefill / an uncovered row count): never announced
        if captured:
            zc.announce(rnd)
        for l in range(2):
            slots = rng.integers(-1, 8, size=(6, TOPK)).astype(np.int32)
            door, host, p1, p2 = _partition(zc, sh, rnd, l, slots, captured)
            n = (door >= 0).astype(int) + (host >= 0) + (p1 >= 0) + (p2 >= 0)
            assert np.array_equal(n, (slots >= 0).astype(int)), (rnd, l)  # exactly once, nothing lost, nothing twice
            for part in (door, host, p1, p2):
                assert np.array_equal(part[part >= 0], slots[part >= 0])
            if not captured:
                assert (p1 < 0).all() and (p2 < 0).all()
            seen_peer += int((p1 >= 0).sum() + (p2 >= 0).sum())
            if rnd >= 80 and rnd < 120 and l == gone[0]:
                assert not ((p1 == gone[1]) | (p2 == gone[1])).any()  # the rewritten row stays with the door until a re-plan
    assert seen_peer > 0


def test_announce_needs_a_captured_split_and_an_enabled_assist():
    arenas, sh, zc, tier, cpu_row, heat = _world()
    zc.split_captured = False
    zc.announce(5)
    assert int(sh.zc_ring[5]) == 0
    zc.split_captured = True
    zc.announce(5)
    assert int(sh.zc_ring[5]) == ((5 + 1) << 1) | zc._sel
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)  # switches the table
    zc.announce(6)
    assert int(sh.zc_ring[6]) & 1 == zc._sel and int(sh.zc_ring[5]) & 1 != zc._sel
    zc.enabled = False  # the brake: no announcement -> the 3080s add nothing, the host's table is all door
    zc.announce(7)
    assert int(sh.zc_ring[7]) == 0
    # ring reuse: round 6 + 64 finds round 6's entry -> not announced for it
    assert (Z.peer_split_reference(sh.zc_ring, sh.zc_owner, 70, 0, np.zeros((1, 1), np.int32), Z.OWNER_PEER1) < 0).all()


def test_the_peer_split_on_the_cpu_matches_the_reference_and_copies_the_owned_scales():
    arenas, sh, zc, tier, cpu_row, heat = _world()
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)
    zc.announce(9)
    pz = Z.PeerZc(sh, device="cpu", seat=0, hidden=N_EMBD, top_k=TOPK, max_rows=8, z_max=8)
    assert pz.me == Z.OWNER_PEER1 and pz.n_ff == N_FF
    slots = np.tile(np.arange(8, dtype=np.int32), (6, 1))
    rt = torch.tensor([9], dtype=torch.int64)
    for l in range(2):
        mine = pz.split(l, torch.from_numpy(slots), rt).numpy()
        assert np.array_equal(mine, Z.peer_split_reference(sh.zc_ring, sh.zc_owner, 9, l, slots, Z.OWNER_PEER1))
        rows = sorted(set(mine[mine >= 0].tolist()))
        assert rows and int(pz.meta[l, 2]) == int((mine >= 0).sum())
        for i, tab in enumerate((pz.tab_sg, pz.tab_su, pz.tab_sd)):
            assert np.array_equal(tab[l, rows].numpy(), sh.zc_scale[i, l, rows])
    rt.fill_(10)  # not announced
    assert (pz.split(0, torch.from_numpy(slots), rt) < 0).all() and int(pz.meta[0, 2]) == 0


class _RecPeerZc:
    def __init__(self):
        self.calls = []
        self.ready = True

    def layer(self, layer, h, cpu_slots, w, partial, round_t):
        self.calls.append(("zc", layer, cpu_slots.clone(), partial.data_ptr(), round_t.data_ptr()))
        partial += 1.0  # its share

    def apply_eager(self, layer, round_no, h, cpu_slots, w, partial):
        return Z.PeerZc.apply_eager(self, layer, round_no, h, cpu_slots, w, partial)


def test_the_peer_window_adds_its_share_into_the_partial_it_puts():
    from flliper.srt import formhp_peer_graph as PG

    L, R, H = 2, 3, 8
    order = []
    by_tier = torch.full((4, R, TOPK), -1, dtype=torch.int32)
    by_tier[3, :, 0] = torch.tensor([1, 2, 0], dtype=torch.int32)  # the CPU lane: rows
    by_tier[1, :, 1] = 5

    class K:
        def wait(self, layer, h, ids, w):
            order.append(("wait", layer))

        def put(self, layer, part):
            order.append(("put", layer, part.data_ptr(), float(part[0, 0])))

    rt = types.SimpleNamespace(my_tier=1, experts=lambda layer, h, slots, wts: (order.append(("experts", layer)),
                                                                               torch.zeros((R, H), dtype=torch.float32))[1])
    zc = _RecPeerZc()
    st = torch.zeros(8, dtype=torch.int64)
    gr = types.SimpleNamespace(peer=rt, kernels=K(), hidden=H, layers=L, prearm_capable=False, reset_stats=lambda: None,
                               classify_all=lambda layer, ids: (order.append(("classify", layer)), by_tier)[1], zc=zc, src_bf16=False,
                               round_word=st[0:1], snapshot=lambda: None, h_buf=torch.zeros((R, H), dtype=torch.bfloat16),
                               ids_buf=torch.zeros((R, TOPK), dtype=torch.int32), w_buf=torch.ones((R, TOPK)))
    PG.PeerRoundProgram(gr, R).run()
    kinds = [o[0] for o in order]
    assert kinds == ["wait", "classify", "experts", "put"] * L
    assert [c[1] for c in zc.calls] == list(range(L))
    for (_, layer, cs, ptr, rptr), put in zip(zc.calls, [o for o in order if o[0] == "put"]):
        assert torch.equal(cs, by_tier[3]) and ptr == put[2] and put[3] == 1.0  # the share is IN the partial that is put
        assert rptr == st.data_ptr()  # the split reads the round every replay starts from


def test_repro_formb110_a_bf16_partial_gets_the_share_through_an_fp32_scratch_never_directly():
    """formhp-zc3bf16-1027: formb110 -- peerrtt G made the peer partial bf16; the zc add kernel writes fp32 [T, H] and ran
    past the bf16 partial into ids_buf (both 3080s: "router id(s) outside 0..511"). The share goes into the fp32 scratch, then once
    into the bf16 partial that is put."""
    from flliper.srt import formhp_peer_graph as PG

    L, R, H = 2, 3, 8
    puts = []
    by_tier = torch.full((4, R, TOPK), -1, dtype=torch.int32)
    by_tier[3, :, 0] = torch.tensor([1, 2, 0], dtype=torch.int32)

    class K:
        def wait(self, layer, h, ids, w):
            pass

        def put(self, layer, part):
            puts.append((part.dtype, part.data_ptr(), float(part[0, 0])))

    rt = types.SimpleNamespace(my_tier=1, experts=types.SimpleNamespace(
        call_bf16=lambda layer, h, slots, wts: torch.zeros((R, H), dtype=torch.bfloat16)))
    zc = _RecPeerZc()
    st = torch.zeros(8, dtype=torch.int64)
    acc = torch.zeros((R, H), dtype=torch.float32)
    gr = types.SimpleNamespace(peer=rt, kernels=K(), hidden=H, layers=L, prearm_capable=False, reset_stats=lambda: None,
                               classify_all=lambda layer, ids: by_tier, zc=zc, src_bf16=True, zc_acc_buf=acc,
                               round_word=st[0:1], snapshot=lambda: None, h_buf=torch.zeros((R, H), dtype=torch.bfloat16),
                               ids_buf=torch.zeros((R, TOPK), dtype=torch.int32), w_buf=torch.ones((R, TOPK)))
    PG.PeerRoundProgram(gr, R).run()
    assert [c[3] for c in zc.calls] == [acc.data_ptr()] * L  # the zc add only ever sees the fp32 scratch
    assert [p[0] for p in puts] == [torch.bfloat16] * L and all(p[2] == 1.0 for p in puts)  # one share per layer, not summed over


def test_peer_zc_layer_refuses_a_partial_that_is_not_fp32():
    pz = Z.PeerZc.__new__(Z.PeerZc)
    pz.torch = torch
    with pytest.raises(Z.ZcUnavailable, match="bfloat16"):
        Z.PeerZc.layer(pz, 0, None, None, None, torch.zeros((2, 4), dtype=torch.bfloat16), None)


def test_the_eager_decode_window_gives_the_round_and_returns_the_fp32_partial():
    zc = _RecPeerZc()
    zc.round_t = torch.zeros(1, dtype=torch.int64)
    zc.torch = torch
    zc.windows = 0
    part = torch.zeros((2, 4), dtype=torch.float32)
    out = zc.apply_eager(3, 41, torch.zeros((2, 4)), torch.zeros((2, TOPK), dtype=torch.int32), torch.ones((2, TOPK)), part)
    assert out.data_ptr() == part.data_ptr() and float(out[0, 0]) == 1.0 and int(zc.round_t[0]) == 41 and zc.windows == 1
    zc.ready = False
    assert Z.PeerZc.apply_eager(zc, 3, 42, None, None, None, part) is part and int(zc.round_t[0]) == 41


def test_the_board_pointers_exist_before_the_capture_and_a_refused_mapping_is_named():
    arenas, sh, zc, *_ = _world()
    pz = Z.PeerZc(sh, device="cpu", seat=1, hidden=N_EMBD, top_k=TOPK, max_rows=8, ptr_fn=lambda p: p)
    # the captured peer window bakes these: they must be the board's addresses at attach, not after the host's publish
    assert pz.p_ring == sh.zc_ring.ctypes.data and pz.p_owner == sh.zc_owner.ctypes.data and pz.p_scale == sh.zc_scale.ctypes.data
    assert pz.me == Z.OWNER_PEER2
    try:
        Z.PeerZc(sh, device="cpu", seat=0, hidden=N_EMBD, top_k=TOPK, max_rows=8, ptr_fn=lambda p: 0)
        raise AssertionError("an unmapped arena must refuse by name")
    except Z.ZcUnavailable as exc:
        assert "not mapped" in str(exc)


def test_a_failed_card_self_test_never_writes_ready():
    arenas, sh, zc, *_ = _world(ready=(False, False))
    pz = Z.PeerZc(sh, device="cpu", seat=0, hidden=N_EMBD, top_k=TOPK, max_rows=8, ptr_fn=lambda p: p)  # no device library
    assert pz.activate() is False and pz.failed and not pz.ready
    assert int(sh.zc_ctl[0]) == 0 and pz.activate() is False  # final, named once
    assert zc.peers_ready() == (False, False)


class _RecWinZc:
    """Records the window's ZC calls AND the runtime's announcements in one timeline."""

    enabled, cpu_ok = True, True

    def __init__(self):
        self.calls = []

    def announce(self, round_no, *, live=False):
        self.calls.append(("announce", int(round_no), bool(live)))

    def split(self, layer, cpu_slots):
        self.calls.append(("split", layer))
        return cpu_slots, torch.full_like(cpu_slots, -1)

    def compute(self, layer, h, zc_slots, w):
        pass

    def add(self, layer, h, zc_slots, w, total):
        pass


def test_a_live_round_of_the_window_announces_itself_before_its_first_split(tmp_path):
    """The host's eager window code splits too (formhp_graph_window.run is ONE path for capture / replay / live rounds): a live round
    must be announced at layer 0 before any request is out, else the door would miss the rows a 3080 owns."""
    import formhp_wp11_kit as kit
    import test_formhp_construct_wp11b as cw
    import test_formhp_peerpipe_1026 as pp

    w = cw.World(tmp_path)
    try:
        graph, be = pp.attach(w)
        rec = _RecWinZc()
        graph.window.zc = rec
        T = 3
        for rnd in range(2):
            for layer in range(kit.L):
                h = kit.make_h(rnd, layer, T)
                ids, wt = kit.make_route(rnd, layer, T)
                graph.moe_forward(layer, h, ids, wt)
        assert not w.world.errors
        ann = [c for c in rec.calls if c[0] == "announce"]
        assert len(ann) == 2 and ann[1][1] == ann[0][1] + 1 and all(c[2] for c in ann)
        for c in ann:  # each announcement comes before that round's first split (= before its first request)
            i = rec.calls.index(c)
            assert rec.calls[i + 1] == ("split", 0)
        # a replay announces only a graph whose capture ran the split
        graph._zc_announce(7)
        assert rec.calls[-1] == ("announce", 7, False)
    finally:
        w.world.stop.set()
        for t in w.world.threads:
            t.join(10.0)
        w.world.host.close()


def test_generic_a_format_path_peer_keeps_its_attributes_and_builds_views_before_the_capture(monkeypatch):
    # formhp-generic-1031 (formb223 FORMHP-PEERGRAPH FALLBACK eager: 'PeerZc' object has no attribute 'fmt_path'): since formhp-peerzc-1031 a
    # format whose CPU rows go through their own kernel (zc_wfmt < 0) HAS a 3080 share: fmt_path is an attribute of every PeerZc, the
    # views exist at attach (the capture bakes them), no slot-kernel workspaces; the whole path is tested in test_formhp_peerzc_1031.py
    _arenas, sh, _zc, _tier, _cpu_row, _heat = _world()
    monkeypatch.setattr(Z, "zc_wfmt", lambda: -1)
    monkeypatch.setattr(Z, "mapped_view", lambda ptr, shape, strides, device: sh.flat.as_strided(shape, strides, int(ptr) - sh.base_ptr()))
    pz = Z.PeerZc(sh, device="cpu", seat=0, hidden=N_EMBD, top_k=TOPK, max_rows=8, z_max=8, ptr_fn=lambda p: int(p))
    assert pz.fmt_path is True and sorted(pz._views) == [0, 1] and pz.wfmt < 0
    assert Z.PeerZc.fmt_path is False
    monkeypatch.setattr(Z, "zc_wfmt", lambda: 0)   # the slot path: no views, the tables of the activation
    pz = Z.PeerZc(sh, device="cpu", seat=0, hidden=N_EMBD, top_k=TOPK, max_rows=8, z_max=8, ptr_fn=lambda p: int(p))
    assert pz.fmt_path is False and pz._views == {}
