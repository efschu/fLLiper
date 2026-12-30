"""formhp-zc-1027: the zero-copy assist -- the kernel's arithmetic on the host is bit-identical to the AVX2 door; the producer-side
split; the min-max cost model over the shared PCIe."""

import ctypes

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as A
from flliper.srt.layers.moe import formhp_zc as Z
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

N_EMBD, N_FF = 2560, 640


@pytest.fixture(scope="module")
def S():
    return Z.sim_lib()


def _expert(g, sg=0.02, su=0.03, sd=0.05):
    gu = torch.randint(0, 256, (2 * N_FF, N_EMBD // 64, 36), dtype=torch.uint8, generator=g)
    dn = torch.randint(0, 256, (N_EMBD, N_FF // 64, 36), dtype=torch.uint8, generator=g)
    for t in (gu, dn):  # UE4M3 scales around 1 (exponents 5..9), plus the zero / NaN codes now and then
        t[..., :4] = torch.randint(40, 80, t[..., :4].shape, dtype=torch.uint8, generator=g)
    gu[0, 0, 0], gu[1, 1, 1], dn[2, 0, 2] = 0, 0x7F, 0x80
    return A.ExpertGGML(gu.contiguous(), dn.contiguous(), sg, su, sd)


def _arr(ct, vals):
    return (ct * len(vals))(*vals)


def _run_sim(S, x_bf16, experts, split_part, a16=1):
    p = split_part
    items = [experts[int(r)] for r in p["items"]]
    out = torch.empty(x_bf16.shape[0], N_EMBD, dtype=torch.float32)
    ent_w = torch.from_numpy(p["ent_w"].copy())
    rc = S.formhp_zc_sim_run(
        x_bf16.view(torch.int16).data_ptr(), int(x_bf16.shape[0]), N_EMBD, N_FF, len(items),
        _arr(ctypes.c_uint64, [e.gu.data_ptr() for e in items]), _arr(ctypes.c_uint64, [e.down.data_ptr() for e in items]),
        _arr(ctypes.c_float, [e.sg for e in items]), _arr(ctypes.c_float, [e.su for e in items]),
        _arr(ctypes.c_float, [e.sd for e in items]), _arr(ctypes.c_int32, p["item_start"].tolist()),
        _arr(ctypes.c_int32, p["item_count"].tolist()), _arr(ctypes.c_int32, p["ent_tok"].tolist()), ent_w.data_ptr(),
        _arr(ctypes.c_int32, p["row_ptr"].tolist()), _arr(ctypes.c_int32, p["row_ent"].tolist()), out.data_ptr(), int(a16))
    assert rc == 0
    return out


def test_q8_blocks_are_the_avx2_quantiser_bit_for_bit(S):
    g = torch.Generator().manual_seed(3)
    x = (torch.randn(64, 32, generator=g) * torch.logspace(-6, 3, 64)[:, None]).float()
    x[5] = 0.0  # an all-zero block: d = 0, id = 0, q = 0
    x[9, 3] = 0.5 * x[9].abs().max() / 127 * 127  # ties around .5 after the scaling exist in random data too
    ref = A.quantize_q8_0(x.reshape(1, -1)).reshape(64, 34)
    for b in range(64):
        q = torch.empty(32, dtype=torch.int8)
        d = S.formhp_zc_sim_quant_block(x[b].data_ptr(), q.data_ptr())
        dref = np.frombuffer(ref[b, :2].numpy().tobytes(), np.float16)[0]
        assert np.float32(dref) == np.float32(d), b
        assert torch.equal(q.view(torch.uint8), ref[b, 2:]), b


@pytest.mark.parametrize("a16", [1, 0], ids=["w4a16", "q8_0"])
def test_one_expert_is_the_avx2_expert_bit_for_bit(S, a16):
    """formhp_zc_math.cuh (host build) against expert_forward_single -- the AVX2 kernel the door runs (gu_rows + down_rows), in
    both arithmetics (formhp-cpuw4a16-1029: W4A16 by default, Q8_0 for the A/B)."""
    g = torch.Generator().manual_seed(11)
    e = _expert(g)
    T = 7  # a verify window of one seat
    x = (torch.randn(T, N_EMBD, generator=g) * 0.7).to(torch.bfloat16)
    ref = A.expert_forward_single(e, x.float(), A.KERNEL_W4A16 if a16 else A.KERNEL_Q8_BASALT)
    ids = np.zeros((T, 1), dtype=np.int32)
    w = np.ones((T, 1), dtype=np.float32)
    sp = Z.build_split(ids, w, np.array([Z.OWNER_HOST]))
    out = _run_sim(S, x, [e], sp.parts[Z.OWNER_HOST], a16)
    assert torch.equal(out.view(torch.int32), ref.view(torch.int32)), float((out - ref).abs().max())


def test_a_split_request_combines_in_ascending_k_like_the_door(S):
    """Three experts, rows with one to three assisted slots: the partial is sum_k w*y in ascending k (first slot w*y, then fma) --
    the door's combine (tier_run) over the assisted entries."""
    g = torch.Generator().manual_seed(5)
    ex = [_expert(g, sg=0.02 + 0.01 * i) for i in range(3)]
    T, K = 6, 4
    x = (torch.randn(T, N_EMBD, generator=g) * 0.5).to(torch.bfloat16)
    ids = np.array([[0, -1, 1, 2], [2, 0, -1, -1], [-1, -1, -1, -1], [1, 1, 0, 2], [0, 2, -1, 1], [-1, 2, -1, -1]], np.int32)
    w = (np.arange(T * K, dtype=np.float32).reshape(T, K) * 0.07 + 0.1).astype(np.float32)
    owner = np.array([Z.OWNER_HOST, Z.OWNER_CPU, Z.OWNER_HOST])  # expert 1 stays on the CPU
    sp = Z.build_split(ids, w, owner)
    assert (sp.door_ids == np.where(ids == 1, 1, -1)).all()  # the door keeps exactly its own lookups
    out = _run_sim(S, x, ex, sp.parts[Z.OWNER_HOST])
    ys = [A.expert_forward_single(e, x.float()) for e in ex]
    want = torch.zeros(T, N_EMBD, dtype=torch.float64)
    for r in range(T):
        first = True
        for k in range(K):
            if ids[r, k] < 0 or owner[ids[r, k]] != Z.OWNER_HOST:
                continue
            term = torch.tensor(w[r, k], dtype=torch.float64) * ys[ids[r, k]][r].double()
            want[r] = term.float().double() if first else (want[r] + term).float().double()
            first = False
    assert torch.allclose(out.double(), want, rtol=1e-6, atol=1e-6), float((out.double() - want).abs().max())
    assert torch.equal(out[2], torch.zeros(N_EMBD))  # a row without an assisted entry: 0 (the door's rule)


def test_split_puts_every_cpu_lookup_in_exactly_one_owner():
    rng = np.random.default_rng(0)
    rows, k, n_rows_cpu = 42, 10, 105
    ids = np.where(rng.random((rows, k)) < 0.05, rng.integers(0, n_rows_cpu, (rows, k)), -1).astype(np.int32)
    w = rng.random((rows, k)).astype(np.float32)
    owner = rng.integers(0, 4, n_rows_cpu)
    sp = Z.build_split(ids, w, owner)
    seen = np.zeros(ids.shape, dtype=np.int32)
    seen[sp.door_ids >= 0] += 1
    for o, p in sp.parts.items():
        for it, (s, c) in enumerate(zip(p["item_start"], p["item_count"])):
            assert (owner[p["items"][it]] == o)
            for e in range(s, s + c):
                r, kk = p["ent_tok"][e], p["ent_k"][e]
                assert ids[r, kk] == p["items"][it] and w[r, kk] == p["ent_w"][e]
                seen[r, kk] += 1
        for r in range(rows):  # combine order: ascending k per row
            ks = [p["ent_k"][e] for e in p["row_ent"][p["row_ptr"][r]:p["row_ptr"][r + 1]]]
            assert ks == sorted(ks) and all(p["ent_tok"][e] == r for e in p["row_ent"][p["row_ptr"][r]:p["row_ptr"][r + 1]])
    assert (seen == (ids >= 0)).all()


def test_planner_equalises_finish_times_over_the_shared_uplink():
    """formb84: ~9.7 CPU-tier experts per layer at ~76 us (DRAM-bound) -> the CPU finishes ~0.77 ms into the layer while the 3080s
    sit at their 0.24 ms. PCIe is SLOWER per expert (2.76 MB at 25.2 GB/s = 110 us) -- the gain is the parallelism."""
    m = Z.ZcCostModel()
    cpu_only = m.finish_ms({Z.OWNER_CPU: 10})
    counts, fin = Z.plan_owners(10, m)
    assert sum(counts.values()) == 10
    assert max(fin.values()) < max(cpu_only.values()) * 0.75, (counts, fin, cpu_only)
    assert counts[Z.OWNER_CPU] >= 3  # the CPU keeps a share: its DRAM read is faster than the shared uplink per expert
    # the uplink is shared: three GPUs together never move bytes faster than the uplink
    tot = sum(counts[s] for s in (Z.OWNER_HOST, Z.OWNER_PEER1, Z.OWNER_PEER2)) * m.expert_bytes
    for s in (Z.OWNER_HOST, Z.OWNER_PEER1, Z.OWNER_PEER2):
        if counts[s]:
            assert fin[s] - m.base_ms[s] >= tot / (m.uplink_gbps * 1e9) * 1e3 - 1e-9
    # an unavailable stage never takes one; nothing to assist -> nothing moves
    m2 = Z.ZcCostModel()
    m2.available[Z.OWNER_PEER1] = m2.available[Z.OWNER_PEER2] = False
    c2, _ = Z.plan_owners(10, m2)
    assert c2[Z.OWNER_PEER1] == c2[Z.OWNER_PEER2] == 0
    assert Z.plan_owners(0, m)[0] == {Z.OWNER_CPU: 0, Z.OWNER_HOST: 0, Z.OWNER_PEER1: 0, Z.OWNER_PEER2: 0}


def test_ties_follow_the_tier_order_and_the_hottest_rows_go_to_the_gpus():
    m = Z.ZcCostModel()
    for s in m.base_ms:
        m.base_ms[s] = 0.0
    m.compute_us = {s: 100.0 for s in m.compute_us}
    m.expert_bytes = 1  # no transfer term: every stage costs the same per expert
    counts, _ = Z.plan_owners(1, m)
    assert counts[Z.OWNER_HOST] == 1  # 5090 > 3080 > CPU at equal finish time
    owners = Z.assign_rows([50, 7, 9, 1, 3], {Z.OWNER_HOST: 1, Z.OWNER_PEER1: 1, Z.OWNER_PEER2: 1, Z.OWNER_CPU: 2})
    assert owners == {50: Z.OWNER_HOST, 7: Z.OWNER_PEER1, 9: Z.OWNER_PEER2, 1: Z.OWNER_CPU, 3: Z.OWNER_CPU}


def test_the_model_follows_the_measured_times_and_the_line_names_them():
    m = Z.ZcCostModel()
    before = m.compute_us[Z.OWNER_CPU]
    for _ in range(64):
        m.observe(Z.OWNER_CPU, "compute_us", 60.0)  # a faster door per expert (measured door_cost)
        m.observe(0, "uplink_gbps", 20.0)  # a slower shared uplink (assist kernel times)
    assert abs(m.compute_us[Z.OWNER_CPU] - 60.0) < 0.1 and before != 60.0 and abs(m.uplink_gbps - 20.0) < 0.1
    c, f = Z.plan_owners(10, m)
    line = Z.plan_line(7, [c, c], [f, f])
    assert line.startswith("FORMHP-ZC round=7 finish_ms cpu=") and " wait_ms=" in line and "experts cpu/host/peer1/peer2=" in line


# ---------------------------------------------------------------------------------------------------------------------
# stage B: the 5090's share in the captured window (host runtime, owner plan, window wiring)
# ---------------------------------------------------------------------------------------------------------------------
def _arenas(L=3, R=6, g=None):
    g = g or torch.Generator().manual_seed(1)
    return {l: [_expert(g) for _ in range(R)] for l in range(L)}


def _host(ar, unmapped=(), **kw):
    """A ZcHost on the CPU: the 'device pointer' is the host pointer, except for the rows named unmapped (the driver refuses)."""
    bad = {ar[l][r].gu.data_ptr() for l, r in unmapped}
    return Z.ZcHost(ar, device="cpu", layers=len(ar), hidden=N_EMBD, top_k=4, max_rows=6,
                    ptr_fn=lambda p: 0 if p in bad else p, **kw)


def test_split_takes_exactly_the_owned_lookups_out_of_the_door_request():
    zc = _host(_arenas())
    zc.owner_h[1, [2, 4]] = Z.OWNER_HOST
    zc._push_tables()
    slots = torch.tensor([[2, -1, 0, 4], [5, 4, 3, -1], [-1, -1, -1, -1]], dtype=torch.int32)
    door, mine = zc.split(1, slots)
    assert torch.equal(door, torch.tensor([[-1, -1, 0, -1], [5, -1, 3, -1], [-1, -1, -1, -1]], dtype=torch.int32))
    assert torch.equal(mine, torch.tensor([[2, -1, -1, 4], [-1, 4, -1, -1], [-1, -1, -1, -1]], dtype=torch.int32))
    d0, m0 = zc.split(0, slots)  # another layer owns nothing
    assert torch.equal(d0, slots) and bool((m0 < 0).all())


def test_a_rewritten_owned_row_goes_back_to_the_door_at_once():
    ar = _arenas()
    zc = _host(ar)
    zc.owner_h[2, 3] = Z.OWNER_HOST
    zc._push_tables()
    Z.install(zc)
    try:
        ar[2][3].sg = 0.5  # the swap store rewrote the row (another expert)
        Z.row_rewritten(ar[2][3])
        assert zc.owner_h[2, 3] == Z.OWNER_CPU and int(zc.owner[2, 3]) == Z.OWNER_CPU and not zc.ok_h[2, 3]
        assert (2, 3) in zc._dirty_rows and zc.stats["rewritten"] == 1
    finally:
        Z.install(None)


def test_plan_gives_the_5090_the_hottest_mapped_cpu_rows_up_to_its_share():
    ar = _arenas(L=2, R=6)
    zc = _host(ar, unmapped=[(0, 1)], z_max=2)
    E = 10
    tier = np.full((2, E), 0, dtype=np.int64)  # 0 = host tier in this test, 3 = CPU
    cpu_row = np.full((2, E), -1, dtype=np.int64)
    for l in range(2):
        for j, e in enumerate(range(4, 10)):
            tier[l, e] = 3
            cpu_row[l, e] = j
    heat = np.ones((2, E))
    heat[0, 4], heat[0, 5], heat[0, 6] = 50.0, 40.0, 30.0  # rows 0, 1 (unmapped), 2
    heat[1, 9] = 60.0  # row 5
    owned = zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=42)  # bs6 x 7: many lookups -> the 5090 takes a share
    assert zc.owner_h[0, 0] == Z.OWNER_HOST and zc.owner_h[0, 1] == Z.OWNER_CPU  # unmapped: never owned
    for l in range(2):  # as many rows as the min-max share, never above z_max, the hottest mapped ones
        c = min(zc.z_max, zc.last_counts[l][Z.OWNER_HOST])
        assert c >= 1 and int((zc.owner_h[l] == Z.OWNER_HOST).sum()) == c
    assert zc.owner_h[1, 5] == Z.OWNER_HOST
    assert owned == int((zc.owner_h == Z.OWNER_HOST).sum()) and torch.equal(zc.owner, torch.from_numpy(zc.owner_h))
    # a host-tier expert is never owned; no heat = nothing to plan
    zc.plan(np.zeros((2, E)), tier, cpu_row, tier_cpu=3, rows=42)
    assert int((zc.owner_h == Z.OWNER_HOST).sum()) == 0
    line = zc.line()
    assert line.startswith("FORMHP-ZC round=") and "owned=0" in line and "unmapped_rows=" in line


def test_expected_distinct_is_a_poisson_count_of_the_cpu_experts():
    h = np.array([10.0, 10.0, 80.0])
    assert Z.expected_distinct(h, np.array([True, True, False]), 0.0) == 0.0
    v = Z.expected_distinct(h, np.array([True, True, False]), 70.0)
    assert abs(v - 2 * (1 - np.exp(-7.0))) < 1e-9


class _RecZc:
    """A ZC that records the window's calls (the arithmetic is the stage-A kernel's, checked bit for bit above)."""

    enabled, cpu_ok = True, True

    def __init__(self, owned_rows):
        self.owned = set(owned_rows)
        self.calls = []

    def split(self, layer, cpu_slots):
        # (one tensor op a row number took minutes at 2^19 owned rows: the exchange's 5 s arrival deadline fired)
        mine = torch.tensor([int(r) in self.owned for r in cpu_slots.reshape(-1).tolist()], dtype=torch.bool).reshape(cpu_slots.shape)
        neg = torch.full_like(cpu_slots, -1)
        self.calls.append(("split", layer, cpu_slots.clone()))
        return torch.where(mine, neg, cpu_slots), torch.where(mine, cpu_slots, neg)

    def compute(self, layer, h, zc_slots, w):
        self.calls.append(("compute", layer, zc_slots.clone()))

    def add(self, layer, h, zc_slots, w, total):
        self.calls.append(("add", layer, total.shape))


@pytest.fixture
def world(tmp_path):
    import test_formhp_construct_wp11b as cw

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


def test_the_window_splits_before_the_door_and_adds_after_the_host_tier(world):
    """The captured window program: zc_split -> put_request -> door_submit(masked) -> host_tier -> zc (compute + add into total)
    -> collect_peers -> door collect (masked rows)."""
    import formhp_wp11_kit as kit
    import test_formhp_peerpipe_1026 as pp

    w = world()
    graph, be = pp.attach(w)
    rec = _RecZc(owned_rows=range(0, 1 << 20, 2))  # every even CPU row is the 5090's
    graph.window.zc = rec
    seen = []
    sub0 = be.door_submit
    be.door_submit = lambda layer, h, slots, cw_: (seen.append(slots.clone()), sub0(layer, h, slots, cw_))[1]
    T = 3
    for layer in range(kit.L):
        h = kit.make_h(0, layer, T)
        ids, wt = kit.make_route(0, layer, T)
        graph.moe_forward(layer, h, ids, wt)
        ops = [op for op, _ in graph.window.trace]
        assert ops.index("zc_split") < ops.index("put_request") < ops.index("door_submit") < ops.index("host_tier") \
            < ops.index("zc") < ops.index("collect_peers"), ops
    assert not w.world.errors
    splits = [c for c in rec.calls if c[0] == "split"]
    assert len(splits) == kit.L and len(seen) == kit.L
    assert sum(1 for c in rec.calls if c[0] == "add") == kit.L
    n_owned = 0
    for (_, _layer, full), door in zip(splits, seen):
        valid = full >= 0
        assert not bool(((door >= 0) & (door % 2 == 0)).any())  # the door never sees an owned row
        assert torch.equal(door[valid & (full % 2 == 1)], full[valid & (full % 2 == 1)])  # and keeps every other one
        n_owned += int((valid & (full % 2 == 0)).sum())
    zc_lookups = sum(int((c[2] >= 0).sum()) for c in rec.calls if c[0] == "compute")
    assert zc_lookups == n_owned  # every owned lookup went to the 5090 exactly once


# ---------------------------------------------------------------------------------------------------------------------
# formb94 (…_5e3fb5873b_1027_092407.D.log): the 5090 took ~nothing -- the heat said 105 CPU experts a ROUND, the door measured
# door_tier_us 1803 a LAYER request (~22 experts at ~80 us); rewritten 6263 after ~2400 rounds
# ---------------------------------------------------------------------------------------------------------------------
def _cpu_world(L=2, E=40, n_cpu=30):
    tier = np.zeros((L, E), dtype=np.int64)
    cpu_row = np.full((L, E), -1, dtype=np.int64)
    for l in range(L):
        for j, e in enumerate(range(E - n_cpu, E)):
            tier[l, e] = 3
            cpu_row[l, e] = j
    heat = np.ones((L, E))
    heat[:, : E - n_cpu] = 1000.0  # the heat: the GPU experts carry the usage, the CPU tier looks cold (it lags a new load)
    return tier, cpu_row, heat


def test_repro_formb94_the_plan_follows_the_measured_door_work_not_the_lagging_heat():
    ar = _arenas(L=2, R=30)
    zc = _host(ar, z_max=16)
    tier, cpu_row, heat = _cpu_world()
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48)
    assert zc.stats["owned"] == 0  # before: the heat alone -> nothing to take (formb94 'experts cpu/host=105/0')
    door = {"req_mean_us": 1803.0, "per_expert_us": 80.0, "fixed_us": 40.0}  # formb94 GRAPHCLOCK door_tier_us 1803
    owned = zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=door)
    assert abs(zc.last_door_experts - (1803.0 - 40.0) / 80.0) < 1e-9
    per_layer = owned // 2
    assert 5 <= per_layer <= zc.z_max, owned  # min-max: 0.19 + 0.116 c = 0.04 + 0.080 (22 - c) -> c ~ 8
    f = zc.last_finish[0]
    assert max(f.values()) < 0.04 + 22 * 0.080  # the planned layer ends earlier than the door alone would
    assert "door_experts_per_layer=22.0" in zc.line()
    # what the 5090 already computes in a layer counts as CPU-tier work too (its items, not just the door's)
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door={"req_mean_us": 1000.0, "per_expert_us": 80.0, "fixed_us": 40.0},
            touched=np.array([10.0, 0.0]))
    assert zc.last_counts[0][Z.OWNER_HOST] > zc.last_counts[1][Z.OWNER_HOST]


def test_door_measure_reads_the_mean_request_time_and_the_mean_fit():
    hist = np.zeros((17, 4))
    hist[10, 1] = 3
    hist[20 // 2, 2] = 1
    sums = np.zeros(17)
    sums[10] = 4 * 900_000.0  # 4 requests of 10 experts, 0.9 ms each
    fit = lambda h, s: {"fixed_mean_us": 50.0, "per_expert_mean_us": 85.0, "fixed_med_us": 40.0, "per_expert_med_us": 80.0}  # noqa: E731
    m = Z.door_measure(hist, sums, fit)
    assert m == {"req_mean_us": 900.0, "per_expert_us": 85.0, "fixed_us": 50.0}
    assert Z.door_measure(np.zeros((17, 4)), np.zeros(17), fit) is None


def test_a_replan_follows_when_the_cascade_takes_owned_rows_away():
    ar = _arenas(L=2, R=30)
    zc = _host(ar, z_max=16)
    tier, cpu_row, heat = _cpu_world()
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door={"req_mean_us": 1803.0, "per_expert_us": 80.0, "fixed_us": 40.0})
    owned = zc.stats["owned"]
    assert owned > 4 and not zc.replan_due()
    lost = [(l, r) for l in range(2) for r in range(30) if zc.owner_h[l, r] == Z.OWNER_HOST][: (owned + 3) // 4]
    for l, r in lost:
        zc.row_rewritten(l, r, ar[l][r])  # the cascade promoted the expert of an owned row to a 3080
    zc.rounds += 3
    assert not zc.replan_due()  # not before 4 rounds
    zc.rounds += 1
    assert zc.replan_due()  # a quarter of the owned rows lost -> plan now, not after plan_every
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door={"req_mean_us": 1803.0, "per_expert_us": 80.0, "fixed_us": 40.0})
    assert not zc.replan_due()


# ---------------------------------------------------------------------------------------------------------------------
# stage C2 (formb95 765351ffe: TP0 malloc 3 -> 134 GB in a minute): the plan path allocates no host memory; FORMHP-ZC hostmem_mib
# ---------------------------------------------------------------------------------------------------------------------
def test_n_plans_allocate_no_host_buffer_and_the_line_names_the_rss_delta(monkeypatch):
    import tracemalloc
    import types

    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    L, R, E = 4, 30, 40
    ar = _arenas(L=L, R=R)
    zc = _host(ar, z_max=16, plan_every=1)  # a plan EVERY round: the worst rate
    tier = np.zeros((L, E), dtype=np.int64)
    cpu_row = np.full((L, E), -1, dtype=np.int64)
    for l in range(L):
        for j, e in enumerate(range(E - R, E)):
            tier[l, e] = sc.TIER_CPU
            cpu_row[l, e] = j
    rng = np.random.default_rng(3)
    heat = rng.random((L, E)) * 100.0
    ex = types.SimpleNamespace(heat=lambda: heat, tables=types.SimpleNamespace(tier_of=tier, cpu_row=cpu_row))
    monkeypatch.setattr(sc, "_INSTALLED", types.SimpleNamespace(executor=ex), raising=False)
    zc.door_measure_fn = lambda: {"req_mean_us": 1803.0, "per_expert_us": 80.0, "fixed_us": 40.0}
    Z.install(zc)
    # every host-side allocation route of the plan path counted: page-locked torch buffers and CUDA events
    calls = {"pinned": 0, "event": 0}
    for name in ("zeros", "empty", "empty_like", "zeros_like"):
        real = getattr(torch, name)

        def counting(*a, _real=real, **kw):
            if kw.get("pin_memory"):
                calls["pinned"] += 1
            return _real(*a, **kw)

        monkeypatch.setattr(torch, name, counting)

    class _Ev:
        def __init__(self, *a, **kw):
            calls["event"] += 1

        def query(self):
            return True

        def record(self, stream=None):
            pass

    monkeypatch.setattr(torch.cuda, "Event", _Ev)

    class _FakeEv:  # the card's branch of touched_snapshot on the CPU: every other query says "the copy has not landed yet"
        n = 0

        def query(self):
            self.n += 1
            return self.n % 2 == 0

        def record(self, stream):
            pass

    zc._touch_ev = _FakeEv()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)
    bufs = {n: getattr(zc, n) for n in ("_owner_t", "_ptr_t", "_sc_t", "_touch_h", "_touch_d", "_touch_ewma", "owner", "meta",
                                        "owner_h", "_ptr_h", "_sc_h", "ok_h")}
    ptrs = {n: (b.data_ptr() if hasattr(b, "data_ptr") else b.ctypes.data) for n, b in bufs.items()}
    try:
        def run(n):
            for i in range(n):
                Z.scheduler_tick()
                if i % 3 == 0:  # the cascade rewrites rows between plans (formb95: ~4800 rewrites in 1765 rounds)
                    l, r = int(rng.integers(L)), int(rng.integers(R))
                    Z.row_rewritten(ar[l][r])
                zc.meta[:, 0] = int(rng.integers(0, 8))  # the setup kernel's item count, read by touched_snapshot

        run(100)  # warm-up: numpy / logging caches
        tracemalloc.start()
        s0 = tracemalloc.take_snapshot()
        run(500)
        s1 = tracemalloc.take_snapshot()
        tracemalloc.stop()
    finally:
        Z.install(None)
    assert zc.stats["plans"] == 600 and zc.enabled
    assert calls == {"pinned": 0, "event": 0}, calls
    for n, b in bufs.items():  # the same buffers, never replaced
        assert getattr(zc, n) is b, n
        assert (b.data_ptr() if hasattr(b, "data_ptr") else b.ctypes.data) == ptrs[n], n
    grown = sum(st.size_diff for st in s1.compare_to(s0, "filename") if st.size_diff > 0)
    assert grown < 256 * 1024, f"500 plans grew Python-traced memory by {grown} bytes"
    assert zc._touch_seen and zc.touched_snapshot() is zc._touch_ewma  # the measurement reaches the plan, in place
    line = zc.line()
    assert " hostmem_mib=" in line and line.split(" hostmem_mib=")[1].split()[0].lstrip("+-").isdigit()


def test_the_rss_brake_hands_every_lookup_back_to_the_door_by_name(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ZC_HOSTMEM_BRAKE_ENFORCE", "1")   # the old brake is the opt-in since formhp-zcbrake-1102
    ar = _arenas(L=2, R=30)
    zc = _host(ar, z_max=16)
    tier, cpu_row, heat = _cpu_world()
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door={"req_mean_us": 1803.0, "per_expert_us": 80.0, "fixed_us": 40.0})
    assert zc.stats["owned"] > 0
    assert not zc.brake_if_runaway(16.0)
    monkeypatch.setattr(Z, "_rss_bytes", lambda: zc._rss0 + 17 * 2**30)
    assert zc.brake_if_runaway(16.0)
    assert not zc.enabled and int((zc.owner_h != Z.OWNER_CPU).sum()) == 0 and int((zc.owner != Z.OWNER_CPU).sum()) == 0
    assert "FLLIPER_FORMHP_ZC_HOSTMEM_BRAKE_GIB" in zc.line() and "enabled=0" in zc.line()


def test_decregress_formb98_the_brake_does_not_count_the_named_host_regions(monkeypatch):
    """formhp-decregress-1027 (formb98 d04fcaf41: "BRAKE: host RSS +17969 MiB since attach > 16 GiB" -- the CPU tier's
    memfd filled after attach and the 13k prefill's RESERVE rows were 21 GiB of named, booked regions): over the limit the brake
    judges the growth NET of the named regions; a real leak beside them still brakes; unreadable regions brake on the bare RSS."""
    monkeypatch.setenv("FLLIPER_FORMHP_ZC_HOSTMEM_BRAKE_ENFORCE", "1")
    ar = _arenas(L=2, R=30)
    zc = _host(ar, z_max=16)
    tier, cpu_row, heat = _cpu_world()
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door={"req_mean_us": 1803.0, "per_expert_us": 80.0, "fixed_us": 40.0})
    G = 2**30
    zc._reg0 = 2 * G
    rss = [zc._rss0 + 18 * G]
    reg = [23 * G]  # +21 GiB of named regions since attach
    monkeypatch.setattr(Z, "_rss_bytes", lambda: rss[0])
    monkeypatch.setattr(Z, "_regions_resident_bytes", lambda: reg[0])
    assert not zc.brake_if_runaway(16.0, now=100.0) and zc.enabled  # net -3 GiB
    assert zc.net_mib is not None and zc.net_mib < 0
    rss[0] = zc._rss0 + 40 * G  # +22 GiB beside the regions: a leak
    assert not zc.brake_if_runaway(16.0, now=110.0)  # the net judgement waits BRAKE_NET_EVERY_S (one mincore per 30 s)
    assert zc.brake_if_runaway(16.0, now=131.0) and not zc.enabled
    assert "net of the named host regions" in zc.reason and int((zc.owner_h != Z.OWNER_CPU).sum()) == 0
    zc2 = _host(_arenas(L=2, R=30), z_max=16)
    monkeypatch.setattr(Z, "_regions_resident_bytes", lambda: None)
    zc2._reg0 = None
    monkeypatch.setattr(Z, "_rss_bytes", lambda: zc2._rss0 + 17 * G)
    assert zc2.brake_if_runaway(16.0, now=0.0) and not zc2.enabled  # regions unreadable: the bare RSS, as before


def test_zcbrake_1102_the_default_only_warns_and_the_assist_keeps_running(monkeypatch, caplog):
    """formhp-zcbrake-1102 (NF 230t: the brake fired at the FIRST plan, +33904 MiB RSS / net +21954 MiB, host RAM flat, and the door carried every cold
    lookup for 3.5 h): host RAM never switches the decode assist off; one WARNING names the growth; ENFORCE=1 is the old brake."""
    import logging

    monkeypatch.delenv("FLLIPER_FORMHP_ZC_HOSTMEM_BRAKE_ENFORCE", raising=False)
    assert not Z.brake_enforced()
    ar = _arenas(L=2, R=30)
    zc = _host(ar, z_max=16)
    tier, cpu_row, heat = _cpu_world()
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door={"req_mean_us": 1803.0, "per_expert_us": 80.0, "fixed_us": 40.0})
    owned = int((zc.owner_h != Z.OWNER_CPU).sum())
    assert owned > 0
    G = 2**30
    zc._reg0 = 2 * G
    monkeypatch.setattr(Z, "_rss_bytes", lambda: zc._rss0 + 34 * G)
    monkeypatch.setattr(Z, "_regions_resident_bytes", lambda: 13 * G)           # net +23 GiB beside the named regions: over the limit
    with caplog.at_level(logging.WARNING):
        assert not zc.brake_if_runaway(16.0, now=100.0)
    assert zc.enabled and int((zc.owner_h != Z.OWNER_CPU).sum()) == owned       # nothing handed back to the door
    msgs = [r.getMessage() for r in caplog.records if "WARNING ONLY" in r.getMessage()]
    assert len(msgs) == 1 and "net of the named host regions" in msgs[0] and "BRAKE_ENFORCE=1" in msgs[0]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert not zc.brake_if_runaway(16.0, now=200.0)                        # said once, no second mincore judgement
    assert not caplog.records
    monkeypatch.setenv("FLLIPER_FORMHP_ZC_HOSTMEM_BRAKE_ENFORCE", "1")
    zc2 = _host(_arenas(L=2, R=30), z_max=16)
    zc2.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door={"req_mean_us": 1803.0, "per_expert_us": 80.0, "fixed_us": 40.0})
    zc2._reg0 = 2 * G
    monkeypatch.setattr(Z, "_rss_bytes", lambda: zc2._rss0 + 34 * G)
    assert zc2.brake_if_runaway(16.0, now=0.0) and not zc2.enabled
