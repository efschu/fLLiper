"""FORMHP-WIDE-AFTER-EXCHANGE: whoever holds an expert, a prompt piece adds it up exactly once.

A wide prompt piece deals its experts seven ways at once: the 5090's own places, the ones it streams from host RAM (as a block of its own tier's call or by themselves), the ones the first partner streams,
the ones the choice left out (the processor computes them, or the 5090 after all: "rescued"), the partner's own, and those of the slow card, which sits the piece out while the partner computes its experts
from the record ring, two layers' shares side by side in one block. Each way has its tests; nobody had run them together, in one server, with the placement changing between the pieces.

The REAL protocol modules (the rig of test_formhp_worker_forward_wp11: host runtime, two partner threads with their request loop, the exchange over the fake fabric), the causal toy model of the wavefront's
tests, integer weights: any order of the sums gives the same bits, and the answer does not depend on where an expert lies. So one number per piece is the right one, whatever was moved before it.

Every seed: a rig, then a dozen steps -- experts moved at random (many at once into one layer of the slow card, as the exchange does), records missing from the ring, another choice of what is left out --
and after each a decode round, a short piece, a piece of one sub-chunk with the rest behind it, a wide one, or a wavefront."""
from __future__ import annotations

import os
import random

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_wp11_kit as kit  # noqa: E402
import test_formhp_pf_relief_1121 as rt  # noqa: E402
import test_formhp_pfovl_1026 as ovl  # noqa: E402
import test_formhp_pfpipe_1027 as pipe  # noqa: E402
import test_formhp_qwen_relief_wavefront_1223 as q9  # noqa: E402
import test_formhp_qwen_sit_out_1223 as so  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as cs_mod  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.srt.layers.moe import formhp_pf_relief as pr  # noqa: E402
from flliper.srt.layers.moe import formhp_pfhyb as HY  # noqa: E402
from flliper.srt.layers.moe.formhp_prefill_cpu_split import PrefillCpuSplit  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="stage-a-test-cpu")

L, E = kit.L, kit.E
SLOW, OWNER = q9.SLOW, q9.OWNER
PLACES = 64                                   # of a layer in the 5090's arena, as far as the block's slots are concerned
SEEDS = int(os.environ.get("WIDE_SEEDS", "12"))
FIRST = int(os.environ.get("WIDE_FIRST", "0"))
STEPS = 12


class _E:
    sg = su = sd = 1.0


class Row:
    """A row of host RAM: its bytes say whose they are, its scales as well. A row that is free keeps what it held."""

    def __init__(self):
        self.gu, self.down = torch.full((2,), 255, dtype=torch.uint8), torch.full((2,), 255, dtype=torch.uint8)
        self.sg = self.su = self.sd = 0.0

    def write(self, layer, e):
        for t in (self.gu, self.down):
            t[0], t[1] = layer, e
        self.sg = self.su = 1.0 + 100.0 * layer + e
        self.sd = 0.5 + 100.0 * layer + e


class Block:
    """What the converter makes of a batch: the experts it holds, in their order. Bytes under another expert's scales are a fault of the plan."""

    def __init__(self, w13, w2, gs13, gs2, W):
        assert torch.equal(w13, w2), "the two halves of a row belong to different experts"
        self.ids, self.W = [(int(a), int(b)) for a, b in w13.tolist()], W
        for (layer, e), a, b in zip(self.ids, gs13.tolist(), gs2.tolist()):
            assert (a, b) == (1.0 + 100.0 * layer + e, 0.5 + 100.0 * layer + e), f"expert {(layer, e)} under the scales {(a, b)}"

    def __call__(self, layer, s, x):
        la, e = self.ids[int(s)]
        assert la == layer, f"layer {layer} computes an expert of layer {la}"
        return kit.expert_forward(self.W.wgu[la, e], self.W.wd[la, e], x, self.W.kind)


def real_stream(r):
    """The streaming path itself (GpuStreamColdWave: ring, copies ahead, plans ahead, one block a layer, side calls), on tensors of the host."""
    now = [0]

    def convert(w13, w2, gs13, gs2, *, block=None):
        return Block(w13, w2, gs13, gs2, r.W)

    convert.grouped = convert.grouped_scales = True

    def tier_fn(block, h, slots, w):
        return fw.reference_masked_partial(block, now[0], h, slots, w)

    r.rows = {la: [Row() for _ in range(E)] for la in range(L)}
    for la in range(L):
        for e in range(E):
            if int(r.tmap.tier_of[la, e]) == fw.TIER_CPU:
                r.rows[la][int(r.tmap.cpu_row[la, e])].write(la, e)
    cs = cs_mod.GpuStreamColdWave(r.rows, device="cpu", wave=2, stream_all_min=1, sub_chunk_rows=8, convert=convert, tier_fn=tier_fn, pin=False, prefetch=True, ring_slots=12)
    cs.ring_rows_per_group, cs.live_rows = 1, r.tmap.live_cpu_rows
    call = cs.__call__

    class Named:
        """(the tier call above has to know its layer)"""

        def __getattr__(self, k):
            return getattr(cs, k)

        def __setattr__(self, k, v):
            setattr(cs, k, v)

        def __call__(self, layer, *a, **k):
            now[0] = int(layer)
            return call(layer, *a, **k)

    return Named()


class Stream:
    """The 5090's way for experts in host RAM: the rows it is told, as a block for the tier's own call or as a partial."""

    runs_on_gpu, stream_all_min = True, 0

    def __init__(self, r, rng):
        self.apply, self.rng = r.arenas[fw.TIER_CPU].apply, rng
        self.arenas = {la: [_E() for _ in range(E)] for la in range(L)}
        self.stats, self.seen = {"experts": 0, "bytes": 0}, {"block": 0, "partial": 0, "one": 0}

    def __call__(self, layer, h, slots, w, rows=None, as_block=False):
        if rows is not None:
            slots, w = PC.restrict_slots(slots, w, rows, E)
            self.stats["experts"] += len(rows)
            self.seen["one"] += len(rows) == 1
        if as_block and self.rng.random() < 0.7:
            used = sorted({int(s) for s in slots[slots >= 0].tolist()}, reverse=True)
            place = {s: i for i, s in enumerate(used)}
            ids = torch.tensor([[place.get(int(s), -1) for s in row] for row in slots], dtype=torch.int32).view(slots.shape)
            self.seen["block"] += 1
            return cs_mod.ColdBlock(lambda la, s, x: self.apply(la, used[s], x), ids, len(used), lambda: None)
        self.seen["partial"] += 1
        return fw.reference_masked_partial(self.apply, layer, h, slots, w)

    def take_times(self):
        return {"cold_h2d": 3.0, "cold_convert": 0.3, "cold_compute": 0.6}

    def end_round(self):
        pass


class Tier(fw.ReferenceTierExperts):
    def takes_beside(self, rows):
        return True

    def places(self, layer):
        return PLACES

    def beside(self, layer, h, ids, w, block):
        return fw.reference_masked_partial(lambda la, s, x: self.apply(la, s, x) if s < PLACES else block(la, s - PLACES, x), layer, h, ids, w)


def build(rng, monkeypatch, relief=True, cold=True, hybrid=True):
    import test_formhp_worker_forward_wp11 as wp11

    r = wp11.Rig()
    r.host.pfpy = None
    if r.host.prefillclock is not None:
        r.host.prefillclock.emit = lambda line: None
    r.lines = []
    r.host.pfovl.emit = r.lines.append
    r.host.host_experts, r.rows = Tier(r.arenas[fw.TIER_HOST].apply), None
    r.host.cold_stream = real_stream(r) if cold and rng.random() < 0.6 else Stream(r, rng)
    r.heat = np.where(np.random.default_rng(rng.randrange(1 << 30)).random((L, E)) < 0.5, 0.01, 100.0)
    if cold:
        sh = PC.create_local({"layers": L, "rows": E, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": 128})
        sh.offs[:], sh.rows[:], sh.header[3] = 0, E, 1
        pc = r.host.peer_cold = PC.HostPeerCold(sh, layers=L, stream_all_min=1)
        pc.stream_all_host_only, pc.no_cold_cards = False, frozenset({2})                # the slow card streams nothing
        pc.live_rows, pc.arenas = r.tmap.live_cpu_rows, r.host.cold_stream.arenas
        r.host.cold_stream.next_rows = lambda layer, T: pc.predict(layer, E, T)
        r.host.prefill_nosync = True
        apply_cpu = r.arenas[fw.TIER_CPU].apply

        def stager(layer, rows):
            def apply(h, slots, w):
                s2, w2 = PC.restrict_slots(slots, w, rows, E)
                return fw.reference_masked_partial(apply_cpu, layer, h, s2, w2)

            return apply, len(rows), len(rows) << 20

        r.peers[OWNER].cold = PC.PeerColdExecutor(sh, 0, device="cpu", wave=8, stager=stager, rank=1, emit=lambda line: None, deadline_s=5.0)
        r.cpu = []

        def engine(layer, h, slots, w):
            r.cpu.append(int((slots >= 0).sum()))
            return fw.reference_masked_partial(apply_cpu, layer, h.to(torch.float32), slots, w)

        r.host.cpu_split = PrefillCpuSplit(engine, cpu_per_expert_us=1.0, cpu_per_row_us=0.1, rates=lambda: (0.1, 0.01, 0.0))
        if hybrid:
            pc.hyb = HY.HybridColdSet(heat_fn=lambda: r.heat, rows_fn=r.tmap.host_cpu_rows, cpu_costs_fn=lambda: (1.0, 50.0, 1.0), expert_bytes=2_764_824, emit=lambda s: None)
            pc.hyb.min_stream_ms = 0.0
    if relief:
        store, main = so._Reading(), rt._Store()
        table = pr.ReliefTable.create(None, L, 8, stride=2, rec_bytes=2, ring_bytes=int(store.ring.t.numel()), peer_slots_=8, main_bytes=int(main.ring.t.numel()))
        r.rl = pr.PfRelief(r.tmap, {SLOW: (fw.TIER_PEER2, 0)}, store, lambda _l: None, "cpu", wave=8, min_chunks_=2, sub_chunk_rows=8, tier_fn=q9._tier_fn(r),
                           lander=rt._Lander(8), host_tier=fw.TIER_HOST, cpu_tier=fw.TIER_CPU, table=table, owner_cards=[1], layers_per_round=L)
        r.rp = pr.PfReliefPeer(1, "cpu", lambda _l: None, "", layers_per_round=L, n_experts=E, sub_chunk_rows=8, tier_fn=q9._tier_fn(r), lander=rt._Lander(16), slots=16,
                               attach=lambda _p: (table, store.ring.t, main.ring.t))
        r.rp.paths = {"tab": "t", "ring": "r"}
        assert r.rp.tick()
        r.host.pf_relief, r.peers[OWNER].pf_relief_peer = r.rl, r.rp
    return r


def move(r, layer, e, to):
    """One expert of one layer to the first free place of another tier: the map, its host copy, the weights."""
    m = r.tmap
    a = int(m.tier_of[layer, e])
    if a == to:
        return False
    key = lambda x, t: int(m.cpu_row[layer, x]) if t == fw.TIER_CPU else int(m.slot_of[layer, x])  # noqa: E731
    used = {key(x, to) for x in range(E) if int(m.tier_of[layer, x]) == to}
    k = next(i for i in range(E) if i not in used)
    r.arenas[to].rows[(layer, k)] = r.arenas[a].rows.pop((layer, key(e, a)))
    cell = (layer, e, to, -1 if to == fw.TIER_CPU else k, k if to == fw.TIER_CPU else -1)
    m.tier_of[layer, e], m.slot_of[layer, e], m.cpu_row[layer, e] = cell[2], cell[3], cell[4]
    m.note_cells(np.asarray([cell]))
    if to == fw.TIER_CPU and r.rows is not None:
        r.rows[layer][k].write(layer, e)
    return True


def exchange(r, rng):
    """What lies between two pieces: experts go where the heat wants them, many at once into one layer of the slow card; the room of a wide piece is lent (the 5090's go to host RAM) and given back."""
    n = 0
    layer = rng.randrange(L)
    for e in rng.sample(range(E), rng.randrange(0, 7)):                              # the slow card's layer
        if int(r.tmap.tier_of[layer, e]) == fw.TIER_CPU:
            n += move(r, layer, e, fw.TIER_PEER2)
    for _ in range(rng.randrange(0, 6)):
        n += move(r, rng.randrange(L), rng.randrange(E), rng.choice([fw.TIER_HOST, fw.TIER_PEER1, fw.TIER_PEER2, fw.TIER_CPU, fw.TIER_CPU]))
    return n


_WANT = {}


def want(monkeypatch, T):
    if T not in _WANT:
        r = build(random.Random(0), monkeypatch, relief=False, cold=False)
        try:
            toy, x = ovl.make_toy(r), ovl.tokens(T, 3)
            _WANT[T] = (toy, x, ovl.sequential(r, toy, x, [0])[0])
        finally:
            r.close()
    return _WANT[T]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (pr.ENV, pr.ENV_OVERLAP, "FLLIPER_FORMHP_SHM_DIR", pr.ENV_CTL, pr.ENV_SIT_OUT, pr.ENV_TWO, "FLLIPER_FORMHP_PFHYB_RESCUE"):
        monkeypatch.delenv(k, raising=False)


SEEN = {}


@pytest.mark.parametrize("seed", range(FIRST, FIRST + SEEDS))
def test_every_expert_once_whatever_was_moved(monkeypatch, seed):
    rng = random.Random(seed)
    r = build(rng, monkeypatch)
    told = []
    try:
        for step in range(STEPS):
            n = exchange(r, rng)
            r.heat = np.where(np.random.default_rng(rng.randrange(1 << 30)).random((L, E)) < 0.5, 0.01, 100.0)
            if rng.random() < 0.3:                                                   # some records are not in the ring yet
                r.rl.store.have = {k for k in so._all_records() if rng.random() < 0.8}
            kind = rng.choice(["decode", "short", "wide", "short+wide", "wave", "wide", "short+wide"])
            told.append((step, n, kind))
            if kind == "decode":
                r.forward(rng.randrange(1, 5))
                continue
            T = rng.randrange(1, 9) if kind == "short" else rng.randrange(17, 62)
            toy, x, y0 = want(monkeypatch, T)
            if kind == "wave":
                m = 8 * rng.randrange(1, max(2, T // 8))
                y = pipe.wavefront_k(r, toy, x, [m])[0]
            else:
                y = ovl.sequential(r, toy, x, [0] + ([rng.randrange(1, 9)] if kind == "short+wide" else []))[0]
            if not torch.equal(y, y0):
                bad = (y.float() != y0.float()).any(1).nonzero().reshape(-1).tolist()
                raise AssertionError(f"seed {seed} {told}: {kind} of {T} rows is wrong in {len(bad)} rows {bad[:12]}; sat_not={dict(r.rl.sit_not)} not_open={dict(r.rl.not_open)}")
        assert not r.errors, r.errors
    finally:
        hy, rp, rl = r.host.peer_cold.hyb, r.rp, r.rl
        for k, v in dict(pieces=len(told), moved=sum(t[1] for t in told), sat_out=rl.stats.get("sat_out", 0), relieved=rl.stats["experts"], beside=rp.stats["beside"], ahead=rp.stats["ahead_hits"],
                         left_out=hy.total["dropped"], rescued=hy.total.get("rescued", 0), processor=sum(r.cpu), **(dict(block=r.host.cold_stream.seen["block"], partial=r.host.cold_stream.seen["partial"]) if r.rows is None else
                                                               {f"real_{k}": r.host.cold_stream.stats.get(k, 0) for k in ("beside", "side_calls", "prefetch_hits", "plans_ahead", "plans_stale", "grouped_calls", "waves")}),
                         partner_streams=r.peers[OWNER].cold.stats["experts"], fallbacks=r.host.peer_cold.stats["fallbacks"] + hy.fallbacks + r.host.cold_stream_fallbacks).items():
            SEEN[k] = SEEN.get(k, 0) + int(v)
        r.stop.set()
        for t in r.threads:
            t.join(10.0)


def test_every_way_was_gone():
    """The pieces above went every way, or they prove nothing."""
    print("WEGE", SEEN)
    if SEEN:
        assert all(SEEN[k] > 0 for k in ("moved", "sat_out", "relieved", "beside", "ahead", "left_out", "rescued", "processor", "block", "partial", "partner_streams", "real_beside", "real_side_calls",
                                                "real_prefetch_hits", "real_plans_ahead", "real_grouped_calls")), SEEN
        assert SEEN["fallbacks"] == 0, SEEN
