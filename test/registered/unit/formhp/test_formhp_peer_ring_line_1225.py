# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 (FORMHP-PEER-RING-AIR): a partner card's ring of streamed experts is sized to its own line, not to the 5090's plan line; a V100's is priced with the three buffers it holds, at one size for
the round; the buffers of a smaller ring go back before a larger one is taken."""

import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import torch
from test_formhp_exl3_onematrix_1222 import H, I, _boot, ckpt  # noqa: F401  (the synthetic checkpoint: the format and its one-matrix kind)

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_peer_vram as PV
from flliper.srt.expfmt.formats import exl3 as FX
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA
from flliper.srt.expfmt.kernel_impl import exl3_rows as XR
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_v100_experts_exl3 as VX
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

L, R, RING, K, MIB = 4, 14, 8, 3, 1 << 20      # layers, RAM rows, experts a window, top-k
KNEE, EXPERT = 2048, 8297472 / MIB             # the 422B: rows a sub-chunk, MiB a staged expert


@pytest.fixture(autouse=True)
def _own(monkeypatch):
    monkeypatch.setattr(PV, "_P", {**PV._P, "samples": PV.deque(maxlen=PV.WINDOW_ROUNDS), "line": None, "cap_said": None})
    monkeypatch.setattr(PV, "_H", {"share": None, "ratio": {}, "stepped": set(), "near_seen": {}, "room_said": False})
    monkeypatch.setattr(PV, "ask_old_reports", lambda: 0)
    monkeypatch.setattr(PV, "nvml_free_mib", lambda card: None)
    monkeypatch.setattr(CF, "graph_private_free_bytes", lambda: 0)
    monkeypatch.delenv(PV.RING_AIR_ENV, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", "1024")


def _card(free, ret, *, blobs=2, line=(9.0, 0.0265, 35.0)):
    """A card's own figures: MiB free and in its cache, its measured price (a, b a row, the largest a)."""
    share = NS(stats=np.zeros((5, PC.N_ST)))
    PV._P.update(share=share, card=1, last_free=free, last_ret=ret, sub=KNEE, sblob=blobs * EXPERT, phys=0.0234, line=line, cap_said=None)
    row = share.stats[1]
    row[[PC.ST_PV_FREE, PC.ST_PV_RET, PC.ST_PV_SUB, PC.ST_PV_SBLOB, PC.ST_PV_PHYS]] = free, ret, KNEE, blobs * EXPERT, 0.0234
    row[[PC.ST_PV_A, PC.ST_PV_B, PC.ST_PV_AMAX]] = line
    return share


def _ring(ring=64):
    PV._P["cap_said"] = None
    return PV.ring_cap(ring)


def test_the_5090s_plan_line_does_not_move_a_partners_ring(monkeypatch):
    """MUTANT (the line of before): 32, 6 and 1 experts a window by whatever the 5090's passes are planned to."""
    for free, ret, blobs, ring, want in ((1170, 18, 2, 64, 39), (977, 204, 2, 64, 39), (961, 42, 3, 16, 16), (783, 272, 3, 16, 16)):       # nacht60 / nacht61, a 3080 and a V100
        _card(free, ret, blobs=blobs)
        got = set()
        for plan in ("400", "600", "1024", "4000"):
            monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", plan)
            got.add(_ring(ring))
        assert got == {want}, (free, got)


def test_a_host_that_plans_the_partners_to_the_plan_line_gets_rings_for_that(monkeypatch):
    """The bisect switch: both sides by the plan line, as before -- a ring for the hard line would cut the pass there."""
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_SOFT_PLAN", "0")
    share = _card(977, 204, line=(1.0, 0.0237, 1.0))
    share.stats[1, PC.ST_CAP] = _ring()
    PV._H["share"] = share
    assert share.stats[1, PC.ST_CAP] == 6 and PV.cap_rows(6144, 64)[0] == 6144


def test_what_stays_free_is_the_hard_line_the_users_reserve_and_the_air(monkeypatch):
    a, b, _top = PV._P["line"] or (9.0, 0.0265, 35.0)
    for reserve in (0, 640):
        monkeypatch.setitem(CF._USER_RESERVE, "bytes", reserve * MIB)
        for air in ("", "0", "250", "x"):
            monkeypatch.setenv(PV.RING_AIR_ENV, air)
            _card(2000, 100)
            n = _ring(256)
            left = 2100 - n * 2 * EXPERT - a - b * KNEE
            keep = 400 + reserve + (100 if air in ("", "x") else int(air))
            keep += max(0.0, 26.0 - (100 if air in ("", "x") else int(air)))          # (its worst round took 26 MiB more than the price: they stay free as well)
            assert keep <= left < keep + 2 * EXPERT, (reserve, air, n, left)
    monkeypatch.setitem(CF._USER_RESERVE, "bytes", 0)
    monkeypatch.setenv(PV.RING_AIR_ENV, "624")                                                 # the small ring of nacht61, for a comparison in one run
    _card(977, 204)
    assert _ring() in (5, 6)
    from flliper.srt import formhp_pf2b_switches as SW

    assert PV.RING_AIR_ENV in SW.NAMES


def test_the_ring_never_costs_the_pass_its_width():
    """The host checks a pass against the hard line with the card's WORST round. MUTANT (the ring by the price alone): a card that once took 200 MiB more than its price cuts 6 144 rows to one page."""
    g = np.random.default_rng(3)
    for _ in range(400):
        free, ret = float(g.uniform(500, 2500)), float(g.uniform(0, 600))
        a, b = float(g.uniform(0, 120)), float(g.uniform(0.0234, 0.1))
        share = _card(free, ret, blobs=int(g.integers(2, 4)), line=(a, b, a + float(g.choice([0.0, 20.0, 90.0, 250.0]))))
        n = _ring()
        share.stats[1, PC.ST_CAP] = n
        PV._H["share"] = share
        rows, note, _who = PV.cap_rows(6144, 64)
        assert 1 <= n <= 64 and (rows == 6144 or n == 1), (free, ret, n, rows, note)


def test_a_card_says_what_its_ring_leaves_free(caplog):
    _card(977, 204)
    with caplog.at_level("INFO"):
        _ring()
    line = next(r.getMessage() for r in caplog.records if "PEERROOM card=1" in r.getMessage())
    assert "- line 400 = 781 MiB, 100 of them stay free (" + PV.RING_AIR_ENV + ")" in line and "a 9 (at most 35)" in line and "cap=39" in line


class _Cuda:
    """A card's driver and allocator: ``cache`` MiB in the allocator's hands."""

    def __init__(self, free, cache):
        self.free, self.held, self.cache, self.trims = free, 200, cache, 0

    def mem_get_info(self, *a):
        return int(self.free * MIB), 20480 * MIB

    def memory_allocated(self, *a):
        return int(self.held * MIB)

    def memory_reserved(self, *a):
        return int((self.held + self.cache) * MIB)

    def memory_stats_as_nested_dict(self, *a):
        raise RuntimeError("not here")

    def empty_cache(self):
        self.trims, self.free, self.cache = self.trims + 1, self.free + self.cache, 0


@pytest.mark.parametrize("cache,free,cap,last,trims", [(202, 986, 39, 8, 1),      # the warm-up's buffers beside a ring that fits only without them: they go back, however little they are
                                                       (202, 986, 6, 8, 0),       # a small ring fits beside them
                                                       (202, 986, 39, 39, 0),     # the last round's buffers are the next one's
                                                       (20, 700, 39, 8, 0)])      # nothing worth the ten milliseconds
def test_the_buffers_of_a_smaller_ring_go_back_before_a_larger_one_is_taken(monkeypatch, cache, free, cap, last, trims):
    """nacht60: 456 MiB free behind the first wide pass, some 590 behind every later one. MUTANT (256 MiB at least, as before): no trim."""
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_CACHE_TRIM_HEADROOM_MIB", "128")
    monkeypatch.setitem(CF.CACHE_TRIM, "t", -1e9)
    share = _card(free, cache)
    share.stats[1, PC.ST_CAP] = cap
    c = _Cuda(free, cache)
    monkeypatch.setitem(PV.MEM, "cuda", c)
    PV._P.update(pf_ran=True, trim_poor=False, trims=0, stage=last * 2 * EXPERT)
    assert PV.round_start() == (free + cache * trims, cache * (1 - trims)) and c.trims == trims
    PV.round_start()
    assert c.trims == trims                                                # once behind a prefill round, not round after round in a decode


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- the buffers, on real EXL3 rows
def block(seed, n):
    g = torch.Generator().manual_seed(seed)
    f = {}
    for name, (shape, dt) in XA.field_shapes(H, I, 3, 3).items():
        f[name] = torch.randint(-32768, 32768, (n, *shape), generator=g, dtype=torch.int32).to(dt) if dt == torch.int16 else (torch.randn((n, *shape), generator=g) * 0.25).to(dt)
    return XA.Exl3ArenaBlock(**f, codebook="mul1")


@pytest.fixture
def world(ckpt):  # noqa: F811
    from test_formhp_peercold_1026 import _place_into

    _boot(ckpt[0])
    FX._BOOT.update(bits={l: (3, 3) for l in range(L)})
    ram = {l: XR.row_objects(*XR.rows_from_block(block(l, R)), H, I, 3, 3, "mul1") for l in range(L)}
    share = PC.create_local(PC.ColdShare.layout_for(ram, n_cards=5))
    share.publish(_place_into(share, ram))
    return NS(share=share, ram=ram)


def executor(w, v100=False, convert=None, seat=0):
    return PC.PeerColdExecutor(w.share, seat, device="cpu", wave=RING, ring_max=RING, convert=(convert or VX.cold_convert()) if v100 else None, emit=lambda line: None, sub_rows=64, hidden=H,
                               tier_fn=lambda blk, h, pos, weights: XA.masked_moe(h.float(), blk, pos, weights, out_fp32=True))


def one_pass(ex, seed=0, n=RING):
    """A prefill round as FormhpPeerRuntime._serve runs it: a layer's copy is under way while the one before computes; two parts of the rows a window. ``n``: experts a window, or one number a layer.
    -> (the partials, where every layer's fields lay)."""
    g = torch.Generator().manual_seed(seed)
    per = [n] * L if isinstance(n, int) else list(n)
    mine = [sorted(torch.randperm(R, generator=g)[:per[l]].tolist()) for l in range(L)]
    h, w = torch.randn(6, H, generator=g), torch.rand(6, K, generator=g)
    out, at, nxt = [], [], None
    ex.clock.begin(False)
    for l in range(L):
        ids = torch.stack([torch.randperm(R, generator=g)[:K] for _ in range(6)])
        st = ex.stage_finish(nxt if nxt is not None else ex.stage_copy(l, mine[l]))
        nxt = ex.stage_copy(l + 1, mine[l + 1]) if l + 1 < L else None
        out.extend(ex.apply(st, h[a:a + 3], ids[a:a + 3], w[a:a + 3]) for a in (0, 3))
        at.append({f: int(getattr(st.mb, f).data_ptr()) for f in XA.FIELDS})
    ex.end_round(L)
    return out, at


def test_a_v100_holds_three_buffers_of_one_size_and_computes_the_same(world, monkeypatch):
    """MUTANT (a fresh copy a window): as many pieces of memory as windows, none of them in the price."""
    made = []
    base = VX.cold_convert()
    plain = lambda *a, layer=None: base(*a, layer=layer)                      # noqa: E731  (the converter of before: no rows of its own)
    plain.wants_layer = True
    real = base.rows_for
    base.rows_for = lambda layer, n, device: made.append((layer, n)) or real(layer, n, device)
    for seed, n in ((1, (3, 8, 5, 7)), (2, (8, 1, 8, 2))):
        ref, _ = one_pass(executor(world, True, plain), seed, n)
        ex = executor(world, True, base)
        world.share.stats[ex.card, PC.ST_CAP] = RING
        made.clear()
        got, at = one_pass(ex, seed, n)
        assert all(torch.equal(x, y) for x, y in zip(ref, got)) and float(ref[0].abs().max()) > 0
        assert made == [(0, RING)] and all(a == at[0] for a in at)               # one set of rows, at the ring's size, for every window of the round
        assert ex.blobs == 3 and ex.clock.stage_mib == pytest.approx(3 * RING * world.share.expert_bytes_max / MIB)
        assert ex.__dict__.get("_third") is None and ex._bufs == [None, None]     # the round is over: they go back


def test_the_price_of_a_ring_row_is_what_the_card_holds(world):
    per = world.share.expert_bytes_max / MIB
    a, b = executor(world, False, seat=0), executor(world, True, seat=2)
    s = world.share.stats
    assert s[a.card, PC.ST_PV_SBLOB] == pytest.approx(2 * per) and s[b.card, PC.ST_PV_SBLOB] == pytest.approx(3 * per)
    one_pass(a, 3)
    assert a.blobs == 2 and a.clock.stage_mib == pytest.approx(2 * RING * per) and a.__dict__.get("_third") is None      # a 3080 computes from the staged rows themselves


def test_a_layer_of_another_form_gets_rows_of_its_own(world, monkeypatch):
    ex = executor(world, True)
    world.share.stats[ex.card, PC.ST_CAP] = RING
    a = ex._third_buf(0, 2)
    assert ex._third_buf(1, 3)["w13"].data_ptr() == a["w13"].data_ptr()
    geo = world.share.geometry_of(0)
    monkeypatch.setattr(world.share, "geometry_of", lambda l: geo if l != 2 else ((geo[0][0] + 1,), *geo[1:]))
    assert ex._third_buf(2, 3)["w13"].data_ptr() != a["w13"].data_ptr()
