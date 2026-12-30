# SPDX-License-Identifier: Apache-2.0
"""formhp-peercold-1026: a prefill window's cold (CPU-tier) experts are split over all three cards; each 3080 streams its share
over its own link out of the shared CPU-tier arena and adds it into its partials.

Pinned here (CPU only, one file, plain pytest, never -n):
  * ``lpt_assign``: equal cards -> an even split with the 3080s first on ties; a faster card / a lighter resident load takes more;
    a peer's ring caps it; a row a peer cannot read stays on the host; finishes come out balanced;
  * ``RateModel``: seeds until measured, folds measurements (exponential average), reads the peers' published rows;
  * ``ColdShare``: the layout holds every CPU row; ``CpuTier.place`` allocates out of it through ``set_arena_source``; ``publish``
    records the byte offsets; a peer's ``expert_view`` reads the host's bytes (and sees an in-place swap write); three ranks over
    ``open_cold_share`` map ONE file (uniform verdict; a failing rank 0 turns the share off on every rank);
  * ``PeerColdExecutor`` with the REAL ggml -> Marlin conversion (TRITON_INTERPRET) and a dense Marlin reference: its share's partial
    equals the dense reference of exactly its rows, staged once and applied to several sub-chunks;
  * WP11 rig (host + two peer threads + door): a prefill window is split (every card takes rows), the host streams only its rows,
    the outputs equal the dense reference exactly; a peer whose share fails names it on the board and the host computes that share
    (outputs unchanged); a decode window is never split; FORMHP-PREFILLCLOCK carries ``cold_split=`` on the host and one line per
    round on each peer.
"""

from __future__ import annotations

import os
import sys
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_placement import TIER_CPU
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

EQ = np.array([[0.1, 0.01, 0.001]] * 3)


# ---------------------------------------------------------------------------------------------------------------------
# the split
# ---------------------------------------------------------------------------------------------------------------------
def test_equal_cards_split_evenly_and_ties_go_to_the_3080s():
    split, fin = PC.lpt_assign(list(range(9)), None, EQ, [0.0, 0.0, 0.0], [1 << 30, 99, 99])
    assert sorted(len(v) for v in split.values()) == [3, 3, 3]
    one, _ = PC.lpt_assign([5], None, EQ, [0.0, 0.0, 0.0], [1 << 30, 99, 99])
    assert one[PC.CARD_P1] == [5]  # a single expert goes to a 3080, not the 5090
    two, _ = PC.lpt_assign([5, 6], None, EQ, [0.0, 0.0, 0.0], [1 << 30, 99, 99])
    assert two[PC.CARD_HOST] == [] and len(two[PC.CARD_P1]) == len(two[PC.CARD_P2]) == 1
    assert max(fin) - min(fin) <= 0.11 + 1e-9


def test_faster_card_and_lighter_resident_load_take_more_and_finish_together():
    rates = EQ.copy()
    rates[PC.CARD_HOST] = [0.05, 0.005, 0.0005]  # twice as fast
    split, fin = PC.lpt_assign(list(range(40)), None, rates, [0.0, 0.0, 0.0], [1 << 30, 99, 99])
    assert len(split[PC.CARD_HOST]) > len(split[PC.CARD_P1]) and len(split[PC.CARD_HOST]) > len(split[PC.CARD_P2])
    assert max(fin) - min(fin) <= 0.11 + 1e-9
    # formhp-pfbw-1026: the resident load is SM work -- it costs a card where the SMs bind (conversion / compute), not where its
    # copies bind (the copy engine runs beside the resident experts)
    sm_bound = np.array([[0.01, 0.1, 0.001]] * 3)
    split2, _ = PC.lpt_assign(list(range(30)), None, sm_bound, [1.0, 0.0, 0.0], [1 << 30, 99, 99])
    assert len(split2[PC.CARD_HOST]) < len(split2[PC.CARD_P1])


def test_pfbw_resident_work_overlaps_the_copies_two_resources_per_card():
    """formhp-pfbw-1026 (formb46): a resident share shorter than the card's copies costs it nothing -- the old one-clock model added
    it to every copy and handed the host the 3080s' rows."""
    link_bound = np.array([[0.1, 0.01, 0.0]] * 3)
    split, fin = PC.lpt_assign(list(range(30)), None, link_bound, [0.0, 0.5, 0.5], [1 << 30, 99, 99])
    assert sorted(len(v) for v in split.values()) == [10, 10, 10]  # 0.5 ms resident hides under 1.0 ms of copies
    assert max(fin) - min(fin) <= 0.011 + 1e-9
    # the copy -> convert chain: a card's finish is its last copy + that expert's conversion (+ compute), never less
    one, fin1 = PC.lpt_assign([3], None, link_bound, [0.0, 0.0, 0.0], [1 << 30, 99, 99])
    assert fin1[PC.CARD_P1] == pytest.approx(0.1 + 0.01) and one[PC.CARD_P1] == [3]


def test_pfbw_stream_all_prices_the_compute_per_expert():
    """formhp-pfbw-1026: a stream-all window (no counts) prices a streamed expert's compute per card (measured ms per expert-row x
    rows) -- a card that computes 2.6x slower (a 3080 against the 5090, formb46) takes fewer experts."""
    rates = np.array([[0.01, 0.0, 0.0]] * 3)
    split, _ = PC.lpt_assign(list(range(60)), None, rates, [0.0, 0.0, 0.0], [1 << 30, 99, 99], per_expert_ms=[0.06, 0.156, 0.156])
    assert len(split[PC.CARD_HOST]) > 2 * len(split[PC.CARD_P1]) and len(split[PC.CARD_P1]) >= len(split[PC.CARD_P2]) - 1
    flat, _ = PC.lpt_assign(list(range(60)), None, rates, [0.0, 0.0, 0.0], [1 << 30, 99, 99])
    assert sorted(len(v) for v in flat.values()) == [20, 20, 20]  # without it: the old uniform 1-lookup price


def test_routed_counts_weigh_the_compute_and_the_heaviest_goes_first():
    counts = {0: 1000.0, 1: 1.0, 2: 1.0, 3: 1.0}
    rates = np.array([[0.0, 0.0, 0.001]] * 3)
    split, fin = PC.lpt_assign([0, 1, 2, 3], counts, rates, [0.0, 0.0, 0.0], [1 << 30, 9, 9])
    assert split[PC.CARD_P1] == [0]  # the heaviest row first, to the preferred 3080 ...
    assert len(split[PC.CARD_P1]) == 1  # ... which then takes nothing else (it already finishes last)


def test_peer_ring_caps_and_unreadable_rows_stay_on_the_host():
    split, _ = PC.lpt_assign(list(range(20)), None, EQ, [0.0, 0.0, 0.0], [1 << 30, 4, 2])
    assert len(split[PC.CARD_P1]) == 4 and len(split[PC.CARD_P2]) == 2 and len(split[PC.CARD_HOST]) == 14
    split, _ = PC.lpt_assign(list(range(6)), None, EQ, [0.0, 0.0, 0.0], [1 << 30, 9, 9],
                             eligible=lambda c, r: c == PC.CARD_HOST or r % 2 == 0)
    assert all(r % 2 == 0 for c in (PC.CARD_P1, PC.CARD_P2) for r in split[c])
    assert sorted(sum(split.values(), [])) == list(range(6))


def test_rate_model_seeds_folds_and_reads_the_board():
    sh = PC.create_local({"layers": 1, "rows": 2, "gu_shape": (2, 1, 36), "down_shape": (2, 1, 36), "size": 4 << 20,
                          "expert_bytes": 192})
    rm = PC.RateModel(sh)
    t = rm.table()
    assert t[PC.CARD_P1, PC.ST_H2D] == PC.START_H2D_MS_PER_EXPERT and t[PC.CARD_P1, PC.ST_CAP] == PC.START_PEER_CAP
    row = sh.stats[PC.CARD_P2]
    # formhp-pfbal-1026: samples large enough to carry a rate (>= MIN_RATE_EXPERTS experts, >= MIN_RATE_LOOKUPS lookups)
    PC.RateModel.update(row, h2d_ms=10.0, conv_ms=2.0, comp_ms=5.0, experts=10, lookups=400, res_ms=8.0, tokens=4)
    assert row[PC.ST_VALID] == 1 and row[PC.ST_H2D] == pytest.approx(1.0) and row[PC.ST_COMP] == pytest.approx(0.0125)
    PC.RateModel.update(row, h2d_ms=20.0, conv_ms=2.0, comp_ms=5.0, experts=10, lookups=400, res_ms=8.0, tokens=4)
    assert row[PC.ST_H2D] == pytest.approx((1 - PC.RATE_EWMA) * 1.0 + PC.RATE_EWMA * 2.0)
    sh.stats[PC.CARD_P2, PC.ST_CAP] = 7
    t = rm.table()
    assert t[PC.CARD_P2, PC.ST_H2D] == pytest.approx(row[PC.ST_H2D]) and t[PC.CARD_P2, PC.ST_CAP] == 7
    assert t[PC.CARD_P1, PC.ST_H2D] == PC.START_H2D_MS_PER_EXPERT  # not measured yet: the seed


# ---------------------------------------------------------------------------------------------------------------------
# the shared file
# ---------------------------------------------------------------------------------------------------------------------
def _ggml_arenas(n_layers=2, rows=5):
    import test_formhp_prefill_stream_1026 as ps

    return {l: [ps.expert(100 * l + 10 * i + 1) for i in range(rows)] for l in range(n_layers)}


def _place_into(share, arenas):
    """What CpuTier.place does with an arena source: one alloc per layer, the experts copied in, 64 B padded."""
    from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import ExpertGGML

    placed = {}
    for l, exps in arenas.items():
        sizes = [(e.gu.numel() + 63) // 64 * 64 + (e.down.numel() + 63) // 64 * 64 for e in exps]
        buf = share.alloc(sum(sizes))
        flat, off, out = torch.frombuffer(buf, dtype=torch.uint8), 0, []
        for e in exps:
            gu = flat[off : off + e.gu.numel()].view(e.gu.shape)
            off += (e.gu.numel() + 63) // 64 * 64
            dn = flat[off : off + e.down.numel()].view(e.down.shape)
            off += (e.down.numel() + 63) // 64 * 64
            gu.copy_(e.gu)
            dn.copy_(e.down)
            out.append(ExpertGGML(gu, dn, e.sg, e.su, e.sd))
        placed[l] = out
    return placed


def test_share_layout_publish_and_views_read_the_hosts_bytes():
    arenas = _ggml_arenas()
    sh = PC.create_local(PC.ColdShare.layout_for(arenas))
    placed = _place_into(sh, arenas)
    inside, outside = sh.publish(placed)
    assert (inside, outside) == (10, 0) and sh.active
    assert sh.alloc(sh.size) is None and sh.alloc_failures == 1  # full: the caller keeps a private mapping, counted
    for l in (0, 1):
        for r in range(5):
            v = sh.expert_view(l, r)
            assert torch.equal(v.gu, arenas[l][r].gu) and torch.equal(v.down, arenas[l][r].down)
            assert v.sg == pytest.approx(arenas[l][r].sg) and v.sd == pytest.approx(arenas[l][r].sd)
    placed[1][3].gu.fill_(7)  # an in-place swap write on the host ...
    assert int(sh.expert_view(1, 3).gu.view(-1)[0]) == 7  # ... is what the peer streams


def test_cpu_tier_place_allocates_out_of_the_arena_source():
    from flliper.srt.layers.moe import formhp_cpu_tier as T

    arenas = _ggml_arenas(1, 3)
    sh = PC.create_local(PC.ColdShare.layout_for(arenas))
    tier = T.CpuTier(threads_per_ccd=1)
    try:
        T.set_arena_source(sh)
        placed = tier.place(arenas[0])
    finally:
        T.set_arena_source(None)
        tier.close()
    inside, outside = sh.publish({0: placed})
    assert (inside, outside) == (3, 0)
    for r in range(3):
        assert torch.equal(sh.expert_view(0, r).gu, arenas[0][r].gu)


def _three_ranks(fn):
    from flliper.srt.layers.moe.formhp_transport import ThreadRendezvous

    rvs = ThreadRendezvous.make(3)
    got, errs = [None] * 3, []

    def run(r):
        try:
            got[r] = fn(rvs[r])
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)

    ts = [threading.Thread(target=run, args=(r,)) for r in range(3)]
    [t.start() for t in ts]
    [t.join(120) for t in ts]
    assert not errs and not any(t.is_alive() for t in ts), errs
    return got


def test_open_cold_share_maps_one_file_on_three_ranks(tmp_path):
    arenas = _ggml_arenas(1, 2)
    d = str(tmp_path)
    got = _three_ranks(lambda rv: PC.open_cold_share(rv, arenas if rv.rank == 0 else None, directory=d, pin=False))
    assert all(g[0] is not None and g[1] == "" for g in got), got
    host, peer = got[0][0], got[2][0]
    host.publish(_place_into(host, arenas))
    assert peer.active, "the peer's mapping must see the host's header"
    assert torch.equal(peer.expert_view(0, 1).gu, arenas[0][1].gu)
    assert not list(tmp_path.iterdir())  # unlinked after every rank mapped it
    # a rank 0 without arenas: off on every rank, by name
    got = _three_ranks(lambda rv: PC.open_cold_share(rv, None, directory=d, pin=False))
    assert all(g[0] is None and "no CPU tier arenas" in g[1] for g in got), got


# ---------------------------------------------------------------------------------------------------------------------
# the peer executor with the real conversion
# ---------------------------------------------------------------------------------------------------------------------
def test_peer_executor_partial_equals_the_dense_reference_of_its_rows():
    import test_formhp_prefill_stream_1026 as ps

    arenas = {0: ps.arena(8)}
    sh = PC.create_local(PC.ColdShare.layout_for(arenas))
    sh.publish(_place_into(sh, arenas))
    ex = PC.PeerColdExecutor(sh, 0, device="cpu", wave=4, tier_fn=ps.marlin_dense_tier_fn, emit=lambda line: None,
                             ring_max=4)  # formhp-peerring-1027: the stage limit is the ring's max
    mine = [1, 4, 6]
    staged = ex.stage(0, mine)
    h, slots, w = ps.window(3, T=10, cold=8, n_rows=8)
    ref_slots, ref_w = PC.restrict_slots(slots, w, mine, 8)
    for s0, c in ((0, 6), (6, 4)):  # two sub-chunks share one staging
        got = ex.apply(staged, h[s0 : s0 + c], slots[s0 : s0 + c], w[s0 : s0 + c])
        ref = ps.dense_reference(arenas[0], h[s0 : s0 + c], ref_slots[s0 : s0 + c], ref_w[s0 : s0 + c])
        ps.assert_near(got, ref)
    with pytest.raises(ValueError, match="ring holds at most 4"):
        ex.stage(0, [0, 1, 2, 3, 5])
    assert sh.stats[PC.CARD_P1, PC.ST_CAP] == 4  # the ring published for the host's split


# ---------------------------------------------------------------------------------------------------------------------
# WP11 rig
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def rig_factory():
    import test_formhp_worker_forward_wp11 as wp11

    rigs = []

    def make(**kw):
        r = wp11.Rig(**kw)
        rigs.append(r)
        return r

    yield make
    for r in rigs:
        r.stop.set()
        for t in r.threads:
            t.join(10.0)


class RowStream:
    """The host's cold stream on the rig: the reference partial of the CPU arena for ``rows`` only."""

    stream_all_min = 1 << 30

    def __init__(self, rig, n_rows):
        self.apply = rig.arenas[TIER_CPU].apply
        self.arenas = {l: [None] * n_rows for l in range(4)}
        self.calls = []
        self.stats = {"experts": 0, "bytes": 0}

    def __call__(self, layer, h, slots, w, rows=None):
        self.calls.append((layer, int(h.shape[0]), None if rows is None else sorted(rows)))
        if rows is not None:
            slots, w = PC.restrict_slots(slots, w, rows, len(self.arenas[layer]))
            self.stats["experts"] += len(rows)
        return fw.reference_masked_partial(self.apply, layer, h, slots, w)

    def take_times(self):
        return {"cold_h2d": 3.0, "cold_convert": 0.3, "cold_compute": 0.6}


class _E:
    def __init__(self):
        self.sg = self.su = 1.0
        self.sd = 1.0


def _wire(rig, fail_seat=None):
    import formhp_wp11_kit as kit

    n_rows = kit.COUNTS[TIER_CPU]
    stream = RowStream(rig, n_rows)
    stream.arenas = {l: [_E() for _ in range(n_rows)] for l in range(kit.L)}
    rig.host.cold_stream = stream
    sh = PC.create_local({"layers": kit.L, "rows": n_rows, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20,
                          "expert_bytes": 128})
    sh.offs[:] = 0  # every row readable by the peers (the rig's stager computes from the reference arena)
    sh.rows[:] = n_rows
    sh.header[3] = 1
    rig.host.peer_cold = PC.HostPeerCold(sh, layers=kit.L, stream_all_min=1 << 30)
    rig.host.peer_cold.stream_all_host_only = False  # formhp-pfbw-1026: these tests pin the three-card stream-all split
    cpu_apply = rig.arenas[TIER_CPU].apply
    lines = {1: [], 2: []}
    for rank, peer in rig.peers.items():
        seat = rank - 1

        def stager(layer, rows, seat=seat):
            if fail_seat == seat:
                raise RuntimeError("ring did not fit (test)")

            def apply(h, slots, w):
                s2, w2 = PC.restrict_slots(slots, w, rows, n_rows)
                return fw.reference_masked_partial(cpu_apply, layer, h, s2, w2)

            return apply, len(rows), len(rows) << 20

        peer.cold = PC.PeerColdExecutor(sh, seat, device="cpu", wave=8, stager=stager, rank=rank, emit=lines[rank].append,
                                        deadline_s=5.0)
    return stream, sh, lines


def test_prefill_window_is_split_over_three_cards_and_equals_the_reference(rig_factory):
    rig = rig_factory()
    stream, sh, lines = _wire(rig)
    host_lines = []
    rig.host.prefillclock.emit = host_lines.append
    rig.forward(12)  # prefill (T > 4 decode rows, 2 sub-chunks): checked against the dense reference, exactly
    rig.forward(3)   # decode: the door, never split, never stamped
    rig.close()
    pc = rig.host.peer_cold
    assert pc.stats["peer1"] > 0 and pc.stats["peer2"] > 0, pc.stats
    assert rig.peers[1].cold.stats["experts"] == pc.stats["peer1"] and rig.peers[2].cold.stats["experts"] == pc.stats["peer2"]
    assert all(rows is not None for _l, _T, rows in stream.calls)  # the host streamed its rows only
    assert sum(len(r) for _l, _T, r in stream.calls) == pc.stats["host"]
    assert rig.cold_calls == 0 and pc.stats["fallbacks"] == 0
    assert len(host_lines) == 1 and "cold_split=host:" in host_lines[0] and "cold_host_pct=" in host_lines[0]
    for rank in (1, 2):
        assert len(lines[rank]) == 1 and f"FORMHP-PREFILLCLOCK rank={rank} card=peer{rank}" in lines[rank][0]
        assert " tokens=12 " in lines[rank][0] and "cold_share_pct=" in lines[rank][0] and "wait_ms=" in lines[rank][0]
    # formhp-pfbal-1026: a 12-row round carries no rate (MIN_RATE_ROWS / MIN_RATE_EXPERTS): nothing folded, the seeds stay
    assert sh.stats[PC.CARD_HOST, PC.ST_VALID] == 0


def test_a_failing_peer_share_is_computed_by_the_host_by_name(rig_factory, caplog):
    rig = rig_factory()
    stream, sh, lines = _wire(rig, fail_seat=1)
    rig.host.prefillclock.emit = lambda line: None
    with caplog.at_level("WARNING"):
        rig.forward(12)  # still exact against the dense reference
    rig.close()
    pc = rig.host.peer_cold
    assert pc.stats["fallbacks"] >= 1 and rig.peers[2].cold.stats["failures"] >= 1
    assert any("FORMHP-PEERCOLD FALLBACK host card=2" in r.getMessage() for r in caplog.records)


def test_peer_without_an_active_board_serves_residents_only(rig_factory):
    rig = rig_factory()
    stream, sh, lines = _wire(rig)
    rig.host.peer_cold = None
    sh.header[3] = 0
    rig.host.prefillclock.emit = lambda line: None
    rig.forward(12)
    rig.close()
    assert all(rows is None for _l, _T, rows in stream.calls)  # the old route: the host streams every cold expert
    assert rig.peers[1].cold.stats["windows"] == 0


def test_env_switch_default_on(monkeypatch):
    assert PC.peer_cold_enabled() is True
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_COLD", "0")
    assert PC.peer_cold_enabled() is False


def test_the_plan_books_the_peer_ring(monkeypatch):
    from flliper.srt import formhp_plan as fp

    on = fp.peer_cold_ring_mib()
    # formhp-peeroom-1029: wave x (ggml copy + its Marlin conversion + the next layer's prefetched copy), the runtime's own count
    w = PC.peer_wave()  # formhp-pfbal2-1031: the 3080s' own booked wave (default 64), not the host's 32
    assert on == pytest.approx(w * PC.PEER_RING_BLOBS_PER_ROW * fp.EXPERT_LAYER_BYTES / 2**20)
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_PF_BOOK", "0")
    assert fp.peer_cold_ring_mib() == pytest.approx(w * 2 * fp.EXPERT_LAYER_BYTES / 2**20)  # the 26.10. post
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_PF_BOOK")
    base = fp.peer_runtime_measured_mib()
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_COLD", "0")
    assert fp.peer_cold_ring_mib() == 0.0 and fp.peer_runtime_measured_mib() == pytest.approx(base - on)


# ---------------------------------------------------------------------------------------------------------------------
# rebase onto prefill phase 2 (int d5cf479fa): the host's prefetch ring queues only the host's share; memfd backing + THP
# ---------------------------------------------------------------------------------------------------------------------
def test_host_prefetch_queues_only_the_hosts_rows_and_hits():
    import test_formhp_prefill_stream_1026 as ps
    from flliper.srt.layers.moe import formhp_cold_stream as CS

    arenas = {0: ps.arena(8), 1: [ps.expert(500 + 10 * i) for i in range(8)]}
    cs = CS.GpuStreamColdWave(arenas, device="cpu", wave=3, stream_all_min=1, sub_chunk_rows=64,
                              tier_fn=ps.marlin_dense_tier_fn, pin=False, prefetch=True)
    mine1 = [1, 4, 6]
    cs.next_rows = lambda layer, T: mine1 if layer == 1 else None
    h, slots, w = ps.window(5, T=10, cold=8, n_rows=8)
    cs(0, h, slots, w, rows=[0, 2])
    assert [a[0] for a in cs._ahead[1]] == [tuple(mine1)]  # one wave of layer 1, the host's rows only
    got = cs(1, h, slots, w, rows=mine1)
    assert cs.stats["prefetch_hits"] == 1
    s2, w2 = PC.restrict_slots(slots, w, mine1, 8)
    ps.assert_near(got, ps.dense_reference(arenas[1], h, s2, w2))
    cs.end_round()


def test_stream_all_prediction_and_assignment_agree_and_need_no_read():
    import formhp_wp11_kit  # noqa: F401  (sys.path)

    n_rows, L = 9, 3
    sh = PC.create_local({"layers": L, "rows": n_rows, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20,
                          "expert_bytes": 128})
    sh.offs[:] = 0
    pc = PC.HostPeerCold(sh, layers=L, stream_all_min=16)
    pc.stream_all_host_only = False  # formhp-pfbw-1026: the three-card stream-all split (A/B path)
    arena = [_E() for _ in range(n_rows)]
    slots = torch.full((32, 2), -1, dtype=torch.int32)
    pc.assign(0, 100, slots, arena, 32, stream=True, n_cold=-1)  # layer 0 freezes the round's rates
    pred = pc.predict(1, n_rows, 32)
    host = pc.assign(1, 101, slots, arena, 32, stream=True, n_cold=-1)  # n_cold unknown (GPU classify): still split
    assert host == pred and len(host) < n_rows
    own = sh.owners[1]
    assert own[0] == 102 and sorted(np.flatnonzero(own[1:] >= 0).tolist()) == list(range(n_rows))
    assert pc.predict(1, n_rows, 8) is None  # not a stream-all window: no prediction


@pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="this python build has no os.memfd_create (the build machine test box) -- the test runs on the rig host")
def test_memfd_backing_gets_huge_pages_and_the_file_fallback_works(tmp_path):
    arenas = {0: [type("X", (), {"gu": torch.zeros(4096, 256, dtype=torch.uint8),
                                  "down": torch.zeros(4096, 256, dtype=torch.uint8)})() for _ in range(8)]}
    got = _three_ranks(lambda rv: PC.open_cold_share(rv, arenas if rv.rank == 0 else None, directory=str(tmp_path), pin=False))
    sh = got[0][0]
    assert sh.backing == "memfd" and got[2][0].backing == "memfd" and not list(tmp_path.iterdir())
    sh.flat[sh.data_off:].fill_(1)  # touch the data pages
    assert got[1][0].flat[sh.data_off + 12345].item() == 1  # one memory object on every rank
    if PC.shmem_thp_state() in ("advise", "always", "within_size", "force"):
        assert sh.thp_mib() >= 2.0  # 2 MiB pages under madvise(MADV_HUGEPAGE)
    got = _three_ranks(lambda rv: PC.open_cold_share(rv, arenas if rv.rank == 0 else None, directory=str(tmp_path), pin=False,
                                                     memfd=False))
    assert got[0][0].backing == "file" and not list(tmp_path.iterdir())
