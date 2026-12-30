# SPDX-License-Identifier: Apache-2.0
"""formhp-pfrelief-1121 FORMHP-PFRELIEF: a slow-link seat computes only part of its experts in a multi-chunk prefill window, the host
streams the rest from the relief ring (layers/moe/formhp_pf_relief.py).

Pinned here, CPU only, no CUDA:
  * the seat policy (``FLLIPER_FORMHP_PF_RELIEF`` auto / off / ``seat=keep`` list, a malformed entry by name);
  * ``layer_candidates`` (slot order, keep) and ``redirect_expert`` (host tier first);
  * a FOUR-seat fake fabric on the kit's exact model (the pfcompact world: 2x 3080 dense, V100 x16 dense, V100 x4 COMPACT) driving
    3-chunk prefill windows: with the x4 relieved (keep 0 and keep 1) and with the DENSE x16 relieved the total equals the dense
    reference bit for bit; with keep 0 not one row crosses the x4's link; with keep 1 exactly the rows that hit a kept expert do;
    the other seats' payloads are the window's own tensors;
  * a record that is not in the ring leaves its expert with the seat (and is asked for in the background); more experts than one
    block holds: the rest stays with the seat -- both still sum to the dense reference;
  * a one-chunk window is not relieved; the next layer is staged when a layer's call is queued (no second read at its window);
    a map edit between that staging and the window stages the layer afresh;
  * a failure AFTER the requests went out is the named PfReliefError; one before is harmless (nothing masked);
  * the measurement control file (off / on / keep / min_chunks) is applied at a round's first window;
  * step 2 (the default): the shared table (stamp = window seq + 1, READY words), two partner cards computing the relieved experts on the
    fabric (sum = dense reference, the host holds no block, every leased ring record goes back), one card ready, a stale round's leases,
    a share loaded ahead that the host's second write of the row replaces;
  * step 3: the CPU-tier experts of a stream-all window from the host's shared MAIN ring (ring id in the slot word), the host's cold inputs
    without the taken rows, blocks too small / a record outside the main ring / no shared main ring, a CPU-only window, a changed cold path;
  * ``FormStore.ring_has`` (a pure look) and the plan post ``prefill relief block``.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import formhp_wp11_kit as kit
from flliper.srt import formhp_placement as fp
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_pf_relief as pr
from flliper.srt.layers.moe import formhp_prefill_compact as pc
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2, plan_chunks
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

PEERS = (1, 2, 7, 9)  # seats 0..3: 3080a, 3080b, V100 x16 (rank 7), V100 x4 (rank 9)
X16, X4 = 7, 9
CODE = {1: 1, 2: 2, 7: 4, 9: 5}
COUNTS = {fp.TIER_HOST: 2, 1: 2, 2: 2, 4: 2, 5: 3, fp.TIER_CPU: 1}


# ======================================================================================================================
# 1. policy + the host arithmetic
# ======================================================================================================================
def test_seat_policy_auto_off_list_and_malformed():
    assert pr.parse_seats(None, [3], env={}) == {3: 0}
    assert pr.parse_seats("auto", [2, 3], env={pr.ENV_KEEP: "4"}) == {2: 4, 3: 4}
    for off in ("off", "0", "false", "no"):
        assert pr.parse_seats(off, [3], env={}) == {}
        assert not pr.on({pr.ENV: off})
    assert pr.on({}) and pr.on({pr.ENV: "3=8"})
    assert pr.parse_seats("3=8, 2", [3], env={pr.ENV_KEEP: "5"}) == {3: 8, 2: 5}
    with pytest.raises(ValueError):
        pr.parse_seats("x=1", [3], env={})
    with pytest.raises(ValueError):
        pr.parse_seats("3=-1", [3], env={})
    assert pr.min_chunks({}) == 2 and pr.wave_slots({}) == pr.WAVE_DEFAULT == 192 and pr.keep_default({pr.ENV_KEEP: "junk"}) == 0


def test_layer_candidates_follow_the_slot_order_and_redirect_prefers_the_host_tier():
    tier = np.array([5, 0, 5, 3, 5, 1, 5], np.uint8)
    slot = np.array([2, 0, 0, -1, 3, 0, 1], np.int16)
    assert pr.layer_candidates(tier, slot, 5, 0) == [2, 6, 0, 4]
    assert pr.layer_candidates(tier, slot, 5, 1) == [6, 0, 4]
    assert pr.layer_candidates(tier, slot, 5, 9) == [] and pr.layer_candidates(tier, slot, 4, 0) == []
    assert pr.redirect_expert(tier, [5], 0, 3) == 1
    assert pr.redirect_expert(np.array([5, 1, 3], np.uint8), [5], 0, 3) == 1          # no host-tier expert: another partner's
    assert pr.redirect_expert(np.array([5, 3, 5], np.uint8), [5], 0, 3) == 1          # only the CPU tier is left
    assert pr.redirect_expert(np.array([5, 5], np.uint8), [5], 0, 3) == -1


# ======================================================================================================================
# 2. the fake world: the pfcompact fabric + a relief ring / block of the kit's experts
# ======================================================================================================================
class _Fabric:
    def __init__(self):
        self.windows = {}


class _Put:
    def __init__(self, fabric, rank):
        self.fabric, self.rank, self._pending = fabric, rank, None
        self.pull_partials = False

    def stage(self, t):
        self._pending = t

    def put(self, dst, source_ptr, nbytes, offset=0):
        assert source_ptr == self._pending.data_ptr() and nbytes == self._pending.numel()
        self.fabric.windows[dst][offset: offset + nbytes] = self._pending

    def set_flag(self, dst, offset, value):
        self.fabric.windows[dst][offset: offset + 4].view(torch.uint32).fill_(value % 2**32)

    def read_flag(self, offset):
        return int(self.fabric.windows[self.rank][offset: offset + 4].view(torch.uint32).item())

    def get(self, src, offset, out, stream=None):
        flat = out.view(torch.uint8).reshape(-1)
        flat.copy_(self.fabric.windows[src][offset: offset + flat.numel()])


def _tier_map4(seed=0, counts=None):
    counts = counts or COUNTS
    rng = np.random.default_rng(seed)
    L, E = kit.L, kit.E
    tier_of = np.full((L, E), fp.TIER_CPU, np.uint8)
    slot_of = np.full((L, E), -1, np.int16)
    cpu_row = np.full((L, E), -1, np.int32)
    for layer in range(L):
        order = rng.permutation(E)
        pos = 0
        for tier in fp.gpu_tiers(4):
            chunk = order[pos: pos + counts[tier]]
            tier_of[layer, chunk] = tier
            slot_of[layer, chunk] = np.arange(counts[tier], dtype=np.int16)
            pos += counts[tier]
        cold = order[pos:]
        cpu_row[layer, cold] = np.arange(cold.size, dtype=np.int32)
    tables = fp.PlacementTables(tier_of, slot_of, cpu_row, counts, "pfrelief-test")
    tables.validate()
    return ExpertTierMap.from_placement(tables, device="cpu")


def _geo(sub=3, max_dec=2):
    base = dict(host_rank=0, peers=PEERS, hidden_size=kit.H, top_k=kit.K, dtype_bytes=2, max_decode_rows=max_dec,
                prefill_sub_chunk_rows=sub, buffer_depth=2, layers_per_round=kit.L, window_bytes=1)
    p = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(p.required_host_window_bytes, p.required_peer_window_bytes)
    return FormhpExchangeGeometry(**base)


def _world(geo):
    fab = _Fabric()
    ex = {}
    for r in (0, *PEERS):
        ex[r] = FormhpExchangeV2(_Put(fab, r), geo, r, dtype=torch.bfloat16)
        fab.windows[r] = ex[r].window
    return fab, ex


_W = None


def kit_weights():
    global _W
    if _W is None:
        _W = kit.make_weights("exact")
    return _W


def _arenas(tmap):
    return {t: kit.Arena(t, tmap, kit_weights()) for t in tmap.tiers}


class _Store:
    """The relief ring's interface over a set of keys 'in the ring'; a record is the two bytes (layer, expert)."""

    def __init__(self, in_ring=None, n_slots=4096):
        self.have = None if in_ring is None else set(in_ring)     # None = every record is there
        self.n_slots = n_slots
        self.gets, self.kept, self.asked, self.released = [], None, [], []
        self.busy = 0

    def _has(self, k):
        return self.have is None or (int(k[0]), int(k[1])) in self.have

    def ring_has(self, keys):
        return [self._has(k) for k in keys]

    def get_many(self, keys):
        self.gets.append([tuple(k) for k in keys])
        out = []
        for k in keys:
            if self._has(k):
                self.busy += 1
                out.append(torch.tensor([int(k[0]), int(k[1])], dtype=torch.uint8))
            else:
                out.append(None)
        return out

    def release_now(self, layer, expert):
        self.busy -= 1
        self.released.append((int(layer), int(expert)))

    def release_after(self, layer, expert, event):  # pragma: no cover -- CUDA only
        self.release_now(layer, expert)

    def set_keep(self, keys):
        self.kept = [tuple(k) for k in keys]

    # step 2: the shared ring -- slot = layer * E + expert, a record = the two bytes (layer, expert)
    stride = rec_bytes = 2

    @property
    def ring(self):
        if getattr(self, "_ring", None) is None:
            t = torch.zeros(kit.L * kit.E * 2, dtype=torch.uint8)
            for L in range(kit.L):
                for e in range(kit.E):
                    t[(L * kit.E + e) * 2] = L
                    t[(L * kit.E + e) * 2 + 1] = e

            class _R:
                pass

            self._ring = _R()
            self._ring.t = t
        return self._ring

    def lease(self, keys):
        self.gets.append([tuple(k) for k in keys])
        out = []
        for k in keys:
            if self._has(k):
                self.busy += 1
                out.append(((int(k[0]) * kit.E + int(k[1])) * 2, 2))
            else:
                out.append(None)
        return out

    def prefetch(self, keys, limit=None):
        miss = [tuple(k) for k in keys if not self._has(k)]
        self.asked.append(miss)
        return len(miss)

    def want(self, keys):                                        # qwen-uebertrag-1223 (q5): the shared ring's wish -- noted, the record stays away here
        miss = [tuple(k) for k in keys if not self._has(k)]
        self.__dict__.setdefault("wanted", []).append(miss)
        return len(miss)


class _Lander:
    def __init__(self, slots):
        self.slots, self.block, self.lands = slots, None, 0
        self.ok = True

    def ensure(self, codec):
        if self.block is None:
            self.block = []
        return self.block

    def check(self, recs, codec):
        return self.ok

    def land(self, recs, codec, first=0):
        assert first + len(recs) <= self.slots
        self.block += [None] * (self.slots - len(self.block))                    # a share lies where it was put, the other slots keep what they hold (q18: two shares in one block)
        self.block[first:first + len(recs)] = [(int(r[0]), int(r[1])) for r in recs]
        self.lands += 1
        return 2 * len(recs)


def _tier_fn(block, h, slots, w):
    wts = kit_weights()

    def apply(_layer, s, x):
        L, e = block[int(s)]
        return kit.expert_forward(wts.wgu[L, e], wts.wd[L, e], x, wts.kind)

    return fw.reference_masked_partial(apply, 0, h, slots, w)


def _relief(tmap, seats, store=None, wave=8, **kw):
    store = store if store is not None else _Store()
    return pr.PfRelief(tmap, seats, store, lambda l: None, "cpu", wave=wave, min_chunks_=kw.pop("min_chunks_", 2), sub_chunk_rows=3,
                       tier_fn=_tier_fn, lander=_Lander(wave), host_tier=fp.TIER_HOST, cpu_tier=fp.TIER_CPU, **kw)


def _partial(arena, tmap, layer, h, ids, w, code):
    cls = tmap.classify(layer, ids.to(torch.int64))
    s, w_ = fw.tier_inputs(cls, code, w)
    return fw.reference_masked_partial(arena.apply, layer, h, s, w_)


def _run_round(geo, tmap, arenas, rl, *, T=8, round_no=3, seed=0, peers_rl=None, cpu=False):
    """One prefill round over every layer like the host's window: open (stage + payloads) -> puts -> relief compute -> collects.
    ``peers_rl`` = {rank: PfReliefPeer} (step 2). Returns (rows the x4 received per (layer, chunk), the windows)."""
    peers_rl = peers_rl or {}
    staged_p = {}
    _fab, ex = _world(geo)
    ex[0].set_compact_peers({X4: CODE[X4]}, lambda: tmap)
    got, wins = {}, {}
    for layer in range(kit.L):
        h = kit.make_h(seed, layer, T)
        ids, wt = kit.make_route(seed, layer, T)
        ids32 = ids.to(torch.int32)
        plan = plan_chunks(T, geo.prefill_sub_chunk_rows)
        cls = tmap.classify(layer, ids.to(torch.int64))
        total = torch.zeros(T, kit.H)
        s, w_ = fw.tier_inputs(cls, fp.TIER_HOST, wt)
        total += fw.reference_masked_partial(arenas[fp.TIER_HOST].apply, layer, h, s, w_)
        win = rl.open(round_no, layer, plan.n_chunks, ids32, wt, geo.seat_order, cpu_ok=cpu) if rl is not None else None
        wins[layer] = win
        # the host's cold share: every CPU-tier lookup, or -- step 3 -- only those of the rows the window left to the host
        cs_, cw_ = fw.tier_inputs(cls, fp.TIER_CPU, wt)
        if win is not None and win.cpu_host_rows is not None:
            cs_, cw_ = win.host_cold_inputs(cs_, cw_)
            live = set(int(x) for x in cs_[cs_ >= 0].tolist())
            assert live <= set(win.cpu_host_rows), "the host's cold inputs name a row the partner cards compute"
        total += fw.reference_masked_partial(arenas[fp.TIER_CPU].apply, layer, h, cs_, cw_)
        if win is not None:
            total = rl.compute(win, h, total)
        for k, (s0, c) in enumerate(plan):
            for peer in geo.seat_order:
                ids_p, w_p = win.wire.get(peer, (ids32, wt)) if win is not None else (ids32, wt)
                ex[0].place_request_chunk(peer, h[s0: s0 + c], ids_p[s0: s0 + c], w_p[s0: s0 + c], round_no, layer, k, plan.n_chunks,
                                          deadline_s=5.0)
            if k >= geo.buffer_depth:
                ex[0].collect_chunk(round_no, layer, k - geo.buffer_depth, plan, total, deadline_s=5.0)
            for peer in reversed(geo.seat_order):
                code = CODE[peer]
                if peer == X4:
                    hr, ir, wr, n, dense, is_c = ex[peer].await_request_compact(round_no, layer, k, deadline_s=5.0)
                    assert n == plan.n_chunks and dense == c and is_c
                    got[(layer, k)] = (hr.clone(), ir.clone(), wr.clone())
                    ex[peer].send_partial_compact(_partial(arenas[code], tmap, layer, hr, ir, wr, code), round_no, layer, k, plan.n_chunks, c,
                                                  deadline_s=5.0)
                    continue
                hr, ir, wr, n = ex[peer].await_request(round_no, layer, k, deadline_s=5.0)
                part = _partial(arenas[code], tmap, layer, hr, ir, wr, code)
                rp = peers_rl.get(peer)
                if rp is not None and plan.n_chunks >= 2:        # the peer loop's seam
                    if k == 0:
                        staged_p[peer] = rp.begin(round_no, layer)
                    if staged_p.get(peer) is not None:
                        part = part.to(torch.float32) + rp.apply(staged_p[peer], hr, ir, wr)
                        if k == plan.n_chunks - 1:
                            rp.end_window(round_no, layer)
                ex[peer].send_partial(part, round_no, layer, k, plan.n_chunks, deadline_s=5.0)
        for k in range(max(0, plan.n_chunks - geo.buffer_depth), plan.n_chunks):
            ex[0].collect_chunk(round_no, layer, k, plan, total, deadline_s=5.0)
        if rl is not None:
            rl.close(win)
        want = kit.dense_reference(kit_weights(), layer, h, ids, wt, with_shared=False)
        assert torch.equal(total, want), f"layer {layer}: total differs from the dense reference"
    return got, wins


def _kept(tmap, layer, code, keep):
    tiers, slots, _ = tmap.host_tables()
    mine = [e for e in range(kit.E) if int(tiers[layer, e]) == code]
    return sorted(mine, key=lambda e: int(slots[layer, e]))[:keep]


# ======================================================================================================================
# 3. the sum is the dense reference
# ======================================================================================================================
@pytest.mark.parametrize("keep", [0, 1, 3])
def test_x4_relieved_sum_is_the_dense_reference_and_only_kept_hits_cross_its_link(keep):
    tmap, geo = _tier_map4(), _geo()
    arenas = _arenas(tmap)
    rl = _relief(tmap, {X4: (CODE[X4], keep)})
    got, wins = _run_round(geo, tmap, arenas, rl)
    plain, _ = _run_round(geo, tmap, arenas, None)
    assert sum(g[0].shape[0] for g in plain.values()) > 0            # without the relief the x4 does get rows
    for layer in range(kit.L):
        ids, _wt = kit.make_route(0, layer, 8)
        kept = set(_kept(tmap, layer, CODE[X4], keep))
        plan = plan_chunks(8, geo.prefill_sub_chunk_rows)
        for k, (s0, c) in enumerate(plan):
            want_rows = [r for r in range(s0, s0 + c) if kept & set(int(x) for x in ids[r].tolist())]
            assert got[(layer, k)][0].shape[0] == len(want_rows), f"layer {layer} chunk {k}: the x4 got rows without a kept hit"
        if keep >= COUNTS[CODE[X4]]:
            assert wins[layer] is None                                # nothing beyond keep: the window is not relieved at all
        else:
            assert wins[layer] is not None and set(wins[layer].wire) == {X4}   # the other seats' payloads are the window's own
    if keep == 0:
        assert sum(g[0].shape[0] for g in got.values()) == 0          # not one row over the slow link
    s = rl.stats
    assert s["windows"] == (0 if keep >= 3 else kit.L) and s["experts"] == (3 - min(3, keep)) * s["windows"] and s["missing"] == s["over"] == 0


def test_a_dense_seat_can_be_relieved_as_well():
    tmap, geo = _tier_map4(), _geo()
    rl = _relief(tmap, {X16: (CODE[X16], 0), X4: (CODE[X4], 1)})
    _got, wins = _run_round(geo, tmap, _arenas(tmap), rl)
    assert all(set(w.wire) == {X16, X4} for w in wins.values())
    assert rl.stats["experts"] == (COUNTS[4] + COUNTS[5] - 1) * kit.L
    # the masked lookups carry weight 0 and a host-tier id
    w0 = wins[0]
    ids, wt = kit.make_route(0, 0, 8)
    tiers, _s, _c = tmap.host_tables()
    ids_p, w_p = w0.wire[X16]
    for r in range(8):
        for j in range(kit.K):
            if int(tiers[0, int(ids[r, j])]) == CODE[X16]:
                assert float(w_p[r, j]) == 0.0 and int(tiers[0, int(ids_p[r, j])]) == fp.TIER_HOST
            else:
                assert int(ids_p[r, j]) == int(ids[r, j]) and float(w_p[r, j]) == float(wt[r, j])


def test_a_record_outside_the_ring_and_a_full_block_leave_the_expert_with_the_seat():
    tmap, geo = _tier_map4(), _geo()
    arenas = _arenas(tmap)
    tiers, slots, _ = tmap.host_tables()
    x4 = {L: _kept(tmap, L, CODE[X4], 99) for L in range(kit.L)}
    # (a) layer 1's hottest x4 expert has no record in the ring
    ring = {(L, e) for L in range(kit.L) for e in x4[L]} - {(1, x4[1][0])}
    store = _Store(in_ring=ring)
    rl = _relief(tmap, {X4: (CODE[X4], 0)}, store=store)
    assert rl.refresh_ring(force=True) == 1 and store.asked[-1] == [(1, x4[1][0])] and len(store.kept) == 3 * kit.L
    got, wins = _run_round(geo, tmap, arenas, rl)
    assert wins[1] is not None and rl._plans[(1, False)].experts == tuple(x4[1][1:]) and rl._plans[(1, False)].missing == 1
    assert sum(got[(1, k)][0].shape[0] for k in range(3)) > 0 and sum(got[(0, k)][0].shape[0] for k in range(3)) == 0
    assert store.busy == 0                                             # every record taken was released
    # (b) a block of two slots: the third expert of every layer stays with the seat
    rl2 = _relief(tmap, {X4: (CODE[X4], 0)}, wave=2)
    _run_round(geo, tmap, arenas, rl2)
    assert rl2.stats["over"] == kit.L and rl2.stats["experts"] == 2 * kit.L and len(rl2.wanted_keys()) == 2 * kit.L
    # (c) a record without its exact scale pair: the layer is not relieved, nothing is masked, the sum still holds
    rl3 = _relief(tmap, {X4: (CODE[X4], 0)})
    rl3.lander.ok = False
    _got3, wins3 = _run_round(geo, tmap, arenas, rl3)
    assert all(w is None for w in wins3.values()) and rl3.stats["windows"] == 0 and rl3.store.busy == 0


def test_small_windows_are_not_relieved_and_the_next_layer_is_staged_ahead():
    tmap = _tier_map4()
    store = _Store()
    rl = _relief(tmap, {X4: (CODE[X4], 0)}, store=store)
    ids, wt = kit.make_route(0, 0, 8)
    ids32 = ids.to(torch.int32)
    assert rl.open(5, 0, 1, ids32, wt, PEERS) is None and rl.stats["small_skipped"] == 1 and store.gets == []
    win = rl.open(5, 0, 3, ids32, wt, PEERS)
    assert win is not None and len(store.gets) == 1 and store.gets[0][0][0] == 0
    rl.compute(win, kit.make_h(0, 0, 8), None)
    assert rl._staged.key == (5, 1) and len(store.gets) == 2 and store.gets[1][0][0] == 1     # layer 1 is on its way
    ids1, wt1 = kit.make_route(0, 1, 8)
    w1 = rl.open(5, 1, 3, ids1.to(torch.int32), wt1, PEERS)
    assert w1 is not None and len(store.gets) == 2 and rl.stats["restaged"] == 0             # no second read at its window
    # the seat is not among this window's peers: nothing is masked, nothing computed
    assert rl.open(6, 0, 3, ids32, wt, (1, 2, X16)) is None
    # the last layer stages nothing ahead
    rl.compute(rl.open(7, kit.L - 1, 3, ids32, wt, PEERS), kit.make_h(0, 0, 8), None)
    assert rl._staged.key == (7, kit.L - 1)


def test_a_map_edit_after_the_early_staging_stages_the_layer_afresh():
    tmap = _tier_map4()
    store = _Store()
    rl = _relief(tmap, {X4: (CODE[X4], 0)}, store=store)
    ids, wt = kit.make_route(0, 0, 8)
    rl.compute(rl.open(2, 0, 3, ids.to(torch.int32), wt, PEERS), kit.make_h(0, 0, 8), None)
    assert rl._staged.key == (2, 1)
    before = rl._staged.plan.experts
    # one of layer 1's x4 experts moves to the CPU tier (the cascade's cell edit: layer, expert, tier, slot, cpu row)
    e = before[0]
    tmap.apply_cells = getattr(tmap, "apply_cells", None)
    tiers, slots, rows = tmap.host_tables()
    tiers[1, e], slots[1, e], rows[1, e] = fp.TIER_CPU, -1, 7
    tmap.version += 1
    ids1, wt1 = kit.make_route(0, 1, 8)
    w1 = rl.open(2, 1, 3, ids1.to(torch.int32), wt1, PEERS)
    assert rl.stats["restaged"] == 1 and w1 is not None and e not in w1.staged.plan.experts and len(w1.staged.plan.experts) == len(before) - 1
    assert len(store.gets) == 3


def test_a_failure_after_the_puts_is_named_and_one_before_is_harmless():
    tmap = _tier_map4()
    rl = _relief(tmap, {X4: (CODE[X4], 0)})
    ids, wt = kit.make_route(0, 0, 8)
    win = rl.open(1, 0, 3, ids.to(torch.int32), wt, PEERS)

    def boom(*_a):
        raise RuntimeError("CUDA out of memory")

    rl.tier_fn = boom
    with pytest.raises(pr.PfReliefError, match="went out masked"):
        rl.compute(win, kit.make_h(0, 0, 8), None)
    rl.note_open_failure(3, RuntimeError("x"))
    assert rl.stats["open_failed"] == 1 and "open_failed=1" in rl.line() and pr.MARK in rl.line()


# ======================================================================================================================
# 3b. step 2: the Marlin partner cards compute the relieved experts
# ======================================================================================================================
def _step2(tmap, store=None, wave=8, pslots=4, keep=0, seats=None, main=None):
    """``main`` = the host's shared MAIN ring (a _Store): step 3, the CPU-tier experts go to the cards from it."""
    store = store if store is not None else _Store()
    table = pr.ReliefTable.create(None, kit.L, wave, stride=2, rec_bytes=2, ring_bytes=int(store.ring.t.numel()), peer_slots_=pslots,
                                  main_bytes=int(main.ring.t.numel()) if main is not None else 0)
    rl = pr.PfRelief(tmap, seats or {X4: (CODE[X4], keep)}, store, lambda l: None, "cpu", wave=wave, min_chunks_=2, sub_chunk_rows=3, tier_fn=_tier_fn,
                     lander=_Lander(wave), host_tier=fp.TIER_HOST, cpu_tier=fp.TIER_CPU, table=table, owner_cards=[1, 2], layers_per_round=kit.L,
                     cpu_store=main)
    att = (lambda _p: (table, store.ring.t, main.ring.t)) if main is not None else (lambda _p: (table, store.ring.t))
    peers = {r: pr.PfReliefPeer(r, "cpu", lambda l: None, "", layers_per_round=kit.L, n_experts=kit.E, sub_chunk_rows=3, tier_fn=_tier_fn,
                                lander=_Lander(pslots), slots=pslots, attach=att) for r in (1, 2)}
    for rp in peers.values():
        rp.paths = {"tab": "t", "ring": "r"}
    return rl, peers, table, store


def test_relief_table_rows_carry_the_window_stamp(tmp_path):
    path = str(tmp_path / "tab")
    t = pr.ReliefTable.create(path, 4, 8, stride=64, rec_bytes=60, ring_bytes=6400, peer_slots_=4)
    assert t.read_row(2, 77) is None                                   # never written
    t.write_row(2, 77, 5, [(3, 1, 10), (9, 2, 11), (4, 1, 12)])
    assert t.read_row(2, 77) == [(3, 1, 10), (9, 2, 11), (4, 1, 12)] and t.read_row(2, 78) is None and t.read_row(1, 77) is None
    t.write_row(2, 78, 5, [])
    assert t.read_row(2, 78) == [] and t.read_row(2, 77) is None       # the next window's stamp: the old one no longer answers
    # ARMED: a card computes only a row the host armed for that window; a second write of the row disarms it; ACK per card
    t.write_row(1, 40, 5, [(7, 1, 3)])
    assert t.read_row(1, 40) == [(7, 1, 3)] and t.read_row(1, 40, armed=True) is None and not t.acked(1, 40, 1)
    t.arm_row(1, 40)
    assert t.read_row(1, 40, armed=True) == [(7, 1, 3)]
    t.ack_row(1, 40, 1)
    assert t.acked(1, 40, 1) and not t.acked(1, 40, 2) and not t.acked(1, 41, 1)
    t.write_row(1, 40, 5, [(8, 1, 3)])
    assert t.read_row(1, 40, armed=True) is None and not t.acked(1, 40, 1)
    with pytest.raises(pr.PfReliefError, match="cannot be armed"):
        t.arm_row(1, 41)
    t.clear_row(2)
    assert t.read_row(2, 78) is None
    with pytest.raises(pr.PfReliefError):
        t.write_row(0, 1, 0, [(0, 1, 0)] * 9)
    with pytest.raises(pr.PfReliefError):
        t.read_row(4, 0)
    u = pr.ReliefTable.attach(path)                                     # another process maps the same words
    assert (u.n_layers, u.wave, u.stride, u.rec_bytes, u.ring_bytes, u.peer_slots) == (4, 8, 64, 60, 6400, 4)
    assert not t.ready(1)
    u.set_ready(1)
    assert t.ready(1) and not t.ready(2) and not t.ready(99)
    t.write_row(3, 9, 1, [(1, 2, 3)])
    assert u.read_row(3, 9) == [(1, 2, 3)]
    assert pr.relief_paths("/dev/shm/x/mb") == {"ring": "/dev/shm/x/mb.pfrelief-marlin", "tab": "/dev/shm/x/mb.pfrelief-tab",
                                               "main": "/dev/shm/x/mb.bufswap-marlin"}


@pytest.mark.parametrize("keep", [0, 1])
def test_step2_the_partner_cards_compute_the_relieved_experts_and_the_sum_is_the_dense_reference(keep):
    tmap, geo = _tier_map4(), _geo()
    arenas = _arenas(tmap)
    rl, peers, table, store = _step2(tmap, keep=keep)
    # no card READY yet: nothing is relieved, nothing masked -- the round still sums
    got0, wins0 = _run_round(geo, tmap, arenas, rl, peers_rl=peers)
    assert all(w is None for w in wins0.values()) and rl.stats["no_peer_ready"] == kit.L and sum(g[0].shape[0] for g in got0.values()) > 0
    assert all(rp.tick() for rp in peers.values()) and rl.ready_cards() == (1, 2)
    got, wins = _run_round(geo, tmap, arenas, rl, round_no=4, peers_rl=peers)
    n_rel = COUNTS[CODE[X4]] - keep
    assert all(w is not None and w.staged.remote and set(w.wire) == {X4} and w.slots is None for w in wins.values())
    if keep == 0:
        assert sum(g[0].shape[0] for g in got.values()) == 0            # not one row over the slow link
    assert rl.stats["remote_windows"] == kit.L and rl.stats["experts"] == n_rel * kit.L
    assert sum(rp.stats["experts"] for rp in peers.values()) == n_rel * kit.L and all(rp.stats["windows"] > 0 for rp in peers.values()) == (n_rel >= 2)
    assert rl.lander.block is None                                      # the host card holds no block in step 2
    assert store.busy == 0 and rl._leases == {}                         # every leased ring record went back at its window's close
    # the owners alternate over the READY cards, the row names the experts' ring slots
    row = table.read_row(kit.L - 1, rl._seq(4, kit.L - 1))
    assert [o for _e, o, _s in row] == [(1, 2)[i % 2] for i in range(n_rel)] and all(s == (kit.L - 1) * kit.E + e for e, _o, s in row)
    # the layers after the first were loaded one window ahead
    assert sum(rp.stats["ahead_hits"] for rp in peers.values()) >= (kit.L - 1) * min(2, n_rel)
    assert "computed_by=cards 1,2" in rl.line() and "PEER card=1" in peers[1].line()


COUNTS3 = {fp.TIER_HOST: 2, 1: 2, 2: 1, 4: 1, 5: 3, fp.TIER_CPU: 3}


def _cpu_experts(tmap, layer):
    tiers, _s, rows = tmap.host_tables()
    return sorted((e for e in range(kit.E) if int(tiers[layer, e]) == fp.TIER_CPU), key=lambda e: int(rows[layer, e]))


def test_step3_the_cpu_tier_experts_go_to_the_partner_cards_and_the_host_keeps_the_rest():
    tmap, geo = _tier_map4(counts=COUNTS3), _geo()
    arenas = _arenas(tmap)
    # (a) room for everything: three x4 experts + three CPU-tier experts a layer over two cards
    main = _Store()
    rl, peers, table, store = _step2(tmap, wave=8, pslots=4, main=main)
    assert rl.cpu_store is main and all(rp.tick() for rp in peers.values()) and set(peers[1].rings) == {pr.RING_RELIEF, pr.RING_MAIN}
    _got, wins = _run_round(geo, tmap, arenas, rl, peers_rl=peers, cpu=True)
    assert all(w.cpu_host_rows == [] and w.staged.cpu for w in wins.values())            # the host's cold stream has nothing left
    assert rl.stats["cpu_experts"] == 3 * kit.L and rl.stats["cpu_host"] == 0 and rl.stats["experts"] == 3 * kit.L
    assert sum(rp.stats["experts"] for rp in peers.values()) == 6 * kit.L and store.busy == 0 and main.busy == 0
    row = table.read_row(0, rl._seq(3, 0))
    assert [w >> pr.RING_SHIFT for _e, _o, w in row] == [0, 0, 0, 1, 1, 1] and [e for e, _o, _w in row][3:] == _cpu_experts(tmap, 0)
    assert rl.next_cpu_rows(1) == [] and "cpu_experts=12" in rl.line()
    # (b) the same window without the stream-all cold path (cpu_ok False): only the seat's experts are relieved, the host computes every cold lookup
    _got, wins = _run_round(geo, tmap, arenas, rl, round_no=4, peers_rl=peers, cpu=False)
    assert all(w.cpu_host_rows is None and not w.staged.cpu for w in wins.values()) and rl.next_cpu_rows(1) is None
    assert [w >> pr.RING_SHIFT for _e, _o, w in table.read_row(0, rl._seq(4, 0))] == [0, 0, 0]
    # (c) blocks of two slots: one CPU-tier expert a layer goes to a card (behind the seat's three), two stay with the host -- the sum still holds
    main2 = _Store()
    rl2, peers2, _t2, _s2 = _step2(tmap, wave=8, pslots=2, main=main2)
    [rp.tick() for rp in peers2.values()]
    _got, wins2 = _run_round(geo, tmap, arenas, rl2, peers_rl=peers2, cpu=True)
    assert all(len(w.cpu_host_rows) == 2 for w in wins2.values()) and rl2.stats["cpu_experts"] == kit.L and rl2.stats["cpu_host"] == 2 * kit.L
    # (d) a CPU-tier record that is not in the main ring stays with the host's cold stream
    cold1 = _cpu_experts(tmap, 1)
    main3 = _Store(in_ring={(L, e) for L in range(kit.L) for e in _cpu_experts(tmap, L)} - {(1, cold1[0])})
    rl3, peers3, _t3, _s3 = _step2(tmap, main=main3)
    [rp.tick() for rp in peers3.values()]
    _got, wins3 = _run_round(geo, tmap, arenas, rl3, peers_rl=peers3, cpu=True)
    _tiers, _slots, crows = tmap.host_tables()
    assert wins3[1].cpu_host_rows == [int(crows[1, cold1[0]])] and wins3[0].cpu_host_rows == [] and rl3._plans[(1, True)].cpu_missing == 1
    # (e) a boot whose main ring is not shared (main_bytes 0): no CPU part at all
    rl4, peers4, _t4, _s4 = _step2(tmap)
    [rp.tick() for rp in peers4.values()]
    _got, wins4 = _run_round(geo, tmap, arenas, rl4, peers_rl=peers4, cpu=True)
    assert rl4.cpu_store is None and all(w.cpu_host_rows is None for w in wins4.values()) and rl4.stats["cpu_experts"] == 0


def test_step3b_a_card_maps_the_shared_files_at_its_boot_and_never_at_a_round_boundary(tmp_path, caplog):
    """The registration of a ring can take many seconds (P2B115 / P2B116): the production attach is attach_at_boot; tick() never maps a file. The
    card's one mapping of the main ring is published for the buffer swap loader."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import formhp_bufswap_peer as bsp

    path = str(tmp_path / "mb")
    paths = pr.relief_paths(path)
    main = _Store()
    nb = int(main.ring.t.numel())
    rp = pr.PfReliefPeer(1, "cpu", lambda l: None, path, layers_per_round=kit.L, n_experts=kit.E, lander=_Lander(4), slots=4)
    assert rp.tick() is False                                              # nothing there, and a tick would not map it anyway
    with caplog.at_level("WARNING"):
        assert rp.attach_at_boot(wait_s=0.0) is False and rp.table is None  # the host's files never appeared: no share in this boot, said once
    assert "did not appear" in caplog.text
    for k in ("ring", "main"):
        with open(paths[k], "wb") as f:
            f.write(bytes(nb))
    table = pr.ReliefTable.create(paths["tab"], kit.L, 8, stride=2, rec_bytes=2, ring_bytes=nb, peer_slots_=4, main_bytes=nb)
    assert rp.tick() is False and not table.ready(1)                        # the files are there now -- still no attach at a round boundary
    try:
        assert rp.attach_at_boot(wait_s=1.0) is True and table.ready(1) and set(rp.rings) == {pr.RING_RELIEF, pr.RING_MAIN}
        assert bsp._RING_BLOCKS[paths["main"]] is rp._main_block             # the buffer swap loader takes THIS mapping of the main ring
        assert rp.tick() is True and rp.attach_at_boot() is True
        # a second executor of the process (the lane-D runtime's) reuses the published block
        rp2 = pr.PfReliefPeer(1, "cpu", lambda l: None, path, layers_per_round=kit.L, n_experts=kit.E, lander=_Lander(4), slots=4)
        assert rp2.attach_at_boot(wait_s=0.0) and rp2._main_block is rp._main_block
    finally:
        bsp._RING_BLOCKS.pop(paths["main"], None)
    import inspect

    src = inspect.getsource(bsp._peer_tick_locked)
    assert "_RING_BLOCKS.get(p[ring_key]) or FS.PinnedBlock.attach(" in src
    assert "_rpx.attach_at_boot()" in inspect.getsource(fc.construct_rank)
    # the block's size must cover what the host plans for a card
    rp3 = pr.PfReliefPeer(2, "cpu", lambda l: None, path, layers_per_round=kit.L, n_experts=kit.E, lander=_Lander(2), slots=2)
    assert rp3.attach_at_boot(wait_s=0.0) is False and rp3._failed and not table.ready(2)


def test_step3_a_cpu_only_window_and_a_change_of_the_cold_path_after_the_early_staging():
    # no relieved seat has an expert beyond its keep: the window is relieved for the CPU tier alone (nothing is masked on the wire)
    tmap, geo = _tier_map4(counts=COUNTS3), _geo()
    arenas = _arenas(tmap)
    main = _Store()
    rl, peers, table, _store = _step2(tmap, keep=9, main=main)
    [rp.tick() for rp in peers.values()]
    got, wins = _run_round(geo, tmap, arenas, rl, peers_rl=peers, cpu=True)
    assert all(w is not None and w.wire == {} and w.cpu_host_rows == [] for w in wins.values()) and sum(g[0].shape[0] for g in got.values()) > 0
    assert rl.stats["experts"] == 0 and rl.stats["cpu_experts"] == 3 * kit.L
    # the layer staged ahead WITH its CPU part, then its window runs without (the cold stream took another path): the row is written again without it
    rl2, peers2, table2, _s2 = _step2(tmap, main=_Store())
    [rp.tick() for rp in peers2.values()]
    ids, wt = kit.make_route(0, 0, 8)
    win = rl2.open(2, 0, 3, ids.to(torch.int32), wt, PEERS, cpu_ok=True)
    rl2.compute(win, kit.make_h(0, 0, 8), None)
    assert len(table2.read_row(1, rl2._seq(2, 1))) == 6
    ids1, wt1 = kit.make_route(0, 1, 8)
    w1 = rl2.open(2, 1, 3, ids1.to(torch.int32), wt1, PEERS, cpu_ok=False)
    assert rl2.stats["restaged"] == 1 and w1.cpu_host_rows is None and len(table2.read_row(1, rl2._seq(2, 1), armed=True)) == 3
    # the cold inputs of the host: a taken row's lookups are out (slot -1, weight 0), the others untouched
    cs = torch.tensor([[0, -1, 2], [1, 1, -1]], dtype=torch.int32)
    cw = torch.ones(2, 3)
    win.cpu_mask = torch.tensor([True, False, True])
    s2, w2 = win.host_cold_inputs(cs, cw)
    assert s2.tolist() == [[-1, -1, -1], [1, 1, -1]] and w2.tolist() == [[0.0, 1.0, 0.0], [1.0, 1.0, 1.0]]
    win.cpu_mask = None
    assert win.host_cold_inputs(cs, cw)[0] is cs


def test_step2_a_record_that_left_the_ring_after_the_plan_is_never_read_on_the_window_thread():
    """A lease of a record that is no longer in the ring would read it from the form file on the scheduler thread (P2B117: one pass with issue_ms 2008).
    The window runs unrelieved instead -- no lease at all, nothing masked -- and the next one plans afresh without that expert."""
    tmap = _tier_map4()
    x4 = {L: _kept(tmap, L, CODE[X4], 99) for L in range(kit.L)}
    store = _Store(in_ring={(L, e) for L in range(kit.L) for e in x4[L]})
    rl, peers, table, _s = _step2(tmap, store=store)
    [rp.tick() for rp in peers.values()]
    ids, wt = kit.make_route(0, 0, 8)
    ids32 = ids.to(torch.int32)
    assert rl.open(3, 0, 3, ids32, wt, PEERS) is not None and len(rl._plans[(0, False)].experts) == 3     # the plan of layer 0 is made and cached
    store.have.discard((0, x4[0][1]))                                    # ... then one of its records leaves the ring
    n_gets = len(store.gets)
    assert rl.open(4, 0, 3, ids32, wt, PEERS) is None                    # round 4: the window is not relieved
    assert len(store.gets) == n_gets and store.busy == 0                 # not one lease (it would have read the record), every older lease returned
    assert table.read_row(0, rl._seq(4, 0)) is None and rl._plans[(0, False)].missing >= 1
    win = rl.open(5, 0, 3, ids32, wt, PEERS)                             # round 5 plans afresh: the two experts whose records are there
    assert win is not None and win.staged.plan.experts == tuple(e for e in x4[0] if e != x4[0][1]) and win.staged.plan.missing == 1
    # and the whole round still sums to the dense reference (the expert without a record stays with its seat)
    rl2, peers2, _t2, _s2 = _step2(tmap, store=_Store(in_ring={(L, e) for L in range(kit.L) for e in x4[L]} - {(2, x4[2][0])}))
    [rp.tick() for rp in peers2.values()]
    _run_round(_geo(), tmap, _arenas(tmap), rl2, peers_rl=peers2)


def test_step2_one_card_ready_takes_what_its_block_holds_and_a_stale_round_gives_its_leases_back():
    tmap, geo = _tier_map4(), _geo()
    arenas = _arenas(tmap)
    rl, peers, table, store = _step2(tmap, pslots=2)
    peers[2].tick()                                                      # only card 2 attaches
    _got, wins = _run_round(geo, tmap, arenas, rl, peers_rl={2: peers[2]})
    assert rl.ready_cards() == (2,) and rl.stats["over"] == kit.L and rl.stats["experts"] == 2 * kit.L   # two slots: the third expert stays with the seat
    assert all([o for _e, o, _s in table.read_row(L, rl._seq(3, L))] == [2, 2] for L in range(kit.L))
    # a pass that dies after its first window: the lease of that window (and of the layer staged ahead) goes back at the next round's start
    ids, wt = kit.make_route(0, 0, 8)
    win = rl.open(9, 0, 3, ids.to(torch.int32), wt, PEERS)
    rl.compute(win, kit.make_h(0, 0, 8), None)
    assert set(rl._leases) == {(9, 0), (9, 1)} and store.busy == 4
    rl.open(10, 0, 3, ids.to(torch.int32), wt, PEERS)
    assert set(rl._leases) == {(10, 0)} and store.busy == 2
    # more experts assigned than the card's block holds is a named error on the card
    table.write_row(0, 500, 50, [(e, 2, e) for e in range(3)])
    with pytest.raises(pr.PfReliefError, match="the block holds 2"):
        peers[2]._stage(0, 500)


def test_step2_a_window_staged_ahead_but_run_unmasked_is_not_computed_and_a_silent_owner_is_named():
    tmap = _tier_map4()
    rl, peers, table, store = _step2(tmap)
    for rp in peers.values():
        rp.tick()
    ids, wt = kit.make_route(0, 0, 8)
    ids32 = ids.to(torch.int32)
    h = kit.make_h(0, 0, 8)
    win = rl.open(2, 0, 3, ids32, wt, PEERS)
    rl.compute(win, h, None)                                             # stages layer 1 ahead: its row is written, NOT armed
    assert table.read_row(1, rl._seq(2, 1)) and table.read_row(1, rl._seq(2, 1), armed=True) is None
    # layer 1 runs unmasked on the host (an overlap split / a failed open: no rl.open for it) -- the cards may have loaded ahead, they must not compute
    for rp in peers.values():
        assert rp.begin(2, 0) is not None
        rp.end_window(2, 0)
        assert rp._staged.layer == 1 and rp.begin(2, 1) is None
    # the owners of layer 0 acked in begin: the close passes; an owner that never took its share is a named error
    rl.close(win)                                                        # not the pass's last window, but both cards have their shares: its leases go back here (FORMHP-PASS-END)
    assert rl._closed == [] and set(rl._leases) == {(2, 1)} and store.busy > 0
    win3 = rl.open(3, 0, 3, ids32, wt, PEERS)                            # the next round's first window gives the never-closed layer 1's lease back
    assert rl._closed == [] and set(rl._leases) == {(3, 0)}
    peers[1].begin(3, 0)
    rl.close(win3)
    with pytest.raises(pr.PfReliefError, match=r"partner card\(s\) \[2\] did not take their share"):
        rl.settle(0.0)
    assert store.busy == 0


def test_step2_a_share_loaded_ahead_is_dropped_when_the_row_was_written_again():
    tmap = _tier_map4()
    rl, peers, table, store = _step2(tmap)
    for rp in peers.values():
        rp.tick()
    ids, wt = kit.make_route(0, 0, 8)
    ids32 = ids.to(torch.int32)
    h = kit.make_h(0, 0, 8)
    win = rl.open(2, 0, 3, ids32, wt, PEERS)
    rl.compute(win, h, None)                                             # writes row 1 ahead
    st0 = peers[1].begin(2, 0)
    peers[1].apply(st0, h, ids32, wt)
    peers[1].end_window(2, 0)                                            # card 1 loads its share of layer 1 ahead
    ahead = peers[1]._staged
    assert ahead.layer == 1 and peers[1].stats["ahead"] == 1
    # the map moves one of layer 1's x4 experts away: the host stages layer 1 afresh and writes the row again
    tiers, slots, rows = tmap.host_tables()
    e = rl._staged.plan.experts[0]
    tiers[1, e], slots[1, e], rows[1, e] = fp.TIER_CPU, -1, 7
    tmap.version += 1
    ids1, wt1 = kit.make_route(0, 1, 8)
    w1 = rl.open(2, 1, 3, ids1.to(torch.int32), wt1, PEERS)
    assert rl.stats["restaged"] == 1 and e not in w1.staged.plan.experts and store.busy == 2 * 3 - 1   # layer 0's three + layer 1's two, the first lease of layer 1 went back
    st1 = peers[1].begin(2, 1)
    mine = tuple(x for x, o, _s in table.read_row(1, rl._seq(2, 1)) if o == 1)
    assert st1.experts == mine and (st1 is not ahead or ahead.experts == mine)
    peers[2].begin(2, 0) if not table.acked(0, rl._seq(2, 0), 2) else None
    rl.close(win)
    peers[2].begin(2, 1)
    rl.close(w1)
    rl.settle(0.0)
    assert store.busy == 0 and rl._closed == []


def test_the_control_file_sets_one_seats_keep_by_its_seat_number(caplog):
    """``keep<seat>=<n>``: the balance point of ONE seat (P2B117: the x16 V100 as a full seat arrives ~580 ms a pass behind the 3080s; relieved of everything,
    P2B119, the 3080s arrive last) is searched in one boot. Seat numbers are FLLIPER_FORMHP_PF_RELIEF's; ``keep=`` still sets every seat, a per-seat word wins."""
    assert pr.parse_control("on keep2=40") == {"on": 1, "keep2": 40} and pr.parse_control("keep=3 keep12=0") == {"keep": 3, "keep12": 0}
    for bad in ("keep2=-1", "keepx=1", "keep2=", "keep2"):
        with pytest.raises(ValueError):
            pr.parse_control(bad)
    tmap = _tier_map4()
    other = next(p for p in PEERS if p != X4)
    code_o = CODE[other]
    rl = pr.PfRelief(tmap, {X4: (CODE[X4], 0), other: (code_o, 7)}, _Store(), lambda l: None, "cpu", wave=8, min_chunks_=2, sub_chunk_rows=3, tier_fn=_tier_fn,
                     lander=_Lander(8), host_tier=fp.TIER_HOST, seat_of={X4: 3, other: 2})
    rl._plans[(0, False)] = object()
    rl.apply_control(pr.parse_control("on keep2=1"))
    assert rl.seats == {X4: (CODE[X4], 0), other: (code_o, 1)} and rl._plans == {} and rl._ring_version == -1     # the plans and the ring's wanted set follow
    rl.apply_control(pr.parse_control("on keep=5 keep3=2"))
    assert rl.seats == {X4: (CODE[X4], 2), other: (code_o, 5)}                                                     # every seat, then the one named
    rl.apply_control(pr.parse_control("on"))
    assert rl.seats == {X4: (CODE[X4], 0), other: (code_o, 7)}                                                     # no word: the boot's values
    with caplog.at_level("WARNING"):
        rl.apply_control(pr.parse_control("on keep9=1"))                                                           # a seat this boot does not relieve: named, ignored
    assert rl.seats == {X4: (CODE[X4], 0), other: (code_o, 7)} and any("names seat 9" in r.getMessage() for r in caplog.records)


def test_the_measurement_control_file_switches_at_a_round_start(tmp_path, monkeypatch):
    assert pr.parse_control("off") == {"on": 0} and pr.parse_control("on keep=4,min_chunks=3\n") == {"on": 1, "keep": 4, "min_chunks": 3}
    for bad in ("keep=-1", "min_chunks=0", "nonsense", "keep=x"):
        with pytest.raises(ValueError):
            pr.parse_control(bad)
    assert pr.control_path({pr.ENV_CTL: "/x/y"}) == "/x/y" and pr.control_path({"FLLIPER_FORMHP_SHM_DIR": "/dev/shm/a"}) == "/dev/shm/a/pf-relief.ctl"
    assert pr.control_path({}) == ""
    ctl = tmp_path / "pf-relief.ctl"
    monkeypatch.setenv(pr.ENV_CTL, str(ctl))
    tmap = _tier_map4()
    rl = _relief(tmap, {X4: (CODE[X4], 0)})
    ids, wt = kit.make_route(0, 0, 8)
    ids32 = ids.to(torch.int32)
    ctl.write_text("off\n")                                                 # a file from BEFORE this boot is not this boot's measurement
    os.utime(ctl, (rl._ctl_boot - 100.0, rl._ctl_boot - 100.0))
    assert rl.open(1, 0, 3, ids32, wt, PEERS) is not None and rl.enabled and rl._ctl_stale_said
    ctl.unlink()
    rl._ctl_t = 0.0
    assert rl.open(1, 0, 3, ids32, wt, PEERS) is not None                      # no file: the boot's values
    ctl.write_text("off\n")
    rl._ctl_t = 0.0
    assert rl.open(2, 0, 3, ids32, wt, PEERS) is None and not rl.enabled
    ctl.write_text("on keep=2\n")
    os.utime(ctl, (rl._ctl_boot + 10.0, rl._ctl_boot + 10.0))
    rl._ctl_t = 0.0
    w = rl.open(3, 0, 3, ids32, wt, PEERS)
    assert rl.enabled and rl.seats == {X4: (CODE[X4], 2)} and w is not None and len(w.staged.plan.experts) == 1
    ctl.write_text("on keep=zwei\n")                                          # a bad file is named and ignored
    os.utime(ctl, (rl._ctl_boot + 20.0, rl._ctl_boot + 20.0))
    rl._ctl_t = 0.0
    assert rl.open(4, 0, 3, ids32, wt, PEERS) is not None and rl.seats == {X4: (CODE[X4], 2)}
    ctl.unlink()
    rl._ctl_t = 0.0
    w = rl.open(5, 0, 3, ids32, wt, PEERS)
    assert rl.seats == {X4: (CODE[X4], 0)} and len(w.staged.plan.experts) == 3  # the file is gone: the boot's values again


def test_the_lower_limit_is_a_switch_of_the_running_server(monkeypatch):
    """qwen-1224: passes of 2 049 to 4 096 rows paid 100 to 230 ms of the host's thread for the relief (four starts, 23. and 24.12.2026), narrower ones about 20. Which limit is right is for the device to say."""
    monkeypatch.delenv(pr.ENV_MIN_CHUNKS, raising=False)
    monkeypatch.setenv(pr.ENV_CTL, "")
    rl = _relief(_tier_map4(), {X4: (CODE[X4], 0)})
    ids, wt = kit.make_route(0, 0, 8)
    ids32, n = ids.to(torch.int32), [0]

    def relieved(chunks):
        n[0] += 1
        return rl.open(n[0], 0, chunks, ids32, wt, PEERS) is not None

    assert relieved(2) and relieved(3)
    monkeypatch.setenv(pr.ENV_MIN_CHUNKS, "3")
    assert not relieved(2) and relieved(3) and rl.covers_pass(90, 2, PEERS) == ()
    assert rl.open(91, 0, 3, ids32, wt, PEERS) is not None
    monkeypatch.setenv(pr.ENV_MIN_CHUNKS, "2")                                       # inside a pass nothing moves: its first window has read the switch
    assert rl.min_chunks == 3 and rl.open(91, 1, 3, ids32, wt, PEERS) is not None and rl.min_chunks == 3
    assert relieved(2)
    monkeypatch.setenv(pr.ENV_MIN_CHUNKS, "3")
    assert not relieved(2)
    rl.apply_control(pr.parse_control("on min_chunks=4"))                            # the control file names one: that one, until it goes -- then the switch's again, not the boot's
    assert not relieved(3) and relieved(4)
    rl.apply_control(pr.parse_control("on"))
    assert relieved(3) and not relieved(2)
    monkeypatch.delenv(pr.ENV_MIN_CHUNKS)
    assert relieved(2) and rl.min_chunks == pr.MIN_CHUNKS_DEFAULT


def test_the_window_code_of_the_host_carries_the_three_seams():
    """The host's window: open before the put streams' rows_ready event, the per-peer payload in the put, the compute folded into
    the cold partial after the lent share -- pinned by source so a refactor cannot drop one of the three silently."""
    import inspect

    src = inspect.getsource(fw)
    a = src.index("rlf = _rl.open(round_no, layer, plan.n_chunks, ids32, w32, peers, cpu_ok=_cpu_ok)")
    b = src.index("rows_ready.record(torch.cuda.current_stream(h.device))")
    c = src.index("ids_p, w_p = rlf.wire.get(peer, (ids32, w32)) if rlf is not None else (ids32, w32)")
    d = src.index("lent_partial = self._stream_lent(layer, h_wire, ids32, w32, T, H)")
    e = src.index("cold_partial = self.pf_relief.compute(rlf, h_wire, cold_partial)")
    f = src.index("self.pf_relief.close(rlf)")
    assert a < b < c < d < e < f
    # step 2: the partner card's seam (its share added to its partial, the next layer loaded ahead at the last chunk, the attach at the round boundary)
    # step 3: the host's cold inputs lose the rows the cards compute, the stream is told its rows
    h1 = src.index("rlf = _rl.open(round_no, layer, plan.n_chunks, ids32, w32, peers, cpu_ok=_cpu_ok)")
    h2 = src.index("cpu_slots, cpu_w = rlf.host_cold_inputs(cpu_slots, cpu_w)")
    h0, h3 = src.index("_cold_rows = host_rows if pc_on else _rl_rows"), src.index("max(n_cold, 0), pclk, rows=_cold_rows, as_block=as_block)")
    assert h1 < b < h0 < h2 < h3 < d
    g1 = src.index("rl_st = _rp.begin(round_no, layer)")
    g2 = src.index("partial = partial.to(torch.float32) + _rp.apply(rl_st, h, ids, w)")
    g3 = src.index("_rp.end_window(round_no, layer)")
    assert f < g1 < g2 < g3 and "self.pf_relief_peer.tick()" in src
    assert "ex.place_request_chunk(peer, h_wire[s : s + c], ids_p[s : s + c], w_p[s : s + c], round_no, layer, k," in src


# ======================================================================================================================
# 4. the ring's look and the plan post
# ======================================================================================================================
def test_formstore_ring_has_is_a_pure_look():
    import collections
    import threading

    from flliper.srt.layers.moe import formhp_formstore as FS

    st = FS.FormStore.__new__(FS.FormStore)
    st.lock = threading.Lock()
    st.lru = collections.OrderedDict([((0, 1), 0), ((0, 2), 1), ((1, 5), 2)])
    st.inflight = {(0, 2): object()}
    order = list(st.lru)
    assert st.ring_has([(0, 1), (0, 2), (1, 5), (2, 2)]) == [True, False, True, False]
    assert list(st.lru) == order and st.ring_has([]) == []


def test_the_relief_block_is_a_plan_post(monkeypatch):
    from flliper.srt import formhp_plan as _fp
    from flliper.srt import formhp_vram_ledger as vl

    monkeypatch.setattr(_fp, "expert_layer_bytes", lambda: 2764800)
    monkeypatch.delenv(pr.ENV, raising=False)
    monkeypatch.delenv(pr.ENV_PEERS, raising=False)
    monkeypatch.setenv(pr.ENV_WAVE, "96")
    # step 2 (default): the partner cards hold the blocks inside their booked cold ring post -- the host card books none
    assert pr.peers_on() and pr.block_book_mib() == 0 and vl.PF_RELIEF_ITEM not in vl.host_side_items_mib() and pr.peer_slots({}) == 96
    assert pr.cpu_on({}) and not pr.cpu_on({pr.ENV_CPU: "0"})
    monkeypatch.setenv(pr.ENV_PEERS, "0")
    assert not pr.peers_on() and pr.block_book_mib() == 254 and vl.pf_relief_block_book_mib() == 254
    assert vl.host_side_items_mib().get(vl.PF_RELIEF_ITEM) == 254
    monkeypatch.setenv(pr.ENV, "off")
    assert pr.block_book_mib() == 0 and vl.PF_RELIEF_ITEM not in vl.host_side_items_mib()
